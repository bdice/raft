/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <cooperative_groups.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>

#include <cstdint>

namespace raft::linalg::detail::rrbk_fp_two_plane {
// Each persistent cluster holds a private exact FP32 histogram in distributed shared memory.
// Clusters process disjoint input stripes before combining the integer limbs through the output.
constexpr unsigned kResidentGroups      = 32;
constexpr unsigned kResidentRanks       = 8;
constexpr unsigned kResidentThreads     = 128;
constexpr unsigned kResidentGridThreads = kResidentGroups * kResidentRanks * kResidentThreads;
constexpr unsigned kResidentMaxCells    = 40'000;
constexpr unsigned kResidentMaxRows     = 1u << 20;
constexpr unsigned kResidentDigits      = 3;
constexpr unsigned kResidentDigitBits   = 22;
constexpr unsigned kResidentDigitMask   = (1u << kResidentDigitBits) - 1;
constexpr unsigned kResidentFlagBits    = 6;
constexpr unsigned kResidentFlagMask    = (1u << kResidentFlagBits) - 1;
constexpr int kResidentScale            = 46;
constexpr unsigned kResidentRetry       = 0x7fa00001u;
static_assert(kResidentGroups < (1u << kResidentFlagBits));
static_assert(kResidentGroups * kResidentDigitMask < (1u << 31));
static_assert(kResidentMaxRows % kResidentGridThreads == 0);
static_assert(kResidentMaxRows / kResidentGroups <= (1u << (62 - kResidentScale - 1)));

// Exact hot products have magnitude < 2^47 in units of 2^-46. Each cluster visits at most
// 2^15 rows, so even one key owning every row fits signed 64-bit after reserving the low bit.
DI void rrbk_resident_add_product(unsigned long long* destination, float product)
{
  const unsigned bits = __float_as_uint(product);
  if ((bits & 0x7fffffffu) == 0) { return; }

  const int exponent = static_cast<int>((bits >> 23) & 0xffu);
  const int shift    = exponent - (150 - kResidentScale);
  if (exponent > 127 || shift <= -24) {
    atomicOr(destination, 1ull);
    return;
  }

  const unsigned mantissa = (bits & 0x7fffffu) | 0x800000u;
  unsigned long long magnitude;
  if (shift < 0) {
    const unsigned discard = (1u << -shift) - 1;
    if ((mantissa & discard) != 0) {
      atomicOr(destination, 1ull);
      return;
    }
    magnitude = static_cast<unsigned long long>(mantissa >> -shift);
  } else {
    magnitude = static_cast<unsigned long long>(mantissa) << shift;
  }
  const auto packed = magnitude << 1;
  atomicAdd(destination, (bits >> 31) != 0 ? 0ull - packed : packed);
}

DI void rrbk_resident_mailbox_add(float* mailbox, unsigned digit)
{
  // Use an integer atomic on the global representation of a float slot. Non-atomic users of
  // the slot exchange bits with __float_as_uint/__uint_as_float on either side of grid.sync().
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" : : "l"(mailbox), "r"(digit) : "memory");
}

DI unsigned rrbk_resident_digit(unsigned long long packed, unsigned phase)
{
  const long long units = static_cast<long long>(packed) >> 1;
  if (phase < 2) {
    return static_cast<unsigned>(units >> (phase * kResidentDigitBits)) & kResidentDigitMask;
  }

  // Sum the signed high terms normally, with six zero carry-protection bits for sticky flags.
  // The joint magnitude of the high terms before flag packing is < 2^23 + 32.
  const auto high = static_cast<unsigned>(units >> (2 * kResidentDigitBits));
  return (high << kResidentFlagBits) | static_cast<unsigned>(packed & 1ull);
}

DI float rrbk_resident_round(const unsigned* digits)
{
  if ((digits[2] & kResidentFlagMask) != 0) { return __uint_as_float(kResidentRetry); }

  // Normalize the three coefficients into one signed integer of at most 67 magnitude bits.
  constexpr int low_bits  = 2 * kResidentDigitBits;
  constexpr auto low_mask = (1ull << low_bits) - 1;
  const auto low_digits =
    digits[0] + (static_cast<unsigned long long>(digits[1]) << kResidentDigitBits);
  const long long upper = (static_cast<int>(digits[2]) >> kResidentFlagBits) +
                          static_cast<long long>(low_digits >> low_bits);
  auto low  = (static_cast<unsigned long long>(upper) << low_bits) | (low_digits & low_mask);
  auto high = static_cast<unsigned long long>(upper >> (64 - low_bits));
  if ((high | low) == 0) { return 0.0f; }
  const bool negative = upper < 0;
  if (negative) {
    high = 0ull - high - (low != 0);
    low  = 0ull - low;
  }

  // Any nonzero hot sum is a normal binary32. At most 43 low-word bits need rounding.
  const int leading = high != 0 ? 127 - __clzll(high) : 63 - __clzll(low);
  const int discard = leading - 23;
  auto exponent     = static_cast<unsigned>(leading + 127 - kResidentScale);
  unsigned significand;
  if (discard <= 0) {
    significand = static_cast<unsigned>(low << -discard);
  } else {
    significand          = static_cast<unsigned>((low >> discard) | (high << (64 - discard)));
    const auto midpoint  = 1ull << (discard - 1);
    const auto remainder = low & ((midpoint << 1) - 1);
    if (remainder > midpoint || (remainder == midpoint && (significand & 1u) != 0)) {
      ++significand;
    }
    if (significand == 0x1000000u) {
      significand >>= 1;
      ++exponent;
    }
  }
  const unsigned sign = negative ? 0x80000000u : 0u;
  return __uint_as_float(sign | (exponent << 23) | (significand & 0x7fffffu));
}

template <bool Vectorized, typename KeyIt, typename Weight>
RAFT_KERNEL rrbk_resident_clusters(const float* data,
                                   int64_t lda,
                                   KeyIt keys,
                                   const Weight* weights,
                                   int rows,
                                   unsigned total_keys,
                                   float* sums,
                                   const unsigned* route)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // A preceding stream-ordered kernel made this grid-wide decision.
  if ((*route & 1u) == 0) { return; }
  constexpr int Columns      = 4;
  constexpr unsigned kSlots  = ceildiv(kResidentMaxCells, kResidentGridThreads);
  auto grid                  = cooperative_groups::this_grid();
  auto cluster               = cooperative_groups::this_cluster();
  const unsigned rank        = cluster.block_rank();
  const unsigned cells       = total_keys * Columns;
  const unsigned stripe_size = ceildiv(cells, kResidentRanks);
  const unsigned thread      = blockIdx.x * blockDim.x + threadIdx.x;
  extern __shared__ __align__(16) unsigned char resident_storage[];
  auto* bins = reinterpret_cast<unsigned long long*>(resident_storage);
  for (unsigned i = threadIdx.x; i < stripe_size; i += blockDim.x) {
    bins[i] = 0ull;
  }
  for (unsigned i = thread; i < cells; i += kResidentGridThreads) {
    sums[i] = 0.0f;
  }
  cluster.sync();

  for (int row = thread; row < rows; row += kResidentGridThreads) {
    const auto key = static_cast<uint64_t>(keys[row]);
    if (key >= total_keys) { continue; }
    const auto at     = static_cast<int64_t>(row) * lda;
    const auto weight = weights != nullptr ? static_cast<float>(weights[row]) : 1.0f;
    float values[Columns];
    if constexpr (Vectorized) {
      const auto v = *reinterpret_cast<const float4*>(data + at);
      values[0]    = v.x;
      values[1]    = v.y;
      values[2]    = v.z;
      values[3]    = v.w;
    } else {
#pragma unroll
      for (int col = 0; col < Columns; ++col) {
        values[col] = static_cast<float>(data[at + col]);
      }
    }
#pragma unroll
    for (int col = 0; col < Columns; ++col) {
      const unsigned cell = static_cast<unsigned>(key) * Columns + col;
      const unsigned i    = cell / kResidentRanks;
      // Each group of eight consecutive cells occupies distinct ranks. Rotate the rank
      // within successive groups so the same column of neighboring keys also spreads.
      const unsigned owner = (cell + i) % kResidentRanks;
      auto* target         = cluster.map_shared_rank(bins, owner) + i;
      rrbk_resident_add_product(target, __fmul_rn(values[col], weight));
    }
  }
  cluster.sync();
  grid.sync();

  unsigned digits[kSlots][kResidentDigits];
#pragma unroll
  for (unsigned phase = 0; phase < kResidentDigits; ++phase) {
    for (unsigned i = threadIdx.x; i < stripe_size; i += blockDim.x) {
      const unsigned cell =
        i * kResidentRanks + (rank + kResidentRanks - (i % kResidentRanks)) % kResidentRanks;
      if (cell >= cells) { continue; }
      const auto digit = rrbk_resident_digit(bins[i], phase);
      if (digit != 0) { rrbk_resident_mailbox_add(sums + cell, digit); }
    }
    grid.sync();

#pragma unroll
    for (unsigned slot = 0; slot < kSlots; ++slot) {
      const auto cell = thread + slot * kResidentGridThreads;
      if (cell < cells) {
        digits[slot][phase] = __float_as_uint(sums[cell]);
        if (phase + 1 < kResidentDigits) { sums[cell] = 0.0f; }
      }
    }
    if (phase + 1 < kResidentDigits) { grid.sync(); }
  }

#pragma unroll
  for (unsigned slot = 0; slot < kSlots; ++slot) {
    const auto cell = thread + slot * kResidentGridThreads;
    if (cell < cells) { sums[cell] = rrbk_resident_round(digits[slot]); }
  }
#endif
}

#if CUDART_VERSION >= 12040
inline bool rrbk_resident_launch_available(cudaError_t status)
{
  if (status == cudaErrorInvalidConfiguration || status == cudaErrorNotSupported ||
      status == cudaErrorInvalidDeviceFunction || status == cudaErrorCooperativeLaunchTooLarge ||
      status == cudaErrorInvalidClusterSize) {
    if (cudaPeekAtLastError() == status) { (void)cudaGetLastError(); }
    return false;
  }
  RAFT_CUDA_TRY(status);
  return true;
}

#endif

constexpr unsigned kHybridSample = 1024;
constexpr unsigned kHybridCutoff = 128;
// Use the same block size as the portable plane scatter and finish.
constexpr unsigned threads = 256;
static_assert(kHybridSample % threads == 0);

DI unsigned hybrid_sample_row(unsigned position, unsigned rows)
{
  return (2 * position + 1) * rows / (2 * kHybridSample);
}

template <typename KeyIt>
DI unsigned count_sample_duplicates(KeyIt keys, unsigned rows, unsigned key_count)
{
  constexpr unsigned items = kHybridSample / threads;
  using sort_type          = cub::BlockRadixSort<unsigned, threads, items>;
  using reduce_type        = cub::BlockReduce<unsigned, threads>;
  __shared__ typename sort_type::TempStorage sorter;
  __shared__ typename reduce_type::TempStorage reducer;
  __shared__ unsigned sorted[kHybridSample];
  unsigned labels[items];
#pragma unroll
  for (unsigned item = 0; item < items; ++item) {
    const auto position = threadIdx.x * items + item;
    const auto key      = static_cast<uint64_t>(keys[hybrid_sample_row(position, rows)]);
    labels[item]        = key < key_count ? static_cast<unsigned>(key) : ~0u;
  }
  // For the routed key range, fourteen bits sort any label before the invalid sentinel.
  sort_type(sorter).SortBlockedToStriped(labels, 0, 14);
#pragma unroll
  for (unsigned item = 0; item < items; ++item) {
    sorted[threadIdx.x + item * threads] = labels[item];
  }
  __syncthreads();
  unsigned duplicates = 0;
#pragma unroll
  for (unsigned item = 0; item < items; ++item) {
    const unsigned index = threadIdx.x + item * threads;
    duplicates += index > 0 && sorted[index] < key_count && sorted[index] == sorted[index - 1];
  }
  return reduce_type(reducer).Sum(duplicates);
}

template <typename KeyIt>
RAFT_KERNEL initialize_hybrid(KeyIt keys,
                              unsigned rows,
                              unsigned key_count,
                              double* primary,
                              double* residual,
                              unsigned* flags,
                              unsigned* route,
                              bool classify)
{
  const unsigned cells  = key_count * 4;
  const unsigned words  = (cells + 31) / 32;
  const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned step   = gridDim.x * blockDim.x;
  for (unsigned i = thread; i < cells; i += step) {
    primary[i]  = 0.0;
    residual[i] = 0.0;
  }
  for (unsigned i = thread; i < words; i += step) {
    flags[i] = 0;
  }
  if (blockIdx.x == 0) {
    const unsigned duplicates = classify ? count_sample_duplicates(keys, rows, key_count) : 0;
    if (threadIdx.x == 0) { *route = (duplicates << 1) | (duplicates >= kHybridCutoff); }
  }
}

inline bool can_try_resident(cudaStream_t stream)
{
#if CUDART_VERSION >= 12040
  cudaStreamCaptureStatus capture{};
  RAFT_CUDA_TRY(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone) { return false; }
  int device;
  int cluster;
  int cooperative;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&cluster, cudaDevAttrClusterLaunch, device));
  if (cluster == 0) { return false; }
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
  return cooperative != 0;
#else
  return false;
#endif
}

template <bool Vectorized, typename KeyIt, typename Weight>
bool launch_resident(const float* data,
                     int64_t stride,
                     KeyIt keys,
                     const Weight* weights,
                     unsigned rows,
                     unsigned key_count,
                     const unsigned* route,
                     float* output,
                     cudaStream_t stream)
{
#if CUDART_VERSION >= 12040
  constexpr auto kernel      = rrbk_resident_clusters<Vectorized, KeyIt, Weight>;
  const auto* kernel_pointer = reinterpret_cast<const void*>(kernel);
  cudaFuncAttributes attributes{};
  if (!rrbk_resident_launch_available(cudaFuncGetAttributes(&attributes, kernel_pointer)) ||
      attributes.ptxVersion < 90 || attributes.binaryVersion < 90) {
    return false;
  }
  cudaLaunchAttribute layout{};
  layout.id               = cudaLaunchAttributeClusterDimension;
  layout.val.clusterDim.x = kResidentRanks;
  layout.val.clusterDim.y = layout.val.clusterDim.z = 1;
  cudaLaunchAttribute attributes_list[]             = {layout, raft::cooperative()};
  cudaLaunchConfig_t config{};
  config.gridDim          = dim3(kResidentGroups * kResidentRanks);
  config.blockDim         = dim3(kResidentThreads);
  config.dynamicSmemBytes = sizeof(unsigned long long) * ceildiv(key_count * 4, kResidentRanks);
  config.stream           = stream;
  config.attrs            = attributes_list;
  config.numAttrs         = 2;
  if (config.dynamicSmemBytes > static_cast<size_t>(attributes.maxDynamicSharedSizeBytes)) {
    return false;
  }
  int available = 0;
  if (!rrbk_resident_launch_available(
        cudaOccupancyMaxActiveClusters(&available, kernel_pointer, &config)) ||
      available < static_cast<int>(kResidentGroups)) {
    return false;
  }
  return rrbk_resident_launch_available(cudaLaunchKernelEx(&config,
                                                           kernel,
                                                           data,
                                                           stride,
                                                           keys,
                                                           weights,
                                                           static_cast<int>(rows),
                                                           key_count,
                                                           output,
                                                           route));
#else
  return false;
#endif
}

}  // namespace raft::linalg::detail::rrbk_fp_two_plane
