/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_workspace.cuh"

#include "reduce_rows_by_key_fixed_residual.cuh"

#include <rmm/device_buffer.hpp>

#include <cooperative_groups.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace raft::linalg::detail::rrbk_add52_three_limb {
namespace exact = rrbk_exact_double;
using exact::digit_t;

constexpr int kThreads = 256;
constexpr int kBandKeys = 128;
constexpr int kReplayCells = 64;
constexpr digit_t kReplay = 1;
constexpr int kLowFraction = 92;
constexpr int kMiddleFraction = 52;
constexpr int kRadixBits = kLowFraction - kMiddleFraction;
constexpr int kMaxExponent = 39;
static_assert(exact::kMaxRows < (1 << 22));
static_assert(kMaxExponent + 1 + kLowFraction + 22 < 4 * exact::kDigitBits);

struct word_parts {
  digit_t middle = 0;
  digit_t low = 0;
  long long outer = 0;
};

__device__ __forceinline__ bool encode(digit_t bits, word_parts& terms)
{
  const auto abs = bits & ~exact::kSign;
  const bool negative = (bits & exact::kSign) != 0;
  const int exponent = exact::exponent_of(abs) - 1023;
  if (exponent > kMaxExponent || exponent < -kLowFraction) { return abs == 0; }
  const auto mantissa = (abs & exact::kFraction) | (digit_t{1} << 52);
  digit_t middle, below = 0, above = 0;
  if (exponent >= 0) {
    middle = mantissa << exponent;
    above = exponent == 0 ? 0 : mantissa >> (64 - exponent);
  } else if (exponent >= -kRadixBits) {
    const int cut = -exponent;
    middle = mantissa >> cut;
    below = (mantissa - (middle << cut)) << (kRadixBits - cut);
  } else {
    const int cut = -exponent - kRadixBits;
    below = mantissa >> cut;
    if ((below << cut) != mantissa) { return false; }
    middle = 0;
  }
  // Decode the unsigned middle bits as a signed word. A positive middle
  // word with its sign bit set borrows one unit from the next limb. A
  // negative word has the converse carry, except for exact signed min.
  terms.middle = negative ? digit_t{0} - middle : middle;
  terms.low = negative ? digit_t{0} - (below << 1) : below << 1;
  terms.outer = negative ? -static_cast<long long>(above) - (middle > exact::kSign)
                         : static_cast<long long>(above) + (middle >= exact::kSign);
  return true;
}

__device__ __forceinline__ void deposit(double* output, digit_t* low, digit_t* outer,
                                         digit_t bits)
{
  word_parts parts;
  if (!encode(bits, parts)) {
    asm volatile("red.relaxed.gpu.global.or.b64 [%0], 1;" : : "l"(low) : "memory");
    return;
  }
  if (parts.middle != 0) {
    digit_t previous;
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(previous) : "l"(output), "l"(parts.middle) : "memory");
    const auto after = previous + parts.middle;
    if (((previous ^ after) & (parts.middle ^ after) & exact::kSign) != 0) {
      parts.outer += (previous & exact::kSign) ? -1 : 1;
    }
  }
  if (parts.low != 0) {
    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"
                 : : "l"(low), "l"(parts.low) : "memory");
  }
  if (parts.outer != 0) {
    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"
                 : : "l"(outer), "l"(static_cast<digit_t>(parts.outer)) : "memory");
  }
}

template <int Columns, typename KeyIt>
RAFT_KERNEL scatter(const double* matrix, int64_t lda, KeyIt keys, int rows,
                    unsigned keys_count, double* output, digit_t* low, digit_t* outer)
{
  const auto n = static_cast<unsigned>(rows) * Columns;
  for (unsigned item = blockIdx.x * blockDim.x + threadIdx.x; item < n;
       item += gridDim.x * blockDim.x) {
    const unsigned row = item / Columns;
    const unsigned col = item % Columns;
    const auto key = static_cast<uint64_t>(keys[row]);
    if (key >= keys_count) { continue; }
    const auto bits = exact::bits_of(matrix[static_cast<int64_t>(row) * lda + col]);
    if ((bits & ~exact::kSign) == 0) { continue; }
    const auto cell = static_cast<unsigned>(key) * Columns + col;
    deposit(output + cell, low + cell, outer + cell, bits);
  }
}

__device__ __forceinline__ void finalize_cell(double* output, digit_t raw_low,
                                                 digit_t raw_outer)
{
  const auto high = static_cast<long long>(exact::bits_of(*output));
  const auto low = static_cast<long long>(raw_low) >> 1;
  const auto outer = static_cast<long long>(raw_outer);
  if (low == 0 && outer == 0) {
    *output = __ll2double_rn(high) * 0x1p-52;
  } else {
    digit_t digits[4]{};
    exact::inject_hot(static_cast<digit_t>(low), 0, digits);
    exact::inject_hot(static_cast<digit_t>(high), kRadixBits, digits);
    exact::inject_hot(static_cast<digit_t>(outer), kRadixBits + 64, digits);
    *output = exact::round_bins<4>(digits, 1074 - kLowFraction);
  }
}

// Keep small replays on the original path. A dense band first measures a
// separate exponent window per cell. Most ordinary binary64 inputs fit four
// exact limbs, so all such cells can replay in one scan of the input labels.
template <int Columns, typename KeyIt>
RAFT_KERNEL finish_windowed(const double* matrix,
                            int64_t lda,
                            KeyIt keys,
                            int rows,
                            int key_count,
                            double* output, const digit_t* lows, const digit_t* outers)
{
  constexpr int kCells = kBandKeys * Columns;
  constexpr int kWindowBins = 4;
  constexpr int kInputBits = 53;
  constexpr int kRowHeadroom = 22;
  static_assert(exact::kMaxRows <= (1 << kRowHeadroom));
  const int first = blockIdx.x * kBandKeys;
  const int keys_here = min(key_count - first, int{kBandKeys});
  const int cells_here = keys_here * Columns;
  auto* band_output = output + static_cast<int64_t>(first) * Columns;
  __shared__ unsigned short replay_cells[kCells];
  __shared__ short replay_index[kCells];
  __shared__ unsigned replay_count;
  __shared__ unsigned broad_count;
  __shared__ int origin[kCells];
  __shared__ int largest[kCells];
  union Digits {
    digit_t narrow[kCells][kWindowBins];
    digit_t broad[kReplayCells][exact::kFullBins];
  };
  __shared__ Digits digits;
  __shared__ unsigned special[kCells];
  if (threadIdx.x == 0) { replay_count = 0; }
  __syncthreads();
  for (int cell = threadIdx.x; cell < cells_here; cell += kThreads) {
    const auto word = lows[first * Columns + cell];
    if ((word & kReplay) != 0) {
      const auto rank = atomicAdd(&replay_count, 1u);
      replay_cells[rank] = cell;
      replay_index[cell] = rank;
    } else {
      replay_index[cell] = -1;
      finalize_cell(band_output + cell, word, outers[first * Columns + cell]);
    }
  }
  __syncthreads();
  // For two full-width scans, the window pass has equal label traffic and more
  // shared operations; reserve it for bands that would scan at least thrice.
  if (replay_count > 2 * kReplayCells) {
    if (threadIdx.x == 0) { broad_count = 0; }
    for (int cell = threadIdx.x; cell < cells_here; cell += kThreads) {
      origin[cell] = 2047;
      largest[cell] = 0;
      special[cell] = 0;
    }
    __syncthreads();
    for (int row = threadIdx.x; row < rows; row += kThreads) {
      const auto key = static_cast<uint64_t>(keys[row]) - first;
      if (key >= static_cast<uint64_t>(keys_here)) { continue; }
#pragma unroll
      for (int col = 0; col < Columns; ++col) {
        const auto cell = key * Columns + col;
        if (replay_index[cell] < 0) { continue; }
        const auto bits = exact::bits_of(matrix[static_cast<int64_t>(row) * lda + col]);
        const auto magnitude = bits & ~exact::kSign;
        if (magnitude != 0 && magnitude < exact::kInfinity) {
          const int shift = max(0, exact::exponent_of(magnitude) - 1);
          atomicMin(&origin[cell], shift);
          atomicMax(&largest[cell], shift);
        }
      }
    }
    __syncthreads();
    for (int cell = threadIdx.x; cell < cells_here; cell += kThreads) {
      const bool flagged = replay_index[cell] >= 0;
      if (origin[cell] == 2047) { origin[cell] = 0; }
      const bool wide = largest[cell] - origin[cell] + kInputBits + kRowHeadroom >
                        kWindowBins * exact::kDigitBits;
      if (wide && flagged) {
        const auto rank = atomicAdd(&broad_count, 1u);
        replay_cells[rank] = cell;
        replay_index[cell] = rank;
      } else {
        replay_index[cell] = -1;
      }
      if (!flagged || wide) {
        origin[cell] = -1;
      } else {
#pragma unroll
        for (int i = 0; i < kWindowBins; ++i) { digits.narrow[cell][i] = 0; }
      }
    }
    __syncthreads();
    if (broad_count < replay_count) {
      for (int row = threadIdx.x; row < rows; row += kThreads) {
        const auto key = static_cast<uint64_t>(keys[row]) - first;
        if (key >= static_cast<uint64_t>(keys_here)) { continue; }
#pragma unroll
        for (int col = 0; col < Columns; ++col) {
          const auto cell = key * Columns + col;
          const int base = origin[cell];
          if (base < 0) { continue; }
          const auto bits = exact::bits_of(matrix[static_cast<int64_t>(row) * lda + col]);
          // Either sign of zero has no digits. Skipping it also avoids a
          // negative offset when all nonzero values in this cell are normal.
          if ((bits & ~exact::kSign) != 0) {
            const auto flags = exact::add_product(bits, [&](int index, digit_t value) {
              atomicAdd(&digits.narrow[cell][index], value);
            }, -base);
            if (flags != 0) { atomicOr(special + cell, flags); }
          }
        }
      }
      __syncthreads();
      for (int cell = threadIdx.x; cell < cells_here; cell += kThreads) {
        if (origin[cell] >= 0) {
          const auto flags = special[cell];
          const auto value = flags == 0 ? exact::round_bins<kWindowBins>(digits.narrow[cell], origin[cell])
                                        : 0.0;
          rrbk_fixed_residual::commit<true>(band_output + cell, value, flags);
        }
      }
      __syncthreads();
    }
  } else {
    if (threadIdx.x == 0) { broad_count = replay_count; }
    __syncthreads();
  }
  // Outlier windows retain the inherited full exponent range with the same bits.
  for (int begin = 0; begin < static_cast<int>(broad_count); begin += kReplayCells) {
    const int active = min(static_cast<int>(broad_count) - begin, int{kReplayCells});
    exact::accumulate_replay_tile<Columns, false, exact::kFullBins, kThreads>(
      matrix, lda, keys, static_cast<const double*>(nullptr), rows, first, keys_here, active,
      digits.broad, special, [&](int key, int col) { return replay_index[key * Columns + col] - begin; });
    if (threadIdx.x < active) {
      rrbk_fixed_residual::finish_exact<true, exact::kFullBins, 0>(
        band_output + replay_cells[begin + threadIdx.x], digits.broad[threadIdx.x], special[threadIdx.x]);
    }
    __syncthreads();
  }
}

// One cluster owns all cells of a key band. Its ranks scan disjoint row
// stripes, depositing exact digits directly in the owner's shared memory.
constexpr int kDsmRanks = 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ unsigned load_cluster_word(const unsigned* word)
{
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(word));
  unsigned value;
  asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(value) : "r"(address) : "memory");
  return value;
}

__device__ __forceinline__ void cluster_digit_add(digit_t* word, digit_t value)
{
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(word));
  digit_t discard;
  asm volatile("atom.relaxed.cluster.shared::cluster.add.u64 %0, [%1], %2;"
               : "=l"(discard) : "r"(address), "l"(value) : "memory");
  (void)discard;
}

__device__ __forceinline__ void cluster_special_or(unsigned* word, unsigned value)
{
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(word));
  unsigned discard;
  asm volatile("atom.relaxed.cluster.shared::cluster.or.b32 %0, [%1], %2;"
               : "=r"(discard) : "r"(address), "r"(value) : "memory");
  (void)discard;
}
#endif

template <int Columns, int BandKeys, typename KeyIt>
RAFT_KERNEL finish_dsm(const double* matrix, int64_t lda, KeyIt keys, int rows,
                       int key_count, double* output,
                       const digit_t* lows, const digit_t* outers)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int kLocalCells = BandKeys * Columns / kDsmRanks;
  static_assert(BandKeys % kDsmRanks == 0);
  auto cluster = cooperative_groups::this_cluster();
  const int rank = cluster.block_rank();
  const int first_key = blockIdx.x / kDsmRanks * BandKeys;
  const int keys_here = min(key_count - first_key, int{BandKeys});
  const int first_cell = rank * kLocalCells;
  __shared__ unsigned active[kLocalCells];
  __shared__ unsigned special[kLocalCells];
  __shared__ unsigned local_has_replay;
  __shared__ unsigned cluster_has_replay;
  extern __shared__ __align__(16) unsigned char rrbk_add52_dsm_bytes[];
  auto* digits = reinterpret_cast<digit_t*>(rrbk_add52_dsm_bytes);
  auto* band_output = output + static_cast<int64_t>(first_key) * Columns;
  bool needs = false;
  for (int cell = threadIdx.x; cell < kLocalCells; cell += blockDim.x) {
    bool replay = false;
    if (first_cell + cell < keys_here * Columns) {
      const auto word = lows[first_key * Columns + first_cell + cell];
      replay = (word & kReplay) != 0;
      if (!replay) {
        finalize_cell(band_output + first_cell + cell, word,
                      outers[first_key * Columns + first_cell + cell]);
      }
    }
    active[cell] = replay;
    special[cell] = 0;
    needs |= replay;
  }
  const bool owned_replay = __syncthreads_or(needs);
  if (threadIdx.x == 0) { local_has_replay = owned_replay; }
  cluster.sync();
  if (threadIdx.x == 0) {
    unsigned any = 0;
#pragma unroll
    for (int peer = 0; peer < kDsmRanks; ++peer) {
      any |= load_cluster_word(cluster.map_shared_rank(&local_has_replay, peer));
    }
    cluster_has_replay = any;
  }
  // Every rank must finish checking its peers before an empty one can exit.
  cluster.sync();
  if (!cluster_has_replay) { return; }
  for (int index = threadIdx.x; index < kLocalCells * exact::kFullBins; index += blockDim.x) {
    if (active[index / exact::kFullBins]) { digits[index] = 0; }
  }
  cluster.sync();
  const unsigned start = rank * blockDim.x + threadIdx.x;
  const unsigned stride = kDsmRanks * blockDim.x;
  for (unsigned row = start; row < static_cast<unsigned>(rows); row += stride) {
    const auto key = static_cast<uint64_t>(keys[row]) - first_key;
    if (key >= static_cast<uint64_t>(keys_here)) { continue; }
    // All columns of a key share one owner, including the partial final band.
    const int owner = key / (BandKeys / kDsmRanks);
    const int begin = (key % (BandKeys / kDsmRanks)) * Columns;
    const auto* owner_active = cluster.map_shared_rank(active, owner);
#pragma unroll
    for (int col = 0; col < Columns; ++col) {
      const int slot = begin + col;
      if (!load_cluster_word(owner_active + slot)) { continue; }
      auto* owner_digits = cluster.map_shared_rank(digits, owner) + slot * exact::kFullBins;
      const auto bits = exact::bits_of(matrix[static_cast<int64_t>(row) * lda + col]);
      const unsigned flags = exact::add_product(bits, [&](int index, digit_t value) {
        cluster_digit_add(owner_digits + index, value);
      });
      if (flags != 0) { cluster_special_or(cluster.map_shared_rank(special, owner) + slot, flags); }
    }
  }
  // All remote accesses are finished before any rank normalizes or exits.
  cluster.sync();
  for (int cell = threadIdx.x; cell < kLocalCells; cell += blockDim.x) {
    if (active[cell]) {
      rrbk_fixed_residual::finish_exact<true, exact::kFullBins, 0>(
        band_output + first_cell + cell, digits + cell * exact::kFullBins, special[cell]);
    }
  }
#endif
}

inline bool dsm_available(cudaError_t status)
{
  if (status == cudaSuccess) { return true; }
  if (status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice ||
      status == cudaErrorInvalidValue || status == cudaErrorInvalidConfiguration ||
      status == cudaErrorInvalidClusterSize || status == cudaErrorLaunchOutOfResources ||
      status == cudaErrorNotSupported) {
    if (cudaPeekAtLastError() == status) { (void)cudaGetLastError(); }
    return false;
  }
  RAFT_CUDA_TRY(status);
  return false;
}

template <int Columns, int BandKeys, typename KeyIt>
bool try_finish_dsm(const double* matrix, int64_t lda, KeyIt keys, int rows,
                    int key_count, double* output, const digit_t* lows,
                    const digit_t* outers, cudaStream_t stream)
{
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  int device = 0, cluster_launch = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&cluster_launch, cudaDevAttrClusterLaunch, device));
  if (!cluster_launch) { return false; }

  const auto kernel = finish_dsm<Columns, BandKeys, KeyIt>;
  const auto* pointer = reinterpret_cast<const void*>(kernel);
  cudaFuncAttributes attrs{};
  if (!dsm_available(cudaFuncGetAttributes(&attrs, pointer)) || attrs.binaryVersion < 90 ||
      attrs.ptxVersion < 90) {
    return false;
  }
  constexpr auto shared = BandKeys * Columns / kDsmRanks * exact::kFullBins * sizeof(digit_t);
  int max_shared = 0;
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  if (max_shared < 0 || shared + attrs.sharedSizeBytes > static_cast<std::size_t>(max_shared)) {
    return false;
  }
  if (attrs.maxDynamicSharedSizeBytes < static_cast<int>(shared) &&
      !dsm_available(cudaFuncSetAttribute(pointer, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(shared)))) {
    return false;
  }

  cudaLaunchAttribute dimension{};
  dimension.id = cudaLaunchAttributeClusterDimension;
  dimension.val.clusterDim = {kDsmRanks, 1, 1};
  cudaLaunchConfig_t config{};
  config.gridDim = dim3((key_count + BandKeys - 1) / BandKeys * kDsmRanks);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = shared;
  config.stream = stream;
  config.attrs = &dimension;
  config.numAttrs = 1;
  // Eight CTAs are portable where device/GPC/partition resources allow them.
  // cudaLaunchKernelEx validates the explicit layout before enqueuing it.
  return dsm_available(cudaLaunchKernelEx(&config, kernel, matrix, lda, keys, rows, key_count, output, lows, outers));
#else
  return false;
#endif
}


inline std::size_t workspace_bytes(int64_t lda,
                                   int64_t rows,
                                   int64_t columns,
                                   int64_t key_count,
                                   bool reset_sums)
{
  constexpr auto max_offset =
    std::numeric_limits<std::ptrdiff_t>::max() / static_cast<int64_t>(sizeof(double));
  if (!reset_sums || rows < 262'144 || rows > exact::kMaxRows ||
      key_count < 512 || key_count > 16'384 || (columns != 1 && columns != 4) || lda < columns ||
      lda > (max_offset - (columns - 1)) / (rows - 1)) {
    return 0;
  }
  return key_count * columns * 2 * sizeof(digit_t);
}

template <typename KeyIt, typename Weight, typename Workspace = rrbk_no_caller_workspace>
bool try_reduce(const double* matrix,
                int64_t lda,
                KeyIt keys,
                const Weight* weights,
                int64_t rows,
                int64_t columns,
                int64_t key_count,
                double* output,
                cudaStream_t stream,
                bool reset,
                bool dry_run,
                Workspace workspace = {})
{
  const auto bytes = workspace_bytes(lda, rows, columns, key_count, reset);
  if (weights != nullptr || bytes == 0 || reinterpret_cast<std::uintptr_t>(output) % alignof(digit_t) != 0) { return false; }
  const int n = static_cast<int>(rows);
  const int count = static_cast<int>(key_count);
  const auto cells = count * columns;
  rrbk_with_temporary_storage(bytes, stream, dry_run, workspace, [&](void* memory) {
    auto* low = static_cast<digit_t*>(memory);
    auto* outer = low + cells;
    RAFT_CUDA_TRY(cudaMemsetAsync(memory, 0, bytes, stream));

    cudaStreamCaptureStatus capture{};
    RAFT_CUDA_TRY(cudaStreamIsCapturing(stream, &capture));
    const auto launch = [&]<int Columns>() {
      // The public reset clears the output used as the signed q52 middle word.
      const int blocks = std::min((n * Columns + kThreads - 1) / kThreads, 8192);
      scatter<Columns><<<blocks, kThreads, 0, stream>>>(
        matrix, lda, keys, n, static_cast<unsigned>(count), output, low, outer);
      RAFT_CUDA_TRY(cudaPeekAtLastError());

      if (capture == cudaStreamCaptureStatusNone) {
        constexpr int kSmall = Columns == 1 ? 128 : 64;
        const bool launched =
          count <= 2048 ? try_finish_dsm<Columns, kSmall>(
                            matrix, lda, keys, n, count, output, low, outer, stream)
                        : try_finish_dsm<Columns, 256>(
                            matrix, lda, keys, n, count, output, low, outer, stream);
        if (launched) { return; }
      }
      finish_windowed<Columns><<<(count + kBandKeys - 1) / kBandKeys, kThreads, 0, stream>>>(
        matrix, lda, keys, n, count, output, low, outer);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    };
    if (columns == 1) { launch.template operator()<1>(); }
    else { launch.template operator()<4>(); }
  });
  return true;
}

}  // namespace raft::linalg::detail::rrbk_add52_three_limb
