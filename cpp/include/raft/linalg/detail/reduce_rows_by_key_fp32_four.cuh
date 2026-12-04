/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_fp32_exact.cuh"
#include "reduce_rows_by_key_fp32_resident.cuh"
#include "reduce_rows_by_key_workspace.cuh"

#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

namespace raft::linalg::detail::rrbk_fp_two_plane {
constexpr unsigned band_cells = 256;
using integer                 = unsigned long long;

template <bool Weighted, class Weight>
DI float product(float input, const Weight* weights, unsigned row)
{
  if constexpr (Weighted) { return __fmul_rn(input, static_cast<float>(weights[row])); }
  return input;
}

DI void add_plane(double* slot, double value)
{
  asm volatile("red.relaxed.gpu.global.add.f64 [%0], %1;" : : "l"(slot), "d"(value) : "memory");
}

template <bool Routed>
DI void deposit(
  float v, double* primary, double* residual, unsigned site, unsigned* flags, float* output)
{
  const auto magnitude = __float_as_uint(v) & 0x7fffffffu;
  if (magnitude == 0) { return; }
  if (magnitude >= 0x3b000000u && magnitude < 0x40000000u) {
    // A binary32 value of magnitude at least 2^-9 and below 2 lies on q32.
    add_plane(primary, static_cast<double>(v));
    return;
  }
  // A nonzero magnitude below 2^-64 cannot lie on either lattice.
  if (magnitude >= 0x1f800000u && magnitude < 0x3b000000u) {
    const auto value  = static_cast<double>(v);
    const double high = __int2double_rn(__float2int_rn(v * 0x1p32f)) * 0x1p-32;
    const double low  = __dsub_rn(value, high);
    // The subtraction has no rounding: high is zero, or the two operands
    // have the same sign and are within a factor of two. |low| <= 2^-33.
    const double units = low * 0x1p64;
    if (units == __ll2double_rn(__double2ll_rn(units))) {
      if (high != 0.0) { add_plane(primary, high); }
      if (low != 0.0) { add_plane(residual, low); }
      return;
    }
  }
  // A marked cell is recomputed from all rounded products.
  if constexpr (Routed) {
    const auto mask = 1u << (site % 32);
    asm volatile("red.relaxed.gpu.global.or.b32 [%0], %1;"
                 :
                 : "l"(flags + site / 32), "r"(mask)
                 : "memory");
  } else {
    asm volatile("red.relaxed.gpu.global.or.b32 [%0], 1;" : : "l"(output + site) : "memory");
  }
}

DI float finish_planes(double primary, double residual)
{
  if (residual == 0.0) { return __double2float_rn(primary); }
  const double down = __dadd_rd(primary, residual);
  const double up   = __dadd_ru(primary, residual);
  if (down == up) { return __double2float_rn(down == 0.0 ? 0.0 : down); }
  // An FP32 midpoint has an even FP64 significand. An inexact FP64
  // addition rounded toward the odd endpoint cannot land on that midpoint
  // or cross it, so the final RN conversion rounds the exact sum once.
  const auto odd = (__double_as_longlong(down) & 1) ? down : up;
  return __double2float_rn(odd);
}

constexpr unsigned sampled_buckets = 256;
constexpr unsigned sampled_planes  = 8;
DI unsigned sampled_bucket(unsigned key) { return (key * 0x9e3779b1u) >> 24; }

// A tag chooses storage only. Bounded q32 partials can be combined in any order.
template <class KeyIt>
RAFT_KERNEL initialize_sampled(KeyIt keys,
                               unsigned rows,
                               unsigned key_count,
                               unsigned value_words,
                               unsigned flag_words,
                               double* values,
                               unsigned* flags,
                               unsigned* tags)
{
  const unsigned t = threadIdx.x;
  if (blockIdx.x == 0) {
    __shared__ unsigned first[sampled_buckets], sample[threads];
    const unsigned row = ((2 * t + 1) * rows) / (2 * threads);
    const auto label   = static_cast<uint64_t>(keys[row]);
    const unsigned key = label < key_count ? static_cast<unsigned>(label) : key_count;
    if (t < sampled_buckets) { first[t] = threads; }
    sample[t] = key;
    __syncthreads();
    if (key < key_count) { atomicMin(first + sampled_bucket(key), t); }
    const unsigned peers = __match_any_sync(0xffffffffu, key);
    const int repeated   = __syncthreads_count(key < key_count && __popc(peers) >= 3);
    if (t < sampled_buckets) { tags[t] = first[t] == threads ? key_count : sample[first[t]]; }
    if (t == 0) { tags[sampled_buckets] = repeated >= 8; }
  }
  const unsigned start = blockIdx.x * threads + t, step = gridDim.x * threads;
  for (unsigned i = start; i < value_words; i += step) {
    values[i] = 0;
  }
  for (unsigned i = start; i < flag_words; i += step) {
    flags[i] = 0;
  }
}

template <bool Weighted, bool Routed, class KeyIt, class Weight, bool Sampled = false>
RAFT_KERNEL scatter(const float* data,
                    int64_t stride,
                    KeyIt keys,
                    const Weight* weights,
                    unsigned rows,
                    unsigned key_count,
                    double* primary,
                    double* residual,
                    unsigned* flags,
                    float* output,
                    const unsigned* route,
                    double* hot = nullptr)
{
  if constexpr (Routed && !Sampled) {
    if ((*route & 1u) != 0) { return; }
  }
  const bool skew = Sampled && route[sampled_buckets] != 0;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * 4;
       i += gridDim.x * blockDim.x) {
    const unsigned row = i / 4;
    const unsigned col = i % 4;
    const auto key     = static_cast<uint64_t>(keys[row]);
    if (key >= key_count) { continue; }
    const unsigned site = static_cast<unsigned>(key) * 4 + col;
    auto* destination   = primary + site;
    if constexpr (Sampled) {
      if (skew) {
        const auto slot = sampled_bucket(static_cast<unsigned>(key));
        if (route[slot] == key) {
          destination = hot + (slot * sampled_planes + (row & (sampled_planes - 1))) * 4 + col;
        }
      }
    }
    deposit<Routed>(product<Weighted>(data[row * stride + col], weights, row),
                    destination,
                    residual + site,
                    site,
                    flags,
                    output);
  }
}

template <int Columns, bool Weighted, bool Routed, class KeyIt, class Weight, bool Sampled = false>
RAFT_KERNEL finish(const float* data,
                   int64_t stride,
                   KeyIt keys,
                   const Weight* weights,
                   unsigned rows,
                   unsigned key_count,
                   const double* primary,
                   const double* residual,
                   const unsigned* flags,
                   rrbk_bins_plan plan,
                   float* output,
                   const unsigned* route,
                   const double* hot = nullptr)
{
  const bool resident          = Routed && !Sampled && (*route & 1u) != 0;
  const unsigned tid           = threadIdx.x;
  constexpr unsigned band_keys = band_cells / Columns;
  const unsigned first         = blockIdx.x * band_keys;
  const unsigned count         = min(band_keys, key_count - first);
  const unsigned offset        = first * Columns + tid;
  __shared__ bool redo[band_cells];
  if constexpr (Routed) {
    redo[tid] =
      tid < count * Columns && (resident ? __float_as_uint(output[offset]) == kResidentRetry
                                         : (flags[offset / 32] & (1u << (offset % 32))) != 0);
  } else {
    redo[tid] = tid < count * Columns && __float_as_uint(output[offset]) != 0;
  }
  if (!resident && tid < count * Columns && !redo[tid]) {
    // Every primary prefix uses at most 2^53 q32 units. Every residual
    // prefix uses at most 2^51 q64 units. Both sums are exact in binary64.
    double high = primary[offset];
    if constexpr (Sampled) {
      const unsigned key = offset / Columns, slot = sampled_bucket(key);
      if (route[sampled_buckets] && route[slot] == key) {
        for (unsigned plane = 0; plane < sampled_planes; ++plane) {
          high += hot[(slot * sampled_planes + plane) * Columns + offset % Columns];
        }
      }
    }
    output[offset] = finish_planes(high, residual[offset]);
  }
  if (!__syncthreads_or(redo[tid])) { return; }
  extern __shared__ integer bins[];
  for (unsigned j = tid; j < band_cells * plan.nbins; j += threads) {
    bins[j] = 0;
  }
  __syncthreads();
  for (unsigned row = tid; row < rows; row += threads) {
    const auto key = static_cast<uint64_t>(keys[row]) - first;
    if (key >= count) { continue; }
    for (unsigned col = 0; col < Columns; ++col) {
      const unsigned slot = static_cast<unsigned>(key) * Columns + col;
      if (!redo[slot]) { continue; }
      const float v = product<Weighted>(data[row * stride + col], weights, row);
      rrbk_add_bin(v, bins + slot, band_cells, static_cast<unsigned*>(nullptr), slot, plan);
    }
  }
  __syncthreads();
  if (redo[tid]) {
    integer raw[16];
    for (int i = 0; i < plan.nbins - 1; ++i) {
      raw[i] = bins[i * band_cells + tid];
    }
    const auto last     = bins[(plan.nbins - 1) * band_cells + tid];
    raw[plan.nbins - 1] = static_cast<integer>(static_cast<long long>(last) >> 3);
    output[offset]      = rrbk_compact_finish_raw(raw, last & 7u, 0.0f, plan);
  }
}

struct workspace_plan {
  std::size_t bytes = 0;
  rrbk_bins_plan bins{};
  std::size_t sampled_bytes = 0;
};

inline workspace_plan make_workspace_plan(int64_t stride,
                                          int64_t rows,
                                          int64_t columns,
                                          int64_t key_count,
                                          bool reset_sums)
{
  if (!reset_sums || rows < 262144 || rows > (1 << 20) || key_count < 8192 || key_count > 16384 ||
      columns != 4 || stride < columns ||
      stride > (INT64_MAX / int64_t{sizeof(float)} - columns) / rows) {
    return {};
  }
  const auto bins = rrbk_make_bins_plan(rows);
  if (!rrbk_pack_nonfinite(bins)) { return {}; }
  const auto cells = static_cast<unsigned>(key_count) * 4;
  const auto route_bytes =
    cells <= kResidentMaxCells ? (ceildiv(cells, 32u) + 1) * sizeof(unsigned) : 0;
  const auto legacy_bytes = cells * 2 * sizeof(double) + route_bytes;
  const auto sampled_bytes =
    key_count <= 10000
      ? legacy_bytes + sampled_buckets * (sizeof(unsigned) + sampled_planes * 4 * sizeof(double))
      : 0;
  return {legacy_bytes, bins, sampled_bytes};
}

template <class KeyIt, class Weight, class Workspace>
bool try_sampled(const float* data,
                 int64_t stride,
                 KeyIt keys,
                 const Weight* weights,
                 int64_t rows,
                 int64_t columns,
                 int64_t key_count,
                 float* output,
                 cudaStream_t stream,
                 bool dry_run,
                 bool reset,
                 Workspace workspace)
{
  const auto plan = make_workspace_plan(stride, rows, columns, key_count, reset);
  if (plan.sampled_bytes == 0) { return false; }
  if constexpr (std::is_same_v<Workspace, raft::device_span<std::byte>>) {
    if (workspace.data() != nullptr) {
      const auto address = reinterpret_cast<std::uintptr_t>(workspace.data());
      const auto padding = (0u - address) % rrbk_workspace_alignment;
      if (workspace.size() < plan.sampled_bytes + padding) { return false; }
    }
  }
  const unsigned n = static_cast<unsigned>(rows), k = static_cast<unsigned>(key_count),
                 cells     = k * 4;
  const unsigned hot_words = sampled_buckets * sampled_planes * 4, flag_words = ceildiv(cells, 32u);
  try {
    rrbk_with_temporary_storage(plan.sampled_bytes, stream, dry_run, workspace, [&](void* buffer) {
      auto* primary  = static_cast<double*>(buffer);
      auto* hot      = primary + cells;
      auto* residual = hot + hot_words;
      auto* flags    = reinterpret_cast<unsigned*>(residual + cells);
      auto* tags     = flags + flag_words;
      initialize_sampled<<<128, threads, 0, stream>>>(
        keys, n, k, 2 * cells + hot_words, flag_words, primary, flags, tags);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      const unsigned blocks = std::min(8192u, ceildiv(n * 4, threads));
      const auto launch     = [&]<bool Weighted>() {
        scatter<Weighted, true, KeyIt, Weight, true><<<blocks, threads, 0, stream>>>(
          data, stride, keys, weights, n, k, primary, residual, flags, output, tags, hot);
        RAFT_CUDA_TRY(cudaPeekAtLastError());
        finish<4, Weighted, true, KeyIt, Weight, true>
          <<<ceildiv(cells, band_cells),
                 threads,
                 band_cells * plan.bins.nbins * sizeof(integer),
                 stream>>>(data,
                       stride,
                       keys,
                       weights,
                       n,
                       k,
                       primary,
                       residual,
                       flags,
                       plan.bins,
                       output,
                       tags,
                       hot);
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      };
      if (weights != nullptr) {
        launch.template operator()<true>();
      } else {
        launch.template operator()<false>();
      }
    });
  } catch (const rmm::bad_alloc&) {
    // A resource able to service the smaller two-plane layout retains that path.
    return false;
  }
  return true;
}

template <class KeyIt, class Weight, class Workspace = rrbk_no_caller_workspace>
bool try_reduce(const float* data,
                int64_t stride,
                KeyIt keys,
                const Weight* weights,
                int64_t rows,
                int64_t columns,
                int64_t key_count,
                float* output,
                cudaStream_t stream,
                bool dry_run,
                bool reset_sums,
                Workspace workspace = {})
{
  const auto configured = make_workspace_plan(stride, rows, columns, key_count, reset_sums);
  if (configured.bytes == 0) { return false; }
  const auto plan = configured.bins;
  const unsigned n     = static_cast<unsigned>(rows);
  const unsigned k     = static_cast<unsigned>(key_count);
  const unsigned cells = k * 4;
  // Above the resident size limit, retain the original scalar plane path.
  const bool routed        = k <= kResidentMaxCells / 4;
  const unsigned words     = ceildiv(cells, 32u);
  rrbk_with_temporary_storage(configured.bytes, stream, dry_run, workspace, [&](void* memory) {
    auto* primary = static_cast<double*>(memory);
    auto* residual = primary + cells;
    auto* flags    = routed ? reinterpret_cast<unsigned*>(residual + cells) : nullptr;
    auto* route    = routed ? flags + words : nullptr;
    if (routed) {
      const bool native = can_try_resident(stream);
      initialize_hybrid<<<ceildiv(cells, threads), threads, 0, stream>>>(
        keys, n, k, primary, residual, flags, route, native);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      if (native) {
        const bool vectorized = reinterpret_cast<uintptr_t>(data) % 16 == 0 && stride % 4 == 0;
        const bool launched =
          vectorized
            ? launch_resident<true>(data, stride, keys, weights, n, k, route, output, stream)
            : launch_resident<false>(data, stride, keys, weights, n, k, route, output, stream);
        if (!launched) {
          // The planes are already clear. Cancel a possible resident decision before scatter.
          RAFT_CUDA_TRY(cudaMemsetAsync(route, 0, sizeof(*route), stream));
        }
      }
    } else {
      RAFT_CUDA_TRY(cudaMemsetAsync(primary, 0, configured.bytes, stream));
    }
    const auto launch = [&]<bool Weighted, bool Routed>() {
      const unsigned blocks = std::min(8192u, ceildiv(n * 4, threads));
      scatter<Weighted, Routed><<<blocks, threads, 0, stream>>>(
        data, stride, keys, weights, n, k, primary, residual, flags, output, route);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      finish<4, Weighted, Routed>
        <<<ceildiv(cells, band_cells), threads, band_cells * plan.nbins * sizeof(integer), stream>>>(
          data, stride, keys, weights, n, k, primary, residual, flags, plan, output, route);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    };
    if (routed) {
      if (weights != nullptr) {
        launch.template operator()<true, true>();
      } else {
        launch.template operator()<false, true>();
      }
    } else {
      if (weights != nullptr) {
        launch.template operator()<true, false>();
      } else {
        launch.template operator()<false, false>();
      }
    }
  });
  return true;
}
}  // namespace raft::linalg::detail::rrbk_fp_two_plane
