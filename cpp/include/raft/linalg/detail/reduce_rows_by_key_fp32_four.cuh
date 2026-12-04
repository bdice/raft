/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_workspace.cuh"

#include "reduce_rows_by_key_fp32_exact.cuh"
#include "reduce_rows_by_key_fp32_resident.cuh"

#include <rmm/device_buffer.hpp>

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

template <bool Weighted, bool Routed, class KeyIt, class Weight>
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
                    const unsigned* route)
{
  if constexpr (Routed) {
    if ((*route & 1u) != 0) { return; }
  }
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * 4;
       i += gridDim.x * blockDim.x) {
    const unsigned row = i / 4;
    const unsigned col = i % 4;
    const auto key     = static_cast<uint64_t>(keys[row]);
    if (key >= key_count) { continue; }
    const unsigned site = static_cast<unsigned>(key) * 4 + col;
    deposit<Routed>(product<Weighted>(data[row * stride + col], weights, row),
                    primary + site,
                    residual + site,
                    site,
                    flags,
                    output);
  }
}

template <int Columns, bool Weighted, bool Routed, class KeyIt, class Weight>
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
                   const unsigned* route)
{
  const bool resident          = Routed && (*route & 1u) != 0;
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
    output[offset] = finish_planes(primary[offset], residual[offset]);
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
  return {cells * 2 * sizeof(double) + route_bytes, bins};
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
