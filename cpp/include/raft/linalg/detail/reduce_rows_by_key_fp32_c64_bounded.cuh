/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace raft::linalg::detail::rrbk_c64_bounded {

using word                    = unsigned long long;
constexpr unsigned count_bits = 18;
constexpr unsigned count_mask = (1u << count_bits) - 1;
constexpr unsigned value_bits = 64 - count_bits;
constexpr auto columns        = 64;

inline bool eligible(int64_t stride, int64_t rows, int64_t width, int64_t keys, bool reset)
{
  constexpr auto max_extent =
    std::numeric_limits<int64_t>::max() / static_cast<int64_t>(sizeof(float));
  return reset && width == columns && keys >= 768 && keys <= 12288 && rows >= 262144 &&
         rows <= (1 << 20) && stride >= columns && stride <= (max_extent - columns) / rows;
}

template <typename Index>
__device__ __forceinline__ void mark(unsigned* words, Index cell, unsigned bits)
{
  atomicOr(words + cell / 32, bits << (cell % 32));
}

template <bool Weighted>
__device__ __forceinline__ void accumulate(
  float product, float scale, int& units, unsigned& good, bool& bad)
{
  const unsigned magnitude = __float_as_uint(product) & 0x7fffffffu;
  const bool outside       = magnitude >= 0x40000000u;
  const float scaled       = __fmul_rn(outside ? 0.0f : product, scale);
  const int term           = __float2int_rn(scaled);
  if constexpr (Weighted) {
    const bool subnormal = magnitude != 0 && magnitude < 0x00800000u;
    bad |= outside || subnormal;
    good += static_cast<unsigned>(magnitude >= 0x3e800000u);
  } else {
    // Binary32 binades from 2^-4 already lie on the 2^-27 grid. Below 2^-4
    // the integer coefficient converts back to float exactly.
    const bool off_grid = magnitude < 0x3d800000u && scaled != __int2float_rn(term);
    bad |= outside || off_grid;
  }
  units += term;
}

template <bool Weighted>
__device__ __forceinline__ word pack(int units, unsigned good)
{
  // Unsigned addition merges packed words, including any borrow from negative units.
  const auto signed_units = static_cast<word>(static_cast<long long>(units));
  if constexpr (Weighted) { return signed_units + (static_cast<word>(good) << value_bits); }
  return signed_units;
}

template <bool Weighted, typename Index>
__device__ __forceinline__ float finish(
  word packed, unsigned count, bool finer, unsigned* marked, Index cell)
{
  if constexpr (Weighted) {
    // For fewer than 2^17 rows use 27 fractional bits. Otherwise, admit
    // fewer than 2^18 rows and use 26 bits. All absolute sums fit signed 46 bits.
    const auto units = static_cast<long long>(packed << count_bits) >> count_bits;
    const auto good  = static_cast<unsigned>((packed >> value_bits) + (units < 0)) & count_mask;
    // Each counted product contributes at least 1/4 to the L1 norm. These
    // thresholds bound the accumulated quantization error by 0.4 epsilon
    // times that norm before final rounding. Replay near cancellation too.
    const auto near_zero = static_cast<long long>(8u * count);
    if (16u * good < (finer ? 5u : 10u) * count || (units >= -near_zero && units <= near_zero)) {
      mark(marked, cell, 1u);
    }
    return __ll2float_rn(units) * (finer ? 0x1p-27f : 0x1p-26f);
  } else {
    // Up to 2^20 admitted products below 2^28 grid units fit a signed word.
    return __ll2float_rn(static_cast<long long>(packed)) * 0x1p-27f;
  }
}

}  // namespace raft::linalg::detail::rrbk_c64_bounded
