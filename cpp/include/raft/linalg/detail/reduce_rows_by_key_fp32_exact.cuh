/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <algorithm>
#include <cstdint>

namespace raft::linalg::detail {

struct rrbk_bins_plan {
  int bw    = 0;  // bits per bin
  int off   = 0;  // shift of the bin grid in units of 2^-149
  int nbins = 0;  // int64 words per output
};

// The last bin only receives the high part of a split mantissa, which has at most 23 bits.
// With bw >= 25, ceil(log2(nrows)) <= 37, so its signed sum fits after a three-bit shift.
HDI bool rrbk_pack_nonfinite(rrbk_bins_plan pl) { return pl.bw >= 25; }

/**
 * Bin layout for nrows rows. A finite float x is m * 2^(l - off - 149) with an integer mantissa
 * m < 2^24 and l in [0, 254 + off). Bin b holds units of 2^(b * bw - off - 149). One product adds
 * less than 2^bw to each of at most two bins, so with bw <= 62 - ceil(log2(nrows)) no bin can
 * overflow an int64.
 */
template <typename IdxT>
rrbk_bins_plan rrbk_make_bins_plan(IdxT nrows)
{
  int log2n = 0;
  while ((IdxT{1} << log2n) < nrows) {
    ++log2n;
  }
  rrbk_bins_plan pl{};
  pl.bw = std::min(40, 62 - log2n);
  // Bin edge at leading exponent -9, so products of typical magnitude take one atomic.
  pl.off   = ((117 / pl.bw + 1) * pl.bw - 117) % pl.bw;
  pl.nbins = (253 + pl.off) / pl.bw + 2;
  return pl;
}

/** Round the normalized signed limbs directly to binary32, including subnormals and ties. */
DI float rrbk_round_bins(const unsigned long long* bins,
                         int first,
                         long long carry,
                         rrbk_bins_plan pl)
{
  if (first == pl.nbins && carry == 0) { return 0.0f; }
  const bool negative = carry < 0;
  const unsigned sign = negative ? 0x80000000u : 0u;
  const auto mask     = (1ull << pl.bw) - 1;
  // The first nonzero limb consumes the borrow when the signed value is negated.
  const auto high = negative ? 0ull - static_cast<unsigned long long>(carry) - (first < pl.nbins)
                             : static_cast<unsigned long long>(carry);
  auto magnitude  = [&](int limb) {
    if (limb == pl.nbins) { return high; }
    if (!negative || limb < first) { return bins[limb]; }
    return (0ull - bins[limb] - (limb > first)) & mask;
  };
  int last = pl.nbins;
  while (magnitude(last) == 0) {
    --last;
  }
  const int leading    = last * pl.bw + 63 - __clzll(magnitude(last));
  const int cut        = max(pl.off, leading - 23);
  int word             = min(cut / pl.bw, pl.nbins);
  const int shift      = cut - word * pl.bw;
  unsigned significand = static_cast<unsigned>(magnitude(word) >> shift);
  for (int bits = pl.bw - shift; word < last && bits < 24; bits += pl.bw) {
    significand |= static_cast<unsigned>(magnitude(++word)) << bits;
  }
  significand &= 0xffffffu;
  if (cut > 0) {
    const int guard_bit  = cut - 1;
    const int guard_word = min(guard_bit / pl.bw, pl.nbins);
    const bool guard     = (magnitude(guard_word) >> (guard_bit - guard_word * pl.bw)) & 1ull;
    const int trailing   = first * pl.bw + __ffsll(static_cast<long long>(magnitude(first))) - 1;
    if (guard && (trailing < guard_bit || (significand & 1u))) { ++significand; }
  }
  int exponent = max(0, leading - pl.off - 22);
  if (significand == 0x1000000u) {
    significand >>= 1;
    ++exponent;
  }
  if (exponent >= 255) { return __uint_as_float(sign | 0x7f800000u); }
  // A subnormal that rounds to 0x800000 naturally becomes the smallest normal.
  const unsigned mantissa = exponent == 0 ? significand : significand & 0x7fffffu;
  return __uint_as_float(sign | (static_cast<unsigned>(exponent) << 23) | mantissa);
}

constexpr unsigned kBinsPosInf = 1u;
constexpr unsigned kBinsNegInf = 2u;
constexpr unsigned kBinsNaN    = 4u;

DI unsigned rrbk_nonfinite_flags(unsigned bits)
{
  return (bits & 0x7fffffu) != 0 ? kBinsNaN : ((bits >> 31) ? kBinsNegInf : kBinsPosInf);
}

template <typename IdxT>
DI void rrbk_add_bin(float x,
                     unsigned long long* acc,
                     IdxT stride,
                     unsigned* nonfinite,
                     IdxT output,
                     rrbk_bins_plan pl)
{
  const auto lo_mask = (1ull << pl.bw) - 1;
  const unsigned u   = __float_as_uint(x);
  const unsigned e   = (u >> 23) & 0xffu;
  // Merge classifications with an order-independent operation and canonicalize any NaN.
  if (e == 0xffu) {
    const auto flags = rrbk_nonfinite_flags(u);
    if (rrbk_pack_nonfinite(pl)) {
      atomicOr(acc + (pl.nbins - 1) * stride, static_cast<unsigned long long>(flags));
    } else {
      atomicOr(nonfinite + output, flags);
    }
    return;
  }
  const unsigned long long m = (u & 0x7fffffu) | (e != 0 ? 0x800000u : 0u);
  if (m == 0) { return; }
  const int l                 = static_cast<int>(e != 0 ? e : 1u) - 1 + pl.off;
  const int b                 = l / pl.bw;
  const unsigned long long v  = m << (l - b * pl.bw);
  const unsigned long long lo = v & lo_mask;
  const unsigned long long hi = v >> pl.bw;
  const bool neg              = (u >> 31) != 0;
  if (lo != 0) { atomicAdd(acc + b * stride, neg ? 0ull - lo : lo); }
  if (hi != 0) {
    const auto high = (b + 1 == pl.nbins - 1 && rrbk_pack_nonfinite(pl)) ? hi << 3 : hi;
    atomicAdd(acc + (b + 1) * stride, neg ? 0ull - high : high);
  }
}

DI float rrbk_round_raw_bins(unsigned long long* raw, rrbk_bins_plan plan)
{
  const unsigned long long mask = (1ull << plan.bw) - 1ull;
  long long carry               = 0;
  int first                     = plan.nbins;
  for (int b = 0; b < plan.nbins; ++b) {
    const long long digit = static_cast<long long>(raw[b]) + carry;
    carry                 = digit >> plan.bw;
    raw[b]                = static_cast<unsigned long long>(digit) & mask;
    if (first == plan.nbins && raw[b] != 0) { first = b; }
  }
  return rrbk_round_bins(raw, first, carry, plan);
}

DI float rrbk_compact_finish_raw(unsigned long long* raw,
                                 unsigned flags,
                                 float previous,
                                 rrbk_bins_plan plan)
{
  if (flags != 0) {
    if (!isfinite(previous)) { flags |= rrbk_nonfinite_flags(__float_as_uint(previous)); }
    return __uint_as_float(flags == kBinsPosInf   ? 0x7f800000u
                           : flags == kBinsNegInf ? 0xff800000u
                                                  : 0x7fc00000u);
  }
  if (!isfinite(previous)) { return previous; }
  return previous + rrbk_round_raw_bins(raw, plan);
}

}  // namespace raft::linalg::detail
