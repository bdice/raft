/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_fixed_residual.cuh"
#include "reduce_rows_by_key_workspace.cuh"

#include <raft/util/kernel_launch.hpp>

#include <rmm/error.hpp>

#include <cuda/atomic>

#include <cooperative_groups.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace raft::linalg::detail::rrbk_fp64_stream_wrap {
namespace exact = rrbk_exact_double;
using exact::digit_t;

constexpr unsigned kScatterThreads = 256;
constexpr unsigned kFinishThreads  = 128;
constexpr unsigned kRepairCells    = 32;
constexpr int64_t kMaxRows          = 1 << 20;
constexpr unsigned kCarryShift      = 31;
constexpr unsigned kCoarseFraction = 57;
constexpr unsigned kFineFraction   = 84;
constexpr unsigned kBroadFraction  = 93;
constexpr unsigned kFineGap        = kFineFraction - kCoarseFraction;
constexpr unsigned kBroadGap       = kBroadFraction - kFineFraction;
constexpr unsigned kFineExponent   = 1075 - kFineFraction;
constexpr unsigned kCoarseExponent = 1075 - kCoarseFraction;
constexpr unsigned kBroadExponent  = 1075 - kBroadFraction;
constexpr digit_t kCold            = 1;
constexpr unsigned kReplayExponent = 2047;
constexpr unsigned kLastBroadExponent = 1040;
constexpr bool kUseInterval = true;
constexpr bool kUseCompactReplay = true;
constexpr bool kUseCooperative = true;
constexpr int kExponentStorageBits = 12;
constexpr digit_t kExponentMask = (digit_t{1} << kExponentStorageBits) - 1;

inline std::size_t storage_bytes(unsigned cells, unsigned shards)
{
  const auto words = 2 * shards * static_cast<std::size_t>(cells) * sizeof(digit_t);
  return words + (kUseInterval ? sizeof(digit_t) : 0);
}

inline unsigned shard_count(
  int64_t stride, int64_t rows, int64_t columns, int64_t keys, bool weighted, bool reset)
{
  constexpr int64_t max_offset = std::numeric_limits<int64_t>::max() / sizeof(double);
  if (!reset || rows < 262144 || rows > kMaxRows || (columns != 1 && columns != 4) ||
      stride < columns || stride > (max_offset - columns) / rows) {
    return 0;
  }
  if (columns == 4 && keys >= 768 && keys <= 1536) { return 4; }
  if (keys < 8192 || keys > 12288) { return 0; }
  return columns == 1 ? 4 : weighted ? 1 : 0;
}

inline std::size_t workspace_bytes(
  int64_t stride, int64_t rows, int64_t columns, int64_t keys, bool weighted, bool reset)
{
  const auto shards = shard_count(stride, rows, columns, keys, weighted, reset);
  return shards == 0 ? 0 : storage_bytes(static_cast<unsigned>(keys * columns), shards);
}

DI digit_t add_coarse(double* slot, digit_t units)
{
  digit_t old;
  asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
               : "=l"(old) : "l"(slot), "l"(units) : "memory");
  return old;
}

DI void deposit(digit_t* slot, digit_t units)
{
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" : : "l"(slot), "l"(units) : "memory");
}

DI void mark_cold(digit_t* slot)
{
  asm volatile("red.relaxed.gpu.global.or.b64 [%0], 1;" : : "l"(slot) : "memory");
}

DI void deposit_fine(digit_t* fine, digit_t units)
{
  // In the interval variant each q84 prefix needs at most 48 sign-inclusive
  // bits. The low exponent field commutes with all shifted residual deposits.
  if constexpr (kUseInterval) { units <<= kExponentStorageBits; }
  deposit(fine, units);
}

DI void mark_exponent(digit_t* location, unsigned exponent)
{
  cuda::atomic_ref<digit_t, cuda::thread_scope_device> word(*location);
  auto old = word.load(cuda::memory_order_relaxed);
  while ((old & kExponentMask) < exponent &&
         !word.compare_exchange_weak(old, (old & ~kExponentMask) | exponent,
                                     cuda::memory_order_relaxed)) {}
}

DI int signed_wrap(digit_t old, digit_t delta)
{
  if ((~(old ^ delta) & (old ^ (old + delta)) & exact::kSign) == 0) { return 0; }
  return (delta & exact::kSign) != 0 ? -1 : 1;
}

DI digit_t pack_broad(long long carry, long long tail)
{
  return (static_cast<digit_t>(carry) << kCarryShift) + (static_cast<digit_t>(tail) << 1);
}

// The signed wrap count must be shared by both encodings. A wide term can move the
// modular word near a boundary, so attributing later wraps to the narrow terms separately
// would make the individual wide and narrow carry bounds depend on interleaving.
DI void deposit_wide(double* coarse,
                     digit_t* fine,
                     digit_t* broad,
                     digit_t mantissa,
                     unsigned exponent,
                     bool negative)
{
  if (exponent > 1023) {
    const unsigned shift = exponent - kCoarseExponent;
    const auto low = mantissa << shift;
    const auto units = negative ? digit_t{0} - low : low;
    long long carry = static_cast<long long>(mantissa >> (64 - shift));
    carry += negative ? low > exact::kSign : low >= exact::kSign;
    if (negative) { carry = -carry; }
    if (units != 0) { carry += signed_wrap(add_coarse(coarse, units), units); }
    if (carry != 0) { deposit(broad, pack_broad(carry, 0)); }
  } else {
    const unsigned shift = kFineExponent - exponent;
    const auto q84 = mantissa >> shift;
    const auto q57 = q84 >> kFineGap;
    const auto units = negative ? digit_t{0} - q57 : q57;
    const auto middle = q84 - (q57 << kFineGap);
    const auto lost = (mantissa - (q84 << shift)) << (kBroadGap - shift);
    if (units != 0) {
      const int wrap = signed_wrap(add_coarse(coarse, units), units);
      if (wrap != 0) { deposit(broad, pack_broad(wrap, 0)); }
    }
    if (middle != 0) { deposit_fine(fine, negative ? digit_t{0} - middle : middle); }
    if (lost != 0) { deposit(broad, pack_broad(0, negative ? -static_cast<long long>(lost) : lost)); }
  }
}

DI void deposit_term(double input, double weight, double product, double* coarse, digit_t* fine,
                     digit_t* broad, digit_t* origin, unsigned* active)
{
  const auto bits = exact::bits_of(product);
  const auto magnitude = bits & ~exact::kSign;
  const unsigned exponent = exact::exponent_of(magnitude);
  const bool negative = (bits & exact::kSign) != 0;
  if (exponent < kFineExponent || exponent > 1023) {
    if (exponent < kBroadExponent || exponent > kLastBroadExponent) {
      const bool extended = exact::needs_exact_product(input, weight, product);
      if (magnitude != 0 || extended) {
        mark_cold(broad);
        if constexpr (kUseCooperative) {
          cuda::atomic_ref<unsigned, cuda::thread_scope_device> control(*active);
          if ((control.load(cuda::memory_order_relaxed) & 2u) == 0) {
            control.fetch_or(2u, cuda::memory_order_relaxed);
          }
        }
        if constexpr (kUseInterval) {
          if (extended || exponent > kLastBroadExponent) {
            mark_exponent(origin, extended ? kReplayExponent : exponent);
          }
        }
      }
      return;
    }
    deposit_wide(coarse, fine, broad, (bits & exact::kFraction) | (digit_t{1} << 52),
                 exponent, negative);
    return;
  }
  const auto mantissa = (bits & exact::kFraction) | (digit_t{1} << 52);
  digit_t units;
  long long remainder = 0;
  if (exponent >= kCoarseExponent) {
    units = mantissa << (exponent - kCoarseExponent);
  } else {
    const unsigned shift = kCoarseExponent - exponent;
    units = mantissa >> shift;
    const auto lost = mantissa - (units << shift);
    const auto half = digit_t{1} << (shift - 1);
    const bool increment = lost > half || (lost == half && (units & 1) != 0);
    units += increment;
    remainder = static_cast<long long>(lost << (exponent - kFineExponent)) -
                (static_cast<long long>(increment) << kFineGap);
  }
  if (negative) {
    units = digit_t{0} - units;
    remainder = -remainder;
  }
  if (units != 0) {
    const int wrap = signed_wrap(add_coarse(coarse, units), units);
    if (wrap != 0) { deposit(broad, pack_broad(wrap, 0)); }
  }
  if (remainder != 0) { deposit_fine(fine, static_cast<digit_t>(remainder)); }
}

template <int Columns, unsigned Shards, bool Weighted, class Keys, class Weight>
RAFT_KERNEL scatter(const double* input, int64_t stride, Keys labels, const Weight* weights,
                    unsigned rows, unsigned keys, double* output, digit_t* extra, digit_t* fine,
                    digit_t* broad, unsigned* active)
{
  const auto cells = keys * Columns;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * Columns;
       i += blockDim.x * gridDim.x) {
    const auto row = i / Columns;
    const auto key = static_cast<uint64_t>(labels[row]);
    if (key >= keys) { continue; }
    const unsigned shard = row & (Shards - 1);
    const auto col = i % Columns;
    const auto cell = static_cast<unsigned>(key) * Columns + col;
    auto* coarse = shard == 0 ? output + cell : reinterpret_cast<double*>(extra) + (shard - 1) * cells + cell;
    const double value = input[static_cast<int64_t>(row) * stride + col];
    const double weight = Weighted ? static_cast<double>(weights[row]) : 1.0;
    const double product = Weighted ? __dmul_rn(value, weight) : value;
    deposit_term(value, weight, product, coarse, fine + shard * cells + cell, broad + cell,
                 fine + cell, active);
  }
}

static __device__ __noinline__ double round_broad(digit_t coarse,
                                                  digit_t fine,
                                                  long long carry,
                                                  long long tail)
{
  // The final magnitude is <2^38 and has at most 131 q93 bits. The four 40-bit
  // digits include sign headroom. Each injected signed limb is independently bounded.
  digit_t digits[4]{};
  exact::inject_hot(coarse, kBroadFraction - kCoarseFraction, digits);
  exact::inject_hot(fine, kBroadGap, digits);
  exact::inject_hot(static_cast<digit_t>(carry), kBroadFraction - kCoarseFraction + 64, digits);
  exact::inject_hot(static_cast<digit_t>(tail), 0, digits);
  return exact::round_bins<4>(digits, 1074 - kBroadFraction);
}

DI double round_narrow(digit_t coarse, digit_t fine)
{
  const double head = __ll2double_rn(static_cast<long long>(coarse));
  const auto represented = head == 0x1p63 ? exact::kSign : static_cast<digit_t>(__double2ll_rz(head));
  const auto residual = static_cast<long long>(coarse - represented);
  const auto tail = residual * (1ll << kFineGap) + static_cast<long long>(fine);
  // The high and low terms are exact binary64 numbers. Only the last addition rounds.
  return __dadd_rn(head * 0x1p-57, __ll2double_rn(tail) * 0x1p-84);
}

template <unsigned Shards>
DI bool finish_one(unsigned cell, unsigned cells, double* output, const digit_t* extra,
                   const digit_t* fine, const digit_t* broad)
{
  const auto packed = broad[cell];
  if ((packed & kCold) != 0) { return false; }
  // Low signed tail occupies bits 1..30. Subtract its signed contribution
  // before extracting the 33-bit carry, including any borrow from a negative tail.
  const long long tail = static_cast<int32_t>(packed << 1) >> 2;
  constexpr digit_t sign = digit_t{1} << (63 - kCarryShift);
  const auto carry_bits = (packed - (static_cast<digit_t>(tail) << 1)) >> kCarryShift;
  long long carry = static_cast<long long>(carry_bits ^ sign) - static_cast<long long>(sign);
  auto coarse = exact::bits_of(output[cell]);
  auto fine_sum = fine[cell];
#pragma unroll
  for (unsigned shard = 1; shard < Shards; ++shard) {
    const auto next = extra[(shard - 1) * cells + cell];
    carry += signed_wrap(coarse, next);
    coarse += next;
    fine_sum += fine[shard * cells + cell];
  }
  if constexpr (kUseInterval) {
    fine_sum = static_cast<digit_t>(static_cast<long long>(fine_sum) >> kExponentStorageBits);
  }
  output[cell] = carry == 0 && tail == 0 ? round_narrow(coarse, fine_sum)
                                        : round_broad(coarse, fine_sum, carry, tail);
  return true;
}

namespace interval {
constexpr int kRetainedBits = 100;
constexpr int kTopShift = kRetainedBits - 52;
constexpr int kCountBits = 21;
constexpr int kPositiveCount = kExponentStorageBits;
constexpr int kNegativeCount = kPositiveCount + kCountBits;
constexpr digit_t kCountMask = (digit_t{1} << kCountBits) - 1;
static_assert(kRetainedBits - 64 + 20 < 63);
static_assert(kNegativeCount + kCountBits <= 64);

DI bool needs_interval(unsigned e) { return e > kLastBroadExponent && e < kReplayExponent; }

template <unsigned Shards>
DI unsigned prepare_cell(unsigned cell, unsigned cells, double* output, const digit_t* extra,
                         digit_t* fine, digit_t* broad)
{
  const bool cold = cell < cells && !finish_one<Shards>(cell, cells, output, extra, fine, broad);
  if (!cold) { return 0; }
  const auto e = static_cast<unsigned>(fine[cell] & kExponentMask);
  if (needs_interval(e)) {
    output[cell] = 0.0;
    broad[cell] = 0;
    fine[cell] = e;
    return 3;
  }
  fine[cell] = kReplayExponent;
  return 2;
}

template <unsigned Shards>
RAFT_KERNEL prepare(unsigned cells, double* output, const digit_t* extra, digit_t* fine,
                     digit_t* broad, unsigned* active)
{
  const auto cell = blockIdx.x * blockDim.x + threadIdx.x;
  const auto status = prepare_cell<Shards>(cell, cells, output, extra, fine, broad);
  const bool interval_needed = __syncthreads_or(status & 1);
  if constexpr (kUseCompactReplay) {
    const bool cold_exists = __syncthreads_or(status & 2);
    if (cold_exists && threadIdx.x == 0) { atomicOr(active, interval_needed ? 3u : 2u); }
  } else {
    if (interval_needed && threadIdx.x == 0) { atomicExch(active, 1u); }
  }
}

template <int Columns, bool Weighted, class Keys, class Weight>
DI void accumulate(const double* input, int64_t stride, Keys labels, const Weight* weights,
                   unsigned rows, unsigned keys, double* output, digit_t* high,
                   digit_t* statistics)
{
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * Columns;
       i += blockDim.x * gridDim.x) {
    const auto row = i / Columns;
    const auto key = static_cast<uint64_t>(labels[row]);
    if (key >= keys) { continue; }
    const auto col = i % Columns;
    const auto cell = static_cast<unsigned>(key) * Columns + col;
    cuda::atomic_ref<digit_t, cuda::thread_scope_device> stats(statistics[cell]);
    const auto largest_exponent = static_cast<unsigned>(stats.load(cuda::memory_order_relaxed) & kExponentMask);
    if (!needs_interval(largest_exponent)) { continue; }
    const auto value = input[static_cast<int64_t>(row) * stride + col];
    const double p = Weighted ? __dmul_rn(value, static_cast<double>(weights[row])) : value;
    const auto bits = exact::bits_of(p);
    const int exponent = exact::exponent_of(bits);
    auto mantissa = (bits & exact::kFraction) | (exponent == 0 ? 0 : digit_t{1} << 52);
    if (mantissa == 0) { continue; }
    const bool negative = (bits & exact::kSign) != 0;
    const int origin = static_cast<int>(largest_exponent) - kTopShift;
    int shift = (exponent == 0 ? 0 : exponent - 1) - origin;
    bool discarded = false;
    if (shift < 0) {
      if (shift <= -53) {
        mantissa = 0;
        discarded = true;
      } else {
        const auto integer = mantissa >> -shift;
        discarded = mantissa != (integer << -shift);
        mantissa = integer;
      }
      shift = 0;
    }
    // The maximum finite exponent bounds shift by 47. Sign-extend the low
    // word and transfer both the term's high bits and the atomic's signed wrap.
    const auto magnitude = mantissa << shift;
    const auto low = negative ? digit_t{0} - magnitude : magnitude;
    long long upper = shift == 0 ? 0 : static_cast<long long>(mantissa >> (64 - shift));
    upper += negative ? magnitude > exact::kSign : magnitude >= exact::kSign;
    if (negative) { upper = -upper; }
    if (low != 0) { upper += signed_wrap(add_coarse(output + cell, low), low); }
    if (upper != 0) { deposit(high + cell, static_cast<digit_t>(upper)); }
    if (discarded) { deposit(statistics + cell, digit_t{1} << (negative ? kNegativeCount : kPositiveCount)); }
  }
}

template <int Columns, bool Weighted, class Keys, class Weight>
RAFT_KERNEL accumulate_kernel(const double* input, int64_t stride, Keys labels, const Weight* weights,
                               unsigned rows, unsigned keys, double* output, digit_t* high,
                               digit_t* stats, const unsigned* active)
{
  if ((*active & 1u) != 0) {
    accumulate<Columns, Weighted>(input, stride, labels, weights, rows, keys, output, high, stats);
  }
}

DI double round_endpoint(digit_t low, digit_t high, long long offset, int origin)
{
  const auto delta = static_cast<digit_t>(offset);
  digit_t digits[4]{};
  exact::inject_hot(low + delta, 0, digits);
  exact::inject_hot(high + static_cast<digit_t>(signed_wrap(low, delta)), 64, digits);
  return exact::round_bins<4>(digits, origin);
}

DI bool certify(double* output, digit_t high, unsigned largest, digit_t stats)
{
  const auto low = exact::bits_of(*output);
  const auto positive = static_cast<long long>((stats >> kPositiveCount) & kCountMask);
  const auto negative = static_cast<long long>((stats >> kNegativeCount) & kCountMask);
  const auto origin = static_cast<int>(largest) - kTopShift;
  const auto lower = round_endpoint(low, high, -negative, origin);
  if (positive != 0 || negative != 0) {
    const auto upper = round_endpoint(low, high, positive, origin);
    if (exact::bits_of(lower) != exact::bits_of(upper)) { return false; }
  }
  *output = lower;
  return true;
}

// Each cell owns and consumes its interval word before turning that same word
// into zeroed storage. All compact accumulators start empty after this launch.
DI void classify_cell(unsigned cell, unsigned cells, double* output, digit_t* map, digit_t* broad,
                      unsigned* count)
{
  if (cell >= cells) { return; }
  const auto stats = map[cell];
  const auto exponent = static_cast<unsigned>(stats & kExponentMask);
  const bool replay = exponent == kReplayExponent ||
                      (needs_interval(exponent) && !certify(output + cell, broad[cell], exponent, stats));
  map[cell] = replay ? 1 + atomicAdd(count, 1u) : 0;
  broad[cell] = 0;
}

static __global__ void classify(unsigned cells, double* output, digit_t* map, digit_t* broad,
                      const unsigned* active, unsigned* count)
{
  if (*active != 0) {
    classify_cell(blockIdx.x * blockDim.x + threadIdx.x, cells, output, map, broad, count);
  }
}

template <bool Weighted>
DI unsigned max_compact_cells(unsigned cells)
{
  constexpr auto bins = Weighted ? exact::kProductBins : exact::kFullBins;
  return cells * sizeof(digit_t) / (bins * sizeof(digit_t) + sizeof(unsigned));
}

template <int Columns, bool Weighted, class Keys, class Weight>
DI void scatter_exact(const double* input, int64_t stride, Keys labels, const Weight* weights,
                      unsigned rows, unsigned keys, const digit_t* map, digit_t* broad,
                      const unsigned* count)
{
  constexpr int bins = Weighted ? exact::kProductBins : exact::kFullBins;
  const auto capacity = max_compact_cells<Weighted>(keys * Columns);
  if (*count == 0 || *count > capacity) { return; }
  auto* special = reinterpret_cast<unsigned*>(broad + capacity * bins);
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * Columns;
       i += blockDim.x * gridDim.x) {
    const auto row = i / Columns;
    const auto key = static_cast<uint64_t>(labels[row]);
    if (key >= keys) { continue; }
    const auto col = i % Columns;
    const auto rank = map[static_cast<unsigned>(key) * Columns + col];
    if (rank == 0) { continue; }
    auto* digits = broad + (rank - 1) * bins;
    const double value = input[static_cast<int64_t>(row) * stride + col];
    auto add = [&](int index, digit_t delta) { deposit(digits + index, delta); };
    unsigned flags;
    if constexpr (Weighted) {
      flags = exact::add_weighted_product(value, static_cast<double>(weights[row]), add);
    } else {
      flags = exact::add_product(exact::bits_of(value), add);
    }
    if (flags != 0) { atomicOr(special + rank - 1, flags); }
  }
}

template <int Columns, bool Weighted, class Keys, class Weight>
RAFT_KERNEL scatter_exact_kernel(const double* input, int64_t stride, Keys labels, const Weight* weights,
                                  unsigned rows, unsigned keys, const digit_t* map, digit_t* broad,
                                  const unsigned* count)
{
  scatter_exact<Columns, Weighted>(input, stride, labels, weights, rows, keys, map, broad, count);
}
}  // namespace interval

template <int Columns, unsigned Shards, bool Weighted, bool ExactAll, class Keys, class Weight>
DI void finish_band(unsigned band, const double* input, int64_t stride, Keys labels,
                    const Weight* weights, int rows, unsigned keys, double* output,
                    const digit_t* extra, const digit_t* fine, digit_t* broad, const unsigned* active)
{
  constexpr unsigned block_keys = kRepairCells / Columns;
  constexpr int bin_count = Weighted ? exact::kProductBins : exact::kFullBins;
  constexpr int origin = Weighted ? exact::kProductOrigin : 0;
  const unsigned first = band * block_keys;
  const unsigned keys_here = keys - first < block_keys ? keys - first : block_keys;
  const auto cell = first * Columns + threadIdx.x;
  if constexpr (!ExactAll && kUseCompactReplay) {
    if (*active == 0) { return; }
    const auto count = active[1];
    if (count == 0) { return; }
    const auto capacity = interval::max_compact_cells<Weighted>(keys * Columns);
    if (count <= capacity) {
      if (threadIdx.x < keys_here * Columns && fine[cell] != 0) {
        const auto slot = fine[cell] - 1;
        auto* flags = reinterpret_cast<const unsigned*>(broad + capacity * bin_count);
        rrbk_fixed_residual::finish_exact<true, bin_count, origin>(
          output + cell, broad + slot * bin_count, flags[slot]);
      }
      return;
    }
  }
  __shared__ bool redo[kRepairCells];
  bool pending = false;
  if (threadIdx.x < kRepairCells) {
    if (threadIdx.x < keys_here * Columns) {
      if constexpr (ExactAll) { pending = true; }
      else if constexpr (kUseCompactReplay) { pending = fine[cell] != 0; }
      else if constexpr (kUseInterval) {
        const auto stats = fine[cell];
        const auto e = static_cast<unsigned>(stats & kExponentMask);
        pending = e == kReplayExponent ||
                  (interval::needs_interval(e) && !interval::certify(output + cell, broad[cell], e, stats));
      }
      else { pending = !finish_one<Shards>(cell, keys * Columns, output, extra, fine, broad); }
    }
    redo[threadIdx.x] = pending;
  }
  if (!__syncthreads_or(pending)) { return; }
  __shared__ digit_t bins[kRepairCells][bin_count];
  __shared__ unsigned special[kRepairCells];
  exact::accumulate_replay_tile<Columns, Weighted, bin_count, kFinishThreads>(
    input, stride, labels, weights, rows, first, keys_here, keys_here * Columns, bins, special,
    [&](int key, int col) { const auto index = key * Columns + col; return redo[index] ? index : -1; });
  if (pending) {
    rrbk_fixed_residual::finish_exact<true, bin_count, origin>(
      output + cell, bins[threadIdx.x], special[threadIdx.x]);
  }
}

template <int Columns, unsigned Shards, bool Weighted, bool ExactAll, class Keys, class Weight>
RAFT_KERNEL finish(const double* input, int64_t stride, Keys labels, const Weight* weights,
                   int rows, unsigned keys, double* output, const digit_t* extra,
                   const digit_t* fine, digit_t* broad, const unsigned* active)
{
  finish_band<Columns, Shards, Weighted, ExactAll>(blockIdx.x, input, stride, labels, weights,
                                                  rows, keys, output, extra, fine, broad, active);
}

template <int Columns, unsigned Shards, bool Weighted, class Keys, class Weight>
RAFT_KERNEL cooperative_finish(const double* input, int64_t stride, Keys labels, const Weight* weights,
                               int rows, unsigned keys, double* output, const digit_t* extra,
                               digit_t* fine, digit_t* broad, unsigned* active)
{
  const auto cells = keys * Columns;
  const unsigned first = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned step = gridDim.x * blockDim.x;
  cuda::atomic_ref<unsigned, cuda::thread_scope_device> phase(*active);
  if ((phase.load(cuda::memory_order_relaxed) & 2u) == 0) {
    for (unsigned cell = first; cell < cells; cell += step) {
      finish_one<Shards>(cell, cells, output, extra, fine, broad);
    }
    return;
  }
  auto grid = cooperative_groups::this_grid();
  for (unsigned cell = first; cell < cells; cell += step) {
    if ((interval::prepare_cell<Shards>(cell, cells, output, extra, fine, broad) & 1u) != 0 &&
        (phase.load(cuda::memory_order_relaxed) & 1u) == 0) {
      phase.fetch_or(1u, cuda::memory_order_relaxed);
    }
  }
  grid.sync();
  if ((*active & 1u) != 0) {
    interval::accumulate<Columns, Weighted>(input, stride, labels, weights, rows, keys, output, broad, fine);
  }
  grid.sync();
  for (unsigned cell = first; cell < cells; cell += step) {
    interval::classify_cell(cell, cells, output, fine, broad, active + 1);
  }
  grid.sync();
  if (active[1] == 0) { return; }
  interval::scatter_exact<Columns, Weighted>(input, stride, labels, weights, rows, keys, fine, broad, active + 1);
  grid.sync();
  constexpr unsigned band_keys = kRepairCells / Columns;
  const auto bands = (keys + band_keys - 1) / band_keys;
  for (unsigned band = blockIdx.x; band < bands; band += gridDim.x) {
    finish_band<Columns, Shards, Weighted, false>(band, input, stride, labels, weights,
                                                 rows, keys, output, extra, fine, broad, active);
    __syncthreads();
  }
}

template <int Columns, unsigned Shards, bool Weighted, class Keys, class Weight>
bool try_finish_cooperative(const double* input, int64_t stride, Keys labels, const Weight* weights,
                            int rows, unsigned keys, double* output, const digit_t* extra,
                            digit_t* fine, digit_t* broad, unsigned* active, cudaStream_t stream, bool fixed_grid)
{
  cudaStreamCaptureStatus capture{};
  RAFT_CUDA_TRY(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone) { return false; }
  auto kernel = cooperative_finish<Columns, Shards, Weighted, Keys, Weight>;
  // The runtime checks residency. When this grid cannot be launched the
  // ordinary kernels below complete the same fixed-order reduction.
  unsigned blocks = 128;
  if (!fixed_grid) {
    int device = 0, supported = 0, sm_count = 0;
    RAFT_CUDA_TRY(cudaGetDevice(&device));
    RAFT_CUDA_TRY(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device));
    if (!supported) { return false; }
    RAFT_CUDA_TRY(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
    int blocks_per_sm = 0;
    RAFT_CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, kFinishThreads, 0));
    if (blocks_per_sm == 0) { return false; }
    blocks = static_cast<unsigned>(sm_count * std::min(2, blocks_per_sm));
  }
  void* args[]{&input, &stride, &labels, &weights, &rows, &keys, &output, &extra, &fine, &broad, &active};
  const auto result = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), dim3(blocks),
                                                 dim3(kFinishThreads), args, 0, stream);
  if (result == cudaErrorCooperativeLaunchTooLarge || result == cudaErrorNotSupported ||
      result == cudaErrorInvalidConfiguration) {
    cudaGetLastError();
    return false;
  }
  RAFT_CUDA_TRY(result);
  return true;
}

template <unsigned Threads>
RAFT_KERNEL initialize_output(double* output, unsigned cells, digit_t* scratch, unsigned words)
{
  const unsigned first = blockIdx.x * Threads + threadIdx.x;
  const unsigned step  = gridDim.x * Threads;
  for (unsigned i = first; i < words; i += step) { scratch[i] = 0; }
  for (unsigned i = first; i < cells; i += step) { output[i] = 0.0; }
}

template <class Keys, class Weight, class Workspace = rrbk_no_caller_workspace>
bool try_reduce(const double* input, int64_t stride, Keys labels, const Weight* weights,
                int64_t rows, int64_t columns, int64_t keys, double* output, cudaStream_t stream,
                bool dry_run, bool reset, Workspace workspace = {}, bool initialize = false)
{
  const auto shards = shard_count(stride, rows, columns, keys, weights != nullptr, reset);
  if (shards == 0) { return false; }
  const auto n = static_cast<unsigned>(rows), k = static_cast<unsigned>(keys);
  auto launch = [&]<int Columns, unsigned Shards, bool Weighted>() {
    const auto cells = k * Columns;
    constexpr unsigned band_keys = kRepairCells / Columns;
    const auto bands = dim3(ceildiv(k, band_keys));
    const auto bytes = storage_bytes(cells, Shards);
    try {
      rrbk_with_temporary_storage(bytes, stream, dry_run, workspace, [&](void* memory) {
        auto* extra = static_cast<digit_t*>(memory);
        auto* fine = extra + (Shards - 1) * cells;
        auto* broad = fine + Shards * cells;
        auto* active = reinterpret_cast<unsigned*>(broad + cells);
        if (initialize) {
          const auto words = static_cast<unsigned>(bytes / sizeof(digit_t));
          raft::launch_kernel(stream, dim3(std::min(512u, ceildiv(words, 256u))), dim3(256),
                              initialize_output<256>, output, cells, extra, words);
        } else {
          RAFT_CUDA_TRY(cudaMemsetAsync(extra, 0, bytes, stream));
        }
        const auto blocks = std::min(8192u, ceildiv(n * Columns, unsigned{kScatterThreads}));
        raft::launch_kernel(stream, dim3(blocks), dim3(kScatterThreads),
                           scatter<Columns, Shards, Weighted, Keys, Weight>, input, stride,
                           labels, weights, n, k, output, extra, fine, broad, active);
        if constexpr (kUseCooperative) {
          if (try_finish_cooperative<Columns, Shards, Weighted>(input, stride, labels, weights,
                static_cast<int>(n), k, output, extra, fine, broad, active, stream, initialize)) {
            return;
          }
        }
        if constexpr (kUseInterval) {
          raft::launch_kernel(stream, dim3(ceildiv(cells, 256u)), dim3(256), interval::prepare<Shards>,
                              cells, output, static_cast<const digit_t*>(extra), fine, broad, active);
          raft::launch_kernel(stream, dim3(std::min(blocks, 1024u)), dim3(kScatterThreads),
                              interval::accumulate_kernel<Columns, Weighted, Keys, Weight>, input, stride,
                              labels, weights, n, k, output, broad, fine,
                              static_cast<const unsigned*>(active));
        }
        if constexpr (kUseCompactReplay) {
          raft::launch_kernel(stream, dim3(ceildiv(cells, 256u)), dim3(256), interval::classify,
                              cells, output, fine, broad, static_cast<const unsigned*>(active), active + 1);
          raft::launch_kernel(stream, dim3(std::min(blocks, 1024u)), dim3(kScatterThreads),
                              interval::scatter_exact_kernel<Columns, Weighted, Keys, Weight>, input, stride,
                              labels, weights, n, k, static_cast<const digit_t*>(fine),
                              broad, static_cast<const unsigned*>(active + 1));
        }
        raft::launch_kernel(stream, bands, dim3(kFinishThreads),
                           finish<Columns, Shards, Weighted, false, Keys, Weight>, input, stride,
                           labels, weights, static_cast<int>(n), k, output,
                           static_cast<const digit_t*>(extra), static_cast<const digit_t*>(fine),
                           broad, static_cast<const unsigned*>(active));
      });
    } catch (const rmm::bad_alloc&) {
      if (!dry_run) {
        const digit_t* none = nullptr;
        digit_t* no_broad = nullptr;
        const unsigned* no_active = nullptr;
        raft::launch_kernel(stream, bands, dim3(kFinishThreads),
                           finish<Columns, Shards, Weighted, true, Keys, Weight>, input, stride,
                           labels, weights, static_cast<int>(n), k, output, none, none, no_broad, no_active);
      }
    }
  };
  if (columns == 1) {
    if (weights == nullptr) { launch.template operator()<1, 4, false>(); }
    else { launch.template operator()<1, 4, true>(); }
  } else if (shards == 1) {
    launch.template operator()<4, 1, true>();
  } else if (weights == nullptr) {
    launch.template operator()<4, 4, false>();
  } else {
    launch.template operator()<4, 4, true>();
  }
  return true;
}

}  // namespace raft::linalg::detail::rrbk_fp64_stream_wrap
