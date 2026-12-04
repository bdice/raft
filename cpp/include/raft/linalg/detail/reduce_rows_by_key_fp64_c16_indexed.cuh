/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_fixed_residual.cuh"
#include "reduce_rows_by_key_scratch.cuh"
#include "reduce_rows_by_key_workspace.cuh"

#include <raft/util/kernel_launch.hpp>

#include <cuda/atomic>
#include <rmm/error.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace raft::linalg::detail::rrbk_fp64_c16_indexed {

namespace exact = rrbk_exact_double;
using exact::digit_t;

constexpr int kThreads          = 128;
constexpr unsigned kRepairCells = 32;
constexpr int kFine             = 84;
constexpr int kCoarse = 57;
constexpr int kGap                 = kFine - kCoarse;
constexpr int kResidualBits        = kGap + 20;
constexpr int kCarryShift          = kResidualBits + 1;
constexpr int kCarryBits           = 64 - kCarryShift;
constexpr unsigned kFineExponent   = 1075 - kFine;
constexpr unsigned kCoarseExponent = 1075 - kCoarse;
constexpr digit_t kCarryUnit       = digit_t{1} << kCarryShift;
constexpr digit_t kCold            = 1;
constexpr digit_t kSentinel        = exact::kQuietNaN | 0x71;
constexpr unsigned kMinRowsPerKey = 768;
constexpr int kMaxRows             = (1 << 20) - 1;
static_assert(kCoarse >= 52 && kCoarse <= 60 && kCarryBits >= kCoarse - 41);

__device__ __forceinline__ digit_t add_and_read(double* slot, digit_t units)
{
  digit_t old;
  asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
               : "=l"(old)
               : "l"(slot), "l"(units)
               : "memory");
  return old;
}

__device__ __forceinline__ void add_correction(double* slot, digit_t units)
{
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" : : "l"(slot), "l"(units) : "memory");
}

__device__ __forceinline__ void mark_cold(double* slot)
{
  asm volatile("red.relaxed.gpu.global.or.b64 [%0], 1;" : : "l"(slot) : "memory");
}

struct term {
  digit_t coarse;
  long long fine;
  bool cold;
  bool negative;
};

__device__ __forceinline__ term split_product(double value, double weight)
{
  const double product    = __dmul_rn(value, weight);
  const auto bits         = exact::bits_of(product);
  const auto magnitude    = bits & ~exact::kSign;
  const unsigned exponent = (magnitude >> 52) & 2047u;
  if (exponent < kFineExponent || exponent > 1023) {
    const bool cold = magnitude != 0 || exact::needs_exact_product(value, weight, product);
    return {0, 0, cold, false};
  }
  const auto mantissa = (bits & exact::kFraction) | (digit_t{1} << 52);
  const bool negative = (bits & exact::kSign) != 0;
  digit_t coarse;
  long long residue = 0;
  if (exponent >= kCoarseExponent) {
    coarse = mantissa << (exponent - kCoarseExponent);
  } else {
    const int shift      = kCoarseExponent - exponent;
    coarse               = mantissa >> shift;
    const auto remainder = mantissa & ((digit_t{1} << shift) - 1);
    const auto half      = digit_t{1} << (shift - 1);
    const bool increment = remainder > half || (remainder == half && (coarse & 1) != 0);
    coarse += increment;
    residue = static_cast<long long>(remainder << (exponent - kFineExponent)) -
              (static_cast<long long>(increment) << kGap);
  }
  return {negative ? digit_t{0} - coarse : coarse,
          negative ? -residue : residue,
          false,
          negative};
}

template <int Bits>
__device__ __forceinline__ long long sign_extend(digit_t x)
{
  constexpr auto sign = digit_t{1} << (Bits - 1);
  return static_cast<long long>((x & ((sign << 1) - 1)) ^ sign) - static_cast<long long>(sign);
}

static __device__ __noinline__ double round_wide(digit_t coarse, long long carry, long long fine)
{
  // Sign-extend the coarse word before adding its independent wrap count.
  const auto coarse_high =
    static_cast<digit_t>(carry) - static_cast<digit_t>((coarse & exact::kSign) != 0);
  const auto shifted = coarse << kGap;
  auto high          = (coarse_high << kGap) | (coarse >> (64 - kGap));
  auto low           = shifted + static_cast<digit_t>(fine);
  high += static_cast<digit_t>(fine >> 63) + (low < shifted);
  const auto sign = high & exact::kSign;
  if (sign != 0) {
    low  = digit_t{0} - low;
    high = ~high + (low == 0);
  }
  if ((high | low) == 0) { return 0.0; }
  int leading   = high != 0 ? 127 - __clzll(high) : 63 - __clzll(low);
  const int cut = leading - 52;
  digit_t significand;
  if (cut > 0) {
    // |sum| < 2^21, hence at most 105 q84 bits and cut <= 52.
    significand     = (low >> cut) | (high << (64 - cut));
    const auto half = digit_t{1} << (cut - 1);
    const auto tail = low & ((half << 1) - 1);
    if (tail > half || (tail == half && (significand & 1) != 0)) {
      if (++significand == (digit_t{1} << 53)) {
        significand >>= 1;
        ++leading;
      }
    }
  } else {
    significand = low << -cut;
  }
  const auto exponent = static_cast<digit_t>(leading - kFine + 1023);
  return exact::value_of(sign | (exponent << 52) | (significand & exact::kFraction));
}

__device__ __forceinline__ double finish_word(digit_t coarse, digit_t correction)
{
  if (correction & kCold) { return exact::value_of(kSentinel); }
  const auto fine = sign_extend<kResidualBits>(correction >> 1);
  const auto carry =
    sign_extend<kCarryBits>((correction - (static_cast<digit_t>(fine) << 1)) >> kCarryShift);
  if (carry != 0) { return round_wide(coarse, carry, fine); }
  const double value = __ll2double_rn(static_cast<long long>(coarse));
  // The subtraction is modulo 2^64 to cover values rounded to +2^63.
  const auto represented =
    value == 0x1p63 ? exact::kSign : static_cast<digit_t>(__double2ll_rz(value));
  const auto residual = static_cast<long long>(coarse - represented);
  const auto tail     = residual * (1ll << kGap) + fine;
  // The head is an exact binary64 integer and the combined tail is <2^53.
  // Scaling both is exact and the final addition rounds only once.
  constexpr double coarse_scale = std::bit_cast<double>(digit_t{1023 - kCoarse} << 52);
  return __dadd_rn(value * coarse_scale, __ll2double_rn(tail) * 0x1p-84);
}

template <int Columns, unsigned Shards, bool Weighted, class Keys, class Weight>
DI void scatter_words(const double* input, int64_t stride, Keys labels, const Weight* weights,
                          unsigned rows, unsigned keys, double* output, double* extra, double* corrections)
{
  const unsigned cells = keys * Columns;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * Columns;
       i += blockDim.x * gridDim.x) {
    const unsigned row = i / Columns;
    const auto k = static_cast<uint64_t>(labels[row]);
    if (k >= keys) { continue; }
    const unsigned shard = row & (Shards - 1);
    const unsigned cell = static_cast<unsigned>(k) * Columns + i % Columns;
    auto* value = shard == 0 ? output + cell : extra + (shard - 1) * cells + cell;
    auto* correction = corrections + shard * cells + cell;
    const auto q = split_product(input[static_cast<int64_t>(row) * stride + i % Columns],
                                       Weighted ? static_cast<double>(weights[row]) : 1.0);
    if (q.cold) { mark_cold(correction); continue; }
    digit_t fix = static_cast<digit_t>(q.fine) << 1;
    if (q.coarse) {
      const auto old = add_and_read(value, q.coarse);
      if ((~(old ^ q.coarse) & (old ^ (old + q.coarse)) & exact::kSign) != 0) {
        fix += q.negative ? digit_t{0} - kCarryUnit : kCarryUnit;
      }
    }
    if (fix) { add_correction(correction, fix); }
  }
}

template <int Columns, unsigned Shards, bool Weighted, class Keys, class Weight>
DI void scatter_with_exponents(const double* input, int64_t stride, Keys labels, const Weight* weights,
                          unsigned rows, unsigned keys, double* output, double* extra, double* corrections, unsigned* exponents)
{
  const unsigned cells = keys * Columns;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * Columns;
       i += blockDim.x * gridDim.x) {
    const unsigned row = i / Columns;
    const auto k = static_cast<uint64_t>(labels[row]);
    if (k >= keys) { continue; }
    const unsigned shard = row & (Shards - 1);
    const unsigned cell = static_cast<unsigned>(k) * Columns + i % Columns;
    auto* value = shard == 0 ? output + cell : extra + (shard - 1) * cells + cell;
    auto* correction = corrections + shard * cells + cell;
    const auto x = input[static_cast<int64_t>(row) * stride + i % Columns];
    const double weight = Weighted ? static_cast<double>(weights[row]) : 1.0;
    const auto q = split_product(x, weight);
    if (q.cold) {
      const auto product = __dmul_rn(x, weight);
      const unsigned exponent = exact::exponent_of(exact::bits_of(product));
      // Warm terms have exponent <=1023. A zero exponent can represent a
      // weighted extended product, so defer it to the original exact replay.
      atomicMax(exponents + cell, exponent == 0 ? 2047u : max(exponent, 1023u));
      continue;
    }
    digit_t fix = static_cast<digit_t>(q.fine) << 1;
    if (q.coarse) {
      const auto old = add_and_read(value, q.coarse);
      if ((~(old ^ q.coarse) & (old ^ (old + q.coarse)) & exact::kSign) != 0) {
        fix += q.negative ? digit_t{0} - kCarryUnit : kCarryUnit;
      }
    }
    if (fix) { add_correction(correction, fix); }
  }
}

template <unsigned Shards>
DI double combine(unsigned cell, unsigned cells, const double* output,
                  const double* extra, const double* corrections)
{
  digit_t word = exact::bits_of(output[cell]), fix = exact::bits_of(corrections[cell]);
  digit_t cold = fix & 1;
  fix &= ~1ull;
#pragma unroll
  for (unsigned s = 1; s < Shards; ++s) {
    const auto q = exact::bits_of(extra[(s - 1) * cells + cell]);
    const auto correction = exact::bits_of(corrections[s * cells + cell]);
    cold |= correction & 1;
    fix += correction & ~1ull;
    if (~(word ^ q) & (word ^ (word + q)) & exact::kSign) {
      fix += (q & exact::kSign) ? digit_t{0} - kCarryUnit : kCarryUnit;
    }
    word += q;
  }
  return finish_word(word, fix | cold);
}


constexpr unsigned columns = 16, shards = 4;
constexpr unsigned exponent_bits = 12, forced = 2047, pending = 2048;
constexpr digit_t exponent_mask = (digit_t{1} << exponent_bits) - 1;
constexpr int width = 38, positive_bit = exponent_bits, negative_bit = positive_bit + 21;
constexpr digit_t count_mask = (digit_t{1} << 21) - 1;
static_assert(width + 20 < 63 && 81 - width + 20 == 63);
static_assert(negative_bit + 21 <= 64);

static __global__ void prepare(unsigned cells, double* output, double* extra, double* corrections,
                               unsigned* active, const unsigned* exponents)
{
  // The sampled interval has already accumulated all admitted cells. Publish
  // the common bound, or turn any missed outlier into a mandatory exact replay.
  const unsigned sampled = active[1];
  if (sampled != 0) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) {
      auto* stats = reinterpret_cast<digit_t*>(corrections);
      stats[i] |= (stats[i] & (digit_t{1} << 63)) ? forced : sampled;
    }
    if (i == 0) { *active = 1; }
    return;
  }
  const unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
  bool cold = false;
  if (cell < cells) {
    const unsigned bound = exponents ? exponents[cell] : 0;
    const auto result = bound ? 0.0 : combine<shards>(cell, cells, output, extra, corrections);
    cold = bound || exact::bits_of(result) == kSentinel;
    // No other thread reads the shard words for this cell during this launch.
    reinterpret_cast<digit_t*>(corrections)[cell] = cold ? (bound ? bound : pending) : 0;
    output[cell] = cold ? 0.0 : result;
    if (cold) { extra[cell] = 0.0; }
  }
  const auto ballot = __ballot_sync(0xffffffffu, cold);
  if (ballot && (threadIdx.x & 31u) == 0) { atomicExch(active, 1u); }
}

DI void max_exponent(digit_t* stats, unsigned exponent)
{
  cuda::atomic_ref<digit_t, cuda::thread_scope_device> word(*stats);
  auto old = word.load(cuda::memory_order_relaxed);
  while (old != 0 && (old == pending || old < exponent) &&
         !word.compare_exchange_weak(old, exponent, cuda::memory_order_relaxed)) {}
}

template <bool Weighted, class Keys, class Weight>
RAFT_KERNEL find_exponents(const double* input, int64_t stride, Keys labels, const Weight* weights,
                           unsigned rows, unsigned keys, digit_t* stats, const unsigned* active)
{
  if (active[1] != 0 || *active == 0) { return; }
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * columns;
       i += blockDim.x * gridDim.x) {
    const unsigned row = i / columns;
    const auto key = static_cast<uint64_t>(labels[row]);
    if (key >= keys) { continue; }
    const unsigned col = i % columns, cell = static_cast<unsigned>(key) * columns + col;
    cuda::atomic_ref<digit_t, cuda::thread_scope_device> word(stats[cell]);
    const auto known = word.load(cuda::memory_order_relaxed);
    if (known == 0 || known == forced) { continue; }
    const auto x = input[static_cast<int64_t>(row) * stride + col];
    const double w = Weighted ? static_cast<double>(weights[row]) : 1.0;
    const auto p = Weighted ? __dmul_rn(x, w) : x;
    const auto e = exact::exponent_of(exact::bits_of(p));
    const auto next = e == 2047 || (Weighted && exact::needs_exact_product(x, w, p))
                        ? forced : max(e, 1);
    if (known == pending || known < next) { max_exponent(stats + cell, next); }
  }
}

DI bool interval_exponent(unsigned value) { return value > 0 && value < forced; }
DI int origin_of(unsigned largest) { return max(static_cast<int>(largest) - 29, 0); }

DI void add_interval_product(double p, unsigned largest, double* low_word,
                             double* high_word, digit_t* stats)
{
  constexpr auto mask = (digit_t{1} << width) - 1;
  const auto bits = exact::bits_of(p);
  const int e = exact::exponent_of(bits);
  auto mantissa = (bits & exact::kFraction) | (e == 0 ? 0 : digit_t{1} << 52);
  if (mantissa == 0) { return; }
  const bool negative = (bits & exact::kSign) != 0;
  int shift = max(e - 1, 0) - origin_of(largest);
  bool discarded = false;
  if (shift < 0) {
    const auto kept = shift <= -53 ? 0 : mantissa >> -shift;
    discarded = shift <= -53 || mantissa != (kept << -shift);
    mantissa = kept;
    shift = 0;
  }
  // The recorded exponent bounds every term. Clamping the origin only decreases shift.
  auto low = (mantissa << shift) & mask;
  auto upper = mantissa >> (width - shift);
  if (negative) { low = digit_t{0} - low; upper = digit_t{0} - upper; }
  if (low != 0) { add_correction(low_word, low); }
  if (upper != 0) { add_correction(high_word, upper); }
  if (discarded) {
    cuda::atomic_ref<digit_t, cuda::thread_scope_device> word(*stats);
    word.fetch_add(digit_t{1} << (negative ? negative_bit : positive_bit),
                                  cuda::memory_order_relaxed); }
}

template <bool Weighted, class Keys, class Weight>
RAFT_KERNEL accumulate(const double* input, int64_t stride, Keys labels, const Weight* weights,
                        unsigned rows, unsigned keys, double* output, double* high,
                        digit_t* stats, const unsigned* active)
{
  if (active[1] != 0 || *active == 0) { return; }
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * columns;
       i += blockDim.x * gridDim.x) {
    const unsigned row = i / columns;
    const auto key = static_cast<uint64_t>(labels[row]);
    if (key >= keys) { continue; }
    const unsigned col = i % columns, cell = static_cast<unsigned>(key) * columns + col;
    cuda::atomic_ref<digit_t, cuda::thread_scope_device> word(stats[cell]);
    const unsigned largest = word.load(cuda::memory_order_relaxed) & exponent_mask;
    if (!interval_exponent(largest)) { continue; }
    const double x = input[static_cast<int64_t>(row) * stride + col];
    const double p = Weighted ? __dmul_rn(x, static_cast<double>(weights[row])) : x;
    add_interval_product(p, largest, output + cell, high + cell, stats + cell);
  }
}

// Sampling only chooses an implementation. The scatter checks every product
// against the guessed upper bound and never accepts a cell that exceeded it.
template <bool Weighted, class Keys, class Weight>
RAFT_KERNEL initialize_and_choose(const double* input, int64_t stride, Keys labels,
                                   const Weight* weights, unsigned rows, unsigned keys,
                                   digit_t* scratch, unsigned clear_words, unsigned* active)
{
  // Only this block writes the control word, which follows the cleared scratch.
  for (unsigned word = blockIdx.x * blockDim.x + threadIdx.x; word < clear_words;
       word += blockDim.x * gridDim.x) {
    scratch[word] = 0;
  }
  if (blockIdx.x != 0) { return; }
  __shared__ unsigned minimum, maximum;
  if (threadIdx.x == 0) { minimum = 2047; maximum = 0; }
  __syncthreads();
  unsigned lo = 2047, hi = 0;
  constexpr unsigned samples = 1024;
  for (unsigned j = threadIdx.x; j < samples; j += blockDim.x) {
    const unsigned row = static_cast<uint64_t>(j) * rows / samples;
    if (static_cast<uint64_t>(labels[row]) >= keys) { continue; }
    const auto x = input[static_cast<int64_t>(row) * stride + (j % columns)];
    const double p = Weighted ? __dmul_rn(x, static_cast<double>(weights[row])) : x;
    const unsigned exponent = exact::exponent_of(exact::bits_of(p));
    if (exponent != 0) { lo = min(lo, exponent); }
    hi = max(hi, exponent);
  }
  for (int delta = 16; delta != 0; delta /= 2) {
    lo = min(lo, __shfl_down_sync(0xffffffffu, lo, delta));
    hi = max(hi, __shfl_down_sync(0xffffffffu, hi, delta));
  }
  if ((threadIdx.x & 31u) == 0) { atomicMin(&minimum, lo); atomicMax(&maximum, hi); }
  __syncthreads();
  if (threadIdx.x == 0) {
    active[0] = 0;
    // Headroom is a hint. Every loaded product must still satisfy the bound.
    active[1] = maximum > 1023 && maximum < 2046 && maximum - minimum <= 96 ? maximum + 1 : 0;
  }
}

template <bool RecordExponents, bool Weighted, class Keys, class Weight>
RAFT_KERNEL scatter_selected(const double* input, int64_t stride, Keys labels,
                             const Weight* weights, unsigned rows, unsigned keys, double* output,
                             double* extra, double* corrections, const unsigned* active,
                             unsigned* exponents)
{
  if constexpr (!RecordExponents) {
    scatter_words<columns, shards, Weighted>(input, stride, labels, weights, rows, keys,
                                             output, extra, corrections);
    return;
  }
  const unsigned sampled = active[1];
  if (sampled == 0) {
    scatter_with_exponents<columns, shards, Weighted>(input, stride, labels, weights, rows, keys,
                                                      output, extra, corrections, exponents);
    return;
  }
  auto* stats = reinterpret_cast<digit_t*>(corrections);
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * columns;
       i += blockDim.x * gridDim.x) {
    const unsigned row = i / columns;
    const auto key = static_cast<uint64_t>(labels[row]);
    if (key >= keys) { continue; }
    const unsigned col = i % columns, cell = static_cast<unsigned>(key) * columns + col;
    const auto x = input[static_cast<int64_t>(row) * stride + col];
    const double weight = Weighted ? static_cast<double>(weights[row]) : 1.0;
    const double p = Weighted ? __dmul_rn(x, weight) : x;
    const unsigned exponent = exact::exponent_of(exact::bits_of(p));
    if (exponent > sampled || (Weighted && exponent == 0 && exact::needs_exact_product(x, weight, p))) {
      cuda::atomic_ref<digit_t, cuda::thread_scope_device> word(stats[cell]);
      word.fetch_or(digit_t{1} << 63, cuda::memory_order_relaxed);
      continue;
    }
    add_interval_product(p, sampled, output + cell, extra + cell, stats + cell);
  }
}

DI double endpoint(long long low, digit_t high, int origin)
{
  constexpr int split = exact::kDigitBits - width;
  digit_t digits[3] = {static_cast<digit_t>(low) + ((high & ((digit_t{1} << split) - 1)) << width),
                       static_cast<digit_t>(static_cast<long long>(high) >> split), 0};
  return exact::round_bins<3>(digits, origin);
}

DI bool certify(double* output, double high, digit_t stats)
{
  const auto exponent = static_cast<unsigned>(stats & exponent_mask);
  if (!interval_exponent(exponent)) { return false; }
  const auto lo = static_cast<long long>(exact::bits_of(*output));
  const auto upper_units = exact::bits_of(high);
  const auto positive = static_cast<long long>((stats >> positive_bit) & count_mask);
  const auto negative = static_cast<long long>((stats >> negative_bit) & count_mask);
  const auto origin = origin_of(exponent);
  const double lower = endpoint(lo - negative, upper_units, origin);
  if (positive || negative) {
    const double upper = endpoint(lo + positive, upper_units, origin);
    if (exact::bits_of(lower) != exact::bits_of(upper)) { return false; }
  }
  *output = lower;
  return true;
}

template <bool Weighted, bool ExactAll, class Keys, class Weight>
RAFT_KERNEL finish(const double* input, int64_t stride, Keys labels, const Weight* weights,
                   int rows, unsigned keys, double* output, const double* high,
                   const digit_t* stats, const unsigned* active)
{
  if constexpr (!ExactAll) {
    if (*active == 0) { return; }
  }
  constexpr unsigned block_keys = kRepairCells / columns;
  constexpr int bin_count = Weighted ? exact::kProductBins : exact::kFullBins;
  constexpr int origin = Weighted ? exact::kProductOrigin : 0;
  const unsigned first = blockIdx.x * block_keys;
  const unsigned keys_here = min(keys - first, block_keys);
  const unsigned cell = first * columns + threadIdx.x;
  __shared__ bool redo[kRepairCells];
  bool repair = false;
  if (threadIdx.x < kRepairCells) {
    if (threadIdx.x < keys_here * columns) {
      if constexpr (ExactAll) { repair = true; }
      else { repair = stats[cell] != 0 && !certify(output + cell, high[cell], stats[cell]); }
    }
    redo[threadIdx.x] = repair;
  }
  if (!__syncthreads_or(repair)) { return; }
  __shared__ digit_t bins[kRepairCells][bin_count];
  __shared__ unsigned special[kRepairCells];
  exact::accumulate_replay_tile<columns, Weighted, bin_count, kThreads>(
    input, stride, labels, weights, rows, first, keys_here, keys_here * columns, bins, special,
    [&](int key, int col) { const int i = key * columns + col; return redo[i] ? i : -1; });
  if (repair) {
    rrbk_fixed_residual::finish_exact<true, bin_count, origin>(
      output + cell, bins[threadIdx.x], special[threadIdx.x]);
  }
}


inline bool record_exponents(int64_t keys) { return keys <= 1092; }

// This workspace is used only in reset mode, after the normal public output clear.
inline std::size_t workspace_bytes(int64_t stride, int64_t rows, int64_t cols, int64_t keys, bool reset)
{
  if (!reset || cols != columns || keys < 768 || keys > 1152 ||
      rows < static_cast<int64_t>(kMinRowsPerKey) * keys ||
      rows > kMaxRows || stride < cols ||
      stride > (std::numeric_limits<int64_t>::max() / sizeof(double) - cols) / rows) {
    return 0;
  }
  const auto cells = static_cast<std::size_t>(keys) * columns;
  return (2 * shards - 1) * cells * sizeof(double) + sizeof(digit_t) +
         (record_exponents(keys) ? cells * sizeof(unsigned) : 0);
}

template <class Keys, class Weight, class Workspace = rrbk_no_caller_workspace>
bool try_reduce(const double* input, int64_t stride, Keys labels, const Weight* weights,
                int64_t rows, int64_t cols, int64_t keys, double* output, cudaStream_t stream,
                bool dry, bool reset, Workspace workspace = {})
{
  const auto bytes = workspace_bytes(stride, rows, cols, keys, reset);
  if (bytes == 0) { return false; }
  const auto k = static_cast<unsigned>(keys), n = static_cast<unsigned>(rows);
  const unsigned cells = k * columns;
  const auto bands = dim3(ceildiv(k, kRepairCells / columns));
  auto launch = [&]<bool Weighted>() {
    try {
      auto submit = [&](void* scratch) {
        auto* extra = static_cast<double*>(scratch);
        auto* corrections = extra + (shards - 1) * cells;
        auto* active = reinterpret_cast<unsigned*>(static_cast<std::byte*>(scratch) + bytes - sizeof(digit_t));
        auto* stats = reinterpret_cast<digit_t*>(corrections);
        auto* exponents = record_exponents(keys) ? reinterpret_cast<unsigned*>(corrections + shards * cells) : nullptr;
        const auto scatter_grid = dim3(std::min(8192u, ceildiv(n * columns, 256u)));
        const auto* active_read = static_cast<const unsigned*>(active);
        if (exponents) {
          raft::launch_kernel(stream, dim3(256), dim3(256), initialize_and_choose<Weighted, Keys, Weight>,
                              input, stride, labels, weights, n, k, static_cast<digit_t*>(scratch),
                              static_cast<unsigned>(bytes / sizeof(digit_t) - 1), active);
          raft::launch_kernel(stream, scatter_grid, dim3(256), scatter_selected<true, Weighted, Keys, Weight>,
                              input, stride, labels, weights, n, k, output, extra, corrections,
                              active_read, exponents);
        } else {
          RAFT_CUDA_TRY(cudaMemsetAsync(extra, 0, bytes, stream));
          raft::launch_kernel(stream, scatter_grid, dim3(256), scatter_selected<false, Weighted, Keys, Weight>,
                              input, stride, labels, weights, n, k, output, extra, corrections,
                              active_read, exponents);
        }
        raft::launch_kernel(stream, dim3(ceildiv(cells, 256u)), dim3(256),
                            prepare, cells, output, extra, corrections, active,
                            static_cast<const unsigned*>(exponents));
        const auto cold_grid = dim3(std::min(1024u, scatter_grid.x));
        if (!exponents) {
          raft::launch_kernel(stream, cold_grid, dim3(256), find_exponents<Weighted, Keys, Weight>,
                              input, stride, labels, weights, n, k, stats, active_read);
        }
        raft::launch_kernel(stream, cold_grid, dim3(256), accumulate<Weighted, Keys, Weight>,
                            input, stride, labels, weights, n, k, output, extra, stats, active_read);
        raft::launch_kernel(stream, bands, dim3(kThreads), finish<Weighted, false, Keys, Weight>,
                            input, stride, labels, weights, static_cast<int>(n), k, output,
                            static_cast<const double*>(extra), static_cast<const digit_t*>(stats),
                            active_read);
      };
      if constexpr (std::is_same_v<Workspace, rrbk_no_caller_workspace>) {
        rrbk_scratch_buffer scratch(bytes, stream, !dry);
        if (!dry) { submit(scratch.data()); }
      } else {
        rrbk_with_temporary_storage(bytes, stream, dry, workspace, submit);
      }
    } catch (const rmm::bad_alloc&) {
      if (!dry) {
        raft::launch_kernel(stream, bands, dim3(kThreads), finish<Weighted, true, Keys, Weight>,
                            input, stride, labels, weights, static_cast<int>(n), k, output,
                            static_cast<const double*>(nullptr), static_cast<const digit_t*>(nullptr),
                            static_cast<const unsigned*>(nullptr));
      }
    }
  };
  if (weights) { launch.template operator()<true>(); }
  else { launch.template operator()<false>(); }
  return true;
}

}  // namespace raft::linalg::detail::rrbk_fp64_c16_indexed
