/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/atomic>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace raft::linalg::detail::rrbk_exact_double {

using digit_t = unsigned long long;

constexpr int kMaxRows = 4'000'000;
constexpr int kMinKeys = 512;
constexpr int kMaxKeys = 65'536;
constexpr int kDigitBits = 40;
constexpr digit_t kDigitMask = (digit_t{1} << kDigitBits) - 1;
constexpr digit_t kSign = digit_t{1} << 63;
constexpr digit_t kFraction = (digit_t{1} << 52) - 1;
constexpr digit_t kInfinity = digit_t{2047} << 52;
constexpr digit_t kQuietNaN = kInfinity | (digit_t{1} << 51);
constexpr int kFullBins = 54;
static_assert(kFullBins * kDigitBits > 2098 + 22);

enum : unsigned { kPositiveInf = 1, kNegativeInf = 2, kNaN = 4 };

__device__ __forceinline__ digit_t bits_of(double value)
{
  return static_cast<digit_t>(__double_as_longlong(value));
}

__device__ __forceinline__ double value_of(digit_t bits)
{
  return __longlong_as_double(static_cast<long long>(bits));
}

__device__ __forceinline__ int exponent_of(digit_t bits)
{
  return static_cast<int>((bits >> 52) & 2047u);
}

__device__ __forceinline__ unsigned nonfinite_flag(digit_t bits)
{
  if ((bits & kFraction) != 0) { return kNaN; }
  return (bits & kSign) != 0 ? kNegativeInf : kPositiveInf;
}

// Split an integer into base-2^40 digits without shifting any 64-bit word by 64 or more.
// Signed additions use two's-complement unsigned representation for exact modular atomics.
template <class Add>
__device__ __forceinline__ void add_shifted(digit_t magnitude,
                                           int shift,
                                           bool negative,
                                           Add add)
{
  if (magnitude == 0) { return; }
  int index = shift / kDigitBits;
  const int offset = shift % kDigitBits;
  const int capacity = kDigitBits - offset;
  const auto first = (magnitude & ((digit_t{1} << capacity) - 1)) << offset;
  if (first != 0) { add(index, negative ? digit_t{0} - first : first); }
  magnitude >>= capacity;
  while (magnitude != 0) {
    const auto part = magnitude & kDigitMask;
    ++index;
    if (part != 0) { add(index, negative ? digit_t{0} - part : part); }
    magnitude >>= kDigitBits;
  }
}

template <class Add>
__device__ __forceinline__ unsigned add_product(digit_t bits, Add add, int offset = 0)
{
  const int exponent = exponent_of(bits);
  if (exponent == 2047) { return nonfinite_flag(bits); }
  const auto mantissa = (bits & kFraction) | (exponent == 0 ? 0 : digit_t{1} << 52);
  add_shifted(mantissa, offset + (exponent == 0 ? 0 : exponent - 1),
              (bits & kSign) != 0, add);
  return 0;
}

// Largest finite product occupies bit 4195 in units of 2^-2148. Leave
// another 22 bits for the maximum admitted number of rows.
constexpr int kProductBins = 106;
constexpr int kProductOrigin = -1074;
static_assert(kProductBins * kDigitBits > 4196 + 22);

__device__ __forceinline__ bool needs_exact_product(double value, double weight, double product)
{
  const auto p = bits_of(product) & ~kSign;
  if (p >= (digit_t{1} << 52) && p != kInfinity) { return false; }
  const auto v = bits_of(value) & ~kSign;
  const auto w = bits_of(weight) & ~kSign;
  return v != 0 && v < kInfinity && w != 0 && w < kInfinity;
}

// The bucket path normally only needs one FMA. Exponents cheaply reject
// ordinary products before investigating possible overflow or subnormals.
__device__ __forceinline__ bool maybe_exact_product(double value, double weight)
{
  const auto v = bits_of(value) & ~kSign;
  const auto w = bits_of(weight) & ~kSign;
  if (v == 0 || v >= kInfinity || w == 0 || w >= kInfinity) { return false; }
  const auto a = exponent_of(v), b = exponent_of(w);
  return (a == 0 || b == 0 || a + b <= 1024 || a + b >= 3068) &&
         needs_exact_product(value, weight, __dmul_rn(value, weight));
}

template <class Add>
__device__ __forceinline__ unsigned add_weighted_product(double value, double weight, Add add)
{
  const double product = __dmul_rn(value, weight);
  if (!needs_exact_product(value, weight, product)) {
    // Keeping ordinary rounded terms here makes replay agree with the fast
    // path even when arithmetic scheduling changes the residual flag.
    return add_product(bits_of(product), add, -kProductOrigin);
  }
  const auto a = bits_of(value), b = bits_of(weight);
  const int ea = exponent_of(a), eb = exponent_of(b);
  const auto ma = (a & kFraction) | (ea == 0 ? 0 : digit_t{1} << 52);
  const auto mb = (b & kFraction) | (eb == 0 ? 0 : digit_t{1} << 52);
  const int offset = (ea == 0 ? 0 : ea - 1) + (eb == 0 ? 0 : eb - 1);
  const bool negative = ((a ^ b) & kSign) != 0;
  // The halves have disjoint bits. Their combined contribution to any
  // base-2^40 digit remains at most 2^40-1, counting both atomics.
  add_shifted(ma * mb, offset, negative, add);
  add_shifted(__umul64hi(ma, mb), offset + 64, negative, add);
  return 0;
}

__device__ __forceinline__ void inject_hot(digit_t value, int shift, digit_t* digits)
{
  const bool negative = (value & kSign) != 0;
  add_shifted(negative ? digit_t{0} - value : value, shift, negative,
              [&](int index, digit_t addend) { digits[index] += addend; });
}

__device__ __forceinline__ digit_t extract_bits(const digit_t* digits, int start, int count)
{
  digit_t value = 0;
  int filled = 0;
  while (filled < count) {
    const int offset = start % kDigitBits;
    const int available = kDigitBits - offset;
    const int remaining = count - filled;
    const int size = available < remaining ? available : remaining;
    const auto limb = (digits[start / kDigitBits] >> offset) & ((digit_t{1} << size) - 1);
    value |= limb << filled;
    start += size;
    filled += size;
  }
  return value;
}

template <int N>
__device__ __forceinline__ double round_bins(digit_t* digits, int origin)
{
  long long carry = 0;
  for (int index = 0; index < N; ++index) {
    const long long signed_digit = static_cast<long long>(digits[index]) + carry;
    carry = signed_digit >> kDigitBits;
    digits[index] = static_cast<digit_t>(signed_digit) & kDigitMask;
  }
  const bool negative = carry < 0;
  if (negative) {
    digit_t one = 1;
    for (int index = 0; index < N; ++index) {
      const auto limb = (digits[index] ^ kDigitMask) + one;
      digits[index] = limb & kDigitMask;
      one = limb >> kDigitBits;
    }
  }
  int top = N - 1;
  while (top >= 0 && digits[top] == 0) {
    --top;
  }
  if (top < 0) { return 0.0; }
  const digit_t sign = negative ? kSign : 0;
  int highest_local = top * kDigitBits + 63 - __clzll(digits[top]);
  int highest = origin + highest_local;
  if (origin < 0) {
    // Round once from the exact product lattice. The normal guard/sticky
    // bits are also required when a value is close to the subnormal grid.
    const int cut = max(-origin, highest_local - 52);
    const int width = highest_local - cut + 1;
    auto significand = width <= 0 ? digit_t{0} : extract_bits(digits, cut, width);
    const int guard = cut - 1;
    const int limb = guard / kDigitBits;
    const int bit = guard % kDigitBits;
    const auto guard_digit = digits[limb];
    if (((guard_digit >> bit) & 1u) != 0) {
      bool sticky = (guard_digit & ((digit_t{1} << bit) - 1)) != 0;
      for (int i = 0; i < limb && !sticky; ++i) { sticky = digits[i] != 0; }
      if (sticky || (significand & 1u) != 0) { ++significand; }
    }
    if (highest < 52) { return value_of(sign | significand); }
    if (significand == (digit_t{1} << 53)) {
      significand >>= 1;
      ++highest;
    }
    const int exponent = highest - 51;
    if (exponent >= 2047) { return value_of(sign | kInfinity); }
    return value_of(sign | (static_cast<digit_t>(exponent) << 52) | (significand & kFraction));
  }
  if (highest < 52) {
    // The minimum input unit is already one binary64 subnormal. There is no discarded bit.
    return value_of(sign | (extract_bits(digits, 0, highest_local + 1) << origin));
  }
  digit_t significand = 0;
  if (highest_local <= 52) {
    significand = extract_bits(digits, 0, highest_local + 1) << (52 - highest_local);
  } else {
    const int shift = highest_local - 52;
    significand = extract_bits(digits, shift, 53);
    const int guard_index = shift - 1;
    const int guard_limb = guard_index / kDigitBits;
    const int guard_offset = guard_index % kDigitBits;
    const auto guard_word = digits[guard_limb];
    if (((guard_word >> guard_offset) & 1) != 0) {
      bool sticky = (guard_word & ((digit_t{1} << guard_offset) - 1)) != 0;
      for (int index = 0; index < guard_limb && !sticky; ++index) {
        sticky = digits[index] != 0;
      }
      if (sticky || (significand & 1) != 0) { ++significand; }
      if (significand == (digit_t{1} << 53)) {
        significand >>= 1;
        ++highest;
      }
    }
  }
  const int exponent = highest - 51;
  if (exponent >= 2047) { return value_of(sign | kInfinity); }
  return value_of(sign | (static_cast<digit_t>(exponent) << 52) | (significand & kFraction));
}

__device__ __forceinline__ void add_to_output(double* destination,
                                             double finite_delta,
                                             unsigned special)
{
  const double previous = *destination;
  if ((special & kNaN) != 0 || (special & (kPositiveInf | kNegativeInf)) ==
                                 (kPositiveInf | kNegativeInf)) {
    *destination = value_of(kQuietNaN);
    return;
  }
  if (special == 0 && (bits_of(previous) & ~kSign) == kInfinity) {
    // A finite total that overflows only at final rounding does not cancel existing infinity.
    return;
  }
  const double delta = special == 0 ? finite_delta
                       : (special & kNegativeInf) != 0 ? value_of(kSign | kInfinity)
                                                        : value_of(kInfinity);
  const double sum = __dadd_rn(previous, delta);
  *destination = (bits_of(sum) & ~kSign) > kInfinity ? value_of(kQuietNaN) : sum;
}

__device__ __forceinline__ digit_t magnitude(double x) { return bits_of(x) & ~kSign; }

// RN FastTwoSum. Explicit magnitude ordering satisfies its |a| >= |b| precondition.
// PTX atom.add.f64 is RN-even and the global FTZ exception applies to atom.add.f32.
// Therefore sum is exactly the value written by the atomic that returned old, even if
// another thread updated the accumulator since. Check all potentially nonfinite steps.
__device__ __forceinline__ bool atomic_residual(double old, double input, double& remainder)
{
  const auto old_magnitude = magnitude(old);
  const auto input_magnitude = magnitude(input);
  if (old_magnitude >= kInfinity || input_magnitude >= kInfinity) { return false; }
  if (old_magnitude == 0 || input_magnitude == 0) {
    remainder = 0.0;
    return true;
  }
  const double a = old_magnitude < input_magnitude ? input : old;
  const double b = old_magnitude < input_magnitude ? old : input;
  const double sum = __dadd_rn(a, b);
  const double b_rounded = __dsub_rn(sum, a);
  remainder = __dsub_rn(b, b_rounded);
  return magnitude(sum) < kInfinity && magnitude(b_rounded) < kInfinity &&
         magnitude(remainder) < kInfinity;
}

__device__ __forceinline__ bool marked(const unsigned* bitmap, unsigned index)
{
  return (bitmap[index >> 5] & (1u << (index & 31))) != 0;
}

__device__ __forceinline__ void mark_seen(unsigned* bitmap, unsigned key)
{
  const unsigned bit = 1u << (key & 31);
  auto* address = bitmap + (key >> 5);
  cuda::atomic_ref<unsigned, cuda::thread_scope_device> word(*address);
  if ((word.load(cuda::memory_order_relaxed) & bit) == 0) { atomicOr(address, bit); }
}

__device__ __forceinline__ void mark_fallback(unsigned* bitmap, unsigned cell)
{
  atomicOr(bitmap + (cell >> 5), 1u << (cell & 31));
}

template <typename Weight>
__device__ __forceinline__ double rounded_product(const double* matrix,
                                                   int64_t lda,
                                                   int row,
                                                   int col,
                                                   const Weight* weights)
{
  const double value = matrix[static_cast<int64_t>(row) * lda + col];
  return weights == nullptr ? value : __dmul_rn(value, static_cast<double>(weights[row]));
}

// Accumulate one CTA-selected tile of exact replay outputs. The caller
// owns the cell mapping and any barrier between the tile's final stores
// and the next tile's initialization.
template <int Columns,
          bool Weighted,
          int Bins,
          int Threads,
          typename KeyIt,
          typename Weight,
          typename Map>
__device__ __forceinline__ void accumulate_replay_tile(const double* matrix,
                                                       int64_t lda,
                                                       KeyIt keys,
                                                       const Weight* weights,
                                                       int rows,
                                                       unsigned first_key,
                                                       unsigned keys_here,
                                                       int active,
                                                       digit_t (*digits)[Bins],
                                                       unsigned* special,
                                                       Map map)
{
  const int local = threadIdx.x;
  if (local < active) { special[local] = 0; }
  for (int slot = local; slot < active * Bins; slot += Threads) {
    digits[slot / Bins][slot % Bins] = 0;
  }
  __syncthreads();
  for (int row = local; row < rows; row += Threads) {
    const auto relative_key = static_cast<uint64_t>(keys[row]) - first_key;
    if (relative_key >= keys_here) { continue; }
#pragma unroll
    for (int col = 0; col < Columns; ++col) {
      const int target = map(static_cast<int>(relative_key), col);
      if (target < 0 || target >= active) { continue; }
      const double value = matrix[static_cast<int64_t>(row) * lda + col];
      auto add = [&](int index, digit_t term) { atomicAdd(&digits[target][index], term); };
      unsigned nonfinite;
      if constexpr (Weighted) {
        nonfinite = add_weighted_product(value, static_cast<double>(weights[row]), add);
      } else {
        nonfinite = add_product(bits_of(value), add);
      }
      if (nonfinite != 0) { atomicOr(special + target, nonfinite); }
    }
  }
  __syncthreads();
}

}  // namespace raft::linalg::detail::rrbk_exact_double

namespace raft::linalg::detail::rrbk_fixed_residual {

namespace exact = rrbk_exact_double;
using exact::digit_t;

// Algebraically exact on every cell that fits these gates. A smaller quantum
// captures finer residuals, at the cost of hitting the per-term signed bound sooner.
constexpr int kFractionBits = 88;
constexpr int kQuantumShift = 1074 - kFractionBits;
constexpr double kScale = std::bit_cast<double>(uint64_t{1023 + kFractionBits} << 52);
constexpr double kQuantum = std::bit_cast<double>(uint64_t{1023 - kFractionBits} << 52);
constexpr std::size_t kScratchCap = 1u << 20;
constexpr int kFinishCells = 64;
constexpr int kFinishThreads = 128;
static_assert(kFractionBits > 0 && kFractionBits < 1023);

struct scratch_plan {
  std::size_t flags_offset;
  std::size_t high_offset;
  std::size_t seen_offset;
  std::size_t bytes;
};

inline scratch_plan plan_scratch(std::size_t keys, std::size_t cols, bool reset)
{
  const auto cells = keys * cols;
  const auto bitmap_bytes = sizeof(unsigned) * ((cells + 31) / 32);
  const auto flags = raft::alignTo<std::size_t>(sizeof(digit_t) * cells, 256);
  const auto end_flags = flags + bitmap_bytes;
  if (reset) { return {flags, 0, 0, end_flags}; }
  const auto high = raft::alignTo<std::size_t>(end_flags, 256);
  const auto seen = raft::alignTo<std::size_t>(high + sizeof(double) * cells, 256);
  return {flags, high, seen, seen + sizeof(unsigned) * ((keys + 31) / 32)};
}

// Exponent scaling is exact for any finite binary64 value when its result remains
// finite. Explicit round-trip rejects a fractional result rather than quantizing it.
__device__ __forceinline__ bool encode_residual(double value,
                                                 digit_t term_limit,
                                                 digit_t& encoded)
{
  const double scaled = __dmul_rn(value, kScale);
  if (exact::magnitude(scaled) >= exact::magnitude(0x1p63)) { return false; }
  const auto term = __double2ll_rz(scaled);
  if (__ll2double_rn(term) != scaled) { return false; }
  encoded = static_cast<digit_t>(term);
  const auto abs_term = term < 0 ? digit_t{0} - encoded : encoded;
  return abs_term <= term_limit;
}

template <bool ReuseOutput, int Columns, typename KeyIt, typename Weight>
RAFT_KERNEL accumulate(const double* matrix,
                       int64_t lda,
                       KeyIt keys,
                       const Weight* weights,
                       int rows,
                       unsigned key_count,
                       digit_t term_limit,
                       double* high,
                       digit_t* residuals,
                       unsigned* seen,
                       unsigned* fallback)
{
  const int linear = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = linear / Columns;
  if (row >= rows) { return; }
  const int col = linear % Columns;
  const auto label = static_cast<uint64_t>(keys[row]);
  if (label >= key_count) { return; }
  const auto key = static_cast<unsigned>(label);
  if constexpr (!ReuseOutput) {
    if (col == 0) { exact::mark_seen(seen, key); }
  }
  const unsigned cell = key * Columns + col;
  const double value = matrix[static_cast<int64_t>(row) * lda + col];
  const double weight = weights == nullptr ? 1.0 : static_cast<double>(weights[row]);
  const double product = weights == nullptr ? value : __dmul_rn(value, weight);
  const auto product_magnitude = exact::magnitude(product);
  if (product_magnitude < (digit_t{1} << 52) && weights != nullptr &&
      exact::needs_exact_product(value, weight, product)) {
    exact::mark_fallback(fallback, cell);
    return;
  }
  if (product_magnitude == 0) { return; }
  if (product_magnitude >= exact::kInfinity) {
    exact::mark_fallback(fallback, cell);
    return;
  }
  const double old = atomicAdd(high + cell, product);
  double error;
  if (!exact::atomic_residual(old, product, error)) {
    exact::mark_fallback(fallback, cell);
    return;
  }
  if (error == 0.0) { return; }
  digit_t fixed;
  if (!encode_residual(error, term_limit, fixed)) {
    exact::mark_fallback(fallback, cell);
    return;
  }
  // No need for the prior value. The sum of absolute encoded residuals is <=
  // rows * floor(INT64_MAX / rows), so no signed overflow in any order.
  atomicAdd(residuals + cell, fixed);
}

static __device__ __noinline__ double round_wide_residual(double high, digit_t fixed)
{
  digit_t digits[exact::kFullBins] = {};
  exact::add_product(exact::bits_of(high), [&](int index, digit_t term) { digits[index] += term; });
  exact::inject_hot(fixed, kQuantumShift, digits);
  return exact::round_bins<exact::kFullBins>(digits, 0);
}

__device__ __forceinline__ double round_once(double high, digit_t fixed)
{
  const bool negative = (fixed & exact::kSign) != 0;
  const auto absolute = negative ? digit_t{0} - fixed : fixed;
  if (absolute <= (digit_t{1} << 53)) {
    // Integer conversion and multiplication by a power of two are both exact here.
    const double correction = __dmul_rn(__ll2double_rn(static_cast<long long>(fixed)), kQuantum);
    return __dadd_rn(high, correction);
  }
  // Converting a wide integer first could erase a sticky bit or change a midpoint.
  // Round the exact integer sum with all its bits in the exceptional finish.
  return round_wide_residual(high, fixed);
}

template <bool ReuseOutput>
__device__ __forceinline__ void commit(double* output, double result, unsigned special)
{
  if constexpr (ReuseOutput) {
    if (special == 0) {
      *output = result;
    } else {
      double cleared = 0.0;
      exact::add_to_output(&cleared, result, special);
      *output = cleared;
    }
  } else {
    exact::add_to_output(output, result, special);
  }
}

template <bool ReuseOutput, int Bins, int Origin>
static __device__ __noinline__ void finish_exact(double* output, digit_t* digits, unsigned special)
{
  if constexpr (!ReuseOutput) {
    // Accumulation replay leaves output untouched. Add the previous
    // value before rounding, even if the row-only delta would overflow.
    special |= exact::add_product(
      exact::bits_of(*output), [&](int index, digit_t term) { digits[index] += term; }, -Origin);
  }
  const auto value = special == 0 ? exact::round_bins<Bins>(digits, Origin) : 0.0;
  commit<true>(output, value, special);
}

// A flagged cell is ignored by the fast finish and recomputed from every
// rounded product. Other cells are never recomputed. Only bands with flags
// rescan input, and all extra digits are shared rather than global scratch.
constexpr int kWeightedFinishCells = kFinishCells;
constexpr int kWeightedReplayCells = 32;
static_assert(kWeightedFinishCells % kWeightedReplayCells == 0);

template <bool ReuseOutput, int Columns, bool Weighted, bool ReplayOnly, typename KeyIt, typename Weight>
RAFT_KERNEL finish(const double* matrix,
                   int64_t lda,
                   KeyIt keys,
                   const Weight* weights,
                   int rows,
                   int key_count,
                   const double* high,
                   const digit_t* residuals,
                   const unsigned* seen,
                   const unsigned* fallback,
                   double* output)
{
  constexpr int Cells = Weighted ? kWeightedFinishCells : kFinishCells;
  constexpr int ReplayCells = Weighted ? kWeightedReplayCells : Cells;
  constexpr int Bins = Weighted ? exact::kProductBins : exact::kFullBins;
  constexpr int Origin = Weighted ? exact::kProductOrigin : 0;
  constexpr int kBandKeys = Cells / Columns;
  const int base_key = blockIdx.x * kBandKeys;
  const int local = threadIdx.x;
  const int cell = base_key * Columns + local;
  bool needs_recompute = false;
  __shared__ unsigned flagged[Cells];
  __shared__ unsigned special[ReplayCells];
  __shared__ digit_t digits[ReplayCells][Bins];
  if (local < Cells) {
    const bool in_range = cell < key_count * Columns;
    needs_recompute = in_range && exact::marked(fallback, cell);
    if constexpr (!ReplayOnly) {
      if (in_range && !needs_recompute && (ReuseOutput || exact::marked(seen, cell / Columns))) {
        const auto delta = round_once(high[cell], residuals[cell]);
        if constexpr (ReuseOutput) {
          commit<true>(output + cell, delta, 0);
        } else {
          const auto combined = __dadd_rn(output[cell], delta);
          needs_recompute = exact::magnitude(combined) >= exact::kInfinity;
          if (!needs_recompute) { output[cell] = combined; }
        }
      }
    }
    flagged[local] = needs_recompute;
  }
  if (!__syncthreads_or(needs_recompute)) { return; }
  // Keep the ordinary 64-cell CTA and original shared-memory footprint.
  // Only exceptional weighted bands can require a second input pass.
  for (int offset = 0; offset < Cells; offset += ReplayCells) {
    const bool replay_this_cell = local < ReplayCells && flagged[offset + local];
    if constexpr (Weighted) {
      if (!__syncthreads_or(replay_this_cell)) { continue; }
    }
    const int replay_key = base_key + offset / Columns;
    exact::accumulate_replay_tile<Columns, Weighted, Bins, kFinishThreads>(
      matrix,
      lda,
      keys,
      weights,
      rows,
      replay_key,
      ReplayCells / Columns,
      ReplayCells,
      digits,
      special,
      [&](int relative_key, int col) {
        const int target = relative_key * Columns + col;
        return flagged[offset + target] != 0 ? target : -1;
      });
    if (replay_this_cell) {
      finish_exact<ReuseOutput, Bins, Origin>(output + cell + offset, digits[local], special[local]);
    }
    if constexpr (Weighted) { __syncthreads(); }
  }
}

// reset_sums=true requires the caller to have already cleared output on this same stream.
// In that mode output is the atomic high accumulator, with no private copy. Otherwise
// preserve output until finish and leave empty keys untouched. Invalid shapes decline
// the path without writing, and dry_run allocates identical scratch without launching.
template <typename KeyIt, typename Weight>
bool try_reduce(const double* matrix,
                int64_t lda,
                KeyIt input_keys,
                const Weight* weights,
                int64_t rows,
                int64_t cols,
                int64_t keys,
                double* output,
                cudaStream_t stream,
                bool reset_sums,
                bool dry_run = false)
{
  if (rows <= 0 || rows > exact::kMaxRows || keys < exact::kMinKeys || keys > exact::kMaxKeys ||
      (cols != 1 && cols != 4) || lda < cols ||
      (rows > 1 && lda > (std::numeric_limits<int64_t>::max() - (cols - 1)) / (rows - 1))) {
    return false;
  }
  const auto plan = plan_scratch(static_cast<std::size_t>(keys), static_cast<std::size_t>(cols), reset_sums);
  if (plan.bytes > kScratchCap) { return false; }
  rmm::device_buffer storage(plan.bytes, stream);
  if (dry_run) { return true; }
  auto* scratch = static_cast<char*>(storage.data());
  auto* residuals = reinterpret_cast<digit_t*>(scratch);
  auto* fallback = reinterpret_cast<unsigned*>(scratch + plan.flags_offset);
  auto* high = reset_sums ? output : reinterpret_cast<double*>(scratch + plan.high_offset);
  auto* seen = reset_sums ? nullptr : reinterpret_cast<unsigned*>(scratch + plan.seen_offset);
  const auto term_limit = static_cast<digit_t>(std::numeric_limits<int64_t>::max() / rows);
  RAFT_CUDA_TRY(cudaMemsetAsync(scratch, 0, plan.bytes, stream));

  auto launch = [&]<bool ReuseOutput, int Columns>() {
    constexpr int kBlock = 256;
    const auto grid = static_cast<unsigned>((rows * Columns + kBlock - 1) / kBlock);
    accumulate<ReuseOutput, Columns><<<grid, kBlock, 0, stream>>>(matrix,
                                                                  lda,
                                                                  input_keys,
                                                                  weights,
                                                                  static_cast<int>(rows),
                                                                  static_cast<unsigned>(keys),
                                                                  term_limit,
                                                                  high,
                                                                  residuals,
                                                                  seen,
                                                                  fallback);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    auto finish_launch = [&]<bool Weighted>() {
      constexpr int kBandKeys = (Weighted ? kWeightedFinishCells : kFinishCells) / Columns;
      const auto bands = static_cast<unsigned>((keys + kBandKeys - 1) / kBandKeys);
      finish<ReuseOutput, Columns, Weighted, false><<<bands, kFinishThreads, 0, stream>>>(
        matrix, lda, input_keys, weights, static_cast<int>(rows), static_cast<int>(keys), high,
        residuals, seen, fallback, output);
    };
    if (weights != nullptr) { finish_launch.template operator()<true>(); }
    else { finish_launch.template operator()<false>(); }
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  };
  if (reset_sums) {
    if (cols == 1) {
      launch.template operator()<true, 1>();
    } else {
      launch.template operator()<true, 4>();
    }
  } else if (cols == 1) {
    launch.template operator()<false, 1>();
  } else {
    launch.template operator()<false, 4>();
  }
  return true;
}

// On an unflagged cell, atomics linearize high updates. Each exact residual
// restores the rounding of its high update, so high + integer*quantum is the
// exact sum of rounded products. Ordinary output is invariant to accumulation
// order. Any flag can depend on order, but whole-cell recomputation is exact too.

}  // namespace raft::linalg::detail::rrbk_fixed_residual
