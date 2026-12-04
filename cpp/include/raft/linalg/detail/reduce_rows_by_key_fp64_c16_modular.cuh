/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_fixed_residual.cuh"

#include <rmm/device_buffer.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace raft::linalg::detail::rrbk_c16_modular {

namespace exact = rrbk_exact_double;
using exact::digit_t;
constexpr int kColumns = 16;
constexpr int kThreads = 256;
constexpr int kMaxRows = 1 << 20;
constexpr int kColdLimit = 1365;
constexpr int kCoarse = 52;
constexpr int kColdFine = 71;
constexpr int kHotFine = 92;
constexpr int kChecksumShift = 43;
constexpr unsigned kTailSlots = 1024;
constexpr unsigned kTailConflict = 1u << 31;
static_assert(digit_t{kColdLimit} * (digit_t{1} << (kHotFine - kColdFine - 1)) < (digit_t{1} << 31));
static_assert(3 * digit_t{kColdLimit} * (digit_t{1} << 51) < exact::kSign);
static_assert(digit_t{kColdLimit} * (digit_t{1} << (kColdFine - kCoarse + 1)) < (digit_t{1} << 31));
static_assert(kChecksumShift + 20 == 63);

__device__ __forceinline__ void add_word64(void* address, digit_t value)
{
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" : : "l"(address), "l"(value) : "memory");
}

__device__ __forceinline__ void add_word32(unsigned* address, unsigned value)
{
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" : : "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ void mark_replay(unsigned* address, unsigned flags = 1)
{
  asm volatile("red.relaxed.gpu.global.or.b32 [%0], %1;" : : "l"(address), "r"(flags) : "memory");
}

__device__ __forceinline__ unsigned tail_slot(unsigned cell)
{
  return (cell * 2654435761u) >> 22;
}

__device__ __forceinline__ void add_tail(unsigned cell, long long tail,
                                         unsigned* tags, unsigned* residual)
{
  const auto slot = tail_slot(cell);
  const unsigned tag = cell + 1;
  const auto previous = atomicCAS(tags + slot, 0u, tag);
  if (previous == 0 || (previous & ~kTailConflict) == tag) {
    add_word32(residual + slot, static_cast<unsigned>(tail));
  } else {
    // Every cell in a collided slot takes the exact path. The tag
    // winner and the order of atomic updates cannot change admission.
    atomicOr(tags + slot, kTailConflict);
  }
}

template <typename KeyIt>
RAFT_KERNEL histogram(KeyIt keys, unsigned rows, unsigned key_count, unsigned* populations)
{
  const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) { return; }
  const auto key = static_cast<uint64_t>(keys[row]);
  if (key >= key_count) { return; }
  const unsigned peers = __match_any_sync(__activemask(), static_cast<unsigned>(key));
  if (static_cast<unsigned>(__ffs(peers) - 1) == threadIdx.x % 32) {
    add_word32(populations + key, __popc(peers));
  }
}

// The order of slot assignment is immaterial. A key has one fixed slot
// for all columns and phases. At most rows / (kColdLimit + 1) qualify.
static __global__ void assign_hot(unsigned* population_and_slot, unsigned key_count, unsigned* next_slot)
{
  const unsigned key = blockIdx.x * blockDim.x + threadIdx.x;
  if (key >= key_count) { return; }
  const auto population = population_and_slot[key];
  unsigned slot = 0;
  if (population > kColdLimit) {
    // Every shard accounts for at least kColdLimit+1 rows. Across all keys,
    // the number of allocated shards is at most rows/(kColdLimit+1).
    const unsigned shards = 1u << (31 - __clz(population / (kColdLimit + 1)));
    const unsigned first = atomicAdd(next_slot, shards);
    slot = ((shards - 1) << 16) | (first + 1);
  }
  population_and_slot[key] = slot;
}

// Round a 53-bit magnitude shifted down by the requested number of bits.
__device__ __forceinline__ digit_t nearest(digit_t magnitude, int shift)
{
  if (shift == 0) { return magnitude; }
  if (shift > 53) { return 0; }
  const auto retained = magnitude >> shift;
  const auto halfway = digit_t{1} << (shift - 1);
  // Even retained values cross the boundary just above halfway; odd
  // retained values cross at halfway. With at most 53 input bits, the
  // biased numerator fits in 54 bits throughout the admitted shifts.
  return (magnitude + (halfway - 1) + (retained & 1)) >> shift;
}

template <int F>
__device__ __forceinline__ long long fine_units(digit_t remainder, int coarse_shift,
                                                digit_t tolerance, bool negative, bool& replay)
{
  const int cut = coarse_shift - (F - kCoarse);
  digit_t units;
  if (cut <= 0) {
    units = remainder << -cut;
  } else {
    units = nearest(remainder, cut);
    const auto represented = units == 0 ? digit_t{0} : units << cut;
    const auto error = represented > remainder ? represented - remainder : remainder - represented;
    replay = error > tolerance;
  }
  return negative ? -static_cast<long long>(units) : static_cast<long long>(units);
}

template <bool Weighted, typename KeyIt, typename Weight>
RAFT_KERNEL scatter(const double* matrix, int64_t stride, KeyIt keys, const Weight* weights,
                    unsigned rows, unsigned key_count, const unsigned* hot_slot,
                    digit_t* hot_primary, digit_t* checksum, digit_t* hot_fine, unsigned* cold_fine, unsigned* tags,
                    unsigned* tails, double* output)
{
  for (unsigned item = blockIdx.x * blockDim.x + threadIdx.x; item < rows * kColumns;
       item += blockDim.x * gridDim.x) {
    const unsigned row = item / kColumns, col = item % kColumns;
    const auto key = static_cast<uint64_t>(keys[row]);
    if (key >= key_count) { continue; }
    const auto site = static_cast<unsigned>(key) * kColumns + col;
    const double value = matrix[static_cast<int64_t>(row) * stride + col];
    double product = value;
    double weight = 1.0;
    if constexpr (Weighted) {
      weight = static_cast<double>(weights[row]);
      product = __dmul_rn(value, weight);
    }
    const auto magnitude_word = exact::magnitude(product);
    if (magnitude_word < (digit_t{1} << 52) || magnitude_word >= 0x3ff8000000000000ULL) {
      if (magnitude_word != 0 ||
          (Weighted && exact::needs_exact_product(value, weight, product))) {
        mark_replay(cold_fine + site);
      }
      continue;
    }
    const int shift = 1023 - exact::exponent_of(magnitude_word);
    const auto mantissa = (magnitude_word & exact::kFraction) | (digit_t{1} << 52);
    const bool negative = __double2hiint(product) < 0;
    const auto q = nearest(mantissa, shift);
    const auto coarse = negative ? -static_cast<long long>(q) : static_cast<long long>(q);
    const unsigned hot = hot_slot[key];
    const unsigned shard = ((row >> 3) & (hot >> 16));
    const unsigned hot_site = ((hot & 65535u) - 1 + shard) * kColumns + col;
    long long fine = 0;
    if (shift > 3) {
      const auto represented = q == 0 ? digit_t{0} : q << shift;
      const auto delta     = static_cast<long long>(mantissa) - static_cast<long long>(represented);
      const bool below     = delta < 0;
      const auto remainder = static_cast<digit_t>(below ? -delta : delta);
      // The scaled relative bound is precisely mantissa / 2^50.
      // All residual differences in this comparison are integers.
      const auto tolerance = mantissa >> 50;
      if (remainder > tolerance) {
        bool replay = false;
        fine = hot != 0
                 ? fine_units<kHotFine>(remainder, shift, tolerance, negative != below, replay)
                 : fine_units<kColdFine>(remainder, shift, tolerance, negative != below, replay);
        if (replay && hot == 0) {
          // Preserve the q71 coefficient and its own discarded tail.
          // Replay is possible here only when 2^71 required a right shift.
          const int cut = shift - (kColdFine - kCoarse);
          const auto absolute = static_cast<digit_t>(fine < 0 ? -fine : fine);
          const auto represented_fine = absolute == 0 ? digit_t{0} : absolute << cut;
          const bool rounded_high = represented_fine > remainder;
          const auto remainder_fine = rounded_high ? represented_fine - remainder
                                                   : remainder - represented_fine;
          replay = false;
          const auto tail = fine_units<kHotFine>(
            remainder_fine, shift, tolerance, (negative != below) != rounded_high, replay);
          if (!replay && tail != 0) {
            add_tail(site, tail, tags, tails);
            mark_replay(cold_fine + site, 2);
          }
        }
        if (replay) {
          mark_replay(cold_fine + site);
          continue;
        }
      }
    }
    if (coarse != 0) {
      if (hot != 0) { add_word64(hot_primary + hot_site, static_cast<digit_t>(coarse)); }
      else { add_word64(output + site, static_cast<digit_t>(coarse)); }
    }
    if (hot != 0) {
      // Floor division leaves a nonnegative remainder strictly below 2^43.
      const long long quotient = coarse >> kChecksumShift;
      if (quotient != 0) { add_word64(checksum + hot_site, static_cast<digit_t>(quotient)); }
      if (fine != 0) { add_word64(hot_fine + hot_site, static_cast<digit_t>(fine)); }
    } else if (fine != 0) {
      add_word32(cold_fine + site, static_cast<unsigned>(fine) << 2);
    }
  }
}

template <int F>
static __device__ __noinline__ double round_words(digit_t primary, digit_t quotient, digit_t fine)
{
  digit_t digits[3]{};
  exact::inject_hot(primary, F - kCoarse, digits);
  if constexpr (F == kHotFine) {
    exact::inject_hot(quotient, F - kCoarse + kChecksumShift, digits);
  }
  exact::inject_hot(fine, 0, digits);
  return exact::round_bins<3>(digits, 1074 - F);
}

static __device__ __noinline__ double round_tail(digit_t primary, digit_t fine, digit_t tail)
{
  digit_t digits[3]{};
  exact::inject_hot(primary, kHotFine - kCoarse, digits);
  exact::inject_hot(fine, kHotFine - kColdFine, digits);
  exact::inject_hot(tail, 0, digits);
  return exact::round_bins<3>(digits, 1074 - kHotFine);
}

template <bool Weighted, typename KeyIt, typename Weight>
RAFT_KERNEL finish(const double* matrix, int64_t stride, KeyIt keys, const Weight* weights,
                   unsigned rows, unsigned key_count, const unsigned* hot_slot,
                   const digit_t* hot_primary, const digit_t* checksum, const digit_t* hot_fine, const unsigned* cold_fine,
                   const unsigned* tags, const unsigned* tails, double* output)
{
  constexpr unsigned kCells = Weighted ? 32 : 64;
  constexpr unsigned kKeys = kCells / kColumns;
  constexpr int kBins = Weighted ? exact::kProductBins : exact::kFullBins;
  constexpr int kOrigin = Weighted ? exact::kProductOrigin : 0;
  const unsigned first = blockIdx.x * kKeys;
  const unsigned site = first * kColumns + threadIdx.x;
  __shared__ bool flagged[kCells];
  __shared__ digit_t digits[kCells][kBins];
  __shared__ unsigned special[kCells];
  bool replay = false;
  if (threadIdx.x < kCells) {
    if (site < key_count * kColumns) {
      const auto packed = cold_fine[site];
      const auto slot = tail_slot(site);
      const bool has_tail = (packed & 2u) != 0;
      replay = (packed & 1u) != 0 || (has_tail && tags[slot] != site + 1);
      if (!replay) {
        const auto primary = exact::bits_of(output[site]);
        const unsigned hot = hot_slot[site / kColumns];
        if (hot != 0) {
          const unsigned first = ((hot & 65535u) - 1) * kColumns + site % kColumns;
          digit_t sharded_primary = 0, quotient = 0, fine = 0;
          for (unsigned shard = 0; shard <= (hot >> 16); ++shard) {
            const unsigned index = first + shard * kColumns;
            sharded_primary += hot_primary[index];
            quotient += checksum[index];
            fine += hot_fine[index];
          }
          // The cell population times (2^43 - 1) is below 2^63. Thus
          // the unsigned modular difference is the actual positive remainder.
          const auto remainder = sharded_primary - (quotient << kChecksumShift);
          output[site] = round_words<kHotFine>(remainder, quotient, fine);
        } else {
          const auto fine = static_cast<long long>(static_cast<int>(packed) >> 2);
          if (has_tail) {
            const auto tail = static_cast<long long>(static_cast<int>(tails[slot]));
            output[site] = round_tail(primary, static_cast<digit_t>(fine), static_cast<digit_t>(tail));
          } else {
            output[site] = fine == 0 ? __ll2double_rn(static_cast<long long>(primary)) * 0x1p-52
                                     : round_words<kColdFine>(primary, 0, static_cast<digit_t>(fine));
          }
        }
      }
    }
    flagged[threadIdx.x] = replay;
  }
  if (!__syncthreads_or(replay)) { return; }
  const unsigned keys_here = key_count - first < kKeys ? key_count - first : kKeys;
  exact::accumulate_replay_tile<kColumns, Weighted, kBins, kThreads>(
    matrix, stride, keys, weights, rows, first, keys_here, keys_here * kColumns, digits, special,
    [&](int key, int col) {
      const int local = key * kColumns + col;
      return flagged[local] ? local : -1;
    });
  if (replay) {
    rrbk_fixed_residual::finish_exact<true, kBins, kOrigin>(output + site, digits[threadIdx.x],
                                                          special[threadIdx.x]);
  }
}

template <typename KeyIt, typename Weight>
bool try_reduce(const double* matrix, int64_t stride, KeyIt keys, const Weight* weights,
                int64_t rows, int64_t columns, int64_t key_count, double* output,
                cudaStream_t stream, bool reset_sums, bool dry_run)
{
  constexpr auto max_offset =
    std::numeric_limits<std::ptrdiff_t>::max() / static_cast<int64_t>(sizeof(double));
  if (!reset_sums || columns != kColumns || rows < 262'144 || rows > kMaxRows ||
      key_count < 8'192 || key_count > 12'288 || stride < columns ||
      stride > (max_offset - (columns - 1)) / (rows - 1) ||
      reinterpret_cast<std::uintptr_t>(output) % alignof(digit_t) != 0) {
    return false;
  }
  const auto n = static_cast<unsigned>(rows), k = static_cast<unsigned>(key_count);
  const unsigned cells = k * kColumns;
  const unsigned hot_cells = (n / (kColdLimit + 1)) * kColumns;
  const size_t bytes = 3 * sizeof(digit_t) * hot_cells + sizeof(unsigned) * (cells + k + 1 + 2 * kTailSlots);
  rmm::device_buffer scratch(bytes, stream);
  if (dry_run) { return true; }
  auto* hot_primary = static_cast<digit_t*>(scratch.data());
  auto* checksum = hot_primary + hot_cells;
  auto* hot_fine = checksum + hot_cells;
  auto* cold_fine = reinterpret_cast<unsigned*>(hot_fine + hot_cells);
  auto* slot = cold_fine + cells;
  auto* counter = slot + k;
  auto* tags = counter + 1;
  auto* tails = tags + kTailSlots;
  RAFT_CUDA_TRY(cudaMemsetAsync(scratch.data(), 0, bytes, stream));
  histogram<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(keys, n, k, slot);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  assign_hot<<<(k + kThreads - 1) / kThreads, kThreads, 0, stream>>>(slot, k, counter);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  const auto run = [&]<bool Weighted>() {
    // The public reset cleared the output on this same stream.
    scatter<Weighted><<<8192, kThreads, 0, stream>>>(
      matrix, stride, keys, weights, n, k, slot, hot_primary, checksum, hot_fine, cold_fine, tags, tails, output);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    constexpr unsigned band = Weighted ? 2 : 4;
    finish<Weighted><<<(k + band - 1) / band, kThreads, 0, stream>>>(
      matrix, stride, keys, weights, n, k, slot, hot_primary, checksum, hot_fine, cold_fine, tags, tails, output);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  };
  if (weights != nullptr) { run.template operator()<true>(); }
  else { run.template operator()<false>(); }
  return true;
}

}  // namespace raft::linalg::detail::rrbk_c16_modular
