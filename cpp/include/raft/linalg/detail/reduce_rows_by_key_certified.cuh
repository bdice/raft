/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_workspace.cuh"

#include "reduce_rows_by_key_fixed_residual.cuh"

namespace raft::linalg::detail::rrbk_certified54 {

namespace exact = rrbk_exact_double;
using exact::digit_t;

constexpr int kThreads           = 256;
constexpr int kBandKeys          = 128;
constexpr int kFullCells         = 32;
constexpr int kCreditBits        = 23;
constexpr int kCoarseShift       = 24;
constexpr int kCoarseQuantumBits = 40;
constexpr auto kCreditSign       = digit_t{1} << (kCreditBits - 1);
constexpr auto kCreditMask       = (digit_t{1} << kCreditBits) - 1;
constexpr auto kAbsLimit         = digit_t{1026} << 52;  // 8.0, exclusive.
constexpr auto kCreditThreshold  = digit_t{1018} << 52;  // 2^-5, inclusive.
constexpr auto kCold             = digit_t{1};

static_assert(exact::kMaxRows < kCreditSign);
static_assert(static_cast<digit_t>(exact::kMaxRows) * (digit_t{1} << 17) < (digit_t{1} << 39));

template <typename T>
__device__ __forceinline__ void add_word(T* slot, digit_t value)
{
  // The output stays a double object while its bits serve as a mailbox.
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" : : "l"(slot), "l"(value) : "memory");
}

__device__ __forceinline__ void mark_cold(digit_t* word)
{
  // Metadata increments are even, so OR stays sticky across any wrap.
  asm volatile("red.relaxed.gpu.global.or.b64 [%0], %1;" : : "l"(word), "l"(kCold) : "memory");
}

__device__ __forceinline__ digit_t contribution(double scaled, long long units, digit_t abs_bits)
{
  // Round to the nearest coarse unit, ties toward positive. The residue
  // in fine units is in [-2^39, 2^39), independently of input sign.
  const long long coarse = (units + (1ll << (kCoarseQuantumBits - 1))) >> kCoarseQuantumBits;
  const int credit = abs_bits >= kCreditThreshold ? 1 : scaled == __ll2double_rn(units) ? 0 : -1;
  // Add signed fields algebraically. Sign-extending the final low sum and
  // subtracting it recovers the high field, including carry or borrow.
  return (static_cast<digit_t>(coarse) << kCoarseShift) + (static_cast<digit_t>(credit) << 1);
}

__device__ __forceinline__ bool certified(digit_t certificate, int rows)
{
  if ((certificate & kCold) != 0) { return false; }
  const auto low = (certificate >> 1) & kCreditMask;
  const auto credit =
    static_cast<long long>(low ^ kCreditSign) - static_cast<long long>(kCreditSign);
  if (credit < 0) { return false; }

  // For credit >= 0, at most twice as many products need rounding as there
  // are high-credit products with |p| >= 2^-5. Each error is at most 2^-55,
  // so the error is <= 2 * 2^-55 / 2^-5 * sum|p| = 8 * DBL_EPSILON * sum|p|.
  const auto unsigned_coarse = certificate - (static_cast<digit_t>(credit) << 1);
  const auto coarse          = static_cast<long long>(unsigned_coarse) >> kCoarseShift;
  // In half coarse units, the true integer total lies between these
  // endpoints. The upper endpoint is strict since the residual upper bound
  // for each term is exclusive and rows is positive.
  constexpr auto limit = 1ll << (64 - kCoarseQuantumBits);
  return 2 * coarse - rows >= -limit && 2 * coarse + rows <= limit;
}

template <int Columns, typename DataIt, typename KeyIt, typename Weight>
RAFT_KERNEL scatter(DataIt matrix,
                    int64_t lda,
                    KeyIt keys,
                    const Weight* weights,
                    int rows,
                    int key_count,
                    double* output,
                    digit_t* certificates)
{
  const unsigned step = gridDim.x * kThreads;
  const auto count    = static_cast<unsigned>(rows) * Columns;
  for (unsigned item = blockIdx.x * kThreads + threadIdx.x; item < count; item += step) {
    const unsigned row = item / Columns;
    const auto key     = static_cast<uint64_t>(keys[row]);
    if (key >= static_cast<uint64_t>(key_count)) { continue; }
    const unsigned col   = item % Columns;
    const auto value     = static_cast<double>(matrix[static_cast<int64_t>(row) * lda + col]);
    const double product = __dmul_rn(value, static_cast<double>(weights[row]));
    const auto abs_bits  = exact::bits_of(product) & ~exact::kSign;
    const auto cell      = static_cast<unsigned>(key) * Columns + col;
    if (abs_bits >= kAbsLimit ||
        (abs_bits < (digit_t{1} << 52) &&
         exact::needs_exact_product(value, static_cast<double>(weights[row]), product))) {
      mark_cold(certificates + cell);
      continue;
    }
    if (abs_bits == 0) { continue; }
    // Power-of-two scaling preserves the rounded product, including its
    // subnormal bits. The signed integer conversion supplies nearest-even.
    const double scaled = __dmul_rn(product, 0x1p54);
    const auto units    = __double2ll_rn(scaled);
    const auto cert     = contribution(scaled, units, abs_bits);
    if (units != 0) { add_word(output + cell, static_cast<digit_t>(units)); }
    if (cert != 0) { add_word(certificates + cell, cert); }
  }
}

template <int Columns, typename DataIt, typename KeyIt, typename Weight>
RAFT_KERNEL finish(DataIt matrix,
                   int64_t lda,
                   KeyIt keys,
                   const Weight* weights,
                   int rows,
                   int key_count,
                   double* output,
                   const digit_t* certificates)
{
  const int first          = blockIdx.x * kBandKeys;
  const int remaining      = key_count - first;
  const int keys_here      = remaining < kBandKeys ? remaining : kBandKeys;
  const auto first_cell    = static_cast<int64_t>(first) * Columns;
  auto* band_output        = output + first_cell;
  auto* band_cert          = certificates + first_cell;
  constexpr int kBandCells = kBandKeys * Columns;
  __shared__ unsigned short cold_cells[kBandCells];
  __shared__ short cold_index[kBandCells];
  __shared__ unsigned cold_count;
  __shared__ digit_t digits[kFullCells][exact::kProductBins];
  __shared__ unsigned special[kFullCells];
  if (threadIdx.x == 0) { cold_count = 0; }
  __syncthreads();
  for (int cell = threadIdx.x; cell < keys_here * Columns; cell += kThreads) {
    if (certified(band_cert[cell], rows)) {
      cold_index[cell] = -1;
      const auto units = static_cast<long long>(exact::bits_of(band_output[cell]));
      // The integer conversion is the only final rounding because all
      // nonzero results scale to the normal binary64 range.
      band_output[cell] = __ll2double_rn(units) * 0x1p-54;
    } else {
      const auto index  = atomicAdd(&cold_count, 1u);
      cold_cells[index] = cell;
      cold_index[cell]  = index;
    }
  }
  __syncthreads();
  for (int begin = 0; begin < static_cast<int>(cold_count); begin += kFullCells) {
    const int tail   = static_cast<int>(cold_count) - begin;
    const int active = tail < kFullCells ? tail : kFullCells;
    exact::accumulate_replay_tile<Columns, true, exact::kProductBins, kThreads>(
      matrix,
      lda,
      keys,
      weights,
      rows,
      first,
      keys_here,
      active,
      digits,
      special,
      [&](int key, int col) { return cold_index[key * Columns + col] - begin; });
    if (threadIdx.x < active) {
      rrbk_fixed_residual::finish_exact<true, exact::kProductBins, exact::kProductOrigin>(
        band_output + cold_cells[begin + threadIdx.x], digits[threadIdx.x], special[threadIdx.x]);
    }
    __syncthreads();
  }
}

// The caller supplies a cleared output. Returning false selects the existing
// exact dispatcher for unweighted, non-reset, or out-of-scope shapes.
inline std::size_t workspace_bytes(int64_t lda,
                                   int64_t rows,
                                   int64_t columns,
                                   int64_t key_count,
                                   bool reset_sums)
{
  constexpr auto max_matrix_offset    = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double);
  constexpr int64_t max_scratch_cells = (1ll << 20) / sizeof(digit_t);
  if (!reset_sums || rows < 262144 || rows > exact::kMaxRows ||
      key_count < 512 || key_count > 16384 || (columns != 1 && columns != 4) ||
      key_count > max_scratch_cells / columns || lda < columns ||
      (rows > 1 && lda > (max_matrix_offset - (columns - 1)) / (rows - 1))) {
    return 0;
  }
  return key_count * columns * sizeof(digit_t);
}

template <typename DataIt, typename KeyIt, typename Weight, typename Workspace = rrbk_no_caller_workspace>
bool try_reduce(DataIt matrix,
                int64_t lda,
                KeyIt keys,
                const Weight* weights,
                int64_t rows,
                int64_t columns,
                int64_t key_count,
                double* output,
                cudaStream_t stream,
                bool reset_sums,
                bool dry_run = false,
                Workspace workspace = {})
{
  const auto bytes = workspace_bytes(lda, rows, columns, key_count, reset_sums);
  if (weights == nullptr || bytes == 0) { return false; }
  const int n        = rows;
  const int count    = key_count;
  rrbk_with_temporary_storage(bytes, stream, dry_run, workspace, [&](void* memory) {
    auto* certificates = static_cast<digit_t*>(memory);
    RAFT_CUDA_TRY(cudaMemsetAsync(certificates, 0, bytes, stream));
    auto launch = [&]<int Columns>() {
      const int needed = (n * Columns + kThreads - 1) / kThreads;
      const int blocks = needed < 8192 ? needed : 8192;
      scatter<Columns>
        <<<blocks, kThreads, 0, stream>>>(matrix, lda, keys, weights, n, count, output, certificates);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      finish<Columns><<<(count + kBandKeys - 1) / kBandKeys, kThreads, 0, stream>>>(
        matrix, lda, keys, weights, n, count, output, certificates);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    };
    if (columns == 1) {
      launch.template operator()<1>();
    } else {
      launch.template operator()<4>();
    }
  });
  return true;
}

}  // namespace raft::linalg::detail::rrbk_certified54
