/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/core/error.hpp>
#include <raft/linalg/detail/reduce_rows_by_key_scratch.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>
#include <raft/util/vectorized.cuh>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/atomic>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <iterator>
#include <limits>
#include <type_traits>

#define MAX_BLOCKS 65535u
namespace raft {
namespace linalg {
namespace detail {

//
// Small helper function to convert from int->char and char->int
// Transform ncols*nrows read of int in 2*nrows reads of int + ncols*rows reads of chars
//

template <typename IteratorT1, typename IteratorT2>
RAFT_KERNEL convert_array_kernel(IteratorT1 dst, IteratorT2 src, int n)
{
  for (int idx = blockDim.x * blockIdx.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
    dst[idx] = src[idx];
  }
}

//
// Small helper function to convert from int->char and char->int
// Transform ncols*nrows read of int in 2*nrows reads of int + ncols*rows reads of chars
//

template <typename IteratorT1, typename IteratorT2>
void convert_array(IteratorT1 dst, IteratorT2 src, int n, cudaStream_t st)
{
  dim3 grid, block;
  block.x = 256;

  grid.x = raft::ceildiv(n, (int)block.x);
  grid.x = std::min(grid.x, MAX_BLOCKS);

  raft::launch_kernel(st, grid, block, convert_array_kernel, dst, src, n);
}

/** Floating point including the extended types, which std::is_floating_point does not cover. */
template <typename T>
inline constexpr bool is_floating_point_v =
  std::is_floating_point_v<T> || std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16>;

//
// Deterministic reduction by key.
//
// Every path gives the same bits on every run and on every GPU: no floating-point atomic has more
// than one writer, and every work split and summation order depends only on (nrows, ncols, nkeys).
//

/** Accumulates a * w + acc with one rounding. nvcc contracts `acc += a * w` differently per
 * architecture, which changes the bits between GPUs, so the fused form is explicit. */
template <typename T>
DI T rrbk_fma(T a, T w, T acc)
{
  if constexpr (std::is_same_v<T, float>) {
    return __fmaf_rn(a, w, acc);
  } else if constexpr (std::is_same_v<T, double>) {
    return __fma_rn(a, w, acc);
  } else {
    return a * w + acc;
  }
}

template <typename SumsT, typename WeightT, typename IdxT>
DI SumsT rrbk_weight(const WeightT* d_weights, IdxT row)
{
  return d_weights != nullptr ? static_cast<SumsT>(d_weights[row]) : SumsT(1);
}

// Dense partials contain zero for both unobserved keys and keys that cancel. Track
// presence separately when accumulating so only observed keys modify the caller's output.
template <typename KeyIt, typename Index>
rmm::device_uvector<unsigned> rrbk_key_presence(
  KeyIt keys, Index rows, Index nkeys, cudaStream_t stream, bool dry_run, bool reset_sums)
{
  const auto words = reset_sums ? Index{0} : ceildiv(nkeys, Index{32});
  rmm::device_uvector<unsigned> present(words, stream);
  if (reset_sums || dry_run) { return present; }
  auto* mask = present.data();
  RAFT_CUDA_TRY(cudaMemsetAsync(mask, 0, words * sizeof(unsigned), stream));
  thrust::for_each_n(rmm::exec_policy_nosync(stream),
                     thrust::make_counting_iterator(Index{0}),
                     rows,
                     [=] __device__(Index row) {
                       const auto key = static_cast<uint64_t>(keys[row]);
                       if (key >= static_cast<uint64_t>(nkeys)) { return; }
                       const unsigned bit = 1u << (key & 31);
                       cuda::atomic_ref<unsigned, cuda::thread_scope_device> word(mask[key >> 5]);
                       if (!(word.load(cuda::memory_order_relaxed) & bit)) {
                         word.fetch_or(bit, cuda::memory_order_relaxed);
                       }
                     });
  return present;
}

template <typename Index>
DI bool rrbk_is_key_present(const unsigned* present, Index key)
{
  return (present[key >> 5] & (1u << (key & 31))) != 0;
}

// ---------------------------------------------------------------- privatized (few keys)

constexpr std::size_t kPrivSmemBytes = 48 * 1024;
constexpr int kPrivMaxThreads        = 512;
constexpr int kPrivMinThreads        = 96;
// FP64 partials leave room for fewer row copies in shared memory per block.
template <typename SumsT>
constexpr int kPrivMaxParts = std::is_same_v<SumsT, double> ? 512 : 256;

/**
 * Few keys: each block owns a fixed range of rows and one tile of columns. It holds n_copies copies
 * of the (nkeys x tile_cols) sums in shared memory; each thread owns one column of one copy and
 * adds its rows in row order, so no atomics are needed. The copies are added in copy order and
 * written to the block's slot of `partials`.
 */
template <int kRowsAhead,
          typename DataIteratorT,
          typename KeysIteratorT,
          typename WeightT,
          typename SumsT,
          typename IdxT>
RAFT_KERNEL __launch_bounds__(kPrivMaxThreads) rrbk_priv_kernel(DataIteratorT d_A,
                                                                IdxT lda,
                                                                const WeightT* d_weights,
                                                                KeysIteratorT d_keys,
                                                                IdxT nrows,
                                                                IdxT ncols,
                                                                IdxT nkeys,
                                                                int tile_cols,
                                                                IdxT rows_per_part,
                                                                SumsT* partials)
{
  extern __shared__ __align__(16) unsigned char rrbk_priv_smem[];
  SumsT* priv        = reinterpret_cast<SumsT*>(rrbk_priv_smem);
  const int n_copies = blockDim.x / tile_cols;
  const int c        = threadIdx.x % tile_cols;
  const int p        = threadIdx.x / tile_cols;
  const IdxT col     = static_cast<IdxT>(blockIdx.y) * tile_cols + c;
  const IdxT r0      = static_cast<IdxT>(blockIdx.x) * rows_per_part;
  const IdxT r1      = std::min<IdxT>(r0 + rows_per_part, nrows);
  const IdxT n_copy  = nkeys * tile_cols;
  for (IdxT i = threadIdx.x; i < n_copies * n_copy; i += blockDim.x) {
    priv[i] = SumsT(0);
  }
  __syncthreads();
  if (col < ncols) {
    SumsT* mine = priv + static_cast<IdxT>(p) * n_copy + c;
    for (IdxT r = r0 + p; r < r1; r += static_cast<IdxT>(kRowsAhead) * n_copies) {
      SumsT a[kRowsAhead], w[kRowsAhead];
      IdxT key[kRowsAhead];
#pragma unroll
      for (int u = 0; u < kRowsAhead; ++u) {
        const IdxT row   = r + static_cast<IdxT>(u) * n_copies;
        const bool valid = row < r1;
        a[u]             = valid ? static_cast<SumsT>(d_A[lda * row + col]) : SumsT(0);
        w[u]             = valid ? rrbk_weight<SumsT>(d_weights, row) : SumsT(0);
        const auto label =
          valid ? static_cast<uint64_t>(d_keys[row]) : static_cast<uint64_t>(nkeys);
        key[u] = label < static_cast<uint64_t>(nkeys) ? static_cast<IdxT>(label) : nkeys;
      }
#pragma unroll
      for (int u = 0; u < kRowsAhead; ++u) {
        if (key[u] < nkeys) {
          mine[key[u] * tile_cols] = rrbk_fma(a[u], w[u], mine[key[u] * tile_cols]);
        }
      }
    }
  }
  __syncthreads();
  SumsT* out = partials + static_cast<IdxT>(blockIdx.x) * nkeys * ncols;
  for (IdxT i = threadIdx.x; i < n_copy; i += blockDim.x) {
    const IdxT cc = static_cast<IdxT>(blockIdx.y) * tile_cols + i % tile_cols;
    if (cc >= ncols) { continue; }
    SumsT t = SumsT(0);
    for (int q = 0; q < n_copies; ++q) {
      t += priv[static_cast<IdxT>(q) * n_copy + i];
    }
    out[(i / tile_cols) * ncols + cc] = t;
  }
}

/** Adds the n_parts partials of each output in a fixed order: thread row s adds partials s, s + 8,
 * ..., then the 8 rows are added in order. */
template <typename SumsT, typename IdxT>
RAFT_KERNEL rrbk_ordered_partials_kernel(const SumsT* partials,
                                         IdxT n_parts,
                                         IdxT n_out,
                                         SumsT* d_sums,
                                         const unsigned* present,
                                         IdxT ncols)
{
  constexpr int kSplit = 8;
  __shared__ SumsT part[kSplit][32];
  const IdxT i = static_cast<IdxT>(blockIdx.x) * 32 + threadIdx.x;
  SumsT t      = SumsT(0);
  if (i < n_out) {
    for (IdxT b = threadIdx.y; b < n_parts; b += kSplit) {
      t += partials[b * n_out + i];
    }
  }
  part[threadIdx.y][threadIdx.x] = t;
  __syncthreads();
  if (threadIdx.y == 0 && i < n_out) {
    if (present && !rrbk_is_key_present(present, i / ncols)) { return; }
    SumsT s = d_sums[i];
#pragma unroll
    for (int q = 0; q < kSplit; ++q) {
      s += part[q][threadIdx.x];
    }
    d_sums[i] = s;
  }
}

struct rrbk_priv_plan {
  int tile_cols         = 0;
  int n_copies          = 0;
  int64_t n_parts       = 0;
  int64_t rows_per_part = 0;
  bool ok               = false;
};

template <typename SumsT, typename IdxT>
rrbk_priv_plan rrbk_make_priv_plan(IdxT nrows, IdxT ncols, IdxT nkeys)
{
  rrbk_priv_plan pl{};
  if (nrows <= 0 || ncols <= 0 || nkeys <= 0) { return pl; }
  const auto slots    = kPrivSmemBytes / (sizeof(SumsT) * nkeys);
  const IdxT max_cols = std::min<IdxT>({ncols, IdxT{128}, static_cast<IdxT>(slots)});
  if (max_cols < 1) { return pl; }
  const auto copies_for = [&](int cols) {
    return static_cast<int>(std::min<std::size_t>(kPrivMaxThreads / cols, slots / cols));
  };
  const auto min_threads = std::min<IdxT>(kPrivMinThreads, ncols * 16);
  // Equal-width column tiles: a ragged last tile would leave most of its block idle.
  pl.tile_cols = static_cast<int>(ceildiv<IdxT>(ncols, ceildiv<IdxT>(ncols, max_cols)));
  pl.n_copies  = copies_for(pl.tile_cols);
  // A one-copy tile has little row parallelism. Try two narrower column tiles before sorting.
  if (pl.n_copies < 2 && ncols <= 128 && max_cols > 1) {
    const auto paired_cols = std::max<IdxT>(1, max_cols / 2);
    pl.tile_cols = static_cast<int>(ceildiv<IdxT>(ncols, ceildiv<IdxT>(ncols, paired_cols)));
    pl.n_copies  = copies_for(pl.tile_cols);
  }
  // Few threads per block starve the loads; the sorted paths are faster there.
  pl.ok = pl.n_copies >= 2 && pl.n_copies * pl.tile_cols >= min_threads &&
          ceildiv<IdxT>(ncols, pl.tile_cols) <= IdxT{MAX_BLOCKS};
  // Partial traffic (n_parts * nkeys * ncols) stays below ~1/16 of the input.
  pl.n_parts       = std::clamp<int64_t>(nrows / (16 * nkeys), 1, kPrivMaxParts<SumsT>);
  pl.rows_per_part = ceildiv<int64_t>(nrows, pl.n_parts);
  pl.n_parts       = ceildiv<int64_t>(nrows, pl.rows_per_part);
  return pl;
}

template <typename DataIteratorT,
          typename KeysIteratorT,
          typename WeightT,
          typename SumsT,
          typename IdxT>
void rrbk_priv(DataIteratorT d_A,
               IdxT lda,
               KeysIteratorT d_keys,
               const WeightT* d_weights,
               IdxT nrows,
               IdxT ncols,
               IdxT nkeys,
               SumsT* d_sums,
               cudaStream_t st,
               bool dry_run,
               bool reset_sums)
{
  const auto pl    = rrbk_make_priv_plan<SumsT>(nrows, ncols, nkeys);
  const IdxT n_out = nkeys * ncols;
  rrbk_scratch_buffer storage(
    sizeof(SumsT) * static_cast<std::size_t>(pl.n_parts) * n_out, st, !dry_run);
  auto* partials = static_cast<SumsT*>(storage.data());
  const dim3 grid(static_cast<uint32_t>(pl.n_parts),
                  static_cast<uint32_t>(ceildiv<IdxT>(ncols, pl.tile_cols)));
  const std::size_t smem = sizeof(SumsT) * nkeys * pl.tile_cols * pl.n_copies;
  raft::launch_kernel({st, smem, dry_run},
                      grid,
                      dim3(pl.n_copies * pl.tile_cols),
                      rrbk_priv_kernel<8, DataIteratorT, KeysIteratorT, WeightT, SumsT, IdxT>,
                      d_A,
                      lda,
                      d_weights,
                      d_keys,
                      nrows,
                      ncols,
                      nkeys,
                      pl.tile_cols,
                      static_cast<IdxT>(pl.rows_per_part),
                      partials);
  const auto present = rrbk_key_presence(d_keys, nrows, nkeys, st, dry_run, reset_sums);
  raft::launch_kernel({st, 0, dry_run},
                      dim3(static_cast<uint32_t>(ceildiv<IdxT>(n_out, 32))),
                      dim3(32, 8),
                      rrbk_ordered_partials_kernel<SumsT, IdxT>,
                      static_cast<const SumsT*>(partials),
                      static_cast<IdxT>(pl.n_parts),
                      n_out,
                      d_sums,
                      reset_sums ? nullptr : present.data(),
                      ncols);
}

// ---------------------------------------------------------------- exact integer bins (float)

constexpr int kBinsBlock       = 256;
constexpr int64_t kBinsMaxGrid = 8192;
/** Upper bound on the integer accumulator, in bytes, for the exact-bin path. */
constexpr int64_t kBinsMaxBytes = int64_t{16} << 20;

struct rrbk_bins_plan {
  int bw    = 0;  // bits per bin
  int off   = 0;  // shift of the bin grid in units of 2^-149
  int nbins = 0;  // int64 words per output
};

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

/**
 * Adds every rounded product x = a * w as an exact integer: its mantissa shifted to its exponent
 * and split across at most two int64 bins. Integer addition is associative, so the order of the
 * atomics does not change the result.
 */
template <typename DataIteratorT, typename KeysIteratorT, typename WeightT, typename IdxT>
RAFT_KERNEL __launch_bounds__(kBinsBlock) rrbk_bins_add_kernel(DataIteratorT d_A,
                                                               IdxT lda,
                                                               const WeightT* d_weights,
                                                               KeysIteratorT d_keys,
                                                               IdxT nrows,
                                                               IdxT ncols,
                                                               IdxT nkeys,
                                                               int lc_log2,
                                                               rrbk_bins_plan pl,
                                                               unsigned long long* acc,
                                                               unsigned* nonfinite)
{
  const int lc      = 1 << lc_log2;
  const IdxT groups = static_cast<IdxT>(gridDim.x) * (blockDim.x >> lc_log2);
  const IdxT g0 =
    static_cast<IdxT>(blockIdx.x) * (blockDim.x >> lc_log2) + (threadIdx.x >> lc_log2);
  const int c0                     = threadIdx.x & (lc - 1);
  const unsigned long long lo_mask = (1ull << pl.bw) - 1;
  for (IdxT i = g0; i < nrows; i += groups) {
    const auto label = static_cast<uint64_t>(d_keys[i]);
    if (label >= static_cast<uint64_t>(nkeys)) { continue; }
    const IdxT key           = static_cast<IdxT>(label);
    const float w            = rrbk_weight<float>(d_weights, i);
    unsigned long long* base = acc + key * pl.nbins * ncols;
    for (IdxT c = c0; c < ncols; c += lc) {
      const float x    = __fmul_rn(static_cast<float>(d_A[i * lda + c]), w);
      const unsigned u = __float_as_uint(x);
      const unsigned e = (u >> 23) & 0xffu;
      // Merge classifications with an order-independent operation and canonicalize any NaN.
      if (e == 0xffu) {
        atomicOr(nonfinite + key * ncols + c, rrbk_nonfinite_flags(u));
        continue;
      }
      const unsigned long long m = (u & 0x7fffffu) | (e != 0 ? 0x800000u : 0u);
      if (m == 0) { continue; }
      const int l                 = static_cast<int>(e != 0 ? e : 1u) - 1 + pl.off;
      const int b                 = l / pl.bw;
      const unsigned long long v  = m << (l - b * pl.bw);
      const unsigned long long lo = v & lo_mask;
      const unsigned long long hi = v >> pl.bw;
      const bool neg              = (u >> 31) != 0;
      if (lo != 0) { atomicAdd(base + b * ncols + c, neg ? 0ull - lo : lo); }
      if (hi != 0) { atomicAdd(base + (b + 1) * ncols + c, neg ? 0ull - hi : hi); }
    }
  }
}

/** Normalizes each output's bins with carries and converts the integer sum to float once. */
template <typename IdxT>
RAFT_KERNEL rrbk_bins_finish_kernel(const unsigned long long* acc,
                                    const unsigned* nonfinite,
                                    IdxT nkeys,
                                    IdxT ncols,
                                    rrbk_bins_plan pl,
                                    float* d_sums,
                                    const unsigned* present)
{
  constexpr int kMaxBins = 16;
  const IdxT i           = static_cast<IdxT>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nkeys * ncols) { return; }
  const IdxT key = i / ncols;
  if (present && !rrbk_is_key_present(present, key)) { return; }
  const unsigned long long* p = acc + key * pl.nbins * ncols + (i - key * ncols);
  const float previous        = d_sums[i];
  unsigned flags              = nonfinite[i];
  if (flags != 0) {
    if (!isfinite(previous)) { flags |= rrbk_nonfinite_flags(__float_as_uint(previous)); }
    d_sums[i] = __uint_as_float(flags == kBinsPosInf   ? 0x7f800000u
                                : flags == kBinsNegInf ? 0xff800000u
                                                       : 0x7fc00000u);
    return;
  }
  if (!isfinite(previous)) { return; }
  const auto mask = (1ull << pl.bw) - 1;
  unsigned long long bins[kMaxBins];
  for (int b = 0; b < pl.nbins; ++b) {
    bins[b] = p[b * ncols];
  }
  // Include the prior output before rounding. A finite subtotal may exceed FLT_MAX
  // and still cancel against the prior value to give a representable result.
  if (previous != 0.0f) {
    const auto bits                   = __float_as_uint(previous);
    const unsigned exponent           = (bits >> 23) & 0xffu;
    const unsigned long long mantissa = (bits & 0x7fffffu) | (exponent != 0 ? 0x800000u : 0u);
    const int shift                   = static_cast<int>(max(exponent, 1u) - 1) + pl.off;
    const int b                       = shift / pl.bw;
    const auto value                  = mantissa << (shift % pl.bw);
    const auto lo                     = value & mask;
    const auto hi                     = value >> pl.bw;
    bins[b] += (bits >> 31) ? 0ull - lo : lo;
    bins[b + 1] += (bits >> 31) ? 0ull - hi : hi;
  }
  long long carry = 0;
  int first       = pl.nbins;
  for (int b = 0; b < pl.nbins; ++b) {
    const auto t = static_cast<long long>(bins[b]) + carry;
    carry        = t >> pl.bw;
    bins[b]      = static_cast<unsigned long long>(t) & mask;
    if (bins[b] != 0 && first == pl.nbins) { first = b; }
  }
  d_sums[i] = rrbk_round_bins(bins, first, carry, pl);
}

template <typename DataIteratorT, typename KeysIteratorT, typename WeightT, typename IdxT>
void rrbk_bins(DataIteratorT d_A,
               IdxT lda,
               KeysIteratorT d_keys,
               const WeightT* d_weights,
               IdxT nrows,
               IdxT ncols,
               IdxT nkeys,
               float* d_sums,
               cudaStream_t st,
               bool dry_run,
               bool reset_sums,
               rrbk_bins_plan pl)
{
  const IdxT n_acc = nkeys * pl.nbins * ncols;
  // Keep NaN and infinity flags outside the signed bins so all bin words use the same carry rule.
  const auto flag_bytes = sizeof(unsigned) * nkeys * ncols;
  const auto bytes      = sizeof(unsigned long long) * n_acc + flag_bytes;
  rrbk_scratch_buffer scratch(bytes, st, !dry_run);
  auto* acc       = static_cast<unsigned long long*>(scratch.data());
  auto* nonfinite = reinterpret_cast<unsigned*>(acc + n_acc);
  if (!dry_run) { RAFT_CUDA_TRY(cudaMemsetAsync(scratch.data(), 0, bytes, st)); }
  int lc_log2 = 0;
  while ((IdxT{1} << lc_log2) < std::min<IdxT>(ncols, 32)) {
    ++lc_log2;
  }
  const auto grid = static_cast<uint32_t>(
    std::min<IdxT>(ceildiv<IdxT>(nrows, kBinsBlock >> lc_log2), kBinsMaxGrid));
  raft::launch_kernel({st, 0, dry_run},
                      dim3(grid),
                      dim3(kBinsBlock),
                      rrbk_bins_add_kernel<DataIteratorT, KeysIteratorT, WeightT, IdxT>,
                      d_A,
                      lda,
                      d_weights,
                      d_keys,
                      nrows,
                      ncols,
                      nkeys,
                      lc_log2,
                      pl,
                      acc,
                      nonfinite);
  const auto present = rrbk_key_presence(d_keys, nrows, nkeys, st, dry_run, reset_sums);
  raft::launch_kernel({st, 0, dry_run},
                      dim3(static_cast<uint32_t>(ceildiv<IdxT>(nkeys * ncols, 256))),
                      dim3(256),
                      rrbk_bins_finish_kernel<IdxT>,
                      static_cast<const unsigned long long*>(acc),
                      static_cast<const unsigned*>(nonfinite),
                      nkeys,
                      ncols,
                      pl,
                      d_sums,
                      reset_sums ? nullptr : present.data());
}

// ---------------------------------------------------------------- stable sort inputs

/** Sort valid keys and the sentinel nkeys into distinct radix buckets. */
template <typename IdxT>
int rrbk_key_bits(IdxT nkeys)
{
  int end_bit = 1;
  while (end_bit < 32 && (uint64_t{1} << end_bit) <= static_cast<uint64_t>(nkeys)) {
    ++end_bit;
  }
  return end_bit;
}

// ---------------------------------------------------------------- sorted chunks (general)

constexpr int64_t kCsrBatchRows  = 4000000;
constexpr int64_t kCsrChunk      = 1024;
constexpr int64_t kCsrMinChunk   = 256;
constexpr int64_t kCsrMinWorkers = 4096;
constexpr int kCsrRowsAhead      = 4;
constexpr int kCsrLaneBytes      = 16;
constexpr uint32_t kCsrBlock     = 128;

/**
 * Segment offsets of the sorted keys, the number of chunks (items) of each key, and whether it
 * needs partial slots, packed as (items << 32 | slots) so a single exclusive scan yields both
 * offsets. Also resets the per-(key, tile) completion counters.
 */
template <typename IdxT, typename KeyT>
RAFT_KERNEL rrbk_csr_offsets_kernel(const KeyT* s_keys,
                                    IdxT n,
                                    IdxT nkeys,
                                    IdxT chunk,
                                    IdxT n_tiles,
                                    IdxT* off,
                                    uint64_t* cnt,
                                    unsigned* counters)
{
  const IdxT k      = static_cast<IdxT>(blockIdx.x) * blockDim.x + threadIdx.x;
  const IdxT stride = static_cast<IdxT>(gridDim.x) * blockDim.x;
  for (IdxT i = k; i < nkeys * n_tiles; i += stride) {
    counters[i] = 0;
  }

  // Lanes share neighboring boundaries. The sentinel at nkeys participates in the exchange.
  const unsigned participating = __ballot_sync(0xffffffffu, k <= nkeys);
  if (k > nkeys) { return; }
  auto lower_bound = [&](IdxT key) {
    IdxT lo = 0, hi = n;
    while (lo < hi) {
      const IdxT mid = (lo + hi) / 2;
      if (static_cast<IdxT>(s_keys[mid]) < key) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  };
  const IdxT b    = lower_bound(k);
  off[k]          = b;
  const IdxT next = __shfl_down_sync(participating, b, 1);
  if (k == nkeys) {
    cnt[k] = 0;
    return;
  }
  const IdxT end = (threadIdx.x % WarpSize == WarpSize - 1) ? lower_bound(k + 1) : next;
  const auto c   = static_cast<uint64_t>(ceildiv<IdxT>(end - b, chunk));
  cnt[k]         = (c << 32) | (c > 1 ? c : 0);
}

/** (Vectorized) load of VecLen contiguous elements, zero when invalid. */
template <int VecLen, typename DataIteratorT, typename SumsT, typename IdxT>
DI void rrbk_load(DataIteratorT d_A, IdxT idx, bool valid, SumsT (&v)[VecLen])
{
  if constexpr (VecLen > 1) {
    TxN_t<SumsT, VecLen> x;
    x.fill(SumsT(0));
    if (valid) { x.load(static_cast<const SumsT*>(d_A), idx); }
#pragma unroll
    for (int c = 0; c < VecLen; ++c) {
      v[c] = x.val.data[c];
    }
  } else {
    v[0] = valid ? static_cast<SumsT>(d_A[idx]) : SumsT(0);
  }
}

// One Neumaier update with explicitly rounded operations on every architecture.
DI void rrbk_compensated_add(float x, float& leading, float& correction)
{
  const float next     = __fadd_rn(leading, x);
  const float residual = fabsf(leading) >= fabsf(x) ? __fadd_rn(__fsub_rn(leading, next), x)
                                                    : __fadd_rn(__fsub_rn(x, next), leading);
  correction           = __fadd_rn(correction, residual);
  leading              = next;
}

template <class T>
using rrbk_csr_acc_t = std::conditional_t<std::is_same_v<T, float>, double, T>;

// Arithmetic NaN payloads vary across GPU architectures. Use one encoding for new NaNs.
DI float rrbk_round_float(double value)
{
  return isnan(value) ? __uint_as_float(0x7fc00000u) : __double2float_rn(value);
}

/**
 * A group of g lanes (lc column lanes x g / lc row lanes) reduces one (item, column tile), where an
 * item is a fixed `chunk`-row slice of one key's sorted rows. Row lanes take rows at a fixed stride
 * and are combined by a fixed shuffle tree. Single-item keys add their result to the output
 * directly; multi-item keys write a partial, and the last item to finish (counted with an integer
 * atomic) adds all partials in item order.
 */
template <int VecLen,
          int kVecs,
          typename DataIteratorT,
          typename WeightT,
          typename SumsT,
          typename IdxT>
RAFT_KERNEL rrbk_csr_reduce_kernel(DataIteratorT d_A,
                                   IdxT lda,
                                   const WeightT* d_weights,
                                   const uint32_t* d_row_ids,
                                   const IdxT* off,
                                   const uint64_t* cnt_off,
                                   IdxT nkeys,
                                   IdxT ncols,
                                   IdxT chunk,
                                   int lc,
                                   int g,
                                   IdxT n_tiles,
                                   rrbk_csr_acc_t<SumsT>* partials,
                                   unsigned* counters,
                                   SumsT* d_sums,
                                   rrbk_csr_acc_t<SumsT>* batch_sums)
{
  const IdxT worker = (static_cast<IdxT>(blockIdx.x) * blockDim.x + threadIdx.x) / g;
  const IdxT item   = worker / n_tiles;
  const IdxT tile   = worker % n_tiles;
  auto item_off     = [&](IdxT k) { return static_cast<IdxT>(cnt_off[k] >> 32); };
  if (item >= item_off(nkeys)) { return; }
  const int lane_in_warp = laneId();
  const int lane         = lane_in_warp % g;
  const unsigned mask    = g == WarpSize ? 0xffffffffu : ((1u << g) - 1u) << (lane_in_warp - lane);
  IdxT lo = 0, hi = nkeys + 1;  // key = last k with item_off(k) <= item
  while (lo < hi) {
    const IdxT mid = (lo + hi) / 2;
    if (item_off(mid) <= item) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const IdxT key    = lo - 1;
  const IdxT j      = item - item_off(key);
  const IdxT nitems = item_off(key + 1) - item_off(key);
  const IdxT r0     = off[key] + j * chunk;
  const IdxT r1     = std::min<IdxT>(r0 + chunk, off[key + 1]);
  const int c       = lane % lc;
  const int r       = lane / lc;
  const int lr      = g / lc;
  const IdxT col0   = tile * (kVecs * VecLen * lc) + c * VecLen;

  rrbk_csr_acc_t<SumsT> acc[kVecs][VecLen] = {};
  SumsT leading[kVecs][VecLen]{}, correction[kVecs][VecLen]{};
  for (IdxT i = r0 + r; i < r1; i += static_cast<IdxT>(lr) * kCsrRowsAhead) {
    SumsT a[kCsrRowsAhead][kVecs][VecLen];
    SumsT w[kCsrRowsAhead];
#pragma unroll
    for (int u = 0; u < kCsrRowsAhead; ++u) {
      const IdxT ii    = i + static_cast<IdxT>(u) * lr;
      const bool valid = ii < r1;
      const IdxT row   = valid ? static_cast<IdxT>(d_row_ids[ii]) : IdxT(0);
      w[u]             = valid ? rrbk_weight<SumsT>(d_weights, row) : SumsT(0);
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
        const IdxT col = col0 + v * VecLen * lc;
        rrbk_load<VecLen>(d_A, lda * row + col, valid && col < ncols, a[u][v]);
      }
    }
#pragma unroll
    for (int u = 0; u < kCsrRowsAhead; ++u) {
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
#pragma unroll
        for (int cc = 0; cc < VecLen; ++cc) {
          if constexpr (std::is_same_v<SumsT, float>) {
            rrbk_compensated_add(__fmul_rn(a[u][v][cc], w[u]), leading[v][cc], correction[v][cc]);
          } else {
            acc[v][cc] = rrbk_fma(a[u][v][cc], w[u], acc[v][cc]);
          }
        }
      }
    }
  }
  if constexpr (std::is_same_v<SumsT, float>) {
    for (int v = 0; v < kVecs; ++v) {
      for (int cc = 0; cc < VecLen; ++cc) {
        if (isfinite(leading[v][cc]) && isfinite(correction[v][cc])) {
          acc[v][cc] = static_cast<double>(leading[v][cc]) + static_cast<double>(correction[v][cc]);
        } else {
          // FP32 can overflow before later terms cancel. Replay only this lane's column
          // in its original row order, with enough exponent range for every finite chunk.
          const IdxT col = col0 + v * VecLen * lc + cc;
          if (col < ncols) {
            for (IdxT i = r0 + r; i < r1; i += lr) {
              const IdxT row = d_row_ids[i];
              acc[v][cc] += static_cast<double>(__fmul_rn(static_cast<float>(d_A[row * lda + col]),
                                                          rrbk_weight<SumsT>(d_weights, row)));
            }
          }
        }
      }
    }
  }
  auto row_lane_tree = [&]() {
    for (int o = g / 2; o >= lc; o /= 2) {
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
#pragma unroll
        for (int cc = 0; cc < VecLen; ++cc) {
          acc[v][cc] += __shfl_down_sync(mask, acc[v][cc], o, g);
        }
      }
    }
  };
  auto add_to_sums = [&]() {
    if (r != 0) { return; }
#pragma unroll
    for (int v = 0; v < kVecs; ++v) {
      const IdxT col = col0 + v * VecLen * lc;
      if (col < ncols) {
#pragma unroll
        for (int cc = 0; cc < VecLen; ++cc) {
          const auto out = key * ncols + col + cc;
          if constexpr (std::is_same_v<SumsT, float>) {
            if (batch_sums) {
              batch_sums[out] += acc[v][cc];
            } else {
              d_sums[out] = rrbk_round_float(static_cast<double>(d_sums[out]) + acc[v][cc]);
            }
          } else {
            d_sums[out] += acc[v][cc];
          }
        }
      }
    }
  };
  row_lane_tree();
  if (nitems == 1) {
    add_to_sums();
    return;
  }
  const IdxT pbase = static_cast<IdxT>(cnt_off[key] & 0xffffffffu);
  if (r == 0) {
#pragma unroll
    for (int v = 0; v < kVecs; ++v) {
      const IdxT col = col0 + v * VecLen * lc;
      if (col < ncols) {
#pragma unroll
        for (int cc = 0; cc < VecLen; ++cc) {
          partials[(pbase + j) * ncols + col + cc] = acc[v][cc];
        }
      }
    }
  }
  // The leader publishes every lane's partial before incrementing. The final
  // increment acquires the preceding increments, then synchronizes the reader lanes.
  __syncwarp(mask);
  unsigned last = 0;
  if (lane == 0) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(counters[key * n_tiles + tile]);
    last = counter.fetch_add(1u, cuda::memory_order_acq_rel) == static_cast<unsigned>(nitems - 1);
  }
  if (!__shfl_sync(mask, last, 0, g)) { return; }
  __syncwarp(mask);
  // Four interleaved accumulators keep four loads in flight; they are added in a fixed order.
  constexpr int kCombine                              = 4;
  rrbk_csr_acc_t<SumsT> acc4[kCombine][kVecs][VecLen] = {};
  for (IdxT jj = r; jj < nitems; jj += static_cast<IdxT>(lr) * kCombine) {
#pragma unroll
    for (int q = 0; q < kCombine; ++q) {
      const IdxT jq = jj + static_cast<IdxT>(q) * lr;
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
        const IdxT col = col0 + v * VecLen * lc;
        if (jq < nitems && col < ncols) {
#pragma unroll
          for (int cc = 0; cc < VecLen; ++cc) {
            acc4[q][v][cc] += __ldcg(partials + (pbase + jq) * ncols + col + cc);
          }
        }
      }
    }
  }
#pragma unroll
  for (int v = 0; v < kVecs; ++v) {
#pragma unroll
    for (int cc = 0; cc < VecLen; ++cc) {
      acc[v][cc] = (acc4[0][v][cc] + acc4[1][v][cc]) + (acc4[2][v][cc] + acc4[3][v][cc]);
    }
  }
  row_lane_tree();
  add_to_sums();
  if (lane == 0) { counters[key * n_tiles + tile] = 0; }
}

template <int VecLen, typename DataIteratorT, typename WeightT, typename SumsT, typename IdxT>
void rrbk_csr_launch(DataIteratorT d_A,
                     IdxT lda,
                     const WeightT* d_weights,
                     const uint32_t* d_row_ids,
                     const IdxT* off,
                     const uint64_t* cnt_off,
                     IdxT nrows,
                     IdxT nkeys,
                     IdxT ncols,
                     IdxT chunk,
                     int lc,
                     IdxT n_tiles,
                     rrbk_csr_acc_t<SumsT>* partials,
                     unsigned* counters,
                     SumsT* d_sums,
                     rrbk_csr_acc_t<SumsT>* batch_sums,
                     cudaStream_t st,
                     bool dry_run)
{
  constexpr int kVecs  = kCsrLaneBytes / (VecLen * sizeof(SumsT));
  const IdxT max_items = nkeys + ceildiv<IdxT>(nrows, chunk);
  // Row lanes per group: about kCsrRowsAhead rows per lane for the mean item length.
  const IdxT mean_rows = std::min<IdxT>(chunk, ceildiv<IdxT>(nrows, nkeys));
  int g                = lc;
  while (g < WarpSize && IdxT{g / lc} * 2 * kCsrRowsAhead <= mean_rows) {
    g *= 2;
  }
  const IdxT n_threads = max_items * n_tiles * g;
  raft::launch_kernel({st, 0, dry_run},
                      dim3(static_cast<uint32_t>(ceildiv<IdxT>(n_threads, IdxT{kCsrBlock}))),
                      dim3(kCsrBlock),
                      rrbk_csr_reduce_kernel<VecLen, kVecs, DataIteratorT, WeightT, SumsT, IdxT>,
                      d_A,
                      lda,
                      d_weights,
                      d_row_ids,
                      off,
                      cnt_off,
                      nkeys,
                      ncols,
                      chunk,
                      lc,
                      g,
                      n_tiles,
                      partials,
                      counters,
                      d_sums,
                      batch_sums);
}

/**
 * General path: stable radix sort of (key, row) in batches of at most kCsrBatchRows rows, then each
 * key's sorted rows are reduced in fixed `chunk`-row items whose partials are added in item order.
 * The chunk size depends only on the shape.
 */
template <typename KeyT = uint32_t,
          typename DataIteratorT,
          typename KeysIteratorT,
          typename WeightT,
          typename SumsT,
          typename IdxT>
void rrbk_csr(DataIteratorT d_A,
              IdxT lda,
              KeysIteratorT d_keys,
              const WeightT* d_weights,
              IdxT nrows,
              IdxT ncols,
              IdxT nkeys,
              SumsT* d_sums,
              cudaStream_t st,
              bool dry_run)
{
  const IdxT batch_rows = std::min<IdxT>(nrows, kCsrBatchRows);
  IdxT chunk            = kCsrChunk;
  {
    // Estimate workers with 1 KiB row tiles when sizing chunks.
    const IdxT tiles = ceildiv<IdxT>(ncols * static_cast<IdxT>(sizeof(SumsT)), 32 * WarpSize);
    while (chunk > kCsrMinChunk &&
           (ceildiv<IdxT>(batch_rows, chunk) + std::min(nkeys, batch_rows)) * tiles <
             kCsrMinWorkers) {
      chunk /= 2;
    }
  }
  cub::DoubleBuffer<KeyT> keys_db(nullptr, nullptr);
  cub::DoubleBuffer<uint32_t> row_ids_db(nullptr, nullptr);
  const int end_bit      = rrbk_key_bits(nkeys);
  std::size_t sort_bytes = 0, scan_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(
    nullptr, sort_bytes, keys_db, row_ids_db, static_cast<int>(batch_rows), 0, end_bit, st));
  RAFT_CUDA_TRY(cub::DeviceScan::ExclusiveSum(nullptr,
                                              scan_bytes,
                                              static_cast<uint64_t*>(nullptr),
                                              static_cast<uint64_t*>(nullptr),
                                              static_cast<int64_t>(nkeys) + 1,
                                              st));

  constexpr int kValuesPerLane = kCsrLaneBytes / sizeof(SumsT);
  constexpr bool kIsPlainPointer =
    std::is_same_v<DataIteratorT, const SumsT*> || std::is_same_v<DataIteratorT, SumsT*>;
  bool vectorized = false;
  if constexpr (kIsPlainPointer) {
    vectorized = ncols % kValuesPerLane == 0 && lda % kValuesPerLane == 0 &&
                 raft::is_aligned(d_A, kCsrLaneBytes) && raft::is_aligned(d_sums, kCsrLaneBytes);
  }
  const IdxT lanes_needed = ceildiv<IdxT>(ncols, kValuesPerLane);
  int lc                  = 1;
  // Split a warp across rows when groups average at least a full reduction chunk.
  const int column_lanes =
    std::is_same_v<SumsT, float> && batch_rows / nkeys >= kCsrChunk ? 16 : WarpSize;
  while (lc < column_lanes && lc < lanes_needed) {
    lc *= 2;
  }
  const IdxT n_tiles = ceildiv<IdxT>(ncols, kValuesPerLane * lc);
  // Each multi-item key has more than `chunk` rows, so it has fewer than 2 * len / chunk items.
  const IdxT max_parts = 2 * ceildiv<IdxT>(batch_rows, chunk);

  // One allocation retains the caller's memory resource and avoids synchronizing it for each
  // temporary. Keep the CUB and array addresses aligned as separate allocations would be.
  std::size_t scratch_bytes = 0;
  auto reserve              = [&](std::size_t bytes) {
    const auto offset = raft::alignTo<std::size_t>(scratch_bytes, 256);
    scratch_bytes     = offset + bytes;
    return offset;
  };
  const auto row_bytes       = sizeof(uint32_t) * batch_rows;
  const auto keys_offset     = reserve(sizeof(KeyT) * batch_rows);
  const auto keys_alt_offset = reserve(sizeof(KeyT) * batch_rows);
  const auto rows_offset     = reserve(row_bytes);
  const auto rows_alt_offset = reserve(row_bytes);
  const auto bounds_offset   = reserve(sizeof(IdxT) * (nkeys + 1));
  const auto counts_offset   = reserve(sizeof(uint64_t) * (nkeys + 1));
  const auto scan_offset     = reserve(sizeof(uint64_t) * (nkeys + 1));
  const auto partials_offset = reserve(sizeof(rrbk_csr_acc_t<SumsT>) * max_parts * ncols);
  const auto counters_offset = reserve(sizeof(unsigned) * nkeys * n_tiles);
  const auto tmp_offset      = reserve(std::max(sort_bytes, scan_bytes));
  rrbk_scratch_buffer storage(scratch_bytes, st, !dry_run);
  auto* scratch     = static_cast<char*>(storage.data());
  auto* keys        = reinterpret_cast<KeyT*>(scratch + keys_offset);
  auto* keys_alt    = reinterpret_cast<KeyT*>(scratch + keys_alt_offset);
  auto* row_ids     = reinterpret_cast<uint32_t*>(scratch + rows_offset);
  auto* row_ids_alt = reinterpret_cast<uint32_t*>(scratch + rows_alt_offset);
  auto* off         = reinterpret_cast<IdxT*>(scratch + bounds_offset);
  auto* cnt         = reinterpret_cast<uint64_t*>(scratch + counts_offset);
  auto* cnt_off     = reinterpret_cast<uint64_t*>(scratch + scan_offset);
  auto* partials    = reinterpret_cast<rrbk_csr_acc_t<SumsT>*>(scratch + partials_offset);
  auto* counters    = reinterpret_cast<unsigned*>(scratch + counters_offset);
  auto* tmp         = scratch + tmp_offset;

  const auto count = std::is_same_v<SumsT, float> && nrows > batch_rows
                       ? static_cast<std::size_t>(nkeys) * ncols
                       : 0;
  rmm::device_uvector<rrbk_csr_acc_t<SumsT>> batch_sums(count, st);
  if constexpr (std::is_same_v<SumsT, float>) {
    if (count && !dry_run) {
      // Carry the caller's initial values in FP64 across sort batches.
      thrust::transform(rmm::exec_policy_nosync(st),
                        d_sums,
                        d_sums + count,
                        batch_sums.data(),
                        [] __device__(float value) { return static_cast<double>(value); });
    }
  }

  for (IdxT batch_start = 0; batch_start < nrows; batch_start += batch_rows) {
    const IdxT n_batch_rows = std::min<IdxT>(batch_rows, nrows - batch_start);
    keys_db                 = cub::DoubleBuffer<KeyT>(keys, keys_alt);
    row_ids_db              = cub::DoubleBuffer<uint32_t>(row_ids, row_ids_alt);
    if (!dry_run) {
      const auto batch_keys = d_keys + batch_start;
      thrust::for_each_n(rmm::exec_policy_nosync(st),
                         thrust::make_counting_iterator(IdxT{0}),
                         n_batch_rows,
                         [=] __device__(IdxT i) {
                           // Map invalid labels to the sentinel before narrowing their type.
                           const auto key = static_cast<uint64_t>(batch_keys[i]);
                           keys[i] =
                             static_cast<KeyT>(key < static_cast<uint64_t>(nkeys) ? key : nkeys);
                           row_ids[i] = static_cast<uint32_t>(i);
                         });
      RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(
        tmp, sort_bytes, keys_db, row_ids_db, static_cast<int>(n_batch_rows), 0, end_bit, st));
    }
    raft::launch_kernel({st, 0, dry_run},
                        dim3(static_cast<uint32_t>(ceildiv<IdxT>(nkeys + 1, 256))),
                        dim3(256),
                        rrbk_csr_offsets_kernel<IdxT, KeyT>,
                        static_cast<const KeyT*>(keys_db.Current()),
                        n_batch_rows,
                        nkeys,
                        chunk,
                        n_tiles,
                        off,
                        cnt,
                        counters);
    if (!dry_run) {
      RAFT_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
        tmp, scan_bytes, cnt, cnt_off, static_cast<int64_t>(nkeys) + 1, st));
    }
    const auto batch_A     = d_A + batch_start * lda;
    const WeightT* batch_w = d_weights != nullptr ? d_weights + batch_start : nullptr;
    auto launch            = [&](auto vec_len) {
      constexpr int VecLen = decltype(vec_len)::value;
      rrbk_csr_launch<VecLen>(batch_A,
                              lda,
                              batch_w,
                              row_ids_db.Current(),
                              off,
                              cnt_off,
                              n_batch_rows,
                              nkeys,
                              ncols,
                              chunk,
                              lc,
                              n_tiles,
                              partials,
                              counters,
                              d_sums,
                              batch_sums.data(),
                              st,
                              dry_run);
    };
    if constexpr (kIsPlainPointer) {
      if (vectorized) {
        launch(std::integral_constant<int, kValuesPerLane>{});
        continue;
      }
    }
    launch(std::integral_constant<int, 1>{});
  }
  if constexpr (std::is_same_v<SumsT, float>) {
    if (count && !dry_run) {
      // Preserve existing NaN payloads, including those belonging to absent keys.
      thrust::transform(rmm::exec_policy_nosync(st),
                        d_sums,
                        d_sums + count,
                        batch_sums.data(),
                        d_sums,
                        [] __device__(float prior, double sum) {
                          return isnan(prior) ? prior : rrbk_round_float(sum);
                        });
    }
  }
}

struct rrbk_short_sum {
  float leading, correction;
  double spilled;

  DI void add(float x)
  {
    const float prior = leading, prior_correction = correction;
    rrbk_compensated_add(x, leading, correction);
    if (!isfinite(leading) || !isfinite(correction)) {
      // Keep the finite prefix before restarting with the term that exceeded FP32's range.
      spilled += static_cast<double>(prior) + static_cast<double>(prior_correction);
      correction = 0;
      leading    = isfinite(x) ? x : 0;
      if (!isfinite(x)) { spilled += static_cast<double>(x); }
    }
  }

  DI void merge(const rrbk_short_sum& other)
  {
    spilled = __dadd_rn(spilled, other.spilled);
    add(other.leading);
    add(other.correction);
  }

  DI void write(float* destination, bool reset)
  {
    const float prior = reset ? 0.0f : *destination;
    add(prior);
    const double total = spilled + (static_cast<double>(leading) + static_cast<double>(correction));
    *destination       = isnan(prior) ? prior : rrbk_round_float(total);
  }
};

constexpr int kShortMaskWarps = 4, kShortDenseWarps = 8;

HDI constexpr int rrbk_short_tile_lanes(int64_t columns, bool sparse)
{
  return sparse ? kShortMaskWarps * WarpSize : (columns > 128 ? WarpSize : 8);
}

// Sparse feature tiles share label ballots. Dense tiles split rows among warps and merge in order.
template <bool Sparse, int V, typename DataIteratorT, typename KeysIteratorT, typename IdxT>
RAFT_KERNEL rrbk_short_rows_kernel(DataIteratorT data,
                                   IdxT ld,
                                   KeysIteratorT labels,
                                   IdxT rows,
                                   IdxT columns,
                                   float* sums,
                                   bool reset)
{
  const int warp = threadIdx.x / WarpSize, lane = threadIdx.x % WarpSize;
  const int tile_lanes   = rrbk_short_tile_lanes(columns, Sparse);
  const int column_lanes = Sparse ? WarpSize : tile_lanes;
  const int column_lane = lane % column_lanes, row_lane = lane / column_lanes;
  const int row_lanes = WarpSize / column_lanes;
  const IdxT key      = blockIdx.y;
  const IdxT col      = (static_cast<IdxT>(blockIdx.x) * tile_lanes +
                    (Sparse ? static_cast<int>(threadIdx.x) : column_lane)) *
                   V;
  bool found = false;
  rrbk_short_sum sum[V]{};
  if constexpr (Sparse) {
    // Share each group of 32 label comparisons across every feature warp in this block.
    constexpr int tile_rows = 4096;
    __shared__ unsigned masks[tile_rows / WarpSize];
    for (IdxT tile = 0; tile < rows; tile += tile_rows) {
      const int count = static_cast<int>(min(static_cast<IdxT>(tile_rows), rows - tile));
      const int words = (count + WarpSize - 1) / WarpSize;
      for (int word = warp; word < words; word += kShortMaskWarps) {
        const IdxT row      = tile + word * WarpSize + lane;
        const unsigned mask = __ballot_sync(
          0xffffffffu,
          row < rows && static_cast<uint64_t>(labels[row]) == static_cast<uint64_t>(key));
        if (lane == 0) { masks[word] = mask; }
      }
      __syncthreads();
      for (int first = 0; first < words; first += WarpSize) {
        const int word      = first + lane;
        const unsigned mask = word < words ? masks[word] : 0;
        unsigned used       = __ballot_sync(0xffffffffu, mask != 0);
        found |= used != 0;
        while (used) {
          const int selected = __ffs(used) - 1;
          used &= used - 1;
          unsigned matches = __shfl_sync(0xffffffffu, mask, selected);
          while (matches) {
            const IdxT matched = tile + (first + selected) * WarpSize + __ffs(matches) - 1;
            matches &= matches - 1;
            float values[V];
            rrbk_load<V>(data, matched * ld + col, col < columns, values);
#pragma unroll
            for (int c = 0; c < V; ++c) {
              sum[c].add(values[c]);
            }
          }
        }
      }
      if (tile + tile_rows < rows) { __syncthreads(); }
    }
  } else {
    constexpr int warps = kShortDenseWarps, window = 512;
    __shared__ uint16_t indices[warps][window];
    __shared__ rrbk_short_sum partial[V][warps][WarpSize];
    for (IdxT base = warp * window; base < rows; base += warps * window) {
      int count = 0;
      for (int offset = 0; offset < window; offset += WarpSize) {
        const IdxT row = base + offset + lane;
        const bool matches =
          row < rows && static_cast<uint64_t>(labels[row]) == static_cast<uint64_t>(key);
        const unsigned mask = __ballot_sync(0xffffffffu, matches);
        if (matches) { indices[warp][count + __popc(mask & ((1u << lane) - 1))] = offset + lane; }
        count += __popc(mask);
      }
      __syncwarp();
      found |= count != 0;
      for (int rank = row_lane; rank < count; rank += 4 * row_lanes) {
        float values[4][V];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int position = rank + u * row_lanes;
          const IdxT row     = position < count ? base + indices[warp][position] : 0;
          rrbk_load<V>(data, row * ld + col, position < count && col < columns, values[u]);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
          for (int c = 0; c < V; ++c) {
            sum[c].add(values[u][c]);
          }
        }
      }
      __syncwarp();
    }
#pragma unroll
    for (int c = 0; c < V; ++c) {
      rrbk_short_sum total = sum[c];
      for (int delta = WarpSize / 2; delta >= column_lanes; delta /= 2) {
        const rrbk_short_sum other{__shfl_down_sync(0xffffffffu, total.leading, delta),
                                   __shfl_down_sync(0xffffffffu, total.correction, delta),
                                   __shfl_down_sync(0xffffffffu, total.spilled, delta)};
        total.merge(other);
      }
      if (row_lane == 0) { partial[c][warp][column_lane] = total; }
    }
    found = __syncthreads_or(found);
    // After the barrier, one lane per output component merges the warp partials in order.
    const int component = threadIdx.x / column_lanes, owner = threadIdx.x % column_lanes;
    const IdxT target = (static_cast<IdxT>(blockIdx.x) * column_lanes + owner) * V + component;
    if (component >= V || target >= columns || (!reset && !found)) { return; }
    rrbk_short_sum total = partial[component][0][owner];
    for (int w = 1; w < warps; ++w) {
      total.merge(partial[component][w][owner]);
    }
    total.write(sums + key * columns + target, reset);
    return;
  }
  if (col >= columns || (!reset && !found)) { return; }
#pragma unroll
  for (int c = 0; c < V; ++c) {
    sum[c].write(sums + key * columns + col + c, reset);
  }
}

template <typename DataIteratorT,
          typename KeysIteratorT,
          typename WeightT,
          typename SumsT,
          typename IdxT>
bool rrbk_try_short_rows(DataIteratorT data,
                         IdxT ld,
                         KeysIteratorT labels,
                         const WeightT* weights,
                         IdxT rows,
                         IdxT columns,
                         IdxT keys,
                         SumsT* sums,
                         cudaStream_t stream,
                         bool dry_run,
                         bool reset)
{
  if constexpr (std::is_same_v<SumsT, float>) {
    if (weights || rows < 128 || rows > 65536 || columns < 32 || columns > 4096 || keys < 16 ||
        keys > 512 || (columns < 128 && rows > 256 * keys) || rows * keys > 4 * 1024 * 1024) {
      return false;
    }
    // Cap repeated label scans. The work within a key is independent of vector alignment.
    const bool sparse = rows <= WarpSize * keys;
    auto launch       = [&](auto vec, auto stride) {
      using Index     = decltype(stride);
      constexpr int V = decltype(vec)::value;
      auto kernel = sparse ? rrbk_short_rows_kernel<true, V, DataIteratorT, KeysIteratorT, Index>
                                 : rrbk_short_rows_kernel<false, V, DataIteratorT, KeysIteratorT, Index>;
      raft::launch_kernel({stream, 0, dry_run},
                          dim3(static_cast<unsigned>(ceildiv<IdxT>(
                                 columns, rrbk_short_tile_lanes(columns, sparse) * V)),
                               static_cast<unsigned>(keys)),
                          dim3((sparse ? kShortMaskWarps : kShortDenseWarps) * WarpSize),
                          kernel,
                          data,
                          stride,
                          labels,
                          static_cast<Index>(rows),
                          static_cast<Index>(columns),
                          sums,
                          reset);
    };
    auto select_vector_width = [&](auto stride) {
      if constexpr (std::is_same_v<DataIteratorT, const float*> ||
                    std::is_same_v<DataIteratorT, float*>) {
        if (columns >= 64 && columns % 4 == 0 && ld % 4 == 0 && raft::is_aligned(data, 16)) {
          launch(std::integral_constant<int, 4>{}, stride);
          return;
        }
      }
      launch(std::integral_constant<int, 1>{}, stride);
    };
    if (ld >= columns && static_cast<uint64_t>(ld) <= (uint64_t{1} << 30) / rows) {
      select_vector_width(static_cast<int>(ld));
    } else {
      select_vector_width(static_cast<int64_t>(ld));
    }
    return true;
  }
  return false;
}

// ---------------------------------------------------------------- dispatch

/**
 * Picks the path from the shape alone, so a given shape takes the same path, with the same
 * summation order, on every GPU.
 */
template <typename DataIteratorT,
          typename KeysIteratorT,
          typename WeightT,
          typename SumsT,
          typename IdxT>
void sum_rows_by_keyrowmajor(DataIteratorT d_A,
                             IdxT lda,
                             KeysIteratorT d_keys,
                             const WeightT* d_weights,
                             IdxT nrows,
                             IdxT ncols,
                             IdxT nkeys,
                             SumsT* d_sums,
                             cudaStream_t st,
                             bool dry_run,
                             bool reset_sums)
{
  if (nrows <= 0 || ncols <= 0 || nkeys <= 0) { return; }
  RAFT_EXPECTS(static_cast<uint64_t>(nkeys) <= std::numeric_limits<uint32_t>::max(),
               "Too many keys");
  // Normalize the public extents before selecting a bounded 32-bit or a wide kernel.
  const int64_t m = nrows, n = ncols, k = nkeys, ld = lda;
  // On wide FP32 input, a column-tiled private reduction rereads keys and weights
  // for each tile. The sorted row path amortizes the sort over the full matrix.
  const bool wide_float = std::is_same_v<SumsT, float> && m >= 65'536 && n >= 512 && k <= 128;
  if (!wide_float && rrbk_make_priv_plan<SumsT>(m, n, k).ok) {
    // Use 32-bit addressing when the inputs and all ordered partials fit.
    constexpr int64_t limit = int64_t{1} << 30;
    if (m < limit && ld > 0 && ld <= limit / m && n <= limit / k / kPrivMaxParts<SumsT>) {
      rrbk_priv(d_A,
                static_cast<int>(ld),
                d_keys,
                d_weights,
                static_cast<int>(m),
                static_cast<int>(n),
                static_cast<int>(k),
                d_sums,
                st,
                dry_run,
                reset_sums);
    } else {
      rrbk_priv(d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run, reset_sums);
    }
    return;
  }
  if constexpr (std::is_same_v<SumsT, float>) {
    // Wider exponent layouts need more than the finish kernel's 16 limbs.
    if (n <= 16 && m <= (int64_t{1} << 44)) {
      const auto plan = rrbk_make_bins_plan(m);
      if (k * n * plan.nbins * sizeof(uint64_t) <= kBinsMaxBytes) {
        rrbk_bins(d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run, reset_sums, plan);
        return;
      }
    }
  }
  // Bound the input address, maximum launch size, and intermediate offsets in 32 bits.
  constexpr int64_t index_limit = int64_t{1} << 30;
  const int64_t max_items       = k + ceildiv<int64_t>(std::min(m, kCsrBatchRows), kCsrMinChunk);
  if (k <= std::numeric_limits<uint16_t>::max() && m <= kCsrBatchRows && ld >= n &&
      ld <= index_limit / m && n <= index_limit / max_items / WarpSize) {
    rrbk_csr<uint16_t>(d_A,
                       static_cast<int>(ld),
                       d_keys,
                       d_weights,
                       static_cast<int>(m),
                       static_cast<int>(n),
                       static_cast<int>(k),
                       d_sums,
                       st,
                       dry_run);
  } else {
    rrbk_csr(d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run);
  }
}

template <typename SumsT, typename Index>
std::size_t rrbk_output_bytes(Index ncols, Index nkeys)
{
  if (ncols <= 0 || nkeys <= 0) { return 0; }
  const auto columns          = static_cast<uint64_t>(ncols);
  const auto keys             = static_cast<uint64_t>(nkeys);
  constexpr auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(SumsT);
  RAFT_EXPECTS(columns <= max_elements / keys, "Row reduction output size overflows size_t");
  return static_cast<std::size_t>(columns * keys) * sizeof(SumsT);
}

/**
 * @brief Computes the weighted reduction of matrix rows for each given key
 *
 * The result is deterministic: repeated calls with the same arguments return the same bits, also
 * on different GPUs.
 *
 * @tparam DataIteratorT Random-access iterator type, for reading input matrix
 *                       (may be a simple pointer type)
 * @tparam KeysIteratorT Random-access iterator type, for reading input keys
 *                       (may be a simple pointer type)
 * @tparam SumsT         Type of the output sums
 * @tparam IdxT          Index type
 *
 * @param[in]  d_A         Input data array (lda x nrows)
 * @param[in]  lda         Real row size for input data, d_A
 * @param[in]  d_keys      Keys for each row (1 x nrows)
 * @param[in]  d_weights   Weights for each observation in d_A (1 x nrows)
 * @param[out] d_keys_char UNUSED, kept for compatibility
 * @param[in]  nrows       Number of rows in d_A and d_keys
 * @param[in]  ncols       Number of data columns in d_A
 * @param[in]  nkeys       Number of unique keys in d_keys
 * @param[out] d_sums      Row sums by key (ncols x d_keys)
 * @param[in]  stream      CUDA stream
 * @param[in]  reset_sums  Whether to reset the output sums to zero before reducing
 * @param[in]  dry_run     Only allocate the scratch memory, without running any CUDA work
 */
template <typename DataIteratorT,
          typename KeysIteratorT,
          typename WeightT,
          typename SumsT,
          typename IdxT>
void reduce_rows_by_key(const DataIteratorT d_A,
                        IdxT lda,
                        KeysIteratorT d_keys,
                        const WeightT* d_weights,
                        char* d_keys_char,
                        IdxT nrows,
                        IdxT ncols,
                        IdxT nkeys,
                        SumsT* d_sums,
                        cudaStream_t stream,
                        bool reset_sums,
                        bool dry_run = false)
{
  static_assert(
    !is_floating_point_v<WeightT> ||
      (is_floating_point_v<SumsT> && sizeof(WeightT) <= sizeof(SumsT)),
    "Floating weight type is broader than the sum type. Instead of silently casting down the "
    "weight precision, we throw an error here.");

  const auto output_bytes = reset_sums ? rrbk_output_bytes<SumsT>(ncols, nkeys) : 0;
  if (rrbk_try_short_rows(d_A,
                          int64_t(lda),
                          d_keys,
                          d_weights,
                          int64_t(nrows),
                          int64_t(ncols),
                          int64_t(nkeys),
                          d_sums,
                          stream,
                          dry_run,
                          reset_sums)) {
    return;
  }
  if (output_bytes && !dry_run) { RAFT_CUDA_TRY(cudaMemsetAsync(d_sums, 0, output_bytes, stream)); }

  (void)d_keys_char;
  sum_rows_by_keyrowmajor(
    d_A, lda, d_keys, d_weights, nrows, ncols, nkeys, d_sums, stream, dry_run, reset_sums);
}

/**
 * @brief Computes the reduction of matrix rows for each given key
 * @tparam DataIteratorT Random-access iterator type, for reading input matrix (may be a simple
 * pointer type)
 * @tparam KeysIteratorT Random-access iterator type, for reading input keys (may be a simple
 * pointer type)
 * @tparam SumsT         Type of the output sums
 * @tparam IdxT          Index type
 * @param[in]  d_A         Input data array (lda x nrows)
 * @param[in]  lda         Real row size for input data, d_A
 * @param[in]  d_keys      Keys for each row (1 x nrows)
 * @param      d_keys_char UNUSED, kept for compatibility
 * @param[in]  nrows       Number of rows in d_A and d_keys
 * @param[in]  ncols       Number of data columns in d_A
 * @param[in]  nkeys       Number of unique keys in d_keys
 * @param[out] d_sums      Row sums by key (ncols x d_keys)
 * @param[in]  stream      CUDA stream
 * @param[in]  reset_sums  Whether to reset the output sums to zero before reducing
 * @param[in]  dry_run     Only allocate the scratch memory, without running any CUDA work
 */
template <typename DataIteratorT, typename KeysIteratorT, typename SumsT, typename IdxT>
void reduce_rows_by_key(const DataIteratorT d_A,
                        IdxT lda,
                        KeysIteratorT d_keys,
                        char* d_keys_char,
                        IdxT nrows,
                        IdxT ncols,
                        IdxT nkeys,
                        SumsT* d_sums,
                        cudaStream_t stream,
                        bool reset_sums,
                        bool dry_run = false)
{
  typedef typename std::iterator_traits<DataIteratorT>::value_type DataType;
  reduce_rows_by_key(d_A,
                     lda,
                     d_keys,
                     static_cast<DataType*>(nullptr),
                     d_keys_char,
                     nrows,
                     ncols,
                     nkeys,
                     d_sums,
                     stream,
                     reset_sums,
                     dry_run);
}

};  // end namespace detail
};  // end namespace linalg
};  // end namespace raft
