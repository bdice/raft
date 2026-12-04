/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_bucket.cuh"
#include "reduce_rows_by_key_certified.cuh"
#include "reduce_rows_by_key_fixed_residual.cuh"
#include "reduce_rows_by_key_fp32_c64_bounded.cuh"
#include "reduce_rows_by_key_fp32_c64_replay.cuh"
#include "reduce_rows_by_key_fp32_four.cuh"
#include "reduce_rows_by_key_fp32_hot_directory.cuh"
#include "reduce_rows_by_key_fp64_c16_indexed.cuh"
#include "reduce_rows_by_key_fp64_c16_modular.cuh"
#include "reduce_rows_by_key_fp64_q52_credit.cuh"
#include "reduce_rows_by_key_fp64_stream_wrap.cuh"
#include "reduce_rows_by_key_fp64_three_limb.cuh"
#include "reduce_rows_by_key_scratch.cuh"

#include <raft/core/detail/macros.hpp>
#include <raft/core/error.hpp>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>
#include <raft/util/vectorized.cuh>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cooperative_groups.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/atomic>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <initializer_list>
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
// The ordered reductions use fixed row partitions and explicit rounding. The
// parallel accumulators combine exact integer or bounded fixed-point terms.
// Alternate launch configurations preserve the arithmetic of the selected path.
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
RAFT_KERNEL rrbk_mark_present_kernel(KeyIt keys, Index rows, Index nkeys, unsigned* present)
{
  const Index step = static_cast<Index>(gridDim.x) * blockDim.x;
  for (Index row = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
       row += step) {
    const auto label = static_cast<uint64_t>(keys[row]);
    if (label >= static_cast<uint64_t>(nkeys)) { continue; }
    const auto key     = static_cast<uint32_t>(label);
    const unsigned bit = 1u << (key & 31);
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> occupied(present[key >> 5]);
    if ((occupied.load(cuda::memory_order_relaxed) & bit) == 0) {
      occupied.fetch_or(bit, cuda::memory_order_relaxed);
    }
  }
}

template <typename KeyIt, typename Index>
auto rrbk_key_presence(KeyIt keys, Index rows, Index nkeys, cudaStream_t stream,
                       bool dry_run, bool reset_sums)
{
  const auto words = reset_sums ? Index{0} : ceildiv(nkeys, Index{32});
  rmm::device_uvector<unsigned> present(words, stream);
  if (reset_sums) { return present; }
  if (!dry_run) {
    RAFT_CUDA_TRY(cudaMemsetAsync(present.data(), 0, words * sizeof(unsigned), stream));
  }
  constexpr int kThreads = 256;
  const auto blocks = std::min<Index>(ceildiv(rows, Index{kThreads}), 128);
  raft::launch_kernel({stream, 0, dry_run},
                      dim3(static_cast<unsigned>(blocks)),
                      dim3(kThreads),
                      rrbk_mark_present_kernel<KeyIt, Index>,
                      keys,
                      rows,
                      nkeys,
                      present.data());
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
constexpr int kPrivMaxParts          = 256;
constexpr int kPrivCohortSize        = 8;

enum class rrbk_priv_output { per_block, per_block_for_cohort, per_cohort };

template <typename SumsT>
DI SumsT rrbk_rank_add(SumsT a, SumsT b)
{
  if constexpr (std::is_same_v<SumsT, float>) {
    return __fadd_rn(a, b);
  } else {
    return __dadd_rn(a, b);
  }
}

/**
 * Few keys: each block owns a fixed range of rows and one tile of columns. It holds n_copies copies
 * of the (nkeys x tile_cols) sums in shared memory; each thread owns one column of one copy and
 * adds its rows in row order, so no atomics are needed. The copies are added in copy order and
 * written to global partials. A cluster can first combine a fixed group of blocks in
 * distributed shared memory. The portable path performs the same fold over global partials.
 */
template <int kRowsAhead,
          typename DataIteratorT,
          typename KeysIteratorT,
          typename WeightT,
          typename SumsT,
          typename IdxT,
          bool WholeRows = false,
          int DenseColumns = 0,
          rrbk_priv_output Output = rrbk_priv_output::per_block>
RAFT_KERNEL __launch_bounds__(kPrivMaxThreads) rrbk_priv_kernel(DataIteratorT d_A,
                                                                IdxT lda,
                                                                const WeightT* d_weights,
                                                                KeysIteratorT d_keys,
                                                                IdxT nrows,
                                                                IdxT ncols,
                                                                IdxT nkeys,
                                                                int tile_cols,
                                                                IdxT rows_per_part,
                                                                IdxT active_parts,
                                                                SumsT* partials)
{
  if constexpr (DenseColumns > 0) {
    lda = ncols = tile_cols = DenseColumns;
  }
  extern __shared__ __align__(16) unsigned char rrbk_priv_smem[];
  SumsT* priv        = reinterpret_cast<SumsT*>(rrbk_priv_smem);
  const int n_copies = blockDim.x / tile_cols;
  const int c        = threadIdx.x % tile_cols;
  const int p        = threadIdx.x / tile_cols;
  const IdxT col     = WholeRows ? c : static_cast<IdxT>(blockIdx.y) * tile_cols + c;
  constexpr bool kCluster = Output == rrbk_priv_output::per_cohort;
  const IdxT part         = static_cast<IdxT>(blockIdx.x);
  // Padded cluster ranks take part in the shared fold with a zero contribution.
  const IdxT r0 = kCluster && part >= active_parts ? nrows : part * rows_per_part;
  const IdxT r1 = r0 + std::min<IdxT>(rows_per_part, nrows - r0);
  const IdxT n_copy  = nkeys * tile_cols;
  for (IdxT i = threadIdx.x; i < n_copies * n_copy; i += blockDim.x) {
    priv[i] = SumsT(0);
  }
  __syncthreads();
  if ((WholeRows || col < ncols) && (!kCluster || p < r1 - r0)) {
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
        key[u]           = valid ? static_cast<IdxT>(d_keys[row]) : IdxT(0);
      }
#pragma unroll
      for (int u = 0; u < kRowsAhead; ++u) {
        mine[key[u] * tile_cols] = rrbk_fma(a[u], w[u], mine[key[u] * tile_cols]);
      }
    }
  }
  __syncthreads();
  for (IdxT i = threadIdx.x; i < n_copy; i += blockDim.x) {
    const IdxT cc = static_cast<IdxT>(blockIdx.y) * tile_cols + i % tile_cols;
    if (!WholeRows && cc >= ncols) { continue; }
    SumsT t = SumsT(0);
    for (int q = 0; q < n_copies; ++q) {
      t += priv[static_cast<IdxT>(q) * n_copy + i];
    }
    if constexpr (kCluster) {
      // One thread owns this output in every copy during the fold. It can reuse copy zero
      // after reading its own entries without overwriting another thread's inputs.
      priv[i] = t;
    } else if constexpr (WholeRows && Output == rrbk_priv_output::per_block) {
      partials[static_cast<size_t>(i) * gridDim.x + blockIdx.x] = t;
    } else {
      partials[static_cast<size_t>(part) * nkeys * ncols + (i / tile_cols) * ncols + cc] = t;
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (kCluster) {
    auto cluster = cooperative_groups::this_cluster();
    cluster.sync();
    const auto rank_outputs = ceildiv<IdxT>(n_copy, kPrivCohortSize * WarpSize) * WarpSize;
    const IdxT first        = cluster.block_rank() * rank_outputs;
    const IdxT last         = std::min<IdxT>(first + rank_outputs, n_copy);
    SumsT* out              = partials + static_cast<size_t>(part / kPrivCohortSize) * n_copy;
    for (IdxT i = first + threadIdx.x; i < last; i += blockDim.x) {
      SumsT sum = SumsT(0);
#pragma unroll
      for (int rank = 0; rank < kPrivCohortSize; ++rank) {
        sum = rrbk_rank_add(sum, cluster.map_shared_rank(priv, rank)[i]);
      }
      out[i] = sum;
    }
    // A rank can return only after every peer has finished reading its shared memory.
    cluster.sync();
  }
#endif
}

/** Adds the n_parts partials of each output in a fixed order: thread row s adds partials s, s + 8,
 * ..., then the 8 rows are added in order. For the portable cohort path, recover the logical
 * cohort partial in the same rank order as the distributed shared-memory kernel. */
template <typename SumsT, typename IdxT, bool FoldCohorts, bool PreserveEmpty>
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
    const IdxT parts = FoldCohorts ? ceildiv<IdxT>(n_parts, kPrivCohortSize) : n_parts;
    for (IdxT b = threadIdx.y; b < parts; b += kSplit) {
      if constexpr (FoldCohorts) {
        SumsT sum = SumsT(0);
        const auto first = b * kPrivCohortSize;
#pragma unroll
        for (int rank = 0; rank < kPrivCohortSize; ++rank) {
          const auto p = first + rank;
          sum = rrbk_rank_add(sum, p < n_parts ? partials[p * n_out + i] : SumsT(0));
        }
        t += sum;
      } else {
        t += partials[b * n_out + i];
      }
    }
  }
  part[threadIdx.y][threadIdx.x] = t;
  __syncthreads();
  if (threadIdx.y == 0 && i < n_out) {
    if constexpr (PreserveEmpty) {
      if (!rrbk_is_key_present(present, i / ncols)) { return; }
    }
    SumsT s = d_sums[i];
#pragma unroll
    for (int q = 0; q < kSplit; ++q) {
      s += part[q][threadIdx.x];
    }
    d_sums[i] = s;
  }
}

template <typename SumsT, typename IdxT, bool PreserveEmpty>
RAFT_KERNEL rrbk_fold_private_transposed(const SumsT* partials,
                                        IdxT parts,
                                        IdxT width,
                                        SumsT* sums,
                                        const unsigned* present,
                                        IdxT ncols)
{
  const IdxT output = blockIdx.x * 4 + threadIdx.x / 32;
  if (output >= width) { return; }
  if constexpr (PreserveEmpty) {
    if (!rrbk_is_key_present(present, output / ncols)) { return; }
  }
  SumsT partial = 0;
  for (IdxT p = threadIdx.x % 32; p < parts; p += 32) {
    partial += partials[static_cast<size_t>(output) * parts + p];
  }
  for (int d = 16; d; d /= 2) {
    partial += __shfl_down_sync(0xffffffffu, partial, d);
  }
  if (threadIdx.x % 32 == 0) { sums[output] += partial; }
}

template <typename Kernel>
bool rrbk_can_launch_priv_cluster(Kernel kernel, cudaLaunchConfig_t const& config)
{
  int device, cluster_launch;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&cluster_launch, cudaDevAttrClusterLaunch, device));
  if (!cluster_launch) { return false; }
  cudaFuncAttributes attributes{};
  RAFT_CUDA_TRY(cudaFuncGetAttributes(&attributes, kernel));
  // A forward-compatible binary can run a kernel compiled from pre-SM90 virtual code.
  if (attributes.ptxVersion < 90 || attributes.binaryVersion < 90) { return false; }
  int max_size;
  RAFT_CUDA_TRY(cudaOccupancyMaxPotentialClusterSize(&max_size, kernel, &config));
  return max_size >= kPrivCohortSize;
}

// Interleaved key panels keep the distinction between each warp's private
// table and each feature plane. The measured 100-key case uses five panels.
constexpr int kKeyPanelCopies  = 3;
constexpr int kKeyPanelParts   = 128;
constexpr int kKeyPanelThreads = kKeyPanelCopies * WarpSize;

template <int Columns, int KeysPerPanel, int Panels, int FixedKeys = 0>
struct rrbk_key_panel_shape {
  static constexpr int columns    = Columns;
  static constexpr int panel_keys = KeysPerPanel;
  static constexpr int panels     = Panels;
  static constexpr int lanes      = Columns / 4;
  static constexpr int cells      = KeysPerPanel * Columns;
  static constexpr size_t bytes   = sizeof(float) * cells * kKeyPanelCopies;
  static_assert(bytes <= kPrivSmemBytes);
  static_assert(FixedKeys == 0 || FixedKeys == KeysPerPanel * Panels);

  HDI static int keys(int key_count) { return FixedKeys == 0 ? key_count : FixedKeys; }
  DI static bool valid_output(int key, int key_count) { return FixedKeys != 0 || key < key_count; }
};

template <typename Shape, bool Cluster, bool Weighted, typename KeyIt>
RAFT_KERNEL rrbk_key_panel_partials(const float* matrix,
                                    KeyIt keys,
                                    const float* weights,
                                    int rows,
                                    int key_count,
                                    int rows_per_part,
                                    int active_parts,
                                    float* partials)
{
  constexpr int kAhead = 8;
  extern __shared__ __align__(16) unsigned char key_panel_storage[];
  auto* priv      = reinterpret_cast<float*>(key_panel_storage);
  key_count       = Shape::keys(key_count);
  const int panel = blockIdx.y;
  const int part  = blockIdx.x;
  const int first = part < active_parts ? part * rows_per_part : rows;
  const int end   = first + min(rows_per_part, rows - first);
  const int copy  = threadIdx.x / WarpSize;
  const int lane  = threadIdx.x % WarpSize;
  for (int cell = threadIdx.x; cell < Shape::cells * kKeyPanelCopies; cell += kKeyPanelThreads) {
    priv[cell] = 0.0f;
  }
  __syncthreads();

  if (lane < Shape::lanes) {
    constexpr int stride = Shape::panel_keys * Shape::lanes;
    auto* mine           = priv + copy * Shape::cells + lane;
    for (int start = first + copy; start < end; start += kKeyPanelCopies * kAhead) {
      float4 values[kAhead];
      float row_weights[kAhead];
      int slots[kAhead];
#pragma unroll
      for (int u = 0; u < kAhead; ++u) {
        if constexpr (!Weighted && Shape::columns == 128) {
          const int row = start + u * kKeyPanelCopies;
          const auto label = row < end ? static_cast<uint64_t>(keys[row])
                                       : static_cast<uint64_t>(key_count);
          const auto key = static_cast<unsigned>(label);
          const auto panel_index = key / Shape::panels;
          // Combine the side-effect-free checks into one load predicate.
          const bool belongs = (label < static_cast<uint64_t>(key_count)) &
                               (key - panel_index * Shape::panels == static_cast<unsigned>(panel));
          slots[u] = belongs ? static_cast<int>(panel_index) * Shape::lanes : -1;
          if (belongs) {
            const auto* from = matrix + row * Shape::columns + lane * 4;
            values[u] = *reinterpret_cast<const float4*>(from);
          }
        } else {
          const int row  = start + u * kKeyPanelCopies;
          const auto key = row < end ? static_cast<uint64_t>(keys[row]) : UINT64_MAX;
          slots[u]       = -1;
          if (key < static_cast<uint64_t>(key_count)) {
            const int valid_key = static_cast<int>(key);
            if (valid_key % Shape::panels == panel) {
              slots[u]         = (valid_key / Shape::panels) * Shape::lanes;
              const auto* from = matrix + row * Shape::columns + lane * 4;
              values[u]        = *reinterpret_cast<const float4*>(from);
              if constexpr (Weighted) { row_weights[u] = weights[row]; }
            }
          }
        }
      }
#pragma unroll
      for (int u = 0; u < kAhead; ++u) {
        if (slots[u] >= 0) {
          auto* sum       = mine + slots[u];
          const auto v    = values[u];
          const float w   = Weighted ? row_weights[u] : 1.0f;
          sum[0]          = rrbk_fma(v.x, w, sum[0]);
          sum[stride]     = rrbk_fma(v.y, w, sum[stride]);
          sum[2 * stride] = rrbk_fma(v.z, w, sum[2 * stride]);
          sum[3 * stride] = rrbk_fma(v.w, w, sum[3 * stride]);
        }
      }
    }
  }
  __syncthreads();

  const auto shared_index = [](int cell) {
    const int key     = cell / Shape::columns;
    const int feature = cell % Shape::columns;
    return ((feature % 4) * Shape::panel_keys + key) * Shape::lanes + feature / 4;
  };
  const auto output_key = [panel](int cell) {
    return (cell / Shape::columns) * Shape::panels + panel;
  };
  const int outputs = key_count * Shape::columns;
  for (int cell = threadIdx.x; cell < Shape::cells; cell += kKeyPanelThreads) {
    const int key = output_key(cell);
    if (!Shape::valid_output(key, key_count)) { continue; }
    const int at = shared_index(cell);
    float sum    = 0.0f;
#pragma unroll
    for (int p = 0; p < kKeyPanelCopies; ++p) {
      sum = rrbk_rank_add(sum, priv[p * Shape::cells + at]);
    }
    if constexpr (Cluster) {
      // Each output reads every one of its copies before reusing copy zero.
      priv[at] = sum;
    } else {
      const int output = key * Shape::columns + cell % Shape::columns;
      partials[static_cast<size_t>(part) * outputs + output] = sum;
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (Cluster) {
    auto cluster = cooperative_groups::this_cluster();
    cluster.sync();
    constexpr int segment = ceildiv(Shape::cells, kPrivCohortSize * WarpSize) * WarpSize;
    const int begin       = cluster.block_rank() * segment;
    const int stop        = begin + segment < Shape::cells ? begin + segment : Shape::cells;
    auto* out             = partials + static_cast<size_t>(part / kPrivCohortSize) * outputs;
    for (int cell = begin + threadIdx.x; cell < stop; cell += kKeyPanelThreads) {
      const int key = output_key(cell);
      if (!Shape::valid_output(key, key_count)) { continue; }
      const int at = shared_index(cell);
      float sum    = 0.0f;
#pragma unroll
      for (int rank = 0; rank < kPrivCohortSize; ++rank) {
        sum = rrbk_rank_add(sum, cluster.map_shared_rank(priv, rank)[at]);
      }
      out[key * Shape::columns + cell % Shape::columns] = sum;
    }
    cluster.sync();
  }
#endif
}

template <int Columns, bool Weighted, typename KeyIt>
RAFT_KERNEL rrbk_key_panel_replay(
  const float* matrix, KeyIt keys, const float* weights, int rows, float* sums)
{
  // A finite FP32 product is an integer multiple of 2^-298. Its integer
  // magnitude needs 554 bits and summing at most 2^21 rows needs 575.
  // Each base-2^40 digit sum fits in a signed 64-bit word.
  constexpr rrbk_bins_plan plan{rrbk_exact_double::kDigitBits, 149, 15};
  constexpr int kThreads = 256;
  __shared__ unsigned long long digits[Columns][plan.nbins];
  __shared__ unsigned flags[Columns];
  __shared__ bool replay[Columns];
  const auto key          = static_cast<uint64_t>(blockIdx.x);
  auto* output            = sums + key * Columns;
  const bool needs_replay = threadIdx.x < Columns && !isfinite(output[threadIdx.x]);
  if (threadIdx.x < Columns) { replay[threadIdx.x] = needs_replay; }
  if (__syncthreads_or(needs_replay) == 0) { return; }

  for (int i = threadIdx.x; i < Columns * plan.nbins; i += kThreads) {
    digits[i / plan.nbins][i % plan.nbins] = 0;
  }
  if (threadIdx.x < Columns) { flags[threadIdx.x] = 0; }
  __syncthreads();

  const int lane = threadIdx.x % WarpSize;
  for (int row = threadIdx.x / WarpSize; row < rows; row += kThreads / WarpSize) {
    int matches = 0;
    if (lane == 0) { matches = static_cast<uint64_t>(keys[row]) == key; }
    if (!__shfl_sync(0xffffffffu, matches, 0)) { continue; }
    const float weight = Weighted ? weights[row] : 1.0f;
    const unsigned wb  = __float_as_uint(weight);
    const unsigned we  = (wb >> 23) & 255u;
    const auto wm      = (wb & 0x7fffffu) | (we == 0 ? 0u : 0x800000u);
    const auto* input  = matrix + row * Columns;
#pragma unroll
    for (int c = lane; c < Columns; c += WarpSize) {
      if (!replay[c]) { continue; }
      const float value = input[c];
      const unsigned vb = __float_as_uint(value);
      const unsigned ve = (vb >> 23) & 255u;
      if (we == 255u || ve == 255u) {
        atomicOr(flags + c, rrbk_nonfinite_flags(__float_as_uint(__fmul_rn(value, weight))));
      } else {
        const auto vm = (vb & 0x7fffffu) | (ve == 0 ? 0u : 0x800000u);
        const int shift =
          (we == 0 ? 0 : static_cast<int>(we) - 1) + (ve == 0 ? 0 : static_cast<int>(ve) - 1);
        rrbk_exact_double::add_shifted(
          static_cast<unsigned long long>(vm) * wm,
          shift,
          ((vb ^ wb) >> 31) != 0,
          [&](int limb, unsigned long long digit) { atomicAdd(digits[c] + limb, digit); });
      }
    }
  }
  __syncthreads();
  if (needs_replay) {
    const unsigned special = flags[threadIdx.x];
    output[threadIdx.x]    = special == 0
                               ? rrbk_round_raw_bins(digits[threadIdx.x], plan)
                               : rrbk_compact_finish_raw(digits[threadIdx.x], special, 0.0f, plan);
  }
}

template <typename Shape, bool Weighted, typename KeyIt>
void rrbk_key_panel_reduce(const float* matrix,
                           KeyIt keys,
                           const float* weights,
                           int rows,
                           int key_count,
                           float* sums,
                           cudaStream_t stream,
                           bool dry_run)
{
  const int outputs               = key_count * Shape::columns;
  const int rows_per_part         = ceildiv(rows, kKeyPanelParts);
  const int parts                 = ceildiv(rows, rows_per_part);
  const int cohorts               = ceildiv(parts, kPrivCohortSize);
  constexpr auto clustered_kernel = rrbk_key_panel_partials<Shape, true, Weighted, KeyIt>;
  constexpr auto portable_kernel  = rrbk_key_panel_partials<Shape, false, Weighted, KeyIt>;
  cudaLaunchAttribute layout{};
  layout.id               = cudaLaunchAttributeClusterDimension;
  layout.val.clusterDim.x = kPrivCohortSize;
  layout.val.clusterDim.y = layout.val.clusterDim.z = 1;
  const dim3 clustered_grid(cohorts * kPrivCohortSize, Shape::panels);
  const dim3 block(kKeyPanelThreads);
  cudaLaunchConfig_t config{};
  config.gridDim          = clustered_grid;
  config.blockDim         = block;
  config.dynamicSmemBytes = Shape::bytes;
  config.stream           = stream;
  config.attrs            = &layout;
  config.numAttrs         = 1;
  const bool clustered    = rrbk_can_launch_priv_cluster(clustered_kernel, config);
  const int stored        = clustered ? cohorts : parts;
  rmm::device_uvector<float> partials(static_cast<size_t>(stored) * outputs, stream);
  if (clustered) {
    raft::launch_kernel({stream, Shape::bytes, dry_run, {layout}},
                        clustered_grid,
                        block,
                        clustered_kernel,
                        matrix,
                        keys,
                        weights,
                        rows,
                        key_count,
                        rows_per_part,
                        parts,
                        partials.data());
  } else {
    raft::launch_kernel({stream, Shape::bytes, dry_run},
                        dim3(parts, Shape::panels),
                        block,
                        portable_kernel,
                        matrix,
                        keys,
                        weights,
                        rows,
                        key_count,
                        rows_per_part,
                        parts,
                        partials.data());
  }
  const auto merge = clustered ? rrbk_ordered_partials_kernel<float, int, false, false>
                               : rrbk_ordered_partials_kernel<float, int, true, false>;
  raft::launch_kernel({stream, 0, dry_run},
                      dim3(ceildiv(outputs, WarpSize)),
                      dim3(WarpSize, 8),
                      merge,
                      static_cast<const float*>(partials.data()),
                      stored,
                      outputs,
                      sums,
                      static_cast<const unsigned*>(nullptr),
                      Shape::columns);
  raft::launch_kernel({stream, 0, dry_run},
                      dim3(key_count),
                      dim3(256),
                      rrbk_key_panel_replay<Shape::columns, Weighted, KeyIt>,
                      matrix,
                      keys,
                      weights,
                      rows,
                      sums);
}

// Keep the original measured loop and validate on the label load.
// In this fixed five-panel shape, signed -1 belongs to no panel.
template <typename KeyIt>
struct rrbk_c128_checked_keys {
  KeyIt labels;

  DI int operator[](int row)
  {
    using label_type = std::remove_cv_t<std::remove_reference_t<decltype(labels[row])>>;
    int checked;
    if constexpr (std::is_integral_v<label_type> && sizeof(label_type) <= sizeof(uint32_t)) {
      const auto key = static_cast<uint32_t>(labels[row]);
      asm("{ .reg .pred valid; setp.lt.u32 valid, %1, 100; selp.s32 %0, %1, -1, valid; }"
          : "=r"(checked) : "r"(key));
    } else {
      const auto key = static_cast<uint64_t>(labels[row]);
      const auto low = static_cast<uint32_t>(key);
      asm("{ .reg .pred valid; setp.lt.u64 valid, %1, 100; selp.s32 %0, %2, -1, valid; }"
          : "=r"(checked) : "l"(key), "r"(low));
    }
    return checked;
  }
};

template <typename T, int Keys>
struct rrbk_c128_geometry {
  static constexpr int panels = Keys == 10 ? 1 : 5;
  static constexpr int panel_keys = Keys / panels;
  static constexpr int copies = Keys == 10 ? 4 : (std::is_same_v<T, float> ? 3 : 2);
  static constexpr int max_parts = Keys == 10 ? 304 : (std::is_same_v<T, float> ? 128 : 80);
  static constexpr int vectors = sizeof(T) == sizeof(float) ? 4 : 2;
  static constexpr int lanes = 128 / vectors;
  static constexpr int threads = lanes * copies;
  static constexpr int cells = panel_keys * 128;
  static constexpr size_t shared_bytes = sizeof(T) * cells * copies;
  static_assert(shared_bytes <= kPrivSmemBytes);
};

template <typename T, int Keys, bool Cluster, typename KeyIt, typename Weight>
RAFT_KERNEL rrbk_c128_panel_partials(const T* matrix,
                                    KeyIt keys,
                                    const Weight* weights,
                                    int rows,
                                    int rows_per_part,
                                    int active_parts,
                                    T* partials)
{
  using shape = rrbk_c128_geometry<T, Keys>;
  constexpr int ahead = 8;
  constexpr int columns = 128;
  extern __shared__ __align__(16) unsigned char c128_shared[];
  auto* priv = reinterpret_cast<T*>(c128_shared);
  const int panel = blockIdx.y;
  const int rank_part = blockIdx.x;
  const int first = rank_part < active_parts ? rank_part * rows_per_part : rows;
  const int end = first + min(rows_per_part, rows - first);
  const int copy = threadIdx.x / shape::lanes;
  const int lane = threadIdx.x % shape::lanes;
  for (int cell = threadIdx.x; cell < shape::cells * shape::copies; cell += shape::threads) {
    priv[cell] = T(0);
  }
  __syncthreads();

  auto* mine = priv + copy * shape::cells + lane;
  for (int start = first + copy; start < end; start += shape::copies * ahead) {
    T values[ahead][shape::vectors]{};
    T row_weights[ahead]{};
    int slots[ahead];
#pragma unroll
    for (int u = 0; u < ahead; ++u) {
      const int row = start + u * shape::copies;
      const bool valid = row < end;
      const int key = valid ? static_cast<int>(keys[row]) : 0;
      const bool mine_key = key % shape::panels == panel;
      slots[u] = mine_key ? (key / shape::panels) * shape::lanes : -1;
      if (valid && mine_key) {
        const auto* from = matrix + row * columns + lane * shape::vectors;
        if constexpr (std::is_same_v<T, float>) {
          const auto vec = *reinterpret_cast<const float4*>(from);
          values[u][0] = vec.x;
          values[u][1] = vec.y;
          values[u][2] = vec.z;
          values[u][3] = vec.w;
        } else {
          const auto vec = *reinterpret_cast<const double2*>(from);
          values[u][0] = vec.x;
          values[u][1] = vec.y;
        }
        row_weights[u] = rrbk_weight<T>(weights, row);
      }
    }
#pragma unroll
    for (int u = 0; u < ahead; ++u) {
      if (slots[u] >= 0) {
#pragma unroll
        for (int c = 0; c < shape::vectors; ++c) {
          auto& cell = mine[slots[u] + c * shape::panel_keys * shape::lanes];
          cell = rrbk_fma(values[u][c], row_weights[u], cell);
        }
      }
    }
  }
  __syncthreads();

  const auto shared_index = [](int cell) {
    const int key = cell / columns;
    const int feature = cell % columns;
    return ((feature % shape::vectors) * shape::panel_keys + key) * shape::lanes +
           feature / shape::vectors;
  };
  const auto output_index = [panel](int cell) {
    const int key = (cell / columns) * shape::panels + panel;
    return key * columns + cell % columns;
  };
  for (int cell = threadIdx.x; cell < shape::cells; cell += shape::threads) {
    const int at = shared_index(cell);
    T sum = T(0);
#pragma unroll
    for (int p = 0; p < shape::copies; ++p) { sum = rrbk_rank_add(sum, priv[p * shape::cells + at]); }
    if constexpr (Cluster) {
      // Read all private copies for the same cell before reusing copy zero.
      priv[at] = sum;
    } else {
      partials[static_cast<size_t>(rank_part) * Keys * columns + output_index(cell)] = sum;
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (Cluster) {
    auto group = cooperative_groups::this_cluster();
    group.sync();
    constexpr int segment = ceildiv(shape::cells, kPrivCohortSize * WarpSize) * WarpSize;
    const int begin = group.block_rank() * segment;
    const int stop = begin + segment < shape::cells ? begin + segment : shape::cells;
    auto* out = partials + static_cast<size_t>(rank_part / kPrivCohortSize) * Keys * columns;
    for (int cell = begin + threadIdx.x; cell < stop; cell += shape::threads) {
      const int at = shared_index(cell);
      T sum = T(0);
#pragma unroll
      for (int rank = 0; rank < kPrivCohortSize; ++rank) {
        sum = rrbk_rank_add(sum, group.map_shared_rank(priv, rank)[at]);
      }
      out[output_index(cell)] = sum;
    }
    group.sync();
  }
#endif
}


template <typename KeyIt>
void rrbk_c128_checked_access(const float* matrix,
                          KeyIt keys,
                          const float* weights,
                          int rows,
                          float* sums,
                          cudaStream_t stream,
                          bool dry_run)
{
  using shape = rrbk_c128_geometry<float, 100>;
  constexpr int outputs = 100 * 128;
  const int rows_per_part = ceildiv(rows, shape::max_parts);
  const int parts = ceildiv(rows, rows_per_part);
  const int cohorts = ceildiv(parts, kPrivCohortSize);
  using checked_key_it = rrbk_c128_checked_keys<KeyIt>;
  constexpr auto cluster_kernel =
    rrbk_c128_panel_partials<float, 100, true, checked_key_it, float>;
  constexpr auto portable_kernel =
    rrbk_c128_panel_partials<float, 100, false, checked_key_it, float>;
  cudaLaunchAttribute layout{};
  layout.id = cudaLaunchAttributeClusterDimension;
  layout.val.clusterDim = {kPrivCohortSize, 1, 1};
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(cohorts * kPrivCohortSize, shape::panels);
  config.blockDim = dim3(shape::threads);
  config.dynamicSmemBytes = shape::shared_bytes;
  config.stream = stream;
  config.attrs = &layout;
  config.numAttrs = 1;
  const bool clustered = rrbk_can_launch_priv_cluster(cluster_kernel, config);
  const int stored = clustered ? cohorts : parts;

  rmm::device_uvector<float> partials(static_cast<std::size_t>(stored) * outputs, stream);
  const checked_key_it checked{keys};

  auto launch = [&](auto kernel, dim3 grid, std::initializer_list<cudaLaunchAttribute> attrs) {
    raft::launch_kernel({stream, shape::shared_bytes, dry_run, attrs}, grid, config.blockDim,
                        kernel, matrix, checked, weights, rows, rows_per_part, parts, partials.data());
  };
  if (clustered) {
    launch(cluster_kernel, config.gridDim, {layout});
  } else {
    launch(portable_kernel, dim3(parts, shape::panels), {});
  }
  const auto merge = clustered ? rrbk_ordered_partials_kernel<float, int, false, false>
                               : rrbk_ordered_partials_kernel<float, int, true, false>;
  raft::launch_kernel({stream, 0, dry_run}, dim3(ceildiv(outputs, WarpSize)), dim3(WarpSize, 8),
                      merge, static_cast<const float*>(partials.data()), stored, outputs, sums,
                      static_cast<const unsigned*>(nullptr), 128);
  raft::launch_kernel({stream, 0, dry_run}, dim3(100), dim3(256),
                      rrbk_key_panel_replay<128, true, KeyIt>, matrix, keys, weights, rows, sums);
}

constexpr int kC256TileRows = 512;

// A bit per row holds the membership of each key in the tile. Each warp then
// reads contiguous column vectors for its key, visiting rows in increasing order.
template <class KeyIt>
RAFT_KERNEL __launch_bounds__(256) rrbk_c256_tile_masks(
  const float* matrix, KeyIt labels, const float* weights, int rows, int keys, float* partials)
{
  constexpr int words = kC256TileRows / 32;
  constexpr int warps = 8;
  __shared__ unsigned masks[12][words];
  const int lane  = threadIdx.x % 32;
  const int warp  = threadIdx.x / 32;
  const int start = blockIdx.x * kC256TileRows;
  for (int word = warp; word < words; word += warps) {
    const int row    = start + word * 32 + lane;
    const auto label = row < rows ? static_cast<uint64_t>(labels[row]) : UINT64_MAX;
    for (int key = 0; key < keys; ++key) {
      const auto members = __ballot_sync(0xffffffffu, label == static_cast<unsigned>(key));
      if (lane == 0) { masks[key][word] = members; }
    }
  }
  __syncthreads();
  for (int key = warp; key < keys; key += warps) {
    float summed[2][4]{};
    for (int word = 0; word < words; ++word) {
      unsigned remaining = masks[key][word];
      while (remaining != 0) {
        const int row = start + word * 32 + __ffs(remaining) - 1;
        remaining &= remaining - 1;
        const float weight = weights[row];
        const auto* src    = reinterpret_cast<const float4*>(matrix + row * 256) + lane;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const auto v          = src[half * 32];
          const float values[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            summed[half][j] = __fmaf_rn(values[j], weight, summed[half][j]);
          }
        }
      }
    }
    auto* out = partials + (blockIdx.x * keys + key) * 256 + 4 * lane;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        out[128 * half + j] = summed[half][j];
      }
    }
  }
}

template <int Split>
RAFT_KERNEL rrbk_c256_tile_finish(const float* partials, int count, int cells, float* sums)
{
  __shared__ double parts[Split][32];
  const int column = blockIdx.x * 32 + threadIdx.x;
  double value     = 0.0;
  for (int tile = threadIdx.y; tile < count; tile += Split) {
    value = __dadd_rn(value, static_cast<double>(partials[tile * cells + column]));
  }
  parts[threadIdx.y][threadIdx.x] = value;
  __syncthreads();
  if (threadIdx.y == 0) {
    double total = 0.0;
#pragma unroll
    for (int j = 0; j < Split; ++j) {
      total = __dadd_rn(total, parts[j][threadIdx.x]);
    }
    sums[column] = __double2float_rn(total);
  }
}

// Reproduce the tile boundaries and the eight accumulator chains of the
// ordinary fold when the active memory resource cannot hold the partials.
template <class KeyIt>
RAFT_KERNEL rrbk_c256_direct_fold(
  const float* matrix, KeyIt labels, const float* weights, int rows, float* sums)
{
  const int key    = blockIdx.y;
  const int column = blockIdx.x * 32 + threadIdx.x;
  double chain     = 0.0;
  for (int begin = threadIdx.y * kC256TileRows; begin < rows; begin += 8 * kC256TileRows) {
    float tile_sum = 0.0f;
    const int end  = min(begin + kC256TileRows, rows);
    for (int row = begin; row < end; ++row) {
      if (static_cast<uint64_t>(labels[row]) == static_cast<unsigned>(key)) {
        tile_sum = __fmaf_rn(matrix[row * 256 + column], weights[row], tile_sum);
      }
    }
    chain = __dadd_rn(chain, static_cast<double>(tile_sum));
  }
  __shared__ double parts[8][32];
  parts[threadIdx.y][threadIdx.x] = chain;
  __syncthreads();
  if (threadIdx.y == 0) {
    double total = 0.0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      total = __dadd_rn(total, parts[i][threadIdx.x]);
    }
    sums[key * 256 + column] = __double2float_rn(total);
  }
}

template <typename KeyIt>
bool rrbk_c256_reduce_masks(const float* matrix,
                            KeyIt labels,
                            const float* weights,
                            int rows,
                            int key_count,
                            float* sums,
                            cudaStream_t stream,
                            bool dry_run)
{
  const int tiles    = ceildiv(rows, kC256TileRows);
  const int cells    = key_count * 256;
  const size_t bytes = static_cast<size_t>(tiles) * cells * sizeof(float);
  if (bytes > (size_t{32} << 20)) { return false; }
  std::optional<rrbk_scratch_buffer> storage;
  try {
    storage.emplace(bytes, stream, true);
  } catch (rmm::bad_alloc const&) {
    raft::launch_kernel({stream, 0, dry_run},
                        dim3(8, key_count),
                        dim3(32, 8),
                        rrbk_c256_direct_fold<KeyIt>,
                        matrix,
                        labels,
                        weights,
                        rows,
                        sums);
  }
  if (storage.has_value()) {
    auto* partials = static_cast<float*>(storage->data());
    raft::launch_kernel({stream, 0, dry_run},
                        dim3(tiles),
                        dim3(256),
                        rrbk_c256_tile_masks<KeyIt>,
                        matrix,
                        labels,
                        weights,
                        rows,
                        key_count,
                        partials);
    raft::launch_kernel({stream, 0, dry_run},
                        dim3(cells / 32),
                        dim3(32, 8),
                        rrbk_c256_tile_finish<8>,
                        static_cast<const float*>(partials),
                        tiles,
                        cells,
                        sums);
  }
  raft::launch_kernel({stream, 0, dry_run},
                      dim3(key_count),
                      dim3(256),
                      rrbk_key_panel_replay<256, true, KeyIt>,
                      matrix,
                      labels,
                      weights,
                      rows,
                      sums);
  return true;
}

template <typename DataIt, typename KeyIt, typename Weight, typename Sum>
bool rrbk_try_key_panel(DataIt matrix,
                        int64_t stride,
                        KeyIt keys,
                        const Weight* weights,
                        int64_t rows,
                        int64_t columns,
                        int64_t key_count,
                        Sum* sums,
                        cudaStream_t stream,
                        bool dry_run,
                        bool reset_sums)
{
  if constexpr (std::is_same_v<Sum, float> && std::is_same_v<Weight, float> &&
                (std::is_same_v<DataIt, const float*> || std::is_same_v<DataIt, float*>)) {
    if (!reset_sums || stride != columns || rows < 262'144 || rows > 2'097'152 ||
        !raft::is_aligned(matrix, 16)) {
      return false;
    }
    const int count = static_cast<int>(key_count);
    const int nrows = static_cast<int>(rows);
    if (columns == 256 && 8 <= key_count && key_count <= 12 && weights != nullptr) {
      if (rrbk_c256_reduce_masks(matrix, keys, weights, nrows, count, sums, stream, dry_run)) {
        return true;
      }
    }
    if (columns == 100 && key_count == 128) {
      using shape = rrbk_key_panel_shape<100, 32, 4, 128>;
      if (weights != nullptr) {
        rrbk_key_panel_reduce<shape, true>(
          matrix, keys, weights, nrows, count, sums, stream, dry_run);
      } else {
        rrbk_key_panel_reduce<shape, false>(
          matrix, keys, weights, nrows, count, sums, stream, dry_run);
      }
      return true;
    }
    if (columns == 128 && key_count == 100 && weights == nullptr) {
      using shape = rrbk_key_panel_shape<128, 20, 5, 100>;
      rrbk_key_panel_reduce<shape, false>(matrix, keys, weights, nrows, count, sums, stream, dry_run);
      return true;
    }
    if (columns == 128 && weights != nullptr && 63 <= key_count && key_count <= 101) {
      auto launch = [&]<int Panels, int FixedKeys = 0>() {
        using shape = rrbk_key_panel_shape<128, 20, Panels, FixedKeys>;
        rrbk_key_panel_reduce<shape, true>(
          matrix, keys, weights, nrows, count, sums, stream, dry_run);
      };
      if (count == 100) {
        rrbk_c128_checked_access(matrix, keys, weights, nrows, sums, stream, dry_run);
      } else {
        switch (ceildiv(count, 20)) {
          case 4: launch.template operator()<4>(); break;
          case 5: launch.template operator()<5>(); break;
          default: launch.template operator()<6>();
        }
      }
      return true;
    }
  }
  return false;
}

template <typename DataIt, typename KeyIt, typename Weight, typename Sum, typename Index>
void rrbk_priv_whole_rows(DataIt data,
                          Index stride,
                          KeyIt keys,
                          const Weight* weights,
                          Index rows,
                          Index columns,
                          Index key_count,
                          Sum* sums,
                          cudaStream_t stream,
                          bool dry_run,
                          bool reset_sums)
{
  const size_t copy_bytes = sizeof(Sum) * key_count * columns;
  const auto copies = static_cast<int>(
    std::min<size_t>(kPrivMaxThreads / columns, kPrivSmemBytes / copy_bytes));
  const auto threads = static_cast<unsigned>(copies * columns);
  // Fixed bounds provide enough independent loads while keeping partials small.
  // The arithmetic tree must be identical on GPUs with different SM counts.
  const Index default_max_parts = threads >= 256 ? 304 : 608;
  // Target about 1 MiB after folding eight private partials into each cohort.
  const Index max_parts = std::min<Index>(default_max_parts, (size_t{8} << 20) / copy_bytes);
  const Index rows_per_part = std::max<Index>(ceildiv(rows, max_parts), copies * 8);
  const Index parts = ceildiv(rows, rows_per_part);
  const Index outputs = key_count * columns;
  const auto smem          = copy_bytes * copies;
  constexpr size_t kCohortScratchThreshold = size_t{1} << 20;
  const auto cohorts = ceildiv<Index>(parts, kPrivCohortSize);
  const bool use_cohorts = static_cast<size_t>(parts) * copy_bytes > kCohortScratchThreshold;
  const auto present = rrbk_key_presence(keys, rows, key_count, stream, dry_run, reset_sums);
  auto launch = [&]<int DenseColumns>() {
    auto launch_blocks = [&](auto kernel, Index grid_parts, Sum* partials,
                             std::initializer_list<cudaLaunchAttribute> attrs = {}) {
      raft::launch_kernel({stream, smem, dry_run, attrs},
                          dim3(static_cast<unsigned>(grid_parts)),
                          dim3(threads),
                          kernel,
                          data, stride, weights, keys, rows, columns, key_count,
                          static_cast<int>(columns), rows_per_part, parts, partials);
    };
    if (!use_cohorts) {
      const auto finish = reset_sums ? rrbk_fold_private_transposed<Sum, Index, false>
                                     : rrbk_fold_private_transposed<Sum, Index, true>;
      rmm::device_uvector<Sum> partials(static_cast<size_t>(parts) * outputs, stream);
      launch_blocks(rrbk_priv_kernel<8, DataIt, KeyIt, Weight, Sum, Index, true, DenseColumns>,
                    parts, partials.data());
      raft::launch_kernel({stream, 0, dry_run},
                          dim3(static_cast<unsigned>(ceildiv(outputs, Index{4}))), dim3(128),
                          finish,
                          static_cast<const Sum*>(partials.data()), parts, outputs, sums, present.data(), columns);
      return;
    }

    constexpr auto cluster_kernel = rrbk_priv_kernel<8, DataIt, KeyIt, Weight, Sum, Index,
      true, DenseColumns, rrbk_priv_output::per_cohort>;
    cudaLaunchAttribute cluster_dim{};
    cluster_dim.id               = cudaLaunchAttributeClusterDimension;
    cluster_dim.val.clusterDim.x = kPrivCohortSize;
    cluster_dim.val.clusterDim.y = 1;
    cluster_dim.val.clusterDim.z = 1;
    cudaLaunchConfig_t config{};
    config.gridDim          = dim3(static_cast<unsigned>(cohorts * kPrivCohortSize));
    config.blockDim         = dim3(threads);
    config.dynamicSmemBytes = smem;
    config.stream           = stream;
    config.attrs            = &cluster_dim;
    config.numAttrs         = 1;
    const bool clustered = rrbk_can_launch_priv_cluster(cluster_kernel, config);
    const auto stored    = clustered ? cohorts : parts;
    rmm::device_uvector<Sum> partials(static_cast<size_t>(stored) * outputs, stream);
    if (clustered) {
      launch_blocks(cluster_kernel, cohorts * kPrivCohortSize, partials.data(), {cluster_dim});
    } else {
      launch_blocks(rrbk_priv_kernel<8, DataIt, KeyIt, Weight, Sum, Index, true,
                     DenseColumns, rrbk_priv_output::per_block_for_cohort>, parts, partials.data());
    }
    auto choose_fold = [&]<bool PreserveEmpty>() {
      return clustered ? rrbk_ordered_partials_kernel<Sum, Index, false, PreserveEmpty>
                       : rrbk_ordered_partials_kernel<Sum, Index, true, PreserveEmpty>;
    };
    const auto fold_kernel = reset_sums ? choose_fold.template operator()<false>()
                                        : choose_fold.template operator()<true>();
    raft::launch_kernel({stream, 0, dry_run},
                        dim3(static_cast<unsigned>(ceildiv(outputs, Index{32}))), dim3(32, 8),
                        fold_kernel, static_cast<const Sum*>(partials.data()), stored, outputs, sums, present.data(), columns);
  };
  if constexpr (sizeof(Index) == 4) {
    switch (stride == columns ? columns : 0) {
      case 1: launch.template operator()<1>(); break;
      case 2: launch.template operator()<2>(); break;
      case 4: launch.template operator()<4>(); break;
      case 8: launch.template operator()<8>(); break;
      case 16: launch.template operator()<16>(); break;
      case 32: launch.template operator()<32>(); break;
      case 64: launch.template operator()<64>(); break;
      case 100: launch.template operator()<100>(); break;
      case 128: launch.template operator()<128>(); break;
      default: launch.template operator()<0>();
    }
  } else {
    launch.template operator()<0>();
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
    if (pl.n_copies * pl.tile_cols < min_threads && pl.tile_cols > WarpSize) {
      pl.tile_cols = WarpSize;
      pl.n_copies  = copies_for(pl.tile_cols);
    }
  }
  // Few threads per block starve the loads; the sorted paths are faster there.
  pl.ok = pl.n_copies >= 2 && pl.n_copies * pl.tile_cols >= min_threads &&
          ceildiv<IdxT>(ncols, pl.tile_cols) <= IdxT{MAX_BLOCKS};
  // Partial traffic (n_parts * nkeys * ncols) stays below ~1/16 of the input.
  pl.n_parts       = std::clamp<int64_t>(nrows / (16 * nkeys), 1, kPrivMaxParts);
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
  rmm::device_uvector<SumsT> partials(static_cast<std::size_t>(pl.n_parts) * n_out, st);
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
                      static_cast<IdxT>(pl.n_parts),
                      partials.data());
  const auto present = rrbk_key_presence(d_keys, nrows, nkeys, st, dry_run, reset_sums);
  const auto finish = reset_sums ? rrbk_ordered_partials_kernel<SumsT, IdxT, false, false>
                                 : rrbk_ordered_partials_kernel<SumsT, IdxT, false, true>;
  raft::launch_kernel({st, 0, dry_run},
                      dim3(static_cast<uint32_t>(ceildiv<IdxT>(n_out, 32))),
                      dim3(32, 8),
                      finish,
                      static_cast<const SumsT*>(partials.data()),
                      static_cast<IdxT>(pl.n_parts),
                      n_out,
                      d_sums, present.data(), ncols);
}

// ---------------------------------------------------------------- exact integer bins (float)

constexpr int kBinsBlock       = 256;
constexpr int64_t kBinsMaxGrid = 8192;
/** Upper bound on the integer accumulator, in bytes, for the exact-bin path. */
constexpr int64_t kBinsMaxBytes = int64_t{16} << 20;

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
                                                               IdxT nkeys,
                                                               IdxT ncols,
                                                               int lc_log2,
                                                               IdxT key_stride,
                                                               IdxT bin_stride,
                                                               rrbk_bins_plan pl,
                                                               unsigned long long* acc,
                                                               unsigned* nonfinite)
{
  const int lc      = 1 << lc_log2;
  const IdxT groups = static_cast<IdxT>(gridDim.x) * (blockDim.x >> lc_log2);
  const IdxT g0 =
    static_cast<IdxT>(blockIdx.x) * (blockDim.x >> lc_log2) + (threadIdx.x >> lc_log2);
  const int c0 = threadIdx.x & (lc - 1);
  for (IdxT i = g0; i < nrows; i += groups) {
    const auto label = static_cast<uint64_t>(d_keys[i]);
    if (label >= static_cast<uint64_t>(nkeys)) { continue; }
    const IdxT key           = static_cast<IdxT>(label);
    const float w            = rrbk_weight<float>(d_weights, i);
    unsigned long long* base = acc + key * key_stride;
    for (IdxT c = c0; c < ncols; c += lc) {
      const float x     = __fmul_rn(static_cast<float>(d_A[i * lda + c]), w);
      const IdxT output = key * ncols + c;
      rrbk_add_bin(x, base + c, bin_stride, nonfinite, output, pl);
    }
  }
}

/** Each aligned row supplies four columns and shares one key and weight across them. */
template <typename KeysIteratorT, typename WeightT, typename IdxT>
RAFT_KERNEL __launch_bounds__(kBinsBlock) rrbk_bins_add_four_kernel(const float* input,
                                                                    IdxT lda,
                                                                    KeysIteratorT keys,
                                                                    const WeightT* weights,
                                                                    IdxT nrows,
                                                                    IdxT nkeys,
                                                                    IdxT key_stride,
                                                                    IdxT bin_stride,
                                                                    rrbk_bins_plan pl,
                                                                    unsigned long long* acc,
                                                                    unsigned* flags)
{
  const IdxT step = static_cast<IdxT>(gridDim.x) * blockDim.x;
  for (IdxT i = static_cast<IdxT>(blockIdx.x) * blockDim.x + threadIdx.x; i < nrows; i += step) {
    const auto label = static_cast<uint64_t>(keys[i]);
    if (label >= static_cast<uint64_t>(nkeys)) { continue; }
    const IdxT key       = static_cast<IdxT>(label);
    const auto row       = *reinterpret_cast<const float4*>(input + i * lda);
    const float values[] = {row.x, row.y, row.z, row.w};
    const float weight   = rrbk_weight<float>(weights, i);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      rrbk_add_bin(__fmul_rn(values[c], weight),
                   acc + key * key_stride + c,
                   bin_stride,
                   flags,
                   key * 4 + c,
                   pl);
    }
  }
}

/** Normalizes each output's bins with carries and converts the integer sum to float once. */
template <typename IdxT, bool PreserveEmpty>
RAFT_KERNEL rrbk_bins_finish_kernel(const unsigned long long* acc,
                                    const unsigned* nonfinite,
                                    IdxT nkeys,
                                    IdxT ncols,
                                    IdxT key_stride,
                                    IdxT bin_stride,
                                    rrbk_bins_plan pl,
                                    float* d_sums,
                                    const unsigned* present)
{
  constexpr int kMaxBins = 16;
  const IdxT i           = static_cast<IdxT>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nkeys * ncols) { return; }
  const IdxT key = i / ncols;
  if constexpr (PreserveEmpty) {
    if (!rrbk_is_key_present(present, key)) { return; }
  }
  const unsigned long long* p = acc + key * key_stride + (i - key * ncols);
  auto high                   = static_cast<long long>(p[(pl.nbins - 1) * bin_stride]);
  const float previous        = d_sums[i];
  unsigned flags;
  if (rrbk_pack_nonfinite(pl)) {
    flags = static_cast<unsigned>(high) & 7u;
    high >>= 3;
  } else {
    flags = nonfinite[i];
  }
  if (flags != 0) {
    if (!isfinite(previous)) { flags |= rrbk_nonfinite_flags(__float_as_uint(previous)); }
    d_sums[i] = __uint_as_float(flags == kBinsPosInf   ? 0x7f800000u
                                : flags == kBinsNegInf ? 0xff800000u
                                                       : 0x7fc00000u);
    return;
  }
  if (!isfinite(previous)) { return; }
  const auto mask = (1ull << pl.bw) - 1;
  long long carry = 0;
  unsigned long long bins[kMaxBins];
  int first = pl.nbins;
  for (int b = 0; b < pl.nbins; ++b) {
    const long long t =
      (b == pl.nbins - 1 ? high : static_cast<long long>(p[b * bin_stride])) + carry;
    carry   = t >> pl.bw;
    bins[b] = static_cast<unsigned long long>(t) & mask;
    if (bins[b] != 0 && first == pl.nbins) { first = b; }
  }
  d_sums[i] = previous + rrbk_round_bins(bins, first, carry, pl);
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
               bool reset_sums)
{
  const auto pl         = rrbk_make_bins_plan(nrows);
  const IdxT n_acc      = nkeys * pl.nbins * ncols;
  const auto flag_bytes = rrbk_pack_nonfinite(pl) ? 0 : sizeof(unsigned) * nkeys * ncols;
  const auto bytes      = sizeof(unsigned long long) * n_acc + flag_bytes;
  rrbk_scratch_buffer scratch(bytes, st, !dry_run && ncols == 16 && nkeys >= 512);
  auto* acc       = static_cast<unsigned long long*>(scratch.data());
  auto* nonfinite = flag_bytes == 0 ? nullptr : reinterpret_cast<unsigned*>(acc + n_acc);
  if (!dry_run) { RAFT_CUDA_TRY(cudaMemsetAsync(scratch.data(), 0, bytes, st)); }
  int lc_log2 = 0;
  while ((IdxT{1} << lc_log2) < std::min<IdxT>(ncols, 32)) {
    ++lc_log2;
  }
  // Storing the four-column accumulator by exponent places the commonly updated bins together.
  const bool by_bin     = ncols == 4;
  const IdxT key_stride = by_bin ? ncols : pl.nbins * ncols;
  const IdxT bin_stride = by_bin ? nkeys * ncols : ncols;
  bool vectorized       = false;
  if constexpr (std::is_same_v<DataIteratorT, const float*> ||
                std::is_same_v<DataIteratorT, float*>) {
    vectorized = ncols == 4 && lda % 4 == 0 && raft::is_aligned(d_A, 16);
    if (vectorized) {
      const auto blocks =
        static_cast<uint32_t>(std::min<IdxT>(ceildiv<IdxT>(nrows, kBinsBlock), kBinsMaxGrid));
      raft::launch_kernel({st, 0, dry_run},
                          dim3(blocks),
                          dim3(kBinsBlock),
                          rrbk_bins_add_four_kernel<KeysIteratorT, WeightT, IdxT>,
                          static_cast<const float*>(d_A),
                          lda,
                          d_keys,
                          d_weights,
                          nrows,
                          nkeys,
                          key_stride,
                          bin_stride,
                          pl,
                          acc,
                          nonfinite);
    }
  }
  if (!vectorized) {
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
                        nkeys,
                        ncols,
                        lc_log2,
                        key_stride,
                        bin_stride,
                        pl,
                        acc,
                        nonfinite);
  }
  const auto present = rrbk_key_presence(d_keys, nrows, nkeys, st, dry_run, reset_sums);
  const auto finish = reset_sums ? rrbk_bins_finish_kernel<IdxT, false>
                                 : rrbk_bins_finish_kernel<IdxT, true>;
  raft::launch_kernel({st, 0, dry_run},
                      dim3(static_cast<uint32_t>(ceildiv<IdxT>(nkeys * ncols, 256))),
                      dim3(256),
                      finish,
                      static_cast<const unsigned long long*>(acc),
                      static_cast<const unsigned*>(nonfinite),
                      nkeys,
                      ncols,
                      key_stride,
                      bin_stride,
                      pl,
                      d_sums, present.data());
}

constexpr int kCompactBandsize = 64;

DI void rrbk_compact_mark_seen(unsigned* seen, unsigned key)
{
  const unsigned bit = 1u << (key & 31);
  cuda::atomic_ref<unsigned, cuda::thread_scope_device> present(seen[key >> 5]);
  if ((present.load(cuda::memory_order_relaxed) & bit) == 0) {
    present.fetch_or(bit, cuda::memory_order_relaxed);
  }
}

template <int Cols, typename DataIt, typename KeyIt, typename Weight, typename I>
RAFT_KERNEL rrbk_compact_add_kernel(DataIt data,
                                    I stride,
                                    KeyIt keys,
                                    const Weight* weights,
                                    I rows,
                                    unsigned outputs,
                                    int low_exponent,
                                    unsigned replicas,
                                    unsigned capacity,
                                    unsigned long long* hot,
                                    unsigned* heads,
                                    unsigned* seen,
                                    unsigned* total,
                                    rrbk_compact_node* cold)
{
  const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned step = gridDim.x * blockDim.x;
  const unsigned replica = (thread / 32u) & (replicas - 1u);
  for (unsigned index = thread; index < rows * Cols; index += step) {
    const I row = index / Cols;
    const unsigned col = index % Cols;
    const auto label = static_cast<uint64_t>(keys[row]);
    if (label >= outputs / Cols) { continue; }
    const auto key = static_cast<unsigned>(label);
    if (seen != nullptr && col == 0) { rrbk_compact_mark_seen(seen, key); }
    const unsigned output = key * Cols + col;
    const float x = __fmul_rn(static_cast<float>(data[row * stride + col]),
                              rrbk_weight<float>(weights, row));
    const unsigned bits = __float_as_uint(x);
    const unsigned abs_bits = bits & 0x7fffffffu;
    if (abs_bits == 0) { continue; }
    const int exponent = static_cast<int>(abs_bits >> 23);
    if (exponent >= low_exponent && exponent <= 127) {
      const auto mag = static_cast<unsigned long long>((bits & 0x7fffffu) | 0x800000u)
                       << (exponent - low_exponent);
      atomicAdd(hot + replica * outputs + output, (bits >> 31) ? 0ull - mag : mag);
    } else {
      rrbk_compact_push(bits, heads + output, total, cold, capacity);
    }
  }
}

// Issue two independent coalesced loads before consuming either product. The
// first grid covers half the input and the second half may end in a partial warp.
template <unsigned Columns, bool Weighted, typename KeyIt>
RAFT_KERNEL rrbk_compact_add_paired(const float* data,
                                    KeyIt keys,
                                    const float* weights,
                                    unsigned rows,
                                    unsigned outputs,
                                    unsigned replicas,
                                    unsigned capacity,
                                    unsigned long long* hot,
                                    unsigned* heads,
                                    unsigned* total,
                                    rrbk_compact_node* cold)
{
  constexpr unsigned kLowExponent = 109;
  const unsigned index            = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned step             = gridDim.x * blockDim.x;
  const unsigned column           = index % Columns;
  hot += ((threadIdx.x / 32u) & (replicas - 1u)) * outputs;
  const unsigned key_count = outputs / Columns;
  const unsigned row0      = index / Columns;
  const unsigned row1      = (index + step) / Columns;
  const auto key0          = static_cast<uint64_t>(keys[row0]);
  const auto key1          = row1 < rows ? static_cast<uint64_t>(keys[row1]) : uint64_t{key_count};
  const bool valid0        = key0 < key_count;
  const bool valid1        = key1 < key_count;
  const float x0           = valid0 ? data[index] : 0.0f;
  const float x1           = valid1 ? data[index + step] : 0.0f;
  const float w0           = Weighted && valid0 ? weights[row0] : 1.0f;
  const float w1           = Weighted && valid1 ? weights[row1] : 1.0f;
  const unsigned bits0     = __float_as_uint(Weighted ? __fmul_rn(x0, w0) : x0);
  const unsigned bits1     = __float_as_uint(Weighted ? __fmul_rn(x1, w1) : x1);
  const unsigned exp0      = (bits0 >> 23) & 255u;
  const unsigned exp1      = (bits1 >> 23) & 255u;
  const bool hot0          = exp0 - kLowExponent <= 127u - kLowExponent;
  const bool hot1          = exp1 - kLowExponent <= 127u - kLowExponent;
  const unsigned out0      = static_cast<unsigned>(key0) * Columns + column;
  const unsigned out1      = static_cast<unsigned>(key1) * Columns + column;
  auto push_hot            = [hot](unsigned bits, unsigned exponent, unsigned output) {
    const auto magnitude = static_cast<unsigned long long>((bits & 0x7fffffu) | 0x800000u)
                           << (exponent - kLowExponent);
    atomicAdd(hot + output, (bits >> 31) != 0 ? 0ull - magnitude : magnitude);
  };
  if (hot0) { push_hot(bits0, exp0, out0); }
  if (hot1) { push_hot(bits1, exp1, out1); }
  if (!hot0 && (bits0 & 0x7fffffffu) != 0) {
    rrbk_compact_push(bits0, heads + out0, total, cold, capacity);
  }
  if (!hot1 && (bits1 & 0x7fffffffu) != 0) {
    rrbk_compact_push(bits1, heads + out1, total, cold, capacity);
  }
}

template <int Cols>
RAFT_KERNEL rrbk_compact_finish_kernel(const unsigned long long* hot,
                                       const unsigned* heads,
                                       const unsigned* seen,
                                       const rrbk_compact_node* cold,
                                       unsigned outputs,
                                       unsigned replicas,
                                       int low_exponent,
                                       rrbk_bins_plan plan,
                                       float* sums)
{
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= outputs || (heads[i] & kCompactOverflow)) { return; }
  const unsigned key = i / Cols;
  if (seen != nullptr && (seen[key >> 5] & (1u << (key & 31))) == 0) { return; }
  unsigned long long total = 0;
  for (unsigned r = 0; r < replicas; ++r) {
    total += hot[r * outputs + i];
  }
  rrbk_compact_finish_cell(i, total, heads[i], cold, low_exponent, plan, sums, sums[i]);
}

struct rrbk_compact_scratch_plan {
  unsigned replicas, hot_count, seen_words, metadata, capacity;
  std::size_t bytes() const { return metadata + capacity * sizeof(rrbk_compact_node); }
};

inline rrbk_compact_scratch_plan rrbk_plan_compact_scratch(unsigned outputs, unsigned keys_count)
{
  constexpr unsigned scratch_cap = (1u << 20) - 256u;
  constexpr unsigned hot_budget = 640u << 10;
  unsigned replicas = 1;
  while (replicas < 8 && 2 * replicas * outputs * sizeof(unsigned long long) <= hot_budget) {
    replicas *= 2;
  }
  const unsigned hot_count = replicas * outputs;
  const unsigned seen_words = ceildiv(keys_count, 32u);
  const unsigned metadata = hot_count * sizeof(unsigned long long) +
                            (outputs + seen_words + 1) * sizeof(unsigned);
  const unsigned capacity = std::min<unsigned>(
    kCompactIndexMask, (scratch_cap - metadata) / sizeof(rrbk_compact_node));
  return {replicas, hot_count, seen_words, metadata, capacity};
}

template <int Cols,
          bool FuseReset = false,
          typename DataIt,
          typename KeyIt,
          typename Weight,
          typename I,
          typename Workspace = rrbk_no_caller_workspace>
void rrbk_compact_launch(DataIt data,
                         I stride,
                         KeyIt keys,
                         const Weight* weights,
                         I rows,
                         I keys_count,
                         float* sums,
                         cudaStream_t stream,
                         bool dry_run,
                         bool reset_sums,
                         Workspace workspace = {})
{
  const unsigned outputs = keys_count * Cols;
  const auto plan = rrbk_make_bins_plan(rows);
  int row_bits = 0;
  for (auto remaining = static_cast<unsigned>(rows - 1); remaining != 0; remaining >>= 1) {
    ++row_bits;
  }
  // A normal FP32 product has 24 mantissa bits. With at most 2^row_bits
  // rows and this exponent span, sum(abs(hot terms)) is below 2^62.
  const int low_exponent = 127 - (62 - row_bits - 24);
  const auto [replicas, hot_count, seen_words, metadata, capacity] =
    rrbk_plan_compact_scratch(outputs, static_cast<unsigned>(keys_count));
  const auto bytes = metadata + capacity * sizeof(rrbk_compact_node);
  rrbk_with_temporary_storage(bytes, stream, dry_run, workspace, [&](void* memory) {
    auto* hot = static_cast<unsigned long long*>(memory);
    auto* heads = reinterpret_cast<unsigned*>(hot + hot_count);
    auto* seen = heads + outputs;
    auto* total = seen + seen_words;
    if (reset_sums) { seen = nullptr; }
    auto* cold = reinterpret_cast<rrbk_compact_node*>(total + 1);
    RAFT_CUDA_TRY(cudaMemsetAsync(memory, 0, metadata, stream));

    constexpr unsigned block = 256;
    const auto grid = std::min<unsigned>(ceildiv(static_cast<unsigned>(rows) * Cols, block), 8192);
    bool paired     = false;
    if constexpr (FuseReset && std::is_same_v<Weight, float> &&
                  (std::is_same_v<DataIt, const float*> || std::is_same_v<DataIt, float*>)) {
      paired = stride == Cols && low_exponent == 109;
      if (paired) {
        const auto pairs  = ceildiv(static_cast<unsigned>(rows) * Cols, 2u * block);
        const auto launch = [&]<bool Weighted>() {
          raft::launch_kernel({stream, 0, false},
                              dim3(pairs),
                              dim3(block),
                              rrbk_compact_add_paired<Cols, Weighted, KeyIt>,
                              static_cast<const float*>(data),
                              keys,
                              weights,
                              static_cast<unsigned>(rows),
                              outputs,
                              replicas,
                              capacity,
                              hot,
                              heads,
                              total,
                              cold);
        };
        if (weights != nullptr) {
          launch.template operator()<true>();
        } else {
          launch.template operator()<false>();
        }
      }
    }
    if (!paired) {
      raft::launch_kernel({stream, 0, false},
                          dim3(grid),
                          dim3(block),
                          rrbk_compact_add_kernel<Cols, DataIt, KeyIt, Weight, I>,
                          data,
                          stride,
                          keys,
                          weights,
                          rows,
                          outputs,
                          low_exponent,
                          replicas,
                          capacity,
                          hot,
                          heads,
                          seen,
                          total,
                          cold);
    }
    if constexpr (FuseReset) {
      constexpr unsigned band = 16;
      const auto key_count    = static_cast<unsigned>(keys_count);
      const size_t shared     = 2 * Cols * band * plan.nbins * sizeof(unsigned long long);
      const rrbk_compact_reset_data reset_data{hot, cold, replicas, low_exponent};
      raft::launch_kernel(
        {stream, shared, false},
        dim3(ceildiv(key_count, band)),
        dim3(block),
        rrbk_compact_overflow_kernel<Cols, DataIt, KeyIt, Weight, I, band, rrbk_compact_reset_data>,
        data,
        stride,
        keys,
        weights,
        rows,
        key_count,
        static_cast<const unsigned*>(heads),
        plan,
        sums,
        reset_data);
    } else {
      raft::launch_kernel({stream, 0, false},
                          dim3(ceildiv(outputs, block)),
                          dim3(block),
                          rrbk_compact_finish_kernel<Cols>,
                          static_cast<const unsigned long long*>(hot),
                          static_cast<const unsigned*>(heads),
                          static_cast<const unsigned*>(seen),
                          static_cast<const rrbk_compact_node*>(cold),
                          outputs,
                          replicas,
                          low_exponent,
                          plan,
                          sums);
      const auto key_count = static_cast<unsigned>(keys_count);
      const size_t shared  = 2 * Cols * kCompactBandsize * plan.nbins * sizeof(unsigned long long);
      raft::launch_kernel({stream, shared, false},
                          dim3(ceildiv(key_count, static_cast<unsigned>(kCompactBandsize))),
                          dim3(block),
                          rrbk_compact_overflow_kernel<Cols, DataIt, KeyIt, Weight, I>,
                          data,
                          stride,
                          keys,
                          weights,
                          rows,
                          key_count,
                          static_cast<const unsigned*>(heads),
                          plan,
                          sums,
                          nullptr);
    }
  });
}

template <typename DataIt, typename KeyIt, typename Weight, typename I,
          typename Workspace = rrbk_no_caller_workspace>
bool rrbk_try_compact(DataIt data,
                      I stride,
                      KeyIt keys,
                      const Weight* weights,
                      I rows,
                      I cols,
                      I key_count,
                      float* sums,
                      cudaStream_t stream,
                      bool dry_run, bool reset_sums, Workspace workspace = {})
{
  if (rows < 2 || rows > (I{1} << 24) || key_count < 1 || key_count > 10000 ||
      (cols != 1 && cols != 4)) {
    return false;
  }
  if constexpr (std::is_same_v<Workspace, raft::device_span<std::byte>>) {
    if (cols == 1 && reset_sums) {
      rrbk_compact_launch<1>(data, stride, keys, weights, rows, key_count, sums, stream,
                             dry_run, reset_sums, workspace);
      return true;
    }
  }
  if (cols == 1) {
    rrbk_compact_launch<1>(data, stride, keys, weights, rows, key_count, sums, stream,
                                      dry_run, reset_sums);
  } else {
    rrbk_compact_launch<4>(data, stride, keys, weights, rows, key_count, sums, stream,
                                      dry_run, reset_sums);
  }
  return true;
}

// ---------------------------------------------------------------- stable sort, per-key reduce

constexpr int64_t kSegChunkRows = 256;
constexpr int kSegAhead         = 4;
constexpr int kSegBlock         = 256;
/** The per-key path is used below this many rows per key. */
constexpr int64_t kSegMaxRowsPerKey = 56;
constexpr int64_t kSegMaxCols       = 128;
constexpr int64_t kSegMaxKeys       = 100000;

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

template <typename KeysIteratorT, typename IdxT, typename SortedKey = uint32_t>
RAFT_KERNEL rrbk_sort_input_kernel(
  KeysIteratorT d_keys, IdxT nrows, IdxT nkeys, SortedKey* keys, uint32_t* row_ids)
{
  const IdxT i = static_cast<IdxT>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < nrows) {
    // Every out-of-range label sorts after the valid rows, including labels
    // whose low 32 bits coincide with a valid key.
    const auto label = static_cast<uint64_t>(d_keys[i]);
    keys[i]          = static_cast<SortedKey>(label < static_cast<uint64_t>(nkeys) ? label : nkeys);
    row_ids[i] = static_cast<uint32_t>(i);
  }
}

/** Dense segment offsets of the sorted keys: offsets[k] is the first row with key >= k. */
template <typename IdxT>
RAFT_KERNEL rrbk_boundaries_kernel(const uint32_t* keys, IdxT nrows, IdxT nkeys, IdxT* offsets)
{
  const IdxT r = static_cast<IdxT>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= nrows) { return; }
  const IdxT key  = keys[r];
  const IdxT prev = r == 0 ? IdxT{-1} : static_cast<IdxT>(keys[r - 1]);
  for (IdxT k = prev + 1; k <= key; ++k) {
    offsets[k] = r;
  }
  if (r == nrows - 1) {
    for (IdxT k = key + 1; k <= nkeys; ++k) {
      offsets[k] = nrows;
    }
  }
}

/** Number of 256-row chunks of each key longer than one chunk (0 otherwise). */
template <typename IdxT>
RAFT_KERNEL rrbk_chunk_counts_kernel(const IdxT* offsets, IdxT nkeys, IdxT* counts)
{
  const IdxT k = static_cast<IdxT>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k > nkeys) { return; }
  const IdxT len = k < nkeys ? offsets[k + 1] - offsets[k] : 0;
  counts[k]      = len > kSegChunkRows ? ceildiv<IdxT>(len, kSegChunkRows) : 0;
}

template <int V>
struct rrbk_vec;
template <>
struct rrbk_vec<1> {
  using type = float;
};
template <>
struct rrbk_vec<4> {
  using type = float4;
};

/**
 * Sums sorted rows [begin, end) for S-lane column vectors cv = lane + j * S, strictly in sorted row
 * order. Row group g of G takes rows begin + g, begin + g + G, ...
 */
template <int V, int NV, int S, typename WeightT, typename IdxT>
DI void rrbk_seg_sum(const float* A,
                     IdxT lda,
                     const WeightT* w,
                     const uint32_t* rows,
                     IdxT begin,
                     IdxT end,
                     int nvec,
                     int lane,
                     float (&acc)[NV][V],
                     int g = 0,
                     int G = 1)
{
  using T = typename rrbk_vec<V>::type;
#pragma unroll
  for (int j = 0; j < NV; ++j) {
#pragma unroll
    for (int i = 0; i < V; ++i) {
      acc[j][i] = 0.0f;
    }
  }
  auto add = [&](float (&dst)[V], T a, float wr) {
    const float* p = reinterpret_cast<const float*>(&a);
#pragma unroll
    for (int i = 0; i < V; ++i) {
      dst[i] = __fmaf_rn(p[i], wr, dst[i]);
    }
  };
  IdxT p = begin + g;
  for (; p + (kSegAhead - 1) * G < end; p += kSegAhead * G) {
    uint32_t r[kSegAhead];
    float wr[kSegAhead];
    T a[kSegAhead][NV];
#pragma unroll
    for (int u = 0; u < kSegAhead; ++u) {
      r[u] = rows[p + u * G];
    }
#pragma unroll
    for (int u = 0; u < kSegAhead; ++u) {
      wr[u]        = rrbk_weight<float>(w, static_cast<IdxT>(r[u]));
      const T* row = reinterpret_cast<const T*>(A + static_cast<IdxT>(r[u]) * lda);
#pragma unroll
      for (int j = 0; j < NV; ++j) {
        if (lane + j * S < nvec) { a[u][j] = row[lane + j * S]; }
      }
    }
#pragma unroll
    for (int u = 0; u < kSegAhead; ++u) {
#pragma unroll
      for (int j = 0; j < NV; ++j) {
        if (lane + j * S < nvec) { add(acc[j], a[u][j], wr[u]); }
      }
    }
  }
  for (; p < end; p += G) {
    const uint32_t r = rows[p];
    const float wr   = rrbk_weight<float>(w, static_cast<IdxT>(r));
    const T* row     = reinterpret_cast<const T*>(A + static_cast<IdxT>(r) * lda);
#pragma unroll
    for (int j = 0; j < NV; ++j) {
      if (lane + j * S < nvec) { add(acc[j], row[lane + j * S], wr); }
    }
  }
}

/** One warp per 256-row chunk of a long key; row groups are added by a fixed shuffle tree. */
template <int V, int NV, int S, typename WeightT, typename IdxT>
RAFT_KERNEL rrbk_seg_partials_kernel(const float* A,
                                     IdxT lda,
                                     const WeightT* w,
                                     const uint32_t* rows,
                                     const IdxT* offsets,
                                     const IdxT* chunk_offsets,
                                     IdxT ncols,
                                     IdxT nkeys,
                                     float* partials)
{
  constexpr int G = WarpSize / S;
  const IdxT part = (static_cast<IdxT>(blockIdx.x) * blockDim.x + threadIdx.x) / WarpSize;
  const int lane  = threadIdx.x % S;
  const int g     = (threadIdx.x % WarpSize) / S;
  if (part >= chunk_offsets[nkeys]) { return; }
  IdxT lo = 0, hi = nkeys;
  while (lo < hi) {
    const IdxT mid = lo + (hi - lo) / 2;
    if (chunk_offsets[mid + 1] <= part) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const IdxT begin = offsets[lo] + (part - chunk_offsets[lo]) * kSegChunkRows;
  const IdxT end   = std::min<IdxT>(begin + kSegChunkRows, offsets[lo + 1]);
  const int nvec   = static_cast<int>(ncols / V);
  float acc[NV][V];
  rrbk_seg_sum<V, NV, S>(A, lda, w, rows, begin, end, nvec, lane, acc, g, G);
#pragma unroll
  for (int off = G / 2; off >= 1; off /= 2) {
#pragma unroll
    for (int j = 0; j < NV; ++j) {
#pragma unroll
      for (int i = 0; i < V; ++i) {
        acc[j][i] = __fadd_rn(acc[j][i], __shfl_down_sync(0xffffffffu, acc[j][i], off * S));
      }
    }
  }
  if (g != 0) { return; }
#pragma unroll
  for (int j = 0; j < NV; ++j) {
    const int cv = lane + j * S;
    if (cv < nvec) {
#pragma unroll
      for (int i = 0; i < V; ++i) {
        partials[part * ncols + cv * V + i] = acc[j][i];
      }
    }
  }
}

/** S lanes per key: short keys are summed directly, long keys add their chunk partials in order. */
template <int V, int NV, int S, typename WeightT, typename IdxT>
RAFT_KERNEL rrbk_seg_finish_kernel(const float* A,
                                   IdxT lda,
                                   const WeightT* w,
                                   const uint32_t* rows,
                                   const IdxT* offsets,
                                   const IdxT* chunk_offsets,
                                   IdxT ncols,
                                   IdxT nkeys,
                                   const float* partials,
                                   float* sums)
{
  const IdxT key = (static_cast<IdxT>(blockIdx.x) * blockDim.x + threadIdx.x) / S;
  const int lane = threadIdx.x % S;
  if (key >= nkeys) { return; }
  const IdxT begin = offsets[key];
  const IdxT end   = offsets[key + 1];
  if (begin == end) { return; }
  const int nvec = static_cast<int>(ncols / V);
  float acc[NV][V];
  if (end - begin <= kSegChunkRows) {
    rrbk_seg_sum<V, NV, S>(A, lda, w, rows, begin, end, nvec, lane, acc);
  } else {
#pragma unroll
    for (int j = 0; j < NV; ++j) {
#pragma unroll
      for (int i = 0; i < V; ++i) {
        acc[j][i] = 0.0f;
      }
    }
    for (IdxT part = chunk_offsets[key]; part < chunk_offsets[key + 1]; ++part) {
#pragma unroll
      for (int j = 0; j < NV; ++j) {
        if (lane + j * S < nvec) {
#pragma unroll
          for (int i = 0; i < V; ++i) {
            acc[j][i] = __fadd_rn(acc[j][i], partials[part * ncols + (lane + j * S) * V + i]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < NV; ++j) {
    const int cv = lane + j * S;
    if (cv < nvec) {
#pragma unroll
      for (int i = 0; i < V; ++i) {
        const IdxT out = key * ncols + cv * V + i;
        sums[out]      = __fadd_rn(sums[out], acc[j][i]);
      }
    }
  }
}

template <int V, int NV, int S, typename WeightT, typename IdxT>
void rrbk_seg_launch(const float* A,
                     IdxT lda,
                     const WeightT* w,
                     const uint32_t* rows,
                     const IdxT* offsets,
                     const IdxT* chunk_offsets,
                     IdxT ncols,
                     IdxT nkeys,
                     IdxT max_parts,
                     float* partials,
                     float* sums,
                     cudaStream_t st,
                     bool dry_run)
{
  if (max_parts > 0) {
    raft::launch_kernel({st, 0, dry_run},
                        dim3(static_cast<uint32_t>(ceildiv<IdxT>(max_parts * WarpSize, kSegBlock))),
                        dim3(kSegBlock),
                        rrbk_seg_partials_kernel<V, NV, S, WeightT, IdxT>,
                        A,
                        lda,
                        w,
                        rows,
                        offsets,
                        chunk_offsets,
                        ncols,
                        nkeys,
                        partials);
  }
  raft::launch_kernel({st, 0, dry_run},
                      dim3(static_cast<uint32_t>(ceildiv<IdxT>(nkeys * S, kSegBlock))),
                      dim3(kSegBlock),
                      rrbk_seg_finish_kernel<V, NV, S, WeightT, IdxT>,
                      A,
                      lda,
                      w,
                      rows,
                      offsets,
                      chunk_offsets,
                      ncols,
                      nkeys,
                      static_cast<const float*>(partials),
                      sums);
}

/** S lanes per key: vectors per row rounded up to a power of two, at most a warp. */
template <int V, typename WeightT, typename IdxT>
void rrbk_seg_dispatch(const float* A,
                       IdxT lda,
                       const WeightT* w,
                       const uint32_t* rows,
                       const IdxT* offsets,
                       const IdxT* chunk_offsets,
                       IdxT ncols,
                       IdxT nkeys,
                       IdxT max_parts,
                       float* partials,
                       float* sums,
                       cudaStream_t st,
                       bool dry_run)
{
  const IdxT nvec = ncols / V;
  auto run        = [&](auto nv, auto s) {
    rrbk_seg_launch<V, decltype(nv)::value, decltype(s)::value>(A,
                                                                lda,
                                                                w,
                                                                rows,
                                                                offsets,
                                                                chunk_offsets,
                                                                ncols,
                                                                nkeys,
                                                                max_parts,
                                                                partials,
                                                                sums,
                                                                st,
                                                                dry_run);
  };
  using std::integral_constant;
  if (nvec <= 1) {
    run(integral_constant<int, 1>{}, integral_constant<int, 1>{});
  } else if (nvec <= 2) {
    run(integral_constant<int, 1>{}, integral_constant<int, 2>{});
  } else if (nvec <= 4) {
    run(integral_constant<int, 1>{}, integral_constant<int, 4>{});
  } else if (nvec <= 8) {
    run(integral_constant<int, 1>{}, integral_constant<int, 8>{});
  } else if (nvec <= 16) {
    run(integral_constant<int, 1>{}, integral_constant<int, 16>{});
  } else if (nvec <= 32) {
    run(integral_constant<int, 1>{}, integral_constant<int, 32>{});
  } else if (nvec <= 64) {
    run(integral_constant<int, 2>{}, integral_constant<int, 32>{});
  } else {
    run(integral_constant<int, 4>{}, integral_constant<int, 32>{});
  }
}

/**
 * Many keys, narrow rows: stable radix sort of (key, row), dense segment offsets from the key
 * boundaries, then each key's rows are summed in sorted row order. Keys longer than one chunk are
 * split into fixed 256-row chunks whose partials are added in chunk order.
 */
template <typename KeysIteratorT, typename WeightT, typename IdxT>
void rrbk_seg(const float* d_A,
              IdxT lda,
              KeysIteratorT d_keys,
              const WeightT* d_weights,
              IdxT nrows,
              IdxT ncols,
              IdxT nkeys,
              float* d_sums,
              cudaStream_t st,
              bool dry_run)
{
  rmm::device_uvector<uint32_t> keys(nrows, st), keys_alt(nrows, st);
  rmm::device_uvector<uint32_t> row_ids(nrows, st), row_ids_alt(nrows, st);
  rmm::device_uvector<IdxT> offsets(nkeys + 1, st), counts(nkeys + 1, st);
  rmm::device_uvector<IdxT> chunk_offsets(nkeys + 1, st);
  cub::DoubleBuffer<uint32_t> keys_db(keys.data(), keys_alt.data());
  cub::DoubleBuffer<uint32_t> row_ids_db(row_ids.data(), row_ids_alt.data());
  const int end_bit      = rrbk_key_bits(nkeys);
  std::size_t sort_bytes = 0, scan_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(
    nullptr, sort_bytes, keys_db, row_ids_db, static_cast<int>(nrows), 0, end_bit, st));
  RAFT_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    nullptr, scan_bytes, counts.data(), chunk_offsets.data(), static_cast<int64_t>(nkeys) + 1, st));
  rmm::device_buffer tmp(std::max(sort_bytes, scan_bytes), st);
  // A key with more than one chunk has more than kSegChunkRows rows.
  const IdxT max_parts = nrows / kSegChunkRows + std::min<IdxT>(nkeys, nrows / (kSegChunkRows + 1));
  rmm::device_uvector<float> partials(static_cast<std::size_t>(max_parts) * ncols, st);

  raft::launch_kernel({st, 0, dry_run},
                      dim3(static_cast<uint32_t>(ceildiv<IdxT>(nrows, 256))),
                      dim3(256),
                      rrbk_sort_input_kernel<KeysIteratorT, IdxT>,
                      d_keys,
                      nrows,
                      nkeys,
                      keys_db.Current(),
                      row_ids_db.Current());
  if (!dry_run) {
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(
      tmp.data(), sort_bytes, keys_db, row_ids_db, static_cast<int>(nrows), 0, end_bit, st));
  }
  raft::launch_kernel({st, 0, dry_run},
                      dim3(static_cast<uint32_t>(ceildiv<IdxT>(nrows, 256))),
                      dim3(256),
                      rrbk_boundaries_kernel<IdxT>,
                      static_cast<const uint32_t*>(keys_db.Current()),
                      nrows,
                      nkeys,
                      offsets.data());
  raft::launch_kernel({st, 0, dry_run},
                      dim3(static_cast<uint32_t>(ceildiv<IdxT>(nkeys + 1, 256))),
                      dim3(256),
                      rrbk_chunk_counts_kernel<IdxT>,
                      static_cast<const IdxT*>(offsets.data()),
                      nkeys,
                      counts.data());
  if (!dry_run) {
    RAFT_CUDA_TRY(cub::DeviceScan::ExclusiveSum(tmp.data(),
                                                scan_bytes,
                                                counts.data(),
                                                chunk_offsets.data(),
                                                static_cast<int64_t>(nkeys) + 1,
                                                st));
  }
  const bool vectorized = ncols % 4 == 0 && lda % 4 == 0 && raft::is_aligned(d_A, 16);
  if (vectorized) {
    rrbk_seg_dispatch<4>(d_A,
                         lda,
                         d_weights,
                         static_cast<const uint32_t*>(row_ids_db.Current()),
                         static_cast<const IdxT*>(offsets.data()),
                         static_cast<const IdxT*>(chunk_offsets.data()),
                         ncols,
                         nkeys,
                         max_parts,
                         partials.data(),
                         d_sums,
                         st,
                         dry_run);
  } else {
    rrbk_seg_dispatch<1>(d_A,
                         lda,
                         d_weights,
                         static_cast<const uint32_t*>(row_ids_db.Current()),
                         static_cast<const IdxT*>(offsets.data()),
                         static_cast<const IdxT*>(chunk_offsets.data()),
                         ncols,
                         nkeys,
                         max_parts,
                         partials.data(),
                         d_sums,
                         st,
                         dry_run);
  }
}

// ---------------------------------------------------------------- sorted chunks (general)

constexpr int64_t kCsrBatchRows  = 4000000;
constexpr int64_t kCsrChunk      = 1024;
constexpr int64_t kCsrMinChunk   = 256;
constexpr int64_t kCsrMinWorkers = 4096;
constexpr int kCsrRowsAhead      = 4;
constexpr uint32_t kCsrBlock     = 128;

/**
 * Segment offsets of the sorted keys, the number of chunks (items) of each key, and whether it
 * needs partial slots, packed as (items << 32 | slots) so a single exclusive scan yields both
 * offsets. Also resets the per-(key, tile) completion counters.
 */
template <typename IdxT, typename SortedKey = uint32_t>
RAFT_KERNEL rrbk_csr_offsets_kernel(const SortedKey* s_keys,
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

template <bool Bounded, typename SumsT>
using rrbk_csr_partial_t = std::conditional_t<Bounded, rrbk_c64_bounded::word, SumsT>;

template <typename IdxT>
struct rrbk_csr_item {
  IdxT key, part, parts, begin, end;
};

template <typename IdxT>
DI rrbk_csr_item<IdxT> rrbk_csr_locate_item(
  IdxT item, const uint64_t* cnt_off, const IdxT* off, IdxT nkeys, IdxT chunk)
{
  auto item_off = [&](IdxT k) { return static_cast<IdxT>(cnt_off[k] >> 32); };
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
  return {key, j, nitems, r0, r1};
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
          typename IdxT,
          bool Bounded  = false,
          bool Weighted = false>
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
                                   rrbk_csr_partial_t<Bounded, SumsT>* partials,
                                   unsigned* counters,
                                   SumsT* d_sums,
                                   unsigned* marked)
{
  const IdxT worker = (static_cast<IdxT>(blockIdx.x) * blockDim.x + threadIdx.x) / g;
  const IdxT item   = worker / n_tiles;
  const IdxT tile   = worker % n_tiles;
  auto item_off     = [&](IdxT k) { return static_cast<IdxT>(cnt_off[k] >> 32); };
  if (item >= item_off(nkeys)) { return; }
  const int lane_in_warp = laneId();
  const int lane         = lane_in_warp % g;
  const unsigned mask    = g == WarpSize ? 0xffffffffu : ((1u << g) - 1u) << (lane_in_warp - lane);
  const auto span        = rrbk_csr_locate_item(item, cnt_off, off, nkeys, chunk);
  const auto key         = span.key;
  const auto j           = span.part;
  const auto nitems      = span.parts;
  const auto r0          = span.begin;
  const auto r1          = span.end;
  const int c       = lane % lc;
  const int r       = lane / lc;
  const int lr      = g / lc;
  const IdxT col0   = tile * (kVecs * VecLen * lc) + c * VecLen;

  using Acc      = rrbk_csr_partial_t<Bounded, SumsT>;
  unsigned count = 0;
  float scale    = 0.0f;
  bool finer     = false;
  if constexpr (Bounded) {
    count = static_cast<unsigned>(off[key + 1] - off[key]);
    if constexpr (Weighted) {
      if (count > rrbk_c64_bounded::count_mask) {
        if (j == 0 && r == 0) {
          for (int v = 0; v < kVecs; ++v) {
            const auto col = col0 + v * VecLen * lc;
            if (col < ncols) {
              rrbk_c64_bounded::mark(marked, key * ncols + col, (1u << VecLen) - 1);
            }
          }
        }
        return;
      }
    }
    finer = !Weighted || count < (1u << (rrbk_c64_bounded::count_bits - 1));
    scale = finer ? 0x1p27f : 0x1p26f;
  }

  Acc acc[kVecs][VecLen] = {};
  unsigned exceptional   = 0;
  for (IdxT i = r0 + r; i < r1; i += static_cast<IdxT>(lr) * kCsrRowsAhead) {
    SumsT a[kCsrRowsAhead][kVecs][VecLen];
    SumsT w[kCsrRowsAhead];
#pragma unroll
    for (int u = 0; u < kCsrRowsAhead; ++u) {
      const IdxT ii    = i + static_cast<IdxT>(u) * lr;
      const bool valid = ii < r1;
      const IdxT row   = valid ? static_cast<IdxT>(d_row_ids[ii]) : IdxT(0);
      if constexpr (!Bounded || Weighted) {
        w[u] = valid ? rrbk_weight<SumsT>(d_weights, row) : SumsT(0);
      }
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
        const IdxT col = col0 + v * VecLen * lc;
        rrbk_load<VecLen>(d_A, lda * row + col, valid && col < ncols, a[u][v]);
      }
    }
    if constexpr (Bounded) {
      static_assert(kCsrRowsAhead <= 8);
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
#pragma unroll
        for (int cc = 0; cc < VecLen; ++cc) {
          int units     = 0;
          unsigned good = 0;
          bool bad      = false;
#pragma unroll
          for (int u = 0; u < kCsrRowsAhead; ++u) {
            float product = a[u][v][cc];
            if constexpr (Weighted) { product = __fmul_rn(product, w[u]); }
            rrbk_c64_bounded::accumulate<Weighted>(product, scale, units, good, bad);
          }
          exceptional |= static_cast<unsigned>(bad) << (v * VecLen + cc);
          acc[v][cc] += rrbk_c64_bounded::pack<Weighted>(units, good);
        }
      }
    } else {
#pragma unroll
    for (int u = 0; u < kCsrRowsAhead; ++u) {
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
#pragma unroll
        for (int cc = 0; cc < VecLen; ++cc) {
          acc[v][cc] = rrbk_fma(a[u][v][cc], w[u], acc[v][cc]);
        }
      }
    }
    }
  }
  if constexpr (Bounded) {
    if (exceptional) {
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
        const auto col  = col0 + v * VecLen * lc;
        const auto bits = (exceptional >> (v * VecLen)) & ((1u << VecLen) - 1);
        if (bits && col < ncols) { rrbk_c64_bounded::mark(marked, key * ncols + col, bits); }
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
          const auto cell = key * ncols + col + cc;
          if constexpr (Bounded) {
            d_sums[cell] =
              rrbk_c64_bounded::finish<Weighted>(acc[v][cc], count, finer, marked, cell);
          } else {
            d_sums[cell] += acc[v][cc];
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
  constexpr int kCombine              = 4;
  Acc acc4[kCombine][kVecs][VecLen]   = {};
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
  if (lane == 0) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(counters[key * n_tiles + tile]);
    counter.store(0u, cuda::memory_order_relaxed);
  }
}

template <int VecLen,
          int kLaneBytes,
          typename DataIteratorT,
          typename WeightT,
          typename SumsT,
          typename IdxT,
          bool Bounded  = false,
          bool Weighted = false>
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
                     rrbk_csr_partial_t<Bounded, SumsT>* partials,
                     unsigned* counters,
                     SumsT* d_sums,
                     cudaStream_t st,
                     bool dry_run,
                     unsigned* marked = nullptr)
{
  constexpr int kVecs  = kLaneBytes / (VecLen * sizeof(SumsT));
  const IdxT max_items = nkeys + ceildiv<IdxT>(nrows, chunk);
  // Row lanes per group: about kCsrRowsAhead rows per lane for the mean item length.
  const IdxT mean_rows = std::min<IdxT>(chunk, ceildiv<IdxT>(nrows, nkeys));
  int g                = lc;
  while (g < WarpSize && IdxT{g / lc} * 2 * kCsrRowsAhead <= mean_rows) {
    g *= 2;
  }
  const IdxT n_threads = max_items * n_tiles * g;
  raft::launch_kernel(
    {st, 0, dry_run},
    dim3(static_cast<uint32_t>(ceildiv<IdxT>(n_threads, IdxT{kCsrBlock}))),
    dim3(kCsrBlock),
    rrbk_csr_reduce_kernel<VecLen, kVecs, DataIteratorT, WeightT, SumsT, IdxT, Bounded, Weighted>,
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
    marked);
}

template <typename Weight, typename Idx>
RAFT_KERNEL rrbk_csr_c64_repair(const float* data,
                                int64_t stride,
                                const Weight* weights,
                                const uint32_t* ids,
                                const Idx* offsets,
                                const uint64_t* items,
                                Idx keys,
                                Idx chunk,
                                const unsigned* marked,
                                unsigned* completed,
                                rrbk_c64_bounded::word* parts,
                                rrbk_bins_plan plan,
                                float* out)
{
  using word = rrbk_c64_bounded::word;
  // Each marked cell is recomputed from its original rounded products.
  constexpr unsigned C = 64;
  const unsigned t = threadIdx.x, i = blockIdx.x, col = t % C;
  if (i >= static_cast<unsigned>(items[keys] >> 32)) { return; }
  __shared__ rrbk_csr_item<Idx> span;
  __shared__ unsigned flags[2], final;
  if (!t) {
    span     = rrbk_csr_locate_item(static_cast<Idx>(i), items, offsets, keys, chunk);
    flags[0] = marked[2 * span.key];
    flags[1] = marked[2 * span.key + 1];
  }
  __syncthreads();
  if (!(flags[0] | flags[1])) { return; }
  extern __shared__ word bins[];
  const unsigned words = C * plan.nbins;
  for (unsigned x = t; x < words; x += blockDim.x) {
    bins[x] = 0;
  }
  __syncthreads();
  if (flags[col / 32] & (1u << (col % 32))) {
    for (Idx p = span.begin + t / C; p < span.end; p += blockDim.x / C) {
      const unsigned row = ids[p];
      float v            = data[int64_t{row} * stride + col];
      if (weights) { v = __fmul_rn(v, static_cast<float>(weights[row])); }
      rrbk_add_bin(v, bins + col, C, static_cast<unsigned*>(nullptr), col, plan);
    }
  }
  __syncthreads();
  if (span.parts > 1) {
    for (unsigned x = t; x < words; x += blockDim.x) {
      parts[(static_cast<Idx>(items[span.key] & 0xffffffffu) + span.part) * words + x] = bins[x];
    }
    __syncthreads();
    if (!t) {
      cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(completed[span.key]);
      final = counter.fetch_add(1, cuda::memory_order_acq_rel) == span.parts - 1;
    }
    __syncthreads();
    if (!final) { return; }
    for (unsigned x = t; x < words; x += blockDim.x) {
      word sum         = 0;
      unsigned special = 0;
      for (unsigned j = 0; j < span.parts; ++j) {
        auto v = parts[(static_cast<Idx>(items[span.key] & 0xffffffffu) + j) * words + x];
        if (x >= words - C) {
          special |= static_cast<unsigned>(v & 7u);
          v &= ~word{7};
        }
        sum += v;
      }
      bins[x] = sum | special;
    }
    __syncthreads();
  }
  if (t < C && (flags[t / 32] & (1u << (t % 32)))) {
    word raw[16]{};
    for (int j = 0; j < plan.nbins - 1; ++j) {
      raw[j] = bins[j * C + t];
    }
    const auto top        = bins[(plan.nbins - 1) * C + t];
    raw[plan.nbins - 1]   = static_cast<word>(static_cast<long long>(top) >> 3);
    out[span.key * C + t] = rrbk_compact_finish_raw(raw, top & 7u, 0.0f, plan);
  }
}

/**
 * General path: stable radix sort of (key, row) in batches of at most kCsrBatchRows rows, then each
 * key's sorted rows are reduced in fixed `chunk`-row items whose partials are added in item order.
 * The chunk size depends only on the shape.
 */
template <bool Bounded = false,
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
  using SortedKey       = std::conditional_t<Bounded, uint16_t, uint32_t>;
  const IdxT batch_rows = std::min<IdxT>(nrows, kCsrBatchRows);
  IdxT chunk            = kCsrChunk;
  {
    // Shrink chunks until there are enough (item, tile) workers.
    const IdxT tiles = ceildiv<IdxT>(ncols * static_cast<IdxT>(sizeof(SumsT)), 32 * WarpSize);
    while (chunk > kCsrMinChunk &&
           (ceildiv<IdxT>(batch_rows, chunk) + std::min(nkeys, batch_rows)) * tiles <
             kCsrMinWorkers) {
      chunk /= 2;
    }
  }
  cub::DoubleBuffer<SortedKey> keys_db(nullptr, nullptr);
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

  constexpr int kVecLen = 16 / sizeof(SumsT);
  constexpr bool kIsPlainPointer =
    std::is_same_v<DataIteratorT, const SumsT*> || std::is_same_v<DataIteratorT, SumsT*>;
  bool vectorized = false;
  if constexpr (kIsPlainPointer) {
    vectorized = ncols % kVecLen == 0 && lda % kVecLen == 0 && raft::is_aligned(d_A, 16) &&
                 raft::is_aligned(d_sums, 16);
  }
  const bool narrow_rows     = ncols * sizeof(SumsT) < 32 * WarpSize;
  const IdxT values_per_lane = (narrow_rows ? 16 : 32) / sizeof(SumsT);
  const IdxT lanes_needed    = ceildiv<IdxT>(ncols, values_per_lane);
  int lc                     = 1;
  while (lc < WarpSize && lc < lanes_needed) {
    lc *= 2;
  }
  const IdxT n_tiles = ceildiv<IdxT>(ncols, values_per_lane * lc);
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
  const auto key_bytes       = sizeof(SortedKey) * batch_rows;
  const auto keys_offset     = reserve(key_bytes);
  const auto keys_alt_offset = reserve(key_bytes);
  const auto plan            = Bounded ? rrbk_make_bins_plan(nrows) : rrbk_bins_plan{};
  const bool compact_replay  = Bounded && nrows / nkeys >= 512;
  std::size_t marked_offset = 0, repaired_offset = 0, clear_begin = 0, clear_end = 0;
  if (compact_replay) {
    // After building sorted offsets, the compact replay can reuse both key buffers.
    // Extend that region if its last heavy slot, masks and counters need more space.
    const auto heavy_slots =
      static_cast<std::size_t>(ceildiv<IdxT>(batch_rows, rrbk_c64_bounded::heavy_rows));
    const auto heavy_bytes = heavy_slots * ncols * plan.nbins * sizeof(rrbk_c64_bounded::word);
    clear_begin            = keys_offset;
    marked_offset          = clear_begin + heavy_bytes;
    repaired_offset        = marked_offset + 2 * sizeof(unsigned) * nkeys;
    clear_end              = repaired_offset + heavy_slots * sizeof(unsigned);
    scratch_bytes          = std::max(scratch_bytes, clear_end);
  }
  const auto rows_offset     = reserve(row_bytes);
  const auto rows_alt_offset = reserve(row_bytes);
  const auto bounds_offset   = reserve(sizeof(IdxT) * (nkeys + 1));
  const auto counts_offset   = reserve(sizeof(uint64_t) * (nkeys + 1));
  const auto scan_offset     = reserve(sizeof(uint64_t) * (nkeys + 1));
  const auto partial_bytes =
    sizeof(rrbk_csr_partial_t<Bounded, SumsT>) * (Bounded && !compact_replay ? plan.nbins : 1);
  const auto partials_offset = reserve(partial_bytes * max_parts * ncols);
  if constexpr (Bounded) {
    if (!compact_replay) {
      // Chunked replay reuses the fast partials for exact bins and has per-key counters.
      marked_offset   = reserve(2 * sizeof(unsigned) * nkeys);
      repaired_offset = reserve(sizeof(unsigned) * nkeys);
      clear_begin     = marked_offset;
      clear_end       = repaired_offset + sizeof(unsigned) * nkeys;
    }
  }
  const auto counters_offset = reserve(sizeof(unsigned) * nkeys * n_tiles);
  const auto tmp_offset      = reserve(std::max(sort_bytes, scan_bytes));
  rrbk_scratch_buffer storage(
    scratch_bytes, st, !dry_run && (ncols == 16 || ncols == 64) && nkeys >= 512);
  auto* scratch     = static_cast<char*>(storage.data());
  auto* keys        = reinterpret_cast<SortedKey*>(scratch + keys_offset);
  auto* keys_alt    = reinterpret_cast<SortedKey*>(scratch + keys_alt_offset);
  auto* row_ids     = reinterpret_cast<uint32_t*>(scratch + rows_offset);
  auto* row_ids_alt = reinterpret_cast<uint32_t*>(scratch + rows_alt_offset);
  auto* off         = reinterpret_cast<IdxT*>(scratch + bounds_offset);
  auto* cnt         = reinterpret_cast<uint64_t*>(scratch + counts_offset);
  auto* cnt_off     = reinterpret_cast<uint64_t*>(scratch + scan_offset);
  auto* partials = reinterpret_cast<rrbk_csr_partial_t<Bounded, SumsT>*>(scratch + partials_offset);
  auto* counters    = reinterpret_cast<unsigned*>(scratch + counters_offset);
  auto* tmp         = scratch + tmp_offset;

  for (IdxT batch_start = 0; batch_start < nrows; batch_start += batch_rows) {
    const IdxT n_batch_rows = std::min<IdxT>(batch_rows, nrows - batch_start);
    keys_db                 = cub::DoubleBuffer<SortedKey>(keys, keys_alt);
    row_ids_db              = cub::DoubleBuffer<uint32_t>(row_ids, row_ids_alt);
    raft::launch_kernel({st, 0, dry_run},
                        dim3(static_cast<uint32_t>(ceildiv<IdxT>(n_batch_rows, 256))),
                        dim3(256),
                        rrbk_sort_input_kernel<KeysIteratorT, IdxT, SortedKey>,
                        d_keys + batch_start,
                        n_batch_rows,
                        nkeys,
                        keys_db.Current(),
                        row_ids_db.Current());
    if (!dry_run) {
      RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(
        tmp, sort_bytes, keys_db, row_ids_db, static_cast<int>(n_batch_rows), 0, end_bit, st));
    }
    raft::launch_kernel({st, 0, dry_run},
                        dim3(static_cast<uint32_t>(ceildiv<IdxT>(nkeys + 1, 256))),
                        dim3(256),
                        rrbk_csr_offsets_kernel<IdxT, SortedKey>,
                        static_cast<const SortedKey*>(keys_db.Current()),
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
    if constexpr (Bounded) {
      auto* marked   = reinterpret_cast<unsigned*>(scratch + marked_offset);
      auto* repaired = reinterpret_cast<unsigned*>(scratch + repaired_offset);
      if (!dry_run) {
        RAFT_CUDA_TRY(cudaMemsetAsync(scratch + clear_begin, 0, clear_end - clear_begin, st));
      }
      auto launch = [&]<bool Weighted, int VecLen>() {
        rrbk_csr_launch<VecLen, 16, DataIteratorT, WeightT, SumsT, IdxT, true, Weighted>(
          batch_A,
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
          st,
          dry_run,
          marked);
      };
      auto weighted = [&]<int VecLen>() {
        if (batch_w) {
          launch.template operator()<true, VecLen>();
        } else {
          launch.template operator()<false, VecLen>();
        }
      };
      if (vectorized) {
        weighted.template operator()<4>();
      } else {
        weighted.template operator()<1>();
      }

      if (compact_replay) {
        const auto light_blocks = ceildiv<IdxT>(nkeys, rrbk_c64_bounded::light_group);
        const auto heavy_blocks = ceildiv<IdxT>(n_batch_rows, rrbk_c64_bounded::heavy_tile);
        raft::launch_kernel(
          {st,
           static_cast<std::size_t>(ncols * plan.nbins) * sizeof(rrbk_c64_bounded::word),
           dry_run},
          dim3(static_cast<unsigned>(light_blocks + heavy_blocks)),
          dim3(256),
          rrbk_c64_bounded::compact_replay<WeightT, IdxT>,
          static_cast<const float*>(batch_A),
          static_cast<int64_t>(lda),
          batch_w,
          static_cast<const uint32_t*>(row_ids_db.Current()),
          static_cast<const IdxT*>(off),
          static_cast<unsigned>(nkeys),
          static_cast<const unsigned*>(marked),
          repaired,
          reinterpret_cast<rrbk_c64_bounded::word*>(scratch + keys_offset),
          plan,
          d_sums);
      } else {
        // The fast partials have expired. Reuse their storage for the exact bins.
        const auto max_items = static_cast<unsigned>(nkeys + ceildiv(n_batch_rows, chunk));
        raft::launch_kernel(
          {st, static_cast<std::size_t>(64 * plan.nbins) * sizeof(rrbk_c64_bounded::word), dry_run},
          dim3(max_items),
          dim3(256),
          rrbk_csr_c64_repair<WeightT, IdxT>,
          static_cast<const float*>(batch_A),
          static_cast<int64_t>(lda),
          batch_w,
          static_cast<const uint32_t*>(row_ids_db.Current()),
          static_cast<const IdxT*>(off),
          static_cast<const uint64_t*>(cnt_off),
          nkeys,
          chunk,
          static_cast<const unsigned*>(marked),
          repaired,
          partials,
          plan,
          d_sums);
      }
    } else {
      auto launch = [&](auto vec_len) {
        constexpr int VecLen = decltype(vec_len)::value;
        if (narrow_rows) {
          rrbk_csr_launch<VecLen, 16>(batch_A,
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
                                      st,
                                      dry_run);
        } else {
          rrbk_csr_launch<VecLen, 32>(batch_A,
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
                                      st,
                                      dry_run);
        }
      };
      if constexpr (kIsPlainPointer) {
        if (vectorized) {
          launch(std::integral_constant<int, kVecLen>{});
          continue;
        }
      }
      launch(std::integral_constant<int, 1>{});
    }
  }
}

// ---------------------------------------------------------------- shared label bitsets

/**
 * Each block owns a column tile for two keys. Ballots record matching rows in
 * shared memory, so the block can reduce those rows without a global sort or
 * temporary allocation. Fixed row stripes and pairwise folds preserve the
 * summation order across launches and devices.
 */
constexpr int kShortGroupedKeys = 2;
constexpr int kShortGroupedWarpsPerKey = 4;
constexpr int kShortGroupedWarps = kShortGroupedKeys * kShortGroupedWarpsPerKey;
constexpr int kShortGroupedThreads = kShortGroupedWarps * WarpSize;
constexpr int kShortGroupedVector = 4;

template <int ColumnLanes,
          int Vectors,
          bool Vectorized,
          typename DataIteratorT,
          typename KeysIteratorT,
          typename WeightT,
          typename IdxT>
RAFT_KERNEL __launch_bounds__(kShortGroupedThreads, 2)
  rrbk_short_grouped_kernel(DataIteratorT data,
                             IdxT ld,
                             KeysIteratorT labels,
                             const WeightT* weights,
                             IdxT rows,
                             IdxT columns,
                             IdxT keys,
                             IdxT words,
                             float* sums)
{
  // A word encodes the original order of 32 row IDs. A label load feeds both
  // key masks and all output columns in this CTA, without a global sort.
  extern __shared__ uint32_t key_words[];
  const int lane = laneId();
  const int warp = threadIdx.x / WarpSize;
  const IdxT first_key = static_cast<IdxT>(blockIdx.y) * kShortGroupedKeys;
  for (IdxT word = warp; word < words; word += kShortGroupedWarps) {
    const IdxT row   = word * WarpSize + lane;
    const bool valid = row < rows;
    const uint32_t label = valid ? static_cast<uint32_t>(labels[row]) : 0;
    const auto left = __ballot_sync(0xffffffffu, valid && label == first_key);
    const auto right = __ballot_sync(0xffffffffu, valid && label == first_key + 1);
    if (lane == 0) {
      key_words[word] = left;
      key_words[words + word] = right;
    }
  }
  __syncthreads();

  constexpr int tile = ColumnLanes * Vectors * kShortGroupedVector;
  const int key_slot = warp / kShortGroupedWarpsPerKey;
  const int row_warp = warp % kShortGroupedWarpsPerKey;
  const int col_lane = lane % ColumnLanes;
  const int row_group = lane / ColumnLanes;
  const IdxT key = first_key + key_slot;
  const IdxT col0 = static_cast<IdxT>(blockIdx.x) * tile + col_lane * kShortGroupedVector;
  uint32_t group_mask = 0xffffffffu;
  if constexpr (ColumnLanes < WarpSize) {
    group_mask = ((1u << ColumnLanes) - 1u) << (row_group * ColumnLanes);
  }
  __shared__ float subgroup_sums[kShortGroupedWarps][Vectors][kShortGroupedVector][ColumnLanes];
  __shared__ bool subgroup_present[kShortGroupedWarps];
  float acc[2][Vectors][kShortGroupedVector]{};
  bool any_match = false;

  // Each subgroup takes a fixed contiguous subrange of each striped bitmap
  // word. There are no warp collectives inside this variable-length loop.
  if (key < keys) {
    for (IdxT word = row_warp; word < words; word += kShortGroupedWarpsPerKey) {
      const uint32_t complete_word = key_words[key_slot * words + word];
      any_match |= complete_word != 0;
      uint32_t remaining = complete_word & group_mask;
      while (remaining != 0) {
        float weights_ahead[2];
        bool row_valid[2];
        float values[2][Vectors][kShortGroupedVector];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          row_valid[u] = remaining != 0;
          if (!row_valid[u]) { continue; }
          const IdxT row = word * WarpSize + __ffs(remaining) - 1;
          remaining &= remaining - 1;
          weights_ahead[u] = rrbk_weight<float>(weights, row);
#pragma unroll
          for (int v = 0; v < Vectors; ++v) {
            const IdxT col = col0 + v * ColumnLanes * kShortGroupedVector;
            const IdxT row_address = row * ld;
            if constexpr (Vectorized) {
              rrbk_load<kShortGroupedVector>(data, row_address + col, col < columns, values[u][v]);
            } else {
#pragma unroll
              for (int c = 0; c < kShortGroupedVector; ++c) {
                values[u][v][c] = col + c < columns
                                    ? static_cast<float>(data[row_address + col + c])
                                    : 0.0f;
              }
            }
          }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          if (!row_valid[u]) { continue; }
#pragma unroll
          for (int v = 0; v < Vectors; ++v) {
#pragma unroll
            for (int c = 0; c < kShortGroupedVector; ++c) {
              acc[u][v][c] = rrbk_fma(values[u][v][c], weights_ahead[u], acc[u][v][c]);
            }
          }
        }
      }
    }
  }

#pragma unroll
  for (int v = 0; v < Vectors; ++v) {
#pragma unroll
    for (int c = 0; c < kShortGroupedVector; ++c) {
      float value = __fadd_rn(acc[0][v][c], acc[1][v][c]);
#pragma unroll
      for (int step = WarpSize / 2; step >= ColumnLanes; step /= 2) {
        value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, step));
      }
      if (row_group == 0) { subgroup_sums[warp][v][c][col_lane] = value; }
    }
  }
  if (lane == 0) { subgroup_present[warp] = any_match; }
  __syncthreads();

  if (key >= keys || row_warp != 0 || row_group != 0) { return; }
  const int first = key_slot * kShortGroupedWarpsPerKey;
  if (!(subgroup_present[first] || subgroup_present[first + 1] ||
        subgroup_present[first + 2] || subgroup_present[first + 3])) {
    return;
  }
#pragma unroll
  for (int v = 0; v < Vectors; ++v) {
    const IdxT col = col0 + v * ColumnLanes * kShortGroupedVector;
#pragma unroll
    for (int c = 0; c < kShortGroupedVector; ++c) {
      if (col + c < columns) {
        const float left = __fadd_rn(subgroup_sums[first][v][c][col_lane],
                                     subgroup_sums[first + 1][v][c][col_lane]);
        const float right = __fadd_rn(subgroup_sums[first + 2][v][c][col_lane],
                                      subgroup_sums[first + 3][v][c][col_lane]);
        const IdxT i = key * columns + col + c;
        sums[i] = __fadd_rn(sums[i], __fadd_rn(left, right));
      }
    }
  }
}

constexpr int kListedTileRows    = 4096;
constexpr int kListedRowsPerWarp = kListedTileRows / kShortGroupedWarps;
constexpr int kListedAhead       = 4;

template <int ColumnLanes,
          bool Vectorized,
          typename DataIteratorT,
          typename KeysIteratorT,
          typename IdxT>
RAFT_KERNEL rrbk_short_listed_kernel(DataIteratorT data,
                                     IdxT ld,
                                     KeysIteratorT labels,
                                     IdxT rows,
                                     IdxT columns,
                                     IdxT keys,
                                     float* sums,
                                     bool reset)
{
  // A warp stores the first key from the front and the second from the back.
  // Each input row matches at most one key, so the lists cannot overlap.
  __shared__ uint16_t lists[kShortGroupedWarps][kListedRowsPerWarp];
  __shared__ uint16_t counts[kShortGroupedWarps][2];
  __shared__ float warp_sums[kShortGroupedWarps][kShortGroupedVector][ColumnLanes];
  __shared__ bool warp_present[kShortGroupedWarps];
  const int warp             = threadIdx.x / WarpSize;
  const int lane             = laneId();
  const uint32_t prior_lanes = (1u << lane) - 1u;
  const IdxT first_key       = static_cast<IdxT>(blockIdx.y) * 2;
  const int key_slot         = warp / kShortGroupedWarpsPerKey;
  const int row_warp         = warp % kShortGroupedWarpsPerKey;
  const IdxT key             = first_key + key_slot;
  const int row_group        = lane / ColumnLanes;
  constexpr int row_groups   = WarpSize / ColumnLanes;
  const int col_lane         = lane % ColumnLanes;
  constexpr int column_tile  = ColumnLanes * kShortGroupedVector;
  const IdxT column = static_cast<IdxT>(blockIdx.x) * column_tile + col_lane * kShortGroupedVector;
  float acc[2][kShortGroupedVector]{};
  bool any_match = false;

  for (IdxT tile = 0; tile < rows; tile += kListedTileRows) {
    int left_count           = 0;
    int right_count          = 0;
    const int warp_row_start = warp * kListedRowsPerWarp;
    for (int base = 0; base < kListedRowsPerWarp; base += WarpSize) {
      const int in_tile         = warp_row_start + base + lane;
      const IdxT row            = tile + in_tile;
      const bool valid          = row < rows;
      const uint32_t label      = valid ? static_cast<uint32_t>(labels[row]) : 0;
      const bool left           = valid && label == first_key;
      const bool right          = valid && label == first_key + 1;
      const uint32_t left_mask  = __ballot_sync(0xffffffffu, left);
      const uint32_t right_mask = __ballot_sync(0xffffffffu, right);
      if (left) {
        lists[warp][left_count + __popc(left_mask & prior_lanes)] = static_cast<uint16_t>(in_tile);
      }
      if (right) {
        const int position = right_count + __popc(right_mask & prior_lanes);
        lists[warp][kListedRowsPerWarp - 1 - position] = static_cast<uint16_t>(in_tile);
      }
      left_count += __popc(left_mask);
      right_count += __popc(right_mask);
    }
    if (lane == 0) {
      counts[warp][0] = left_count;
      counts[warp][1] = right_count;
    }
    __syncthreads();

    if (key < keys) {
      // List stripes and increasing ranks fix the arithmetic order even if a
      // tile is entirely one key. Subwarps gather concurrently from compact lists.
      for (int input_warp = row_warp; input_warp < kShortGroupedWarps;
           input_warp += kShortGroupedWarpsPerKey) {
        const int count = counts[input_warp][key_slot];
        any_match |= count != 0;
        for (int position = row_group; position < count; position += row_groups * kListedAhead) {
          float values[kListedAhead][kShortGroupedVector];
          bool has_row[kListedAhead];
#pragma unroll
          for (int u = 0; u < kListedAhead; ++u) {
            const int rank = position + u * row_groups;
            has_row[u]     = rank < count;
            if (!has_row[u]) { continue; }
            const int slot   = key_slot == 0 ? rank : kListedRowsPerWarp - 1 - rank;
            const IdxT row   = tile + lists[input_warp][slot];
            const IdxT index = row * ld + column;
            if constexpr (Vectorized) {
              rrbk_load<kShortGroupedVector>(data, index, column < columns, values[u]);
            } else {
#pragma unroll
              for (int c = 0; c < kShortGroupedVector; ++c) {
                values[u][c] = column + c < columns ? static_cast<float>(data[index + c]) : 0.0f;
              }
            }
          }
#pragma unroll
          for (int u = 0; u < kListedAhead; ++u) {
            if (!has_row[u]) { continue; }
#pragma unroll
            for (int c = 0; c < kShortGroupedVector; ++c) {
              acc[u % 2][c] = __fadd_rn(acc[u % 2][c], values[u][c]);
            }
          }
        }
      }
    }
    // No warp may overwrite the shared lists until every subgroup is done.
    if (tile + kListedTileRows < rows) { __syncthreads(); }
  }

#pragma unroll
  for (int c = 0; c < kShortGroupedVector; ++c) {
    float total = __fadd_rn(acc[0][c], acc[1][c]);
#pragma unroll
    for (int delta = WarpSize / 2; delta >= ColumnLanes; delta /= 2) {
      total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, delta));
    }
    if (row_group == 0) { warp_sums[warp][c][col_lane] = total; }
  }
  if (lane == 0) { warp_present[warp] = any_match; }
  __syncthreads();
  if (key >= keys || row_warp != 0 || row_group != 0) { return; }
  const int first = key_slot * kShortGroupedWarpsPerKey;
  const bool present = warp_present[first] || warp_present[first + 1] || warp_present[first + 2] ||
                       warp_present[first + 3];
  if (!present && !reset) { return; }
#pragma unroll
  for (int c = 0; c < kShortGroupedVector; ++c) {
    if (column + c < columns) {
      const float a = __fadd_rn(warp_sums[first][c][col_lane], warp_sums[first + 1][c][col_lane]);
      const float b =
        __fadd_rn(warp_sums[first + 2][c][col_lane], warp_sums[first + 3][c][col_lane]);
      const IdxT out = key * columns + column + c;
      sums[out]      = __fadd_rn(reset ? 0.0f : sums[out], __fadd_rn(a, b));
    }
  }
}

template <typename DataIteratorT, typename KeysIteratorT, typename WeightT, typename SumsT, typename IdxT>
bool rrbk_try_short_grouped(DataIteratorT data,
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
  if constexpr (!std::is_same_v<SumsT, float>) {
    return false;
  } else {
    // Bound repeated label scans and cap the two bitsets at 16 KiB per block.
    const bool single_tile = rows <= kListedTileRows;
    if (rows < 128 || rows > 65536 || (single_tile && weights != nullptr) ||
        columns < 128 || columns > 4096 || keys < 16 || keys > (single_tile ? 512 : 256) ||
        rows * keys > 4 * 1024 * 1024) {
      return false;
    }
    const IdxT words = ceildiv<IdxT>(rows, WarpSize);
    const auto shared_bytes = static_cast<size_t>(kShortGroupedKeys) * words * sizeof(uint32_t);
    auto launch = [&](auto lanes, auto vecs, auto aligned) {
      constexpr int column_lanes = decltype(lanes)::value;
      constexpr int vectors = decltype(vecs)::value;
      constexpr int tile = column_lanes * vectors * kShortGroupedVector;
      if (reset && !dry_run) {
        RAFT_CUDA_TRY(cudaMemsetAsync(sums, 0, sizeof(float) * keys * columns, stream));
      }
      raft::launch_kernel({stream, shared_bytes, dry_run},
                          dim3(static_cast<uint32_t>(ceildiv<IdxT>(columns, tile)),
                               static_cast<uint32_t>(ceildiv<IdxT>(keys, kShortGroupedKeys))),
                          dim3(kShortGroupedThreads),
                          rrbk_short_grouped_kernel<column_lanes,
                                                    vectors,
                                                    decltype(aligned)::value,
                                                    DataIteratorT,
                                                    KeysIteratorT,
                                                    WeightT,
                                                    IdxT>,
                          data,
                          ld,
                          labels,
                          weights,
                          rows,
                          columns,
                          keys,
                          words,
                          sums);
    };
    auto launch_listed = [&](auto lanes, auto aligned) {
      constexpr int column_lanes = decltype(lanes)::value;
      constexpr int tile         = column_lanes * kShortGroupedVector;
      raft::launch_kernel({stream, 0, dry_run},
                          dim3(static_cast<uint32_t>(ceildiv<IdxT>(columns, tile)),
                               static_cast<uint32_t>(ceildiv<IdxT>(keys, 2))),
                          dim3(kShortGroupedThreads),
                          rrbk_short_listed_kernel<column_lanes,
                                                   decltype(aligned)::value,
                                                   DataIteratorT,
                                                   KeysIteratorT,
                                                   IdxT>,
                          data,
                          ld,
                          labels,
                          rows,
                          columns,
                          keys,
                          sums,
                          reset);
    };
    auto dispatch = [&](auto aligned) {
      if (weights == nullptr) {
        if (columns <= 256) {
          launch_listed(std::integral_constant<int, 8>{}, aligned);
        } else {
          launch_listed(std::integral_constant<int, 16>{}, aligned);
        }
        return;
      }
      if (columns <= 256) {
        launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{}, aligned);
      } else if (columns <= 1024) {
        launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}, aligned);
      } else {
        launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{}, aligned);
      }
    };
    if constexpr (std::is_same_v<DataIteratorT, const float*> ||
                  std::is_same_v<DataIteratorT, float*>) {
      if (columns % 4 == 0 && ld % 4 == 0 && raft::is_aligned(data, 16)) {
        dispatch(std::true_type{});
        return true;
      }
    }
    dispatch(std::false_type{});
    return true;
  }
}

constexpr int kBitmapWarps = 4;
constexpr int kBitmapBlock = kBitmapWarps * WarpSize;

template <typename IdxT>
bool rrbk_use_bitmap(IdxT rows, IdxT columns, IdxT keys)
{
  // Bound the per-CTA label bitmap and work on skewed inputs.
  return rows >= 128 && rows <= 4096 && columns >= 128 && columns <= 4096 &&
         keys >= 16 && keys <= 512 && keys * ceildiv<IdxT>(rows, WarpSize) <= 32768;
}

template <int VecLen,
          typename DataIteratorT,
          typename KeysIteratorT,
          typename WeightT,
          typename IdxT>
RAFT_KERNEL rrbk_bitmap_reduce_kernel(DataIteratorT data,
                                       IdxT leading_dimension,
                                       KeysIteratorT labels,
                                       const WeightT* weights,
                                       IdxT rows,
                                       IdxT columns,
                                       IdxT words_per_key,
                                       float* sums)
{
  // All four warps own the same columns and visit disjoint, interleaved words.
  // Exactly one CTA owns each output column, including on entirely skewed keys.
  __shared__ float partial[kBitmapWarps][VecLen][WarpSize];
  __shared__ bool nonempty[kBitmapWarps];
  const int warp = threadIdx.x / WarpSize;
  const int lane = laneId();
  const IdxT key = blockIdx.y;
  const IdxT column = (static_cast<IdxT>(blockIdx.x) * WarpSize + lane) * VecLen;
  const bool valid_column = column < columns;
  float acc[2][VecLen]{};
  bool any_match = false;

  for (IdxT word = warp; word < words_per_key; word += kBitmapWarps) {
    const IdxT row_base = word * WarpSize;
    const IdxT label_row = row_base + lane;
    const bool match = label_row < rows && static_cast<uint32_t>(labels[label_row]) == key;
    uint32_t bits = __ballot_sync(0xffffffffu, match);
    any_match |= bits != 0;
    while (bits != 0) {
#pragma unroll
      for (int slot = 0; slot < 2; ++slot) {
        if (bits == 0) { continue; }
        const IdxT matched_row = row_base + __ffs(bits) - 1;
        bits &= bits - 1;
        if (valid_column) {
          const float weight = rrbk_weight<float>(weights, matched_row);
          float value[VecLen];
          rrbk_load<VecLen>(data, leading_dimension * matched_row + column, true, value);
#pragma unroll
          for (int i = 0; i < VecLen; ++i) {
            acc[slot][i] = rrbk_fma(value[i], weight, acc[slot][i]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int i = 0; i < VecLen; ++i) {
    partial[warp][i][lane] = acc[0][i] + acc[1][i];
  }
  if (lane == 0) { nonempty[warp] = any_match; }
  __syncthreads();
  // Empty keys must leave an existing output untouched, including signed zero.
  if (warp != 0 || !valid_column || !(nonempty[0] || nonempty[1] || nonempty[2] || nonempty[3])) {
    return;
  }
#pragma unroll
  for (int i = 0; i < VecLen; ++i) {
    const float left = partial[0][i][lane] + partial[1][i][lane];
    const float right = partial[2][i][lane] + partial[3][i][lane];
    sums[key * columns + column + i] += left + right;
  }
}

template <typename DataIteratorT, typename KeysIteratorT, typename WeightT, typename IdxT>
void rrbk_bitmap(DataIteratorT data,
                 IdxT leading_dimension,
                 KeysIteratorT labels,
                 const WeightT* weights,
                 IdxT rows,
                 IdxT columns,
                 IdxT keys,
                 float* sums,
                 cudaStream_t stream,
                 bool dry_run)
{
  const IdxT words_per_key = ceildiv<IdxT>(rows, WarpSize);
  auto launch = [&](auto width) {
    constexpr int vector_width = decltype(width)::value;
    raft::launch_kernel({stream, 0, dry_run},
                        dim3(static_cast<uint32_t>(ceildiv<IdxT>(columns, vector_width * WarpSize)),
                             static_cast<uint32_t>(keys)),
                        dim3(kBitmapBlock),
                        rrbk_bitmap_reduce_kernel<vector_width, DataIteratorT, KeysIteratorT, WeightT, IdxT>,
                        data,
                        leading_dimension,
                        labels,
                        weights,
                        rows,
                        columns,
                        words_per_key,
                        sums);
  };
  constexpr bool pointer_data = std::is_same_v<DataIteratorT, const float*> ||
                                std::is_same_v<DataIteratorT, float*>;
  if constexpr (pointer_data) {
    if (columns % 4 == 0 && leading_dimension % 4 == 0 && raft::is_aligned(data, 16)) {
      launch(std::integral_constant<int, 4>{});
      return;
    }
  }
  launch(std::integral_constant<int, 1>{});
}

constexpr int kShortLowWarps = 4;
constexpr int kShortLowThreads = kShortLowWarps * WarpSize;
constexpr int kShortLowVector = 4;

template <int ColumnLanes, bool Vectorized, typename DataIteratorT, typename KeysIteratorT>
RAFT_KERNEL __launch_bounds__(kShortLowThreads, 2)
  rrbk_short_low_kernel(DataIteratorT data,
                        int64_t ld,
                        KeysIteratorT labels,
                        int rows,
                        int columns,
                        int keys,
                        int stripe_rows,
                        float* sums,
                        bool reset)
{
  constexpr auto kMask = 0xffffffffu;
  constexpr int kRowGroups = WarpSize / (2 * ColumnLanes);
  constexpr int kTileColumns = ColumnLanes * kShortLowVector;
  extern __shared__ __align__(16) unsigned char rrbk_short_low_storage[];
  __shared__ float partial[kShortLowWarps][2][kShortLowVector][ColumnLanes];
  __shared__ unsigned present[kShortLowWarps];

  const int warp = threadIdx.x / WarpSize;
  const int lane = laneId();
  const int first_key = blockIdx.y * 2;
  const int first_row = warp * stripe_rows;
  const auto earlier_lanes = (1u << lane) - 1u;
  auto* list = reinterpret_cast<uint16_t*>(rrbk_short_low_storage) + first_row;
  int left = 0;
  int right = 0;

  // Each warp writes one stable list from each end of its stripe. A row can match at
  // most one key, which keeps both lists within the stripe for every key distribution.
  for (int base = first_row; base < first_row + stripe_rows && base < rows; base += WarpSize) {
    const int row = base + lane;
    const auto label = row < rows ? static_cast<unsigned>(labels[row]) : ~0u;
    const auto local_key = label - static_cast<unsigned>(first_key);
    const unsigned left_mask = __ballot_sync(kMask, local_key == 0);
    const unsigned right_mask = __ballot_sync(kMask, local_key == 1 && first_key + 1 < keys);
    if (local_key == 0) {
      list[left + __popc(left_mask & earlier_lanes)] = static_cast<uint16_t>(row);
    }
    if (local_key == 1 && first_key + 1 < keys) {
      const int index = right + __popc(right_mask & earlier_lanes);
      list[stripe_rows - 1 - index] = static_cast<uint16_t>(row);
    }
    left += __popc(left_mask);
    right += __popc(right_mask);
  }
  __syncwarp(kMask);

  const int column_lane = lane % ColumnLanes;
  const int group = lane / ColumnLanes;
  const int key_slot = group % 2;
  const int row_group = group / 2;
  const int column = blockIdx.x * kTileColumns + column_lane * kShortLowVector;
  const int count = key_slot == 0 ? left : right;
  float acc[2][kShortLowVector]{};
  for (int position = row_group; position < count; position += 2 * kRowGroups) {
    float values[2][kShortLowVector];
    const bool two = position + kRowGroups < count;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if (u != 0 && !two) { continue; }
      const auto rank = position + u * kRowGroups;
      const int index = key_slot == 0 ? rank : stripe_rows - 1 - rank;
      const auto at = static_cast<int64_t>(list[index]) * ld + column;
      if constexpr (Vectorized) {
        rrbk_load<kShortLowVector>(data, at, column < columns, values[u]);
      } else {
#pragma unroll
        for (int c = 0; c < kShortLowVector; ++c) {
          values[u][c] = column + c < columns ? static_cast<float>(data[at + c]) : 0.0f;
        }
      }
    }
#pragma unroll
    for (int c = 0; c < kShortLowVector; ++c) {
      acc[0][c] = __fadd_rn(acc[0][c], values[0][c]);
      if (two) { acc[1][c] = __fadd_rn(acc[1][c], values[1][c]); }
    }
  }

#pragma unroll
  for (int c = 0; c < kShortLowVector; ++c) {
    float value = __fadd_rn(acc[0][c], acc[1][c]);
#pragma unroll
    for (int step = WarpSize / 2; step >= 2 * ColumnLanes; step /= 2) {
      value = __fadd_rn(value, __shfl_down_sync(kMask, value, step));
    }
    if (row_group == 0) { partial[warp][key_slot][c][column_lane] = value; }
  }
  if (lane == 0) { present[warp] = static_cast<unsigned>(left != 0) | ((right != 0) << 1); }
  __syncthreads();

  const int key = first_key + key_slot;
  if (warp != 0 || row_group != 0 || key >= keys) { return; }
  const unsigned warp_flags = present[0] | present[1] | present[2] | present[3];
  if (!reset && (warp_flags & (1u << key_slot)) == 0) { return; }
#pragma unroll
  for (int c = 0; c < kShortLowVector; ++c) {
    if (column + c >= columns) { continue; }
    const float low = __fadd_rn(partial[0][key_slot][c][column_lane],
                               partial[1][key_slot][c][column_lane]);
    const float high = __fadd_rn(partial[2][key_slot][c][column_lane],
                                partial[3][key_slot][c][column_lane]);
    const int output = key * columns + column + c;
    const float old = reset ? 0.0f : sums[output];
    sums[output] = __fadd_rn(old, __fadd_rn(low, high));
  }
}

template <typename DataIteratorT, typename KeysIteratorT, typename WeightT, typename SumsT>
bool rrbk_try_short_low(DataIteratorT data,
                       int64_t ld,
                       KeysIteratorT labels,
                       const WeightT* weights,
                       int64_t rows,
                       int64_t columns,
                       int64_t keys,
                       SumsT* sums,
                       cudaStream_t stream,
                       bool dry_run,
                       bool reset)
{
  if constexpr (!std::is_same_v<SumsT, float>) {
    return false;
  } else {
    if (weights != nullptr || rows < 512 || rows > 8192 || columns < 24 || columns > 128 ||
        keys < 128 || keys > 640 || rows * keys > 4 * 1024 * 1024 || ld < columns ||
        ld > (std::numeric_limits<int64_t>::max() - (columns - 1)) / (rows - 1)) {
      return false;
    }
    const auto stripe_rows = static_cast<int>(ceildiv<int64_t>(rows, kShortLowThreads) * WarpSize);
    const auto shared = static_cast<size_t>(stripe_rows) * kShortLowWarps * sizeof(uint16_t);
    auto launch = [&]<int ColumnLanes, bool Vectorized>() {
      constexpr int tile = ColumnLanes * kShortLowVector;
      raft::launch_kernel({stream, shared, dry_run},
                          dim3(static_cast<unsigned>(ceildiv<int64_t>(columns, tile)),
                               static_cast<unsigned>(ceildiv<int64_t>(keys, 2))),
                          dim3(kShortLowThreads),
                          rrbk_short_low_kernel<ColumnLanes, Vectorized, DataIteratorT, KeysIteratorT>,
                          data, ld, labels, static_cast<int>(rows), static_cast<int>(columns),
                          static_cast<int>(keys), stripe_rows, sums, reset);
    };
    auto aligned_launch = [&]<bool Aligned>() {
      if (columns <= 32) {
        launch.template operator()<4, Aligned>();
      } else if (columns <= 64) {
        launch.template operator()<8, Aligned>();
      } else {
        launch.template operator()<16, Aligned>();
      }
    };
    if constexpr (std::is_same_v<DataIteratorT, const float*> ||
                  std::is_same_v<DataIteratorT, float*>) {
      if (columns % kShortLowVector == 0 && ld % kShortLowVector == 0 && raft::is_aligned(data, 16)) {
        aligned_launch.template operator()<true>();
        return true;
      }
    }
    aligned_launch.template operator()<false>();
    return true;
  }
}

constexpr int kKeyWideWarps = 8;
constexpr int kKeyWideThreads = kKeyWideWarps * WarpSize;
constexpr int kKeyWideValues = 4;
constexpr int kKeyWideColumns = kKeyWideThreads * kKeyWideValues;
constexpr int kKeyWideAhead = 4;

// Replay a nonfinite partial through exact FP32 exponent bins. A finite prior
// output participates before final rounding, including when it cancels overflow.
template <typename DataIt>
__device__ __noinline__ float rrbk_keywide_replay(
  DataIt data, int64_t ld, const uint16_t* ordered, int count, int column, float previous)
{
  // The guarded reduction has at most 4096 rows plus the previous output.
  constexpr rrbk_bins_plan plan{40, 3, 8};
  unsigned long long raw[plan.nbins]{};
  unsigned flags = 0;
  auto add = [&](float value) {
    const unsigned bits = __float_as_uint(value);
    const unsigned exponent = (bits >> 23) & 255u;
    if (exponent == 255u) {
      flags |= rrbk_nonfinite_flags(bits);
    } else {
      const auto fraction = (bits & 0x7fffffu) | (exponent ? 0x800000u : 0u);
      const unsigned bit = (exponent ? exponent - 1 : 0) + plan.off;
      rrbk_compact_put(raw, fraction, bit, (bits >> 31) != 0, plan);
    }
  };
  add(previous);
  for (int i = 0; i < count; ++i) { add(data[static_cast<int64_t>(ordered[i]) * ld + column]); }
  return rrbk_compact_finish_raw(raw, flags, 0.0f, plan);
}

template <bool Vectorized, typename DataIt, typename KeyIt>
RAFT_KERNEL __launch_bounds__(kKeyWideThreads, 2)
  rrbk_keywide_kernel(DataIt data,
                      int64_t ld,
                      KeyIt labels,
                      int rows,
                      int columns,
                      int stripe_rows,
                      float* sums,
                      bool reset)
{
  constexpr unsigned kWarpMask = 0xffffffffu;
  const int key = blockIdx.y;
  const int warp = threadIdx.x / WarpSize;
  const int lane = laneId();
  const int stripe = warp * stripe_rows;
  const int stop = min(stripe + stripe_rows, rows);
  const uint32_t previous_lanes = (1u << lane) - 1u;
  extern __shared__ __align__(16) unsigned char rrbk_keywide_storage[];
  auto* lists = reinterpret_cast<uint16_t*>(rrbk_keywide_storage);
  auto* ordered = lists + kKeyWideWarps * stripe_rows;
  __shared__ uint16_t sizes[kKeyWideWarps];

  int count = 0;
  for (int base = stripe; base < stop; base += WarpSize) {
    const int row = base + lane;
    const bool match = row < stop && static_cast<uint64_t>(labels[row]) == static_cast<uint64_t>(key);
    const uint32_t ballot = __ballot_sync(kWarpMask, match);
    if (match) { lists[stripe + count + __popc(ballot & previous_lanes)] = row; }
    count += __popc(ballot);
  }
  if (lane == 0) { sizes[warp] = count; }
  __syncthreads();

  int first = 0;
  int total = 0;
#pragma unroll
  for (int i = 0; i < kKeyWideWarps; ++i) {
    const int size = sizes[i];
    first += i < warp ? size : 0;
    total += size;
  }
  if (total == 0 && !reset) { return; }
  if (total != 0) {
    // Warps own disjoint intervals of the compact list. Their intervals and the rows
    // within them are both ordered, giving each column the same fixed input sequence.
    for (int pos = lane; pos < count; pos += WarpSize) {
      ordered[first + pos] = lists[stripe + pos];
    }
    __syncthreads();
  }

  const int col = blockIdx.x * kKeyWideColumns + threadIdx.x * (Vectorized ? kKeyWideValues : 1);
  if (col >= columns) { return; }
  constexpr int kColumnStep = Vectorized ? 1 : kKeyWideThreads;
  float acc[kKeyWideAhead][kKeyWideValues]{};
  for (int base = 0; base < total; base += kKeyWideAhead) {
    float values[kKeyWideAhead][kKeyWideValues];
#pragma unroll
    for (int u = 0; u < kKeyWideAhead; ++u) {
      if (base + u >= total) { continue; }
      const auto at = static_cast<int64_t>(ordered[base + u]) * ld + col;
      if constexpr (Vectorized) {
        rrbk_load<kKeyWideValues>(data, at, true, values[u]);
      } else {
#pragma unroll
        for (int c = 0; c < kKeyWideValues; ++c) {
          const int offset = c * kColumnStep;
          values[u][c] = col + offset < columns ? static_cast<float>(data[at + offset]) : 0.0f;
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kKeyWideAhead; ++u) {
      if (base + u >= total) { continue; }
#pragma unroll
      for (int c = 0; c < kKeyWideValues; ++c) {
        acc[u][c] = __fadd_rn(acc[u][c], values[u][c]);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < kKeyWideValues; ++c) {
    const int column = col + c * kColumnStep;
    if (column >= columns) { continue; }
    const float low = __fadd_rn(acc[0][c], acc[1][c]);
    const float high = __fadd_rn(acc[2][c], acc[3][c]);
    const int out = key * columns + column;
    const float initial = reset ? 0.0f : sums[out];
    const float result = __fadd_rn(initial, __fadd_rn(low, high));
    sums[out] = isfinite(result) ? result : rrbk_keywide_replay(data, ld, ordered, total, column, initial);
  }
}

template <typename DataIt, typename KeyIt, typename Weight, typename Sum>
bool rrbk_try_keywide(DataIt data,
                       int64_t ld,
                       KeyIt labels,
                       const Weight* weights,
                       int64_t rows,
                       int64_t columns,
                       int64_t keys,
                       Sum* sums,
                       cudaStream_t stream,
                       bool dry_run,
                       bool reset)
{
  if constexpr (!std::is_same_v<Sum, float>) {
    return false;
  } else {
    if (weights != nullptr || rows < 2048 || rows > 4096 || columns < 512 || columns > 4096 ||
        keys < 128 || keys > 640 || ld < columns ||
        ld > (std::numeric_limits<int64_t>::max() - (columns - 1)) / (rows - 1)) {
      return false;
    }
    const auto stripes = static_cast<int>(ceildiv<int64_t>(rows, kKeyWideThreads) * WarpSize);
    const auto shared = static_cast<size_t>(2 * kKeyWideWarps * stripes) * sizeof(uint16_t);
    auto launch = [&]<bool Vectorized>() {
      raft::launch_kernel({stream, shared, dry_run},
                          dim3(static_cast<unsigned>(ceildiv<int64_t>(columns, kKeyWideColumns)),
                               static_cast<unsigned>(keys)),
                          dim3(kKeyWideThreads),
                          rrbk_keywide_kernel<Vectorized, DataIt, KeyIt>,
                          data, ld, labels, static_cast<int>(rows), static_cast<int>(columns),
                          stripes, sums, reset);
    };
    if constexpr (std::is_same_v<DataIt, const float*> || std::is_same_v<DataIt, float*>) {
      if (columns % kKeyWideValues == 0 && ld % kKeyWideValues == 0 && raft::is_aligned(data, 16)) {
        launch.template operator()<true>();
        return true;
      }
    }
    launch.template operator()<false>();
    return true;
  }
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
          typename IdxT,
          typename Workspace   = rrbk_no_caller_workspace,
          bool TryHotDirectory = true>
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
                             bool reset_sums,
                             Workspace workspace = {})
{
  if (nrows <= 0 || ncols <= 0 || nkeys <= 0) { return; }
  RAFT_EXPECTS(static_cast<uint64_t>(nkeys) <= std::numeric_limits<uint32_t>::max(),
               "Too many keys");
  // IdxT may be unsigned or 32-bit; all paths index with int64_t.
  const int64_t m = nrows, n = ncols, k = nkeys, ld = lda;
  if (rrbk_try_key_panel(d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run, reset_sums)) {
    return;
  }
  // On wide FP32 input, a column-tiled private reduction rereads keys and weights
  // for each tile. The sorted row path amortizes the sort over the full matrix.
  const bool wide_float = std::is_same_v<SumsT, float> && m >= 65'536 && n >= 512 && k <= 128;
  if constexpr (std::is_same_v<SumsT, float> || std::is_same_v<SumsT, double>) {
    if (k <= 100 && n <= 128 && sizeof(SumsT) * k * n <= kPrivSmemBytes / 2) {
      // Leave headroom for the unrolled tail, intermediate indices, and grid stride.
      if (m < (1 << 30) && ld <= (int64_t{1} << 30) / m) {
        rrbk_priv_whole_rows(d_A,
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
        rrbk_priv_whole_rows(d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run, reset_sums);
      }
      return;
    }
  }
  if (!wide_float && rrbk_make_priv_plan<SumsT>(m, n, k).ok) {
    rrbk_priv(d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run, reset_sums);
    return;
  }
  if constexpr (std::is_same_v<SumsT, float>) {
    if constexpr (std::is_same_v<DataIteratorT, const float*> ||
                  std::is_same_v<DataIteratorT, float*>) {
      if (TryHotDirectory || k < rrbk_compact_hotdir::dense_min_keys) {
        if (rrbk_compact_hotdir::try_reduce(
              d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run, reset_sums)) {
          return;
        }
      }
      if (rrbk_fp_two_plane::try_reduce(
            d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run, reset_sums, workspace)) {
        return;
      }
    }
    if (n <= 16 && k * n * rrbk_make_bins_plan(m).nbins * 8 <= kBinsMaxBytes) {
      if (rrbk_try_compact(d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run, reset_sums, workspace)) { return; }
      rrbk_bins(d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run, reset_sums);
      return;
    }
    constexpr bool kIsPlainPointer =
      std::is_same_v<DataIteratorT, const float*> || std::is_same_v<DataIteratorT, float*>;
    if constexpr (kIsPlainPointer) {
      if (rrbk_c64_bounded::eligible(ld, m, n, k, reset_sums)) {
        rrbk_csr<true>(d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run);
        return;
      }
      if (n <= kSegMaxCols && k <= kSegMaxKeys && m <= std::numeric_limits<int>::max() &&
          m < kSegMaxRowsPerKey * k) {
        rrbk_seg(
          static_cast<const float*>(d_A), ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run);
        return;
      }
    }
  }
  constexpr bool kIsDoublePointer =
    std::is_same_v<DataIteratorT, const double*> || std::is_same_v<DataIteratorT, double*>;
  if constexpr (std::is_same_v<SumsT, double> && kIsDoublePointer) {
    if (rrbk_fp64_q52_credit::try_reduce(
          d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run, reset_sums, workspace)) {
      return;
    }
    if (rrbk_fp64_stream_wrap::try_reduce(
          d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run, reset_sums, workspace)) {
      return;
    }
    if (rrbk_add52_three_limb::try_reduce(static_cast<const double*>(d_A),
                                         ld, d_keys, d_weights, m, n, k, d_sums, st,
                                         reset_sums, dry_run, workspace)) {
      return;
    }
    if (rrbk_c16_modular::try_reduce(static_cast<const double*>(d_A), ld, d_keys, d_weights,
                                     m, n, k, d_sums, st, reset_sums, dry_run)) {
      return;
    }
    if (rrbk_certified54::try_reduce(static_cast<const double*>(d_A),
                                     ld,
                                     d_keys,
                                     d_weights,
                                     m,
                                     n,
                                     k,
                                     d_sums,
                                     st,
                                     reset_sums,
                                     dry_run, workspace)) {
      return;
    }
    if (rrbk_fixed_residual::try_reduce(static_cast<const double*>(d_A), ld, d_keys, d_weights,
          m, n, k, d_sums, st, reset_sums, dry_run)) { return; }
    if (rrbk_bucket::try_reduce(
          static_cast<const double*>(d_A), ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run)) {
      return;
    }
  }
  if constexpr (std::is_same_v<SumsT, float>) {
    if (rrbk_use_bitmap(m, n, k)) {
      rrbk_bitmap(d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run);
      return;
    }
  }
  rrbk_csr(d_A, ld, d_keys, d_weights, m, n, k, d_sums, st, dry_run);
}

template <typename SumsT, typename Index>
std::size_t rrbk_output_bytes(Index ncols, Index nkeys)
{
  if (ncols <= 0 || nkeys <= 0) { return 0; }
  const auto columns = static_cast<uint64_t>(ncols);
  const auto keys = static_cast<uint64_t>(nkeys);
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
          typename IdxT,
          typename Workspace = rrbk_no_caller_workspace>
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
                        bool dry_run = false,
                        Workspace workspace = {})
{
  static_assert(
    !is_floating_point_v<WeightT> ||
      (is_floating_point_v<SumsT> && sizeof(WeightT) <= sizeof(SumsT)),
    "Floating weight type is broader than the sum type. Instead of silently casting down the "
    "weight precision, we throw an error here.");

  const auto output_bytes = reset_sums ? rrbk_output_bytes<SumsT>(ncols, nkeys) : 0;

  if (rrbk_try_keywide(d_A, static_cast<int64_t>(lda), d_keys, d_weights,
                       static_cast<int64_t>(nrows), static_cast<int64_t>(ncols),
                       static_cast<int64_t>(nkeys), d_sums, stream, dry_run, reset_sums)) {
    return;
  }

  if (rrbk_try_short_low(d_A, static_cast<int64_t>(lda), d_keys, d_weights,
                         static_cast<int64_t>(nrows), static_cast<int64_t>(ncols),
                         static_cast<int64_t>(nkeys), d_sums, stream, dry_run, reset_sums)) {
    return;
  }

  if (rrbk_try_short_grouped(d_A,
                             static_cast<int64_t>(lda),
                             d_keys,
                             d_weights,
                             static_cast<int64_t>(nrows),
                             static_cast<int64_t>(ncols),
                             static_cast<int64_t>(nkeys),
                             d_sums,
                             stream,
                             dry_run,
                             reset_sums)) {
    return;
  }
  if constexpr (std::is_same_v<SumsT, float> && (std::is_same_v<DataIteratorT, const float*> ||
                                                 std::is_same_v<DataIteratorT, float*>)) {
    const int64_t m = nrows, n = ncols, k = nkeys, ld = lda;
    // The directory writes all output cells, including empty cells and exact replay.
    // A refusal leaves the output untouched. Do not repeat its allocations below.
    if (rrbk_compact_hotdir::try_tagged<64, 8>(
          d_A, ld, d_keys, d_weights, m, n, k, d_sums, stream, dry_run, reset_sums)) {
      return;
    }
    if (n == 16 && k >= rrbk_compact_hotdir::dense_min_keys &&
        rrbk_compact_hotdir::try_reduce<true>(
          d_A, ld, d_keys, d_weights, m, n, k, d_sums, stream, dry_run, reset_sums)) {
      return;
    }
    if (n == 4 && k >= 8192 &&
        rrbk_fp_two_plane::try_sampled(
          d_A, ld, d_keys, d_weights, m, n, k, d_sums, stream, dry_run, reset_sums, workspace)) {
      return;
    }
    if (reset_sums && m >= 262144 && m <= (1 << 20) && k >= 768 && k <= 10000 &&
        ((n == 4 && k < 8192) || (n == 1 && k >= 8192)) && ld >= n &&
        ld <= (INT64_MAX / int64_t{sizeof(float)} - n) / m) {
      // The fused finish writes every output, including keys without input rows.
      if (n == 1) {
        rrbk_compact_launch<1, true>(
          d_A, ld, d_keys, d_weights, m, k, d_sums, stream, dry_run, true, workspace);
      } else {
        rrbk_compact_launch<4, true>(
          d_A, ld, d_keys, d_weights, m, k, d_sums, stream, dry_run, true);
      }
      return;
    }
  }
  if constexpr (std::is_same_v<SumsT, double> &&
                (std::is_same_v<DataIteratorT, const double*> || std::is_same_v<DataIteratorT, double*>)) {
    const int64_t m = nrows, n = ncols, k = nkeys, ld = lda;
    const bool narrow = (n == 4 && k >= 768 && k <= 1536) || (n == 1 && k >= 8192 && k <= 12288);
    // On these unweighted shapes, initialize the modular output and its carry
    // storage together. The exact fallback also writes every output on reset.
    if (narrow && d_weights == nullptr && !rrbk_make_priv_plan<double>(m, n, k).ok &&
        rrbk_fp64_stream_wrap::try_reduce(
          d_A, ld, d_keys, d_weights, m, n, k, d_sums, stream, dry_run, reset_sums, workspace, true)) {
      return;
    }
  }
  if (!dry_run && output_bytes != 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(d_sums, 0, output_bytes, stream));
  }

  if constexpr (std::is_same_v<SumsT, double> &&
                (std::is_same_v<DataIteratorT, const double*> ||
                 std::is_same_v<DataIteratorT, double*>)) {
    if (rrbk_fp64_c16_indexed::try_reduce(
          d_A, lda, d_keys, d_weights, nrows, ncols, nkeys, d_sums, stream, dry_run,
          reset_sums, workspace)) {
      return;
    }
  }

  (void)d_keys_char;
  sum_rows_by_keyrowmajor<DataIteratorT, KeysIteratorT, WeightT, SumsT, IdxT, Workspace, false>(
    d_A,
    lda,
    d_keys,
    d_weights,
    nrows,
    ncols,
    nkeys,
    d_sums,
    stream,
    dry_run,
    reset_sums,
    workspace);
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
