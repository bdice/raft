/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_fixed_residual.cuh"

#include <raft/core/detail/macros.hpp>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_buffer.hpp>

#include <cub/block/block_load.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace raft::linalg::detail::rrbk_bucket {

// A fixed epoch is the whole eligible input. Larger inputs stay on the existing CSR path.
// The generous cap bounds every CUB index, every grid size and the worst-case scratch even
// when all rows have one key. Neither the epoch nor the floating-point tree depends on the GPU.
constexpr int kMaxRows                  = 4'000'000;
constexpr int kMinKeys                  = 512;
constexpr int kMaxKeys                  = 65'536;
constexpr int kFineBits                 = 7;
constexpr int kLocalRadixBits           = 4;
constexpr int kFineKeys                 = 1 << kFineBits;
constexpr int kThreads                  = 128;
constexpr int kItems                    = 8;
constexpr int kTileRows                 = kThreads * kItems;
constexpr int kMaxBuckets               = kMaxKeys / kFineKeys;
constexpr int kSetupThreads             = 256;
constexpr int kCountsPerThread          = (kMaxBuckets + kSetupThreads) / kSetupThreads;
constexpr std::size_t kScratchAlignment = 256;

constexpr int divide_up(int n, int d) { return n / d + (n % d != 0); }

struct plan {
  int rows;
  int keys;
  int buckets;
  int max_tiles;
  int row_bits;
  uint32_t row_mask;
  int sort_end_bit;
};

inline bool make_plan(int64_t lda, int64_t rows, int64_t cols, int64_t keys, plan& result)
{
  if (rows <= 0 || rows > kMaxRows || keys < kMinKeys || keys > kMaxKeys ||
      (cols != 1 && cols != 4) || lda < cols) {
    return false;
  }
  if (rows > 1 && lda > (std::numeric_limits<int64_t>::max() - (cols - 1)) / (rows - 1)) {
    return false;
  }
  const auto n      = static_cast<int>(rows);
  const auto k      = static_cast<int>(keys);
  const int buckets = divide_up(k, kFineKeys);
  int row_bits      = 0;
  while ((uint64_t{1} << row_bits) < static_cast<uint64_t>(n)) {
    ++row_bits;
  }
  int coarse_bits = 0;
  while ((uint64_t{1} << coarse_bits) < static_cast<uint64_t>(buckets)) {
    ++coarse_bits;
  }
  const int sort_end_bit = row_bits + coarse_bits;
  if (sort_end_bit > std::numeric_limits<uint32_t>::digits) { return false; }
  const auto row_mask = static_cast<uint32_t>((uint64_t{1} << row_bits) - 1);
  // Sum of ceil(bucket_rows / tile_rows) <= ceil(total_rows / tile_rows) + buckets.
  result = {n, k, buckets, divide_up(n, kTileRows) + buckets, row_bits, row_mask, sort_end_bit};
  return true;
}

template <typename KeyIt>
RAFT_KERNEL make_sort_input(KeyIt input, int rows, int row_bits, uint32_t* packed_rows)
{
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) {
    const auto bucket = static_cast<uint32_t>(input[row]) >> kFineBits;
    packed_rows[row]  = (bucket << row_bits) | static_cast<uint32_t>(row);
  }
}

// One CTA can locate every coarse boundary and scan all tile counts, including the final
// sentinel. BlockScan sees counts in logical bucket order, including zeros for empty buckets.
static __global__ void build_bucket_plan(
  const uint32_t* packed_rows, int rows, int row_bits, int buckets, int* starts,
  int* tile_starts, unsigned* extreme, unsigned extreme_words)
{
  for (unsigned word = threadIdx.x; word < extreme_words; word += blockDim.x) {
    extreme[word] = 0;
  }
  using scan_t = cub::BlockScan<int, kSetupThreads>;
  __shared__ typename scan_t::TempStorage scan_storage;
  __shared__ int boundaries[kMaxBuckets + 1];
  const int first_bucket = threadIdx.x * kCountsPerThread;
#pragma unroll
  for (int item = 0; item < kCountsPerThread; ++item) {
    const int bucket = first_bucket + item;
    if (bucket <= buckets) {
      int lo = 0;
      int hi = rows;
      while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if ((packed_rows[mid] >> row_bits) < static_cast<uint32_t>(bucket)) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      boundaries[bucket] = lo;
      starts[bucket]     = lo;
    }
  }
  __syncthreads();
  int counts[kCountsPerThread];
  int offsets[kCountsPerThread];
#pragma unroll
  for (int item = 0; item < kCountsPerThread; ++item) {
    const int bucket = first_bucket + item;
    const int size   = bucket < buckets ? boundaries[bucket + 1] - boundaries[bucket] : 0;
    counts[item]     = size / kTileRows + (size % kTileRows != 0);
  }
  scan_t(scan_storage).ExclusiveSum(counts, offsets);
#pragma unroll
  for (int item = 0; item < kCountsPerThread; ++item) {
    const int bucket = first_bucket + item;
    if (bucket <= buckets) { tile_starts[bucket] = offsets[item]; }
  }
}

__device__ __forceinline__ void add_or_mark(double* sums,
                                                        unsigned* extreme,
                                                        int output,
                                                        double delta)
{
  const double sum = __dadd_rn(sums[output], delta);
  // IEEE arithmetic cannot produce a finite prefix after an infinity or
  // NaN has entered this chain. Checking once here catches both tile
  // and merge overflows without touching the normal reduction tree.
  if (rrbk_exact_double::magnitude(sum) >= rrbk_exact_double::kInfinity) {
    rrbk_exact_double::mark_fallback(extreme, output);
  } else {
    sums[output] = sum;
  }
}

// Fixed lane-to-row order. In the four-column case, neighboring lanes access the
// four values from the same row. Works with padded lda and unaligned inputs.
template <int Columns, bool Weighted, typename Weight, typename KeyIt>
RAFT_KERNEL bucket_tile_reduce(const double* matrix,
                               int64_t lda,
                               const Weight* weights,
                               KeyIt input_keys,
                               const uint32_t* packed_rows,
                               uint32_t row_mask,
                               const int* starts,
                               const int* tile_starts,
                               int key_count,
                               int buckets,
                               double* partials,
                               uint8_t* present,
                               unsigned* extreme,
                               double* sums)
{
  const int tile = blockIdx.x;
  if (tile >= tile_starts[buckets]) { return; }
  __shared__ int chosen_bucket;
  if (threadIdx.x == 0) {
    int lo = 0;
    int hi = buckets;
    while (lo < hi) {
      const int mid = lo + (hi - lo) / 2;
      if (tile_starts[mid + 1] <= tile) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    chosen_bucket = lo;
  }
  __syncthreads();
  const int bucket    = chosen_bucket;
  const int first     = starts[bucket] + (tile - tile_starts[bucket]) * kTileRows;
  const int remaining = starts[bucket + 1] - first;
  const int size      = remaining < kTileRows ? remaining : kTileRows;

  using load_t = cub::BlockLoad<uint32_t, kThreads, kItems, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
  using sort_t = cub::BlockRadixSort<uint32_t, kThreads, kItems, uint32_t, kLocalRadixBits>;
  __shared__ union {
    typename load_t::TempStorage load;
    typename sort_t::TempStorage sort;
  } tmp;
  __shared__ uint32_t tile_keys[kTileRows];
  __shared__ uint32_t tile_rows[kTileRows];
  __shared__ int key_begin[kFineKeys];
  __shared__ int key_end[kFineKeys];
  for (int key = threadIdx.x; key < kFineKeys; key += kThreads) {
    key_begin[key] = 0;
    key_end[key]   = 0;
  }

  // The coarser sort moved one word per row. Recover fine keys from the input here.
  uint32_t local_keys[kItems], local_rows[kItems];
  load_t(tmp.load).Load(packed_rows + first, local_rows, size, uint32_t{0});
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int position = threadIdx.x * kItems + item;
    const auto row     = local_rows[item] & row_mask;
    local_rows[item]   = row;
    // The stable sort leaves padded copies of the maximum key behind its real rows.
    local_keys[item] = position < size ? static_cast<uint32_t>(input_keys[row]) & (kFineKeys - 1)
                                       : static_cast<uint32_t>(kFineKeys - 1);
  }
  __syncthreads();
  sort_t(tmp.sort).SortBlockedToStriped(local_keys, local_rows, 0, kFineBits);
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int position  = threadIdx.x + kThreads * item;
    tile_keys[position] = local_keys[item] & (kFineKeys - 1);
    tile_rows[position] = local_rows[item];
  }
  __syncthreads();
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int position = threadIdx.x + kThreads * item;
    if (position < size) {
      const uint32_t key = tile_keys[position];
      if (position == 0 || tile_keys[position - 1] != key) { key_begin[key] = position; }
      if (position + 1 == size || tile_keys[position + 1] != key) { key_end[key] = position + 1; }
    }
  }
  __syncthreads();

  constexpr int kGroup    = Columns == 1 ? 8 : 16;
  constexpr int kRowLanes = kGroup / Columns;
  const int lane          = threadIdx.x & 31;
  const int lane_in_group = lane % kGroup;
  const int column        = lane_in_group % Columns;
  const int row_lane      = lane_in_group / Columns;
  const unsigned mask     = ((1u << kGroup) - 1u) << (lane - lane_in_group);
  const bool single_tile  = tile_starts[bucket + 1] - tile_starts[bucket] == 1;
  for (int local_key = threadIdx.x / kGroup; local_key < kFineKeys;
       local_key += kThreads / kGroup) {
    const int key = bucket * kFineKeys + local_key;
    if (key >= key_count) { break; }
    const int begin = key_begin[local_key];
    const int end   = key_end[local_key];
    const int slot  = tile * kFineKeys + local_key;
    if (begin == end) {
      if (!single_tile && lane_in_group == 0) { present[slot] = 0; }
      continue;
    }
    double sum = 0;
    unsigned exceptional = 0;
    for (int position = begin + row_lane; position < end; position += kRowLanes) {
      const uint32_t row = tile_rows[position];
      const double value = matrix[static_cast<int64_t>(row) * lda + column];
      double weight = 1.0;
      if constexpr (Weighted) {
        weight = static_cast<double>(weights[row]);
        exceptional |= rrbk_exact_double::maybe_exact_product(value, weight);
      }
      sum = __fma_rn(value, weight, sum);
    }
    for (int delta = kGroup / 2; delta >= Columns; delta /= 2) {
      sum = __dadd_rn(sum, __shfl_down_sync(mask, sum, delta, kGroup));
      if constexpr (Weighted) {
        exceptional |= __shfl_down_sync(mask, exceptional, delta, kGroup);
      }
    }
    if (row_lane == 0) {
      if constexpr (Weighted) {
        if (exceptional != 0) {
          rrbk_exact_double::mark_fallback(extreme, key * Columns + column);
        }
      }
      if (single_tile) {
        const int output = key * Columns + column;
        if (exceptional == 0) { add_or_mark(sums, extreme, output, sum); }
      } else {
        if (column == 0) { present[slot] = 1; }
        partials[slot * Columns + column] = sum;
      }
    }
  }
}

// Each output has one writer. Skip empty partials and empty keys, so accumulation mode
// does not change a pre-existing signed zero for an absent key. The submission stream
// orders publication of all tile partials before this merge.
template <int Columns>
RAFT_KERNEL bucket_tile_merge(const int* tile_starts,
                              int keys,
                              const double* partials,
                              const uint8_t* present,
                              unsigned* extreme,
                              double* sums)
{
  constexpr int kGroup    = Columns == 1 ? 8 : 16;
  constexpr int kRowLanes = kGroup / Columns;
  const int key           = (blockIdx.x * blockDim.x + threadIdx.x) / kGroup;
  if (key >= keys) { return; }
  const int bucket = key >> kFineBits;
  const int first  = tile_starts[bucket];
  const int end    = tile_starts[bucket + 1];
  if (end - first <= 1) { return; }
  const int lane          = threadIdx.x & 31;
  const int lane_in_group = lane % kGroup;
  const int column        = lane_in_group % Columns;
  const int row_lane      = lane_in_group / Columns;
  const unsigned mask     = ((1u << kGroup) - 1u) << (lane - lane_in_group);
  double sum              = 0;
  unsigned any            = 0;
  for (int tile = first + row_lane; tile < end; tile += kRowLanes) {
    const int slot = tile * kFineKeys + (key & (kFineKeys - 1));
    if (present[slot] != 0) {
      any = 1;
      sum = __dadd_rn(sum, partials[slot * Columns + column]);
    }
  }
  for (int delta = kGroup / 2; delta >= Columns; delta /= 2) {
    sum = __dadd_rn(sum, __shfl_down_sync(mask, sum, delta, kGroup));
    any |= __shfl_down_sync(mask, any, delta, kGroup);
  }
  if (row_lane == 0 && any != 0) {
    const int output = key * Columns + column;
    if (!rrbk_exact_double::marked(extreme, output)) {
      add_or_mark(sums, extreme, output, sum);
    }
  }
}

// Call only after the caller's output reset policy. Keys are preconditioned to [0, nkeys),
// like the existing RAFT reduction. A false return leaves output unchanged and lets the
// caller select CSR. Dry runs allocate identical scratch without issuing GPU kernels.
template <typename KeyIt, typename Weight>
bool try_reduce(const double* matrix,
                int64_t lda,
                KeyIt input_keys,
                const Weight* weights,
                int64_t rows,
                int64_t cols,
                int64_t keys,
                double* sums,
                cudaStream_t stream,
                bool dry_run = false)
{
  plan shape;
  if (!make_plan(lda, rows, cols, keys, shape)) { return false; }

  cub::DoubleBuffer<uint32_t> packed_buffers(nullptr, nullptr);
  std::size_t sort_bytes = 0;
  // DeviceRadixSort is stable over the selected bit range. Equal coarse keys therefore
  // keep input row order even though their lower row-index bits differ.
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortKeys(
    nullptr, sort_bytes, packed_buffers, shape.rows, shape.row_bits, shape.sort_end_bit, stream));

  // The shape caps bound these products well below SIZE_MAX. Preserve the allocator's
  // alignment for every array and for CUB's temp buffer within this single allocation.
  std::size_t bytes = 0;
  auto reserve      = [&](std::size_t count) {
    const auto offset = raft::alignTo<std::size_t>(bytes, kScratchAlignment);
    bytes             = offset + count;
    return offset;
  };
  const auto row_bytes          = sizeof(uint32_t) * static_cast<std::size_t>(shape.rows);
  const auto bound_bytes        = sizeof(int) * static_cast<std::size_t>(shape.buckets + 1);
  const auto slots              = static_cast<std::size_t>(shape.max_tiles) * kFineKeys;
  const auto packed_offset      = reserve(row_bytes);
  const auto alternate_offset   = reserve(row_bytes);
  const auto starts_offset      = reserve(bound_bytes);
  const auto tile_starts_offset = reserve(bound_bytes);
  const auto partials_offset    = reserve(sizeof(double) * slots * static_cast<std::size_t>(cols));
  const auto present_offset     = reserve(sizeof(uint8_t) * slots);
  const auto temp_offset        = reserve(sort_bytes);
  const auto extreme_words    = divide_up(shape.keys * static_cast<int>(cols), 32);
  const auto extreme_offset   = reserve(sizeof(unsigned) * static_cast<std::size_t>(extreme_words));
  rmm::device_buffer storage(bytes, stream);
  if (dry_run) { return true; }

  auto* scratch        = static_cast<char*>(storage.data());
  auto* packed_rows    = reinterpret_cast<uint32_t*>(scratch + packed_offset);
  auto* alternate_rows = reinterpret_cast<uint32_t*>(scratch + alternate_offset);
  auto* starts         = reinterpret_cast<int*>(scratch + starts_offset);
  auto* tile_starts    = reinterpret_cast<int*>(scratch + tile_starts_offset);
  auto* partials       = reinterpret_cast<double*>(scratch + partials_offset);
  auto* present        = reinterpret_cast<uint8_t*>(scratch + present_offset);
  auto* extreme        = reinterpret_cast<unsigned*>(scratch + extreme_offset);
  packed_buffers       = cub::DoubleBuffer<uint32_t>(packed_rows, alternate_rows);
  make_sort_input<<<divide_up(shape.rows, 256), 256, 0, stream>>>(
    input_keys, shape.rows, shape.row_bits, packed_buffers.Current());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortKeys(scratch + temp_offset,
                                               sort_bytes,
                                               packed_buffers,
                                               shape.rows,
                                               shape.row_bits,
                                               shape.sort_end_bit,
                                               stream));
  build_bucket_plan<<<1, kSetupThreads, 0, stream>>>(
    packed_buffers.Current(), shape.rows, shape.row_bits, shape.buckets, starts, tile_starts,
    extreme, extreme_words);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  auto launch = [&]<int Columns, bool Weighted>() {
    bucket_tile_reduce<Columns, Weighted><<<shape.max_tiles, kThreads, 0, stream>>>(matrix,
                                                                          lda,
                                                                          weights,
                                                                          input_keys,
                                                                          packed_buffers.Current(),
                                                                          shape.row_mask,
                                                                          starts,
                                                                          tile_starts,
                                                                          shape.keys,
                                                                          shape.buckets,
                                                                          partials,
                                                                          present,
                                                                          extreme,
                                                                          sums);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    constexpr int kGroup = Columns == 1 ? 8 : 16;
    bucket_tile_merge<Columns><<<divide_up(shape.keys * kGroup, kThreads), kThreads, 0, stream>>>(
      tile_starts, shape.keys, partials, present, extreme, sums);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    constexpr int band_cells = Weighted ? rrbk_fixed_residual::kWeightedFinishCells
                                        : rrbk_fixed_residual::kFinishCells;
    constexpr int band = band_cells / Columns;
    rrbk_fixed_residual::finish<false, Columns, Weighted, true>
      <<<divide_up(shape.keys, band), rrbk_fixed_residual::kFinishThreads, 0, stream>>>(
        matrix, lda, input_keys, weights, shape.rows, shape.keys, nullptr, nullptr, nullptr,
        extreme, sums);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  };
  if (weights == nullptr) {
    if (cols == 1) { launch.template operator()<1, false>(); }
    else { launch.template operator()<4, false>(); }
  } else if (cols == 1) {
    launch.template operator()<1, true>();
  } else {
    launch.template operator()<4, true>();
  }
  return true;
}

}  // namespace raft::linalg::detail::rrbk_bucket
