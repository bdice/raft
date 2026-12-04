/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_compact_common.cuh"
#include "reduce_rows_by_key_scratch.cuh"

#include <raft/util/kernel_launch.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace raft::linalg::detail::rrbk_compact_hotdir {

constexpr unsigned columns  = 16;
constexpr unsigned buckets  = 256;
constexpr unsigned replicas = 8;
constexpr unsigned samples  = 2048;
constexpr unsigned min_hits = 4;
constexpr unsigned threads  = 256;
constexpr unsigned min_keys = 768;
constexpr unsigned max_keys = 12288;
constexpr unsigned dense_min_keys = 8192;
constexpr unsigned max_rows = 1u << 20;
constexpr int low_exponent  = 109;  // The smallest normal binade on q41.

DI unsigned bucket(unsigned key) { return (key * 0x9e3779b1u) >> 24; }

template <typename KeyIt>
RAFT_KERNEL select(
  KeyIt keys, unsigned rows, unsigned key_count, bool full_replicas, unsigned* tags)
{
  __shared__ unsigned sampled[samples];
  __shared__ unsigned first[buckets];
  __shared__ unsigned hits[buckets];
  const unsigned tid = threadIdx.x;
  first[tid]         = samples;
  hits[tid]          = 0;
  __syncthreads();
  for (unsigned i = tid; i < samples; i += threads) {
    // The midpoint numerator fits uint32 at the row cap.
    const unsigned row = ((2 * i + 1) * rows) / (2 * samples);
    const auto label   = static_cast<uint64_t>(keys[row]);
    const unsigned key = label < key_count ? static_cast<unsigned>(label) : key_count;
    sampled[i]         = key;
    if (key < key_count) { atomicMin(first + bucket(key), i); }
  }
  __syncthreads();
  for (unsigned i = tid; i < samples; i += threads) {
    const unsigned key   = sampled[i];
    const unsigned peers = __match_any_sync(0xffffffffu, key);
    if (key < key_count && (tid % WarpSize) == __ffs(peers) - 1) {
      const unsigned slot   = bucket(key);
      const unsigned winner = first[slot];
      if (winner < samples && sampled[winner] == key) { atomicAdd(hits + slot, __popc(peers)); }
    }
  }
  __syncthreads();
  // key_count cannot match a valid key. A collision changes placement only.
  tags[tid] = hits[tid] >= min_hits ? sampled[first[tid]] : key_count;
  const unsigned concentrated = __syncthreads_count(hits[tid] >= 16);
  if (tid == 0) { tags[buckets] = full_replicas ? (concentrated ? replicas : 2u) : 0u; }
}

template <class KeyIt>
RAFT_KERNEL initialize_dense(KeyIt keys,
                             unsigned rows,
                             unsigned key_count,
                             unsigned cells,
                             unsigned* tags,
                             unsigned long long* base,
                             unsigned* heads)
{
  // Every block runs the same probe, so the number of planes it clears
  // agrees with the value published by block zero, without a grid barrier.
  const unsigned t      = threadIdx.x;
  const unsigned row    = ((2 * t + 1) * rows) / (2 * threads);
  const auto raw        = static_cast<uint64_t>(keys[row]);
  const unsigned key    = raw < key_count ? static_cast<unsigned>(raw) : key_count;
  const unsigned peers  = __match_any_sync(0xffffffffu, key);
  const int repeated    = __syncthreads_count(key != key_count && __popc(peers) >= 3);
  const unsigned planes = repeated >= 8 ? replicas : 2u;
  if (blockIdx.x == 0 && t == 0) { tags[buckets] = planes; }

  const unsigned step = blockDim.x * gridDim.x;
  for (unsigned i = blockIdx.x * blockDim.x + t; i < planes * cells; i += step) {
    base[i] = 0;
  }
  for (unsigned i = blockIdx.x * blockDim.x + t; i <= cells; i += step) {
    heads[i] = 0;
  }
}

template <bool Weighted, bool DenseLinear, typename KeyIt, typename Weight>
RAFT_KERNEL scatter(const float* data,
                    int64_t stride,
                    KeyIt keys,
                    const Weight* weights,
                    unsigned rows,
                    unsigned key_count,
                    const unsigned* tags,
                    unsigned long long* base,
                    unsigned long long* hot,
                    unsigned* heads,
                    unsigned* count,
                    rrbk_compact_node* cold)
{
  constexpr unsigned groups = 4;
  const unsigned dense      = tags[buckets];
  const unsigned items = rows * columns;
  const unsigned step       = groups * blockDim.x * gridDim.x;
  for (unsigned start = groups * blockIdx.x * blockDim.x + threadIdx.x; start < items;
       start += step) {
    unsigned cells[groups], slots[groups], planes[groups], keys_group[groups];
    float products[groups];
#pragma unroll
    for (unsigned g = 0; g < groups; ++g) {
      const auto i       = start + g * blockDim.x;
      const unsigned row = i / columns;
      const unsigned col = i % columns;
      const auto label   = i < items ? static_cast<uint64_t>(keys[row]) : uint64_t{key_count};
      const bool valid   = label < key_count;
      const unsigned key = valid ? static_cast<unsigned>(label) : 0;
      keys_group[g]      = key;
      cells[g]           = key * columns + col;
      slots[g]           = bucket(key);
      planes[g]          = (DenseLinear || dense) ? (row / 2) & (dense - 1) : row & (replicas - 1);
      const float x =
        valid ? (DenseLinear ? data[i] : data[static_cast<int64_t>(row) * stride + col]) : 0.0f;
      products[g]        = Weighted && valid ? __fmul_rn(x, static_cast<float>(weights[row])) : x;
    }
#pragma unroll
    for (unsigned g = 0; g < groups; ++g) {
      const auto key = keys_group[g], slot = slots[g], cell = cells[g];
      const auto col      = cell % columns;
      auto* target        = (DenseLinear || dense) ? base + planes[g] * key_count * columns + cell
                            : tags[slot] == key ? hot + (slot * replicas + planes[g]) * columns + col
                                                : base + cell;
      const float product = products[g];
      const unsigned bits = __float_as_uint(product);
      const unsigned mag  = bits & 0x7fffffffu;
      if (mag == 0) { continue; }
      const int exponent      = mag >> 23;
      const unsigned mantissa = (bits & 0x7fffffu) | 0x800000u;
      unsigned long long units;
      if (exponent >= low_exponent && exponent <= 127) {
        units = static_cast<unsigned long long>(mantissa) << (exponent - low_exponent);
      } else if (exponent < low_exponent && exponent + 23 >= low_exponent &&
                 (mantissa & ((1u << ((low_exponent - exponent) & 31)) - 1u)) == 0) {
        units = mantissa >> (low_exponent - exponent);
      } else {
        rrbk_compact_push(bits, heads + cell, count, cold, kCompactIndexMask);
        continue;
      }
      // A hot contribution has magnitude below 2. All prefixes, and the merged
      // sum, therefore have magnitude below 2^62 q41 units at the row cap.
      atomicAdd(target, (bits >> 31) ? 0ull - units : units);
    }
  }
}

static __global__ void clear_active(unsigned long long* words,
                         unsigned* heads,
                         const unsigned* tags,
                         unsigned cells)
{
  // select publishes the layout first. Scatter and finish can only read
  // these planes. Clear the list heads and their adjacent slot counter.
  const unsigned dense  = tags[buckets];
  const unsigned active = dense ? dense * cells : cells + buckets * replicas * columns;
  const unsigned step   = gridDim.x * blockDim.x;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < active; i += step) {
    words[i] = 0;
  }
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i <= cells; i += step) {
    heads[i] = 0;
  }
}

template <bool Overwrite>
struct directory_finish {
  const unsigned long long* base;
  const unsigned long long* hot;
  const unsigned* tags;
  const rrbk_compact_node* cold;

  DI static float initial(const float* sums, unsigned i)
  {
    if constexpr (Overwrite) { return 0.0f; }
    return sums[i];
  }

  DI void operator()(
    unsigned i, unsigned cells, unsigned head, rrbk_bins_plan plan, float* sums) const
  {
    const unsigned key       = i / columns;
    const unsigned slot      = bucket(key);
    unsigned long long total = 0;
    const unsigned dense     = tags[buckets];
    if (dense) {
      for (unsigned r = 0; r < dense; ++r) {
        total += base[r * cells + i];
      }
    } else if (tags[slot] == key) {
      const auto* from = hot + slot * replicas * columns + i % columns;
#pragma unroll
      for (unsigned r = 0; r < replicas; ++r) {
        total += from[r * columns];
      }
    } else {
      total = base[i];
    }
    rrbk_compact_finish_cell(i, total, head, cold, low_exponent, plan, sums, initial(sums, i));
  }
};

static __global__ void finish_directory(directory_finish<false> finish,
                             const unsigned* heads,
                             unsigned cells,
                             rrbk_bins_plan plan,
                             float* sums)
{
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells) { return; }
  const unsigned head = heads[i];
  if ((head & kCompactOverflow) == 0) { finish(i, cells, head, plan, sums); }
}

template <bool Overwrite = false, typename KeyIt, typename Weight>
bool try_reduce(const float* data,
                int64_t stride,
                KeyIt keys,
                const Weight* weights,
                int64_t rows,
                int64_t cols,
                int64_t keys_count,
                float* sums,
                cudaStream_t stream,
                bool dry_run,
                bool reset_sums)
{
  constexpr auto max_offset = std::numeric_limits<int64_t>::max() / sizeof(float);
  if (!reset_sums || cols != columns || keys_count < min_keys || keys_count > max_keys ||
      rows < 262144 || rows > max_rows || stride < cols ||
      stride > (static_cast<int64_t>(max_offset) - cols) / rows) {
    return false;
  }
  const auto n = static_cast<unsigned>(rows), k = static_cast<unsigned>(keys_count);
  const unsigned cells         = k * columns;
  bool full_replicas           = k >= dense_min_keys;
  std::size_t word_count = 0, metadata = 0;
  const std::size_t tags_size = (buckets + 1) * sizeof(unsigned);
  std::optional<rrbk_scratch_buffer> scratch;
  auto allocate = [&] {
    word_count = full_replicas ? cells * replicas : cells + buckets * replicas * columns;
    metadata   = word_count * sizeof(unsigned long long) + (cells + 1u) * sizeof(unsigned);
    scratch.emplace(
      metadata + tags_size + kCompactIndexMask * sizeof(rrbk_compact_node), stream, !dry_run);
  };
  try {
    allocate();
  } catch (rmm::bad_alloc const&) {
    if (!full_replicas) { return false; }
    // The sampled hot directory uses less space and computes the same integer sums.
    full_replicas = false;
    try {
      allocate();
    } catch (rmm::bad_alloc const&) {
      return false;
    }
  }
  if (dry_run) { return true; }
  auto* base  = static_cast<unsigned long long*>(scratch->data());
  auto* hot   = base + cells;
  auto* heads = reinterpret_cast<unsigned*>(base + word_count);
  auto* count = heads + cells;
  auto* tags  = count + 1;
  auto* cold  = reinterpret_cast<rrbk_compact_node*>(tags + buckets + 1);
  if (Overwrite && full_replicas) {
    raft::launch_kernel(stream,
                        dim3(256),
                        dim3(threads),
                        initialize_dense<KeyIt>,
                        keys,
                        n,
                        k,
                        cells,
                        tags,
                        base,
                        heads);
  } else {
    // Internal callers and smaller public C16 retain the original initialization.
    if constexpr (!Overwrite) { RAFT_CUDA_TRY(cudaMemsetAsync(base, 0, metadata, stream)); }
    raft::launch_kernel(
      stream, dim3(1), dim3(threads), select<KeyIt>, keys, n, k, full_replicas, tags);
    if constexpr (Overwrite) {
      raft::launch_kernel(stream,
                          dim3(512),
                          dim3(threads),
                          clear_active,
                          base,
                          heads,
                          static_cast<const unsigned*>(tags),
                          cells);
    }
  }

  const auto blocks = std::min(8192u, ceildiv(n * columns, unsigned{threads}));
  auto launch       = [&]<bool Weighted, bool DenseLinear>() {
    raft::launch_kernel(stream,
                        dim3(blocks),
                        dim3(threads),
                        scatter<Weighted, DenseLinear, KeyIt, Weight>,
                        data,
                        stride,
                        keys,
                        weights,
                        n,
                        k,
                        tags,
                        base,
                        hot,
                        heads,
                        count,
                        cold);
  };
  if (Overwrite && full_replicas && stride == columns) {
    if (weights != nullptr) {
      launch.template operator()<true, true>();
    } else {
      launch.template operator()<false, true>();
    }
  } else {
    if (weights != nullptr) {
      launch.template operator()<true, false>();
    } else {
      launch.template operator()<false, false>();
    }
  }

  const auto plan              = rrbk_make_bins_plan(rows);
  constexpr unsigned band_keys = 16;
  const auto shared            = 2 * columns * band_keys * plan.nbins * sizeof(unsigned long long);
  const auto cheads = static_cast<const unsigned*>(heads);
  const directory_finish<Overwrite> finish{base, hot, tags, cold};
  auto launch_finish = [&]<class Finish>(Finish operation) {
    raft::launch_kernel({stream, shared, false},
                        dim3(ceildiv(k, band_keys)),
                        dim3(threads),
                        rrbk_compact_overflow_kernel<columns,
                                                     const float*,
                                                     KeyIt,
                                                     Weight,
                                                     int64_t,
                                                     band_keys,
                                                     Finish>,
                        data,
                        stride,
                        keys,
                        weights,
                        rows,
                        k,
                        cheads,
                        plan,
                        sums,
                        operation);
  };
  if constexpr (Overwrite) {
    launch_finish(finish);
  } else {
    raft::launch_kernel(stream,
                        dim3(ceildiv(cells, threads)),
                        dim3(threads),
                        finish_directory,
                        finish,
                        cheads,
                        cells,
                        plan,
                        sums);
    launch_finish(nullptr);
  }
  return true;
}

template <unsigned B, unsigned P, class KeyIt>
RAFT_KERNEL initialize_tagged(KeyIt keys,
                              unsigned rows,
                              unsigned k,
                              unsigned cells,
                              unsigned long long* values,
                              unsigned* heads,
                              unsigned* tags)
{
  // The same second plane holds either one full uniform replica or eight
  // replicas of each tagged skew key. Dispatch proves both layouts fit.
  static_assert(B <= threads && (B & (B - 1)) == 0 && (P & (P - 1)) == 0);
  const unsigned t = threadIdx.x;
  if (blockIdx.x == 0) {
    __shared__ unsigned earliest[B], sample[threads];
    if (t < B) { earliest[t] = threads; }
    // The midpoint numerator is less than 2 * threads * max_rows.
    const unsigned row = ((2 * t + 1) * rows) / (2 * threads);
    const auto raw     = static_cast<uint64_t>(keys[row]);
    const unsigned key = raw < k ? static_cast<unsigned>(raw) : k;
    sample[t]          = key;
    __syncthreads();
    const unsigned peers = __match_any_sync(0xffffffffu, key);
    const unsigned slot  = bucket(key) & (B - 1);
    // Restrict candidates to intra-warp duplicates so a one-off collision cannot displace a hot
    // key.
    if (key < k && __popc(peers) >= 2) { atomicMin(earliest + slot, t); }
    const int heavy = __syncthreads_count(key < k && __popc(peers) >= 3);
    if (t < B) { tags[t] = earliest[t] == threads ? k : sample[earliest[t]]; }
    if (t == 0) { tags[B] = heavy >= 8; }
  }
  const unsigned stride = blockDim.x * gridDim.x, start = blockIdx.x * blockDim.x + t;
  for (unsigned i = start; i < 2 * cells; i += stride) {
    values[i] = 0;
  }
  for (unsigned i = start; i <= cells; i += stride) {
    heads[i] = 0;
  }
}

template <unsigned B,
          unsigned P,
          bool Weighted,
          bool Skew,
          bool DenseLinear,
          typename KeyIt,
          typename Weight>
DI void issue_rows(const float* data,
                   int64_t stride,
                   KeyIt keys,
                   const Weight* weights,
                   unsigned rows,
                   unsigned key_count,
                   const unsigned* tags,
                   unsigned long long* base,
                   unsigned long long* hot,
                   unsigned* heads,
                   unsigned* count,
                   rrbk_compact_node* cold,
                   unsigned capacity)
{
  constexpr unsigned groups = 4;

  const unsigned items = rows * columns;
  const unsigned step  = groups * blockDim.x * gridDim.x;
  for (unsigned start = groups * blockIdx.x * blockDim.x + threadIdx.x; start < items;
       start += step) {
    unsigned cells[groups], slots[groups], planes[groups], keys_group[groups];
    float products[groups];
#pragma unroll
    for (unsigned g = 0; g < groups; ++g) {
      const auto i       = start + g * blockDim.x;
      const unsigned row = i / columns;
      const unsigned col = i % columns;
      const auto label   = i < items ? static_cast<uint64_t>(keys[row]) : uint64_t{key_count};
      const bool valid   = label < key_count;
      const unsigned key = valid ? static_cast<unsigned>(label) : 0;
      keys_group[g]      = key;
      cells[g]           = key * columns + col;
      slots[g]           = bucket(key) & (B - 1);
      planes[g]          = (row / 2) & (Skew ? P - 1 : 1u);
      const float x =
        valid ? (DenseLinear ? data[i] : data[static_cast<int64_t>(row) * stride + col]) : 0.0f;
      products[g] = Weighted && valid ? __fmul_rn(x, static_cast<float>(weights[row])) : x;
    }
#pragma unroll
    for (unsigned g = 0; g < groups; ++g) {
      const auto key = keys_group[g], slot = slots[g], cell = cells[g];
      const auto col = cell % columns;
      auto* target   = base + cell;
      if constexpr (Skew) {
        if (tags[slot] == key) { target = hot + (slot * P + planes[g]) * columns + col; }
      } else {
        target = base + planes[g] * key_count * columns + cell;
      }
      const float product = products[g];
      const unsigned bits = __float_as_uint(product);
      const unsigned mag  = bits & 0x7fffffffu;
      if (mag == 0) { continue; }
      const int exponent      = mag >> 23;
      const unsigned mantissa = (bits & 0x7fffffu) | 0x800000u;
      unsigned long long units;
      if (exponent >= low_exponent && exponent <= 127) {
        units = static_cast<unsigned long long>(mantissa) << (exponent - low_exponent);
      } else if (exponent < low_exponent && exponent + 23 >= low_exponent &&
                 (mantissa & ((1u << ((low_exponent - exponent) & 31)) - 1u)) == 0) {
        units = mantissa >> (low_exponent - exponent);
      } else {
        rrbk_compact_push(bits, heads + cell, count, cold, capacity);
        continue;
      }
      // A hot contribution has magnitude below 2. All prefixes, and the merged
      // sum, therefore have magnitude below 2^62 q41 units at the row cap.
      atomicAdd(target, (bits >> 31) ? 0ull - units : units);
    }
  }
}

template <unsigned B, unsigned P, bool Weighted, bool Linear, class KeyIt, class Weight>
RAFT_KERNEL tagged_scatter(const float* data,
                           int64_t stride,
                           KeyIt keys,
                           const Weight* weights,
                           unsigned rows,
                           unsigned k,
                           const unsigned* tags,
                           unsigned long long* words,
                           unsigned* heads,
                           unsigned* count,
                           rrbk_compact_node* cold,
                           unsigned cap)
{
  auto* second_plane = words + k * columns;
  if (tags[B] == 0) {
    issue_rows<B, P, Weighted, false, Linear>(
      data, stride, keys, weights, rows, k, tags, words, second_plane, heads, count, cold, cap);
  } else {
    issue_rows<B, P, Weighted, true, Linear>(
      data, stride, keys, weights, rows, k, tags, words, second_plane, heads, count, cold, cap);
  }
}
template <unsigned B, unsigned P>
struct tagged_finish {
  const unsigned long long* words;
  const unsigned* tags;
  const rrbk_compact_node* cold;
  DI static float initial(const float*, unsigned) { return 0.0f; }
  DI void operator()(
    unsigned i, unsigned cells, unsigned head, rrbk_bins_plan plan, float* sums) const
  {
    const unsigned key = i / columns, slot = bucket(key) & (B - 1);
    auto total = words[i];
    if (!tags[B]) { total += words[cells + i]; }
    if (tags[B] && tags[slot] == key) {
      total = 0;
      for (unsigned j = 0; j < P; ++j) {
        total += words[cells + (slot * P + j) * columns + i % columns];
      }
    }
    rrbk_compact_finish_cell(i, total, head, cold, low_exponent, plan, sums, 0.0f);
  }
};

template <unsigned B, unsigned P, typename KeyIt, typename Weight>
bool try_tagged(const float* data,
                int64_t stride,
                KeyIt keys,
                const Weight* weights,
                int64_t rows,
                int64_t cols,
                int64_t key_count,
                float* output,
                cudaStream_t stream,
                bool dry,
                bool reset)
{
  if (!reset || cols != columns || key_count < min_keys || key_count > 1536 || rows < 262144 ||
      rows > max_rows || stride < cols ||
      stride > (INT64_MAX / int64_t{sizeof(float)} - cols) / rows) {
    return false;
  }
  const unsigned k = static_cast<unsigned>(key_count), cells = k * columns,
                 n = static_cast<unsigned>(rows);
  static_assert(B * P <= min_keys);
  const auto plan            = rrbk_make_bins_plan(rows);
  const unsigned words_count = 2 * cells;
  const std::size_t used =
    words_count * sizeof(unsigned long long) + (cells + B + 2) * sizeof(unsigned);
  // A full arena marks only its affected cells for exact overflow replay.
  constexpr unsigned cap = 32768;
  static_assert(cap <= kCompactIndexMask);
  static_assert((2 * 1536 * columns) * sizeof(unsigned long long) +
                  (1536 * columns + B + 2) * sizeof(unsigned) + cap * sizeof(rrbk_compact_node) <
                (1u << 20) - 256);
  std::optional<rrbk_scratch_buffer> scratch;
  try {
    scratch.emplace(used + cap * sizeof(rrbk_compact_node), stream, !dry);
  } catch (const rmm::bad_alloc&) {
    return false;
  }
  if (dry) { return true; }
  auto* words = static_cast<unsigned long long*>(scratch->data());
  auto* heads = reinterpret_cast<unsigned*>(words + words_count);
  auto* count = heads + cells;
  auto* tags  = count + 1;
  auto* cold  = reinterpret_cast<rrbk_compact_node*>(tags + B + 1);
  initialize_tagged<B, P><<<128, threads, 0, stream>>>(keys, n, k, cells, words, heads, tags);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  const unsigned blocks = std::min(8192u, ceildiv(n * columns, threads));
  auto launch           = [&]<bool W, bool Linear>() {
    tagged_scatter<B, P, W, Linear><<<blocks, threads, 0, stream>>>(
      data, stride, keys, weights, n, k, tags, words, heads, count, cold, cap);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  };
  if (stride == columns && weights) {
    launch.template operator()<true, true>();
  } else if (weights) {
    launch.template operator()<true, false>();
  } else if (stride == columns) {
    launch.template operator()<false, true>();
  } else {
    launch.template operator()<false, false>();
  }
  constexpr unsigned band = 16;
  const auto shared       = 2 * columns * band * plan.nbins * sizeof(unsigned long long);
  rrbk_compact_overflow_kernel<columns,
                               const float*,
                               KeyIt,
                               Weight,
                               int64_t,
                               band,
                               tagged_finish<B, P>>
    <<<ceildiv(k, band), threads, shared, stream>>>(data,
                                                    stride,
                                                    keys,
                                                    weights,
                                                    rows,
                                                    k,
                                                    heads,
                                                    plan,
                                                    output,
                                                    tagged_finish<B, P>{words, tags, cold});
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  return true;
}

}  // namespace raft::linalg::detail::rrbk_compact_hotdir
