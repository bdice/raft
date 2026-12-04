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

template <bool Weighted, typename KeyIt, typename Weight>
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
      planes[g]          = dense ? (row / 2) & (dense - 1) : row & (replicas - 1);
      const float x      = valid ? data[static_cast<int64_t>(row) * stride + col] : 0.0f;
      products[g]        = Weighted && valid ? __fmul_rn(x, static_cast<float>(weights[row])) : x;
    }
#pragma unroll
    for (unsigned g = 0; g < groups; ++g) {
      const auto key = keys_group[g], slot = slots[g], cell = cells[g];
      const auto col      = cell % columns;
      auto* target        = dense ? base + planes[g] * key_count * columns + cell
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

RAFT_KERNEL finish(const unsigned long long* base,
                   const unsigned long long* hot,
                   const unsigned* heads,
                   const unsigned* tags,
                   const rrbk_compact_node* cold,
                   unsigned cells,
                   rrbk_bins_plan plan,
                   float* sums)
{
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells) { return; }
  const unsigned head = heads[i];
  if (head & kCompactOverflow) { return; }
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
  rrbk_compact_finish_cell(i, total, head, cold, low_exponent, plan, sums, sums[i]);
}

template <typename KeyIt, typename Weight>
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
  bool full_replicas           = k >= 8192;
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
  RAFT_CUDA_TRY(cudaMemsetAsync(base, 0, metadata, stream));
  raft::launch_kernel(
    stream, dim3(1), dim3(threads), select<KeyIt>, keys, n, k, full_replicas, tags);

  const auto blocks = std::min(8192u, ceildiv(n * columns, unsigned{threads}));
  auto launch       = [&]<bool Weighted>() {
    raft::launch_kernel(stream,
                        dim3(blocks),
                        dim3(threads),
                        scatter<Weighted, KeyIt, Weight>,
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
  if (weights != nullptr) {
    launch.template operator()<true>();
  } else {
    launch.template operator()<false>();
  }

  const auto plan   = rrbk_make_bins_plan(rows);
  const auto cheads = static_cast<const unsigned*>(heads);
  raft::launch_kernel(stream,
                      dim3(ceildiv(cells, unsigned{threads})),
                      dim3(threads),
                      finish,
                      static_cast<const unsigned long long*>(base),
                      static_cast<const unsigned long long*>(hot),
                      cheads,
                      static_cast<const unsigned*>(tags),
                      static_cast<const rrbk_compact_node*>(cold),
                      cells,
                      plan,
                      sums);
  constexpr unsigned band_keys = 16;
  const auto shared            = 2 * columns * band_keys * plan.nbins * sizeof(unsigned long long);
  raft::launch_kernel(
    {stream, shared, false},
    dim3(ceildiv(k, unsigned{band_keys})),
    dim3(threads),
    rrbk_compact_overflow_kernel<columns, const float*, KeyIt, Weight, int64_t, band_keys>,
    data,
    stride,
    keys,
    weights,
    rows,
    k,
    cheads,
    plan,
    sums,
    nullptr);
  return true;
}

}  // namespace raft::linalg::detail::rrbk_compact_hotdir
