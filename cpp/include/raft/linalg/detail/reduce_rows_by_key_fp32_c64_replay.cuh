/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_fp32_c64_bounded.cuh"
#include "reduce_rows_by_key_fp32_exact.cuh"

#include <cuda/atomic>

namespace raft::linalg::detail::rrbk_c64_bounded {

constexpr unsigned light_group = 1;
constexpr unsigned heavy_rows  = 1024;
constexpr unsigned heavy_tile  = 512;
static_assert(heavy_rows > heavy_tile);

template <typename Index>
DI unsigned key_at(const Index* offsets, unsigned keys, unsigned row)
{
  // Find the first key with a strictly later end. Empty keys are skipped.
  unsigned lo = 0, hi = keys;
  while (lo < hi) {
    const auto mid = lo + (hi - lo) / 2;
    if (static_cast<unsigned>(offsets[mid + 1]) <= row) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

struct replay_mask {
  unsigned low, high;

  DI bool any() const { return (low | high) != 0; }
  DI bool contains(unsigned col) const { return (col < 32 ? low : high) & (1u << (col % 32)); }
};

DI replay_mask read_mask(const unsigned* marked, unsigned key)
{
  return {marked[2 * key], marked[2 * key + 1]};
}

template <typename Weight>
DI void bin_rows(const float* data,
                 int64_t stride,
                 const Weight* weights,
                 const uint32_t* ids,
                 unsigned begin,
                 unsigned end,
                 replay_mask marked,
                 word* bins,
                 rrbk_bins_plan plan)
{
  const unsigned words = columns * plan.nbins;
  for (unsigned x = threadIdx.x; x < words; x += blockDim.x) {
    bins[x] = 0;
  }
  __syncthreads();
  const unsigned col = threadIdx.x % columns;
  if (marked.contains(col)) {
    for (unsigned p = begin + threadIdx.x / columns; p < end; p += blockDim.x / columns) {
      const auto row = ids[p];
      float pval     = data[int64_t{row} * stride + col];
      if (weights) { pval = __fmul_rn(pval, static_cast<float>(weights[row])); }
      rrbk_add_bin(pval,
                   bins + col,
                   static_cast<unsigned>(columns),
                   static_cast<unsigned*>(nullptr),
                   col,
                   plan);
    }
  }
  __syncthreads();
}

DI void write_replay(const word* bins, replay_mask marked, rrbk_bins_plan plan, float* output)
{
  const unsigned col = threadIdx.x;
  if (col >= columns || !marked.contains(col)) { return; }
  word raw[16]{};
  for (int bin = 0; bin < plan.nbins - 1; ++bin) {
    raw[bin] = bins[bin * columns + col];
  }
  const auto top      = bins[(plan.nbins - 1) * columns + col];
  raw[plan.nbins - 1] = static_cast<word>(static_cast<long long>(top) >> 3);
  output[col]         = rrbk_compact_finish_raw(raw, top & 7u, 0.0f, plan);
}

template <typename Weight, typename Index>
DI void replay_heavy(const float* data,
                     int64_t stride,
                     const Weight* weights,
                     const uint32_t* ids,
                     const Index* offsets,
                     unsigned key,
                     unsigned tile_begin,
                     unsigned tile_end,
                     const unsigned* marked,
                     unsigned* completed,
                     word* heavy_bins,
                     word* bins,
                     unsigned& last,
                     rrbk_bins_plan plan,
                     float* output)
{
  const auto begin = static_cast<unsigned>(offsets[key]);
  const auto end   = static_cast<unsigned>(offsets[key + 1]);
  if (end - begin < heavy_rows) { return; }
  const auto mask = read_mask(marked, key);
  if (!mask.any()) { return; }
  bin_rows(
    data, stride, weights, ids, max(begin, tile_begin), min(end, tile_end), mask, bins, plan);

  // ceil(begin / heavy_rows) names a boundary in [begin, end), even if
  // begin is already aligned. Disjoint heavy ranges cannot share that slot.
  const auto slot      = (begin + heavy_rows - 1) / heavy_rows;
  const unsigned words = columns * plan.nbins;
  auto* total          = heavy_bins + slot * words;
  for (unsigned x = threadIdx.x; x < words; x += blockDim.x) {
    auto value = bins[x];
    if (x >= words - columns) {
      const auto special = value & word{7};
      if (special) { atomicOr(total + x, special); }
      value &= ~word{7};
    }
    // Numeric top terms are multiples of eight, so the addition commutes
    // with the separate OR of classification bits. The bin plan bounds
    // the full signed sum and its prefixes, including the shifted top bin.
    if (value) { atomicAdd(total + x, value); }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const auto pieces = (end - 1) / heavy_tile - begin / heavy_tile + 1;
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(completed[slot]);
    last = counter.fetch_add(1, cuda::memory_order_acq_rel) == pieces - 1;
  }
  __syncthreads();
  // The last CTA acquires its predecessors' contributions through the
  // counter, then publishes that acquire to the lanes that round the bins.
  if (last) { write_replay(total, mask, plan, output + key * columns); }
  __syncthreads();
}

template <typename Weight, typename Index>
RAFT_KERNEL compact_replay(const float* data,
                           int64_t stride,
                           const Weight* weights,
                           const uint32_t* ids,
                           const Index* offsets,
                           unsigned keys,
                           const unsigned* marked,
                           unsigned* completed,
                           word* heavy_bins,
                           rrbk_bins_plan plan,
                           float* output)
{
  extern __shared__ word bins[];
  const auto light_blocks = (keys + light_group - 1) / light_group;
  if (blockIdx.x < light_blocks) {
    __shared__ replay_mask masks[light_group];
    const unsigned first = blockIdx.x * light_group;
    if (threadIdx.x < light_group) {
      const auto key     = first + threadIdx.x;
      masks[threadIdx.x] = key < keys && offsets[key + 1] - offsets[key] < heavy_rows
                             ? read_mask(marked, key)
                             : replay_mask{0, 0};
    }
    if (!__syncthreads_or(threadIdx.x < light_group && masks[threadIdx.x].any())) { return; }
    for (unsigned i = 0; i < light_group; ++i) {
      const auto mask = masks[i];
      if (!mask.any()) { continue; }
      const auto key = first + i;
      bin_rows(data, stride, weights, ids, offsets[key], offsets[key + 1], mask, bins, plan);
      write_replay(bins, mask, plan, output + key * columns);
      __syncthreads();
    }
    return;
  }

  const unsigned begin = (blockIdx.x - light_blocks) * heavy_tile;
  const auto end       = min(begin + heavy_tile, static_cast<unsigned>(offsets[keys]));
  if (begin >= end) { return; }
  __shared__ unsigned first, final, last;
  if (threadIdx.x == 0) {
    first = key_at(offsets, keys, begin);
    final = key_at(offsets, keys, end - 1);
  }
  __syncthreads();
  // A heavy key is longer than a tile. The only heavy intersections
  // therefore belong to the key at the first or the last sorted row.
  replay_heavy(data,
               stride,
               weights,
               ids,
               offsets,
               first,
               begin,
               end,
               marked,
               completed,
               heavy_bins,
               bins,
               last,
               plan,
               output);
  if (final != first) {
    replay_heavy(data,
                 stride,
                 weights,
                 ids,
                 offsets,
                 final,
                 begin,
                 end,
                 marked,
                 completed,
                 heavy_bins,
                 bins,
                 last,
                 plan,
                 output);
  }
}

}  // namespace raft::linalg::detail::rrbk_c64_bounded
