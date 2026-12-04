/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_fp32_exact.cuh"

#include <raft/core/detail/macros.hpp>

#include <cuda/atomic>

#include <cstddef>
#include <type_traits>

namespace raft::linalg::detail {

// Common-exponent products share one integer counter per output and replica.
// Outliers enter a bounded list. An exhausted list selects exact binning for that output.
constexpr unsigned kCompactOverflow         = 0x80000000u;
constexpr unsigned kCompactIndexMask        = 0xffffu;
constexpr unsigned kCompactMaxColdPerOutput = 64u;

struct rrbk_compact_node {
  unsigned bits;
  unsigned next;
};

DI unsigned rrbk_compact_alloc(unsigned* total)
{
  const unsigned lanes = __activemask();
  const int leader     = __ffs(lanes) - 1;
  const int lane       = threadIdx.x & 31;
  unsigned base        = 0;
  if (lane == leader) { base = atomicAdd(total, __popc(lanes)); }
  base = __shfl_sync(lanes, base, leader);
  return base + __popc(lanes & ((1u << lane) - 1u)) + 1u;
}

DI void rrbk_compact_push(unsigned bits,
                          unsigned* packed_head,
                          unsigned* total,
                          rrbk_compact_node* nodes,
                          unsigned capacity)
{
  cuda::atomic_ref<unsigned, cuda::thread_scope_device> head(*packed_head);
  auto previous = head.load(cuda::memory_order_relaxed);
  if (previous & kCompactOverflow) { return; }
  if ((previous >> 16) >= kCompactMaxColdPerOutput) {
    head.fetch_or(kCompactOverflow, cuda::memory_order_relaxed);
    return;
  }
  const unsigned slot = rrbk_compact_alloc(total);
  if (slot > capacity) {
    head.fetch_or(kCompactOverflow, cuda::memory_order_relaxed);
    return;
  }
  for (;;) {
    if (previous & kCompactOverflow) { return; }
    const unsigned size = previous >> 16;
    if (size >= kCompactMaxColdPerOutput) {
      head.fetch_or(kCompactOverflow, cuda::memory_order_relaxed);
      return;
    }
    nodes[slot - 1]     = {bits, previous & kCompactIndexMask};
    const unsigned next = ((size + 1u) << 16) | slot;
    // Only the later finish kernel reads node contents. Concurrent appenders
    // inspect the previous index alone and never dereference another node.
    if (head.compare_exchange_weak(previous, next, cuda::memory_order_relaxed)) { return; }
  }
}

// Add a magnitude in units of 2^(bit - off - 149) to the raw exponent bins.
// At most one digit per limb is added. A nonzero hot aggregate replaces at
// least one input product, so it cannot increase the bound on limb traffic.
DI void rrbk_compact_put(unsigned long long* raw,
                         unsigned long long magnitude,
                         int bit,
                         bool negative,
                         rrbk_bins_plan plan)
{
  int limb  = bit / plan.bw;
  int shift = bit % plan.bw;
  while (magnitude != 0) {
    const int count  = plan.bw - shift;
    const auto digit = (magnitude & ((1ull << count) - 1ull)) << shift;
    raw[limb++] += negative ? 0ull - digit : digit;
    magnitude >>= count;
    shift = 0;
  }
}

DI void rrbk_compact_finish_cell(unsigned i,
                                 unsigned long long total,
                                 unsigned head,
                                 const rrbk_compact_node* cold,
                                 int low_exponent,
                                 rrbk_bins_plan plan,
                                 float* sums,
                                 float previous)
{
  const auto value     = static_cast<long long>(total);
  unsigned next        = head & kCompactIndexMask;
  if (next == 0) {
    // For the selected exponent band both the unit and the product are normal
    // (or zero). This power of two cannot introduce a second rounding.
    const float scale = __uint_as_float(static_cast<unsigned>(low_exponent - 23) << 23);
    if (isfinite(previous)) { sums[i] = previous + __ll2float_rn(value) * scale; }
    return;
  }
  unsigned long long raw[16]{};
  rrbk_compact_put(
    raw, value < 0 ? 0ull - total : total, low_exponent - 1 + plan.off, value < 0, plan);
  unsigned flags = 0;
  do {
    const auto node         = cold[next - 1];
    const unsigned exponent = (node.bits >> 23) & 0xffu;
    if (exponent == 0xffu) {
      flags |= rrbk_nonfinite_flags(node.bits);
    } else {
      const unsigned mantissa = (node.bits & 0x7fffffu) | (exponent == 0 ? 0u : 0x800000u);
      const int bit           = static_cast<int>(exponent == 0 ? 1u : exponent) - 1 + plan.off;
      rrbk_compact_put(raw, mantissa, bit, (node.bits >> 31) != 0, plan);
    }
    next = node.next;
  } while (next != 0);
  sums[i] = rrbk_compact_finish_raw(raw, flags, previous, plan);
}

// A finish functor owns the clean-cell accumulator layout and the initial
// value used on replay. The null policy leaves the separate finish in charge.
struct rrbk_compact_reset_data {
  const unsigned long long* words;
  const rrbk_compact_node* cold;
  unsigned replicas;
  int low_exponent;

  DI static float initial(const float*, unsigned) { return 0.0f; }

  DI void operator()(
    unsigned i, unsigned cells, unsigned head, rrbk_bins_plan plan, float* sums) const
  {
    unsigned long long total = 0;
    for (unsigned r = 0; r < replicas; ++r) {
      total += words[r * cells + i];
    }
    rrbk_compact_finish_cell(i, total, head, cold, low_exponent, plan, sums, initial(sums, i));
  }
};

// Overflowed lists are discarded in their entirety. One fixed CTA examines
// each key band. It recomputes only outputs marked overflowed from all rows
// using two exact shared-memory replicas, and never needs a global rescan
// per individual key or an input-sized temporary allocation.
template <int Cols,
          typename DataIt,
          typename KeyIt,
          typename Weight,
          typename I,
          unsigned BandKeys = 64,
          class Finish      = std::nullptr_t>
RAFT_KERNEL rrbk_compact_overflow_kernel(DataIt data,
                                         I stride,
                                         KeyIt keys,
                                         const Weight* weights,
                                         I rows,
                                         unsigned key_count,
                                         const unsigned* heads,
                                         rrbk_bins_plan plan,
                                         float* sums,
                                         Finish finish)
{
  constexpr unsigned locals   = Cols * BandKeys;
  const unsigned key_begin    = blockIdx.x * BandKeys;
  const unsigned output_begin = key_begin * Cols;
  const unsigned limit        = min(locals, (key_count - key_begin) * Cols);
  const unsigned t            = threadIdx.x;
  __shared__ unsigned flags[locals];
  const unsigned out  = output_begin + t;
  const unsigned head = t < limit ? heads[out] : 0;
  const bool overflow = (head & kCompactOverflow) != 0;
  if (t < locals) { flags[t] = overflow; }
  if constexpr (!std::is_same_v<Finish, std::nullptr_t>) {
    if (t < limit && !overflow) { finish(out, key_count * Cols, head, plan, sums); }
  }
  if (__syncthreads_or(overflow) == 0) { return; }

  extern __shared__ __align__(16) unsigned char rrbk_compact_overflow_storage[];
  auto* bins           = reinterpret_cast<unsigned long long*>(rrbk_compact_overflow_storage);
  const unsigned plane = locals * plan.nbins;
  for (unsigned i = t; i < 2 * plane; i += blockDim.x) {
    bins[i] = 0;
  }
  __syncthreads();
  auto* private_bins = bins + ((t / 32u) & 1u) * plane;
  for (unsigned index = t; index < rows * Cols; index += blockDim.x) {
    const I row       = index / Cols;
    const auto offset = static_cast<uint64_t>(keys[row]) - key_begin;
    if (offset >= limit / Cols) { continue; }
    const auto key        = static_cast<unsigned>(offset);
    const unsigned col    = index % Cols;
    const unsigned output = key * Cols + col;
    if (!flags[output]) { continue; }
    const float weight = weights != nullptr ? static_cast<float>(weights[row]) : 1.0f;
    const float x      = __fmul_rn(static_cast<float>(data[row * stride + col]), weight);
    rrbk_add_bin(x, private_bins + output, locals, static_cast<unsigned*>(nullptr), output, plan);
  }
  __syncthreads();
  if (!overflow) { return; }
  unsigned long long raw[16];
  for (int i = 0; i < plan.nbins - 1; ++i) {
    const unsigned ix = i * locals + t;
    raw[i]            = bins[ix] + bins[plane + ix];
  }
  const unsigned last = (plan.nbins - 1) * locals + t;
  const auto first    = bins[last];
  const auto second   = bins[plane + last];
  raw[plan.nbins - 1] = static_cast<unsigned long long>((static_cast<long long>(first) >> 3) +
                                                        (static_cast<long long>(second) >> 3));
  float previous;
  if constexpr (std::is_same_v<Finish, std::nullptr_t>) {
    previous = sums[out];
  } else {
    previous = finish.initial(sums, out);
  }
  sums[out] = rrbk_compact_finish_raw(raw, (first | second) & 7u, previous, plan);
}

}  // namespace raft::linalg::detail
