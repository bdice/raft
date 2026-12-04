/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduce_rows_by_key_fixed_residual.cuh"
#include "reduce_rows_by_key_fp64_three_limb.cuh"
#include "reduce_rows_by_key_workspace.cuh"

#include <raft/util/kernel_launch.hpp>

#include <rmm/error.hpp>

#include <cuda/atomic>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace raft::linalg::detail::rrbk_fp64_q52_credit {
namespace exact = rrbk_exact_double;
using exact::digit_t;

constexpr unsigned threads          = 256;
constexpr unsigned shards           = 8;
constexpr unsigned replay_keys      = 32;
constexpr unsigned dense_band_count = 8;
constexpr unsigned max_rows         = 1u << 20;
constexpr int split_bits            = 42;
constexpr digit_t replay_marker     = 0x7ff9000000000001ull;
constexpr digit_t out_of_window     = 1;
constexpr digit_t extended_product  = 2;
constexpr digit_t two               = digit_t{1024} << 52;
constexpr digit_t normal            = digit_t{1} << 52;
constexpr double quantum            = 0x1p-52;

// Each contribution p has q = RN(p * 2^52). The packed credit is a lower
// bound on 64 * (abs(p) - abs(p * 2^52 - q)). It pays for the last rounding
// of the integer sum in finish_one. Acceptance bounds absolute forward error
// by binary64 epsilon times sum(abs(p)). Rejected keys use exact exponent bins.
// A shard owns at most 2^17 rows. Their signed high terms and the signed
// credit each fit their packed fields even when all input labels coincide.
DI void add_word(const void* address, digit_t value)
{
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" : : "l"(address), "l"(value) : "memory");
}

constexpr digit_t broad_window_bit = digit_t{1} << 63;

template <class Keys>
RAFT_KERNEL choose_window(
  const double* input, int64_t stride, Keys labels, unsigned rows, unsigned keys, digit_t* control)
{
  const unsigned i   = threadIdx.x;
  const unsigned row = ((2 * i + 1) * rows) / (2 * blockDim.x);
  const bool valid   = static_cast<uint64_t>(labels[row]) < keys;
  const auto bits = valid ? exact::bits_of(input[static_cast<int64_t>(row) * stride]) : digit_t{0};
  rrbk_add52_three_limb::word_parts parts;
  const bool fits   = rrbk_add52_three_limb::encode(bits, parts);
  const int broad   = __syncthreads_count(valid && (bits & ~exact::kSign) >= two);
  const int outside = __syncthreads_count(valid && !fits);
  // This sampled choice is deterministic. Every unsampled exception still
  // selects full exponent replay for its key.
  if (i == 0) { *control = broad >= 16 && outside <= 2 ? broad_window_bit : 0; }
}

template <bool Weighted, class Keys, class Weight>
RAFT_KERNEL scatter(const double* data,
                    int64_t stride,
                    Keys labels,
                    const Weight* weights,
                    unsigned rows,
                    unsigned keys,
                    double* output,
                    digit_t* private_words,
                    digit_t* certificates,
                    const digit_t* control)
{
  const unsigned first = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned step  = blockDim.x * gridDim.x;
  const unsigned shard = first & (shards - 1);
  if constexpr (!Weighted) {
    if ((*control & broad_window_bit) != 0) {
      for (unsigned row = first; row < rows; row += step) {
        const auto key = static_cast<uint64_t>(labels[row]);
        if (key >= keys) { continue; }
        const auto bits = exact::bits_of(data[static_cast<int64_t>(row) * stride]);
        if ((bits & ~exact::kSign) != 0) {
          rrbk_add52_three_limb::deposit(
            output + key, private_words + key, certificates + key, bits);
        }
      }
      return;
    }
  }
  for (unsigned row = first; row < rows; row += step) {
    const auto label = static_cast<uint64_t>(labels[row]);
    if (label >= keys) { continue; }
    const unsigned key   = static_cast<unsigned>(label);
    const double x       = data[static_cast<int64_t>(row) * stride];
    const double weight  = Weighted ? static_cast<double>(weights[row]) : 1.0;
    const double p       = Weighted ? __dmul_rn(x, weight) : x;
    const auto magnitude = exact::magnitude(p);
    auto* certificate    = certificates + shard * keys + key;
    if (magnitude >= two) {
      const auto flag =
        Weighted && magnitude == exact::kInfinity && exact::needs_exact_product(x, weight, p)
          ? extended_product
          : out_of_window;
      atomicOr(certificate, flag);
      continue;
    }
    if constexpr (Weighted) {
      if (magnitude < normal && exact::needs_exact_product(x, weight, p)) {
        atomicOr(certificate, extended_product);
        continue;
      }
    }
    if (magnitude == 0) { continue; }

    const double scaled = __dmul_rn(p, 0x1p52);
    const auto q        = __double2ll_rn(scaled);
    const auto coarse   = q >> split_bits;
    // Subtraction is exact by Sterbenz, or the rounded integer is zero.
    const double error  = fabs(__dsub_rn(scaled, __ll2double_rn(q)));
    const double margin = __dsub_rd(exact::value_of(magnitude), error);
    const auto credit   = __double2int_rd(__dmul_rn(margin, 64.0));
    const digit_t packed =
      (static_cast<digit_t>(coarse) << 32) + (static_cast<digit_t>(credit) << 2);
    const void* sum = shard == 0 ? static_cast<void*>(output + key)
                                 : static_cast<void*>(private_words + (shard - 1) * keys + key);
    if (q != 0) { add_word(sum, static_cast<digit_t>(q)); }
    add_word(certificate, packed);
  }
}

DI digit_t rounded_units(double result)
{
  const auto bits = exact::bits_of(result);
  if ((bits & ~exact::kSign) == 0) { return 0; }
  const int exponent  = exact::exponent_of(bits) - 1023;
  const auto mantissa = (bits & exact::kFraction) | (digit_t{1} << 52);
  // A nonzero result is on q52 and has magnitude at most 2^21.
  const auto magnitude = exponent < 0 ? mantissa >> -exponent : mantissa << exponent;
  return (bits & exact::kSign) != 0 ? digit_t{0} - magnitude : magnitude;
}

DI double round_quantized(digit_t word, long long coarse)
{
  // Subtracting the coarse checksum modulo 2^64 recovers the complete
  // nonnegative remainder, which is less than 2^62 at the row cap.
  const auto remainder = word - (static_cast<digit_t>(coarse) << split_bits);
  const auto high      = coarse + static_cast<long long>(remainder >> split_bits);
  if (high >= -(1ll << (63 - split_bits)) && high < (1ll << (63 - split_bits))) {
    return __dmul_rn(__ll2double_rn(static_cast<long long>(word)), quantum);
  }
  digit_t digits[3]{remainder & exact::kDigitMask,
                    (remainder >> exact::kDigitBits) +
                      (static_cast<digit_t>(coarse) << (split_bits - exact::kDigitBits)),
                    0};
  return exact::round_bins<3>(digits, 1074 - 52);
}

DI bool finish_one(double* output,
                   const digit_t* private_words,
                   const digit_t* certificates,
                   unsigned keys,
                   unsigned key)
{
  digit_t word     = exact::bits_of(output[key]);
  digit_t flags    = 0;
  long long coarse = 0, credit = 0;
#pragma unroll
  for (unsigned shard = 0; shard < shards; ++shard) {
    const digit_t packed = certificates[shard * keys + key];
    flags |= packed & 3u;
    // Subtract the signed low field before extracting the high field, undoing
    // any borrow from a negative credit. The two low status bits are sticky.
    const auto low  = static_cast<int32_t>(packed) >> 2;
    const auto high = (packed - (static_cast<digit_t>(low) << 2)) >> 32;
    credit += low;
    coarse += static_cast<int32_t>(high);
    if (shard != 0) { word += private_words[(shard - 1) * keys + key]; }
  }
  if (flags == 0 && credit >= 0) {
    const double result   = round_quantized(word, coarse);
    const auto difference = rounded_units(result) - word;
    const auto residual =
      static_cast<long long>(difference) < 0 ? digit_t{0} - difference : difference;
    if (64u * residual <= static_cast<digit_t>(credit)) {
      output[key] = result;
      return true;
    }
  }
  output[key] = exact::value_of(replay_marker);
  return false;
}

DI bool dense_replay(const digit_t* active_bands)
{
  return active_bands != nullptr && __popcll(*active_bands & ~broad_window_bit) >= dense_band_count;
}

template <bool Weighted>
RAFT_KERNEL finish(double* output,
                   const digit_t* private_words,
                   const digit_t* certificates,
                   unsigned keys,
                   digit_t* active_bands,
                   digit_t* dense,
                   unsigned* dense_special,
                   const digit_t* control)
{
  const unsigned key = blockIdx.x * blockDim.x + threadIdx.x;
  bool broad_window  = false;
  if constexpr (!Weighted) {
    cuda::atomic_ref<digit_t, cuda::thread_scope_device> bits(*const_cast<digit_t*>(control));
    broad_window = (bits.load(cuda::memory_order_relaxed) & broad_window_bit) != 0;
  }
  bool rejected = false;
  if (key < keys) {
    if (broad_window) {
      rejected = (private_words[key] & rrbk_add52_three_limb::kReplay) != 0;
      if (rejected) {
        output[key] = exact::value_of(replay_marker);
      } else {
        rrbk_add52_three_limb::finalize_cell(output + key, private_words[key], certificates[key]);
      }
    } else {
      rejected = !finish_one(output, private_words, certificates, keys, key);
    }
  }
  if (active_bands != nullptr) {
    constexpr int dense_bins = Weighted ? exact::kProductBins : exact::kFullBins;
    // A warp owns exactly one fallback band. Its first lane publishes the
    // band if any key was rejected, including an incomplete last band.
    const unsigned mask = __ballot_sync(0xffffffffu, rejected);
    if (mask && threadIdx.x % WarpSize == 0) {
      atomicOr(active_bands, digit_t{1} << (key / replay_keys));
    }
    if (rejected) {
      auto* bins = dense + key * dense_bins;
      for (int bin = 0; bin < dense_bins; ++bin) {
        bins[bin] = 0;
      }
      dense_special[key] = 0;
    }
  }
}

template <bool Weighted, class Keys, class Weight>
RAFT_KERNEL scatter_dense(const double* data,
                          int64_t stride,
                          Keys labels,
                          const Weight* weights,
                          unsigned rows,
                          unsigned keys,
                          const double* output,
                          const digit_t* active_bands,
                          digit_t* dense,
                          unsigned* dense_special)
{
  if (!dense_replay(active_bands)) { return; }
  const unsigned step = blockDim.x * gridDim.x;
  for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < rows; row += step) {
    const auto label = static_cast<uint64_t>(labels[row]);
    if (label >= keys || exact::bits_of(output[label]) != replay_marker) { continue; }
    constexpr int dense_bins = Weighted ? exact::kProductBins : exact::kFullBins;
    auto* bins               = dense + label * dense_bins;
    const double x           = data[static_cast<int64_t>(row) * stride];
    auto add                 = [&](int bin, digit_t term) { atomicAdd(bins + bin, term); };
    unsigned flags;
    if constexpr (Weighted) {
      flags = exact::add_weighted_product(x, static_cast<double>(weights[row]), add);
    } else {
      flags = exact::add_product(exact::bits_of(x), add);
    }
    if (flags != 0) { atomicOr(dense_special + label, flags); }
  }
}

template <bool Weighted, class Keys, class Weight>
RAFT_KERNEL replay(const double* data,
                   int64_t stride,
                   Keys labels,
                   const Weight* weights,
                   unsigned rows,
                   unsigned keys,
                   double* output,
                   const digit_t* active_bands,
                   digit_t* dense,
                   const unsigned* dense_special)
{
  constexpr int bins   = Weighted ? exact::kProductBins : exact::kFullBins;
  constexpr int origin = Weighted ? exact::kProductOrigin : 0;
  const unsigned first = blockIdx.x * replay_keys;
  const unsigned stop  = keys - first;
  const unsigned live  = stop < replay_keys ? stop : replay_keys;
  const unsigned tid   = threadIdx.x;
  const bool selected  = tid < live && exact::bits_of(output[first + tid]) == replay_marker;
  if (dense_replay(active_bands)) {
    if (selected) {
      const unsigned key = first + tid;
      rrbk_fixed_residual::finish_exact<true, bins, origin>(
        output + key, dense + key * bins, dense_special[key]);
    }
    return;
  }
  __shared__ bool pending[replay_keys];
  if (tid < replay_keys) { pending[tid] = selected; }
  if (__syncthreads_or(selected) == 0) { return; }

  __shared__ digit_t digits[replay_keys][bins];
  __shared__ unsigned special[replay_keys];
  for (unsigned i = tid; i < replay_keys * bins; i += blockDim.x) {
    digits[i / bins][i % bins] = 0;
  }
  if (tid < replay_keys) { special[tid] = 0; }
  __syncthreads();
  for (unsigned row = tid; row < rows; row += blockDim.x) {
    const auto key = static_cast<uint64_t>(labels[row]) - first;
    if (key >= live || !pending[key]) { continue; }
    const double x = data[static_cast<int64_t>(row) * stride];
    auto add       = [&](int bin, digit_t delta) { atomicAdd(digits[key] + bin, delta); };
    unsigned flags;
    if constexpr (Weighted) {
      flags = exact::add_weighted_product(x, static_cast<double>(weights[row]), add);
    } else {
      flags = exact::add_product(exact::bits_of(x), add);
    }
    if (flags != 0) { atomicOr(special + key, flags); }
  }
  __syncthreads();
  if (selected) {
    rrbk_fixed_residual::finish_exact<true, bins, origin>(
      output + first + tid, digits[tid], special[tid]);
  }
}

inline std::size_t compact_storage_bytes(int64_t keys)
{
  return (1 + (2 * shards - 1) * static_cast<std::size_t>(keys)) * sizeof(digit_t);
}

inline std::size_t workspace_bytes(
  int64_t stride, int64_t rows, int64_t columns, int64_t keys, bool weighted, bool reset)
{
  constexpr auto max_offset = std::numeric_limits<int64_t>::max() / int64_t{sizeof(double)};
  if (!reset || columns != 1 || rows < 262144 || rows > max_rows || keys < 768 || keys > 1536 ||
      stride <= 0 || stride > max_offset / rows) {
    return 0;
  }
  const auto compact = compact_storage_bytes(keys);
  const auto bins    = weighted ? exact::kProductBins : exact::kFullBins;
  const auto full =
    compact + static_cast<std::size_t>(keys) * (bins * sizeof(digit_t) + sizeof(unsigned));
  constexpr std::size_t cap = 1u << 20;
  return full + rrbk_workspace_alignment - 1 <= cap ? full : compact;
}

template <class Keys, class Weight, class Workspace = rrbk_no_caller_workspace>
bool try_reduce(const double* data,
                int64_t stride,
                Keys labels,
                const Weight* weights,
                int64_t rows,
                int64_t columns,
                int64_t keys_count,
                double* output,
                cudaStream_t stream,
                bool dry_run,
                bool reset,
                Workspace workspace = {})
{
  const auto bytes = workspace_bytes(stride, rows, columns, keys_count, weights != nullptr, reset);
  if (bytes == 0) { return false; }
  const auto n = static_cast<unsigned>(rows), k = static_cast<unsigned>(keys_count);
  auto use_storage = [&](void* memory, bool has_dense) {
    auto* control       = static_cast<digit_t*>(memory);
    auto* active_bands  = has_dense ? control : nullptr;
    auto* private_words = control + 1;
    auto* certs         = private_words + (shards - 1) * k;
    auto* dense         = has_dense ? certs + shards * k : nullptr;
    const auto bins     = weights != nullptr ? exact::kProductBins : exact::kFullBins;
    auto* special = dense != nullptr ? reinterpret_cast<unsigned*>(dense + bins * k) : nullptr;
    const auto clear_bytes = (1 + (2 * shards - 1) * k) * sizeof(digit_t);
    RAFT_CUDA_TRY(cudaMemsetAsync(control, 0, clear_bytes, stream));
    const auto blocks = std::min(8192u, ceildiv(n, unsigned{threads}));
    if (weights == nullptr) {
      raft::launch_kernel(
        stream, dim3(1), dim3(threads), choose_window<Keys>, data, stride, labels, n, k, control);
    }
    auto launch = [&]<bool Weighted>() {
      raft::launch_kernel(stream,
                          dim3(blocks),
                          dim3(threads),
                          scatter<Weighted, Keys, Weight>,
                          data,
                          stride,
                          labels,
                          weights,
                          n,
                          k,
                          output,
                          private_words,
                          certs,
                          static_cast<const digit_t*>(control));
      const auto* sums         = static_cast<const digit_t*>(private_words);
      const auto* certificates = static_cast<const digit_t*>(certs);
      const auto* bands        = static_cast<const digit_t*>(active_bands);
      raft::launch_kernel(stream,
                          dim3(ceildiv(k, unsigned{threads})),
                          dim3(threads),
                          finish<Weighted>,
                          output,
                          sums,
                          certificates,
                          k,
                          active_bands,
                          dense,
                          special,
                          static_cast<const digit_t*>(control));
      if (has_dense) {
        constexpr unsigned dense_blocks = 256;
        raft::launch_kernel(stream,
                            dim3(dense_blocks),
                            dim3(threads),
                            scatter_dense<Weighted, Keys, Weight>,
                            data,
                            stride,
                            labels,
                            weights,
                            n,
                            k,
                            static_cast<const double*>(output),
                            bands,
                            dense,
                            special);
      }
      raft::launch_kernel(stream,
                          dim3(ceildiv(k, unsigned{replay_keys})),
                          dim3(threads),
                          replay<Weighted, Keys, Weight>,
                          data,
                          stride,
                          labels,
                          weights,
                          n,
                          k,
                          output,
                          bands,
                          dense,
                          static_cast<const unsigned*>(special));
    };
    if (weights != nullptr) {
      launch.template operator()<true>();
    } else {
      launch.template operator()<false>();
    }
  };
  const auto compact_bytes = compact_storage_bytes(keys_count);
  try {
    rrbk_with_temporary_storage(bytes, stream, dry_run, workspace, [&](void* memory) {
      use_storage(memory, bytes > compact_bytes);
    });
  } catch (const rmm::bad_alloc&) {
    if (bytes == compact_bytes) { throw; }
    // The cap and the allocator can independently restrict dense replay.
    // The same arithmetic remains available with the original sparse replay.
    rrbk_with_temporary_storage(
      compact_bytes, stream, dry_run, workspace, [&](void* memory) { use_storage(memory, false); });
  }
  return true;
}

}  // namespace raft::linalg::detail::rrbk_fp64_q52_credit
