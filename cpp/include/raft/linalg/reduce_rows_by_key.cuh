/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef __REDUCE_ROWS_BY_KEY
#define __REDUCE_ROWS_BY_KEY

#pragma once

#include "detail/reduce_rows_by_key.cuh"

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_span.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace raft {
namespace linalg {

/**
 Small helper function to convert from int->char and char->int
 Transform ncols*nrows read of int in 2*nrows reads of int + ncols*rows reads of chars
**/
template <typename IteratorT1, typename IteratorT2>
void convert_array(IteratorT1 dst, IteratorT2 src, int n, cudaStream_t st)
{
  detail::convert_array(dst, src, n, st);
}

/**
 * @brief Computes the weighted reduction of matrix rows for each given key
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
 * @param[out] d_keys_char Unused, kept for compatibility (formerly scratch for keys as char)
 * @param[in]  nrows       Number of rows in d_A and d_keys
 * @param[in]  ncols       Number of data columns in d_A
 * @param[in]  nkeys       Number of unique keys in d_keys
 * @param[out] d_sums      Row sums by key (ncols x d_keys)
 * @param[in]  stream      CUDA stream
 * @param[in]  reset_sums  Whether to reset the output sums to zero before reducing
 */
template <typename DataIteratorT,
          typename KeysIteratorT,
          typename WeightT,
          typename SumsT,
          typename IdxT>
void reduce_rows_by_key(const DataIteratorT d_A,
                        IdxT lda,
                        const KeysIteratorT d_keys,
                        const WeightT* d_weights,
                        char* d_keys_char,
                        IdxT nrows,
                        IdxT ncols,
                        IdxT nkeys,
                        SumsT* d_sums,
                        cudaStream_t stream,
                        bool reset_sums = true)
{
  detail::reduce_rows_by_key(
    d_A, lda, d_keys, d_weights, d_keys_char, nrows, ncols, nkeys, d_sums, stream, reset_sums);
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
 * @param      d_keys_char Unused, kept for compatibility (formerly scratch for keys as char)
 * @param[in]  nrows       Number of rows in d_A and d_keys
 * @param[in]  ncols       Number of data columns in d_A
 * @param[in]  nkeys       Number of unique keys in d_keys
 * @param[out] d_sums      Row sums by key (ncols x d_keys)
 * @param[in]  stream      CUDA stream
 * @param[in]  reset_sums  Whether to reset the output sums to zero before reducing
 */
template <typename DataIteratorT, typename KeysIteratorT, typename SumsT, typename IdxT>
void reduce_rows_by_key(const DataIteratorT d_A,
                        IdxT lda,
                        const KeysIteratorT d_keys,
                        char* d_keys_char,
                        IdxT nrows,
                        IdxT ncols,
                        IdxT nkeys,
                        SumsT* d_sums,
                        cudaStream_t stream,
                        bool reset_sums = true)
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
                     reset_sums);
}

/**
 * @brief Estimates caller-workspace capacity from the reduction metadata.
 *
 * Use the same stride, dimensions, weighting and reset mode as the reduction. A nonzero
 * result sizes the workspace-enabled narrow path and includes padding for any byte
 * alignment. Iterator types and pointer alignment may still select an allocator-backed
 * path. Zero means that the metadata has no eligible workspace-enabled narrow path.
 *
 * Currently the eligible paths are selected FP32 and FP64 reset reductions with
 * one or four columns and selected FP64 reductions with sixteen columns.
 * FP32 four-column and FP64 workspace paths require a plain
 * matrix pointer. Other types and shapes may use reduce_rows_by_key_with_workspace
 * with an empty span.
 *
 * @tparam T Unqualified input and output scalar type.
 * @param[in] lda Input row stride in elements.
 * @param[in] nrows Number of input rows.
 * @param[in] ncols Number of input columns.
 * @param[in] nkeys Number of output keys.
 * @param[in] weighted Whether the call has a non-null weight pointer.
 * @param[in] reset_sums Whether the call resets the output.
 * @return Capacity in bytes, or zero when the supplied metadata is ineligible.
 */
template <typename T>
std::size_t reduce_rows_by_key_workspace_size(std::int64_t lda,
                                             std::int64_t nrows,
                                             std::int64_t ncols,
                                             std::int64_t nkeys,
                                             bool weighted = false,
                                             bool reset_sums = true)
{
  std::size_t bytes = 0;
  if constexpr (std::is_same_v<T, float>) {
    if (reset_sums && ncols == 1 && lda >= 1 && nrows >= 2 && nrows <= (int64_t{1} << 24) &&
        nkeys > 100 && nkeys <= 10'000 &&
        !detail::rrbk_make_priv_plan<float>(nrows, ncols, nkeys).ok) {
      bytes = detail::rrbk_plan_compact_scratch(nkeys, nkeys).bytes();
    } else {
      const auto plan =
        detail::rrbk_fp_two_plane::make_workspace_plan(lda, nrows, ncols, nkeys, reset_sums);
      bytes = plan.sampled_bytes ? plan.sampled_bytes : plan.bytes;
    }
  } else if constexpr (std::is_same_v<T, double>) {
    bytes = detail::rrbk_fp64_c16_indexed::workspace_bytes(lda, nrows, ncols, nkeys, reset_sums);
    if (bytes != 0) { return bytes + detail::rrbk_workspace_alignment - 1; }
    bytes =
      detail::rrbk_fp64_q52_credit::workspace_bytes(lda, nrows, ncols, nkeys, weighted, reset_sums);
    if (bytes == 0) {
      bytes = detail::rrbk_fp64_stream_wrap::workspace_bytes(
        lda, nrows, ncols, nkeys, weighted, reset_sums);
    }
    if (bytes == 0) {
      bytes =
        weighted
          ? detail::rrbk_certified54::workspace_bytes(lda, nrows, ncols, nkeys, reset_sums)
          : detail::rrbk_add52_three_limb::workspace_bytes(lda, nrows, ncols, nkeys, reset_sums);
    }
  }
  return bytes == 0 ? 0 : bytes + detail::rrbk_workspace_alignment - 1;
}

/**
 * @brief Reduces rows by key with optional caller-owned device workspace.
 *
 * The allocator-backed overload defines the arithmetic and output layout. An eligible
 * narrow path uses workspace when it can fit the required aligned allocation. An empty
 * or insufficient span and other shapes use the ordinary stream and resource behavior.
 * Enqueued kernels reference the span's device memory until their work completes.
 *
 * The workspace must reside on the current device and must not overlap any input or
 * output. Keep it alive until the operation completes on stream, and until all captured
 * graph executions that refer to it complete. Sequential calls on one stream may reuse
 * the span. Use disjoint spans for overlapping operations.
 *
 * @param[in] d_A Input matrix.
 * @param[in] lda Input row stride in elements.
 * @param[in] d_keys Input row labels.
 * @param[in] d_weights Optional input row weights.
 * @param[in] nrows Number of input rows.
 * @param[in] ncols Number of input columns.
 * @param[in] nkeys Number of output keys.
 * @param[out] d_sums Output sums in key-major order.
 * @param[in] stream CUDA stream.
 * @param[in,out] workspace Caller-owned bytes. Capacity can be queried with
 *                            reduce_rows_by_key_workspace_size.
 * @param[in] reset_sums Whether to reset the output.
 * @param[in] dry_run Follow the ordinary dry-run allocation rules for fallback paths.
 *                    With sufficient workspace, the selected narrow path allocates
 *                    nothing and touches neither the output nor workspace.
 */
template <typename DataIteratorT,
          typename KeysIteratorT,
          typename WeightT,
          typename SumsT,
          typename IdxT>
void reduce_rows_by_key_with_workspace(const DataIteratorT d_A,
                                       IdxT lda,
                                       const KeysIteratorT d_keys,
                                       const WeightT* d_weights,
                                       IdxT nrows,
                                       IdxT ncols,
                                       IdxT nkeys,
                                       SumsT* d_sums,
                                       cudaStream_t stream,
                                       raft::device_span<std::byte> workspace,
                                       bool reset_sums,
                                       bool dry_run = false)
{
  detail::reduce_rows_by_key(
    d_A, lda, d_keys, d_weights, nullptr, nrows, ncols, nkeys, d_sums, stream,
    reset_sums, dry_run, workspace);
}

/**
 * @defgroup reduce_rows_by_key Reduce Across Rows by Key
 * @{
 */

/**
 * @brief Computes the weighted sum-reduction of matrix rows for each given key
 * TODO: Support generic reduction lambdas https://github.com/rapidsai/raft/issues/860
 * @tparam ElementType data-type of input and output
 * @tparam KeyType data-type of keys
 * @tparam WeightType data-type of weights
 * @tparam IndexType index type
 * @param[in]  handle      raft::resources
 * @param[in]  d_A         Input raft::device_mdspan (ncols * nrows)
 * @param[in]  d_keys      Keys for each row raft::device_vector_view (1 x nrows)
 * @param[out] d_sums      Row sums by key raft::device_matrix_view (ncols x d_keys)
 * @param[in]  n_unique_keys       Number of unique keys in d_keys
 * @param[out] d_keys_char Unused, kept for compatibility (formerly scratch for keys as char),
 * raft::device_vector_view
 * @param[in]  d_weights   Weights for each observation in d_A raft::device_vector_view optional (1
 * x nrows)
 * @param[in]  reset_sums  Whether to reset the output sums to zero before reducing
 */
template <typename ElementType, typename KeyType, typename WeightType, typename IndexType>
void reduce_rows_by_key(
  raft::resources const& handle,
  raft::device_matrix_view<const ElementType, IndexType, raft::row_major> d_A,
  raft::device_vector_view<const KeyType, IndexType> d_keys,
  raft::device_matrix_view<ElementType, IndexType, raft::row_major> d_sums,
  IndexType n_unique_keys,
  raft::device_vector_view<char, IndexType> d_keys_char,
  std::optional<raft::device_vector_view<const WeightType, IndexType>> d_weights = std::nullopt,
  bool reset_sums                                                                = true)
{
  RAFT_EXPECTS(d_A.extent(0) == d_A.extent(0) && d_sums.extent(1) == n_unique_keys,
               "Output is not of size ncols * n_unique_keys");
  RAFT_EXPECTS(d_keys.extent(0) == d_A.extent(1), "Keys is not of size nrows");

  const bool dry_run = resource::get_dry_run_flag(handle);
  if (d_weights) {
    RAFT_EXPECTS(d_weights.value().extent(0) == d_A.extent(1), "Weights is not of size nrows");

    detail::reduce_rows_by_key(d_A.data_handle(),
                               d_A.extent(0),
                               d_keys.data_handle(),
                               d_weights.value().data_handle(),
                               d_keys_char.data_handle(),
                               d_A.extent(1),
                               d_A.extent(0),
                               n_unique_keys,
                               d_sums.data_handle(),
                               resource::get_cuda_stream(handle).get(),
                               reset_sums,
                               dry_run);
  } else {
    detail::reduce_rows_by_key(d_A.data_handle(),
                               d_A.extent(0),
                               d_keys.data_handle(),
                               d_keys_char.data_handle(),
                               d_A.extent(1),
                               d_A.extent(0),
                               n_unique_keys,
                               d_sums.data_handle(),
                               resource::get_cuda_stream(handle).get(),
                               reset_sums,
                               dry_run);
  }
}

/** @} */  // end of group reduce_rows_by_key

};  // end namespace linalg
};  // end namespace raft

#endif
