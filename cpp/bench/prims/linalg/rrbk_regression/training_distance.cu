/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <raft/core/error.hpp>

#include <cuvs/distance/distance.hpp>

#include <cstdint>
#include <limits>

namespace cuvs::distance {

using input_matrix  = raft::device_matrix_view<const float, std::int64_t>;
using output_matrix = raft::device_matrix_view<float, std::int64_t>;

template <DistanceType Metric,
          typename Data,
          typename Accumulator,
          typename Output,
          typename Layout,
          typename Index>
void distance(raft::resources const& handle,
              raft::device_matrix_view<const Data, Index, Layout> x,
              raft::device_matrix_view<const Data, Index, Layout> y,
              raft::device_matrix_view<Output, Index, Layout> out,
              Output metric_arg);

// The packaged library exports the runtime dispatcher. Its FP32 overload uses
// 32-bit indexing, so check the sizes before using it in either build.
void checked_pairwise_distance(raft::resources const& handle,
                               input_matrix x,
                               input_matrix y,
                               output_matrix out,
                               DistanceType metric,
                               float metric_arg)
{
  constexpr auto max_size = std::numeric_limits<int>::max();
  RAFT_EXPECTS(x.size() <= max_size && y.size() <= max_size && out.size() <= max_size,
               "Distance batch is too large for the packaged cuVS dispatcher");
  pairwise_distance(handle, x, y, out, metric, metric_arg);
}

template <>
void distance<DistanceType::L2Expanded,
              float,
              float,
              float,
              raft::layout_c_contiguous,
              std::int64_t>(raft::resources const& handle,
                            input_matrix x,
                            input_matrix y,
                            output_matrix out,
                            float metric_arg)
{
  checked_pairwise_distance(handle, x, y, out, DistanceType::L2Expanded, metric_arg);
}

template <>
void distance<DistanceType::L2SqrtExpanded,
              float,
              float,
              float,
              raft::layout_c_contiguous,
              std::int64_t>(raft::resources const& handle,
                            input_matrix x,
                            input_matrix y,
                            output_matrix out,
                            float metric_arg)
{
  checked_pairwise_distance(handle, x, y, out, DistanceType::L2SqrtExpanded, metric_arg);
}

}  // namespace cuvs::distance
