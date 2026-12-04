/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/reduce_rows_by_key.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <gtest/gtest.h>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace raft {
namespace linalg {

template <typename Type>
RAFT_KERNEL naiveReduceRowsByKeyKernel(const Type* d_A,
                                       int lda,
                                       uint32_t* d_keys,
                                       const Type* d_weight,
                                       char* d_char_keys,
                                       int nrows,
                                       int ncols,
                                       int nkeys,
                                       Type* d_sums)
{
  int c = threadIdx.x + blockIdx.x * blockDim.x;
  if (c >= ncols) return;
  int this_key = threadIdx.y + blockIdx.y * blockDim.y;

  Type sum = 0.0;
  for (int r = 0; r < nrows; r++) {
    if (this_key != d_keys[r]) continue;
    Type wt = 1;
    if (d_weight) wt = d_weight[r];
    sum += d_A[lda * r + c] * wt;
  }
  d_sums[this_key * ncols + c] = sum;
}
template <typename Type>
void naiveReduceRowsByKey(const Type* d_A,
                          int lda,
                          uint32_t* d_keys,
                          const Type* d_weight,
                          char* d_char_keys,
                          int nrows,
                          int ncols,
                          int nkeys,
                          Type* d_sums,
                          cudaStream_t stream)
{
  cudaMemset(d_sums, 0, sizeof(Type) * nkeys * ncols);

  raft::launch_kernel(stream,
                      dim3((ncols + 31) / 32, nkeys),
                      dim3(32, 1),
                      naiveReduceRowsByKeyKernel,
                      d_A,
                      lda,
                      d_keys,
                      d_weight,
                      d_char_keys,
                      nrows,
                      ncols,
                      nkeys,
                      d_sums);
}

template <typename T>
struct ReduceRowsInputs {
  T tolerance;
  int nobs;
  uint32_t cols;
  uint32_t nkeys;
  unsigned long long int seed;
  bool weighted;
  T max_weight;
};

template <typename T>
::std::ostream& operator<<(::std::ostream& os, const ReduceRowsInputs<T>& dims)
{
  return os;
}

template <typename T>
class ReduceRowTest : public ::testing::TestWithParam<ReduceRowsInputs<T>> {
 public:
  ReduceRowTest()
    : params(::testing::TestWithParam<ReduceRowsInputs<T>>::GetParam()),
      stream(resource::get_cuda_stream(handle).get()),
      in(params.nobs * params.cols, stream),
      out(params.nkeys * params.cols, stream),
      out_ref(params.nkeys * params.cols, stream),
      keys(params.nobs, stream),
      scratch_buf(params.nobs, stream)
  {
  }

 protected:
  void SetUp() override
  {
    raft::random::RngState r(params.seed);
    raft::random::RngState r_int(params.seed);

    uint32_t nobs  = params.nobs;
    uint32_t cols  = params.cols;
    uint32_t nkeys = params.nkeys;
    uniform(handle, r, in.data(), nobs * cols, T(0.0), T(2.0 / nobs));
    uniformInt(handle, r_int, keys.data(), nobs, (uint32_t)0, nkeys);

    rmm::device_uvector<T> weight(0, stream);
    if (params.weighted) {
      weight.resize(nobs, stream);
      raft::random::RngState r(params.seed);
      uniform(handle, r, weight.data(), nobs, T(1), params.max_weight);
    }

    naiveReduceRowsByKey(in.data(),
                         cols,
                         keys.data(),
                         params.weighted ? weight.data() : nullptr,
                         scratch_buf.data(),
                         nobs,
                         cols,
                         nkeys,
                         out_ref.data(),
                         stream);
    auto input_view = raft::make_device_matrix_view<const T>(
      in.data(), params.cols, static_cast<uint32_t>(params.nobs));
    auto output_view = raft::make_device_matrix_view(out.data(), params.cols, params.nkeys);
    auto keys_view   = raft::make_device_vector_view<const uint32_t>(
      keys.data(), static_cast<uint32_t>(params.nobs));
    auto scratch_buf_view =
      raft::make_device_vector_view(scratch_buf.data(), static_cast<uint32_t>(params.nobs));
    std::optional<raft::device_vector_view<const T>> weights_view;
    if (params.weighted) {
      weights_view.emplace(weight.data(), static_cast<uint32_t>(params.nobs));
    }

    reduce_rows_by_key(
      handle, input_view, keys_view, output_view, params.nkeys, scratch_buf_view, weights_view);
    resource::sync_stream(handle, stream);
  }

 protected:
  ReduceRowsInputs<T> params;
  raft::resources handle;
  cudaStream_t stream = 0;

  int device_count = 0;
  rmm::device_uvector<T> in, out, out_ref;
  rmm::device_uvector<uint32_t> keys;
  rmm::device_uvector<char> scratch_buf;
};

// ReduceRowTestFloat
// 128 Obs, 32 cols, 6 clusters
const std::vector<ReduceRowsInputs<float>> inputsf2 = {{0.000001f, 128, 32, 6, 1234ULL, false},
                                                       {0.000001f, 128, 32, 6, 1234ULL, true, 1.0},
                                                       {0.000001f, 128, 32, 6, 1234ULL, true, 2.0}};
typedef ReduceRowTest<float> ReduceRowTestF;
TEST_P(ReduceRowTestF, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<float>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests, ReduceRowTestF, ::testing::ValuesIn(inputsf2));

// ReduceRowTestDouble
// 128 Obs, 32 cols, 6 clusters, double precision
const std::vector<ReduceRowsInputs<double>> inputsd2 = {
  {0.00000001, 128, 32, 6, 1234ULL, false},
  {0.00000001, 128, 32, 6, 1234ULL, true, 2.0},
  {0.00000001, 128, 32, 6, 1234ULL, true, 8.0}};
typedef ReduceRowTest<double> ReduceRowTestD;
TEST_P(ReduceRowTestD, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<double>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests, ReduceRowTestD, ::testing::ValuesIn(inputsd2));

// ReduceRowTestFewKeys
// 128 Obs, 32-128 cols, 3-10 clusters
const std::vector<ReduceRowsInputs<float>> inputsf_small_nkey = {
  {0.000001f, 128, 32, 3, 1234ULL, false},
  {0.000001f, 128, 32, 3, 1234ULL, true, 5.0},
  {0.000001f, 128, 32, 3, 1234ULL, true, 8.0},
  {0.00001f, 10000, 128, 10, 1234ULL, true, 4.0}};  // widest few-keys rows
typedef ReduceRowTest<float> ReduceRowTestFewKeys;
TEST_P(ReduceRowTestFewKeys, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<float>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests,
                        ReduceRowTestFewKeys,
                        ::testing::ValuesIn(inputsf_small_nkey));

// ReduceRowTestBigSpace
// 512 Obs, 1024 cols, 32 clusters, double precision
const std::vector<ReduceRowsInputs<double>> inputsd_big_space = {
  {0.00000001, 512, 1024, 40, 1234ULL, false},
  {0.00000001, 512, 1024, 40, 1234ULL, true, 4.0},
  {0.00000001, 512, 1024, 40, 1234ULL, true, 16.0}};
typedef ReduceRowTest<double> ReduceRowTestBigSpace;
TEST_P(ReduceRowTestBigSpace, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<double>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests,
                        ReduceRowTestBigSpace,
                        ::testing::ValuesIn(inputsd_big_space));

// ReduceRowTestManyObs
// 100000 Obs, 37 cols, 32 clusters
const std::vector<ReduceRowsInputs<float>> inputsf_many_obs = {
  {0.00001f, 100000, 37, 32, 1234ULL, false},
  {0.00001f, 100000, 37, 32, 1234ULL, true, 4.0},
  {0.00001f, 100000, 37, 32, 1234ULL, true, 16.0}};
typedef ReduceRowTest<float> ReduceRowTestManyObs;
TEST_P(ReduceRowTestManyObs, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<float>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests,
                        ReduceRowTestManyObs,
                        ::testing::ValuesIn(inputsf_many_obs));

// ReduceRowTestManyClusters
// 100000 Obs, 37 cols, 2048 clusters
const std::vector<ReduceRowsInputs<float>> inputsf_many_cluster = {
  {0.00001f, 100000, 37, 2048, 1234ULL, false},
  {0.00001f, 100000, 37, 2048, 1234ULL, true, 32.0},
  {0.00001f, 100000, 37, 2048, 1234ULL, true, 16.0}};
typedef ReduceRowTest<float> ReduceRowTestManyClusters;
TEST_P(ReduceRowTestManyClusters, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<float>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests,
                        ReduceRowTestManyClusters,
                        ::testing::ValuesIn(inputsf_many_cluster));

// ReduceRowTestLargeClustersAndCols
// 100000 Obs, 5000 cols, 3072 clusters: Should trigger the vectorized kernel on GPU newer than 9.0.
const std::vector<ReduceRowsInputs<float>> inputsf_vectorized = {
  {0.00001f, 100000, 5000, 3072, 1234ULL, false},
  {0.00001f, 100000, 5000, 3072, 1234ULL, true, 32.0},
  {0.00001f, 100000, 5000, 3072, 1234ULL, true, 16.0}};
typedef ReduceRowTest<float> ReduceRowTestLargeClustersAndCols;
TEST_P(ReduceRowTestLargeClustersAndCols, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<float>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests,
                        ReduceRowTestLargeClustersAndCols,
                        ::testing::ValuesIn(inputsf_vectorized));

/** Reference sum and sum of absolute terms, both accumulated in double. */
template <typename T>
RAFT_KERNEL referenceSumsKernel(const T* d_A,
                                const uint32_t* d_keys,
                                const T* d_weight,
                                int nrows,
                                int ncols,
                                double* sums,
                                double* abs_sums)
{
  int c = threadIdx.x + blockIdx.x * blockDim.x;
  if (c >= ncols) return;
  uint32_t key = blockIdx.y;
  double s = 0, a = 0;
  for (int r = 0; r < nrows; r++) {
    if (d_keys[r] != key) continue;
    double t = double(d_A[size_t(r) * ncols + c]) * (d_weight ? double(d_weight[r]) : 1.0);
    s += t;
    a += std::abs(t);
  }
  sums[size_t(key) * ncols + c]     = s;
  abs_sums[size_t(key) * ncols + c] = a;
}

struct DeterminismInputs {
  int nrows;
  int ncols;
  int nkeys;
  bool weighted;
  bool heavy_hitter;
};

::std::ostream& operator<<(::std::ostream& os, const DeterminismInputs& p)
{
  return os << "nrows=" << p.nrows << " ncols=" << p.ncols << " nkeys=" << p.nkeys
            << " weighted=" << p.weighted << " heavy_hitter=" << p.heavy_hitter;
}

template <typename T>
class ReduceRowsByKeyDeterminism : public ::testing::TestWithParam<DeterminismInputs> {
 public:
  void run()
  {
    const auto p = GetParam();
    auto stream  = resource::get_cuda_stream(handle).get();
    rmm::device_uvector<T> in(static_cast<size_t>(p.nrows) * p.ncols, stream);
    rmm::device_uvector<T> weights(p.nrows, stream);
    rmm::device_uvector<uint32_t> keys(p.nrows, stream);
    rmm::device_uvector<T> sums(static_cast<size_t>(p.nkeys) * p.ncols, stream);
    rmm::device_uvector<double> ref(static_cast<size_t>(p.nkeys) * p.ncols, stream);
    rmm::device_uvector<double> abs_ref(static_cast<size_t>(p.nkeys) * p.ncols, stream);
    rmm::device_uvector<char> unused(p.nrows, stream);
    raft::random::RngState r(1234ULL);
    // Mixed signs and magnitudes, so that the summation order shows in the result bits.
    uniform(handle, r, in.data(), in.size(), T(-1e3), T(1e3));
    uniform(handle, r, weights.data(), weights.size(), T(0.5), T(2));
    uniformInt(handle, r, keys.data(), p.nrows, uint32_t{0}, static_cast<uint32_t>(p.nkeys));
    if (p.heavy_hitter) {
      // Every other row has key 0.
      raft::linalg::map_offset(
        handle,
        raft::make_device_vector_view(keys.data(), p.nrows),
        [k = keys.data()] __device__(int i) { return i % 2 == 0 ? 0u : k[i]; });
    }
    const T* w = p.weighted ? weights.data() : nullptr;
    raft::launch_kernel(stream,
                        dim3(raft::ceildiv(p.ncols, 32), p.nkeys),
                        dim3(32),
                        referenceSumsKernel<T>,
                        in.data(),
                        keys.data(),
                        w,
                        p.nrows,
                        p.ncols,
                        ref.data(),
                        abs_ref.data());
    std::vector<double> h_ref(ref.size()), h_abs_ref(abs_ref.size());
    raft::update_host(h_ref.data(), ref.data(), ref.size(), stream);
    raft::update_host(h_abs_ref.data(), abs_ref.data(), abs_ref.size(), stream);

    std::vector<T> first;
    for (int run = 0; run < 4; ++run) {
      reduce_rows_by_key(in.data(),
                         p.ncols,
                         keys.data(),
                         w,
                         unused.data(),
                         p.nrows,
                         p.ncols,
                         p.nkeys,
                         sums.data(),
                         stream,
                         true);
      std::vector<T> out(sums.size());
      raft::update_host(out.data(), sums.data(), sums.size(), stream);
      resource::sync_stream(handle, stream);
      if (run == 0) {
        first = out;
        // Every path computes a sum of these terms whose error is a small multiple of
        // eps * sum(|terms|), so check against that bound with a wide margin.
        const double tol = 64 * std::numeric_limits<T>::epsilon();
        for (size_t i = 0; i < out.size(); ++i) {
          ASSERT_LE(std::abs(double(out[i]) - h_ref[i]), tol * h_abs_ref[i])
            << "output " << i << ": " << out[i] << " vs reference " << h_ref[i];
        }
      } else {
        ASSERT_EQ(0, std::memcmp(first.data(), out.data(), out.size() * sizeof(T)))
          << "results differ between run 0 and run " << run;
      }
    }
  }

 protected:
  raft::resources handle;
};

// One case per path: privatized (few keys), exact bins (float, <= 16 columns), sorted per-key
// (float, few rows per key), sorted chunks (wide rows, double).
const std::vector<DeterminismInputs> determinism_inputs = {
  {100000, 32, 8, true, false},
  {100000, 32, 8, false, true},
  {200000, 4, 10000, true, false},
  {200000, 16, 20000, false, true},
  {200000, 64, 20000, true, false},
  {200000, 64, 20000, false, true},
  {100000, 512, 100, true, false},
  {100000, 1024, 3000, false, true},
  {300000, 37, 64, true, true},
  {500, 4, 4, false, false},
  {300, 3, 3, false, false},
  {100000, 16, 8, false, false},
};

using ReduceRowsByKeyDeterminismF = ReduceRowsByKeyDeterminism<float>;
TEST_P(ReduceRowsByKeyDeterminismF, Result) { run(); }
INSTANTIATE_TEST_CASE_P(ReduceRowTests,
                        ReduceRowsByKeyDeterminismF,
                        ::testing::ValuesIn(determinism_inputs));

using ReduceRowsByKeyDeterminismD = ReduceRowsByKeyDeterminism<double>;
TEST_P(ReduceRowsByKeyDeterminismD, Result) { run(); }
INSTANTIATE_TEST_CASE_P(ReduceRowTests,
                        ReduceRowsByKeyDeterminismD,
                        ::testing::ValuesIn(determinism_inputs));

TEST(ReduceRowsByKey, NonFinite)
{
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle).get();
  // Shapes that take each path: privatized, exact bins, sorted per-key, sorted chunks.
  for (auto [nrows, ncols, nkeys] : {std::tuple{100000, 32, 8},
                                     std::tuple{200000, 4, 10000},
                                     std::tuple{200000, 64, 20000},
                                     std::tuple{100000, 1024, 3000}}) {
    // Row r has key r % nkeys and all ones, except column 0 of: key 0 gets one +Inf; key 1 gets
    // one +Inf and one -Inf; key 2 gets one NaN.
    std::vector<float> h_in(static_cast<size_t>(nrows) * ncols, 1.f);
    std::vector<uint32_t> h_keys(nrows);
    for (int r = 0; r < nrows; ++r) {
      h_keys[r] = r % nkeys;
    }
    const float inf                 = std::numeric_limits<float>::infinity();
    h_in[0]                         = inf;
    h_in[size_t(1) * ncols]         = inf;
    h_in[size_t(1 + nkeys) * ncols] = -inf;
    h_in[size_t(2) * ncols]         = std::numeric_limits<float>::quiet_NaN();
    rmm::device_uvector<float> in(h_in.size(), stream), sums(size_t(nkeys) * ncols, stream);
    rmm::device_uvector<uint32_t> keys(nrows, stream);
    raft::update_device(in.data(), h_in.data(), h_in.size(), stream);
    raft::update_device(keys.data(), h_keys.data(), nrows, stream);
    reduce_rows_by_key(in.data(),
                       ncols,
                       keys.data(),
                       static_cast<char*>(nullptr),
                       nrows,
                       ncols,
                       nkeys,
                       sums.data(),
                       stream,
                       true);
    std::vector<float> out(sums.size());
    raft::update_host(out.data(), sums.data(), out.size(), stream);
    resource::sync_stream(handle, stream);
    const auto label = ::testing::Message()
                       << "nrows=" << nrows << " ncols=" << ncols << " nkeys=" << nkeys;
    EXPECT_EQ(out[0], inf) << label;
    EXPECT_TRUE(std::isnan(out[size_t(1) * ncols])) << label;
    EXPECT_TRUE(std::isnan(out[size_t(2) * ncols])) << label;
    EXPECT_EQ(out[size_t(3) * ncols], float((nrows - 1 - 3) / nkeys + 1)) << label;
  }
}

TEST(ReduceRowsByKey, InfWithOverflowingFiniteSum)
{
  // +Inf with finite terms whose sum overflows float must stay +Inf, not become NaN.
  raft::resources handle;
  auto stream                  = resource::get_cuda_stream(handle).get();
  constexpr int nrows          = 3;
  constexpr int nkeys          = 10000;
  const float max              = std::numeric_limits<float>::max();
  std::vector<float> h_in      = {std::numeric_limits<float>::infinity(), -max, -max};
  std::vector<uint32_t> h_keys = {0, 0, 0};
  rmm::device_uvector<float> in(nrows, stream), sums(nkeys, stream);
  rmm::device_uvector<uint32_t> keys(nrows, stream);
  raft::update_device(in.data(), h_in.data(), nrows, stream);
  raft::update_device(keys.data(), h_keys.data(), nrows, stream);
  reduce_rows_by_key(in.data(),
                     1,
                     keys.data(),
                     static_cast<char*>(nullptr),
                     nrows,
                     1,
                     nkeys,
                     sums.data(),
                     stream,
                     true);
  float out = 0;
  raft::update_host(&out, sums.data(), 1, stream);
  resource::sync_stream(handle, stream);
  EXPECT_EQ(out, std::numeric_limits<float>::infinity());
}

TEST(ReduceRowsByKey, ExactBinsRoundingAndNaNs)
{
  raft::resources handle;
  auto stream                      = resource::get_cuda_stream(handle).get();
  constexpr int nkeys              = 10000;
  constexpr int ncols              = 1;
  const float infinity             = std::numeric_limits<float>::infinity();
  const float smallest             = std::numeric_limits<float>::denorm_min();
  const std::vector<float> input   = {1.0f,
                                      0x1p-24f,
                                      0x1p-54f,
                                      -1.0f,
                                      -0x1p-24f,
                                      -0x1p-54f,
                                      1.0f,
                                      smallest,
                                      -1.0f,
                                      std::bit_cast<float>(0x7fc00001u),
                                      std::bit_cast<float>(0x7fcfffffu),
                                      infinity,
                                      -infinity};
  const std::vector<uint32_t> keys = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4};
  const auto nrows                 = static_cast<int>(input.size());
  rmm::device_uvector<float> device_input(nrows, stream), sums(nkeys, stream);
  rmm::device_uvector<uint32_t> device_keys(nrows, stream);
  raft::update_device(device_input.data(), input.data(), input.size(), stream);
  raft::update_device(device_keys.data(), keys.data(), keys.size(), stream);
  for (int repetition = 0; repetition < 3; ++repetition) {
    reduce_rows_by_key(device_input.data(),
                       ncols,
                       device_keys.data(),
                       static_cast<char*>(nullptr),
                       nrows,
                       ncols,
                       nkeys,
                       sums.data(),
                       stream,
                       true);
    std::vector<float> output(5);
    raft::update_host(output.data(), sums.data(), output.size(), stream);
    resource::sync_stream(handle, stream);
    EXPECT_EQ(output[0], std::nextafter(1.0f, infinity));
    EXPECT_EQ(output[1], std::nextafter(-1.0f, -infinity));
    EXPECT_EQ(output[2], smallest);
    EXPECT_EQ(std::bit_cast<uint32_t>(output[3]), 0x7fc00000u);
    EXPECT_EQ(std::bit_cast<uint32_t>(output[4]), 0x7fc00000u);
  }
}

template <typename T>
void check_narrow_bucket_edges()
{
  raft::resources handle;
  const auto stream   = resource::get_cuda_stream(handle).get();
  constexpr int nkeys = 10003;
  // The occupied coarse buckets include exactly 1023, 1024 and 1025 rows.
  const std::vector<int> lengths{1023, 1024, 1025, 7169};
  const std::vector<uint32_t> ids{127, 128, 383, nkeys - 1};
  std::vector<uint32_t> keys;
  for (int i = 0; i < lengths.back(); ++i) {
    for (size_t b = 0; b < lengths.size(); ++b) {
      if (i < lengths[b]) { keys.push_back(ids[b]); }
    }
  }
  const int rows = static_cast<int>(keys.size());
  rmm::device_uvector<uint32_t> dk(keys.size(), stream);
  raft::update_device(dk.data(), keys.data(), keys.size(), stream);
  for (const auto [cols, stride] : {std::pair{1, 1}, std::pair{4, 4}, std::pair{4, 7}}) {
    std::vector<T> input(static_cast<size_t>(rows) * stride, std::numeric_limits<T>::quiet_NaN());
    std::vector<T> weights(rows);
    std::vector<T> expected(nkeys * cols, T(3));
    for (int i = 0; i < rows; ++i) {
      weights[i] = (i % 2) ? T(-0.25) : T(0.5);
      for (int c = 0; c < cols; ++c) {
        input[i * stride + c] = static_cast<T>((i + 3 * c) % 11 - 5);
        expected[keys[i] * cols + c] += input[i * stride + c] * weights[i];
      }
    }
    rmm::device_uvector<T> data(input.size(), stream), dw(weights.size(), stream),
      sums(expected.size(), stream);
    raft::update_device(data.data(), input.data(), input.size(), stream);
    raft::update_device(dw.data(), weights.data(), weights.size(), stream);
    std::vector<T> initial(expected.size(), T(3)), actual(expected.size());
    for (int repeat = 0; repeat < 3; ++repeat) {
      raft::update_device(sums.data(), initial.data(), initial.size(), stream);
      detail::reduce_rows_by_key(data.data(),
                                 stride,
                                 dk.data(),
                                 dw.data(),
                                 static_cast<char*>(nullptr),
                                 rows,
                                 cols,
                                 nkeys,
                                 sums.data(),
                                 stream,
                                 false);
      raft::update_host(actual.data(), sums.data(), actual.size(), stream);
      resource::sync_stream(handle, stream);
      ASSERT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(T)), 0)
        << "cols=" << cols << " stride=" << stride << " repeat=" << repeat;
    }
  }
}

TEST(ReduceRowsByKey, NarrowFP32BucketEdges) { check_narrow_bucket_edges<float>(); }
TEST(ReduceRowsByKey, NarrowFP64BucketEdges) { check_narrow_bucket_edges<double>(); }

TEST(ReduceRowsByKey, ShortGroupedRowsPreserveEmptyKeysAcrossTiles)
{
  raft::resources handle;
  auto stream             = resource::get_cuda_stream(handle);
  constexpr int rows      = 4103;
  constexpr int key_count = 17;
  std::vector<int> labels(rows, 1);
  for (int row = 4096; row < rows; ++row) {
    labels[row] = (row & 1) ? 0 : key_count - 1;
  }
  rmm::device_uvector<int> device_labels(rows, stream);
  raft::update_device(device_labels.data(), labels.data(), labels.size(), stream);
  for (const auto [columns, stride] : {std::pair{128, 128}, std::pair{129, 131}}) {
    std::vector<float> input(rows * stride, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> initial(key_count * columns, -0.0f);
    initial[0]    = 5.0f;
    auto expected = initial;
    for (int row = 0; row < rows; ++row) {
      for (int col = 0; col < columns; ++col) {
        const float value         = static_cast<float>((row + col) % 7 + 1);
        input[row * stride + col] = value;
        expected[labels[row] * columns + col] += value;
      }
    }
    rmm::device_uvector<float> data(input.size(), stream), sums(initial.size(), stream);
    raft::update_device(data.data(), input.data(), input.size(), stream);
    std::vector<float> actual(initial.size());
    for (int repeat = 0; repeat < 3; ++repeat) {
      raft::update_device(sums.data(), initial.data(), initial.size(), stream);
      detail::reduce_rows_by_key(data.data(),
                                 stride,
                                 device_labels.data(),
                                 static_cast<const float*>(nullptr),
                                 static_cast<char*>(nullptr),
                                 rows,
                                 columns,
                                 key_count,
                                 sums.data(),
                                 stream.get(),
                                 false);
      raft::update_host(actual.data(), sums.data(), actual.size(), stream);
      resource::sync_stream(handle);
      ASSERT_EQ(std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)), 0)
        << "columns=" << columns << " stride=" << stride;
    }
  }
}

TEST(ReduceRowsByKey, OutputExtentWidensBeforeMultiplication)
{
  EXPECT_EQ(detail::rrbk_output_bytes<float>(int32_t{50'000}, int32_t{50'000}), 10'000'000'000ULL);
  EXPECT_EQ(detail::rrbk_output_bytes<double>(int32_t{50'000}, int32_t{50'000}), 20'000'000'000ULL);
  EXPECT_EQ(detail::rrbk_output_bytes<float>(0, 50'000), 0u);
  EXPECT_THROW(detail::rrbk_output_bytes<float>(std::numeric_limits<uint64_t>::max(), uint64_t{2}),
               raft::logic_error);
}

TEST(ReduceRowsByKey, DenseReductionsPreserveUnobservedOutputBits)
{
  constexpr int rows = 4;
  const std::vector<uint32_t> labels{0, 0, 1, 1};
  const float prior_nan = std::bit_cast<float>(uint32_t{0x7fc12345});
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  rmm::device_uvector<uint32_t> device_labels(rows, stream);
  raft::update_device(device_labels.data(), labels.data(), rows, stream);

  // Exercise whole-row privatization, tiled privatization, and ordinary exact bins.
  for (const auto [columns, keys] : {std::pair{4, 8}, std::pair{32, 128}, std::pair{2, 2048}}) {
    SCOPED_TRACE(::testing::Message() << "columns=" << columns << " keys=" << keys);
    std::vector<float> input(rows * columns, 1.0f);
    std::fill_n(input.begin(), columns, 8.0f);
    std::fill_n(input.begin() + columns, columns, -8.0f);
    std::vector<float> initial(keys * columns, -0.0f);
    std::fill_n(initial.begin() + columns, columns, 3.0f);
    std::fill_n(initial.begin() + 2 * columns, columns, prior_nan);

    rmm::device_uvector<float> data(input.size(), stream), sums(initial.size(), stream);
    raft::update_device(data.data(), input.data(), input.size(), stream);
    raft::update_device(sums.data(), initial.data(), initial.size(), stream);
    reduce_rows_by_key(data.data(), columns, device_labels.data(), static_cast<char*>(nullptr),
                       rows, columns, keys, sums.data(), stream.get(), false);
    std::vector<float> actual(initial.size());
    raft::update_host(actual.data(), sums.data(), actual.size(), stream);
    resource::sync_stream(handle);

    auto expected = initial;
    std::fill_n(expected.begin(), columns, 0.0f);  // An occupied key really adds its zero delta.
    std::fill_n(expected.begin() + columns, columns, 5.0f);
    EXPECT_EQ(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)), 0);
  }
}

TEST(ReduceRowsByKey, CohortReductionPreservesUnobservedOutputBits)
{
  // 86 private row slices of a 16 KiB table trigger the cohort path, with two padded
  // ranks in the final cohort. Cluster devices and the portable implementation share it.
  constexpr int rows = 2049, columns = 64, keys = 64;
  std::vector<float> input(rows * columns, 0.0f);
  std::fill_n(input.begin(), columns, 8.0f);
  std::fill_n(input.end() - columns, columns, -8.0f);
  std::fill_n(input.begin() + columns, 2 * columns, 1.0f);
  std::vector<uint32_t> labels(rows, 0);
  labels[1] = labels[2] = 1;
  std::vector<float> initial(keys * columns, -0.0f);
  std::fill_n(initial.begin() + columns, columns, 3.0f);
  std::fill_n(initial.begin() + 2 * columns, columns, std::bit_cast<float>(uint32_t{0x7fc12345}));

  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  rmm::device_uvector<uint32_t> device_labels(rows, stream);
  rmm::device_uvector<float> data(input.size(), stream), sums(initial.size(), stream);
  raft::update_device(device_labels.data(), labels.data(), rows, stream);
  raft::update_device(data.data(), input.data(), input.size(), stream);
  raft::update_device(sums.data(), initial.data(), initial.size(), stream);
  reduce_rows_by_key(data.data(), columns, device_labels.data(), static_cast<char*>(nullptr),
                     rows, columns, keys, sums.data(), stream.get(), false);
  std::vector<float> actual(initial.size());
  raft::update_host(actual.data(), sums.data(), actual.size(), stream);
  resource::sync_stream(handle);
  std::fill_n(initial.begin(), columns, 0.0f);
  std::fill_n(initial.begin() + columns, columns, 5.0f);
  EXPECT_EQ(std::memcmp(initial.data(), actual.data(), initial.size() * sizeof(float)), 0);
}

TEST(ReduceRowsByKey, SingleTileRowListsResetEmptyAndOccupiedKeys)
{
  constexpr int rows = 129, columns = 131, keys = 257;
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  rmm::device_uvector<float> data(rows * columns, stream), sums(keys * columns, stream);
  rmm::device_uvector<uint32_t> labels(rows, stream);
  std::vector<float> input(data.size(), 1.0f), output(sums.size(), -3.0f);
  std::vector<uint32_t> host_labels(rows, keys - 1);
  raft::update_device(data.data(), input.data(), input.size(), stream);
  raft::update_device(labels.data(), host_labels.data(), host_labels.size(), stream);
  raft::update_device(sums.data(), output.data(), output.size(), stream);
  reduce_rows_by_key(data.data(), columns, labels.data(), static_cast<char*>(nullptr),
                     rows, columns, keys, sums.data(), stream.get(), true);
  raft::update_host(output.data(), sums.data(), output.size(), stream);
  resource::sync_stream(handle);
  std::vector<float> expected(sums.size(), 0.0f);
  std::fill_n(expected.end() - columns, columns, static_cast<float>(rows));
  EXPECT_EQ(std::memcmp(output.data(), expected.data(), output.size() * sizeof(float)), 0);
}

namespace {
void check_four_column_rounding(int rows, bool weighted)
{
  constexpr int columns = 4;
  constexpr int keys    = 10'000;
  constexpr int planted_rows               = 6;
  const float infinity  = std::numeric_limits<float>::infinity();
  const float max       = std::numeric_limits<float>::max();
  const float tiny      = std::numeric_limits<float>::denorm_min();
  const float nan       = std::bit_cast<float>(0x7fc01234u);
  const float input[planted_rows][columns] = {{1, -1, 1, infinity},
                                              {0x1p-24f, -0x1p-24f, tiny, -max},
                                              {0x1p-54f, -0x1p-54f, -1, -max},
                                              {infinity, max, tiny, nan},
                                              {-infinity, max, -tiny, 0},
                                              {1, 0, -tiny, 0}};
  const uint32_t labels[planted_rows]      = {127, 127, 127, 128, 128, 128};
  const uint32_t expected[] = {0x3f800001u, 0xbf800001u, 0x00000001u, 0x7f800000u,
                               0x7fc00000u, 0x7f800000u, 0x80000001u, 0x7fc00000u};
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle).get();
  rmm::device_uvector<uint32_t> device_keys(rows, stream);
  rmm::device_uvector<float> sums(keys * columns, stream);
  std::vector<uint32_t> all_keys(rows, 0);
  std::copy_n(labels, planted_rows, all_keys.begin());
  raft::update_device(device_keys.data(), all_keys.data(), rows, stream);
  rmm::device_uvector<float> device_weights(weighted ? rows : 0, stream);
  std::vector<float> weights(weighted ? rows : 0, 1.0f);
  if (weighted) { raft::update_device(device_weights.data(), weights.data(), rows, stream); }
  // Offset 1 forces scalar loads even at stride 4. NaN padding exposes overreads.
  for (const auto [stride, offset] : {std::pair{4, 0}, std::pair{4, 1}, std::pair{7, 0}}) {
    std::vector<float> host(offset + rows * stride, nan);
    for (int row = 0; row < rows; ++row) {
      std::fill_n(host.begin() + offset + row * stride, columns, 0.0f);
    }
    for (int row = 0; row < planted_rows; ++row) {
      std::copy_n(input[row], columns, host.begin() + offset + row * stride);
    }
    rmm::device_uvector<float> device_input(host.size(), stream);
    raft::update_device(device_input.data(), host.data(), host.size(), stream);
    reduce_rows_by_key(device_input.data() + offset,
                       stride,
                       device_keys.data(),
                       weighted ? device_weights.data() : nullptr,
                       static_cast<char*>(nullptr),
                       rows,
                       columns,
                       keys,
                       sums.data(),
                       stream,
                       true);
    float actual[2 * columns];
    raft::update_host(actual, sums.data() + 127 * columns, 2 * columns, stream);
    resource::sync_stream(handle, stream);
    for (int i = 0; i < 2 * columns; ++i) {
      EXPECT_EQ(std::bit_cast<uint32_t>(actual[i]), expected[i])
        << "stride=" << stride << " offset=" << offset << " output=" << i;
    }
  }
}

}  // namespace

TEST(ReduceRowsByKey, FourColumnExactRoundingAcrossInputLayouts)
{
  check_four_column_rounding(6, false);
}

TEST(ReduceRowsByKey, LargeFourColumnReductionsRoundMidpointsAndExceptionalValues)
{
  check_four_column_rounding(262'147, false);
  check_four_column_rounding(262'147, true);
}

namespace {

struct negate_double {
  __host__ __device__ double operator()(double value) const { return -value; }
};

class pointer_convertible_negation_iterator
  : public thrust::transform_iterator<negate_double, const double*> {
  using base_type = thrust::transform_iterator<negate_double, const double*>;

 public:
  __host__ __device__ explicit pointer_convertible_negation_iterator(const double* data)
    : base_type(data, negate_double{})
  {
  }

  __host__ __device__ operator const double*() const { return this->base(); }

  __host__ __device__ auto operator+(std::ptrdiff_t offset) const
    -> pointer_convertible_negation_iterator
  {
    return pointer_convertible_negation_iterator(this->base() + offset);
  }
};

}  // namespace

TEST(ReduceRowsByKey, NarrowFP64PreservesConvertibleIteratorTransform)
{
  static_assert(std::is_convertible_v<pointer_convertible_negation_iterator, const double*>);
  constexpr int ncols  = 4;
  constexpr int nrows  = 3;
  constexpr int nkeys  = 1'000;
  const double input[] = {1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.};
  const uint32_t keys[] = {127, 128, 127};
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle).get();
  rmm::device_uvector<double> data(nrows * ncols, stream), sums(nkeys * ncols, stream);
  rmm::device_uvector<uint32_t> device_keys(nrows, stream);
  raft::update_device(data.data(), input, nrows * ncols, stream);
  raft::update_device(device_keys.data(), keys, nrows, stream);
  reduce_rows_by_key(pointer_convertible_negation_iterator(data.data()),
                     ncols,
                     device_keys.data(),
                     static_cast<char*>(nullptr),
                     nrows,
                     ncols,
                     nkeys,
                     sums.data(),
                     stream);
  std::vector<double> output(sums.size());
  raft::update_host(output.data(), sums.data(), output.size(), stream);
  resource::sync_stream(handle, stream);
  for (int col = 0; col < ncols; ++col) {
    EXPECT_EQ(output[127 * ncols + col], -input[col] - input[2 * ncols + col]);
    EXPECT_EQ(output[128 * ncols + col], -input[ncols + col]);
  }
}

TEST(ReduceRowsByKeyDryRun, Allocations)
{
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle).get();
  // Shapes that take each path: privatized, exact bins, sorted per-key, sorted chunks.
  for (auto [nrows, ncols, nkeys] : {std::tuple{100000, 32, 8},
                                     std::tuple{100000, 4, 10000},
                                     std::tuple{100000, 64, 10000},
                                     std::tuple{100000, 1024, 1024}}) {
    rmm::device_uvector<float> in(static_cast<size_t>(nrows) * ncols, stream);
    rmm::device_uvector<float> sums(static_cast<size_t>(nkeys) * ncols, stream);
    rmm::device_uvector<uint32_t> keys(nrows, stream);
    raft::random::RngState r(1234ULL);
    uniformInt(handle, r, keys.data(), nrows, 0u, static_cast<uint32_t>(nkeys));
    RAFT_CUDA_TRY(cudaMemsetAsync(in.data(), 0, in.size() * sizeof(float), stream));
    auto action = [&](raft::resources const& res) {
      detail::reduce_rows_by_key(in.data(),
                                 ncols,
                                 keys.data(),
                                 static_cast<const float*>(nullptr),
                                 static_cast<char*>(nullptr),
                                 nrows,
                                 ncols,
                                 nkeys,
                                 sums.data(),
                                 resource::get_cuda_stream(res).get(),
                                 true,
                                 resource::get_dry_run_flag(res));
    };
    execute_with_dry_run_check(handle, action, alloc_behavior::ARGUMENT_DRIVEN, 1);
  }
}

namespace {
void check_weighted_fp64_extremes(int rows, int keys, bool expect_bucket)
{
  constexpr int columns = 4, stride = 7, occupied = 7, same_band = 12;
  constexpr double largest = std::numeric_limits<double>::max();
  constexpr double tiny = std::numeric_limits<double>::denorm_min();
  constexpr double infinity = std::numeric_limits<double>::infinity();
  constexpr double prior_nan = std::bit_cast<double>(uint64_t{0x7ff8123456789abc});
  constexpr double canonical_nan = std::bit_cast<double>(uint64_t{0x7ff8000000000000});

  std::vector<double> input(static_cast<size_t>(rows) * stride, prior_nan);
  for (int r = 0; r < rows; ++r) { std::fill_n(input.begin() + r * stride, columns, 0.0); }
  std::vector<double> weights(rows, 1.0);
  std::vector<uint32_t> labels(rows, occupied);
  auto set = [&](int r, int c, double x, double w) {
    input[r * stride + c] = x;
    weights[r] = w;
  };
  set(0, 0, -largest, 1.0);
  set(1, 0, largest, 2.0);
  set(2, 1, largest, largest);
  set(3, 1, -largest, largest);
  set(4, 1, 1.5, 2.0);
  set(5, 2, tiny, 1.0);
  set(6, 2, tiny, 0.5);
  set(7, 3, largest, 2.0);
  set(8, 3, infinity, 1.0);
  set(9, 3, -infinity, 1.0);
  // This key begins in the second exceptional replay half of the same CTA.
  set(rows - 2, 0, -largest, 1.0);
  set(rows - 1, 0, largest, 2.0);
  labels[rows - 2] = same_band;
  labels[rows - 1] = same_band;

  std::vector<double> initial(static_cast<size_t>(keys) * columns, -0.0);
  initial[occupied * columns + 1] = 4.0;
  initial[(keys - 1) * columns] = prior_nan;
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  rmm::device_uvector<double> device_input(input.size(), stream), device_weights(weights.size(), stream),
    sums(initial.size(), stream);
  rmm::device_uvector<uint32_t> device_labels(labels.size(), stream);
  raft::update_device(device_input.data(), input.data(), input.size(), stream);
  raft::update_device(device_weights.data(), weights.data(), weights.size(), stream);
  raft::update_device(device_labels.data(), labels.data(), labels.size(), stream);

  for (bool reset : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows << " keys=" << keys << " reset=" << reset);
    const auto plan = detail::rrbk_fixed_residual::plan_scratch(keys, columns, reset);
    ASSERT_EQ(plan.bytes > detail::rrbk_fixed_residual::kScratchCap, expect_bucket);
    detail::rrbk_bucket::plan bucket_plan{};
    ASSERT_TRUE(detail::rrbk_bucket::make_plan(stride, rows, columns, keys, bucket_plan));
    ASSERT_FALSE(detail::rrbk_make_priv_plan<double>(int64_t{rows}, int64_t{columns}, int64_t{keys}).ok);
    raft::update_device(sums.data(), initial.data(), initial.size(), stream);
    reduce_rows_by_key(device_input.data(), stride, device_labels.data(), device_weights.data(),
                       static_cast<char*>(nullptr), rows, columns, keys, sums.data(), stream.get(), reset);
    std::vector<double> actual(initial.size());
    raft::update_host(actual.data(), sums.data(), actual.size(), stream);
    resource::sync_stream(handle);

    auto expected = reset ? std::vector<double>(initial.size(), +0.0) : initial;
    expected[occupied * columns] = largest;
    expected[occupied * columns + 1] = reset ? 3.0 : 7.0;
    expected[occupied * columns + 2] = tiny + tiny;
    expected[occupied * columns + 3] = canonical_nan;
    std::fill_n(expected.begin() + same_band * columns, columns, +0.0);
    expected[same_band * columns] = largest;
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(double)), 0);
  }
}
}  // namespace

TEST(ReduceRowsByKey, WeightedFP64ResidualReplaysExceptionalFiniteProducts)
{
  check_weighted_fp64_extremes(12, 512, false);
}

TEST(ReduceRowsByKey, LargeWeightedFP64ReductionReplaysExceptionalFiniteProducts)
{
  check_weighted_fp64_extremes(262'147, 1'000, false);
}

TEST(ReduceRowsByKey, WeightedFP64BucketsReplayExceptionalFiniteProducts)
{
  check_weighted_fp64_extremes(12, 65536, true);
  check_weighted_fp64_extremes(2050, 65536, true);
}

namespace {
constexpr int kUsed = 7;
constexpr double kMax = std::numeric_limits<double>::max();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr uint64_t kNanBits = 0x7ff8123456789abcULL;
constexpr double kNan = std::bit_cast<double>(kNanBits);

struct fp64_overflow_case {
  const char* name;
  int rows;
  std::vector<std::pair<int, double>> pattern;
  double previous;
  double expected;
};

void check_fp64_overflow(cudaStream_t stream, const fp64_overflow_case& spec, int columns, int key_count, bool weighted)
{
  const int lda = columns + 2;
  std::vector<double> input(spec.rows * lda + 1, kNan);
  std::vector<double> weights(spec.rows, 2.0);
  std::vector<uint32_t> labels(spec.rows, kUsed);
  std::vector<double> output(key_count * columns, 0.0);
  for (int row = 0; row < spec.rows; ++row) {
    for (int col = 0; col < columns; ++col) { input[1 + row * lda + col] = 0.0; }
  }
  // Only column zero is exceptional. Other columns retain their initial
  // value despite the nonempty key, and padding contains NaNs.
  for (const auto& [row, product] : spec.pattern) {
    const double value = weighted ? product / 2.0 : product;
    if (std::isfinite(product)) {
      ASSERT_TRUE(std::isfinite(value));
      if (weighted) { ASSERT_EQ(value * 2.0, product); }
    }
    input[1 + row * lda] = value;
  }
  output[kUsed * columns] = spec.previous;
  for (int col = 1; col < columns; ++col) { output[kUsed * columns + col] = 3.0; }
  output[8 * columns] = -0.0;
  output[9 * columns] = kNan;

  rmm::device_uvector<double> x(input.size(), stream), w(weights.size(), stream),
    sums(output.size(), stream);
  rmm::device_uvector<uint32_t> keys(labels.size(), stream);
  auto upload = [stream](auto& gpu, const auto& host) {
    RAFT_CUDA_TRY(cudaMemcpyAsync(gpu.data(), host.data(), host.size() * sizeof(host[0]),
                                 cudaMemcpyHostToDevice, stream));
  };
  upload(x, input);
  upload(w, weights);
  upload(keys, labels);
  upload(sums, output);
  raft::linalg::detail::rrbk_bucket::plan plan{};
  const bool bucket = raft::linalg::detail::rrbk_bucket::make_plan(
    lda, spec.rows, columns, key_count, plan);
  const auto fixed =
    raft::linalg::detail::rrbk_fixed_residual::plan_scratch(key_count, columns, false);
  const bool fixed_fits = fixed.bytes <= raft::linalg::detail::rrbk_fixed_residual::kScratchCap;
  const bool priv = raft::linalg::detail::rrbk_make_priv_plan<double>(
                      static_cast<int64_t>(spec.rows), static_cast<int64_t>(columns),
                      static_cast<int64_t>(key_count)).ok;
  ASSERT_FALSE(priv);
  ASSERT_TRUE(bucket);
  ASSERT_EQ(fixed_fits, key_count == 512);
  raft::linalg::reduce_rows_by_key(x.data() + 1, lda, keys.data(),
                                  weighted ? w.data() : static_cast<const double*>(nullptr),
                                  nullptr, spec.rows, columns, key_count, sums.data(), stream, false);
  RAFT_CUDA_TRY(cudaMemcpyAsync(output.data(), sums.data(), output.size() * sizeof(double),
                               cudaMemcpyDeviceToHost, stream));
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  const double actual = output[kUsed * columns];
  const bool empty_intact = std::bit_cast<uint64_t>(output[8 * columns]) == (uint64_t{1} << 63) &&
                            std::bit_cast<uint64_t>(output[9 * columns]) == kNanBits;
  bool neighbors = true;
  for (int col = 1; col < columns; ++col) { neighbors &= output[kUsed * columns + col] == 3.0; }
  const bool expected_bits = std::bit_cast<uint64_t>(actual) ==
                            std::bit_cast<uint64_t>(spec.expected);
  EXPECT_TRUE(empty_intact);
  EXPECT_TRUE(neighbors);
  EXPECT_TRUE(expected_bits) << "expected " << spec.expected << ", received " << actual;
}
}  // namespace

TEST(ReduceRowsByKey, NarrowFP64ReplaysOverflowingPartialsWithPrevious)
{
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle).get();
  for (int columns : {1, 4}) {
    const int lanes = columns == 1 ? 8 : 4;
    const int half = lanes / 2;
    const int quarter = lanes / 4;
    const std::vector<fp64_overflow_case> cases{
      {"lane_fma_prefix", 2 * lanes + 1, {{0, kMax}, {lanes, kMax}, {2 * lanes, -kMax}}, 0.0, kMax},
      {"tile_shuffle_prefix", lanes, {{0, kMax}, {half, kMax}, {quarter, -kMax}}, 0.0, kMax},
      {"merge_shuffle_prefix", half * 1024 + 1,
       {{0, kMax}, {half * 1024, kMax}, {quarter * 1024, -kMax}}, 0.0, kMax},
      {"prior_cancels_overflowing_delta", 2, {{0, kMax}, {1, kMax}}, -kMax, kMax},
      {"prior_overflow_tie_rounds_finite", 2, {{0, kMax}, {1, -0x1p-88}}, 0x1p970, kMax},
      {"prior_stays_after_canceling_prefix", lanes + 1,
       {{0, kMax}, {lanes, kMax}, {1, -kMax}, {2, -kMax}}, 13.0, 13.0},
      {"nonfinite_final_is_true_overflow", 2, {{0, kMax}, {1, kMax}}, 0.0, kInf},
      {"prior_infinity_is_not_canceled_by_finite_rows", 2, {{0, kMax}, {1, kMax}}, -kInf, -kInf},
      {"genuine_opposite_infinity", 1, {{0, kInf}}, -kInf,
       std::bit_cast<double>(0x7ff8000000000000ULL)},
      {"ordinary_cancellation", 3, {{0, 16.0}, {1, 8.0}, {2, -16.0}}, 1.0, 9.0},
    };
    for (bool weighted : {false, true}) {
      for (int keys : {65'536, 512}) {
        for (const auto& spec : cases) {
          SCOPED_TRACE(::testing::Message() << spec.name << " keys=" << keys << " columns="
                                           << columns << " weighted=" << weighted);
          check_fp64_overflow(stream, spec, columns, keys, weighted);
        }
      }
    }
  }
}

TEST(ReduceRowsByKey, WideRowListsReplayOverflowAndKeep64BitLabels)
{
  constexpr int rows = 2048, columns = 512, keys = 128;
  const float largest = std::numeric_limits<float>::max();
  std::vector<float> input(rows * columns, 0.0f);
  std::vector<int64_t> labels(rows, 0);
  // Make a separate out-of-range label share key zero's low 32 bits.
  labels.back() = int64_t{1} << 32;
  input[(rows - 1) * columns + 2] = 17.0f;
  input[0] = input[1] = input[4 * columns] = input[4 * columns + 1] = largest;
  input[columns] = -largest;
  std::vector<float> initial(keys * columns, -0.0f), result(initial.size());
  initial[1] = -largest;
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  rmm::device_uvector<float> data(input.size(), stream), sums(initial.size(), stream);
  rmm::device_uvector<int64_t> device_labels(labels.size(), stream);
  update_device(data.data(), input.data(), input.size(), stream);
  update_device(device_labels.data(), labels.data(), labels.size(), stream);
  for (bool reset : {false, true}) {
    update_device(sums.data(), initial.data(), initial.size(), stream);
    detail::reduce_rows_by_key(data.data(), columns, device_labels.data(),
                               static_cast<const float*>(nullptr), static_cast<char*>(nullptr),
                               rows, columns, keys, sums.data(), stream.get(), reset);
    update_host(result.data(), sums.data(), result.size(), stream);
    resource::sync_stream(handle);
    EXPECT_EQ(result[0], largest);
    EXPECT_EQ(result[1], reset ? std::numeric_limits<float>::infinity() : largest);
    EXPECT_EQ(result[2], 0.0f);
    EXPECT_EQ(std::bit_cast<uint32_t>(result[columns]), reset ? 0u : 0x80000000u);
  }
}

TEST(ReduceRowsByKey, FP32C128FixedPanelCheckedLabelsAndReplay)
{
  constexpr int rows = 262'147;
  constexpr int columns = 128;
  constexpr int keys = 100;
  constexpr float max = std::numeric_limits<float>::max();
  constexpr float tiny = std::numeric_limits<float>::denorm_min();
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  std::vector<float> values(rows * columns, 0.0f), weights(rows, 1.0f);
  std::vector<int64_t> labels(rows, 99);
  std::vector<float> expected(keys * columns, 0.0f), actual(expected.size());
  auto put = [&](int row, int64_t key, int col, float value, float weight) {
    labels[row] = key;
    values[row * columns + col] = value;
    weights[row] = weight;
  };

  // Same private copy in the first part. Column 0 rounds a warm tie to even.
  put(0, 0, 0, 1.0f, 1.0f);
  put(3, 0, 0, 0x1p-24f, 1.0f);
  expected[0] = 1.0f;
  // Column 1 overflows before cancellation. Exact replay preserves the
  // minimum subnormal that makes the final answer strictly above the tie.
  put(6, 1, 1, max, 2.0f);
  put(9, 1, 1, -max, 2.0f);
  put(12, 1, 1, 1.0f, 1.0f);
  put(15, 1, 1, 0x1p-24f, 1.0f);
  put(18, 1, 1, tiny, 1.0f);
  expected[columns + 1] = 0x1.000002p0f;
  put(1, (int64_t{1} << 32) + 1, 1, max, 2.0f);
  put(2, -1, 0, max, 2.0f);
  put(4, keys, 0, max, 2.0f);
  put(rows - 1, keys - 1, columns - 1, 3.25f, 0.5f);
  expected.back() = 1.625f;

  rmm::device_uvector<float> data(values.size(), stream), w(weights.size(), stream),
    sums(actual.size(), stream);
  rmm::device_uvector<int64_t> device_labels(rows, stream);
  update_device(data.data(), values.data(), values.size(), stream);
  update_device(w.data(), weights.data(), weights.size(), stream);
  update_device(device_labels.data(), labels.data(), labels.size(), stream);
  reduce_rows_by_key(data.data(), columns, device_labels.data(), w.data(), nullptr,
                     rows, columns, keys, sums.data(), stream.get());
  update_host(actual.data(), sums.data(), actual.size(), stream);
  resource::sync_stream(handle);
  for (std::size_t i = 0; i < actual.size(); ++i) {
    ASSERT_EQ(std::bit_cast<uint32_t>(actual[i]), std::bit_cast<uint32_t>(expected[i]))
      << "cell=" << i;
  }
}

TEST(ReduceRowsByKey, FP32C16SampledHotKeyCollisionAndExactReplay)
{
  constexpr int rows     = 262'147;
  constexpr int columns  = 16;
  constexpr int stride   = columns + 1;
  constexpr int keys     = 10'000;
  constexpr unsigned hot = keys - 1;
  auto bucket            = [](unsigned key) { return (key * 0x9e3779b1u) >> 24; };
  unsigned collision     = 0;
  while (collision < hot && bucket(collision) != bucket(hot)) {
    ++collision;
  }
  ASSERT_LT(collision, hot);

  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  std::vector<float> input(rows * stride, 0.0f), weights(rows, 1.0f);
  std::vector<int64_t> labels(rows, (int64_t{1} << 32) + hot);
  std::vector<float> expected(keys * columns, 0.0f), actual(expected.size());
  auto put = [&](int row, int64_t key, int col, float value, float weight) {
    labels[row]               = key;
    input[row * stride + col] = value;
    weights[row]              = weight;
  };
  // Both sampled keys pass the frequency threshold and hash together. The
  // higher key is the first sampled tag and the other belongs to the base.
  for (int i = 0; i < 12; ++i) {
    const int row = (2 * i + 1) * rows / 4096;
    put(row, i < 6 ? hot : collision, 0, i < 6 ? 1.5f : 1.0f, -0.5f);
  }
  expected[hot * columns]       = -4.5f;
  expected[collision * columns] = -3.0f;
  // Each low term is out of q41. More than 64 entries forces full replay.
  for (int row = 2000; row < 2081; ++row) {
    put(row, hot, columns - 1, (row & 1) ? -0x1p-59f : 0x1p-59f, 0.5f);
  }
  expected[hot * columns + columns - 1] = 0x1p-60f;
  put(1, collision, 1, 1.0f, 1.0f);
  put(2, collision, 1, 0x1p-23f, 0.5f);
  put(3, collision, 1, -0x1p-59f, -0.5f);
  expected[collision * columns + 1] = 0x1.000002p0f;
  input[4 * stride]                 = 1.0f;  // The wide positive label must not alias the hot key.
  put(5, -1, 0, 1.0f, 1.0f);
  put(6, keys, 0, 1.0f, 1.0f);

  rmm::device_uvector<float> data(input.size(), stream), weight(weights.size(), stream),
    sums(actual.size(), stream);
  rmm::device_uvector<int64_t> device_labels(rows, stream);
  update_device(data.data(), input.data(), input.size(), stream);
  update_device(weight.data(), weights.data(), weights.size(), stream);
  update_device(device_labels.data(), labels.data(), labels.size(), stream);
  for (int repeat = 0; repeat < 2; ++repeat) {
    RAFT_CUDA_TRY(cudaMemsetAsync(sums.data(), 0x5a, sums.size() * sizeof(float), stream.get()));
    reduce_rows_by_key(data.data(),
                       stride,
                       device_labels.data(),
                       weight.data(),
                       nullptr,
                       rows,
                       columns,
                       keys,
                       sums.data(),
                       stream.get());
    update_host(actual.data(), sums.data(), actual.size(), stream);
    resource::sync_stream(handle);
    for (std::size_t i = 0; i < actual.size(); ++i) {
      ASSERT_EQ(std::bit_cast<uint32_t>(actual[i]), std::bit_cast<uint32_t>(expected[i]))
        << "cell " << i;
    }
  }
}

namespace {

// These dimensions avoid the small-key private reducers, C4 compact path,
// and large-row specializations while staying below the generic bin budget.
void check_general_bin_labels(int columns, int stride, int data_offset)
{
  constexpr int keys       = 10'001;
  constexpr int valid_rows = 5;
  constexpr int all_rows   = 11;
  constexpr int64_t wide   = int64_t{1} << 32;
  const std::vector<int64_t> labels{
    0, 33, 0, keys - 1, 33, -1, keys, keys + 32, wide + 2, -wide + 3, wide + 33};
  const std::vector<float> weights{
    0.5f, 0.25f, 2.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  const float inf         = std::numeric_limits<float>::infinity();
  const float payload_nan = std::bit_cast<float>(uint32_t{0xffc12345u});
  const std::vector<float> scale{0.5f, 2.0f, -0.125f, 0.75f, -0.25f};
  std::vector<float> matrix(static_cast<size_t>(all_rows) * stride + data_offset, payload_nan);
  for (int row = 0; row < all_rows; ++row) {
    for (int col = 0; col < columns; ++col) {
      matrix[data_offset + row * stride + col] = row < valid_rows ? scale[row] * (col + 1) : inf;
    }
  }
  std::vector<float> prior(static_cast<size_t>(keys) * columns, -0.0f), result(prior.size());
  for (int col = 0; col < columns; ++col) {
    prior[33 * columns + col]         = 5.25f;
    prior[65 * columns + col]         = payload_nan;
    prior[(keys - 1) * columns + col] = -2.0f;
  }

  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  rmm::device_uvector<float> data(matrix.size(), stream), w(weights.size(), stream),
    sums(prior.size(), stream);
  rmm::device_uvector<int64_t> device_labels(labels.size(), stream);
  update_device(data.data(), matrix.data(), matrix.size(), stream);
  update_device(w.data(), weights.data(), weights.size(), stream);
  update_device(device_labels.data(), labels.data(), labels.size(), stream);

  for (const auto rows : {valid_rows, all_rows}) {
    for (const bool reset : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "rows=" << rows << " reset=" << reset);
      update_device(sums.data(), prior.data(), prior.size(), stream);
      reduce_rows_by_key(data.data() + data_offset,
                         stride,
                         device_labels.data(),
                         w.data(),
                         nullptr,
                         rows,
                         columns,
                         keys,
                         sums.data(),
                         stream.get(),
                         reset);
      update_host(result.data(), sums.data(), result.size(), stream);
      resource::sync_stream(handle);
      auto expected = reset ? std::vector<float>(prior.size(), 0.0f) : prior;
      for (int col = 0; col < columns; ++col) {
        // Key zero is observed even though its two valid terms cancel.
        expected[col]                        = 0.0f;
        expected[33 * columns + col]         = (reset ? 0.0f : 5.25f) + 0.25f * (col + 1);
        expected[(keys - 1) * columns + col] = (reset ? 0.0f : -2.0f) + 1.5f * (col + 1);
      }
      for (size_t i = 0; i < result.size(); ++i) {
        ASSERT_EQ(std::bit_cast<uint32_t>(result[i]), std::bit_cast<uint32_t>(expected[i]))
          << "key=" << i / columns << " col=" << i % columns;
      }
    }
  }
}

}  // namespace

TEST(ReduceRowsByKey, FP32GenericC16LabelsAndPresence) { check_general_bin_labels(16, 16, 0); }
TEST(ReduceRowsByKey, FP32GenericC4AlignedLabelsAndPresence) { check_general_bin_labels(4, 4, 0); }
TEST(ReduceRowsByKey, FP32GenericC4StridedLabelsAndPresence) { check_general_bin_labels(4, 7, 1); }

namespace {
using legacy_pointer = void (*)(
  const float*, int, const int*, const float*, char*, int, int, int, float*, cudaStream_t, bool);
using inferred_legacy =
  decltype(&raft::linalg::reduce_rows_by_key<const float*, const int*, float, float, int>);
static_assert(std::is_same_v<inferred_legacy, legacy_pointer>);

using workspace_pointer = void (*)(const float*,
                                   int,
                                   const int*,
                                   const float*,
                                   int,
                                   int,
                                   int,
                                   float*,
                                   cudaStream_t,
                                   raft::device_span<std::byte>,
                                   bool,
                                   bool);
using inferred_workspace =
  decltype(&raft::linalg::
             reduce_rows_by_key_with_workspace<const float*, const int*, float, float, int>);
static_assert(std::is_same_v<inferred_workspace, workspace_pointer>);
}  // namespace

TEST(ReduceRowsByKey, FP32WeightedTileMasksPreserveColumnAndRowOrder)
{
  constexpr int rows = 262'147, columns = 256, keys = 10;
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  std::vector<int64_t> labels(rows, (int64_t{1} << 32) + 2);
  std::vector<float> input(static_cast<std::size_t>(rows) * columns, 1.0f);
  std::vector<float> weights(rows, -0.5f);
  std::vector<float> expected(keys * columns, 0.0f), result(expected.size());
  // Place rows on both sides of mask-word and tile boundaries. Key 8 also
  // exercises the second key handled by warp zero in each tile.
  for (int row : {0, 31, 32, 511, 512, 513, rows - 1}) {
    const int key = row % 2 == 0 ? 8 : 1;
    labels[row]   = key;
    for (int col = 0; col < columns; ++col) {
      const float value = static_cast<float>((row % 13) + col - 128);
      input[static_cast<std::size_t>(row) * columns + col] = value;
      expected[key * columns + col] += weights[row] * value;
    }
  }
  labels[35] = -1;
  labels[36] = keys;
  // The first two products overflow binary32 and cancel in exact replay.
  for (int row : {7, 8}) {
    labels[row]  = 5;
    weights[row] = 2.0f;
    auto* from   = input.data() + row * columns;
    std::fill_n(from, columns, 0.0f);
    from[73] = row == 7 ? std::numeric_limits<float>::max() : -std::numeric_limits<float>::max();
    from[255] =
      row == 7 ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
  }
  expected[5 * columns + 255] = std::bit_cast<float>(0x7fc00000u);
  rmm::device_uvector<int64_t> d_keys(rows, stream);
  rmm::device_uvector<float> d_input(input.size(), stream), d_weights(rows, stream),
    sums(result.size(), stream);
  update_device(d_keys.data(), labels.data(), labels.size(), stream);
  update_device(d_input.data(), input.data(), input.size(), stream);
  update_device(d_weights.data(), weights.data(), weights.size(), stream);
  for (int repeat = 0; repeat < 2; ++repeat) {
    reduce_rows_by_key(d_input.data(),
                       columns,
                       d_keys.data(),
                       d_weights.data(),
                       nullptr,
                       rows,
                       columns,
                       keys,
                       sums.data(),
                       stream.get(),
                       true);
    update_host(result.data(), sums.data(), result.size(), stream);
    resource::sync_stream(handle);
    for (std::size_t i = 0; i < expected.size(); ++i) {
      ASSERT_EQ(std::bit_cast<uint32_t>(result[i]), std::bit_cast<uint32_t>(expected[i])) << i;
    }
  }
}

TEST(ReduceRowsByKey, FP64StreamWrapExactAndCallerWorkspace)
{
  constexpr int64_t rows = 262144, cols = 4, keys = 777, stride = 7;
  constexpr auto tiny = std::numeric_limits<double>::denorm_min();
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  std::vector<double> matrix(rows * stride + 1, 0.0), weights(rows, 1.0);
  std::vector<double> expected(keys * cols), actual(expected.size());
  std::vector<uint64_t> labels(rows, (uint64_t{1} << 32) + 1);
  int64_t row = 0;
  auto put = [&](uint64_t key, int col, double value) {
    labels[row] = key;
    matrix[1 + row * stride + col] = value;
    ++row;
  };
  const double high = std::nextafter(0x1p18, 0.0);
  put(1, 0, high);
  put(1, 0, -high);
  put(1, 0, 0x1p-41 + 0x1p-93);
  put(1, 0, -0x1p-41);
  expected[1 * cols + 0] = 0x1p-93;
  put(1, 1, 1.0);
  put(1, 1, 0x1p-53);
  put(1, 1, 0x1p-93);
  expected[1 * cols + 1] = std::nextafter(1.0, 2.0);
  put(1, 2, 0x1p901);
  put(1, 2, -0x1p901);
  put(1, 2, -0x1p-800);
  expected[1 * cols + 2] = -0x1p-800;
  put(1, 3, -tiny);
  expected[1 * cols + 3] = -tiny;
  put(2, 0, 0x1p901);
  put(2, 0, 0x1p845);
  expected[2 * cols + 0] = 0x1p901;
  put((uint64_t{1} << 32) + 1, 0, 0x1p901);
  put(keys - 1, 3, -0.25);
  expected[(keys - 1) * cols + 3] = -0.25;

  rmm::device_uvector<double> in(matrix.size(), stream), w(weights.size(), stream),
    out(expected.size(), stream);
  rmm::device_uvector<uint64_t> d_labels(labels.size(), stream);
  update_device(in.data(), matrix.data(), matrix.size(), stream);
  update_device(w.data(), weights.data(), weights.size(), stream);
  update_device(d_labels.data(), labels.data(), labels.size(), stream);
  for (bool weighted : {false, true}) {
    const auto* weight = weighted ? w.data() : nullptr;
    const auto bytes = reduce_rows_by_key_workspace_size<double>(stride, rows, cols, keys, weighted);
    ASSERT_GT(bytes, 7u);
    rmm::device_uvector<std::byte> scratch(bytes + 1, stream);
    auto check = [&] {
      update_host(actual.data(), out.data(), actual.size(), stream);
      resource::sync_stream(handle);
      for (std::size_t cell = 0; cell < expected.size(); ++cell) {
        ASSERT_EQ(std::bit_cast<uint64_t>(actual[cell]), std::bit_cast<uint64_t>(expected[cell]))
          << "cell " << cell << " weighted " << weighted;
      }
    };
    reduce_rows_by_key(in.data() + 1, stride, d_labels.data(), weight, nullptr,
                       rows, cols, keys, out.data(), stream.get());
    check();
    for (auto supplied : {bytes, std::size_t{1}, bytes}) {
      const raft::device_span<std::byte> span{scratch.data() + 1, supplied};
      reduce_rows_by_key_with_workspace(in.data() + 1, stride, d_labels.data(), weight,
                                        rows, cols, keys, out.data(), stream.get(), span, true);
      check();
    }
  }
}

TEST(ReduceRowsByKey, FP64C1Q52DenseReplayMatchesCallerWorkspace)
{
  constexpr int64_t rows = 262144, cols = 1, keys = 768, stride = 3;
  constexpr auto tiny = std::numeric_limits<double>::denorm_min();
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  std::vector<double> matrix(rows * stride, 0.0), weights(rows, 1.0), expected(keys), actual(keys);
  std::vector<uint64_t> labels(rows, (uint64_t{1} << 32) + 1);
  auto put = [&](int row, uint64_t key, double value) {
    labels[row]          = key;
    matrix[row * stride] = value;
  };
  for (int band = 0; band < 9; ++band) {
    const auto key = band * 32 + 2;
    put(3 * band, key, 0x1p900);
    put(3 * band + 1, key, -0x1p900);
    put(3 * band + 2, key, band & 1 ? -tiny : tiny);
    expected[key] = band & 1 ? -tiny : tiny;
  }
  // A certified q52 rounding witness has a different word from exact replay.
  put(40, 1, 0.25 + 0x1p-53);
  put(41, 1, 1.125);
  put(42, 1, -0.5);
  expected[1] = 0.875;
  put(43, (uint64_t{1} << 32) + 1, 4.0);

  rmm::device_uvector<double> in(matrix.size(), stream), w(weights.size(), stream),
    out(actual.size(), stream);
  rmm::device_uvector<uint64_t> d_labels(labels.size(), stream);
  update_device(in.data(), matrix.data(), matrix.size(), stream);
  update_device(w.data(), weights.data(), weights.size(), stream);
  update_device(d_labels.data(), labels.data(), labels.size(), stream);
  for (bool weighted : {false, true}) {
    const auto* weight = weighted ? w.data() : nullptr;
    const auto bytes =
      reduce_rows_by_key_workspace_size<double>(stride, rows, cols, keys, weighted);
    ASSERT_GT(bytes, 7u);
    rmm::device_uvector<std::byte> scratch(bytes + 1, stream);
    auto check_all = [&] {
      update_host(actual.data(), out.data(), actual.size(), stream);
      resource::sync_stream(handle);
      for (int64_t key = 0; key < keys; ++key) {
        ASSERT_EQ(std::bit_cast<uint64_t>(actual[key]), std::bit_cast<uint64_t>(expected[key]))
          << "key " << key << " weighted " << weighted;
      }
    };
    reduce_rows_by_key(in.data(),
                       stride,
                       d_labels.data(),
                       weight,
                       nullptr,
                       rows,
                       cols,
                       keys,
                       out.data(),
                       stream.get());
    check_all();
    for (auto supplied : {bytes, std::size_t{1}, bytes}) {
      const raft::device_span<std::byte> span{scratch.data() + 1, supplied};
      reduce_rows_by_key_with_workspace(in.data(),
                                        stride,
                                        d_labels.data(),
                                        weight,
                                        rows,
                                        cols,
                                        keys,
                                        out.data(),
                                        stream.get(),
                                        span,
                                        true);
      check_all();
    }
  }
}

TEST(ReduceRowsByKey, FP32FourColumnSampledWorkspaceAndReplay)
{
  constexpr int rows = 262145, keys = 8192, columns = 4, stride = 5;
  constexpr float tiny = std::numeric_limits<float>::denorm_min();
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  std::vector<int64_t> labels(rows, 11);
  std::vector<float> input(rows * stride, 0.0f), weights(rows, 1.0f);
  for (int row = 0; row < rows - 1; ++row) {
    const float sign        = (row & 1) ? -1.0f : 1.0f;
    input[row * stride]     = sign * 0.75f;
    input[row * stride + 1] = sign * 0x1p-45f;
    input[row * stride + 4] = std::numeric_limits<float>::infinity();
  }
  input[(rows - 1) * stride]     = 0.25f;
  input[(rows - 1) * stride + 1] = 0x1p-45f;
  weights[rows - 1]              = -0.5f;
  input[2]                       = std::numeric_limits<float>::max();
  input[stride + 2]              = -std::numeric_limits<float>::max();
  input[2 * stride + 2]          = tiny;
  input[3]                       = 1.0f;
  input[stride + 3]              = 0x1p-24f;
  input[2 * stride + 3]          = tiny;
  // Preserve cancellation in the hot columns when ignoring the invalid labels.
  labels[4] = labels[5] = (int64_t{1} << 32) + 11;
  rmm::device_uvector<int64_t> device_keys(rows, stream);
  rmm::device_uvector<float> data(input.size(), stream), weight(rows, stream),
    sums(keys * columns, stream);
  update_device(device_keys.data(), labels.data(), rows, stream);
  update_device(data.data(), input.data(), input.size(), stream);
  update_device(weight.data(), weights.data(), rows, stream);
  const auto plan =
    detail::rrbk_fp_two_plane::make_workspace_plan(stride, rows, columns, keys, true);
  const auto bytes = reduce_rows_by_key_workspace_size<float>(stride, rows, columns, keys, true);
  ASSERT_GT(bytes, plan.bytes + 7);
  rmm::device_uvector<std::byte> scratch(bytes + 1, stream);
  std::vector<float> actual(sums.size());
  for (auto capacity : {bytes, plan.bytes + 7}) {
    RAFT_CUDA_TRY(cudaMemsetAsync(sums.data(), 0xa5, sums.size() * sizeof(float), stream.get()));
    reduce_rows_by_key_with_workspace(data.data(),
                                      stride,
                                      device_keys.data(),
                                      weight.data(),
                                      rows,
                                      columns,
                                      keys,
                                      sums.data(),
                                      stream.get(),
                                      {scratch.data() + 1, capacity},
                                      true);
    update_host(actual.data(), sums.data(), actual.size(), stream);
    resource::sync_stream(handle);
    const float expected[] = {-0.125f, -0x1p-46f, tiny, 0x1.000002p0f};
    for (unsigned i = 0; i < actual.size(); ++i) {
      ASSERT_EQ(std::bit_cast<uint32_t>(actual[i]),
                std::bit_cast<uint32_t>(i / columns == 11 ? expected[i % columns] : 0.0f))
        << i;
    }
  }
}

TEST(ReduceRowsByKey, ReusesMisalignedWorkspaceAcrossCalls)
{
  constexpr int rows = 262147, keys = 10000, columns = 1;
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle);
  auto capacity = reduce_rows_by_key_workspace_size<float>(columns, rows, columns, keys);
  ASSERT_GT(capacity, 7u);
  EXPECT_EQ(reduce_rows_by_key_workspace_size<float>(columns, rows, columns, keys, false, false), 0u);

  std::vector<uint64_t> labels(rows, (uint64_t{1} << 32) + 3);
  labels[0] = labels[1] = 3;
  std::vector<float> data(rows, 1.0f), actual(keys);
  data[0] = -0.5f;
  rmm::device_uvector<uint64_t> d_labels(rows, stream);
  rmm::device_uvector<float> d_data(rows, stream), sums(keys, stream);
  rmm::device_uvector<std::byte> scratch(capacity + 1, stream);
  update_device(d_labels.data(), labels.data(), labels.size(), stream);
  update_device(d_data.data(), data.data(), data.size(), stream);
  const raft::device_span<std::byte> span{scratch.data() + 1, capacity};
  for (int i = 0; i < 2; ++i) {
    reduce_rows_by_key_with_workspace(d_data.data(),
                                      columns,
                                      d_labels.data(),
                                      static_cast<const float*>(nullptr),
                                      rows,
                                      columns,
                                      keys,
                                      sums.data(),
                                      stream.get(),
                                      span,
                                      true);
    update_host(actual.data(), sums.data(), actual.size(), stream);
    resource::sync_stream(handle);
    for (int key = 0; key < keys; ++key) {
      ASSERT_EQ(std::bit_cast<uint32_t>(actual[key]), std::bit_cast<uint32_t>(key == 3 ? 0.5f : 0.0f))
        << key;
    }
  }
}

TEST(ReduceRowsByKey, FP64ShardedHotKeysAndSparseReplay)
{
  constexpr int rows = 262'145, columns = 16, keys = 10000;
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle);
  std::vector<int64_t> labels(rows, (int64_t{1} << 32) + 3);
  std::vector<double> data(std::size_t{rows} * columns, 0.0), weights(rows, 1.0);
  for (int row = 0; row < 11000; ++row) {
    labels[row] = 3;
    const double term = row < 6000 ? 1.0 : -1.0;
    for (int c = 0; c < columns; ++c) {
      data[row * columns + c] = c % 2 == 0 ? term : -term;
    }
  }
  labels[11000] = 7;
  data[11000 * columns] = std::numeric_limits<double>::denorm_min();
  labels[11001] = 8;
  data[11001 * columns] = 0x1p-4 + 3 * 0x1p-56;
  data[11002 * columns] = 1.25;  // The full-width label excludes this row.
  rmm::device_uvector<int64_t> d_labels(rows, stream);
  rmm::device_uvector<double> d_input(data.size(), stream), d_weights(rows, stream),
    d_sums(keys * columns, stream);
  update_device(d_labels.data(), labels.data(), labels.size(), stream);
  update_device(d_input.data(), data.data(), data.size(), stream);
  update_device(d_weights.data(), weights.data(), weights.size(), stream);
  std::vector<double> actual(d_sums.size());
  for (bool weighted : {false, true}) {
    reduce_rows_by_key(d_input.data(), columns, d_labels.data(),
                       weighted ? d_weights.data() : nullptr, nullptr, rows, columns, keys,
                       d_sums.data(), stream.get());
    update_host(actual.data(), d_sums.data(), actual.size(), stream);
    resource::sync_stream(handle);
    for (int i = 0; i < keys * columns; ++i) {
      double expected = 0.0;
      if (i / columns == 3) { expected = i % 2 == 0 ? 1000.0 : -1000.0; }
      if (i == 7 * columns) { expected = std::numeric_limits<double>::denorm_min(); }
      if (i == 8 * columns) { expected = 0x1p-4; }
      ASSERT_EQ(std::bit_cast<uint64_t>(actual[i]), std::bit_cast<uint64_t>(expected)) << i;
    }
  }
}

TEST(ReduceRowsByKey, CompactFusedResetOverwritesAllKeys)
{
  constexpr int rows = 262'145;
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle);
  std::vector<int64_t> labels(rows, int64_t{1} << 32);
  std::fill_n(labels.begin(), 97, 7);
  labels.back() = 5;
  rmm::device_uvector<int64_t> device_labels(rows, stream);
  update_device(device_labels.data(), labels.data(), rows, stream);
  for (int cols : {1, 4, 16}) {
    const int keys = cols == 4 ? 1000 : 10000;
    std::vector<float> matrix(rows * cols, 3.0f);
    // The populated key exceeds the list limit and replays subnormals. Key 5
    // has a single regular term. All other keys must be set to positive zero.
    std::fill_n(matrix.begin(), 97 * cols, std::numeric_limits<float>::denorm_min());
    std::vector<float> output(keys * cols, std::numeric_limits<float>::quiet_NaN());
    rmm::device_uvector<float> device_matrix(matrix.size(), stream), sums(output.size(), stream);
    update_device(device_matrix.data(), matrix.data(), matrix.size(), stream);
    update_device(sums.data(), output.data(), output.size(), stream);
    reduce_rows_by_key(device_matrix.data(),
                       cols,
                       device_labels.data(),
                       static_cast<const float*>(nullptr),
                       nullptr,
                       rows,
                       cols,
                       keys,
                       sums.data(),
                       stream.get(),
                       true);
    update_host(output.data(), sums.data(), output.size(), stream);
    resource::sync_stream(handle);
    for (int i = 0; i < keys * cols; ++i) {
      const uint32_t expected = i / cols == 5   ? std::bit_cast<uint32_t>(3.0f)
                                : i / cols == 7 ? 97u
                                                : 0u;
      ASSERT_EQ(std::bit_cast<uint32_t>(output[i]), expected) << i;
    }
  }
}

TEST(ReduceRowsByKey, FP64SingleColumnSampledWindowReplaysOutliers)
{
  constexpr int rows = 262'145, keys = 1000;
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  std::vector<double> input(rows), actual(keys), expected(keys);
  std::vector<int64_t> labels(rows), scaled(keys, 0);
  for (int r = 0; r < rows; ++r) {
    const int key      = r % (keys - 3);
    const int64_t term = r % 3 == 0 ? 1 : (int64_t{1} << 48) * (r % 2 ? -1 : 1);
    labels[r]          = key;
    input[r]           = std::ldexp(static_cast<double>(term), -36);
    if (r < rows - 5) { scaled[key] += term; }
  }
  for (int k = 0; k < keys; ++k) {
    expected[k] = std::ldexp(static_cast<double>(scaled[k]), -36);
  }
  // Exceptional rows outside the sample still require a complete exact replay.
  const double tiny = std::numeric_limits<double>::denorm_min();
  labels[rows - 5] = labels[rows - 4] = labels[rows - 3] = keys - 1;
  input[rows - 5]                                        = 0x1p900;
  input[rows - 4]                                        = -0x1p900;
  input[rows - 3]                                        = tiny;
  expected.back()                                        = tiny;
  labels[rows - 2]                                       = -1;
  labels[rows - 1]                                       = (int64_t{1} << 32) + 1;
  rmm::device_uvector<int64_t> d_keys(rows, stream);
  rmm::device_uvector<double> d_input(rows, stream), sums(keys, stream);
  update_device(d_keys.data(), labels.data(), rows, stream);
  update_device(d_input.data(), input.data(), rows, stream);
  for (int rep = 0; rep < 2; ++rep) {
    reduce_rows_by_key(d_input.data(),
                       1,
                       d_keys.data(),
                       static_cast<const double*>(nullptr),
                       nullptr,
                       rows,
                       1,
                       keys,
                       sums.data(),
                       stream.get(),
                       true);
    update_host(actual.data(), sums.data(), keys, stream);
    resource::sync_stream(handle);
    for (int k = 0; k < keys; ++k) {
      ASSERT_EQ(std::bit_cast<uint64_t>(actual[k]), std::bit_cast<uint64_t>(expected[k])) << k;
    }
  }
}

TEST(ReduceRowsByKey, CompactReplayChecksFullLabelWidth)
{
  constexpr int rows = 4097, keys = 10000, target = 3;
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle);
  std::vector<int64_t> labels(rows, (int64_t{1} << 32) + target);
  std::fill_n(labels.begin(), 97, target);
  labels[97] = keys;
  labels[98] = -1;
  rmm::device_uvector<int64_t> device_keys(rows, stream);
  update_device(device_keys.data(), labels.data(), rows, stream);
  for (int columns : {1, 4}) {
    std::vector<float> matrix(rows * columns, 1.0f);
    // More than 64 small values force the exact replay of this output.
    std::fill_n(matrix.begin(), 97 * columns, std::numeric_limits<float>::denorm_min());
    rmm::device_uvector<float> input(matrix.size(), stream), sums(keys * columns, stream);
    update_device(input.data(), matrix.data(), matrix.size(), stream);
    for (bool reset : {false, true}) {
      std::vector<float> actual(sums.size(), std::numeric_limits<float>::denorm_min());
      update_device(sums.data(), actual.data(), actual.size(), stream);
      reduce_rows_by_key(input.data(), columns, device_keys.data(), nullptr, rows, columns,
                         keys, sums.data(), stream.get(), reset);
      update_host(actual.data(), sums.data(), actual.size(), stream);
      resource::sync_stream(handle);
      for (unsigned i = 0; i < actual.size(); ++i) {
        auto expected = static_cast<uint32_t>(i / columns == target ? 97 : 0) + (reset ? 0u : 1u);
        ASSERT_EQ(std::bit_cast<uint32_t>(actual[i]), expected) << "cell=" << i;
      }
    }
  }
}

TEST(ReduceRowsByKey, FP32FourColumnHybridRejectsAliased64BitLabels)
{
  constexpr int rows     = 262'147;
  constexpr int columns  = 4;
  constexpr int stride   = 7;
  constexpr uint64_t hot = 379;
  constexpr auto inf     = std::numeric_limits<float>::infinity();
  constexpr auto tiny    = std::numeric_limits<float>::denorm_min();
  std::vector<uint64_t> labels(rows, hot);
  std::vector<float> matrix(size_t{rows} * stride + 1, 0.0f);
  std::vector<float> weights(rows, 0.5f);
  labels[3]              = (uint64_t{1} << 32) | hot;
  labels[4]              = std::numeric_limits<uint64_t>::max();
  matrix[1]              = 2.0f;
  matrix[2]              = inf;
  matrix[3]              = 2 * tiny;
  matrix[4]              = -0.0f;
  matrix[1 + stride]     = 0x1p-23f;
  matrix[2 + stride]     = -inf;
  matrix[1 + 3 * stride] = 10.0f;
  matrix[1 + 4 * stride] = 20.0f;
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  rmm::device_uvector<uint64_t> device_labels(labels.size(), stream);
  rmm::device_uvector<float> data(matrix.size(), stream), w(weights.size(), stream);
  update_device(device_labels.data(), labels.data(), labels.size(), stream);
  update_device(data.data(), matrix.data(), matrix.size(), stream);
  update_device(w.data(), weights.data(), weights.size(), stream);
  for (int keys : {8192, 10000, 10001, 16384}) {
    SCOPED_TRACE(::testing::Message() << "keys=" << keys);
    std::vector<uint32_t> expected(keys * columns, 0u);
    expected[hot * columns]     = 0x3f800000u;  // An FP32 tie rounds to even.
    expected[hot * columns + 1] = 0x7fc00000u;
    expected[hot * columns + 2] = 1u;
    std::vector<float> result(expected.size());
    rmm::device_uvector<float> sums(result.size(), stream);
    for (int repeat = 0; repeat < 2; ++repeat) {
      reduce_rows_by_key(data.data() + 1,
                         stride,
                         device_labels.data(),
                         w.data(),
                         nullptr,
                         rows,
                         columns,
                         keys,
                         sums.data(),
                         stream.get());
      update_host(result.data(), sums.data(), result.size(), stream);
      resource::sync_stream(handle);
      for (std::size_t cell = 0; cell < expected.size(); ++cell) {
        ASSERT_EQ(std::bit_cast<uint32_t>(result[cell]), expected[cell]) << "cell=" << cell;
      }
    }
  }
}

TEST(ReduceRowsByKey, FP64FixedResidualRejectsAliasedWideLabels)
{
  constexpr int rows = 4, cols = 1, keys = 512;
  constexpr uint64_t hot = 3, empty = 4, alias = uint64_t{1} << 32;
  const uint64_t labels[rows] = {hot, alias + hot, hot, alias + empty};
  const double weights[rows]  = {1.0, 1.0, 0.5, 1.0};
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  rmm::device_uvector<uint64_t> device_labels(rows, stream);
  rmm::device_uvector<double> data(rows, stream), w(rows, stream), sums(keys, stream);
  update_device(device_labels.data(), labels, rows, stream);
  update_device(w.data(), weights, rows, stream);
  for (bool cold : {false, true}) {
    // The nonzero tiny product rounds to zero and forces exact weighted replay.
    const double input[rows] = {
      0.25, 1.0, cold ? std::numeric_limits<double>::denorm_min() : 0.0, 2.0};
    update_device(data.data(), input, rows, stream);
    for (bool reset : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "cold=" << cold << " reset=" << reset);
      std::vector<double> initial(keys, 7.0), actual(keys);
      update_device(sums.data(), initial.data(), keys, stream);
      reduce_rows_by_key(data.data(),
                         cols,
                         device_labels.data(),
                         w.data(),
                         nullptr,
                         rows,
                         cols,
                         keys,
                         sums.data(),
                         stream.get(),
                         reset);
      update_host(actual.data(), sums.data(), keys, stream);
      resource::sync_stream(handle);
      EXPECT_EQ(actual[hot], reset ? 0.25 : 7.25);
      EXPECT_EQ(actual[empty], reset ? 0.0 : 7.0);
    }
  }
}

TEST(ReduceRowsByKey, FP64ThreeLimbCarriesAndMixedReplay)
{
  constexpr int64_t rows = 262'147;
  constexpr int64_t keys = 513;
  const double max = std::numeric_limits<double>::max();
  const double tiny = std::numeric_limits<double>::denorm_min();
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::bit_cast<double>(uint64_t{0x7ff8000000000000ULL});
  const double payload_nan = std::bit_cast<double>(uint64_t{0xfff8000000000123ULL});
  const double off_limb = std::nextafter(0x1p-92, inf);
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  for (int64_t columns : {1, 4}) {
    SCOPED_TRACE(::testing::Message() << "columns=" << columns);
    const int64_t stride = columns + 3;
    std::vector<double> values(rows * stride + 1, 0.0);
    std::vector<uint64_t> labels(rows, std::numeric_limits<uint64_t>::max());
    std::vector<double> expected(keys * columns, 0.0), output(expected.size());
    int64_t position = 0;
    auto plant = [&](uint64_t key, const std::vector<double>& terms, double sum, bool alternate) {
      for (double value : terms) {
        labels[position] = key;
        for (int64_t col = 0; col < columns; ++col) {
          values[1 + position * stride + col] = alternate && col % 2 != 0 ? -value : value;
        }
        for (int64_t col = columns; col < stride; ++col) {
          values[1 + position * stride + col] = payload_nan;
        }
        ++position;
      }
      if (key < keys) {
        for (int64_t col = 0; col < columns; ++col) {
          expected[key * columns + col] = alternate && col % 2 != 0 ? -sum : sum;
        }
      }
    };
    plant(0, {2048.0}, 2048.0, true);
    plant(1, {1536.0, 1536.0, -2048.0}, 1024.0, true);
    plant(2, {0x1.fffffffffffffp39, 0x1p-92, -0x1.fffffffffffffp39}, 0x1p-92, true);
    plant(3, {0x1p40, off_limb, -0x1p40}, off_limb, true);
    plant(4, {1.0, 0x1p-53 + 0x1p-92}, std::nextafter(1.0, inf), true);
    plant(5, {max, max, -max}, max, true);
    plant(6, {max, max}, inf, true);
    plant(7, {inf, -inf}, nan, false);
    plant(8, {payload_nan}, nan, false);
    plant(9, {-0.0}, 0.0, false);
    plant(keys - 1, {0.25}, 0.25, true);
    plant((uint64_t{1} << 32) | 1, {inf}, 0.0, false);
    plant(std::numeric_limits<uint64_t>::max(), {inf}, 0.0, false);

    // In C4 this band contains more than 128 replay cells and a mixed
    // exponent span. More than one full-bin subpass is required.
    for (unsigned key = 128; key < 224; ++key) {
      if (key < 176) {
        plant(key, {0x1p200, 0x1p149, -0x1p200}, 0x1p149, true);
      } else {
        plant(key, {max, tiny, -max}, tiny, true);
      }
    }
    rmm::device_uvector<double> data(values.size(), stream), sums(expected.size(), stream);
    rmm::device_uvector<uint64_t> key_data(labels.size(), stream);
    for (int repeat = 0; repeat < 2; ++repeat) {
      update_device(data.data(), values.data(), values.size(), stream);
      update_device(key_data.data(), labels.data(), labels.size(), stream);
      reduce_rows_by_key(data.data() + 1,
                         stride,
                         key_data.data(),
                         static_cast<const double*>(nullptr),
                         nullptr,
                         rows,
                         columns,
                         keys,
                         sums.data(),
                         stream.get());
      update_host(output.data(), sums.data(), output.size(), stream);
      resource::sync_stream(handle);
      for (std::size_t cell = 0; cell < expected.size(); ++cell) {
        ASSERT_EQ(std::bit_cast<uint64_t>(output[cell]), std::bit_cast<uint64_t>(expected[cell]))
          << "cell=" << cell << " permutation=" << repeat;
      }
      std::reverse(labels.begin(), labels.end());
      for (int64_t row = 0; row < rows / 2; ++row) {
        for (int64_t col = 0; col < stride; ++col) {
          std::swap(values[1 + row * stride + col], values[1 + (rows - row - 1) * stride + col]);
        }
      }
    }
  }
}

TEST(ReduceRowsByKey, FP32C64ReplaysCancellationAcrossKeyBoundaries)
{
  constexpr int rows    = 262'145;
  constexpr int columns = 64;
  constexpr int keys    = 1'000;
  constexpr float tiny  = std::numeric_limits<float>::denorm_min();
  constexpr float inf   = std::numeric_limits<float>::infinity();
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  std::vector<float> values(rows * columns, 0.0f), weights(rows, 1.0f);
  std::vector<int64_t> labels(rows, (int64_t{1} << 32) + 5);
  std::vector<uint32_t> expected(keys * columns, 0u);
  int first = 0;
  int key   = 1;
  for (int degree : {1'023, 1'024, 1'025, 4'095, 4'096, 4'097}) {
    std::fill_n(labels.begin() + first, degree, key);
    const int last = first + degree - 1;
    // A subnormal must survive cancellation across row tiles. Another one
    // moves the second column just above the halfway point at one.
    values[first * columns]             = 0x1p100f;
    values[(first + 1) * columns]       = tiny;
    values[last * columns]              = -0x1p100f;
    values[first * columns + 1]         = 1.0f;
    values[(first + 1) * columns + 1]   = 0x1p-24f;
    values[last * columns + 1]          = tiny;
    values[first * columns + 2]         = inf;
    values[last * columns + 2]          = -inf;
    expected[key * columns]             = std::bit_cast<uint32_t>(tiny);
    expected[key * columns + 1]         = 0x3f800001u;
    expected[key * columns + 2]         = 0x7fc00000u;
    first += degree;
    key += 2;
  }
  values[(rows - 1) * columns] = inf;  // Invalid 64-bit label aliases key 5 after narrowing.
  values[3 * columns + 63]     = 0.75f;
  weights[3]                   = 0.5f;

  rmm::device_uvector<float> data(values.size(), stream), w(weights.size(), stream),
    sums(expected.size(), stream);
  rmm::device_uvector<int64_t> device_labels(labels.size(), stream);
  update_device(data.data(), values.data(), values.size(), stream);
  update_device(device_labels.data(), labels.data(), labels.size(), stream);
  update_device(w.data(), weights.data(), weights.size(), stream);
  std::vector<float> actual(expected.size());
  for (bool weighted : {false, true}) {
    const float* input_weights = weighted ? w.data() : nullptr;
    expected[columns + 63]     = std::bit_cast<uint32_t>(weighted ? 0.375f : 0.75f);
    reduce_rows_by_key(data.data(), columns, device_labels.data(), input_weights, nullptr,
                       rows, columns, keys, sums.data(), stream.get());
    update_host(actual.data(), sums.data(), actual.size(), stream);
    resource::sync_stream(handle);
    for (std::size_t cell = 0; cell < actual.size(); ++cell) {
      ASSERT_EQ(std::bit_cast<uint32_t>(actual[cell]), expected[cell])
        << "weighted=" << weighted << " cell=" << cell;
    }
  }
}

TEST(ReduceRowsByKey, SortedPathsIgnoreOutOfRangeLabels)
{
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle);
  constexpr int64_t columns = 4;
  for (int64_t key_count : {4, 5}) {
    for (bool empty : {false, true}) {
      std::vector<int64_t> labels = {-1, key_count, (int64_t{1} << 32) + 1, key_count + 1};
      if (!empty) { labels.insert(labels.end(), {0, 1, key_count - 1, 1}); }
      const auto rows = static_cast<int64_t>(labels.size());
      std::vector<float> input(rows * columns);
      std::vector<float> expected(key_count * columns, 0.0f);
      for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < columns; ++c) {
          input[r * columns + c] = static_cast<float>(r + c + 1);
          if (labels[r] >= 0 && labels[r] < key_count) {
            expected[labels[r] * columns + c] += input[r * columns + c];
          }
        }
      }
      rmm::device_uvector<float> values(input.size(), stream), sums(expected.size(), stream);
      rmm::device_uvector<int64_t> keys(labels.size(), stream);
      raft::update_device(values.data(), input.data(), input.size(), stream);
      raft::update_device(keys.data(), labels.data(), labels.size(), stream);
      const float* weights = nullptr;
      for (bool segmented : {true, false}) {
        RAFT_CUDA_TRY(cudaMemsetAsync(sums.data(), 0, sums.size() * sizeof(float), stream.get()));
        if (segmented) {
          detail::rrbk_seg(values.data(), columns, keys.data(), weights, rows, columns, key_count,
                           sums.data(), stream.get(), false);
        } else {
          detail::rrbk_csr(values.data(), columns, keys.data(), weights, rows, columns, key_count,
                           sums.data(), stream.get(), false);
        }
        std::vector<float> actual(expected.size());
        raft::update_host(actual.data(), sums.data(), actual.size(), stream);
        resource::sync_stream(handle);
        EXPECT_EQ(expected, actual) << "keys=" << key_count << " empty=" << empty
                                    << " segmented=" << segmented;
      }
    }
  }
}

}  // end namespace linalg
}  // end namespace raft
