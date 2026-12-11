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

#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <gtest/gtest.h>

#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <tuple>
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

// Exercise privatized, exact-bin and sorted reductions, including sparse groups and wide rows.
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
  // Exercise privatized, exact-bin and sorted reductions at different occupancies.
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

TEST(ReduceRowsByKey, ExactBinsRoundAfterAddingPriorOutput)
{
  constexpr int nkeys = 10000;
  const float maximum = std::numeric_limits<float>::max();
  const std::vector<float> inputs{maximum, maximum, 0x1p-24f, 0x1p-54f};
  const std::vector<int> labels{0, 0, 1, 1};
  std::vector<float> initial(nkeys, -0.0f);
  initial[0] = -maximum;
  initial[1] = 1.0f;
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  rmm::device_uvector<float> data(inputs.size(), stream), sums(nkeys, stream);
  rmm::device_uvector<int> keys(labels.size(), stream);
  raft::update_device(keys.data(), labels.data(), labels.size(), stream);
  raft::update_device(data.data(), inputs.data(), inputs.size(), stream);
  raft::update_device(sums.data(), initial.data(), initial.size(), stream);
  reduce_rows_by_key(data.data(),
                     1,
                     keys.data(),
                     static_cast<char*>(nullptr),
                     int(inputs.size()),
                     1,
                     nkeys,
                     sums.data(),
                     stream.get(),
                     false);
  float result[2];
  raft::update_host(result, sums.data(), 2, stream);
  resource::sync_stream(handle);
  EXPECT_EQ(result[0], maximum);
  EXPECT_EQ(result[1], std::nextafter(1.0f, 2.0f));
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

TEST(ReduceRowsByKeyDryRun, Allocations)
{
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle).get();
  // Exercise privatized, exact-bin and sorted reductions at different occupancies.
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

TEST(ReduceRowsByKey, ShortGroupsPreserveEmptyKeysAcrossTiles)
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
    // Preserve the caller's NaN payload for an occupied key and an empty key.
    for (const int key : {1, 2}) {
      initial[key * columns] = expected[key * columns] = std::bit_cast<float>(uint32_t{0x7fc12345});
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

TEST(ReduceRowsByKey, ShortGroupsResetEmptyAndOccupiedKeys)
{
  constexpr int rows = 129, columns = 33, keys = 257;
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  rmm::device_uvector<float> data(rows * columns, stream), sums(keys * columns, stream);
  rmm::device_uvector<uint32_t> labels(rows, stream);
  std::vector<float> input(data.size(), 1.0f), output(sums.size(), -3.0f);
  std::vector<uint32_t> host_labels(rows, keys - 1);
  raft::update_device(data.data(), input.data(), input.size(), stream);
  raft::update_device(labels.data(), host_labels.data(), host_labels.size(), stream);
  raft::update_device(sums.data(), output.data(), output.size(), stream);
  reduce_rows_by_key(data.data(),
                     columns,
                     labels.data(),
                     static_cast<char*>(nullptr),
                     rows,
                     columns,
                     keys,
                     sums.data(),
                     stream.get(),
                     true);
  raft::update_host(output.data(), sums.data(), output.size(), stream);
  resource::sync_stream(handle);
  std::vector<float> expected(sums.size(), 0.0f);
  std::fill_n(expected.end() - columns, columns, static_cast<float>(rows));
  EXPECT_EQ(std::memcmp(output.data(), expected.data(), output.size() * sizeof(float)), 0);
}

TEST(ReduceRowsByKey, ShortGroupsRetainCorrectionsAndHandleOverflow)
{
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  for (const auto [keys, columns] : {std::pair{16, 128}, std::pair{16, 256}, std::pair{512, 256}}) {
    const int rows = columns == 128 ? 65536 : 8192;
    SCOPED_TRACE(::testing::Message() << "keys=" << keys << " columns=" << columns);
    std::vector<int> labels(rows, 0);
    std::vector<float> input(rows * columns, 0.0f);
    // Rows 0, 4 and 8 exercise cancellation in the eight-column and full-warp layouts.
    const float maximum = std::numeric_limits<float>::max();
    input[0] = input[4 * columns] = maximum;
    input[8 * columns]            = -maximum;
    input[3]                      = 0x1p25f;
    input[4 * columns + 3]        = 1.0f;
    input[8 * columns + 3]        = -0x1p25f;
    input[1]                      = std::bit_cast<float>(uint32_t{0x7fc12345});
    input[4]                      = 0x1p80f;
    input[4 * columns + 4]        = 1.0f;
    input[8 * columns + 4]        = -0x1p80f;
    input[2]                      = std::numeric_limits<float>::infinity();
    input[columns + 2]            = -std::numeric_limits<float>::infinity();
    // Separate the same three terms by warp-sized or 512-row windows.
    const int warp_step                = keys == 512 ? 32 : 512;
    input[5]                           = 0x1p80f;
    input[warp_step * columns + 5]     = 1.0f;
    input[2 * warp_step * columns + 5] = -0x1p80f;
    input[6]                           = 0x1p80f;
    input[4 * columns + 6]             = 1.0f;
    input[warp_step * columns + 6]     = -0x1p80f;
    input[7]                           = 0x1p25f;
    input[warp_step * columns + 7]     = 1.0f;
    input[2 * warp_step * columns + 7] = -0x1p25f;
    // Check the last tile, including row 65,535 in the largest input.
    input[(rows - 1) * columns + 8] = 17.0f;
    rmm::device_uvector<int> d_labels(rows, stream);
    rmm::device_uvector<float> data(input.size(), stream), sums(keys * columns, stream);
    raft::update_device(d_labels.data(), labels.data(), labels.size(), stream);
    raft::update_device(data.data(), input.data(), input.size(), stream);
    reduce_rows_by_key(data.data(),
                       columns,
                       d_labels.data(),
                       static_cast<char*>(nullptr),
                       rows,
                       columns,
                       keys,
                       sums.data(),
                       stream.get(),
                       true);
    float actual[9]{};
    raft::update_host(actual, sums.data(), 9, stream);
    resource::sync_stream(handle);
    EXPECT_EQ(actual[0], maximum);
    EXPECT_EQ(actual[3], 1.0f);
    EXPECT_EQ(actual[4], 1.0f);
    EXPECT_EQ(actual[5], 1.0f);
    EXPECT_EQ(actual[6], 1.0f);
    EXPECT_EQ(actual[7], 1.0f);
    EXPECT_EQ(actual[8], 17.0f);
    EXPECT_EQ(std::bit_cast<uint32_t>(actual[1]), 0x7fc00000u);
    EXPECT_EQ(std::bit_cast<uint32_t>(actual[2]), 0x7fc00000u);
  }
}

TEST(ReduceRowsByKey, SortScratchHonorsConfiguredPool)
{
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle).get();
  rmm::mr::pool_memory_resource pool(
    rmm::mr::get_current_device_resource_ref(), 2U << 20, 2U << 20);
  struct RestoreResource {
    cuda::mr::any_resource<cuda::mr::device_accessible> previous;
    ~RestoreResource() { rmm::mr::set_current_device_resource(std::move(previous)); }
  } restore{rmm::mr::set_current_device_resource(pool)};
  // The installed pool is capped at 2 MiB. A larger request must reach that pool.
  EXPECT_THROW(detail::rrbk_scratch_buffer(3 * 1024 * 1024, stream, true), rmm::bad_alloc);
  detail::rrbk_scratch_buffer scratch(1536 * 1024, stream, true);
  EXPECT_FALSE(scratch.uses_async_default_pool());
  RAFT_CUDA_TRY(cudaMemsetAsync(scratch.data(), 0, 1536 * 1024, stream));
  resource::sync_stream(handle);
}

struct SortedBatchInput {
  int columns;
  int split;

  __host__ __device__ float operator()(int64_t i) const
  {
    const auto row = i / columns;
    if (i % columns == 1 && row == 0) { return std::numeric_limits<float>::quiet_NaN(); }
    if (i % columns != 0) { return 0.0f; }
    if (row < 2) { return FLT_MAX; }
    return row == split ? -FLT_MAX : 0.0f;
  }
};

TEST(ReduceRowsByKey, SortedFloatKeepsWidePartialsAcrossBatches)
{
  constexpr int columns = 17, keys = 1000;
  constexpr int split = detail::kCsrBatchRows;
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle);
  auto data   = thrust::make_transform_iterator(thrust::make_counting_iterator(int64_t{0}),
                                              SortedBatchInput{columns, split});
  auto labels = thrust::make_constant_iterator(0);
  const float missing_nan = std::bit_cast<float>(uint32_t{0x7fc34567});
  for (const int rows : {2048, split + 1}) {
    std::vector<float> output(keys * columns, -0.0f);
    output[columns + 1] = missing_nan;
    rmm::device_uvector<float> device_output(output.size(), stream);
    raft::update_device(device_output.data(), output.data(), output.size(), stream);
    reduce_rows_by_key(data,
                       columns,
                       labels,
                       static_cast<char*>(nullptr),
                       rows,
                       columns,
                       keys,
                       device_output.data(),
                       stream.get(),
                       false);
    raft::update_host(output.data(), device_output.data(), output.size(), stream);
    resource::sync_stream(handle);
    EXPECT_EQ(output[0], rows > split ? FLT_MAX : std::numeric_limits<float>::infinity());
    EXPECT_EQ(std::bit_cast<uint32_t>(output[1]), 0x7fc00000u);
    EXPECT_EQ(std::bit_cast<uint32_t>(output[columns]), 0x80000000u);
    EXPECT_EQ(std::bit_cast<uint32_t>(output[columns + 1]), std::bit_cast<uint32_t>(missing_nan));
  }
}

TEST(ReduceRowsByKey, SortedRowsRetainCorrectionsAndReplayOverflow)
{
  constexpr int rows = 2048, keys = 1000, columns = 64;
  raft::resources handle;
  const auto stream = resource::get_cuda_stream(handle);
  auto labels       = thrust::make_constant_iterator(0);
  std::vector<float> weights(rows, 1.0f);
  weights[1] = 0.5f;
  rmm::device_uvector<float> device_weights(rows, stream), sums(keys * columns, stream);
  raft::update_device(device_weights.data(), weights.data(), weights.size(), stream);
  for (const int stride : {columns, columns + 3}) {
    std::vector<float> input(rows * stride, 0.0f);
    input[0]          = 0x1p70f;
    input[stride]     = 2.0f;
    input[2 * stride] = -0x1p70f;
    input[1] = input[stride + 1] = FLT_MAX;
    input[2 * stride + 1]        = -FLT_MAX;
    rmm::device_uvector<float> data(input.size(), stream);
    raft::update_device(data.data(), input.data(), input.size(), stream);
    for (bool weighted : {false, true}) {
      reduce_rows_by_key(data.data(),
                         stride,
                         labels,
                         weighted ? device_weights.data() : nullptr,
                         nullptr,
                         rows,
                         columns,
                         keys,
                         sums.data(),
                         stream.get(),
                         true);
      float output[2]{};
      raft::update_host(output, sums.data(), 2, stream);
      resource::sync_stream(handle);
      EXPECT_EQ(output[0], weighted ? 1.0f : 2.0f);
      EXPECT_EQ(output[1], weighted ? 0.5f * FLT_MAX : FLT_MAX);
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

  // Exercise privatized reductions and ordinary exact bins with previous output values.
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
    reduce_rows_by_key(data.data(),
                       columns,
                       device_labels.data(),
                       static_cast<char*>(nullptr),
                       rows,
                       columns,
                       keys,
                       sums.data(),
                       stream.get(),
                       false);
    std::vector<float> actual(initial.size());
    raft::update_host(actual.data(), sums.data(), actual.size(), stream);
    resource::sync_stream(handle);

    auto expected = initial;
    std::fill_n(expected.begin(), columns, 0.0f);  // An occupied key really adds its zero delta.
    std::fill_n(expected.begin() + columns, columns, 5.0f);
    EXPECT_EQ(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)), 0);
  }
}

TEST(ReduceRowsByKey, SortedRowsIgnoreOutOfRangeLabels)
{
  raft::resources handle;
  auto stream               = resource::get_cuda_stream(handle);
  constexpr int64_t columns = 17;
  // The largest compact sentinel fits in uint16_t; the next shape needs wide keys.
  for (int64_t key_count : {65535, 65536}) {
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
      reduce_rows_by_key(values.data(),
                         columns,
                         keys.data(),
                         static_cast<char*>(nullptr),
                         rows,
                         columns,
                         key_count,
                         sums.data(),
                         stream.get(),
                         true);
      std::vector<float> actual(expected.size());
      raft::update_host(actual.data(), sums.data(), actual.size(), stream);
      resource::sync_stream(handle);
      EXPECT_EQ(expected, actual) << "keys=" << key_count << " empty=" << empty;
    }
  }
}

}  // end namespace linalg
}  // end namespace raft
