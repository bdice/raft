/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuda_profiler_api.h>

#include <cuvs/cluster/kmeans.hpp>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

__global__ void fill_uniform(float* data, uint64_t size, uint64_t seed)
{
  auto index  = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  auto stride = uint64_t{blockDim.x} * gridDim.x;
  for (; index < size; index += stride) {
    auto bits = index + seed + 0x9e3779b97f4a7c15ULL;
    bits      = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9ULL;
    bits      = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
    bits ^= bits >> 31;
    data[index] = static_cast<float>(bits >> 40) * 0x1p-24f;
  }
}

int main(int argc, char** argv)
{
  if (argc != 7) {
    std::cerr << "usage: benchmark ROWS FEATURES CLUSTERS ITERS SEED REPETITIONS\n";
    return 2;
  }
  try {
    const int64_t rows     = std::stoll(argv[1]);
    const int64_t features = std::stoll(argv[2]);
    const int64_t clusters = std::stoll(argv[3]);
    const auto iterations  = std::stoi(argv[4]);
    const auto seed        = std::stoull(argv[5]);
    const auto repetitions = std::stoi(argv[6]);
    if (features < 1 || clusters < 1 || rows < clusters || iterations < 1 || repetitions < 1) {
      throw std::invalid_argument("invalid benchmark shape or iteration count");
    }
    raft::device_resources resources;
    auto data      = raft::make_device_matrix<float, int64_t>(resources, rows, features);
    auto centroids = raft::make_device_matrix<float, int64_t>(resources, clusters, features);
    auto stream    = raft::resource::get_cuda_stream(resources);
    fill_uniform<<<4096, 256, 0, stream.get()>>>(data.data_handle(), rows * features, seed);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    raft::resource::sync_stream(resources);
    const auto input =
      raft::make_device_matrix_view<const float, int64_t>(data.data_handle(), rows, features);
    cuvs::cluster::kmeans::balanced_params params;
    params.n_iters = iterations;

    const bool capture = std::getenv("RAFT_PROFILE") != nullptr;
    for (int repetition = -1; repetition < repetitions; ++repetition) {
      if (capture && repetition >= 0) { RAFT_CUDA_TRY(cudaProfilerStart()); }
      const auto start = std::chrono::steady_clock::now();
      cuvs::cluster::kmeans::fit(resources, params, input, centroids.view());
      raft::resource::sync_stream(resources);
      const auto elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (capture && repetition >= 0) { RAFT_CUDA_TRY(cudaProfilerStop()); }
      if (repetition >= 0) {
        std::cout << rows << ',' << features << ',' << clusters << ',' << iterations << ',' << seed
                  << ',' << repetition << ',' << std::setprecision(12) << elapsed << std::endl;
      }
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
