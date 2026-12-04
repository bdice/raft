/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_profiler_api.h>

#include <cuvs/cluster/kmeans.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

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

__global__ void compare_centroids(const float* current,
                                  const float* expected,
                                  int64_t size,
                                  unsigned* mismatch)
{
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
       i += stride) {
    if (__float_as_uint(current[i]) != __float_as_uint(expected[i])) {
      atomicOr(mismatch, 1u);
      return;
    }
  }
}

int main(int argc, char** argv)
{
  const bool save = argc == 10 && std::string(argv[8]) == "--write-centroids";
  const bool verify = (argc == 8 || save) && std::string(argv[7]) == "--verify";
  if (argc != 7 && !verify) {
    std::cerr << "usage: benchmark ROWS FEATURES CLUSTERS ITERS SEED REPETITIONS "
                 "[--verify [--write-centroids FILE]]\n";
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

    const bool capture  = std::getenv("RAFT_PROFILE") != nullptr;
    const int64_t count = centroids.size();
    rmm::device_uvector<float> reference(verify ? count : 0, stream);
    rmm::device_uvector<unsigned> mismatch(verify ? 1 : 0, stream);
    if (verify) {
      RAFT_CUDA_TRY(cudaMemsetAsync(mismatch.data(), 0, sizeof(unsigned), stream.get()));
    }
    for (int repetition = -1; repetition < repetitions; ++repetition) {
      if (capture && repetition >= 0) { RAFT_CUDA_TRY(cudaProfilerStart()); }
      const auto start = std::chrono::steady_clock::now();
      cuvs::cluster::kmeans::fit(resources, params, input, centroids.view());
      raft::resource::sync_stream(resources);
      const auto elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (capture && repetition >= 0) { RAFT_CUDA_TRY(cudaProfilerStop()); }
      if (verify) {
        if (repetition < 0) {
          RAFT_CUDA_TRY(cudaMemcpyAsync(reference.data(),
                                        centroids.data_handle(),
                                        count * sizeof(float),
                                        cudaMemcpyDeviceToDevice,
                                        stream.get()));
        } else {
          compare_centroids<<<4096, 256, 0, stream.get()>>>(
            centroids.data_handle(), reference.data(), count, mismatch.data());
          RAFT_CUDA_TRY(cudaPeekAtLastError());
        }
        raft::resource::sync_stream(resources);
      }
      if (repetition >= 0) {
        std::cout << rows << ',' << features << ',' << clusters << ',' << iterations << ',' << seed
                  << ',' << repetition << ',' << std::setprecision(12) << elapsed << std::endl;
      }
    }
    if (verify) {
      unsigned changed = 0;
      RAFT_CUDA_TRY(cudaMemcpyAsync(
        &changed, mismatch.data(), sizeof(changed), cudaMemcpyDeviceToHost, stream.get()));
      raft::resource::sync_stream(resources);
      if (changed) { throw std::runtime_error("centroid bits differ between repeated fits"); }
      const auto* bytes = reinterpret_cast<const unsigned char*>(centroids.data_handle());
      const size_t size = static_cast<size_t>(count) * sizeof(float);
      std::vector<unsigned char> chunk(std::min<size_t>(size, 1u << 20));
      std::ofstream output;
      if (save) {
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.open(argv[9], std::ios::binary);
      }
      uint64_t hash = 14695981039346656037ull;
      for (size_t offset = 0; offset < size; offset += chunk.size()) {
        const auto length = std::min(chunk.size(), size - offset);
        RAFT_CUDA_TRY(cudaMemcpy(chunk.data(), bytes + offset, length, cudaMemcpyDeviceToHost));
        if (save) { output.write(reinterpret_cast<const char*>(chunk.data()), length); }
        for (size_t i = 0; i < length; ++i) {
          hash = (hash ^ chunk[i]) * 1099511628211ull;
        }
      }
      if (save) { output.close(); }
      std::cout << "centroid_fnv1a64," << std::hex << std::setfill('0') << std::setw(16) << hash
                << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
