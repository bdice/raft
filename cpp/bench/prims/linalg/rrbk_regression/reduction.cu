/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/detail/reduce_rows_by_key.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_profiler_api.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

__host__ __device__ uint64_t mix(uint64_t value)
{
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

template <typename T>
__global__ void fill_input(T* data, uint64_t count, uint64_t seed, bool weights)
{
  auto stride = uint64_t{blockDim.x} * gridDim.x;
  for (auto index = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; index < count;
       index += stride) {
    auto bits = mix(index + seed);
    auto unit = std::is_same_v<T, float> ? T(bits >> 40) * T(0x1p-24) : T(bits >> 11) * T(0x1p-53);
    data[index] = weights ? T(0.5) + unit : T(2) * unit - T(1);
  }
}

__global__ void evict_cache(uint64_t* data, uint64_t count, uint64_t generation)
{
  auto stride = uint64_t{blockDim.x} * gridDim.x;
  for (auto index = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; index < count;
       index += stride) {
    data[index] = index ^ generation;
  }
}

enum class fp64_input { lattice, full_mantissa, mixed_power, wide_power };

__global__ void fill_fp64_stress(double* data, uint64_t count, uint64_t seed, fp64_input family)
{
  const auto stride = uint64_t{blockDim.x} * gridDim.x;
  for (auto index = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; index < count;
       index += stride) {
    const auto bits     = mix(index + seed);
    const auto selector = mix(index + seed + 0x37cdab5e64396112ULL);
    // full_mantissa approximates uniform magnitudes below 1 while retaining
    // all 52 fraction bits. The other families sample binary exponents uniformly.
    int exponent = -1 - min(32, __clzll(selector));
    if (family == fp64_input::mixed_power) { exponent = static_cast<int>(selector % 57) - 40; }
    if (family == fp64_input::wide_power) { exponent = static_cast<int>(selector % 2001) - 1000; }
    const auto sign_and_fraction = bits & 0x800fffffffffffffULL;
    data[index] =
      __longlong_as_double(sign_and_fraction | (static_cast<uint64_t>(1023 + exponent) << 52));
  }
}

std::vector<uint32_t> make_keys(int64_t rows, uint32_t keys, uint64_t seed, bool zipf)
{
  std::vector<uint64_t> cumulative;
  if (zipf) {
    uint64_t total = 0;
    for (uint64_t rank = 1; rank <= keys; ++rank) {
      total += (uint64_t{1} << 32) / rank;
      cumulative.push_back(total);
    }
  }
  std::vector<uint32_t> result(rows);
  for (int64_t row = 0; row < rows; ++row) {
    auto bits = mix(row + seed);
    result[row] =
      zipf ? std::upper_bound(cumulative.begin(), cumulative.end(), bits % cumulative.back()) -
               cumulative.begin()
           : bits % keys;
  }
  return result;
}

template <typename T>
void copy_output(const rmm::device_uvector<T>& output, std::vector<T>& host, cudaStream_t stream)
{
  RAFT_CUDA_TRY(cudaMemcpyAsync(
    host.data(), output.data(), host.size() * sizeof(T), cudaMemcpyDeviceToHost, stream));
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
}

template <typename T>
uint64_t digest(const std::vector<T>& host)
{
  auto bytes    = reinterpret_cast<const unsigned char*>(host.data());
  uint64_t hash = 14695981039346656037ULL;
  for (std::size_t byte = 0; byte < host.size() * sizeof(T); ++byte) {
    hash = (hash ^ bytes[byte]) * 1099511628211ULL;
  }
  return hash;
}

template <typename T>
uint64_t digest(const rmm::device_uvector<T>& output, cudaStream_t stream)
{
  std::vector<T> host(output.size());
  copy_output(output, host, stream);
  return digest(host);
}

template <typename T>
void run(int64_t rows,
         int64_t keys,
         int64_t columns,
         int repeats,
         uint64_t seed,
         bool zipf,
         bool weighted,
         bool verify_repetitions,
         fp64_input family = fp64_input::lattice)
{
  raft::resources handle;
  auto stream      = raft::resource::get_cuda_stream(handle);
  auto cuda_stream = stream.get();
  int device       = 0;
  cudaDeviceProp props{};
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  RAFT_CUDA_TRY(cudaGetDeviceProperties(&props, device));
  auto evict_words = 4 * static_cast<uint64_t>(props.l2CacheSize) / sizeof(uint64_t);
  rmm::device_uvector<T> input(rows * columns, stream);
  rmm::device_uvector<T> weights(weighted ? rows : 0, stream);
  rmm::device_uvector<T> output(keys * columns, stream);
  rmm::device_uvector<uint32_t> device_keys(rows, stream);
  rmm::device_uvector<char> workspace(rows, stream);
  rmm::device_uvector<uint64_t> eviction(evict_words, stream);

  auto host_keys = make_keys(rows, keys, seed ^ 0x1234, zipf);
  RAFT_CUDA_TRY(cudaMemcpyAsync(device_keys.data(),
                                host_keys.data(),
                                rows * sizeof(uint32_t),
                                cudaMemcpyHostToDevice,
                                cuda_stream));
  if (family == fp64_input::lattice) {
    fill_input<<<4096, 256, 0, cuda_stream>>>(input.data(), input.size(), seed, false);
  } else if constexpr (std::is_same_v<T, double>) {
    fill_fp64_stress<<<4096, 256, 0, cuda_stream>>>(input.data(), input.size(), seed, family);
  } else {
    throw std::invalid_argument("FP64 input families require a double matrix");
  }
  if (weighted) {
    fill_input<<<4096, 256, 0, cuda_stream>>>(weights.data(), weights.size(), seed ^ 0x8765, true);
  }

  auto reduce = [&] {
    raft::linalg::detail::reduce_rows_by_key(input.data(),
                                             columns,
                                             device_keys.data(),
                                             weighted ? weights.data() : nullptr,
                                             workspace.data(),
                                             rows,
                                             columns,
                                             keys,
                                             output.data(),
                                             cuda_stream,
                                             true);
  };
  reduce();
  std::vector<T> baseline, actual;
  const auto warmup_digest = [&] {
    if (!verify_repetitions) { return digest(output, cuda_stream); }
    baseline.resize(output.size());
    actual.resize(output.size());
    copy_output(output, baseline, cuda_stream);
    return digest(baseline);
  }();
  cudaEvent_t start{}, stop{};
  RAFT_CUDA_TRY(cudaEventCreate(&start));
  RAFT_CUDA_TRY(cudaEventCreate(&stop));
  bool capture = std::getenv("RAFT_PROFILE") != nullptr;
  std::vector<float> times(repeats);
  int first_mismatch = -1;
  for (int repetition = 0; repetition < repeats; ++repetition) {
    evict_cache<<<4096, 256, 0, cuda_stream>>>(eviction.data(), evict_words, repetition);
    if (capture) {
      RAFT_CUDA_TRY(cudaStreamSynchronize(cuda_stream));
      RAFT_CUDA_TRY(cudaProfilerStart());
    }
    RAFT_CUDA_TRY(cudaEventRecord(start, cuda_stream));
    reduce();
    RAFT_CUDA_TRY(cudaEventRecord(stop, cuda_stream));
    RAFT_CUDA_TRY(cudaEventSynchronize(stop));
    if (capture) { RAFT_CUDA_TRY(cudaProfilerStop()); }
    RAFT_CUDA_TRY(cudaEventElapsedTime(&times[repetition], start, stop));
    if (verify_repetitions) {
      copy_output(output, actual, cuda_stream);
      if (std::memcmp(baseline.data(), actual.data(), actual.size() * sizeof(T)) != 0) {
        first_mismatch = repetition;
        break;
      }
    }
  }
  RAFT_CUDA_TRY(cudaEventDestroy(start));
  RAFT_CUDA_TRY(cudaEventDestroy(stop));
  if (first_mismatch >= 0) {
    throw std::runtime_error("Reduction output differs from warm-up at repetition " +
                             std::to_string(first_mismatch));
  }
  const auto measured_digest = verify_repetitions ? digest(actual) : digest(output, cuda_stream);
  for (int repetition = 0; repetition < repeats; ++repetition) {
    std::printf("%d,%.9f,%016llx,%016llx\n",
                repetition,
                times[repetition],
                static_cast<unsigned long long>(warmup_digest),
                static_cast<unsigned long long>(measured_digest));
  }
}

template <typename T>
std::vector<T> verify_reduction(const std::vector<T>& input,
                                const std::vector<uint32_t>& keys,
                                const std::vector<T>& weights,
                                int64_t columns,
                                int64_t key_count)
{
  raft::resources handle;
  auto stream         = raft::resource::get_cuda_stream(handle);
  auto cuda_stream    = stream.get();
  auto copy_to_device = [cuda_stream](auto& device, const auto& host) {
    if (!host.empty()) {
      RAFT_CUDA_TRY(cudaMemcpyAsync(device.data(),
                                    host.data(),
                                    host.size() * sizeof(host[0]),
                                    cudaMemcpyHostToDevice,
                                    cuda_stream));
    }
  };
  rmm::device_uvector<T> d_input(input.size(), stream);
  rmm::device_uvector<T> d_weights(weights.size(), stream);
  rmm::device_uvector<uint32_t> d_keys(keys.size(), stream);
  rmm::device_uvector<char> workspace(keys.size(), stream);
  rmm::device_uvector<T> d_output(key_count * columns, stream);
  copy_to_device(d_input, input);
  copy_to_device(d_weights, weights);
  copy_to_device(d_keys, keys);
  std::vector<T> first(d_output.size()), output(d_output.size());
  for (int repetition = 0; repetition < 5; ++repetition) {
    raft::linalg::detail::reduce_rows_by_key(d_input.data(),
                                             columns,
                                             d_keys.data(),
                                             weights.empty() ? nullptr : d_weights.data(),
                                             workspace.data(),
                                             static_cast<int64_t>(keys.size()),
                                             columns,
                                             key_count,
                                             d_output.data(),
                                             cuda_stream,
                                             true);
    copy_output(d_output, output, cuda_stream);
    if (repetition == 0) { first = output; }
    if (std::memcmp(first.data(), output.data(), output.size() * sizeof(T)) != 0) {
      throw std::runtime_error("Validation case produced different output bits across repeats");
    }
  }
  return first;
}

template <typename T>
void verify_cancellation(int64_t rows, int64_t columns, int64_t key_count)
{
  std::vector<T> input(rows * columns), weights(rows);
  std::vector<uint32_t> keys(rows);
  std::vector<long double> reference(key_count * columns), scale(reference.size());
  for (int64_t row = 0; row < rows; ++row) {
    auto random  = mix(row);
    keys[row]    = row % 4 == 0 ? 0 : random % (key_count - 1);
    weights[row] = std::ldexp(random & 1 ? T(-1) : T(1), int((random >> 1) % 7) - 3);
    for (int64_t column = 0; column < columns; ++column) {
      auto bits  = mix(row * columns + column + 3208);
      auto value = std::ldexp(bits & 1 ? T(-1) : T(1), (int((bits >> 1) % 11) - 5) * 4);
      input[row * columns + column] = value;
      auto product                  = static_cast<long double>(value) * weights[row];
      auto index                    = keys[row] * columns + column;
      reference[index] += product;
      scale[index] += std::abs(product);
    }
  }
  auto output       = verify_reduction(input, keys, weights, columns, key_count);
  long double worst = 0;
  for (std::size_t index = 0; index < output.size(); ++index) {
    auto error = std::abs(static_cast<long double>(output[index]) - reference[index]);
    if (!std::isfinite(error) || error > 32 * std::numeric_limits<T>::epsilon() * scale[index]) {
      throw std::runtime_error("Validation case exceeded its scaled forward-error bound");
    }
    if (scale[index]) { worst = std::max(worst, error / scale[index]); }
  }
  std::printf("%s,%lld,%lld,%lld,%.12Le\n",
              std::is_same_v<T, float> ? "float" : "double",
              static_cast<long long>(rows),
              static_cast<long long>(columns),
              static_cast<long long>(key_count),
              worst);
}

void verify()
{
  verify_cancellation<float>(1024, 4, 8);
  verify_cancellation<float>(8192, 100, 64);
  verify_cancellation<float>(10000, 1, 10000);
  verify_cancellation<float>(8192, 128, 512);
  verify_cancellation<float>(4096, 768, 256);
  verify_cancellation<double>(8192, 1, 10000);
  verify_cancellation<double>(8192, 100, 64);
  verify_cancellation<double>(4096, 768, 256);

  const float infinity = std::numeric_limits<float>::infinity();
  const float smallest = std::numeric_limits<float>::denorm_min();
  auto bins            = verify_reduction(std::vector<float>{1.0f,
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
                                                             -infinity},
                               std::vector<uint32_t>{0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4},
                               std::vector<float>{},
                               1,
                               10000);
  if (bins[0] != std::nextafter(1.0f, infinity) || bins[1] != std::nextafter(-1.0f, -infinity) ||
      bins[2] != smallest || std::bit_cast<uint32_t>(bins[3]) != 0x7fc00000u ||
      std::bit_cast<uint32_t>(bins[4]) != 0x7fc00000u) {
    throw std::runtime_error("Exact FP32 bins failed midpoint, subnormal, or NaN validation");
  }
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    if (argc == 2 && std::string(argv[1]) == "verify") {
      verify();
      return 0;
    }
    if (argc < 9) {
      std::fprintf(stderr,
                   "usage: reduction verify | float|double uniform|zipf weighted|unweighted ROWS "
                   "KEYS COLUMNS REPEATS SEED [--verify] "
                   "[--fp64-input lattice|full_mantissa|mixed_power|wide_power]\n");
      return 2;
    }
    std::string dtype = argv[1], distribution = argv[2], weighting = argv[3];
    bool verify_repetitions = false;
    fp64_input family       = fp64_input::lattice;
    for (int i = 9; i < argc; ++i) {
      const std::string_view key(argv[i]);
      if (key == "--verify") {
        verify_repetitions = true;
      } else if (key == "--fp64-input" && dtype == "double" && i + 1 < argc) {
        const std::string_view name(argv[++i]);
        if (name == "lattice") {
          family = fp64_input::lattice;
        } else if (name == "full_mantissa") {
          family = fp64_input::full_mantissa;
        } else if (name == "mixed_power") {
          family = fp64_input::mixed_power;
        } else if (name == "wide_power") {
          family = fp64_input::wide_power;
        } else {
          throw std::invalid_argument("Unknown FP64 input family: " + std::string(name));
        }
      } else {
        throw std::invalid_argument("Invalid reduction option: " + std::string(key));
      }
    }
    auto rows    = std::stoll(argv[4]);
    auto keys    = std::stoll(argv[5]);
    auto columns = std::stoll(argv[6]);
    auto repeats = std::stoi(argv[7]);
    auto seed    = std::stoull(argv[8]);
    if ((dtype != "float" && dtype != "double") ||
        (distribution != "uniform" && distribution != "zipf") ||
        (weighting != "weighted" && weighting != "unweighted") || rows <= 0 || keys <= 0 ||
        keys > UINT32_MAX || columns <= 0 || repeats <= 0 ||
        rows > std::numeric_limits<int64_t>::max() / columns ||
        keys > std::numeric_limits<int64_t>::max() / columns) {
      throw std::invalid_argument("Invalid reduction benchmark parameters");
    }
    if (dtype == "float") {
      run<float>(rows, keys, columns, repeats, seed, distribution == "zipf", weighting == "weighted",
                 verify_repetitions);
    } else {
      run<double>(rows,
                  keys,
                  columns,
                  repeats,
                  seed,
                  distribution == "zipf",
                  weighting == "weighted",
                  verify_repetitions,
                  family);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
