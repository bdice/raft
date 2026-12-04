/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/util/cudart_utils.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <optional>

#if CUDART_VERSION >= 12080 && __has_include(<rmm/mr/cuda_memory_resource.hpp>) && \
  __has_include(<rmm/mr/per_device_resource.hpp>)
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#define RAFT_RRBK_DETAIL_HAS_ASYNC_SCRATCH
#endif

namespace raft::linalg::detail {

#if defined(RAFT_RRBK_DETAIL_HAS_ASYNC_SCRATCH)
namespace rrbk_scratch_detail {

// Use the exact typed cast when the active CCCL headers expose it. An unqualified
// call adds cuda::mr overloads through ADL, including when CCCL is supplied
// independently of the toolkit. Older headers select this nonmatching overload.
template <typename Resource>
std::nullptr_t resource_cast(...) noexcept
{
  return nullptr;
}

inline bool is_stock_cuda_resource(rmm::device_async_resource_ref resource)
{
  return resource_cast<rmm::mr::cuda_memory_resource>(&resource) != nullptr;
}

inline void clear_optional_error(cudaError_t status)
{
  if (cudaPeekAtLastError() == status) { (void)cudaGetLastError(); }
}

inline void* try_allocate(std::size_t bytes, cudaStream_t stream)
{
  cudaStreamCaptureStatus capture{};
  const auto capture_status = cudaStreamIsCapturing(stream, &capture);
  if (capture_status == cudaErrorStreamCaptureImplicit) {
    clear_optional_error(capture_status);
    return nullptr;
  }
  RAFT_CUDA_TRY(capture_status);
  if (capture != cudaStreamCaptureStatusNone) { return nullptr; }

  int device;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  if (stream != nullptr && stream != cudaStreamPerThread && stream != cudaStreamLegacy) {
    int stream_device;
    RAFT_CUDA_TRY(cudaStreamGetDevice(stream, &stream_device));
    if (device != stream_device) { return nullptr; }
  }
  int supports_pools;
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&supports_pools, cudaDevAttrMemoryPoolsSupported, device));
  if (supports_pools == 0) { return nullptr; }

  cudaMemPool_t current_pool{}, default_pool{};
  RAFT_CUDA_TRY(cudaDeviceGetMemPool(&current_pool, device));
  RAFT_CUDA_TRY(cudaDeviceGetDefaultMemPool(&default_pool, device));
  if (current_pool != default_pool) { return nullptr; }

  // Use the handle checked above even if another thread changes the current pool.
  // The runtime owns the default pool and the allocation never changes its policy.
  void* allocation  = nullptr;
  const auto status = cudaMallocFromPoolAsync(&allocation, bytes, default_pool, stream);
  if (status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported) {
    clear_optional_error(status);
    return nullptr;
  }
  RAFT_CUDA_TRY(status);
  return allocation;
}

}  // namespace rrbk_scratch_detail
#endif

// Stack-owned scratch for callers whose full lifetime is ordered on stream.
// The only substituted resource is the final, stateless cuda_memory_resource
// type, whether implicit or explicitly installed. Wrapped or custom resources
// retain the same allocation, deallocation, and stream semantics as device_buffer.
class rrbk_scratch_buffer {
 public:
  rrbk_scratch_buffer(std::size_t bytes, cudaStream_t stream, bool allow_async) : stream_(stream)
  {
#if defined(RAFT_RRBK_DETAIL_HAS_ASYNC_SCRATCH)
    constexpr std::size_t min_bytes = std::size_t{1} << 20;
    constexpr std::size_t max_bytes = std::size_t{64} << 20;
    auto resource                   = rmm::mr::get_current_device_resource_ref();
    if (allow_async && bytes > min_bytes && bytes <= max_bytes &&
        rrbk_scratch_detail::is_stock_cuda_resource(resource)) {
      native_ = rrbk_scratch_detail::try_allocate(bytes, stream_);
      if (native_ != nullptr) { return; }
    }
    fallback_.emplace(bytes, stream_, resource);
#else
    (void)allow_async;
    fallback_.emplace(bytes, stream_);
#endif
  }

  rrbk_scratch_buffer(const rrbk_scratch_buffer&)            = delete;
  rrbk_scratch_buffer& operator=(const rrbk_scratch_buffer&) = delete;

  ~rrbk_scratch_buffer() noexcept
  {
#if defined(RAFT_RRBK_DETAIL_HAS_ASYNC_SCRATCH)
    // Both call sites enqueue every scratch access before this same-stream free.
    // Do not try a synchronous free if the runtime reports an error here.
    if (native_ != nullptr) { RAFT_CUDA_TRY_NO_THROW(cudaFreeAsync(native_, stream_)); }
#endif
  }

  [[nodiscard]] void* data() { return fallback_ ? fallback_->data() : native_; }
  [[nodiscard]] bool uses_async_default_pool() const { return native_ != nullptr; }

 private:
  cudaStream_t stream_;
  void* native_ = nullptr;
  std::optional<rmm::device_buffer> fallback_;
};

}  // namespace raft::linalg::detail

#undef RAFT_RRBK_DETAIL_HAS_ASYNC_SCRATCH
