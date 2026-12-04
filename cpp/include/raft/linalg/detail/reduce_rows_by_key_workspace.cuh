/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/device_span.hpp>
#include <rmm/device_buffer.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace raft::linalg::detail {

struct rrbk_no_caller_workspace {};

// All opted-in narrow paths partition scratch into 64- and 32-bit words.
constexpr std::size_t rrbk_workspace_alignment = alignof(std::uint64_t);

template <typename Workspace, typename Launch>
void rrbk_with_temporary_storage(std::size_t bytes,
                                 cudaStream_t stream,
                                 bool dry_run,
                                 Workspace workspace,
                                 Launch launch)
{
  if constexpr (std::is_same_v<Workspace, raft::device_span<std::byte>>) {
    if (workspace.data() != nullptr) {
      const auto address = reinterpret_cast<std::uintptr_t>(workspace.data());
      const auto adjustment =
        (rrbk_workspace_alignment - address % rrbk_workspace_alignment) % rrbk_workspace_alignment;
      if (workspace.size() >= bytes + adjustment) {
        if (!dry_run) { launch(workspace.data() + adjustment); }
        return;
      }
    }
  }
  rmm::device_buffer owned(bytes, stream);
  if (!dry_run) { launch(owned.data()); }
}

}  // namespace raft::linalg::detail
