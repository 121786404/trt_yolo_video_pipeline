// SPDX-FileCopyrightText: Copyright (c) 2022-2025 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from the CV-CUDA v0.16 workspace descriptor model.
#pragma once

#include "graph/cuda/core/GpuMemory.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace video_pipeline::graph {

struct GpuWorkspaceRequirements {
    GpuMemoryRequirements host;
    GpuMemoryRequirements pinned;
    GpuMemoryRequirements device;
};

struct GpuWorkspaceData {
    GpuMemoryBlock host;
    GpuMemoryBlock pinned;
    GpuMemoryBlock device;
};

class GpuWorkspace {
public:
    explicit GpuWorkspace(int deviceId = -1, cudaStream_t stream = nullptr);
    ~GpuWorkspace();

    GpuWorkspace(const GpuWorkspace &) = delete;
    GpuWorkspace &operator=(const GpuWorkspace &) = delete;

    void reserve(const GpuWorkspaceRequirements &requirements);

    void *hostData(size_t size, size_t alignment = 64);
    void *pinnedData(size_t size, size_t alignment = 64);
    void *deviceData(size_t size, size_t alignment = 256,
                     bool zeroInitialize = false);

    const GpuWorkspaceData &data() const { return data_; }
    void wait(cudaStream_t stream);
    void recordReady(cudaStream_t stream);
    void setStream(cudaStream_t stream);
    cudaStream_t stream() const { return stream_; }

private:
    void resizeHost(size_t size, size_t alignment);
    void ensureEvents();

    int deviceId_ = 0;
    cudaStream_t stream_ = nullptr;
    std::vector<uint8_t> hostStorage_;
    std::shared_ptr<GpuBuffer> storage_;
    GpuWorkspaceData data_;
};

}  // namespace video_pipeline::graph
