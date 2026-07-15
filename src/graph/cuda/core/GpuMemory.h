// SPDX-FileCopyrightText: Copyright (c) 2022-2025 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//
// The descriptor split follows CV-CUDA v0.16.0. Names and allocation behavior
// are project-specific to avoid ABI and symbol conflicts with nvcv/cvcuda.
#pragma once

#include "graph/cuda/core/CudaPrimaryContext.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace video_pipeline::graph {

enum class GpuMemoryKind : int {
    HOST = 0,
    PINNED = 1,
    DEVICE = 2,
};

struct GpuMemoryRequirements {
    size_t size = 0;
    size_t alignment = 1;
};

struct GpuMemoryBlock {
    GpuMemoryRequirements requirements;
    void                 *data = nullptr;
    cudaEvent_t           ready = nullptr;
};

class GpuAllocator {
public:
    static void *allocate(GpuMemoryKind kind, size_t size, size_t alignment,
                          int deviceId, cudaStream_t stream);
    static void free(GpuMemoryKind kind, void *ptr, size_t size, size_t alignment,
                     int deviceId, cudaStream_t stream, bool asyncAllocation) noexcept;
};

// Reusable paired pinned-host/device storage. It is a storage primitive only;
// image and tensor semantics live in GpuImage and GpuTensor.
class GpuBuffer {
public:
    explicit GpuBuffer(int deviceId = -1);
    ~GpuBuffer();

    GpuBuffer(const GpuBuffer &) = delete;
    GpuBuffer &operator=(const GpuBuffer &) = delete;

    void *deviceData(size_t size, bool zeroInitialize = true);
    void *hostData(size_t size);

    void releaseDevice();
    void releaseHost();
    void release();

    void wrap(void *host, size_t hostSize, void *device, size_t deviceSize,
              std::shared_ptr<void> owner = {});

    void setStream(cudaStream_t stream) { stream_ = stream; }
    cudaStream_t stream() const { return stream_; }
    int deviceId() const { return deviceId_; }
    CudaContextGuard activateContext() const;

    void *deviceData() const { return device_; }
    void *hostData() const { return host_; }
    size_t deviceSize() const { return deviceSize_; }
    size_t hostSize() const { return hostSize_; }

private:
    int deviceId_ = 0;
    // The allocation context must outlive every pointer, including frames that
    // remain in graph queues after the producing codec has stopped.
    std::shared_ptr<CudaPrimaryContext> context_;
    cudaStream_t stream_ = nullptr;

    void *host_ = nullptr;
    size_t hostSize_ = 0;
    bool ownsHost_ = true;

    void *device_ = nullptr;
    size_t deviceSize_ = 0;
    bool ownsDevice_ = true;
    bool asyncDevice_ = false;

    std::shared_ptr<void> externalOwner_;
};

}  // namespace video_pipeline::graph
