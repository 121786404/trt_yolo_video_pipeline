#include "graph/cuda/core/GpuMemory.h"

#include "graph/cuda/tools/cuda_tools.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>

namespace video_pipeline::graph {
namespace {

int resolveDevice(int deviceId) {
    if (deviceId >= 0) {
        video_pipeline::cuda::check_device_id(deviceId);
        return deviceId;
    }
    checkCudaRuntime(cudaGetDevice(&deviceId));
    return deviceId;
}

void configureAsyncPool(int deviceId) {
    static std::mutex mutex;
    static std::set<int> configured;
    std::lock_guard<std::mutex> lock(mutex);
    if (!configured.insert(deviceId).second) {
        return;
    }

    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, deviceId) == cudaSuccess && pool) {
        uint64_t threshold = UINT64_MAX;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
    }
}

}  // namespace

void *GpuAllocator::allocate(GpuMemoryKind kind, size_t size, size_t alignment,
                             int deviceId, cudaStream_t stream) {
    if (size == 0) {
        return nullptr;
    }

    void *ptr = nullptr;
    switch (kind) {
        case GpuMemoryKind::HOST: {
            alignment = std::max(alignment, sizeof(void *));
            if (posix_memalign(&ptr, alignment, size) != 0) {
                ptr = nullptr;
            }
            break;
        }
        case GpuMemoryKind::PINNED:
            checkCudaRuntime(cudaMallocHost(&ptr, size));
            break;
        case GpuMemoryKind::DEVICE: {
            video_pipeline::cuda::AutoDevice device(resolveDevice(deviceId));
            if (stream) {
                configureAsyncPool(resolveDevice(deviceId));
                checkCudaRuntime(cudaMallocAsync(&ptr, size, stream));
            } else {
                checkCudaRuntime(cudaMalloc(&ptr, size));
            }
            break;
        }
    }
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void GpuAllocator::free(GpuMemoryKind kind, void *ptr, size_t, size_t,
                        int deviceId, cudaStream_t stream, bool asyncAllocation) noexcept {
    if (!ptr) {
        return;
    }
    switch (kind) {
        case GpuMemoryKind::HOST:
            std::free(ptr);
            break;
        case GpuMemoryKind::PINNED:
            cudaFreeHost(ptr);
            break;
        case GpuMemoryKind::DEVICE: {
            int previousDevice = 0;
            cudaGetDevice(&previousDevice);
            if (previousDevice != deviceId) {
                cudaSetDevice(deviceId);
            }
            if (asyncAllocation && stream) {
                cudaFreeAsync(ptr, stream);
            } else {
                cudaFree(ptr);
            }
            if (previousDevice != deviceId) {
                cudaSetDevice(previousDevice);
            }
            break;
        }
    }
}

GpuBuffer::GpuBuffer(int deviceId) : deviceId_(resolveDevice(deviceId)) {}

GpuBuffer::~GpuBuffer() {
    release();
}

void *GpuBuffer::deviceData(size_t size, bool zeroInitialize) {
    if (deviceSize_ < size) {
        releaseDevice();
        device_ = GpuAllocator::allocate(GpuMemoryKind::DEVICE, size, 256,
                                         deviceId_, stream_);
        deviceSize_ = size;
        ownsDevice_ = true;
        asyncDevice_ = stream_ != nullptr;
        if (zeroInitialize) {
            if (stream_) {
                checkCudaRuntime(cudaMemsetAsync(device_, 0, size, stream_));
            } else {
                checkCudaRuntime(cudaMemset(device_, 0, size));
            }
        }
    }
    return device_;
}

void *GpuBuffer::hostData(size_t size) {
    if (hostSize_ < size) {
        releaseHost();
        host_ = GpuAllocator::allocate(GpuMemoryKind::PINNED, size, 64,
                                       deviceId_, nullptr);
        hostSize_ = size;
        ownsHost_ = true;
        std::memset(host_, 0, size);
    }
    return host_;
}

void GpuBuffer::releaseDevice() {
    if (device_ && ownsDevice_) {
        GpuAllocator::free(GpuMemoryKind::DEVICE, device_, deviceSize_, 256, deviceId_, stream_,
                           asyncDevice_);
    }
    device_ = nullptr;
    deviceSize_ = 0;
    ownsDevice_ = true;
    asyncDevice_ = false;
}

void GpuBuffer::releaseHost() {
    if (host_ && ownsHost_) {
        GpuAllocator::free(GpuMemoryKind::PINNED, host_, hostSize_, 64, deviceId_, nullptr, false);
    }
    host_ = nullptr;
    hostSize_ = 0;
    ownsHost_ = true;
}

void GpuBuffer::release() {
    releaseHost();
    releaseDevice();
    externalOwner_.reset();
}

void GpuBuffer::wrap(void *host, size_t hostSize, void *device, size_t deviceSize,
                     std::shared_ptr<void> owner) {
    release();
    host_ = host;
    hostSize_ = host ? hostSize : 0;
    ownsHost_ = false;
    device_ = device;
    deviceSize_ = device ? deviceSize : 0;
    ownsDevice_ = false;
    externalOwner_ = std::move(owner);
}

}  // namespace video_pipeline::graph
