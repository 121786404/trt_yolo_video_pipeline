#include "graph/cuda/core/GpuMemory.h"

#include "graph/cuda/tools/cuda_tools.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <map>
#include <set>
#include <stdexcept>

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

std::shared_ptr<CudaPrimaryContext> sharedPrimaryContext(int deviceId) {
    static std::mutex mutex;
    static std::map<int, std::weak_ptr<CudaPrimaryContext>> contexts;
    std::lock_guard<std::mutex> lock(mutex);
    auto context = contexts[deviceId].lock();
    if (!context) {
        context = std::make_shared<CudaPrimaryContext>(deviceId);
        contexts[deviceId] = context;
    }
    return context;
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
    (void)deviceId;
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
            if (asyncAllocation && stream) {
                cudaFreeAsync(ptr, stream);
            } else {
                cudaFree(ptr);
            }
            break;
        }
    }
}

GpuBuffer::GpuBuffer(int deviceId) : deviceId_(resolveDevice(deviceId)) {
    context_ = sharedPrimaryContext(deviceId_);
}

GpuBuffer::~GpuBuffer() {
    release();
}

void *GpuBuffer::deviceData(size_t size, bool zeroInitialize) {
    auto contextGuard = activateContext();
    if (!contextGuard) {
        throw std::runtime_error("failed to activate GPU buffer context");
    }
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
    auto contextGuard = activateContext();
    if (!contextGuard) {
        throw std::runtime_error("failed to activate GPU buffer context");
    }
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
    auto contextGuard = activateContext();
    if (device_ && ownsDevice_) {
        if (!contextGuard) {
            return;
        }
        GpuAllocator::free(GpuMemoryKind::DEVICE, device_, deviceSize_, 256, deviceId_, stream_,
                           asyncDevice_);
    }
    device_ = nullptr;
    deviceSize_ = 0;
    ownsDevice_ = true;
    asyncDevice_ = false;
}

void GpuBuffer::releaseHost() {
    auto contextGuard = activateContext();
    if (host_ && ownsHost_) {
        if (!contextGuard) {
            return;
        }
        GpuAllocator::free(GpuMemoryKind::PINNED, host_, hostSize_, 64, deviceId_, nullptr, false);
    }
    host_ = nullptr;
    hostSize_ = 0;
    ownsHost_ = true;
}

CudaContextGuard GpuBuffer::activateContext() const {
    return context_ ? context_->push() : CudaContextGuard(nullptr);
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
