#include "GpuWorkspace.h"

#include "graph/cuda/tools/cuda_tools.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace video_pipeline::graph {
namespace {

void validateAlignment(size_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("GPU workspace alignment must be a power of two");
    }
}

}  // namespace

GpuWorkspace::GpuWorkspace(int deviceId, cudaStream_t stream)
    : stream_(stream), storage_(std::make_shared<GpuBuffer>(deviceId)) {
    deviceId_ = storage_->deviceId();
    storage_->setStream(stream);
}

GpuWorkspace::~GpuWorkspace() {
    auto contextGuard = storage_->activateContext();
    if (!contextGuard) {
        return;
    }
    if (data_.pinned.ready) {
        cudaEventDestroy(data_.pinned.ready);
    }
    if (data_.device.ready) {
        cudaEventDestroy(data_.device.ready);
    }
}

void GpuWorkspace::setStream(cudaStream_t stream) {
    if (stream_ && stream && stream_ != stream) {
        recordReady(stream_);
        wait(stream);
    }
    stream_ = stream;
    storage_->setStream(stream);
}

void GpuWorkspace::resizeHost(size_t size, size_t alignment) {
    validateAlignment(alignment);
    if (hostStorage_.size() < size + alignment) {
        hostStorage_.resize(size + alignment);
    }
    uintptr_t base = reinterpret_cast<uintptr_t>(hostStorage_.data());
    uintptr_t aligned = (base + alignment - 1) & ~(alignment - 1);
    data_.host.data = reinterpret_cast<void *>(aligned);
    data_.host.requirements = {size, alignment};
}

void GpuWorkspace::reserve(const GpuWorkspaceRequirements &requirements) {
    if (requirements.host.size) {
        resizeHost(requirements.host.size, requirements.host.alignment);
    }
    if (requirements.pinned.size) {
        pinnedData(requirements.pinned.size, requirements.pinned.alignment);
    }
    if (requirements.device.size) {
        deviceData(requirements.device.size, requirements.device.alignment, false);
    }
}

void *GpuWorkspace::hostData(size_t size, size_t alignment) {
    resizeHost(size, alignment);
    return data_.host.data;
}

void *GpuWorkspace::pinnedData(size_t size, size_t alignment) {
    validateAlignment(alignment);
    data_.pinned.requirements = {size, alignment};
    data_.pinned.data = storage_->hostData(size + alignment);
    uintptr_t base = reinterpret_cast<uintptr_t>(data_.pinned.data);
    uintptr_t aligned = (base + alignment - 1) & ~(alignment - 1);
    data_.pinned.data = reinterpret_cast<void *>(aligned);
    return data_.pinned.data;
}

void *GpuWorkspace::deviceData(size_t size, size_t alignment, bool zeroInitialize) {
    validateAlignment(alignment);
    data_.device.requirements = {size, alignment};
    data_.device.data = storage_->deviceData(size + alignment, zeroInitialize);
    uintptr_t base = reinterpret_cast<uintptr_t>(data_.device.data);
    uintptr_t aligned = (base + alignment - 1) & ~(alignment - 1);
    data_.device.data = reinterpret_cast<void *>(aligned);
    return data_.device.data;
}

void GpuWorkspace::ensureEvents() {
    auto contextGuard = storage_->activateContext();
    if (!contextGuard) {
        throw std::runtime_error("failed to activate GPU workspace context");
    }
    if (!data_.pinned.ready) {
        checkCudaRuntime(cudaEventCreateWithFlags(&data_.pinned.ready, cudaEventDisableTiming));
    }
    if (!data_.device.ready) {
        checkCudaRuntime(cudaEventCreateWithFlags(&data_.device.ready, cudaEventDisableTiming));
    }
}

void GpuWorkspace::wait(cudaStream_t stream) {
    auto contextGuard = storage_->activateContext();
    if (!contextGuard) {
        throw std::runtime_error("failed to activate GPU workspace context");
    }
    ensureEvents();
    checkCudaRuntime(cudaStreamWaitEvent(stream, data_.pinned.ready, 0));
    checkCudaRuntime(cudaStreamWaitEvent(stream, data_.device.ready, 0));
}

void GpuWorkspace::recordReady(cudaStream_t stream) {
    auto contextGuard = storage_->activateContext();
    if (!contextGuard) {
        throw std::runtime_error("failed to activate GPU workspace context");
    }
    ensureEvents();
    checkCudaRuntime(cudaEventRecord(data_.pinned.ready, stream));
    checkCudaRuntime(cudaEventRecord(data_.device.ready, stream));
}

}  // namespace video_pipeline::graph
