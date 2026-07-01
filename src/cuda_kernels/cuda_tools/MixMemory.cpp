//
// Created by Lenovo on 24-7-12.
//

#include "MixMemory.h"
#include "cuda_tools.h"
#include <cstring>
#include <mutex>
#include <set>

namespace CUDA {

// 把 device 默认内存池的 release threshold 设为 MAX：空闲块保留在池里复用，不还给 OS
// (还给 OS 会触发同步)。每个 device 只设一次。单卡(device0)场景这里基本就一项。
static void ensure_async_pool_configured(int device_id) {
    static std::mutex    mtx;
    static std::set<int> done;
    std::lock_guard<std::mutex> lock(mtx);
    if (done.count(device_id))
        return;
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, device_id) == cudaSuccess && pool) {
        uint64_t thresh = UINT64_MAX;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thresh);
    }
    done.insert(device_id);
}

inline static int get_device(int device_id) {
    if (device_id != CURRENT_DEVICE_ID) {
        CUDATools::check_device_id(device_id);
        return device_id;
    }

    checkCudaRuntime(cudaGetDevice(&device_id));
    return device_id;
}


MixMemory::MixMemory(int device_id) {
    device_id_ = get_device(device_id);
}

MixMemory::MixMemory(void *cpu, size_t cpu_size, void *gpu, size_t gpu_size) {
    reference_data(cpu, cpu_size, gpu, gpu_size);
}

void MixMemory::reference_data(void *cpu, size_t cpu_size, void *gpu, size_t gpu_size) {
    release_all();

    if (cpu == nullptr || cpu_size == 0) {
        cpu      = nullptr;
        cpu_size = 0;
    }

    if (gpu == nullptr || gpu_size == 0) {
        gpu      = nullptr;
        gpu_size = 0;
    }

    this->cpu_      = cpu;
    this->cpu_size_ = cpu_size;
    this->gpu_      = gpu;
    this->gpu_size_ = gpu_size;

    this->owner_cpu_ = !(cpu && cpu_size > 0);
    this->owner_gpu_ = !(gpu && gpu_size > 0);
    checkCudaRuntime(cudaGetDevice(&device_id_));
}

MixMemory::~MixMemory() {
    release_all();
}

void *MixMemory::gpu(size_t size, bool zero_init) {
    if (gpu_size_ < size) {
        release_gpu();

        gpu_size_ = size;
        CUDATools::AutoDevice auto_device_exchange(device_id_);
        if (stream_) {
            // 流序 + 池化分配：不做设备级同步，不会把其他实例的 stream 串起来。
            ensure_async_pool_configured(device_id_);
            checkCudaRuntime(cudaMallocAsync(&gpu_, size, stream_));
            if (zero_init)
                checkCudaRuntime(cudaMemsetAsync(gpu_, 0, size, stream_));
            gpu_async_ = true;
        } else {
            checkCudaRuntime(cudaMalloc(&gpu_, size));
            if (zero_init)
                checkCudaRuntime(cudaMemset(gpu_, 0, size));
            gpu_async_ = false;
        }
    }
    return gpu_;
}

void *MixMemory::cpu(size_t size) {
    if (cpu_size_ < size) {
        release_cpu();

        cpu_size_ = size;
        CUDATools::AutoDevice auto_device_exchange(device_id_);
        checkCudaRuntime(cudaMallocHost(&cpu_, size));
        Assert(cpu_ != nullptr);
        memset(cpu_, 0, size);
    }
    return cpu_;
}

void MixMemory::release_cpu() {
    if (cpu_) {
        if (owner_cpu_) {
            CUDATools::AutoDevice auto_device_exchange(device_id_);
            checkCudaRuntime(cudaFreeHost(cpu_));
        }
        cpu_ = nullptr;
    }
    cpu_size_ = 0;
}

void MixMemory::release_gpu() {
    if (gpu_) {
        if (owner_gpu_) {
            CUDATools::AutoDevice auto_device_exchange(device_id_);
            // cudaMallocAsync 的内存必须 cudaFreeAsync 释放(在同一/有效 stream 上，
            // 排在所有使用之后)；普通 cudaMalloc 的用 cudaFree。
            if (gpu_async_ && stream_) {
                checkCudaRuntime(cudaFreeAsync(gpu_, stream_));
            } else {
                checkCudaRuntime(cudaFree(gpu_));
            }
        }
        gpu_       = nullptr;
        gpu_async_ = false;
    }
    gpu_size_ = 0;
}

void MixMemory::release_all() {
    release_cpu();
    release_gpu();
}


}  // namespace CUDA