//
// Created by lijin on 2023/12/21.
//

#include "cuda_tools.h"

#include "graph/cuda/core/CudaPrimaryContext.h"

/*
 *  系统关于CUDA的功能函数
 */

namespace video_pipeline::cuda {

bool check_driver(CUresult e, const char *call, int line, const char *file) {
    if (e != CUDA_SUCCESS) {
        const char *message = nullptr;
        const char *name    = nullptr;
        cuGetErrorString(e, &message);
        cuGetErrorName(e, &name);
        std::fprintf(stderr, "CUDA Driver error %s # %s, code = %s [ %d ] in file %s:%d\n",
                     call, message, name, e, file, line);
        return false;
    }
    return true;
}

bool check_runtime(cudaError_t e, const char *call, int line, const char *file) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA Runtime error %s # %s, code = %s [ %d ] in file %s:%d\n",
                     call, cudaGetErrorString(e), cudaGetErrorName(e), e, file, line);
        return false;
    }
    return true;
}

bool check_device_id(int device_id) {
    int device_count = -1;
    checkCudaRuntime(cudaGetDeviceCount(&device_count));
    if (device_id < 0 || device_id >= device_count) {
        std::fprintf(stderr, "Invalid CUDA device id: %d, count = %d\n", device_id, device_count);
        return false;
    }
    return true;
}

int current_device_id() {
    int device_id = 0;
    checkCudaRuntime(cudaGetDevice(&device_id));
    return device_id;
}

dim3 grid_dims(int numJobs) {
    int numBlockThreads = numJobs < GPU_BLOCK_THREADS ? numJobs : GPU_BLOCK_THREADS;
    return dim3(((numJobs + numBlockThreads - 1) / (float)numBlockThreads));
}

dim3 block_dims(int numJobs) {
    return numJobs < GPU_BLOCK_THREADS ? numJobs : GPU_BLOCK_THREADS;
}

std::string device_capability(int device_id) {
    cudaDeviceProp prop;
    checkCudaRuntime(cudaGetDeviceProperties(&prop, device_id));
    char capability[32];
    std::snprintf(capability, sizeof(capability), "%d.%d", prop.major, prop.minor);
    return capability;
}

std::string device_name(int device_id) {
    cudaDeviceProp prop;
    checkCudaRuntime(cudaGetDeviceProperties(&prop, device_id));
    return prop.name;
}

std::string device_description() {
    cudaDeviceProp prop;
    size_t         free_mem, total_mem;
    int            device_id = 0;

    checkCudaRuntime(cudaGetDevice(&device_id));
    checkCudaRuntime(cudaGetDeviceProperties(&prop, device_id));
    checkCudaRuntime(cudaMemGetInfo(&free_mem, &total_mem));

    char description[256];
    std::snprintf(description, sizeof(description),
                  "[ID %d]<%s>[arch %d.%d][GMEM %.2f GB/%.2f GB]", device_id, prop.name,
                  prop.major, prop.minor, free_mem / 1024.0f / 1024.0f / 1024.0f,
                  total_mem / 1024.0f / 1024.0f / 1024.0f);
    return description;
}

AutoDevice::AutoDevice(int device_id) {
    context_ = std::make_unique<video_pipeline::graph::CudaPrimaryContext>(device_id);
    if (context_->valid()) {
        guard_ = std::make_unique<video_pipeline::graph::CudaContextGuard>(context_->push());
    }
}

AutoDevice::~AutoDevice() = default;

}  // namespace video_pipeline::cuda
