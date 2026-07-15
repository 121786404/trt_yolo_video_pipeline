//
// Created by lijin on 2023/12/21.
//

#include "CudaTimer.h"

#include "graph/cuda/core/CudaPrimaryContext.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace video_pipeline::cuda {

#define checkRuntime(call)                                                                         \
    do {                                                                                           \
        auto ___call__ret_code__ = (call);                                                         \
        if (___call__ret_code__ != cudaSuccess) {                                                  \
            std::fprintf(stderr,                                                                   \
                         "CUDA Runtime error: %s # %s, code = %s [ %d ]\n", #call,                  \
                         cudaGetErrorString(___call__ret_code__),                                  \
                         cudaGetErrorName(___call__ret_code__), ___call__ret_code__);              \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

CudaTimer::CudaTimer(int device_id)
    : context_(std::make_unique<video_pipeline::graph::CudaPrimaryContext>(device_id)) {
    auto contextGuard = context_->push();
    if (!contextGuard) {
        std::abort();
    }
    checkRuntime(cudaEventCreate((cudaEvent_t *)&start_));
    checkRuntime(cudaEventCreate((cudaEvent_t *)&stop_));
}

CudaTimer::~CudaTimer() {
    auto contextGuard = context_->push();
    if (!contextGuard) {
        return;
    }
    checkRuntime(cudaEventDestroy((cudaEvent_t)start_));
    checkRuntime(cudaEventDestroy((cudaEvent_t)stop_));
}

void CudaTimer::start(void *stream) {
    auto contextGuard = context_->push();
    if (!contextGuard) {
        std::abort();
    }
    stream_ = stream;
    checkRuntime(cudaEventRecord((cudaEvent_t)start_, (cudaStream_t)stream_));
}

float CudaTimer::stop(const char *prefix, bool print) {
    auto contextGuard = context_->push();
    if (!contextGuard) {
        std::abort();
    }
    checkRuntime(cudaEventRecord((cudaEvent_t)stop_, (cudaStream_t)stream_));
    checkRuntime(cudaEventSynchronize((cudaEvent_t)stop_));

    float latency = 0;
    checkRuntime(cudaEventElapsedTime(&latency, (cudaEvent_t)start_, (cudaEvent_t)stop_));

    if (print) {
        printf("[%s]: %.5f ms\n", prefix, latency);
    }
    return latency;
}

}  // namespace video_pipeline::cuda
