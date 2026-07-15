//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_CUDATIMER_H
#define VIDEOPIPELINE_CUDATIMER_H

#include <memory>

namespace video_pipeline::graph {
class CudaPrimaryContext;
}

namespace video_pipeline::cuda {

// 辅助计算cuda kernel的运行时间
class CudaTimer {
public:
    explicit CudaTimer(int device_id = 0);
    virtual ~CudaTimer();
    void  start(void *stream = nullptr);
    float stop(const char *prefix = "Timer", bool print = true);

private:
    std::unique_ptr<video_pipeline::graph::CudaPrimaryContext> context_;
    void *start_  = nullptr;
    void *stop_   = nullptr;
    void *stream_ = nullptr;
};

}  // namespace video_pipeline::cuda

#endif  // VIDEOPIPELINE_CUDATIMER_H
