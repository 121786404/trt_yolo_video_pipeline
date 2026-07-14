#pragma once

#include <cuda.h>

namespace video_pipeline::graph {

// Keeps the CUDA primary context alive for the complete lifetime of a resource owner.
class CudaPrimaryContext {
public:
    explicit CudaPrimaryContext(int device_id = 0);
    ~CudaPrimaryContext();

    CudaPrimaryContext(const CudaPrimaryContext &)            = delete;
    CudaPrimaryContext &operator=(const CudaPrimaryContext &) = delete;

    bool set_current() const;

private:
    int       m_device_id = 0;
    CUdevice  m_device    = 0;
    CUcontext m_context   = nullptr;
};

}  // namespace video_pipeline::graph
