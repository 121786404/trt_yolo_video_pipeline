#pragma once

#include <cuda.h>

namespace video_pipeline::graph {

class CudaContextGuard {
public:
    explicit CudaContextGuard(CUcontext context);
    ~CudaContextGuard();

    CudaContextGuard(const CudaContextGuard &)            = delete;
    CudaContextGuard &operator=(const CudaContextGuard &) = delete;
    CudaContextGuard(CudaContextGuard &&other) noexcept;
    CudaContextGuard &operator=(CudaContextGuard &&) = delete;

    explicit operator bool() const {
        return m_pushed;
    }

private:
    CUcontext m_context = nullptr;
    bool      m_pushed  = false;
};

// Keeps the CUDA primary context alive for the complete lifetime of a resource owner.
class CudaPrimaryContext {
public:
    explicit CudaPrimaryContext(int device_id = 0);
    ~CudaPrimaryContext();

    CudaPrimaryContext(const CudaPrimaryContext &)            = delete;
    CudaPrimaryContext &operator=(const CudaPrimaryContext &) = delete;

    bool valid() const {
        return m_context != nullptr;
    }
    CUcontext handle() const {
        return m_context;
    }
    CudaContextGuard push() const;

private:
    int       m_device_id = 0;
    CUdevice  m_device    = 0;
    CUcontext m_context   = nullptr;
};

}  // namespace video_pipeline::graph
