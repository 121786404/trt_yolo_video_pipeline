#include "CudaPrimaryContext.h"

#include "utils/logger.h"

namespace video_pipeline::graph {

CudaContextGuard::CudaContextGuard(CUcontext context) : m_context(context) {
    if (!m_context) {
        ErrorL << "Cannot push a null CUDA context";
        return;
    }
    CUresult status = cuCtxPushCurrent(m_context);
    if (status != CUDA_SUCCESS) {
        ErrorL << "cuCtxPushCurrent failed (CUresult=" << (int)status << ")";
        return;
    }
    m_pushed = true;
}

CudaContextGuard::CudaContextGuard(CudaContextGuard &&other) noexcept
    : m_context(other.m_context), m_pushed(other.m_pushed) {
    other.m_context = nullptr;
    other.m_pushed  = false;
}

CudaContextGuard::~CudaContextGuard() {
    if (!m_pushed) {
        return;
    }
    CUcontext popped = nullptr;
    CUresult  status = cuCtxPopCurrent(&popped);
    if (status != CUDA_SUCCESS) {
        ErrorL << "cuCtxPopCurrent failed (CUresult=" << (int)status << ")";
    } else if (popped != m_context) {
        ErrorL << "cuCtxPopCurrent returned an unexpected context";
    }
}

CudaPrimaryContext::CudaPrimaryContext(int device_id) : m_device_id(device_id) {
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&m_device, m_device_id) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&m_context, m_device) != CUDA_SUCCESS) {
        m_context = nullptr;
        ErrorL << "Failed to retain CUDA primary context for device " << m_device_id;
    }
}

CudaPrimaryContext::~CudaPrimaryContext() {
    if (m_context) {
        CUresult status = cuDevicePrimaryCtxRelease(m_device);
        if (status != CUDA_SUCCESS) {
            ErrorL << "cuDevicePrimaryCtxRelease failed (CUresult=" << (int)status << ")";
        } else {
            m_context = nullptr;
        }
    }
}

CudaContextGuard CudaPrimaryContext::push() const {
    return CudaContextGuard(m_context);
}

}  // namespace video_pipeline::graph
