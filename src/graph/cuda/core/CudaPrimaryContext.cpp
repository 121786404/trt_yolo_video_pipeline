#include "CudaPrimaryContext.h"

#include "utils/logger.h"

namespace video_pipeline::graph {

CudaPrimaryContext::CudaPrimaryContext(int device_id) : m_device_id(device_id) {
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&m_device, m_device_id) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&m_context, m_device) != CUDA_SUCCESS) {
        m_context = nullptr;
        ErrorL << "Failed to retain CUDA primary context for device " << m_device_id;
    }
}

CudaPrimaryContext::~CudaPrimaryContext() {
    if (m_context) {
        cuDevicePrimaryCtxRelease(m_device);
        m_context = nullptr;
    }
}

bool CudaPrimaryContext::set_current() const {
    return m_context && cuCtxSetCurrent(m_context) == CUDA_SUCCESS;
}

}  // namespace video_pipeline::graph
