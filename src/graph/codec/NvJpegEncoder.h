//
// 基于 NVJPEG 的硬件 JPEG 编码器：直接把 GPU 上的 NV12 帧编码成 jpg 字节流（零转换）。
//
#pragma once

#ifdef ENABLE_NVJPEG
#include "graph/cuda/core/CudaPrimaryContext.h"
#include "graph/data/GpuImage.h"

#include <cstdint>
#include <cuda_runtime.h>
#include <nvjpeg.h>
#include <vector>

namespace video_pipeline::codec {

class NvJpegEncoder {
public:
    explicit NvJpegEncoder(int device_id = 0);
    ~NvJpegEncoder();

    // 编码 GPU NV12 图像为 jpg 字节流。Y/UV plane 可以分离存放并分别带 pitch。
    // 经 nvjpegEncode + NVJPEG_INPUT_NV12 直接编码，无需转 RGB / 拆 I420。
    bool encode_nv12(const video_pipeline::graph::GpuImage &image, std::vector<uint8_t> &out);

    bool ok() const {
        return m_ok;
    }

private:
    video_pipeline::graph::CudaPrimaryContext m_cuda_context;
    nvjpegHandle_t        m_handle = nullptr;
    nvjpegEncoderState_t  m_state  = nullptr;
    nvjpegEncoderParams_t m_params = nullptr;
    cudaStream_t          m_stream = nullptr;
    bool                  m_ok     = false;
};

}  // namespace video_pipeline::codec

#endif  // ENABLE_NVJPEG
