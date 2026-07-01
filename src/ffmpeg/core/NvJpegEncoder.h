//
// 基于 NVJPEG 的硬件 JPEG 编码器：直接把 GPU 上的 NV12 帧编码成 jpg 字节流（零转换）。
//
#pragma once

#ifdef ENABLE_NVJPEG
#include <cstdint>
#include <cuda_runtime.h>
#include <nvjpeg.h>
#include <vector>

namespace FFmpeg {

class NvJpegEncoder {
public:
    NvJpegEncoder();
    ~NvJpegEncoder();

    // 编码 GPU 上的 NV12(Y+UV 连续, stride=width) → jpg 字节流(out)。
    // 经 nvjpegEncode + NVJPEG_INPUT_NV12 直接编码，无需转 RGB / 拆 I420。
    bool encode_nv12(const uint8_t *y, const uint8_t *uv, int width, int height,
                     std::vector<uint8_t> &out);

    bool ok() const {
        return m_ok;
    }

private:
    nvjpegHandle_t        m_handle = nullptr;
    nvjpegEncoderState_t  m_state  = nullptr;
    nvjpegEncoderParams_t m_params = nullptr;
    cudaStream_t          m_stream = nullptr;
    bool                  m_ok     = false;
};

}  // namespace FFmpeg

#endif  // ENABLE_NVJPEG
