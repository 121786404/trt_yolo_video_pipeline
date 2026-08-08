//
// 基于 NVJPEG 的硬件 JPEG 编码器实现：把 GPU 上的 NV12 帧编码成 jpg 字节流。
//  - 原生 NV    : nvjpegEncode + NVJPEG_INPUT_NV12 直送 NV12。
//  - Iluvatar Corex : 构造时 IxjpegEncoderParamsSetFrameFormat(params, 1) 声明输入为 NV12(半平面)，
//                     之后 nvjpegEncodeYUV 即可直接编码交错 NV12(对齐官方 pyixjpeg SDK 的用法)。
//
#include "NvJpegEncoder.h"

#ifdef ENABLE_NVJPEG
#include "utils/logger.h"

#if defined(__ILUVATAR__)
#include <IX/ixjpeg/ixjpeg.h>  // IxjpegEncoderParamsSetFrameFormat(params, 1=NV12)
#endif

namespace video_pipeline::codec {

#define NVJPEG_CHECK(call, msg)                                                                    \
    do {                                                                                           \
        nvjpegStatus_t __s = (call);                                                               \
        if (__s != NVJPEG_STATUS_SUCCESS) {                                                        \
            ErrorL << msg << " (nvjpegStatus=" << (int)__s << ")";                                 \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

NvJpegEncoder::NvJpegEncoder(int device_id) : m_cuda_context(device_id) {
    auto context_guard = m_cuda_context.push();
    if (!context_guard) {
        ErrorL << "NvJpegEncoder failed to activate CUDA context";
        return;
    }
    if (nvjpegCreateSimple(&m_handle) != NVJPEG_STATUS_SUCCESS) {
        ErrorL << "nvjpegCreateSimple failed";
        return;
    }
    cudaStreamCreate(&m_stream);
    if (nvjpegEncoderStateCreate(m_handle, &m_state, m_stream) != NVJPEG_STATUS_SUCCESS ||
        nvjpegEncoderParamsCreate(m_handle, &m_params, m_stream) != NVJPEG_STATUS_SUCCESS) {
        ErrorL << "nvjpeg encoder state/params create failed";
        return;
    }
    nvjpegEncoderParamsSetQuality(m_params, 90, m_stream);
    nvjpegEncoderParamsSetSamplingFactors(m_params, NVJPEG_CSS_420, m_stream);
#if defined(__ILUVATAR__)
    // 声明 YUV 输入平面排布为 NV12(半平面, 交错UV)：0=planar / 1=NV12 / 2=NV21。
    // 之后 nvjpegEncodeYUV 即可直接编码交错 NV12(对齐官方 pyixjpeg SDK)。
    IxjpegEncoderParamsSetFrameFormat(m_params, 1, m_stream);
#endif
    m_ok = true;
}

NvJpegEncoder::~NvJpegEncoder() {
    // Keep the primary context current until nvJPEG state, allocations and stream are gone.
    auto context_guard = m_cuda_context.push();
    if (!context_guard) {
        return;
    }
    if (m_params) {
        nvjpegEncoderParamsDestroy(m_params);
        m_params = nullptr;
    }
    if (m_state) {
        nvjpegEncoderStateDestroy(m_state);
        m_state = nullptr;
    }
    if (m_handle) {
        nvjpegDestroy(m_handle);
        m_handle = nullptr;
    }
    if (m_stream) {
        cudaStreamDestroy(m_stream);
        m_stream = nullptr;
    }
}

bool NvJpegEncoder::encode_nv12(const video_pipeline::graph::GpuImage &image, std::vector<uint8_t> &out) {
    if (!m_ok) {
        ErrorL << "NvJpegEncoder not ready";
        return false;
    }
    if (!image.isNv12()) {
        ErrorL << "NvJpegEncoder expects NV12 GpuImage";
        return false;
    }
    auto context_guard = m_cuda_context.push();
    if (!context_guard) {
        return false;
    }
    const auto &y = image.plane(0);
    const auto &uv = image.plane(1);
    // NV12: channel[0]=Y, channel[1]=交错 UV；各 plane 保留 GpuImage 描述的 pitch。
    nvjpegImage_t img{};
    img.channel[0] = y.basePtr;
    img.pitch[0]   = static_cast<size_t>(y.rowStride);
    img.channel[1] = uv.basePtr;
    img.pitch[1]   = static_cast<size_t>(uv.rowStride);
#if defined(__ILUVATAR__)
    // corex: 构造时已 IxjpegEncoderParamsSetFrameFormat(NV12)，直接编码交错 NV12
    NVJPEG_CHECK(nvjpegEncodeYUV(m_handle, m_state, m_params, &img, NVJPEG_CSS_420,
                                 image.width(), image.height(),
                                 m_stream),
                 "nvjpegEncodeYUV(NV12) failed");
#else
    NVJPEG_CHECK(nvjpegEncode(m_handle, m_state, m_params, &img, NVJPEG_CSS_420, NVJPEG_INPUT_NV12,
                              image.width(), image.height(), m_stream),
                 "nvjpegEncode(NV12) failed");
#endif

    // 取出 jpg 码流
    size_t len = 0;
    NVJPEG_CHECK(nvjpegEncodeRetrieveBitstream(m_handle, m_state, nullptr, &len, m_stream),
                 "nvjpegEncodeRetrieveBitstream(size) failed");
    out.resize(len);
    NVJPEG_CHECK(nvjpegEncodeRetrieveBitstream(m_handle, m_state, out.data(), &len, m_stream),
                 "nvjpegEncodeRetrieveBitstream(data) failed");
    cudaStreamSynchronize(m_stream);
    return true;
}

}  // namespace video_pipeline::codec

#endif  // ENABLE_NVJPEG
