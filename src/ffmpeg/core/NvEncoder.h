//
// 直接调用 NVIDIA Video Codec SDK (NvEncodeAPI) 的硬件 H.264 编码器。
// 作为 FFmpeg::Encoder 的多态子类，输出标准 AVPacket，可直接喂给现有 Enmuxer 封装 mp4/rtmp。
//
#pragma once

#include "Encoder.h"

#if defined(ENABLE_NVENC) && !defined(__ILUVATAR__)
#include <cuda.h>
extern "C" {
#include "nvEncodeAPI.h"  // vendored: Video Codec SDK (不依赖 ffnvcodec)
}

namespace FFmpeg {

class NvEncoder : public Encoder {
public:
    NvEncoder(AVCodecID codec_id, int width, int height, int fps, int bitrate, int device_id = 0);
    ~NvEncoder() override;

    // NvEncoder 始终走硬件 NVENC
    bool open() override;
    // frame 必须是 NV12 格式
    bool encode(av_frame frame, av_packet &packet) override;
    // 直接编码 GPU 上的 NV12 帧(Y+UV 连续, stride=width)，零拷贝注册为 NVENC 输入资源
    // pts：源帧 PTS（毫秒），传入 inputTimeStamp；AV_NOPTS_VALUE 时自动步进
    bool encode_gpu_nv12(void *nv12_device, av_packet &packet,
                         int64_t pts = AV_NOPTS_VALUE) override;
    void close() override;

    av_codec_context get_codec_ctx() override {
        return m_param_ctx;
    }
    AVRational get_time_base() const override {
        return {1, 1000};  // PTS 单位：毫秒
    }

    static std::shared_ptr<NvEncoder> createShared(
        AVCodecID codec_id, int width, int height, int fps, int bitrate, int device_id = 0) {
        return std::make_shared<NvEncoder>(codec_id, width, height, fps, bitrate, device_id);
    }

private:
    bool init_cuda();
    bool build_param_ctx(const uint8_t *extradata, int size);

private:
    int m_nv_width;
    int m_nv_height;
    int m_nv_fps;
    int m_nv_bitrate;
    int m_device_id;

    CUcontext                   m_cu_ctx  = nullptr;
    void                       *m_nv_enc  = nullptr;
    NV_ENCODE_API_FUNCTION_LIST m_fn{};
    NV_ENC_INPUT_PTR            m_input   = nullptr;
    NV_ENC_OUTPUT_PTR           m_output  = nullptr;

    av_codec_context m_param_ctx;  // 仅承载 H264 参数 + SPS/PPS extradata，供 Enmuxer 建流
    int64_t          m_pts = 0;
    bool             m_opened = false;
};

}  // namespace FFmpeg

#endif  // ENABLE_NVENC && !__ILUVATAR__
