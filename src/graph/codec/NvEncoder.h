//
// 直接调用 NVIDIA Video Codec SDK (NvEncodeAPI) 的硬件 H.264/H.265 编码器。
// 作为 video_pipeline::codec::Encoder 的多态子类，输出标准 AVPacket，可直接喂给现有 Enmuxer 封装 mp4/rtmp。
//
#pragma once

#include "Encoder.h"

#if defined(ENABLE_NVENC) && !defined(__ILUVATAR__)
#include "graph/cuda/core/CudaPrimaryContext.h"

#include <cuda.h>

#include <deque>
#include <memory>
#include <vector>
extern "C" {
#include "nvEncodeAPI.h"  // vendored: Video Codec SDK (不依赖 ffnvcodec)
}

namespace video_pipeline::codec {

class NvEncoder : public Encoder {
public:
    NvEncoder(AVCodecID codec_id, int width, int height, int fps, int bitrate, int device_id = 0);
    ~NvEncoder() override;

    // NvEncoder 始终走硬件 NVENC
    bool open() override;
    // 直接编码 GPU 上 pitch-linear 且 Y/UV 连续的 NV12 GpuImage，零拷贝注册为 NVENC 输入资源
    // pts：源帧 PTS（毫秒），传入 inputTimeStamp；AV_NOPTS_VALUE 时自动步进
    bool encode(const video_pipeline::graph::GpuImage &image, AvPacketPtr &packet,
                int64_t pts = AV_NOPTS_VALUE) override;
    bool flush(AvPacketPtr &packet) override;
    void close() override;

    AvCodecContextPtr get_codec_ctx() override {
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
    struct EncodeTask {
        NV_ENC_REGISTERED_PTR registered_resource = nullptr;
        NV_ENC_INPUT_PTR      mapped_resource     = nullptr;
        NV_ENC_OUTPUT_PTR     output_buffer       = nullptr;
        std::shared_ptr<const video_pipeline::graph::GpuImage> image_owner;
    };

    bool init_cuda();
    bool build_param_ctx(const uint8_t *extradata, int size);
    NV_ENC_OUTPUT_PTR acquire_output_buffer();
    void recycle_output_buffer(NV_ENC_OUTPUT_PTR output);
    void release_task(EncodeTask &task, bool recycle_output);
    void make_pending_tasks_ready();
    bool receive_packet(AvPacketPtr &packet);
    void clear_tasks();

private:
    int m_nv_width;
    int m_nv_height;
    int m_nv_fps;
    int m_nv_bitrate;
    int m_device_id;

    std::unique_ptr<video_pipeline::graph::CudaPrimaryContext> m_cuda_context;
    void                       *m_nv_enc  = nullptr;
    NV_ENCODE_API_FUNCTION_LIST m_fn{};
    std::deque<EncodeTask>         m_pending_tasks;
    std::deque<EncodeTask>         m_ready_tasks;
    std::vector<NV_ENC_OUTPUT_PTR> m_free_outputs;
    bool                           m_eos_sent = false;

    AvCodecContextPtr m_param_ctx;  // 承载实际编码格式参数和参数集 extradata，供 Enmuxer 建流
    int64_t          m_pts = 0;
    bool             m_opened = false;
};

}  // namespace video_pipeline::codec

#endif  // ENABLE_NVENC && !__ILUVATAR__
