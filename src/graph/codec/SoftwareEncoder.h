#pragma once

#include "Encoder.h"

#include <memory>
#include <vector>

namespace video_pipeline::graph {
class CudaPrimaryContext;
}

namespace video_pipeline::codec {

class SoftwareEncoder final : public Encoder {
public:
    SoftwareEncoder(AVCodecID codec_id, int width, int height, int fps, int bitrate);
    ~SoftwareEncoder() override;

    bool open() override;
    bool encode(const video_pipeline::graph::GpuImage &image, AvPacketPtr &packet,
                int64_t pts = AV_NOPTS_VALUE) override;
    bool flush(AvPacketPtr &packet) override;
    void close() override;
    AvCodecContextPtr get_codec_ctx() override { return m_codec_ctx; }

    static std::shared_ptr<SoftwareEncoder> createShared(
        AVCodecID codec_id, int width, int height, int fps, int bitrate) {
        return std::make_shared<SoftwareEncoder>(codec_id, width, height, fps, bitrate);
    }

private:
    // The encoder can be opened, used and destroyed on different Node threads.
    std::unique_ptr<video_pipeline::graph::CudaPrimaryContext> m_cuda_context;
    AvCodecContextPtr m_codec_ctx;
    SwsContextPtr     m_sws_ctx;
    AvFramePtr        m_yuv_frame = makeAvFrame();
    std::vector<uint8_t> m_bgr_host;
    int64_t m_next_pts = 0;
    bool    m_eos_sent = false;
};

}  // namespace video_pipeline::codec
