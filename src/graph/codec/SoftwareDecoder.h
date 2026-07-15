#pragma once

#include "Decoder.h"

#include <memory>

namespace video_pipeline::graph {
class CudaPrimaryContext;
}

namespace video_pipeline::codec {

class SoftwareDecoder final : public Decoder {
public:
    SoftwareDecoder();
    ~SoftwareDecoder() override;

    bool open(const Config &config) override;
    bool decode(AvPacketPtr packet, OutputFormat output_format,
                const FrameHandler &handler) override;
    bool drain(OutputFormat output_format, const FrameHandler &handler) override;
    void close() override;

    static std::shared_ptr<SoftwareDecoder> createShared() {
        return std::make_shared<SoftwareDecoder>();
    }

private:
    int receive_available(OutputFormat output_format, const FrameHandler &handler,
                          int *frames_received = nullptr);
    bool convert_frame_to_nv12(AvFramePtr frame, Frame &out);
    bool convert_frame_to_bgr(AvFramePtr frame, Frame &out);

private:
    // Declared first so it is released after all CUDA-backed decode output work.
    std::unique_ptr<video_pipeline::graph::CudaPrimaryContext> m_cuda_context;
    AvCodecContextPtr m_codec_ctx;
    SwsContextPtr     m_sws_ctx;
    SwsContextPtr     m_bgr_sws_ctx;
};

}  // namespace video_pipeline::codec
