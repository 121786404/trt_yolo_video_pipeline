#pragma once

#include "SafeAVFormat.h"

#include "graph/data/GpuImage.h"

#include <functional>
#include <memory>

namespace video_pipeline::codec {

// 解码器抽象接口。SoftwareDecoder、IxDecoder 和 NvDecoder 均通过回调输出 GPU 帧。
class Decoder {
public:
    enum class OutputFormat { NV12 = 0, BGR = 1 };

    struct Config {
        AVCodecID                codec_id          = AV_CODEC_ID_NONE;
        const AVCodecParameters *codec_parameters = nullptr;
        int                      target_width      = 0;
        int                      target_height     = 0;
        bool                     low_latency       = false;
        bool                     full_range        = false;
    };

    struct Frame {
        std::shared_ptr<video_pipeline::graph::GpuImage> image;
        int                              width      = 0;
        int                              height     = 0;
        int64_t                          pts        = 0;
        bool                             full_range = false;
    };

    using FrameHandler = std::function<void(Frame &&)>;

    virtual ~Decoder() = default;

    virtual bool open(const Config &config) = 0;
    virtual bool decode(AvPacketPtr packet, OutputFormat output_format,
                        const FrameHandler &handler) = 0;
    virtual bool drain(OutputFormat output_format, const FrameHandler &handler) = 0;
    virtual void close() = 0;
};

}  // namespace video_pipeline::codec
