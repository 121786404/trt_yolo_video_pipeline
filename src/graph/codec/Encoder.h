#pragma once

#include "SafeAVFormat.h"
#include "graph/data/GpuImage.h"

namespace video_pipeline::codec {

// 编码器抽象接口。SoftwareEncoder、IxEncoder 和 NvEncoder 通过该接口向 Enmuxer 输出 AVPacket。
class Encoder {
public:
    Encoder(AVCodecID codec_id, int width, int height, int fps, int bitrate)
        : m_width(width), m_height(height), m_fps(fps), m_bitrate(bitrate), m_codec_id(codec_id) {}

    virtual ~Encoder() = default;

    virtual bool open() = 0;
    // 输入 PTS 统一使用毫秒。具体实现负责校验 GpuImage 格式并转换到编码器时间基。
    virtual bool encode(const video_pipeline::graph::GpuImage &image, AvPacketPtr &packet,
                        int64_t pts = AV_NOPTS_VALUE) = 0;
    virtual void close() = 0;

    // 收尾冲刷：流结束时调用，向硬件编码器发「结束编码标志」让它把 pipeline 内残留的尾帧
    // (IPPP 编码有数帧延迟)全部 flush 出来。每次弹出一个尾帧；无更多尾帧返回 false。
    // 调用方循环：while (enc->flush(pkt)) mux->write_packet(pkt);
    // 基类默认 no-op(NvEncoder/软件路径无需显式 EOS)；IxEncoder 覆盖。
    virtual bool flush(AvPacketPtr &packet) {
        (void)packet;
        return false;
    }

    // 供 Enmuxer 建流：编码参数上下文 + 时间基
    virtual AvCodecContextPtr get_codec_ctx() = 0;
    virtual AVRational       get_time_base() const {
        return {1, m_fps};
    }
    virtual int64_t get_frame_duration() const {
        int64_t duration = av_rescale_q(1, AVRational{1, m_fps}, get_time_base());
        return duration > 0 ? duration : 1;
    }

protected:
    int       m_width;
    int       m_height;
    int       m_fps;
    int       m_bitrate;
    AVCodecID m_codec_id = AV_CODEC_ID_H264;
};

}  // namespace video_pipeline::codec
