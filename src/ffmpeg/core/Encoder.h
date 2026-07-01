#pragma once

#include "SafeAVFormat.h"

namespace FFmpeg {

// 编码器抽象接口。当前唯一实现是 NvEncoder(NVENC 硬件编码)。
// 仅保留供 Enmuxer 建流所需的多态接口；软件编码(libx264)已移除。
class Encoder {
public:
    Encoder(AVCodecID codec_id, int width, int height, int fps, int bitrate)
        : m_width(width), m_height(height), m_fps(fps), m_bitrate(bitrate), m_codec_id(codec_id) {}

    virtual ~Encoder() = default;

    virtual bool open()                                    = 0;
    virtual bool encode(av_frame frame, av_packet &packet) = 0;
    virtual void close()                                   = 0;

    // GPU NV12 零拷贝编码：由 NvEncoder/IxEncoder 实现。基类给默认实现(返回 false)，
    // 这样 FFmpegOutputNode 可用 shared_ptr<Encoder> m_nvenc 无条件持有(NVENC 关时为 null 透传)。
    virtual bool encode_gpu_nv12(void *nv12_device, av_packet &packet,
                                  int64_t pts = AV_NOPTS_VALUE) {
        (void)nv12_device;
        (void)packet;
        (void)pts;
        return false;
    }

    // 收尾冲刷：流结束时调用，向硬件编码器发「结束编码标志」让它把 pipeline 内残留的尾帧
    // (IPPP 编码有数帧延迟)全部 flush 出来。每次弹出一个尾帧；无更多尾帧返回 false。
    // 调用方循环：while (enc->flush(pkt)) mux->write_packet(pkt);
    // 基类默认 no-op(NvEncoder/软件路径无需显式 EOS)；IxEncoder 覆盖。
    virtual bool flush(av_packet &packet) {
        (void)packet;
        return false;
    }

    // 供 Enmuxer 建流：编码参数上下文 + 时间基
    virtual av_codec_context get_codec_ctx() = 0;
    virtual AVRational       get_time_base() const {
        return {1, m_fps};
    }

protected:
    int       m_width;
    int       m_height;
    int       m_fps;
    int       m_bitrate;
    AVCodecID m_codec_id = AV_CODEC_ID_H264;
};

}  // namespace FFmpeg
