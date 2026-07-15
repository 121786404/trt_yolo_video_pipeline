//
// Created by lijin on 2023/12/20.
//

#ifndef VIDEOPIPELINE_FFMPEGREADNODE_H
#define VIDEOPIPELINE_FFMPEGREADNODE_H

#include "graph/runtime/ProcessNode.h"

extern "C" {
#include <libavutil/rational.h>
}

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>

namespace video_pipeline::codec {
class Decoder;
class Demuxer;
}

struct AVBSFContext;  // ffmpeg C struct, 全局前置声明(避免落到 Node 命名空间)

namespace video_pipeline::graph {
enum class FFmpegReadOutputFormat { NV12 = 0, BGR = 1 };

class FFmpegReadNode : public video_pipeline::graph::Node {
public:
    typedef std::shared_ptr<FFmpegReadNode> ptr;

    /**
     *
     * @param name  节点名称
     * @param open_source  读取的文件路径或流地址
     * @param cycle     如果是文件，是否循环读取
     */
    explicit FFmpegReadNode(const std::string &name,
                            std::string        open_source,
                            bool               cycle = true,
                            int                device_id = 0);

    /**
     *
     * @param name  节点名称
     * @param open_source  读取的文件路径或流地址
     * @param use_hardware_decoder 是否使用硬件解码；false 时走 FFmpeg 软件解码
     * @param cycle     如果是文件，是否循环读取
     */
    explicit FFmpegReadNode(const std::string &name,
                            std::string        open_source,
                            bool               use_hardware_decoder,
                            bool               cycle,
                            FFmpegReadOutputFormat output_format = FFmpegReadOutputFormat::NV12,
                            int                device_id = 0);

    ~FFmpegReadNode() override;

    static FFmpegReadNode::ptr CreateShared(const std::string &name,
                                            std::string        open_source,
                                            bool               cycle = false,
                                            int                device_id = 0);

    static FFmpegReadNode::ptr CreateShared(const std::string &name,
                                            std::string        open_source,
                                            bool               use_hardware_decoder,
                                            bool               cycle,
                                            int                device_id = 0);

    bool Init() override;
    bool Reconnect();

public:
    // 接收宽、高、帧率、码率数据返回
    std::tuple<int, int, int, int64_t> get_video_info() const;

    // 设置硬件解码缩放输出尺寸(0=不缩放，原分辨率)及低延迟。须在 Init() 之前调用。
    void set_decode_target(int target_width, int target_height, bool low_latency = false) {
        m_target_width  = target_width;
        m_target_height = target_height;
        m_low_latency   = low_latency;
    }

private:
    void worker() override;

private:
    std::string m_open_source;     // 读取的文件路径或流地址
    bool        m_cycle  = false;  // 如果是文件，是否循环读取
    bool m_use_hardware_decoder = true;
    FFmpegReadOutputFormat m_output_format = FFmpegReadOutputFormat::NV12;
    int m_device_id = 0;

    // 硬件解码缩放目标尺寸(0=不缩放)及低延迟，传给解码器 open()
    int  m_target_width  = 0;
    int  m_target_height = 0;
    bool m_low_latency   = false;

    // 读取的视频信息
    int        m_width            = 0;
    int        m_height           = 0;
    int        m_fps              = 0;
    int64_t    m_bitrate          = 0;
    AVRational m_stream_time_base = {1, 1000};  // 源视频 time_base（Init 后有效）

    // 源帧 PTS 累积（ms），供 emit_frames 填 FRAME_PTS；视频循环时单调递增
    int64_t m_last_pts_ms   = 0;
    int64_t m_pts_offset_ms = 0;

    // 最大重连次数
    int m_max_reconnect = 5;

private:
    std::shared_ptr<video_pipeline::codec::Demuxer> m_demux;
    std::shared_ptr<video_pipeline::codec::Decoder> m_decoder;
    struct AVBSFContext             *m_bsf = nullptr;
};
}  // namespace video_pipeline::graph
#endif  // VIDEOPIPELINE_FFMPEGREADNODE_H
