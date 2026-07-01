//
// Created by lijin on 2023/12/20.
//

#ifndef VIDEOPIPELINE_FFMPEGREADNODE_H
#define VIDEOPIPELINE_FFMPEGREADNODE_H

#include "graph/core/node/ProcessNode.h"

#include "ffmpeg/core/Demuxer.h"
#include "utils/logger.h"

struct AVBSFContext;  // ffmpeg C struct, 全局前置声明(避免落到 Node 命名空间)

namespace FFmpeg {
// 前置声明：解耦 header 与 ENABLE_NVDEC 宏。按平台选择硬解实现：
//   原生 NVIDIA -> NvDecoder(cuvid parser 模型)；Iluvatar Corex -> IxDecoder(nvviddec 轮询模型)。
// 两者公有接口一致，统一以 HwDecoder 引用。
#if defined(__ILUVATAR__)
class IxDecoder;
using HwDecoder = IxDecoder;
#else
class NvDecoder;
using HwDecoder = NvDecoder;
#endif
}

namespace Node {
class FFmpegReadNode : public GraphCore::Node {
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
                            bool               cycle  = true);

    ~FFmpegReadNode() override;

    static FFmpegReadNode::ptr CreateShared(const std::string &name,
                                            std::string        open_source,
                                            bool               cycle  = false);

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
    int64_t m_last_pts_ms  = 0;
    int64_t m_pts_offset_ms = 0;

    // 最大重连次数
    int m_max_reconnect = 5;

private:
    std::shared_ptr<FFmpeg::Demuxer>   m_demux;    // 解封装(ffmpeg, 仅 demux)
    std::shared_ptr<FFmpeg::HwDecoder> m_decoder;  // 硬解(NV NVDEC / corex IxDecoder), 输出 GPU NV12
    struct AVBSFContext               *m_bsf = nullptr;  // mp4(AVCC)->Annex-B 比特流过滤
};
}  // namespace Node
#endif  // VIDEOPIPELINE_FFMPEGREADNODE_H