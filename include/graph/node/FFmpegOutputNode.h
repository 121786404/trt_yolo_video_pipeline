//
// Created by lijin on 2023/12/20.
//

#ifndef VIDEOPIPELINE_FFMPEGOUTPUTNODE_H
#define VIDEOPIPELINE_FFMPEGOUTPUTNODE_H

#include "graph/runtime/ProcessNode.h"

extern "C" {
#include <libavcodec/avcodec.h>
}

#include <memory>
#include <string>

namespace video_pipeline::codec {
class Encoder;
class Enmuxer;
}

namespace video_pipeline::graph {

enum class FFmpegEncodeMode { Hardware = 0, Software = 1 };

class FFmpegOutputNode : public video_pipeline::graph::Node {
public:
    typedef std::shared_ptr<FFmpegOutputNode> ptr;

    /**
     * @brief 编码节点
     * @param name          节点名称
     * @param open_source   读取的文件路径或流地址
     * @param from_width    输入宽度
     * @param from_height   输入高度
     * @param from_format   输入格式
     * @param to_width      输出宽度
     * @param to_height     输出高度
     * @param to_format     输出格式
     * @param fps           帧率
     * @param bitrate       码率
     */
    FFmpegOutputNode(std::string name,
                     std::string open_source,
                     int         from_width,
                     int         from_height,
                     int         from_format,
                     int         to_width,
                     int         to_height,
                     int         to_format,
                     int         fps       = 25,
                     int         bitrate   = 1024 * 1024 * 2,
                     AVCodecID   codec_id  = AV_CODEC_ID_H264,
                     FFmpegEncodeMode encode_mode = FFmpegEncodeMode::Hardware);

    virtual ~FFmpegOutputNode();

    static FFmpegOutputNode::ptr CreateShared(std::string        name,
                                              const std::string &open_source,
                                              int                from_width,
                                              int                from_height,
                                              int                from_format,
                                              int                to_width,
                                              int                to_height,
                                              int                to_format,
                                              int                fps      = 25,
                                              int                bitrate  = 1024 * 1024 * 2,
                                              AVCodecID          codec_id = AV_CODEC_ID_H264,
                                              FFmpegEncodeMode encode_mode = FFmpegEncodeMode::Hardware);

public:
    bool Init() override;
    bool Reconnect();
    void SetCodecId(AVCodecID codec_id) { m_codec_id = codec_id; }


private:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override;
    video_pipeline::graph::BaseData::ptr sink_event(video_pipeline::graph::BaseData::ptr event) override;
    bool finish();
    bool stop_file();
    bool shutdown();
    bool write_packet(std::shared_ptr<AVPacket> &packet);

protected:
    int  m_from_width  = 0;
    int  m_from_height = 0;
    int  m_fps         = 25;
    int  m_bitrate     = 1024 * 1024 * 2;
    FFmpegEncodeMode m_encode_mode = FFmpegEncodeMode::Hardware;

    // 编码格式
    AVCodecID m_codec_id = AV_CODEC_ID_H264;

protected:
    std::string                      m_open_source;  // 读取的文件路径或流地址
    std::shared_ptr<video_pipeline::codec::Enmuxer>   m_enmux;
    std::shared_ptr<video_pipeline::codec::Encoder>   m_encoder;
    bool    m_encoder_finished = false;
    bool    m_file_stopped     = false;

private:
    int m_max_reconnect = 100;
    int m_write_error = 0;
};

}  // namespace video_pipeline::graph

#endif  // VIDEOPIPELINE_FFMPEGOUTPUTNODE_H
