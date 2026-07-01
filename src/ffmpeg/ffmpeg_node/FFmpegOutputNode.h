//
// Created by lijin on 2023/12/20.
//

#ifndef VIDEOPIPELINE_FFMPEGOUTPUTNODE_H
#define VIDEOPIPELINE_FFMPEGOUTPUTNODE_H

#include "ffmpeg/core/Encoder.h"
#include "ffmpeg/core/Enmuxer.h"
#include "graph/core/node/ProcessNode.h"
#include <thread>
#include "utils/logger.h"

namespace FFmpeg {
// 前置声明：解耦 header 与具体编码器。按平台选硬件视频编码器，统一以 HwEncoder 引用：
//   原生 NVIDIA -> NvEncoder；Iluvatar Corex -> IxEncoder；无 NVENC -> 回退基类 Encoder
//   (此时 m_nvenc 恒为 null，handle_data 直接透传，不编码)。与解码侧 HwDecoder 对称。
#ifdef ENABLE_NVENC
#if defined(__ILUVATAR__)
class IxEncoder;
using HwEncoder = IxEncoder;
#else
class NvEncoder;
using HwEncoder = NvEncoder;
#endif
#else
using HwEncoder = Encoder;
#endif
}  // namespace FFmpeg

namespace Node {

class FFmpegOutputNode : public GraphCore::Node {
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
                     AVCodecID   codec_id  = AV_CODEC_ID_H264);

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
                                              AVCodecID          codec_id = AV_CODEC_ID_H264);

public:
    bool Init() override;
    bool Reconnect();
    void SetCodecId(AVCodecID codec_id) { m_codec_id = codec_id; }


private:
    Data::BaseData::ptr handle_data(Data::BaseData::ptr data) override;

protected:
    int  m_from_width  = 0;
    int  m_from_height = 0;
    int  m_fps         = 25;
    int  m_bitrate     = 1024 * 1024 * 2;

    // 编码格式
    AVCodecID m_codec_id = AV_CODEC_ID_H264;

protected:
    std::string                      m_open_source;  // 读取的文件路径或流地址
    std::shared_ptr<FFmpeg::Enmuxer>   m_enmux;
    std::shared_ptr<FFmpeg::Encoder>   m_encoder;
    // 无条件持有(类型由 HwEncoder 平台选择，无 NVENC 时为基类 Encoder)：NVENC 关时恒 null →
    // handle_data 透传；开时为 Nv/IxEncoder。与解码侧 m_decoder(shared_ptr<HwDecoder>) 对称。
    std::shared_ptr<FFmpeg::HwEncoder> m_nvenc;

    int pts = 0;

private:
    int m_max_reconnect = 100;
    int m_write_error = 0;
};

}  // namespace Node

#endif  // VIDEOPIPELINE_FFMPEGOUTPUTNODE_H
