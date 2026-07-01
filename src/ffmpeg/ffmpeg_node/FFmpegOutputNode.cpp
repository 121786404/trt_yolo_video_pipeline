//
// Created by lijin on 2023/12/20.
//

#include "FFmpegOutputNode.h"
#include "utils/TimeTicker.h"
// 具体编码器头(createShared / encode_gpu_nv12 需完整类型)。HwEncoder typedef 在 .h 里。
#ifdef ENABLE_NVENC
#if defined(__ILUVATAR__)
#include "ffmpeg/core/IxEncoder.h"
#else
#include "ffmpeg/core/NvEncoder.h"
#endif
#endif

#include <utility>

namespace Node {

FFmpegOutputNode::FFmpegOutputNode(std::string name,
                                   std::string open_source,
                                   int         from_width,
                                   int         from_height,
                                   int         from_format,
                                   int         to_width,
                                   int         to_height,
                                   int         to_format,
                                   int         fps,
                                   int         bitrate,
                                   AVCodecID   codec_id)
    : m_from_width(from_width),
      m_from_height(from_height),
      m_fps(fps),
      m_bitrate(bitrate),
      m_codec_id(codec_id),
      m_open_source(std::move(open_source)),
      GraphCore::Node(std::move(name), GraphCore::NODE_TYPE::MID_NODE) {
    (void)from_format;
    (void)to_width;
    (void)to_height;
    (void)to_format;
}

Data::BaseData::ptr FFmpegOutputNode::handle_data(Data::BaseData::ptr data) {
    TimeTicker();
    // 无编码器(NVENC 关 → m_nvenc 恒 null；或 URL 为空)→ 空节点直接透传。
    if (!m_nvenc || !m_enmux) {
        return data;
    }
    if (!data->GPU_NV12) {
        ErrorL << "输出节点未拿到 GPU NV12 帧";
        return nullptr;
    }
    // 直接编码 cuOSD 画好框的 GPU NV12，零下载、零额外转换。
    // corex 协作式编码：encode_gpu_nv12 喂帧+排空，返回 false 表示本轮暂无就绪包（非错误），跳过写包。
    auto pkt = alloc_av_packet();
    if (m_nvenc->encode_gpu_nv12(data->GPU_NV12->gpu(), pkt, data->FRAME_PTS)) {
        if (!m_enmux->write_packet(pkt)) {
            ErrorL << "write packet failed";
            m_write_error++;
            if (m_write_error == 100) {
                // 触发重连回调
                error_cb(getName(), GraphCore::StatusCode::NodeError, "输出节点错误，重连中。。。");
                for (int i = 0; i < m_max_reconnect; i++) {
                    if (Reconnect()) {
                        WarnL << "重连成功！";
                        m_write_error = 0;
                        break;
                    } else {
                        WarnL << "输出节点重连中。。。第" << i << "次";
                        std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    }
                }
                return nullptr;
            }
        }
    }
    return data;
}

FFmpegOutputNode::~FFmpegOutputNode() {
    Stop();
    // 收尾冲刷：流结束后向编码器发 EOS，把 pipeline 里残留的尾帧 drain 出来写进 muxer，
    // 再让 m_enmux 析构写 trailer——否则尾部数帧丢失。须在 m_enmux/m_nvenc 析构【之前】。
    if (m_nvenc && m_enmux) {
        while (true) {
            auto pkt = alloc_av_packet();
            if (!m_nvenc->flush(pkt))
                break;
            m_enmux->write_packet(pkt);
        }
    }
}
FFmpegOutputNode::ptr FFmpegOutputNode::CreateShared(std::string        name,
                                                     const std::string &open_source,
                                                     int                from_width,
                                                     int                from_height,
                                                     int                from_format,
                                                     int                to_width,
                                                     int                to_height,
                                                     int                to_format,
                                                     int                fps,
                                                     int                bitrate,
                                                     AVCodecID          codec_id) {
    return std::make_shared<FFmpegOutputNode>(std::move(name), open_source, from_width, from_height,
                                              from_format, to_width, to_height, to_format, fps,
                                              bitrate, codec_id);
}
bool FFmpegOutputNode::Init() {
    if (m_open_source.empty()) {
        return true;  // 无推流 URL，空节点，不创建 encoder/muxer
    }
    if (m_from_width <= 0 || m_from_height <= 0) {
        std::cout << "width or height is 0" << std::endl;
        return false;
    }
#ifndef ENABLE_NVENC
    ErrorL << "NV12 链路需要 ENABLE_NVENC（需 CUDA）";
    return false;
#else
    // NV12-GPU 链路：直接编码解码分辨率的 GPU NV12，无 scaler/缩放
    if (!m_nvenc) {
        m_nvenc = FFmpeg::HwEncoder::createShared(m_codec_id, m_from_width, m_from_height, m_fps,
                                                  m_bitrate, 0);
        if (!m_nvenc->open()) {
            std::cout << "nvenc encoder open failed" << std::endl;
            return false;
        }
        m_encoder = m_nvenc;  // Enmuxer 通过 get_codec_ctx 建流
    }
    if (!m_enmux) {
        m_enmux = FFmpeg::Enmuxer::createShared(m_encoder, m_open_source);
        if (!m_enmux->open()) {
            std::cout << "mux open failed" << std::endl;
            return false;
        }
    }
    return true;
#endif
}

bool FFmpegOutputNode::Reconnect() {
    m_nvenc.reset();  // m_nvenc 恒声明(无 NVENC 时为基类 Encoder 的空指针)
    m_encoder.reset();
    m_enmux.reset();
    return Init();
}

}  // namespace Node
