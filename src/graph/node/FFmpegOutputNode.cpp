//
// Created by lijin on 2023/12/20.
//

#include "graph/node/FFmpegOutputNode.h"
#include "graph/codec/Enmuxer.h"
#include "graph/codec/HardwareEncoder.h"
#include "graph/codec/SoftwareEncoder.h"
#include "graph/data/ControlData.h"
#include "utils/TimeTicker.h"

#include <utility>

namespace video_pipeline::graph {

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
                                   AVCodecID   codec_id,
                                   FFmpegEncodeMode encode_mode)
    : m_from_width(from_width),
      m_from_height(from_height),
      m_fps(fps),
      m_bitrate(bitrate),
      m_codec_id(codec_id),
      m_encode_mode(encode_mode),
      m_open_source(std::move(open_source)),
      video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::MID_NODE) {
    (void)from_format;
    (void)to_width;
    (void)to_height;
    (void)to_format;
}

video_pipeline::graph::BaseData::ptr FFmpegOutputNode::handle_data(video_pipeline::graph::BaseData::ptr data) {
    TimeTicker();
    if (!m_encoder || !m_enmux) {
        return data;
    }

    if (!data->GPU_IMAGE) {
        ErrorL << "输出节点未拿到 GpuImage";
        return nullptr;
    }
    // 编码器自行校验 GpuImage 格式。Corex 硬编返回 false 也可能只是本轮暂无就绪包。
    auto pkt = video_pipeline::codec::makeAvPacket();
    if (m_encoder->encode(*data->GPU_IMAGE, pkt, data->FRAME_PTS)) {
        if (!write_packet(pkt)) {
            return nullptr;
        }
    }
    return data;
}

bool FFmpegOutputNode::write_packet(std::shared_ptr<AVPacket> &packet) {
    if (m_enmux->write_packet(packet)) {
        return true;
    }
    ErrorL << "write packet failed";
    m_write_error++;
    if (m_write_error != 100) {
        return false;
    }

    error_cb(getName(), video_pipeline::graph::StatusCode::NodeError, "输出节点错误，重连中。。。");
    for (int i = 0; i < m_max_reconnect; i++) {
        if (Reconnect()) {
            WarnL << "重连成功！";
            m_write_error = 0;
            return false;
        }
        WarnL << "输出节点重连中。。。第" << i << "次";
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    return false;
}

FFmpegOutputNode::~FFmpegOutputNode() {
    Stop();
    shutdown();
}

video_pipeline::graph::BaseData::ptr FFmpegOutputNode::sink_event(video_pipeline::graph::BaseData::ptr event) {
    auto control = std::dynamic_pointer_cast<video_pipeline::graph::ControlData>(event);
    if (control && control->get_control_type() == video_pipeline::graph::ControlType::EOS) {
        if (!shutdown()) {
            return nullptr;
        }
    }
    return event;
}

bool FFmpegOutputNode::finish() {
    if (m_encoder_finished) {
        return true;
    }
    if (m_encoder && m_enmux) {
        while (true) {
            auto pkt = video_pipeline::codec::makeAvPacket();
            if (!m_encoder->flush(pkt)) {
                break;
            }
            if (!write_packet(pkt)) {
                return false;
            }
        }
    }
    m_encoder_finished = true;
    return true;
}

bool FFmpegOutputNode::stop_file() {
    if (m_file_stopped) {
        return true;
    }
    if (m_enmux) {
        m_enmux->close();
    }
    m_file_stopped = true;
    return true;
}

bool FFmpegOutputNode::shutdown() {
    bool success = finish();
    success = stop_file() && success;
    if (m_encoder) {
        m_encoder->close();
        m_encoder.reset();
    }
    m_enmux.reset();
    return success;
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
                                                     AVCodecID          codec_id,
                                                     FFmpegEncodeMode   encode_mode) {
    return std::make_shared<FFmpegOutputNode>(std::move(name), open_source, from_width, from_height,
                                              from_format, to_width, to_height, to_format, fps,
                                              bitrate, codec_id, encode_mode);
}
bool FFmpegOutputNode::Init() {
    m_encoder_finished = false;
    m_file_stopped = false;
    if (m_open_source.empty()) {
        return true;  // 无推流 URL，空节点，不创建 encoder/muxer
    }
    if (m_from_width <= 0 || m_from_height <= 0) {
        std::cout << "width or height is 0" << std::endl;
        return false;
    }
    if (m_encode_mode == FFmpegEncodeMode::Software) {
        if ((m_from_width & 1) || (m_from_height & 1)) {
            ErrorL << "software YUV420P encoding requires even dimensions";
            return false;
        }
        auto software_encoder = video_pipeline::codec::SoftwareEncoder::createShared(
            m_codec_id, m_from_width, m_from_height, m_fps, m_bitrate);
        if (!software_encoder->open()) {
            return false;
        }
        m_encoder = software_encoder;
    } else {
#ifndef ENABLE_NVENC
        ErrorL << "NV12 hardware encoding requires ENABLE_NVENC";
        return false;
#else
        // NV12-GPU 链路：直接编码解码分辨率的 GPU NV12，无 scaler/缩放
        if (!m_encoder) {
            auto hardware_encoder = video_pipeline::codec::HardwareEncoder::createShared(
                m_codec_id, m_from_width, m_from_height, m_fps, m_bitrate, 0);
            if (!hardware_encoder->open()) {
                std::cout << "nvenc encoder open failed" << std::endl;
                return false;
            }
            m_encoder = hardware_encoder;
        }
#endif
    }
    if (!m_enmux) {
        m_enmux = video_pipeline::codec::Enmuxer::createShared(m_encoder, m_open_source);
        if (!m_enmux->open()) {
            std::cout << "mux open failed" << std::endl;
            return false;
        }
    }
    return true;
}

bool FFmpegOutputNode::Reconnect() {
    shutdown();
    m_encoder_finished = false;
    m_file_stopped = false;
    return Init();
}

}  // namespace video_pipeline::graph
