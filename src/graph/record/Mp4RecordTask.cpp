//
// Created by lijin on 2023/12/21.
//

#include "Mp4RecordTask.h"

#include <utility>

namespace video_pipeline::record {

void Mp4RecordTask::finish() {
#ifdef ENABLE_NVENC
    if (m_finished) {
        return;
    }
    if (m_hardware_encoder && m_enmuxer) {
        while (true) {
            auto packet = video_pipeline::codec::makeAvPacket();
            if (!m_hardware_encoder->flush(packet)) {
                break;
            }
            m_enmuxer->write_packet(packet);
        }
        m_enmuxer->close();
    }
    m_finished = true;
#endif
}

void Mp4RecordTask::record_handler(video_pipeline::graph::BaseData::ptr data) {
#ifdef ENABLE_NVENC
    if (!data->GPU_IMAGE) {
        std::cout << "no gpu nv12 frame" << std::endl;
        return;
    }
    // 文件源可能远快于实时速度，录制时长必须按媒体时间计算。没有有效 PTS 的
    // 直播/自定义输入才回退到墙上时间。
    if (!m_encoding_started) {
        m_create_time      = time(nullptr);
        m_first_pts        = data->FRAME_PTS;
        m_encoding_started = true;
    }
    // NVENC 直接编码 GPU NV12（原生分辨率，无 scaler）。
    // corex 协作式编码：返回 false 表示本轮暂无就绪包（非错误），跳过写包，照常走结束判断。
    auto pkt = video_pipeline::codec::makeAvPacket();
    if (m_hardware_encoder->encode(*data->GPU_IMAGE, pkt, data->FRAME_PTS)) {
        if (!m_enmuxer->write_packet(pkt)) {
            std::cout << "write packet failed" << std::endl;
            return;
        }
    }
    bool duration_reached = false;
    if (m_first_pts != AV_NOPTS_VALUE && data->FRAME_PTS != AV_NOPTS_VALUE) {
        duration_reached =
            data->FRAME_PTS - m_first_pts >= static_cast<int64_t>(m_config.duration) * 1000;
    } else {
        duration_reached = time(nullptr) - m_create_time >= m_config.duration;
    }
    if (duration_reached) {
        if (record_complete_cb) {
            record_complete_cb("录制完成", 200, m_config);
        }
        finish();
        record_status = RecordStatus::COMPLETED;
    }
#endif
}

Mp4RecordTask::Mp4RecordTask(RecordConfig config) : RecordTask(std::move(config)) {
    if (m_config.record_type != RecordType::VIDEO_RECORD) {
        throw std::runtime_error("Mp4MuxRecordTask only support video record");
    }
#ifdef ENABLE_NVENC
    // GPU NV12 链路：直接编码解码分辨率(src)，无缩放
    m_hardware_encoder = video_pipeline::codec::HardwareEncoder::createShared(
        AV_CODEC_ID_H264, m_config.src_width, m_config.src_height,
        m_config.fps, m_config.bitrate, 0);
    if (!m_hardware_encoder->open()) {
        throw std::runtime_error("open nvenc failed");
    }
    m_enmuxer = video_pipeline::codec::Enmuxer::createShared(
        m_hardware_encoder, m_config.save_path + "/" + m_config.file_name);
    if (!m_enmuxer->open()) {
        throw std::runtime_error("open enmux failed");
    }
#else
    throw std::runtime_error("Mp4RecordTask 需要 ENABLE_NVENC");
#endif
}

Mp4RecordTask::~Mp4RecordTask() {
    Stop();
    finish();
}

}  // namespace video_pipeline::record
