//
// Created by lijin on 2023/12/21.
//

#include "Mp4RecordTask.h"

#include <utility>

namespace record {

void Mp4RecordTask::record_handler(Data::BaseData::ptr data) {
#ifdef ENABLE_NVENC
    if (!data->GPU_NV12) {
        std::cout << "no gpu nv12 frame" << std::endl;
        return;
    }
    // 首帧时重置计时（解码器有热启动延迟，任务创建到首帧可能超过 duration）
    if (!m_encoding_started) {
        m_create_time      = time(nullptr);
        m_encoding_started = true;
    }
    // NVENC 直接编码 GPU NV12（原生分辨率，无 scaler）。
    // corex 协作式编码：返回 false 表示本轮暂无就绪包（非错误），跳过写包，照常走结束判断。
    auto pkt = alloc_av_packet();
    if (m_nvenc->encode_gpu_nv12(data->GPU_NV12->gpu(), pkt)) {
        if (!m_enmuxer->write_packet(pkt)) {
            std::cout << "write packet failed" << std::endl;
            return;
        }
    }
    // 判断任务是否结束
    if (time(nullptr) - m_create_time > m_config.duration) {
        if (record_complete_cb) {
            record_complete_cb("录制完成", 200, m_config);
        }
        // 收尾：发 EOS 把编码器 pipeline 残留尾帧 drain 出来写进 mp4，再写 trailer，
        // 否则尾部数帧丢失、且文件可能缺帧/不完整。
        while (true) {
            auto fpkt = alloc_av_packet();
            if (!m_nvenc->flush(fpkt))
                break;
            m_enmuxer->write_packet(fpkt);
        }
        m_enmuxer->write_trailer();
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
#if defined(__ILUVATAR__)
    m_nvenc = FFmpeg::IxEncoder::createShared(AV_CODEC_ID_H264, m_config.src_width,
                                              m_config.src_height, m_config.fps, m_config.bitrate, 0);
#else
    m_nvenc = FFmpeg::NvEncoder::createShared(AV_CODEC_ID_H264, m_config.src_width,
                                              m_config.src_height, m_config.fps, m_config.bitrate, 0);
#endif
    if (!m_nvenc->open()) {
        throw std::runtime_error("open nvenc failed");
    }
    m_enmuxer =
        FFmpeg::Enmuxer::createShared(m_nvenc, m_config.save_path + "/" + m_config.file_name);
    if (!m_enmuxer->open()) {
        throw std::runtime_error("open enmux failed");
    }
#else
    throw std::runtime_error("Mp4RecordTask 需要 ENABLE_NVENC");
#endif
}

}  // namespace record