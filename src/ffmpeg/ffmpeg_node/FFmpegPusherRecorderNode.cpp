//
// Created by lijin on 2023/12/21.
//

#include "FFmpegPusherRecorderNode.h"

#include "ffmpeg/record/ImageRecordControlData.h"
#include "ffmpeg/record/JpegRecordTask.h"
#include "ffmpeg/record/Mp4RecordControlData.h"
#include "ffmpeg/record/Mp4RecordTask.h"

namespace Node {

FFmpegPusherRecorderNode::~FFmpegPusherRecorderNode() {
    m_record_task_list.clear();
}
FFmpegPusherRecorderNode::FFmpegPusherRecorderNode(std::string name,
                                                   std::string open_source,
                                                   int         from_width,
                                                   int         from_height,
                                                   int         from_format,
                                                   int         to_width,
                                                   int         to_height,
                                                   int         to_format,
                                                   int         fps,
                                                   int         bitrate)
    : FFmpegOutputNode(std::move(name),
                       std::move(open_source),
                       from_width,
                       from_height,
                       from_format,
                       to_width,
                       to_height,
                       to_format,
                       fps,
                       bitrate) {
    auto recode_handle_cb = [this](Data::BaseData::ptr data) {
        auto record_data = std::dynamic_pointer_cast<Data::ControlData>(data);
        if (record_data->get_control_type() == Data::ControlType::IMAGE_RECORD) {
            auto image_record_data =
                std::dynamic_pointer_cast<Data::ImageRecordControlData>(record_data);
            auto image_record_task =
                std::make_shared<record::JpegRecordTask>(image_record_data->get_record_config());
            m_record_task_list.push_back(image_record_task);
            image_record_task->Start();
        }
        if (record_data->get_control_type() == Data::ControlType::VIDEO_RECORD) {
            auto mp4_record_data =
                std::dynamic_pointer_cast<Data::Mp4RecordControlData>(record_data);
            auto mp4_record_task =
                std::make_shared<record::Mp4RecordTask>(mp4_record_data->get_record_config());
            m_record_task_list.push_back(mp4_record_task);
            mp4_record_task->Start();
        }
    };
    set_extra_input_callback(recode_handle_cb);
}

Data::BaseData::ptr FFmpegPusherRecorderNode::handle_data(Data::BaseData::ptr data) {
#ifdef ENABLE_NVENC
    if (!data->GPU_NV12) {
        ErrorL << "no gpu nv12 frame";
        return nullptr;
    }
    // NVENC 直接编码 GPU NV12 → 推流
    auto pkt = alloc_av_packet();
    if (!m_nvenc->encode_gpu_nv12(data->GPU_NV12->gpu(), pkt)) {
        ErrorL << "encode failed";
        return nullptr;
    }
    if (!m_enmux->write_packet(pkt)) {
        ErrorL << "write packet failed";
        return nullptr;
    }
    // 编码后的包存入 data，供下游 record task 复用
    auto new_packet = alloc_av_packet_with(pkt.get());
    data->AV_PACKET = new_packet;
    // 分发给录制任务
    for (auto task = m_record_task_list.begin(); task != m_record_task_list.end();) {
        if ((*task)->get_record_status() == record::RecordStatus::COMPLETED) {
            task = m_record_task_list.erase(task);
        } else {
            (*task)->push(data);
            task++;
        }
    }
    return data;
#else
    ErrorL << "推流节点需要 ENABLE_NVENC";
    return nullptr;
#endif
}

}  // namespace Node