//
// Created by lijin on 2023/12/21.
//

#include "FFmpegPusherRecorderNode.h"

#include "graph/data/ImageRecordControlData.h"
#include "graph/record/JpegRecordTask.h"
#include "graph/data/Mp4RecordControlData.h"
#include "graph/record/Mp4RecordTask.h"

namespace video_pipeline::graph {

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
    auto recode_handle_cb = [this](video_pipeline::graph::BaseData::ptr data) {
        auto record_data = std::dynamic_pointer_cast<video_pipeline::graph::ControlData>(data);
        if (record_data->get_control_type() == video_pipeline::graph::ControlType::IMAGE_RECORD) {
            auto image_record_data =
                std::dynamic_pointer_cast<video_pipeline::graph::ImageRecordControlData>(record_data);
            auto image_record_task =
                std::make_shared<video_pipeline::record::JpegRecordTask>(image_record_data->get_record_config());
            m_record_task_list.push_back(image_record_task);
            image_record_task->Start();
        }
        if (record_data->get_control_type() == video_pipeline::graph::ControlType::VIDEO_RECORD) {
            auto mp4_record_data =
                std::dynamic_pointer_cast<video_pipeline::graph::Mp4RecordControlData>(record_data);
            auto mp4_record_task =
                std::make_shared<video_pipeline::record::Mp4RecordTask>(mp4_record_data->get_record_config());
            m_record_task_list.push_back(mp4_record_task);
            mp4_record_task->Start();
        }
    };
    set_extra_input_callback(recode_handle_cb);
}

video_pipeline::graph::BaseData::ptr FFmpegPusherRecorderNode::handle_data(video_pipeline::graph::BaseData::ptr data) {
#ifdef ENABLE_NVENC
    if (!data->GPU_IMAGE) {
        ErrorL << "no gpu nv12 frame";
        return nullptr;
    }
    // NVENC 直接编码 GPU NV12 → 推流
    auto pkt = video_pipeline::codec::makeAvPacket();
    if (!m_encoder->encode(*data->GPU_IMAGE, pkt, data->FRAME_PTS)) {
        ErrorL << "encode failed";
        return nullptr;
    }
    if (!m_enmux->write_packet(pkt)) {
        ErrorL << "write packet failed";
        return nullptr;
    }
    // 编码后的包存入 data，供下游 record task 复用
    auto new_packet = video_pipeline::codec::cloneAvPacket(pkt.get());
    data->AV_PACKET = new_packet;
    // 分发给录制任务
    for (auto task = m_record_task_list.begin(); task != m_record_task_list.end();) {
        if ((*task)->get_record_status() == video_pipeline::record::RecordStatus::COMPLETED) {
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

}  // namespace video_pipeline::graph
