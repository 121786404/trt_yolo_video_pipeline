//
// Created by lijin on 2023/12/21.
//

#include "graph/node/FFmpegRecordNode.h"
#include "graph/data/ImageRecordControlData.h"
#include "graph/record/JpegRecordTask.h"
#include "graph/data/Mp4RecordControlData.h"
#include "graph/record/Mp4RecordTask.h"

namespace video_pipeline::graph {
video_pipeline::graph::BaseData::ptr FFmpegRecordNode::handle_data(video_pipeline::graph::BaseData::ptr data) {
    for (auto task = m_record_task_list.begin(); task != m_record_task_list.end();) {
        if ((*task)->get_record_status() == video_pipeline::record::RecordStatus::COMPLETED) {
            task = m_record_task_list.erase(task);
        } else {
            (*task)->push(data);
            task++;
        }
    }
    return data;
}

FFmpegRecordNode::FFmpegRecordNode(const std::string &name)
    : Node(name, video_pipeline::graph::NODE_TYPE::DES_NODE) {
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

FFmpegRecordNode::~FFmpegRecordNode() {
    m_record_task_list.clear();
}
}  // namespace video_pipeline::graph