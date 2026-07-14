//
// Created by lijin on 2023/12/21.
//

#include "graph/node/YoloInferNode.h"
#include "graph/infer/core/Infer.h"

namespace video_pipeline::graph {

YoloInferNode::YoloInferNode(std::string name) : Node(std::move(name), video_pipeline::graph::NODE_TYPE::MID_NODE) {}
void YoloInferNode::set_yolo_infer(video_pipeline::infer::Infer::ptr instance) {
    m_yolo_infer = instance;
}
video_pipeline::graph::BaseData::ptr YoloInferNode::handle_data(video_pipeline::graph::BaseData::ptr data) {
    return m_yolo_infer->commit(data);
}

}  // namespace video_pipeline::graph
