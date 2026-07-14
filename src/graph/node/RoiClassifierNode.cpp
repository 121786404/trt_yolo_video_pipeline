#include "graph/node/RoiClassifierNode.h"
#include "graph/infer/core/Infer.h"

#include <utility>

namespace video_pipeline::graph {

RoiClassifierNode::RoiClassifierNode(std::string name, video_pipeline::infer::Infer::ptr classifier_infer)
    : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::MID_NODE),
      m_classifier_infer(std::move(classifier_infer)) {}

RoiClassifierNode::~RoiClassifierNode() = default;

bool RoiClassifierNode::Init() {
    if (!video_pipeline::graph::Node::Init()) {
        return false;
    }
    return m_classifier_infer != nullptr;
}

video_pipeline::graph::BaseData::ptr RoiClassifierNode::handle_data(video_pipeline::graph::BaseData::ptr data) {
    return m_classifier_infer ? m_classifier_infer->commit(data) : data;
}

}  // namespace video_pipeline::graph
