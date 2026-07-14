#include "graph/node/RoiEmbeddingNode.h"
#include "graph/infer/core/Infer.h"

#include <utility>

namespace video_pipeline::graph {

RoiEmbeddingNode::RoiEmbeddingNode(std::string name, video_pipeline::infer::Infer::ptr reid_infer)
    : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::MID_NODE),
      m_reid_infer(std::move(reid_infer)) {}

RoiEmbeddingNode::~RoiEmbeddingNode() = default;

bool RoiEmbeddingNode::Init() {
    if (!video_pipeline::graph::Node::Init()) {
        return false;
    }
    if (!m_reid_infer) {
        return false;
    }
    return true;
}

video_pipeline::graph::BaseData::ptr RoiEmbeddingNode::handle_data(video_pipeline::graph::BaseData::ptr data) {
    return m_reid_infer ? m_reid_infer->commit(data) : data;
}

}  // namespace video_pipeline::graph
