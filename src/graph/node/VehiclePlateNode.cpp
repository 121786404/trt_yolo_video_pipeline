#include "graph/node/VehiclePlateNode.h"
#include "graph/infer/core/Infer.h"

#include <utility>

namespace video_pipeline::graph {

VehiclePlateNode::VehiclePlateNode(std::string name, video_pipeline::infer::Infer::ptr plate_infer)
    : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::MID_NODE),
      m_plate_infer(std::move(plate_infer)) {}

VehiclePlateNode::~VehiclePlateNode() = default;

bool VehiclePlateNode::Init() {
    if (!video_pipeline::graph::Node::Init()) {
        return false;
    }
    return m_plate_infer != nullptr;
}

video_pipeline::graph::BaseData::ptr VehiclePlateNode::handle_data(video_pipeline::graph::BaseData::ptr data) {
    return m_plate_infer ? m_plate_infer->commit(data) : data;
}

}  // namespace video_pipeline::graph
