#pragma once

#include "graph/runtime/ProcessNode.h"

#include <string>

#include <memory>

namespace video_pipeline::infer {
class Infer;
}

namespace video_pipeline::graph {

class RoiClassifierNode : public video_pipeline::graph::Node {
public:
    RoiClassifierNode(std::string name, std::shared_ptr<video_pipeline::infer::Infer> classifier_infer);
    ~RoiClassifierNode() override;

    bool Init() override;

private:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override;

private:
    std::shared_ptr<video_pipeline::infer::Infer> m_classifier_infer;
};

}  // namespace video_pipeline::graph
