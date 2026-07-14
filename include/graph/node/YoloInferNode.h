//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_YOLOINFERNODE_H
#define VIDEOPIPELINE_YOLOINFERNODE_H

#include "graph/runtime/ProcessNode.h"

#include <memory>
#include <string>

namespace video_pipeline::infer {
class Infer;
}

namespace video_pipeline::graph {

class YoloInferNode : public video_pipeline::graph::Node {
public:
    typedef std::shared_ptr<YoloInferNode> ptr;

    explicit YoloInferNode(std::string name);

    void set_yolo_infer(std::shared_ptr<video_pipeline::infer::Infer> instance);

private:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override;

private:
    std::shared_ptr<video_pipeline::infer::Infer> m_yolo_infer;
};

}  // namespace video_pipeline::graph

#endif  // VIDEOPIPELINE_YOLOINFERNODE_H
