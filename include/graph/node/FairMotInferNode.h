#pragma once

#include "graph/data/DetectionBox.h"
#include "graph/runtime/ProcessNode.h"

#include <string>

#include <memory>

namespace video_pipeline::infer {
class Infer;
}

namespace video_pipeline::graph {

class FairMotInferNode : public video_pipeline::graph::Node {
public:
    FairMotInferNode(std::string name,
                     int stream_id,
                     int infer_interval,
                     std::shared_ptr<video_pipeline::infer::Infer> fairmot_infer);
    ~FairMotInferNode() override;

private:
    static video_pipeline::graph::BaseData::ptr publish_detections(
        const video_pipeline::graph::BaseData::ptr &data, const DetectBoxArray &boxes);
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override;

private:
    int m_stream_id = 0;
    int m_infer_interval = 1;
    std::shared_ptr<video_pipeline::infer::Infer> m_fairmot_infer;
    DetectBoxArray m_previous_detections;
};

}  // namespace video_pipeline::graph
