#include "graph/node/FairMotInferNode.h"
#include "graph/infer/core/Infer.h"
#include "graph/data/DetectionResultFuture.h"

#include <algorithm>
#include <future>
#include <memory>
#include <utility>

namespace video_pipeline::graph {

FairMotInferNode::FairMotInferNode(std::string name,
                                   int stream_id,
                                   int infer_interval,
                                   video_pipeline::infer::Infer::ptr fairmot_infer)
    : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::MID_NODE),
      m_stream_id(stream_id),
      m_infer_interval(std::max(1, infer_interval)),
      m_fairmot_infer(std::move(fairmot_infer)) {}

FairMotInferNode::~FairMotInferNode() = default;

video_pipeline::graph::BaseData::ptr FairMotInferNode::publish_detections(
    const video_pipeline::graph::BaseData::ptr &data, const DetectBoxArray &boxes) {
    if (!data) {
        return nullptr;
    }
    auto promise = std::make_shared<std::promise<DetectBoxArray>>();
    data->DETECTBOX_FUTURE = promise->get_future();
    data->DETECTBOX_PROMISE = promise;
    video_pipeline::graph::trySetDetectionResult(promise, boxes, "FairMotInferNode::publish_detections");
    return data;
}

video_pipeline::graph::BaseData::ptr FairMotInferNode::handle_data(video_pipeline::graph::BaseData::ptr data) {
    if (!data) {
        return nullptr;
    }
    data->STREAM_ID = m_stream_id;
    if (data->FRAME_INDEX % m_infer_interval != 0) {
        // Paddle mot_jde_infer.py reuses the complete previous FairMOT result,
        // including embeddings, on frames skipped by skip_frame_num.
        return publish_detections(data, m_previous_detections);
    }

    auto result = m_fairmot_infer ? m_fairmot_infer->commit(data) : data;
    if (!result) {
        return nullptr;
    }

    DetectBoxArray boxes;
    video_pipeline::graph::tryGetDetectionResult(result->DETECTBOX_FUTURE, boxes, "FairMotInferNode");
    m_previous_detections = boxes;
    return publish_detections(result, boxes);
}

}  // namespace video_pipeline::graph
