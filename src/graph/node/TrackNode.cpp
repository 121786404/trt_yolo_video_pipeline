#include "graph/node/TrackNode.h"
#include "graph/data/DetectionResultFuture.h"
#include "graph/tracking/DeepSORTTracker.h"
#include "graph/tracking/JDETracker.h"
#include "graph/tracking/OCSORTTracker.h"

#include <future>
#include <iostream>

namespace video_pipeline::graph {

TrackNode::TrackNode(std::string name, TrackNodeConfig config)
    : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::MID_NODE),
      m_config(std::move(config)) {}

TrackNode::~TrackNode() = default;

video_pipeline::tracking::JDETracker &TrackNode::jde_tracker_for(int stream_id) {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_jde_trackers.find(stream_id);
    if (it == m_jde_trackers.end()) {
        auto tracker = std::make_unique<video_pipeline::tracking::JDETracker>(m_config.jde);
        it = m_jde_trackers.emplace(stream_id, std::move(tracker)).first;
    }
    return *it->second;
}

video_pipeline::tracking::DeepSORTTracker &TrackNode::deepsort_tracker_for(int stream_id) {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_deepsort_trackers.find(stream_id);
    if (it == m_deepsort_trackers.end()) {
        auto tracker = std::make_unique<video_pipeline::tracking::DeepSORTTracker>(m_config.deepsort);
        it = m_deepsort_trackers.emplace(stream_id, std::move(tracker)).first;
    }
    return *it->second;
}

video_pipeline::tracking::OCSORTTracker &TrackNode::ocsort_tracker_for(int stream_id) {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_ocsort_trackers.find(stream_id);
    if (it == m_ocsort_trackers.end()) {
        auto tracker = std::make_unique<video_pipeline::tracking::OCSORTTracker>(m_config.ocsort);
        it = m_ocsort_trackers.emplace(stream_id, std::move(tracker)).first;
    }
    return *it->second;
}

video_pipeline::graph::BaseData::ptr TrackNode::handle_data(video_pipeline::graph::BaseData::ptr data) {
    if (!data) {
        return data;
    }

    DetectBoxArray boxes;
    if (!video_pipeline::graph::tryGetDetectionResult(data->DETECTBOX_FUTURE, boxes, "TrackNode")) {
        return data;
    }

    const int stream_id = data->STREAM_ID;
    DetectBoxArray tracked;
    switch (m_config.type) {
        case TrackerType::JDETracker: {
            tracked = jde_tracker_for(stream_id).update(boxes);
            break;
        }
        case TrackerType::DeepSORTTracker: {
            tracked = deepsort_tracker_for(stream_id).update(boxes);
            break;
        }
        case TrackerType::OCSORTTracker:
            tracked = ocsort_tracker_for(stream_id).update(boxes);
            break;
        case TrackerType::BOTSORTTracker:
            std::cerr << "BOTSORTTracker is not implemented" << std::endl;
            tracked = {};
            break;
    }

    data->DETECTBOX_PROMISE = std::make_shared<std::promise<DetectBoxArray>>();
    data->DETECTBOX_FUTURE = data->DETECTBOX_PROMISE->get_future();
    video_pipeline::graph::trySetDetectionResult(data->DETECTBOX_PROMISE, tracked, "TrackNode");
    return data;
}

}  // namespace video_pipeline::graph
