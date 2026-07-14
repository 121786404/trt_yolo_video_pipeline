#pragma once

#include "graph/runtime/ProcessNode.h"
#include "graph/tracking/TrackerConfig.h"

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace video_pipeline::tracking {
class JDETracker;
class DeepSORTTracker;
class OCSORTTracker;
}

namespace video_pipeline::graph {

enum class TrackerType {
    JDETracker,
    DeepSORTTracker,
    OCSORTTracker,
    BOTSORTTracker,
};

struct TrackNodeConfig {
    TrackerType type = TrackerType::JDETracker;
    video_pipeline::tracking::JDETrackerConfig jde{};
    video_pipeline::tracking::DeepSORTTrackerConfig deepsort{};
    video_pipeline::tracking::OCSORTTrackerConfig ocsort{};
};

class TrackNode : public video_pipeline::graph::Node {
public:
    explicit TrackNode(std::string name, TrackNodeConfig config = {});
    ~TrackNode() override;

private:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override;

    video_pipeline::tracking::JDETracker &jde_tracker_for(int stream_id);
    video_pipeline::tracking::DeepSORTTracker &deepsort_tracker_for(int stream_id);
    video_pipeline::tracking::OCSORTTracker &ocsort_tracker_for(int stream_id);

private:
    TrackNodeConfig m_config;
    std::mutex m_mutex;
    std::unordered_map<int, std::unique_ptr<video_pipeline::tracking::JDETracker>> m_jde_trackers;
    std::unordered_map<int, std::unique_ptr<video_pipeline::tracking::DeepSORTTracker>> m_deepsort_trackers;
    std::unordered_map<int, std::unique_ptr<video_pipeline::tracking::OCSORTTracker>> m_ocsort_trackers;
};

}  // namespace video_pipeline::graph
