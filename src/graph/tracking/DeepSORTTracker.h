#pragma once

#include "graph/data/DetectionBox.h"
#include "graph/tracking/TrackerConfig.h"
#include "graph/tracking/KalmanFilter.h"

#include <array>
#include <deque>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace video_pipeline::tracking {

class DeepSORTTracker {
public:
    explicit DeepSORTTracker(DeepSORTTrackerConfig config = {});

    DetectBoxArray update(const DetectBoxArray &detections);
    void reset();

private:
    enum class TrackState { Tentative = 1, Confirmed = 2, Deleted = 3 };

    struct Detection {
        std::array<float, 4> tlwh{};
        float score = 0.f;
        int cls_id = 0;
        std::vector<float> feature{};
    };

    struct Track {
        KalmanFilter::Vec8 mean{};
        KalmanFilter::Mat8 covariance{};
        int track_id = 0;
        int hits = 1;
        int age = 1;
        int time_since_update = 0;
        int cls_id = 0;
        float score = 0.f;
        TrackState state = TrackState::Tentative;
        std::vector<std::vector<float>> features{};
        std::vector<float> feat{};
    };

    using MatchPair = std::pair<int, int>;

    void predict();
    void initiate_track(const Detection &detection);
    void update_track(Track &track, const Detection &detection);
    void mark_missed(Track &track) const;
    bool is_confirmed(const Track &track) const;
    bool is_deleted(const Track &track) const;

    std::tuple<std::vector<MatchPair>, std::vector<int>, std::vector<int>>
    match(const std::vector<Detection> &detections);

    std::tuple<std::vector<MatchPair>, std::vector<int>, std::vector<int>>
    matching_cascade(const std::vector<Detection> &detections,
                     const std::vector<int>       &track_indices,
                     const std::vector<int>       &detection_indices);

    std::tuple<std::vector<MatchPair>, std::vector<int>, std::vector<int>>
    min_cost_matching(const std::vector<std::vector<float>> &cost_matrix,
                      float                                  max_distance,
                      const std::vector<int>                &track_indices,
                      const std::vector<int>                &detection_indices) const;

    std::vector<std::vector<float>> gated_metric(const std::vector<Detection> &detections,
                                                 const std::vector<int>       &track_indices,
                                                 const std::vector<int>       &detection_indices) const;
    std::vector<std::vector<float>> iou_cost(const std::vector<Detection> &detections,
                                             const std::vector<int>       &track_indices,
                                             const std::vector<int>       &detection_indices) const;
    std::vector<std::vector<float>> metric_distance(const std::vector<std::vector<float>> &features,
                                                    const std::vector<int>                &targets) const;
    void metric_partial_fit(const std::vector<std::vector<float>> &features,
                            const std::vector<int>                &targets,
                            const std::vector<int>                &active_targets);

    static Detection make_detection(const DetectBox &box);
    static std::array<float, 4> tlwh_to_xyah(const std::array<float, 4> &tlwh);
    static std::array<float, 4> mean_to_tlwh(const KalmanFilter::Vec8 &mean);
    static DetectBox track_to_box(const Track &track);
    static float iou_tlwh(const std::array<float, 4> &bbox, const std::array<float, 4> &candidate);
    static float cosine_distance(const std::vector<float> &a, const std::vector<float> &b);

private:
    DeepSORTTrackerConfig m_config;
    KalmanFilter m_kalman;
    int m_next_id = 1;
    std::vector<Track> m_tracks;
    std::unordered_map<int, std::deque<std::vector<float>>> m_samples;
};

}  // namespace video_pipeline::tracking
