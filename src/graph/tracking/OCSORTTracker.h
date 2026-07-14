#pragma once

#include "graph/data/DetectionBox.h"
#include "graph/tracking/TrackerConfig.h"

#include <array>
#include <utility>
#include <vector>

namespace video_pipeline::tracking {

class OCSORTTracker {
public:
    explicit OCSORTTracker(OCSORTTrackerConfig config = {});

    DetectBoxArray update(const DetectBoxArray &detections);
    void reset();

private:
    struct Track {
        using Vec7 = std::array<double, 7>;
        using Mat7 = std::array<std::array<double, 7>, 7>;

        Vec7 x{};
        Mat7 p{};
        Mat7 q{};
        std::array<double, 5> last_observation{-1.0, -1.0, -1.0, -1.0, -1.0};
        DetectBox box;
        int id = 0;
        int age = 0;
        int hits = 0;
        int hit_streak = 0;
        int time_since_update = 0;
        float score = 0.f;
    };

    using Ltrb = std::array<double, 4>;
    using LtrbScore = std::array<double, 5>;
    using Matrix = std::vector<std::vector<double>>;

    static LtrbScore box_to_ltrb_score(const DetectBox &box);
    static DetectBox ltrb_to_box(const Track &track);
    static Ltrb convert_x_to_ltrb(const Track &track);
    static std::array<double, 4> convert_ltrb_to_z(const LtrbScore &box);
    static double iou_ltrb(const LtrbScore &a, const LtrbScore &b);
    static Matrix iou_matrix(const std::vector<LtrbScore> &dets, const std::vector<LtrbScore> &tracks);
    static std::vector<std::pair<int, int>> linear_assignment(const Matrix &cost);
    static std::vector<std::pair<int, int>> associate_only_iou(const Matrix &iou,
                                                              float threshold,
                                                              std::vector<int> &unmatched_dets,
                                                              std::vector<int> &unmatched_tracks);
    void initiate(const DetectBox &box);
    void update_track(Track &track, const DetectBox *box);
    LtrbScore predict(Track &track);

private:
    OCSORTTrackerConfig m_config;
    int m_frame_count = 0;
    int m_next_id = 1;
    std::vector<Track> m_tracks;
};

}  // namespace video_pipeline::tracking
