#pragma once

#include "graph/data/DetectionBox.h"
#include "graph/tracking/TrackerConfig.h"
#include "graph/tracking/KalmanFilter.h"

#include <array>
#include <map>
#include <vector>

namespace video_pipeline::tracking {

class JDETracker {
public:
    explicit JDETracker(JDETrackerConfig config = {});

    DetectBoxArray update(const DetectBoxArray &detections);
    void reset();

private:
    enum class State { New = 0, Tracked = 1, Lost = 2, Removed = 3 };

    struct Trajectory {
        State state = State::New;
        DetectBox box;
        std::array<float, 4> ltrb{};
        std::array<float, 4> xyah{};
        std::vector<float> smooth_embedding;
        std::vector<float> current_embedding;
        KalmanFilter::Vec8 mean{};
        KalmanFilter::Mat8 covariance{};
        int id = 0;
        bool is_activated = false;
        int timestamp = 0;
        int starttime = 0;
        float score = 0.f;
        int length = 0;
    };

    using Pool = std::vector<Trajectory>;
    using PtrPool = std::vector<Trajectory *>;
    using Match = std::map<int, int>;

    DetectBoxArray update_jde(const DetectBoxArray &detections);
    DetectBoxArray update_byte(const DetectBoxArray &detections);
    DetectBoxArray collect_output_tracks() const;

    Trajectory make_candidate(const DetectBox &box) const;
    void activate(Trajectory &track, int timestamp);
    void predict(Trajectory &track) const;
    void update_track(Trajectory &track, const Trajectory &candidate, int timestamp, bool update_embedding = true) const;
    void reactivate(Trajectory &track, const Trajectory &candidate, int timestamp, bool new_id = false) const;
    void update_embedding(Trajectory &track, const std::vector<float> &embedding) const;

    PtrPool ptr_pool(Pool &pool);
    static PtrPool add_ptr_pool(const PtrPool &a, Pool &b);
    Pool add_pool_ptr(const Pool &a, const PtrPool &b) const;
    Pool add_pool_pool(const Pool &a, const Pool &b) const;
    static Pool sub_pool(const Pool &a, const Pool &b);
    void remove_duplicate_trajectory(Pool &a, Pool &b) const;

    std::vector<std::vector<float>> motion_distance(const PtrPool &a, const Pool &b) const;
    static std::vector<std::vector<float>> embedding_distance(const PtrPool &a, const Pool &b);
    std::vector<std::vector<float>> mahalanobis_distance(const PtrPool &a, const Pool &b) const;
    static std::vector<std::vector<float>> iou_distance(const PtrPool &a, const PtrPool &b);
    static std::vector<std::vector<float>> iou_distance(const PtrPool &a, const Pool &b);
    static std::vector<std::vector<float>> iou_distance(const Pool &a, const Pool &b);

    static void linear_assignment(const std::vector<std::vector<float>> &cost,
                                  int rows,
                                  int cols,
                                  float cost_limit,
                                  Match &matches,
                                  std::vector<int> &mismatch_row,
                                  std::vector<int> &mismatch_col);

    static std::array<float, 4> box_to_ltrb(const DetectBox &box);
    static std::array<float, 4> ltrb_to_xyah(const std::array<float, 4> &ltrb);
    static DetectBox ltrb_to_box(const Trajectory &track);
    static std::array<float, 4> trajectory_ltrb(const Trajectory &track);
    static float iou_ltrb(const std::array<float, 4> &a, const std::array<float, 4> &b);
    static void normalize(std::vector<float> &feature);
    static float embedding_cost(const std::vector<float> &a, const std::vector<float> &b);

private:
    JDETrackerConfig m_config;
    KalmanFilter m_kalman;
    int m_timestamp = 0;
    int m_next_id = 1;
    Pool m_tracked_trajectories;
    Pool m_lost_trajectories;
    Pool m_removed_trajectories;
};

}  // namespace video_pipeline::tracking
