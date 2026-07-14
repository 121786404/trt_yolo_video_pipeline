#pragma once

namespace video_pipeline::tracking {

struct JDETrackerConfig {
    bool  use_byte = false;
    int   num_classes = 1;
    int   max_lost_frames = 30;
    int   track_buffer = 30;
    float lambda = 0.98f;
    float det_thresh = 0.3f;
    float conf_thres = 0.6f;
    float low_conf_thres = 0.1f;
    float match_thres = 0.9f;
    float first_match_thresh = 0.7f;
    float second_match_thresh = 0.5f;
    float unconfirmed_match_thresh = 0.7f;
    float duplicate_iou_thresh = 0.15f;
    float smooth_alpha = 0.9f;
    float min_box_area = 0.f;
    float vertical_ratio = 0.f;
};

struct DeepSORTTrackerConfig {
    int   budget = 100;
    int   max_age = 70;
    int   n_init = 3;
    float matching_threshold = 0.2f;
    float max_iou_distance = 0.9f;
    float min_box_area = 0.f;
    float vertical_ratio = -1.f;
};

struct OCSORTTrackerConfig {
    float det_thresh = 0.4f;
    int   max_age = 30;
    int   min_hits = 3;
    float iou_threshold = 0.3f;
    int   delta_t = 3;
    float inertia = 0.2f;
    bool  use_byte = false;
    bool  use_angle_cost = false;
    float min_box_area = 0.f;
    float vertical_ratio = 0.f;
};

}  // namespace video_pipeline::tracking
