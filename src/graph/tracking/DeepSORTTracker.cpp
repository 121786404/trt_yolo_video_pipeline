#include "graph/tracking/DeepSORTTracker.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <unordered_set>

namespace video_pipeline::tracking {
namespace {

constexpr float kInfCost = 1.0e5f;
constexpr float kChi2Inv95_4 = 9.4877f;


std::vector<int> solve_assignment(const std::vector<std::vector<float>> &cost) {
    int rows = static_cast<int>(cost.size());
    int cols = rows > 0 ? static_cast<int>(cost[0].size()) : 0;
    std::vector<int> result(rows, -1);
    if (rows == 0 || cols == 0) return result;

    // Paddle DeepSORT calls scipy.optimize.linear_sum_assignment. This follows
    // SciPy's rectangular shortest-augmenting-path traversal, including its
    // tie handling for the many equal costs produced by threshold clamping.
    // Reference: scipy/optimize/rectangular_lsap/rectangular_lsap.cpp.
    const bool transpose = cols < rows;
    const int nr = transpose ? cols : rows;
    const int nc = transpose ? rows : cols;
    std::vector<std::vector<double>> matrix(nr, std::vector<double>(nc));
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            if (transpose) matrix[col][row] = cost[row][col];
            else matrix[row][col] = cost[row][col];
        }
    }

    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> u(nr, 0.0), v(nc, 0.0), shortest_path_costs(nc);
    std::vector<int> path(nc, -1), col_for_row(nr, -1), row_for_col(nc, -1);
    std::vector<int> remaining(nc);
    std::vector<char> visited_rows(nr), visited_cols(nc);

    for (int current_row = 0; current_row < nr; ++current_row) {
        for (int index = 0; index < nc; ++index) remaining[index] = nc - index - 1;
        std::fill(visited_rows.begin(), visited_rows.end(), false);
        std::fill(visited_cols.begin(), visited_cols.end(), false);
        std::fill(shortest_path_costs.begin(), shortest_path_costs.end(), inf);

        int sink = -1;
        int row = current_row;
        int remaining_count = nc;
        double min_value = 0.0;
        while (sink < 0) {
            int remaining_index = -1;
            double lowest = inf;
            visited_rows[row] = true;
            for (int index = 0; index < remaining_count; ++index) {
                const int col = remaining[index];
                const double reduced = min_value + matrix[row][col] - u[row] - v[col];
                if (reduced < shortest_path_costs[col]) {
                    path[col] = row;
                    shortest_path_costs[col] = reduced;
                }
                if (shortest_path_costs[col] < lowest ||
                    (shortest_path_costs[col] == lowest && row_for_col[col] < 0)) {
                    lowest = shortest_path_costs[col];
                    remaining_index = index;
                }
            }

            min_value = lowest;
            const int col = remaining[remaining_index];
            if (row_for_col[col] < 0) sink = col;
            else row = row_for_col[col];
            visited_cols[col] = true;
            remaining[remaining_index] = remaining[--remaining_count];
        }

        u[current_row] += min_value;
        for (int index = 0; index < nr; ++index) {
            if (visited_rows[index] && index != current_row) {
                u[index] += min_value - shortest_path_costs[col_for_row[index]];
            }
        }
        for (int col = 0; col < nc; ++col) {
            if (visited_cols[col]) v[col] -= min_value - shortest_path_costs[col];
        }

        int col = sink;
        while (true) {
            const int assigned_row = path[col];
            row_for_col[col] = assigned_row;
            std::swap(col_for_row[assigned_row], col);
            if (assigned_row == current_row) break;
        }
    }

    if (transpose) {
        for (int original_col = 0; original_col < nr; ++original_col) {
            const int original_row = col_for_row[original_col];
            if (original_row >= 0) result[original_row] = original_col;
        }
    } else {
        result = std::move(col_for_row);
    }
    return result;
}

template <typename T>
bool contains_value(const std::vector<T> &values, const T &value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

}  // namespace

DeepSORTTracker::DeepSORTTracker(DeepSORTTrackerConfig config) : m_config(config) {}

void DeepSORTTracker::reset() {
    m_next_id = 1;
    m_tracks.clear();
    m_samples.clear();
}

bool DeepSORTTracker::is_confirmed(const Track &track) const {
    return track.state == TrackState::Confirmed;
}

bool DeepSORTTracker::is_deleted(const Track &track) const {
    return track.state == TrackState::Deleted;
}

void DeepSORTTracker::predict() {
    for (auto &track : m_tracks) {
        m_kalman.predict(track.mean, track.covariance);
        ++track.age;
        ++track.time_since_update;
    }
}

void DeepSORTTracker::update_track(Track &track, const Detection &detection) {
    auto measurement = tlwh_to_xyah(detection.tlwh);
    m_kalman.update(track.mean, track.covariance, measurement);
    track.features.push_back(detection.feature);
    track.feat = detection.feature;
    track.cls_id = detection.cls_id;
    track.score = detection.score;
    ++track.hits;
    track.time_since_update = 0;
    if (track.state == TrackState::Tentative && track.hits >= m_config.n_init) {
        track.state = TrackState::Confirmed;
    }
}

void DeepSORTTracker::mark_missed(Track &track) const {
    if (track.state == TrackState::Tentative) {
        track.state = TrackState::Deleted;
    } else if (track.time_since_update > m_config.max_age) {
        track.state = TrackState::Deleted;
    }
}

void DeepSORTTracker::initiate_track(const Detection &detection) {
    Track track;
    auto measurement = tlwh_to_xyah(detection.tlwh);
    m_kalman.initiate(measurement, track.mean, track.covariance);
    track.track_id = m_next_id++;
    track.hits = 1;
    track.age = 1;
    track.time_since_update = 0;
    track.cls_id = detection.cls_id;
    track.score = detection.score;
    track.state = TrackState::Tentative;
    track.feat = detection.feature;
    if (!detection.feature.empty()) track.features.push_back(detection.feature);
    m_tracks.emplace_back(std::move(track));
}

DeepSORTTracker::Detection DeepSORTTracker::make_detection(const DetectBox &box) {
    Detection detection;
    detection.tlwh = {box.left, box.top, box.right - box.left + 1.f, box.bottom - box.top + 1.f};
    detection.score = box.confidence;
    detection.cls_id = box.class_label;
    detection.feature = box.embedding;
    return detection;
}

std::array<float, 4> DeepSORTTracker::tlwh_to_xyah(const std::array<float, 4> &tlwh) {
    float h = std::max(1e-6f, tlwh[3]);
    return {tlwh[0] + tlwh[2] * 0.5f, tlwh[1] + tlwh[3] * 0.5f, tlwh[2] / h, h};
}

std::array<float, 4> DeepSORTTracker::mean_to_tlwh(const KalmanFilter::Vec8 &mean) {
    float w = mean[2] * mean[3];
    float h = mean[3];
    return {mean[0] - w * 0.5f, mean[1] - h * 0.5f, w, h};
}

DetectBox DeepSORTTracker::track_to_box(const Track &track) {
    auto tlwh = mean_to_tlwh(track.mean);
    DetectBox box;
    box.left = tlwh[0];
    box.top = tlwh[1];
    box.right = tlwh[0] + tlwh[2];
    box.bottom = tlwh[1] + tlwh[3];
    box.confidence = track.score;
    box.class_label = track.cls_id;
    box.track_id = track.track_id;
    box.embedding = track.feat;
    return box;
}

float DeepSORTTracker::iou_tlwh(const std::array<float, 4> &bbox, const std::array<float, 4> &candidate) {
    float ax2 = bbox[0] + bbox[2];
    float ay2 = bbox[1] + bbox[3];
    float bx2 = candidate[0] + candidate[2];
    float by2 = candidate[1] + candidate[3];
    float left = std::max(bbox[0], candidate[0]);
    float top = std::max(bbox[1], candidate[1]);
    float right = std::min(ax2, bx2);
    float bottom = std::min(ay2, by2);
    float w = std::max(0.f, right - left);
    float h = std::max(0.f, bottom - top);
    float inter = w * h;
    float area_a = std::max(0.f, bbox[2]) * std::max(0.f, bbox[3]);
    float area_b = std::max(0.f, candidate[2]) * std::max(0.f, candidate[3]);
    float denom = area_a + area_b - inter;
    return denom > 0.f ? inter / denom : 0.f;
}

float DeepSORTTracker::cosine_distance(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.empty() || b.empty()) return 1.f;
    size_t n = std::min(a.size(), b.size());
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
    }
    if (aa <= 0.0 || bb <= 0.0) return 1.f;
    return static_cast<float>(1.0 - dot / std::sqrt(aa * bb));
}

std::vector<std::vector<float>> DeepSORTTracker::metric_distance(
    const std::vector<std::vector<float>> &features,
    const std::vector<int>                &targets) const {
    std::vector<std::vector<float>> cost(targets.size(), std::vector<float>(features.size(), 0.f));
    for (size_t i = 0; i < targets.size(); ++i) {
        auto it = m_samples.find(targets[i]);
        for (size_t j = 0; j < features.size(); ++j) {
            float best = 1.f;
            if (it != m_samples.end()) {
                for (const auto &sample : it->second) {
                    best = std::min(best, cosine_distance(sample, features[j]));
                }
            }
            cost[i][j] = best;
        }
    }
    return cost;
}

std::vector<std::vector<float>> DeepSORTTracker::gated_metric(
    const std::vector<Detection> &detections,
    const std::vector<int>       &track_indices,
    const std::vector<int>       &detection_indices) const {
    std::vector<std::vector<float>> features;
    std::vector<int> targets;
    features.reserve(detection_indices.size());
    targets.reserve(track_indices.size());
    for (int idx : detection_indices) features.push_back(detections[idx].feature);
    for (int idx : track_indices) targets.push_back(m_tracks[idx].track_id);

    auto cost = metric_distance(features, targets);
    std::vector<KalmanFilter::Vec4> measurements;
    measurements.reserve(detection_indices.size());
    for (int idx : detection_indices) measurements.push_back(tlwh_to_xyah(detections[idx].tlwh));
    for (size_t row = 0; row < track_indices.size(); ++row) {
        const auto &track = m_tracks[track_indices[row]];
        auto gating = m_kalman.gating_distance(track.mean, track.covariance, measurements, false);
        for (size_t col = 0; col < gating.size(); ++col) {
            if (gating[col] > kChi2Inv95_4) cost[row][col] = kInfCost;
        }
    }
    return cost;
}

std::vector<std::vector<float>> DeepSORTTracker::iou_cost(
    const std::vector<Detection> &detections,
    const std::vector<int>       &track_indices,
    const std::vector<int>       &detection_indices) const {
    std::vector<std::vector<float>> cost(track_indices.size(), std::vector<float>(detection_indices.size(), 0.f));
    for (size_t row = 0; row < track_indices.size(); ++row) {
        const auto &track = m_tracks[track_indices[row]];
        if (track.time_since_update > 1) {
            std::fill(cost[row].begin(), cost[row].end(), kInfCost);
            continue;
        }
        auto tlwh = mean_to_tlwh(track.mean);
        for (size_t col = 0; col < detection_indices.size(); ++col) {
            cost[row][col] = 1.f - iou_tlwh(tlwh, detections[detection_indices[col]].tlwh);
        }
    }
    return cost;
}

std::tuple<std::vector<DeepSORTTracker::MatchPair>, std::vector<int>, std::vector<int>>
DeepSORTTracker::min_cost_matching(const std::vector<std::vector<float>> &cost_matrix,
                                   float                                  max_distance,
                                   const std::vector<int>                &track_indices,
                                   const std::vector<int>                &detection_indices) const {
    if (track_indices.empty() || detection_indices.empty()) {
        return {{}, track_indices, detection_indices};
    }

    auto cost = cost_matrix;
    for (auto &row : cost)
        for (float &value : row)
            if (value > max_distance) value = max_distance + 1e-5f;

    auto assignment = solve_assignment(cost);
    std::vector<MatchPair> matches;
    std::vector<int> unmatched_tracks;
    std::vector<int> unmatched_detections;

    for (size_t col = 0; col < detection_indices.size(); ++col) {
        if (!contains_value(assignment, static_cast<int>(col))) {
            unmatched_detections.push_back(detection_indices[col]);
        }
    }

    for (size_t row = 0; row < assignment.size(); ++row) {
        int col = assignment[row];
        if (col < 0 || col >= static_cast<int>(detection_indices.size())) {
            unmatched_tracks.push_back(track_indices[row]);
            continue;
        }
        if (cost[row][col] > max_distance) {
            unmatched_tracks.push_back(track_indices[row]);
            unmatched_detections.push_back(detection_indices[col]);
            continue;
        }
        matches.emplace_back(track_indices[row], detection_indices[col]);
    }
    return {matches, unmatched_tracks, unmatched_detections};
}

std::tuple<std::vector<DeepSORTTracker::MatchPair>, std::vector<int>, std::vector<int>>
DeepSORTTracker::matching_cascade(const std::vector<Detection> &detections,
                                  const std::vector<int>       &track_indices,
                                  const std::vector<int>       &detection_indices) {
    std::vector<int> unmatched_detections = detection_indices;
    std::vector<MatchPair> matches;
    for (int level = 0; level < m_config.max_age; ++level) {
        if (unmatched_detections.empty()) break;
        std::vector<int> level_tracks;
        for (int idx : track_indices) {
            if (m_tracks[idx].time_since_update == 1 + level) level_tracks.push_back(idx);
        }
        if (level_tracks.empty()) continue;
        auto cost = gated_metric(detections, level_tracks, unmatched_detections);
        auto [matches_l, unused_tracks, unmatched_l] = min_cost_matching(
            cost, m_config.matching_threshold, level_tracks, unmatched_detections);
        (void)unused_tracks;
        matches.insert(matches.end(), matches_l.begin(), matches_l.end());
        unmatched_detections = std::move(unmatched_l);
    }

    std::set<int> matched_tracks;
    for (const auto &m : matches) matched_tracks.insert(m.first);
    std::vector<int> unmatched_tracks;
    for (int idx : track_indices)
        if (!matched_tracks.count(idx)) unmatched_tracks.push_back(idx);
    return {matches, unmatched_tracks, unmatched_detections};
}

std::tuple<std::vector<DeepSORTTracker::MatchPair>, std::vector<int>, std::vector<int>>
DeepSORTTracker::match(const std::vector<Detection> &detections) {
    std::vector<int> confirmed_tracks;
    std::vector<int> unconfirmed_tracks;
    for (int i = 0; i < static_cast<int>(m_tracks.size()); ++i) {
        if (is_confirmed(m_tracks[i])) confirmed_tracks.push_back(i);
        else unconfirmed_tracks.push_back(i);
    }
    std::vector<int> detection_indices(detections.size());
    std::iota(detection_indices.begin(), detection_indices.end(), 0);

    auto [matches_a, unmatched_tracks_a, unmatched_detections] =
        matching_cascade(detections, confirmed_tracks, detection_indices);

    std::vector<int> iou_track_candidates = unconfirmed_tracks;
    std::vector<int> kept_unmatched_tracks_a;
    for (int idx : unmatched_tracks_a) {
        if (m_tracks[idx].time_since_update == 1) iou_track_candidates.push_back(idx);
        else kept_unmatched_tracks_a.push_back(idx);
    }

    auto cost = iou_cost(detections, iou_track_candidates, unmatched_detections);
    auto [matches_b, unmatched_tracks_b, unmatched_detections_b] =
        min_cost_matching(cost, m_config.max_iou_distance, iou_track_candidates, unmatched_detections);

    std::vector<MatchPair> matches = matches_a;
    matches.insert(matches.end(), matches_b.begin(), matches_b.end());
    std::vector<int> unmatched_tracks = kept_unmatched_tracks_a;
    unmatched_tracks.insert(unmatched_tracks.end(), unmatched_tracks_b.begin(), unmatched_tracks_b.end());
    std::sort(unmatched_tracks.begin(), unmatched_tracks.end());
    unmatched_tracks.erase(std::unique(unmatched_tracks.begin(), unmatched_tracks.end()), unmatched_tracks.end());
    return {matches, unmatched_tracks, unmatched_detections_b};
}

void DeepSORTTracker::metric_partial_fit(const std::vector<std::vector<float>> &features,
                                         const std::vector<int>                &targets,
                                         const std::vector<int>                &active_targets) {
    for (size_t i = 0; i < features.size() && i < targets.size(); ++i) {
        auto &samples = m_samples[targets[i]];
        samples.push_back(features[i]);
        while (m_config.budget > 0 && static_cast<int>(samples.size()) > m_config.budget) {
            samples.pop_front();
        }
    }
    std::unordered_set<int> active(active_targets.begin(), active_targets.end());
    for (auto it = m_samples.begin(); it != m_samples.end();) {
        if (!active.count(it->first)) it = m_samples.erase(it);
        else ++it;
    }
}

DetectBoxArray DeepSORTTracker::update(const DetectBoxArray &detections_in) {
    predict();

    std::vector<Detection> detections;
    detections.reserve(detections_in.size());
    for (const auto &box : detections_in) {
        if (box.embedding.empty()) continue;
        float w = box.right - box.left;
        float h = box.bottom - box.top;
        if (w <= 0.f || h <= 0.f) continue;
        if (m_config.min_box_area > 0.f && w * h <= m_config.min_box_area) continue;
        detections.push_back(make_detection(box));
    }

    auto [matches, unmatched_tracks, unmatched_detections] = match(detections);
    for (const auto &match_pair : matches) {
        update_track(m_tracks[match_pair.first], detections[match_pair.second]);
    }
    for (int track_idx : unmatched_tracks) {
        mark_missed(m_tracks[track_idx]);
    }
    for (int detection_idx : unmatched_detections) {
        initiate_track(detections[detection_idx]);
    }
    m_tracks.erase(std::remove_if(m_tracks.begin(), m_tracks.end(), [this](const Track &track) {
        if (!is_deleted(track)) return false;
        m_samples.erase(track.track_id);
        return true;
    }), m_tracks.end());

    std::vector<std::vector<float>> features;
    std::vector<int> targets;
    std::vector<int> active_targets;
    for (auto &track : m_tracks) {
        if (!is_confirmed(track)) continue;
        active_targets.push_back(track.track_id);
        for (const auto &feature : track.features) {
            features.push_back(feature);
            targets.push_back(track.track_id);
        }
        track.features.clear();
    }
    metric_partial_fit(features, targets, active_targets);

    DetectBoxArray output;
    for (const auto &track : m_tracks) {
        if (!is_confirmed(track) || track.time_since_update > 1) continue;
        auto box = track_to_box(track);
        float w = box.right - box.left;
        float h = box.bottom - box.top;
        if (w <= 0.f || h <= 0.f) continue;
        if (m_config.vertical_ratio > 0.f && w / h > m_config.vertical_ratio) continue;
        output.emplace_back(std::move(box));
    }
    return output;
}

}  // namespace video_pipeline::tracking
