#include "graph/tracking/JDETracker.h"

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <limits>
#include <unordered_set>

namespace video_pipeline::tracking {
namespace {
constexpr float kChi2Inv95_4 = 9.487729f;
constexpr float kLargeCost = 1.0e6f;

int lap_ccrrt_dense(const int n, const std::vector<std::vector<float>> &cost,
                    std::vector<int> &free_rows, std::vector<int> &x,
                    std::vector<int> &y, std::vector<float> &v) {
    std::vector<char> unique(n, 1);
    for (int i = 0; i < n; ++i) {
        x[i] = -1;
        v[i] = kLargeCost;
        y[i] = 0;
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const float c = cost[i][j];
            if (c < v[j]) {
                v[j] = c;
                y[j] = i;
            }
        }
    }
    for (int j = n - 1; j >= 0; --j) {
        const int i = y[j];
        if (x[i] < 0) {
            x[i] = j;
        } else {
            unique[i] = 0;
            y[j] = -1;
        }
    }
    int n_free_rows = 0;
    for (int i = 0; i < n; ++i) {
        if (x[i] < 0) {
            free_rows[n_free_rows++] = i;
        } else if (unique[i]) {
            const int j = x[i];
            float min_value = kLargeCost;
            for (int j2 = 0; j2 < n; ++j2) {
                if (j2 == j) continue;
                const float c = cost[i][j2] - v[j2];
                if (c < min_value) min_value = c;
            }
            v[j] -= min_value;
        }
    }
    return n_free_rows;
}

int lap_carr_dense(const int n, const std::vector<std::vector<float>> &cost,
                   const int n_free_rows, std::vector<int> &free_rows,
                   std::vector<int> &x, std::vector<int> &y, std::vector<float> &v) {
    int current = 0;
    int new_free_rows = 0;
    int rr_cnt = 0;
    while (current < n_free_rows) {
        ++rr_cnt;
        const int free_i = free_rows[current++];
        int j1 = 0;
        float v1 = cost[free_i][0] - v[0];
        int j2 = -1;
        float v2 = kLargeCost;
        for (int j = 1; j < n; ++j) {
            const float c = cost[free_i][j] - v[j];
            if (c < v2) {
                if (c >= v1) {
                    v2 = c;
                    j2 = j;
                } else {
                    v2 = v1;
                    v1 = c;
                    j2 = j1;
                    j1 = j;
                }
            }
        }
        int i0 = y[j1];
        const float v1_new = v[j1] - (v2 - v1);
        const bool v1_lowers = v1_new < v[j1];
        if (rr_cnt < current * n) {
            if (v1_lowers) {
                v[j1] = v1_new;
            } else if (i0 >= 0 && j2 >= 0) {
                j1 = j2;
                i0 = y[j2];
            }
            if (i0 >= 0) {
                if (v1_lowers) free_rows[--current] = i0;
                else free_rows[new_free_rows++] = i0;
            }
        } else if (i0 >= 0) {
            free_rows[new_free_rows++] = i0;
        }
        x[free_i] = j1;
        y[j1] = free_i;
    }
    return new_free_rows;
}

int lap_find_dense(const int n, int lo, const std::vector<float> &d,
                   std::vector<int> &cols, const std::vector<int> &y) {
    int hi = lo + 1;
    float mind = d[cols[lo]];
    for (int k = hi; k < n; ++k) {
        int j = cols[k];
        if (d[j] <= mind) {
            if (d[j] < mind) {
                hi = lo;
                mind = d[j];
            }
            cols[k] = cols[hi];
            cols[hi++] = j;
        }
    }
    return hi;
}

int lap_scan_dense(const int n, const std::vector<std::vector<float>> &cost,
                   int &lo, int &hi, std::vector<float> &d, std::vector<int> &cols,
                   std::vector<int> &pred, const std::vector<int> &y,
                   const std::vector<float> &v) {
    while (lo != hi) {
        int j = cols[lo++];
        const int i = y[j];
        const float mind = d[j];
        const float h = cost[i][j] - v[j] - mind;
        for (int k = hi; k < n; ++k) {
            j = cols[k];
            const float cred_ij = cost[i][j] - v[j] - h;
            if (cred_ij < d[j]) {
                d[j] = cred_ij;
                pred[j] = i;
                if (cred_ij == mind) {
                    if (y[j] < 0) return j;
                    cols[k] = cols[hi];
                    cols[hi++] = j;
                }
            }
        }
    }
    return -1;
}

int lap_find_path_dense(const int n, const std::vector<std::vector<float>> &cost,
                        const int start_i, const std::vector<int> &y,
                        std::vector<float> &v, std::vector<int> &pred) {
    int lo = 0;
    int hi = 0;
    int final_j = -1;
    int n_ready = 0;
    std::vector<int> cols(n);
    std::vector<float> d(n);
    for (int i = 0; i < n; ++i) {
        cols[i] = i;
        pred[i] = start_i;
        d[i] = cost[start_i][i] - v[i];
    }
    while (final_j == -1) {
        if (lo == hi) {
            n_ready = lo;
            hi = lap_find_dense(n, lo, d, cols, y);
            for (int k = lo; k < hi; ++k) {
                const int j = cols[k];
                if (y[j] < 0) final_j = j;
            }
        }
        if (final_j == -1) final_j = lap_scan_dense(n, cost, lo, hi, d, cols, pred, y, v);
    }
    const float mind = d[cols[lo]];
    for (int k = 0; k < n_ready; ++k) {
        const int j = cols[k];
        v[j] += d[j] - mind;
    }
    return final_j;
}

int lap_ca_dense(const int n, const std::vector<std::vector<float>> &cost,
                 const int n_free_rows, std::vector<int> &free_rows,
                 std::vector<int> &x, std::vector<int> &y, std::vector<float> &v) {
    std::vector<int> pred(n);
    for (int idx = 0; idx < n_free_rows; ++idx) {
        const int free_i = free_rows[idx];
        int i = -1;
        int j = lap_find_path_dense(n, cost, free_i, y, v, pred);
        while (i != free_i) {
            i = pred[j];
            y[j] = i;
            std::swap(j, x[i]);
        }
    }
    return 0;
}

void lapjv_assign(const std::vector<std::vector<float>> &cost, int rows, int cols,
                  float cost_limit, std::vector<int> &x, std::vector<int> &y) {
    const int n = rows + cols;
    const float expand_value = cost_limit < kLargeCost ? cost_limit / 2.f : kLargeCost;
    std::vector<std::vector<float>> expanded(n, std::vector<float>(n, expand_value));
    for (int i = rows; i < n; ++i)
        for (int j = cols; j < n; ++j)
            expanded[i][j] = 0.f;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            expanded[i][j] = cost[i][j];

    std::vector<int> free_rows(n), x_c(n), y_c(n);
    std::vector<float> v(n);
    int ret = lap_ccrrt_dense(n, expanded, free_rows, x_c, y_c, v);
    int iter = 0;
    while (ret > 0 && iter < 2) {
        ret = lap_carr_dense(n, expanded, ret, free_rows, x_c, y_c, v);
        ++iter;
    }
    if (ret > 0) lap_ca_dense(n, expanded, ret, free_rows, x_c, y_c, v);

    x.assign(rows, -1);
    y.assign(cols, -1);
    for (int i = 0; i < rows; ++i) {
        x[i] = x_c[i];
        if (x[i] >= cols) x[i] = -1;
    }
    for (int i = 0; i < cols; ++i) {
        y[i] = y_c[i];
        if (y[i] >= rows) y[i] = -1;
    }
}
}

JDETracker::JDETracker(JDETrackerConfig config) : m_config(config) {}

void JDETracker::reset() {
    m_timestamp = 0;
    m_next_id = 1;
    m_tracked_trajectories.clear();
    m_lost_trajectories.clear();
    m_removed_trajectories.clear();
}

std::array<float, 4> JDETracker::box_to_ltrb(const DetectBox &box) {
    return {box.left, box.top, box.right, box.bottom};
}

std::array<float, 4> JDETracker::ltrb_to_xyah(const std::array<float, 4> &ltrb) {
    float h = ltrb[3] - ltrb[1];
    if (std::fabs(h) < 1e-6f) h = h < 0 ? -1e-6f : 1e-6f;
    return {(ltrb[0] + ltrb[2]) * 0.5f, (ltrb[1] + ltrb[3]) * 0.5f,
            (ltrb[2] - ltrb[0]) / h, h};
}

DetectBox JDETracker::ltrb_to_box(const Trajectory &track) {
    DetectBox box = track.box;
    auto ltrb = trajectory_ltrb(track);
    box.left = ltrb[0];
    box.top = ltrb[1];
    box.right = ltrb[2];
    box.bottom = ltrb[3];
    box.confidence = track.score;
    box.track_id = track.id;
    return box;
}

std::array<float, 4> JDETracker::trajectory_ltrb(const Trajectory &track) {
    if (track.state == State::New || track.mean[3] <= 0.f) return track.ltrb;
    float h = std::max(1e-6f, track.mean[3]);
    float w = std::max(1e-6f, track.mean[2] * h);
    float left = track.mean[0] - w * 0.5f;
    float top = track.mean[1] - h * 0.5f;
    return {left, top, left + w, top + h};
}

void JDETracker::normalize(std::vector<float> &feature) {
    double norm = 0.0;
    for (float v : feature) norm += static_cast<double>(v) * v;
    if (norm <= 0.0) return;
    float inv = static_cast<float>(1.0 / std::sqrt(norm));
    for (float &v : feature) v *= inv;
}

float JDETracker::embedding_cost(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.empty() || b.empty()) return 2.f;
    const size_t n = std::min(a.size(), b.size());
    double uv = 0.0, uu = 0.0, vv = 0.0;
    for (size_t i = 0; i < n; ++i) {
        uv += static_cast<double>(a[i]) * b[i];
        uu += static_cast<double>(a[i]) * a[i];
        vv += static_cast<double>(b[i]) * b[i];
    }
    if (uu <= 0.0 || vv <= 0.0) return 2.f;
    double dist = std::abs(1.0 - uv / std::sqrt(uu * vv));
    return static_cast<float>(std::max(0.0, std::min(2.0, dist)));
}

float JDETracker::iou_ltrb(const std::array<float, 4> &a, const std::array<float, 4> &b) {
    // PaddleDetection JDE matching treats box edges as inclusive pixels (+1 in width/height).
    float w = std::min(a[2], b[2]) - std::max(a[0], b[0]) + 1.f;
    float h = std::min(a[3], b[3]) - std::max(a[1], b[1]) + 1.f;
    if (w <= 0.f || h <= 0.f) return 0.f;
    float inter = w * h;
    float area_a = (a[2] - a[0] + 1.f) * (a[3] - a[1] + 1.f);
    float area_b = (b[2] - b[0] + 1.f) * (b[3] - b[1] + 1.f);
    float denom = area_a + area_b - inter;
    return denom > 0.f ? inter / denom : 0.f;
}

JDETracker::Trajectory JDETracker::make_candidate(const DetectBox &box) const {
    Trajectory track;
    track.box = box;
    track.ltrb = box_to_ltrb(box);
    track.xyah = ltrb_to_xyah(track.ltrb);
    track.score = box.confidence;
    track.current_embedding = box.embedding;
    update_embedding(track, track.current_embedding);
    return track;
}

void JDETracker::update_embedding(Trajectory &track, const std::vector<float> &embedding) const {
    if (embedding.empty()) return;
    track.current_embedding = embedding;
    normalize(track.current_embedding);
    if (track.smooth_embedding.empty()) {
        track.smooth_embedding = track.current_embedding;
    } else {
        const size_t n = std::min(track.smooth_embedding.size(), track.current_embedding.size());
        for (size_t i = 0; i < n; ++i) {
            track.smooth_embedding[i] = m_config.smooth_alpha * track.smooth_embedding[i] +
                                        (1.f - m_config.smooth_alpha) * track.current_embedding[i];
        }
        normalize(track.smooth_embedding);
    }
}

void JDETracker::activate(Trajectory &track, int timestamp) {
    track.id = m_next_id++;
    m_kalman.initiate(track.xyah, track.mean, track.covariance);
    track.length = 0;
    track.state = State::Tracked;
    if (timestamp == 1) track.is_activated = true;
    track.timestamp = timestamp;
    track.starttime = timestamp;
}

void JDETracker::predict(Trajectory &track) const {
    if (track.state != State::Tracked) track.mean[7] = 0.f;
    m_kalman.predict(track.mean, track.covariance);
}

void JDETracker::update_track(Trajectory &track, const Trajectory &candidate, int timestamp, bool update_embedding_flag) const {
    track.timestamp = timestamp;
    ++track.length;
    track.ltrb = candidate.ltrb;
    track.xyah = candidate.xyah;
    track.box = candidate.box;
    m_kalman.update(track.mean, track.covariance, candidate.xyah);
    track.state = State::Tracked;
    track.is_activated = true;
    track.score = candidate.score;
    if (update_embedding_flag) update_embedding(track, candidate.current_embedding);
}

void JDETracker::reactivate(Trajectory &track, const Trajectory &candidate, int timestamp, bool new_id) const {
    m_kalman.update(track.mean, track.covariance, candidate.xyah);
    update_embedding(track, candidate.current_embedding);
    track.length = 0;
    track.state = State::Tracked;
    track.is_activated = true;
    track.timestamp = timestamp;
    if (new_id) track.id = const_cast<JDETracker *>(this)->m_next_id++;
}

JDETracker::PtrPool JDETracker::ptr_pool(Pool &pool) {
    PtrPool ptrs;
    ptrs.reserve(pool.size());
    for (auto &track : pool) ptrs.push_back(&track);
    return ptrs;
}

JDETracker::PtrPool JDETracker::add_ptr_pool(const PtrPool &a, Pool &b) {
    PtrPool sum = a;
    std::unordered_set<int> ids;
    for (auto *t : a) ids.insert(t->id);
    for (auto &t : b) {
        if (!ids.count(t.id)) {
            sum.push_back(&t);
            ids.insert(t.id);
        }
    }
    return sum;
}

JDETracker::Pool JDETracker::add_pool_ptr(const Pool &a, const PtrPool &b) const {
    Pool sum = a;
    std::unordered_set<int> ids;
    for (const auto &t : a) ids.insert(t.id);
    for (auto *t : b) {
        if (!m_config.use_byte && t->smooth_embedding.empty()) continue;
        if (!ids.count(t->id)) {
            sum.push_back(*t);
            ids.insert(t->id);
        }
    }
    return sum;
}

JDETracker::Pool JDETracker::add_pool_pool(const Pool &a, const Pool &b) const {
    Pool sum = a;
    std::unordered_set<int> ids;
    for (const auto &t : a) ids.insert(t.id);
    for (const auto &t : b) {
        if (!m_config.use_byte && t.smooth_embedding.empty()) continue;
        if (!ids.count(t.id)) {
            sum.push_back(t);
            ids.insert(t.id);
        }
    }
    return sum;
}

JDETracker::Pool JDETracker::sub_pool(const Pool &a, const Pool &b) {
    std::unordered_set<int> ids;
    for (const auto &t : b) ids.insert(t.id);
    Pool out;
    out.reserve(a.size());
    for (const auto &t : a) if (!ids.count(t.id)) out.push_back(t);
    return out;
}

std::vector<std::vector<float>> JDETracker::embedding_distance(const PtrPool &a, const Pool &b) {
    std::vector<std::vector<float>> dists(a.size(), std::vector<float>(b.size(), 0.f));
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < b.size(); ++j) {
            dists[i][j] = embedding_cost(a[i]->smooth_embedding, b[j].smooth_embedding);
        }
    }
    return dists;
}

std::vector<std::vector<float>> JDETracker::mahalanobis_distance(const PtrPool &a, const Pool &b) const {
    std::vector<std::vector<float>> dists(a.size(), std::vector<float>(b.size(), 0.f));
    std::vector<KalmanFilter::Vec4> measurements;
    measurements.reserve(b.size());
    for (const auto &candidate : b) measurements.push_back(candidate.xyah);
    for (size_t i = 0; i < a.size(); ++i) {
        auto row = m_kalman.gating_distance(a[i]->mean, a[i]->covariance, measurements, false);
        for (size_t j = 0; j < row.size(); ++j) dists[i][j] = row[j];
    }
    return dists;
}

std::vector<std::vector<float>> JDETracker::motion_distance(const PtrPool &a, const Pool &b) const {
    std::vector<std::vector<float>> fdists(a.size(), std::vector<float>(b.size(), 0.f));
    if (a.empty() || b.empty()) return fdists;
    auto edists = embedding_distance(a, b);
    auto mdists = mahalanobis_distance(a, b);
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < b.size(); ++j) {
            fdists[i][j] = m_config.lambda * edists[i][j] + (1.f - m_config.lambda) * mdists[i][j];
            if (mdists[i][j] > kChi2Inv95_4) fdists[i][j] = FLT_MAX;
        }
    }
    return fdists;
}

std::vector<std::vector<float>> JDETracker::iou_distance(const PtrPool &a, const PtrPool &b) {
    std::vector<std::vector<float>> dists(a.size(), std::vector<float>(b.size(), 0.f));
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t j = 0; j < b.size(); ++j)
            dists[i][j] = 1.f - iou_ltrb(trajectory_ltrb(*a[i]), trajectory_ltrb(*b[j]));
    return dists;
}

std::vector<std::vector<float>> JDETracker::iou_distance(const PtrPool &a, const Pool &b) {
    std::vector<std::vector<float>> dists(a.size(), std::vector<float>(b.size(), 0.f));
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t j = 0; j < b.size(); ++j)
            dists[i][j] = 1.f - iou_ltrb(trajectory_ltrb(*a[i]), trajectory_ltrb(b[j]));
    return dists;
}

std::vector<std::vector<float>> JDETracker::iou_distance(const Pool &a, const Pool &b) {
    std::vector<std::vector<float>> dists(a.size(), std::vector<float>(b.size(), 0.f));
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t j = 0; j < b.size(); ++j)
            dists[i][j] = 1.f - iou_ltrb(trajectory_ltrb(a[i]), trajectory_ltrb(b[j]));
    return dists;
}

void JDETracker::linear_assignment(const std::vector<std::vector<float>> &cost,
                                           int rows,
                                           int cols,
                                           float cost_limit,
                                           Match &matches,
                                           std::vector<int> &mismatch_row,
                                           std::vector<int> &mismatch_col) {
    matches.clear();
    mismatch_row.clear();
    mismatch_col.clear();
    if (rows == 0 || cols == 0) {
        for (int i = 0; i < rows; ++i) mismatch_row.push_back(i);
        for (int i = 0; i < cols; ++i) mismatch_col.push_back(i);
        return;
    }

    std::vector<int> x;
    std::vector<int> y;
    lapjv_assign(cost, rows, cols, cost_limit, x, y);
    for (int i = 0; i < rows; ++i) {
        if (x[i] >= 0) matches.insert({i, x[i]});
        else mismatch_row.push_back(i);
    }
    for (int i = 0; i < cols; ++i) {
        if (y[i] < 0) mismatch_col.push_back(i);
    }
}

void JDETracker::remove_duplicate_trajectory(Pool &a, Pool &b) const {
    if (a.empty() || b.empty()) return;
    auto dist = iou_distance(a, b);
    std::vector<int> da, db;
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < b.size(); ++j) {
            if (dist[i][j] < m_config.duplicate_iou_thresh) {
                int ta = a[i].timestamp - a[i].starttime;
                int tb = b[j].timestamp - b[j].starttime;
                if (ta > tb) db.push_back(static_cast<int>(j));
                else da.push_back(static_cast<int>(i));
            }
        }
    }
    std::sort(da.begin(), da.end()); da.erase(std::unique(da.begin(), da.end()), da.end());
    std::sort(db.begin(), db.end()); db.erase(std::unique(db.begin(), db.end()), db.end());
    Pool na, nb;
    for (size_t i = 0; i < a.size(); ++i)
        if (!std::binary_search(da.begin(), da.end(), static_cast<int>(i))) na.push_back(a[i]);
    for (size_t i = 0; i < b.size(); ++i)
        if (!std::binary_search(db.begin(), db.end(), static_cast<int>(i))) nb.push_back(b[i]);
    a = std::move(na);
    b = std::move(nb);
}

DetectBoxArray JDETracker::update(const DetectBoxArray &detections_in) {
    if (m_config.use_byte) return update_byte(detections_in);
    return update_jde(detections_in);
}

DetectBoxArray JDETracker::collect_output_tracks() const {
    DetectBoxArray out;
    for (const auto &track : m_tracked_trajectories) {
        if (!track.is_activated) continue;
        DetectBox box = ltrb_to_box(track);
        float w = box.right - box.left;
        float h = box.bottom - box.top;
        if (w <= 0.f || h <= 0.f) continue;
        if (m_config.min_box_area > 0.f && w * h <= m_config.min_box_area) continue;
        if (m_config.vertical_ratio > 0.f && w / h > m_config.vertical_ratio) continue;
        out.push_back(std::move(box));
    }
    return out;
}

DetectBoxArray JDETracker::update_jde(const DetectBoxArray &detections_in) {
    ++m_timestamp;
    Pool candidates;
    candidates.reserve(detections_in.size());
    for (const auto &box : detections_in) candidates.push_back(make_candidate(box));

    PtrPool tracked_trajectories;
    PtrPool unconfirmed_trajectories;
    for (auto &track : m_tracked_trajectories) {
        if (track.is_activated) tracked_trajectories.push_back(&track);
        else unconfirmed_trajectories.push_back(&track);
    }

    PtrPool trajectory_pool = add_ptr_pool(tracked_trajectories, m_lost_trajectories);
    for (auto *track : trajectory_pool) predict(*track);

    Match matches;
    std::vector<int> mismatch_row;
    std::vector<int> mismatch_col;

    auto cost = motion_distance(trajectory_pool, candidates);
    linear_assignment(cost, static_cast<int>(trajectory_pool.size()), static_cast<int>(candidates.size()),
                      m_config.first_match_thresh, matches, mismatch_row, mismatch_col);

    PtrPool activated_trajectories;
    PtrPool retrieved_trajectories;
    for (const auto &kv : matches) {
        Trajectory *pt = trajectory_pool[kv.first];
        Trajectory &ct = candidates[kv.second];
        if (pt->state == State::Tracked) {
            update_track(*pt, ct, m_timestamp);
            activated_trajectories.push_back(pt);
        } else {
            reactivate(*pt, ct, m_timestamp);
            retrieved_trajectories.push_back(pt);
        }
    }

    PtrPool next_candidates;
    next_candidates.reserve(mismatch_col.size());
    for (int idx : mismatch_col) next_candidates.push_back(&candidates[idx]);

    PtrPool next_trajectory_pool;
    for (int idx : mismatch_row) {
        Trajectory *pt = trajectory_pool[idx];
        if (pt->state == State::Tracked) next_trajectory_pool.push_back(pt);
    }

    cost = iou_distance(next_trajectory_pool, next_candidates);
    linear_assignment(cost, static_cast<int>(next_trajectory_pool.size()), static_cast<int>(next_candidates.size()),
                      m_config.second_match_thresh, matches, mismatch_row, mismatch_col);

    for (const auto &kv : matches) {
        Trajectory *pt = next_trajectory_pool[kv.first];
        Trajectory *ct = next_candidates[kv.second];
        if (pt->state == State::Tracked) {
            update_track(*pt, *ct, m_timestamp);
            activated_trajectories.push_back(pt);
        } else {
            reactivate(*pt, *ct, m_timestamp);
            retrieved_trajectories.push_back(pt);
        }
    }

    PtrPool lost_trajectories;
    for (int idx : mismatch_row) {
        Trajectory *pt = next_trajectory_pool[idx];
        if (pt->state != State::Lost) {
            pt->state = State::Lost;
            lost_trajectories.push_back(pt);
        }
    }

    PtrPool nnext_candidates;
    nnext_candidates.reserve(mismatch_col.size());
    for (int idx : mismatch_col) nnext_candidates.push_back(next_candidates[idx]);

    cost = iou_distance(unconfirmed_trajectories, nnext_candidates);
    linear_assignment(cost, static_cast<int>(unconfirmed_trajectories.size()), static_cast<int>(nnext_candidates.size()),
                      m_config.unconfirmed_match_thresh, matches, mismatch_row, mismatch_col);

    for (const auto &kv : matches) {
        update_track(*unconfirmed_trajectories[kv.first], *nnext_candidates[kv.second], m_timestamp);
        activated_trajectories.push_back(unconfirmed_trajectories[kv.first]);
    }

    PtrPool removed_trajectories;
    for (int idx : mismatch_row) {
        unconfirmed_trajectories[idx]->state = State::Removed;
        removed_trajectories.push_back(unconfirmed_trajectories[idx]);
    }

    for (int idx : mismatch_col) {
        Trajectory *candidate = nnext_candidates[idx];
        if (candidate->score < m_config.det_thresh) continue;
        activate(*candidate, m_timestamp);
        activated_trajectories.push_back(candidate);
    }

    for (auto &track : m_lost_trajectories) {
        if (m_timestamp - track.timestamp > m_config.max_lost_frames) {
            track.state = State::Removed;
            removed_trajectories.push_back(&track);
        }
    }

    Pool lost_copies;
    lost_copies.reserve(lost_trajectories.size());
    for (auto *track : lost_trajectories) lost_copies.push_back(*track);
    Pool removed_copies;
    removed_copies.reserve(removed_trajectories.size());
    for (auto *track : removed_trajectories) removed_copies.push_back(*track);

    Pool kept_tracked;
    for (const auto &track : m_tracked_trajectories) {
        if (track.state == State::Tracked) kept_tracked.push_back(track);
    }
    m_tracked_trajectories = add_pool_ptr(kept_tracked, activated_trajectories);
    m_tracked_trajectories = add_pool_ptr(m_tracked_trajectories, retrieved_trajectories);

    m_lost_trajectories = sub_pool(m_lost_trajectories, m_tracked_trajectories);
    m_lost_trajectories = add_pool_pool(m_lost_trajectories, lost_copies);
    m_lost_trajectories = sub_pool(m_lost_trajectories, m_removed_trajectories);
    m_removed_trajectories = add_pool_pool(m_removed_trajectories, removed_copies);
    remove_duplicate_trajectory(m_tracked_trajectories, m_lost_trajectories);

    return collect_output_tracks();
}


DetectBoxArray JDETracker::update_byte(const DetectBoxArray &detections_in) {
    ++m_timestamp;
    Pool high_candidates;
    Pool low_candidates;
    high_candidates.reserve(detections_in.size());
    low_candidates.reserve(detections_in.size());
    for (const auto &box : detections_in) {
        Trajectory candidate = make_candidate(box);
        if (candidate.score > m_config.conf_thres) high_candidates.push_back(std::move(candidate));
        else if (candidate.score > m_config.low_conf_thres) low_candidates.push_back(std::move(candidate));
    }

    PtrPool tracked_trajectories;
    PtrPool unconfirmed_trajectories;
    for (auto &track : m_tracked_trajectories) {
        if (track.is_activated) tracked_trajectories.push_back(&track);
        else unconfirmed_trajectories.push_back(&track);
    }

    PtrPool trajectory_pool = add_ptr_pool(tracked_trajectories, m_lost_trajectories);
    for (auto *track : trajectory_pool) predict(*track);

    Match first_matches;
    std::vector<int> first_mismatch_row;
    std::vector<int> first_mismatch_col;
    auto cost = iou_distance(trajectory_pool, high_candidates);
    linear_assignment(cost, static_cast<int>(trajectory_pool.size()), static_cast<int>(high_candidates.size()),
                      m_config.match_thres, first_matches, first_mismatch_row, first_mismatch_col);

    PtrPool activated_trajectories;
    PtrPool retrieved_trajectories;
    for (const auto &kv : first_matches) {
        Trajectory *track = trajectory_pool[kv.first];
        Trajectory &det = high_candidates[kv.second];
        if (track->state == State::Tracked) {
            update_track(*track, det, m_timestamp, false);
            activated_trajectories.push_back(track);
        } else {
            reactivate(*track, det, m_timestamp, false);
            retrieved_trajectories.push_back(track);
        }
    }

    PtrPool tracked_unmatched;
    tracked_unmatched.reserve(first_mismatch_row.size());
    for (int idx : first_mismatch_row) {
        Trajectory *track = trajectory_pool[idx];
        if (track->state == State::Tracked) tracked_unmatched.push_back(track);
    }

    Match second_matches;
    std::vector<int> second_mismatch_row;
    std::vector<int> second_mismatch_col;
    cost = iou_distance(tracked_unmatched, low_candidates);
    // Match PaddleDetection ByteTrack: low-score second association uses cost threshold 0.4.
    linear_assignment(cost, static_cast<int>(tracked_unmatched.size()), static_cast<int>(low_candidates.size()),
                      0.4f, second_matches, second_mismatch_row, second_mismatch_col);

    for (const auto &kv : second_matches) {
        Trajectory *track = tracked_unmatched[kv.first];
        Trajectory &det = low_candidates[kv.second];
        update_track(*track, det, m_timestamp, false);
        activated_trajectories.push_back(track);
    }

    PtrPool lost_trajectories;
    for (int idx : second_mismatch_row) {
        Trajectory *track = tracked_unmatched[idx];
        if (track->state != State::Lost) {
            track->state = State::Lost;
            lost_trajectories.push_back(track);
        }
    }

    PtrPool remaining_high;
    remaining_high.reserve(first_mismatch_col.size());
    for (int idx : first_mismatch_col) remaining_high.push_back(&high_candidates[idx]);

    Match unconfirmed_matches;
    std::vector<int> unconfirmed_mismatch_row;
    std::vector<int> unconfirmed_mismatch_col;
    cost = iou_distance(unconfirmed_trajectories, remaining_high);
    linear_assignment(cost, static_cast<int>(unconfirmed_trajectories.size()), static_cast<int>(remaining_high.size()),
                      m_config.unconfirmed_match_thresh, unconfirmed_matches,
                      unconfirmed_mismatch_row, unconfirmed_mismatch_col);

    for (const auto &kv : unconfirmed_matches) {
        update_track(*unconfirmed_trajectories[kv.first], *remaining_high[kv.second], m_timestamp, false);
        activated_trajectories.push_back(unconfirmed_trajectories[kv.first]);
    }

    PtrPool removed_trajectories;
    for (int idx : unconfirmed_mismatch_row) {
        unconfirmed_trajectories[idx]->state = State::Removed;
        removed_trajectories.push_back(unconfirmed_trajectories[idx]);
    }

    for (int idx : unconfirmed_mismatch_col) {
        Trajectory *candidate = remaining_high[idx];
        if (candidate->score < m_config.det_thresh) continue;
        activate(*candidate, m_timestamp);
        activated_trajectories.push_back(candidate);
    }

    for (auto &track : m_lost_trajectories) {
        if (m_timestamp - track.timestamp > m_config.max_lost_frames) {
            track.state = State::Removed;
            removed_trajectories.push_back(&track);
        }
    }

    Pool lost_copies;
    lost_copies.reserve(lost_trajectories.size());
    for (auto *track : lost_trajectories) lost_copies.push_back(*track);
    Pool removed_copies;
    removed_copies.reserve(removed_trajectories.size());
    for (auto *track : removed_trajectories) removed_copies.push_back(*track);

    Pool kept_tracked;
    for (const auto &track : m_tracked_trajectories) {
        if (track.state == State::Tracked) kept_tracked.push_back(track);
    }
    m_tracked_trajectories = add_pool_ptr(kept_tracked, activated_trajectories);
    m_tracked_trajectories = add_pool_ptr(m_tracked_trajectories, retrieved_trajectories);
    m_lost_trajectories = sub_pool(m_lost_trajectories, m_tracked_trajectories);
    m_lost_trajectories = add_pool_pool(m_lost_trajectories, lost_copies);
    m_lost_trajectories = sub_pool(m_lost_trajectories, m_removed_trajectories);
    m_removed_trajectories = add_pool_pool(m_removed_trajectories, removed_copies);
    remove_duplicate_trajectory(m_tracked_trajectories, m_lost_trajectories);

    return collect_output_tracks();
}

}  // namespace video_pipeline::tracking
