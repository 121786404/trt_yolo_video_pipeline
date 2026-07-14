#include "graph/tracking/OCSORTTracker.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>

namespace video_pipeline::tracking {
namespace {

constexpr double kEps = 1e-6;

using Vec4 = std::array<double, 4>;
using Vec7 = std::array<double, 7>;
using Mat7 = std::array<std::array<double, 7>, 7>;

Mat7 identity7() {
    Mat7 out{};
    for (int i = 0; i < 7; ++i) out[i][i] = 1.0;
    return out;
}

std::array<std::array<double, 4>, 4> invert4(std::array<std::array<double, 4>, 4> a) {
    std::array<std::array<double, 4>, 4> inv{};
    for (int i = 0; i < 4; ++i) inv[i][i] = 1.0;

    for (int col = 0; col < 4; ++col) {
        int pivot = col;
        for (int row = col + 1; row < 4; ++row) {
            if (std::fabs(a[row][col]) > std::fabs(a[pivot][col])) pivot = row;
        }
        if (pivot != col) {
            std::swap(a[pivot], a[col]);
            std::swap(inv[pivot], inv[col]);
        }
        double diag = a[col][col];
        if (std::fabs(diag) < 1e-12) diag = diag < 0.0 ? -1e-12 : 1e-12;
        const double scale = 1.0 / diag;
        for (int j = 0; j < 4; ++j) {
            a[col][j] *= scale;
            inv[col][j] *= scale;
        }
        for (int row = 0; row < 4; ++row) {
            if (row == col) continue;
            const double factor = a[row][col];
            for (int j = 0; j < 4; ++j) {
                a[row][j] -= factor * a[col][j];
                inv[row][j] -= factor * inv[col][j];
            }
        }
    }
    return inv;
}

void predict_kalman(Vec7 &x, Mat7 &p, const Mat7 &q) {
    Mat7 f{};
    for (int i = 0; i < 7; ++i) f[i][i] = 1.0;
    f[0][4] = 1.0;
    f[1][5] = 1.0;
    f[2][6] = 1.0;

    Vec7 nx{};
    for (int i = 0; i < 7; ++i)
        for (int k = 0; k < 7; ++k) nx[i] += f[i][k] * x[k];

    Mat7 fp{};
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 7; ++j)
            for (int k = 0; k < 7; ++k) fp[i][j] += f[i][k] * p[k][j];

    Mat7 np{};
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 7; ++j) {
            for (int k = 0; k < 7; ++k) np[i][j] += fp[i][k] * f[j][k];
            np[i][j] += q[i][j];
        }

    x = nx;
    p = np;
}

void update_kalman(Vec7 &x, Mat7 &p, const Vec4 &z) {
    std::array<double, 4> y{};
    for (int i = 0; i < 4; ++i) y[i] = z[i] - x[i];

    std::array<std::array<double, 4>, 4> s{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            s[i][j] = p[i][j];
            if (i == j) s[i][j] += i >= 2 ? 10.0 : 1.0;
        }

    auto s_inv = invert4(s);

    std::array<std::array<double, 4>, 7> k_gain{};
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 4; ++j)
            for (int m = 0; m < 4; ++m) k_gain[i][j] += p[i][m] * s_inv[m][j];

    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 4; ++j) x[i] += k_gain[i][j] * y[j];

    Mat7 ikh = identity7();
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 4; ++j) ikh[i][j] -= k_gain[i][j];

    Mat7 ikh_p{};
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 7; ++j)
            for (int m = 0; m < 7; ++m) ikh_p[i][j] += ikh[i][m] * p[m][j];

    Mat7 np{};
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 7; ++j)
            for (int m = 0; m < 7; ++m) np[i][j] += ikh_p[i][m] * ikh[j][m];

    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 7; ++j) {
            for (int m = 0; m < 4; ++m) {
                const double r = m >= 2 ? 10.0 : 1.0;
                np[i][j] += k_gain[i][m] * r * k_gain[j][m];
            }
        }
    p = np;
}

bool observation_valid(const std::array<double, 5> &obs) {
    return std::accumulate(obs.begin(), obs.end(), 0.0) >= 0.0;
}

}  // namespace

OCSORTTracker::OCSORTTracker(OCSORTTrackerConfig config) : m_config(config) {}

void OCSORTTracker::reset() {
    m_frame_count = 0;
    m_next_id = 1;
    m_tracks.clear();
}

OCSORTTracker::LtrbScore OCSORTTracker::box_to_ltrb_score(const DetectBox &box) {
    return {box.left, box.top, box.right, box.bottom, box.confidence};
}

std::array<double, 4> OCSORTTracker::convert_ltrb_to_z(const LtrbScore &box) {
    const double w = box[2] - box[0];
    const double h = box[3] - box[1];
    const double x = box[0] + w * 0.5;
    const double y = box[1] + h * 0.5;
    const double s = w * h;
    const double r = w / (h + kEps);
    return {x, y, s, r};
}

OCSORTTracker::Ltrb OCSORTTracker::convert_x_to_ltrb(const Track &track) {
    double w = std::sqrt(std::max(0.0, track.x[2] * track.x[3]));
    if (w < kEps) w = kEps;
    const double h = track.x[2] / w;
    return {track.x[0] - w * 0.5, track.x[1] - h * 0.5,
            track.x[0] + w * 0.5, track.x[1] + h * 0.5};
}

DetectBox OCSORTTracker::ltrb_to_box(const Track &track) {
    const bool use_observation = observation_valid(track.last_observation);
    const Ltrb ltrb = use_observation ? Ltrb{track.last_observation[0], track.last_observation[1],
                                             track.last_observation[2], track.last_observation[3]}
                                      : convert_x_to_ltrb(track);
    DetectBox box = track.box;
    box.left = static_cast<float>(ltrb[0]);
    box.top = static_cast<float>(ltrb[1]);
    box.right = static_cast<float>(ltrb[2]);
    box.bottom = static_cast<float>(ltrb[3]);
    box.confidence = static_cast<float>(use_observation ? track.last_observation[4] : track.score);
    box.track_id = track.id;
    return box;
}

double OCSORTTracker::iou_ltrb(const LtrbScore &a, const LtrbScore &b) {
    const double w = std::max(0.0, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    const double h = std::max(0.0, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    const double inter = w * h;
    const double area_a = (a[2] - a[0]) * (a[3] - a[1]);
    const double area_b = (b[2] - b[0]) * (b[3] - b[1]);
    const double denom = area_a + area_b - inter;
    return denom > 0.0 ? inter / denom : 0.0;
}

OCSORTTracker::Matrix OCSORTTracker::iou_matrix(const std::vector<LtrbScore> &dets,
                                                const std::vector<LtrbScore> &tracks) {
    Matrix out(dets.size(), std::vector<double>(tracks.size(), 0.0));
    for (size_t i = 0; i < dets.size(); ++i)
        for (size_t j = 0; j < tracks.size(); ++j) out[i][j] = iou_ltrb(dets[i], tracks[j]);
    return out;
}

std::vector<std::pair<int, int>> OCSORTTracker::linear_assignment(const Matrix &cost) {
    const int rows = static_cast<int>(cost.size());
    const int cols = rows > 0 ? static_cast<int>(cost[0].size()) : 0;
    if (rows == 0 || cols == 0) return {};

    const bool transposed = rows > cols;
    const int n_rows = transposed ? cols : rows;
    const int n_cols = transposed ? rows : cols;

    std::vector<double> u(n_rows + 1, 0.0), v(n_cols + 1, 0.0);
    std::vector<int> p(n_cols + 1, 0), way(n_cols + 1, 0);
    for (int i = 1; i <= n_rows; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(n_cols + 1, std::numeric_limits<double>::infinity());
        std::vector<char> used(n_cols + 1, 0);
        do {
            used[j0] = 1;
            const int i0 = p[j0];
            double delta = std::numeric_limits<double>::infinity();
            int j1 = 0;
            for (int j = 1; j <= n_cols; ++j) {
                if (used[j]) continue;
                const double c = transposed ? cost[j - 1][i0 - 1] : cost[i0 - 1][j - 1];
                const double cur = c - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (int j = 0; j <= n_cols; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<std::pair<int, int>> matches;
    for (int j = 1; j <= n_cols; ++j) {
        if (p[j] == 0) continue;
        const int r = p[j] - 1;
        const int c = j - 1;
        if (transposed) matches.emplace_back(c, r);
        else matches.emplace_back(r, c);
    }
    return matches;
}

std::vector<std::pair<int, int>> OCSORTTracker::associate_only_iou(const Matrix &iou,
                                                                   float threshold,
                                                                   std::vector<int> &unmatched_dets,
                                                                   std::vector<int> &unmatched_tracks) {
    const int dets = static_cast<int>(iou.size());
    const int tracks = dets > 0 ? static_cast<int>(iou[0].size()) : 0;
    unmatched_dets.clear();
    unmatched_tracks.clear();
    if (tracks == 0) {
        for (int i = 0; i < dets; ++i) unmatched_dets.push_back(i);
        return {};
    }

    std::vector<int> row_count(dets, 0), col_count(tracks, 0);
    for (int i = 0; i < dets; ++i)
        for (int j = 0; j < tracks; ++j)
            if (iou[i][j] > threshold) {
                ++row_count[i];
                ++col_count[j];
            }

    std::vector<std::pair<int, int>> matched_indices;
    const bool one_to_one = dets > 0 && tracks > 0 &&
                            *std::max_element(row_count.begin(), row_count.end()) == 1 &&
                            *std::max_element(col_count.begin(), col_count.end()) == 1;
    if (one_to_one) {
        for (int i = 0; i < dets; ++i)
            for (int j = 0; j < tracks; ++j)
                if (iou[i][j] > threshold) matched_indices.emplace_back(i, j);
    } else {
        Matrix cost(dets, std::vector<double>(tracks, 0.0));
        for (int i = 0; i < dets; ++i)
            for (int j = 0; j < tracks; ++j) cost[i][j] = -iou[i][j];
        matched_indices = linear_assignment(cost);
    }

    std::vector<char> det_matched(dets, 0), track_matched(tracks, 0);
    std::vector<std::pair<int, int>> matches;
    for (const auto &m : matched_indices) {
        if (m.first < 0 || m.first >= dets || m.second < 0 || m.second >= tracks) continue;
        if (iou[m.first][m.second] < threshold) continue;
        det_matched[m.first] = 1;
        track_matched[m.second] = 1;
        matches.push_back(m);
    }
    for (int i = 0; i < dets; ++i)
        if (!det_matched[i]) unmatched_dets.push_back(i);
    for (int j = 0; j < tracks; ++j)
        if (!track_matched[j]) unmatched_tracks.push_back(j);
    return matches;
}

void OCSORTTracker::initiate(const DetectBox &box) {
    Track track;
    track.box = box;
    track.score = box.confidence;
    track.id = m_next_id++;
    track.p = identity7();
    track.q = identity7();
    for (int i = 4; i < 7; ++i) track.p[i][i] *= 1000.0;
    for (int i = 0; i < 7; ++i) track.p[i][i] *= 10.0;
    track.q[6][6] *= 0.01;
    for (int i = 4; i < 7; ++i) track.q[i][i] *= 0.01;
    const auto z = convert_ltrb_to_z(box_to_ltrb_score(box));
    for (int i = 0; i < 4; ++i) track.x[i] = z[i];
    m_tracks.push_back(track);
}

void OCSORTTracker::update_track(Track &track, const DetectBox *box) {
    if (!box) return;
    track.box = *box;
    track.last_observation = box_to_ltrb_score(*box);
    track.time_since_update = 0;
    ++track.hits;
    ++track.hit_streak;
    update_kalman(track.x, track.p, convert_ltrb_to_z(track.last_observation));
}

OCSORTTracker::LtrbScore OCSORTTracker::predict(Track &track) {
    if (track.x[6] + track.x[2] <= 0.0) track.x[6] = 0.0;
    predict_kalman(track.x, track.p, track.q);
    ++track.age;
    if (track.time_since_update > 0) track.hit_streak = 0;
    ++track.time_since_update;
    const auto ltrb = convert_x_to_ltrb(track);
    return {ltrb[0], ltrb[1], ltrb[2], ltrb[3], 0.0};
}

DetectBoxArray OCSORTTracker::update(const DetectBoxArray &detections) {
    ++m_frame_count;

    std::vector<DetectBox> high;
    std::vector<DetectBox> low;
    for (const auto &box : detections) {
        if (box.confidence > m_config.det_thresh) high.push_back(box);
        else if (m_config.use_byte && box.confidence > 0.1f) low.push_back(box);
    }

    std::vector<LtrbScore> predicted;
    std::vector<LtrbScore> last_boxes;
    predicted.reserve(m_tracks.size());
    last_boxes.reserve(m_tracks.size());
    for (auto &track : m_tracks) {
        predicted.push_back(predict(track));
        last_boxes.push_back(track.last_observation);
    }

    std::vector<LtrbScore> high_ltrb;
    high_ltrb.reserve(high.size());
    for (const auto &box : high) high_ltrb.push_back(box_to_ltrb_score(box));

    std::vector<int> unmatched_dets;
    std::vector<int> unmatched_tracks;
    auto matches = associate_only_iou(iou_matrix(high_ltrb, predicted),
                                      m_config.iou_threshold,
                                      unmatched_dets,
                                      unmatched_tracks);
    for (const auto &m : matches) update_track(m_tracks[m.second], &high[m.first]);

    if (m_config.use_byte && !low.empty() && !unmatched_tracks.empty()) {
        std::vector<LtrbScore> low_ltrb;
        low_ltrb.reserve(low.size());
        for (const auto &box : low) low_ltrb.push_back(box_to_ltrb_score(box));

        std::vector<LtrbScore> unmatched_predicted;
        unmatched_predicted.reserve(unmatched_tracks.size());
        for (int idx : unmatched_tracks) unmatched_predicted.push_back(predicted[idx]);

        auto iou_low = iou_matrix(low_ltrb, unmatched_predicted);
        double max_iou = 0.0;
        for (const auto &row : iou_low)
            for (double v : row) max_iou = std::max(max_iou, v);

        if (max_iou > m_config.iou_threshold) {
            auto byte_matches = linear_assignment([&]() {
                Matrix cost(iou_low.size(), std::vector<double>(unmatched_predicted.size(), 0.0));
                for (size_t i = 0; i < iou_low.size(); ++i)
                    for (size_t j = 0; j < iou_low[i].size(); ++j) cost[i][j] = -iou_low[i][j];
                return cost;
            }());
            std::set<int> recovered_tracks;
            for (const auto &m : byte_matches) {
                if (iou_low[m.first][m.second] < m_config.iou_threshold) continue;
                const int track_index = unmatched_tracks[m.second];
                update_track(m_tracks[track_index], &low[m.first]);
                recovered_tracks.insert(track_index);
            }
            std::vector<int> kept;
            for (int idx : unmatched_tracks)
                if (!recovered_tracks.count(idx)) kept.push_back(idx);
            unmatched_tracks = std::move(kept);
        }
    }

    if (!unmatched_dets.empty() && !unmatched_tracks.empty()) {
        std::vector<LtrbScore> left_dets;
        std::vector<LtrbScore> left_tracks;
        left_dets.reserve(unmatched_dets.size());
        left_tracks.reserve(unmatched_tracks.size());
        for (int idx : unmatched_dets) left_dets.push_back(high_ltrb[idx]);
        for (int idx : unmatched_tracks) left_tracks.push_back(last_boxes[idx]);

        auto iou_left = iou_matrix(left_dets, left_tracks);
        double max_iou = 0.0;
        for (const auto &row : iou_left)
            for (double v : row) max_iou = std::max(max_iou, v);

        if (max_iou > m_config.iou_threshold) {
            auto rematches = linear_assignment([&]() {
                Matrix cost(iou_left.size(), std::vector<double>(left_tracks.size(), 0.0));
                for (size_t i = 0; i < iou_left.size(); ++i)
                    for (size_t j = 0; j < iou_left[i].size(); ++j) cost[i][j] = -iou_left[i][j];
                return cost;
            }());
            std::set<int> recovered_dets;
            std::set<int> recovered_tracks;
            for (const auto &m : rematches) {
                if (iou_left[m.first][m.second] < m_config.iou_threshold) continue;
                const int det_index = unmatched_dets[m.first];
                const int track_index = unmatched_tracks[m.second];
                update_track(m_tracks[track_index], &high[det_index]);
                recovered_dets.insert(det_index);
                recovered_tracks.insert(track_index);
            }
            std::vector<int> kept_dets;
            for (int idx : unmatched_dets)
                if (!recovered_dets.count(idx)) kept_dets.push_back(idx);
            std::vector<int> kept_tracks;
            for (int idx : unmatched_tracks)
                if (!recovered_tracks.count(idx)) kept_tracks.push_back(idx);
            unmatched_dets = std::move(kept_dets);
            unmatched_tracks = std::move(kept_tracks);
        }
    }

    for (int idx : unmatched_tracks) update_track(m_tracks[idx], nullptr);
    for (int idx : unmatched_dets) initiate(high[idx]);

    DetectBoxArray out;
    for (int i = static_cast<int>(m_tracks.size()) - 1; i >= 0; --i) {
        auto &track = m_tracks[static_cast<size_t>(i)];
        if (track.time_since_update < 1 &&
            (track.hit_streak >= m_config.min_hits || m_frame_count <= m_config.min_hits)) {
            DetectBox box = ltrb_to_box(track);
            const float w = box.right - box.left;
            const float h = box.bottom - box.top;
            if (w > 0.f && h > 0.f &&
                (m_config.min_box_area <= 0.f || w * h > m_config.min_box_area) &&
                (m_config.vertical_ratio <= 0.f || w / h <= m_config.vertical_ratio)) {
                out.push_back(std::move(box));
            }
        }
        if (track.time_since_update > m_config.max_age)
            m_tracks.erase(m_tracks.begin() + i);
    }
    return out;
}

}  // namespace video_pipeline::tracking
