#include "graph/tracking/KalmanFilter.h"

#include <algorithm>
#include <cmath>

namespace video_pipeline::tracking {

namespace {

template <size_t R, size_t C>
using Mat = std::array<std::array<float, C>, R>;

template <size_t N>
using Vec = std::array<float, N>;

template <size_t R, size_t C>
Mat<R, C> zeros() {
    Mat<R, C> out{};
    for (auto &row : out) row.fill(0.f);
    return out;
}

template <size_t R, size_t C, size_t K>
Mat<R, C> mul(const Mat<R, K> &a, const Mat<K, C> &b) {
    Mat<R, C> out = zeros<R, C>();
    for (size_t r = 0; r < R; ++r)
        for (size_t c = 0; c < C; ++c)
            for (size_t k = 0; k < K; ++k)
                out[r][c] += a[r][k] * b[k][c];
    return out;
}

template <size_t R, size_t C>
Vec<R> mul(const Mat<R, C> &a, const Vec<C> &b) {
    Vec<R> out{};
    out.fill(0.f);
    for (size_t r = 0; r < R; ++r)
        for (size_t c = 0; c < C; ++c)
            out[r] += a[r][c] * b[c];
    return out;
}

template <size_t R, size_t C>
Mat<C, R> transpose(const Mat<R, C> &a) {
    Mat<C, R> out = zeros<C, R>();
    for (size_t r = 0; r < R; ++r)
        for (size_t c = 0; c < C; ++c)
            out[c][r] = a[r][c];
    return out;
}

template <size_t R, size_t C>
Mat<R, C> add(const Mat<R, C> &a, const Mat<R, C> &b) {
    Mat<R, C> out = zeros<R, C>();
    for (size_t r = 0; r < R; ++r)
        for (size_t c = 0; c < C; ++c)
            out[r][c] = a[r][c] + b[r][c];
    return out;
}

template <size_t R, size_t C>
Mat<R, C> sub(const Mat<R, C> &a, const Mat<R, C> &b) {
    Mat<R, C> out = zeros<R, C>();
    for (size_t r = 0; r < R; ++r)
        for (size_t c = 0; c < C; ++c)
            out[r][c] = a[r][c] - b[r][c];
    return out;
}

template <size_t N>
Vec<N> sub(const Vec<N> &a, const Vec<N> &b) {
    Vec<N> out{};
    for (size_t i = 0; i < N; ++i) out[i] = a[i] - b[i];
    return out;
}

}  // namespace

KalmanFilter::KalmanFilter() {
    m_motion_mat = identity8();
    for (int i = 0; i < 4; ++i) m_motion_mat[i][4 + i] = 1.f;
    m_update_mat = zeros<4, 8>();
    for (int i = 0; i < 4; ++i) m_update_mat[i][i] = 1.f;
}

KalmanFilter::Mat8 KalmanFilter::identity8() {
    Mat8 out = zeros<8, 8>();
    for (int i = 0; i < 8; ++i) out[i][i] = 1.f;
    return out;
}

KalmanFilter::Mat4 KalmanFilter::identity4() {
    Mat4 out = zeros<4, 4>();
    for (int i = 0; i < 4; ++i) out[i][i] = 1.f;
    return out;
}

KalmanFilter::Mat4 KalmanFilter::invert4(Mat4 a) {
    Mat4 inv = identity4();
    for (int i = 0; i < 4; ++i) {
        int pivot = i;
        float best = std::fabs(a[i][i]);
        for (int r = i + 1; r < 4; ++r) {
            float v = std::fabs(a[r][i]);
            if (v > best) { best = v; pivot = r; }
        }
        if (pivot != i) { std::swap(a[pivot], a[i]); std::swap(inv[pivot], inv[i]); }
        float div = a[i][i];
        if (std::fabs(div) < 1e-6f) div = div < 0.f ? -1e-6f : 1e-6f;
        for (int c = 0; c < 4; ++c) { a[i][c] /= div; inv[i][c] /= div; }
        for (int r = 0; r < 4; ++r) {
            if (r == i) continue;
            float factor = a[r][i];
            for (int c = 0; c < 4; ++c) { a[r][c] -= factor * a[i][c]; inv[r][c] -= factor * inv[i][c]; }
        }
    }
    return inv;
}

void KalmanFilter::initiate(const Vec4 &measurement, Vec8 &mean, Mat8 &covariance) const {
    mean = {measurement[0], measurement[1], measurement[2], measurement[3], 0.f, 0.f, 0.f, 0.f};
    float h = measurement[3];
    float stds[8] = {
        2.f * m_std_weight_position * h,
        2.f * m_std_weight_position * h,
        1e-2f,
        2.f * m_std_weight_position * h,
        10.f * m_std_weight_velocity * h,
        10.f * m_std_weight_velocity * h,
        1e-5f,
        10.f * m_std_weight_velocity * h,
    };
    covariance = zeros<8, 8>();
    for (int i = 0; i < 8; ++i) covariance[i][i] = stds[i] * stds[i];
}

void KalmanFilter::predict(Vec8 &mean, Mat8 &covariance) const {
    // Match Paddle DeepSORT: use the raw predicted height; the noise terms are squared below.
    float h = mean[3];
    float std_pos[4] = {m_std_weight_position * h, m_std_weight_position * h, 1e-2f, m_std_weight_position * h};
    float std_vel[4] = {m_std_weight_velocity * h, m_std_weight_velocity * h, 1e-5f, m_std_weight_velocity * h};
    Mat8 motion_cov = zeros<8, 8>();
    for (int i = 0; i < 4; ++i) {
        motion_cov[i][i] = std_pos[i] * std_pos[i];
        motion_cov[4 + i][4 + i] = std_vel[i] * std_vel[i];
    }
    mean = mul<8, 8>(m_motion_mat, mean);
    auto mt = transpose<8, 8>(m_motion_mat);
    covariance = add<8, 8>(mul<8, 8, 8>(mul<8, 8, 8>(m_motion_mat, covariance), mt), motion_cov);
}

void KalmanFilter::project(const Vec8 &mean, const Mat8 &covariance, Vec4 &projected_mean,
                           Mat4 &projected_covariance) const {
    float h = mean[3];
    float stds[4] = {m_std_weight_position * h, m_std_weight_position * h, 1e-1f, m_std_weight_position * h};
    projected_mean = mul<4, 8>(m_update_mat, mean);
    auto ut = transpose<4, 8>(m_update_mat);
    projected_covariance = mul<4, 4, 8>(mul<4, 8, 8>(m_update_mat, covariance), ut);
    for (int i = 0; i < 4; ++i) projected_covariance[i][i] += stds[i] * stds[i];
}

void KalmanFilter::update(Vec8 &mean, Mat8 &covariance, const Vec4 &measurement) const {
    Vec4 projected_mean{};
    Mat4 projected_cov{};
    project(mean, covariance, projected_mean, projected_cov);
    Mat4 projected_inv = invert4(projected_cov);
    auto ut = transpose<4, 8>(m_update_mat);
    Mat8x4 kalman_gain = mul<8, 4, 4>(mul<8, 4, 8>(covariance, ut), projected_inv);
    Vec4 innovation = sub<4>(measurement, projected_mean);
    Vec8 delta = mul<8, 4>(kalman_gain, innovation);
    for (int i = 0; i < 8; ++i) mean[i] += delta[i];
    covariance = sub<8, 8>(covariance, mul<8, 8, 4>(mul<8, 4, 4>(kalman_gain, projected_cov), transpose<8, 4>(kalman_gain)));
}

std::vector<float> KalmanFilter::gating_distance(const Vec8 &mean,
                                                 const Mat8 &covariance,
                                                 const std::vector<Vec4> &measurements,
                                                 bool only_position) const {
    Vec4 projected_mean{};
    Mat4 projected_cov{};
    project(mean, covariance, projected_mean, projected_cov);
    Mat4 inv = invert4(projected_cov);
    int dim = only_position ? 2 : 4;
    std::vector<float> out;
    out.reserve(measurements.size());
    for (const auto &m : measurements) {
        float d[4] = {m[0] - projected_mean[0], m[1] - projected_mean[1], m[2] - projected_mean[2], m[3] - projected_mean[3]};
        float v = 0.f;
        for (int r = 0; r < dim; ++r)
            for (int c = 0; c < dim; ++c)
                v += d[r] * inv[r][c] * d[c];
        out.push_back(v);
    }
    return out;
}

}  // namespace video_pipeline::tracking
