#pragma once

#include <array>
#include <vector>

namespace video_pipeline::tracking {

class KalmanFilter {
public:
    using Vec8 = std::array<float, 8>;
    using Vec4 = std::array<float, 4>;
    using Mat8 = std::array<std::array<float, 8>, 8>;
    using Mat4 = std::array<std::array<float, 4>, 4>;

    KalmanFilter();

    void initiate(const Vec4 &measurement, Vec8 &mean, Mat8 &covariance) const;
    void predict(Vec8 &mean, Mat8 &covariance) const;
    void update(Vec8 &mean, Mat8 &covariance, const Vec4 &measurement) const;
    std::vector<float> gating_distance(const Vec8 &mean,
                                       const Mat8 &covariance,
                                       const std::vector<Vec4> &measurements,
                                       bool only_position = false) const;

private:
    using Mat4x8 = std::array<std::array<float, 8>, 4>;
    using Mat8x4 = std::array<std::array<float, 4>, 8>;

    static Mat8 identity8();
    static Mat4 identity4();
    static Mat4 invert4(Mat4 a);

    void project(const Vec8 &mean, const Mat8 &covariance, Vec4 &projected_mean,
                 Mat4 &projected_covariance) const;

private:
    Mat8 m_motion_mat{};
    Mat4x8 m_update_mat{};
    float m_std_weight_position = 1.f / 20.f;
    float m_std_weight_velocity = 1.f / 160.f;
};

}  // namespace video_pipeline::tracking
