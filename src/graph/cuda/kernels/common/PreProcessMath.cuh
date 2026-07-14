#pragma once

#include <cuda_runtime.h>

namespace video_pipeline::cuda {

static __device__ __forceinline__ float yuv_to_u8(float value) {
    return floorf(fminf(fmaxf(value, 0.0f), 255.0f) + 0.5f);
}

static __device__ __forceinline__ int clamp_int(int value, int low, int high) {
    return value < low ? low : (value > high ? high : value);
}

static __device__ __forceinline__ int opencv_round(float value) {
    return static_cast<int>(rintf(value));
}

static __device__ __forceinline__ float cubic_weight_opencv(float x) {
    constexpr float A = -0.75f;
    x = fabsf(x);
    if (x < 1.f) return (A + 2.f) * x * x * x - (A + 3.f) * x * x + 1.f;
    if (x < 2.f) return A * x * x * x - 5.f * A * x * x + 8.f * A * x - 4.f * A;
    return 0.f;
}

static __device__ __forceinline__ void opencv_warp_affine_coord(float m_x,
                                                                float m_y,
                                                                float m_z,
                                                                int   dx,
                                                                int   dy,
                                                                int  &coord) {
    constexpr int AB_BITS      = 10;
    constexpr int INTER_BITS   = 5;
    constexpr int AB_SCALE     = 1 << AB_BITS;
    constexpr int ROUND_DELTA  = AB_SCALE / (1 << INTER_BITS) / 2;
    constexpr int COORD_SHIFT  = AB_BITS - INTER_BITS;

    int base = opencv_round((m_y * static_cast<float>(dy) + m_z) * static_cast<float>(AB_SCALE));
    int step = opencv_round(m_x * static_cast<float>(dx) * static_cast<float>(AB_SCALE));
    coord    = (base + step + ROUND_DELTA) >> COORD_SHIFT;
}

}  // namespace video_pipeline::cuda
