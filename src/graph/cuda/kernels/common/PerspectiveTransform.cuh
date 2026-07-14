#pragma once

#include "graph/cuda/kernels/common/PerspectiveConstants.h"
#include "graph/cuda/kernels/preprocess/PreProcessInternal.cuh"

#include <climits>

namespace video_pipeline::cuda {
namespace perspective_detail {

static __device__ __forceinline__ int clamp_coord(int value, int limit) {
    return max(0, min(value, limit - 1));
}

static __device__ __forceinline__ void perspective_source_coord_q5(
    const PerspectiveMatrix &matrix,
    float                     dx,
    float                     dy,
    bool                      rotate_ccw,
    int                       unrotated_width,
    int                      &qx,
    int                      &qy) {
    float ux = rotate_ccw ? static_cast<float>(unrotated_width - 1) - dy : dx;
    float uy = rotate_ccw ? dx : dy;
    const float *m = matrix.values;
    float denominator = m[6] * ux + m[7] * uy + m[8];
    float scale = denominator != 0.0f ? static_cast<float>(kInterTabSize) / denominator : 0.0f;
    float fx = (m[0] * ux + m[1] * uy + m[2]) * scale;
    float fy = (m[3] * ux + m[4] * uy + m[5]) * scale;
    fx = fmaxf(static_cast<float>(INT_MIN), fminf(static_cast<float>(INT_MAX), fx));
    fy = fmaxf(static_cast<float>(INT_MIN), fminf(static_cast<float>(INT_MAX), fy));
    qx = __float2int_rn(fx);
    qy = __float2int_rn(fy);
}

}  // namespace perspective_detail
}  // namespace video_pipeline::cuda
