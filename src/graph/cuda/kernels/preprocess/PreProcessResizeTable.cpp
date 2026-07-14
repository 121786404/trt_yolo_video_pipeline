#include "graph/cuda/kernels/preprocess/PreProcessInternal.cuh"
#include "graph/cuda/kernels/common/PerspectiveConstants.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace video_pipeline::cuda {
namespace {

size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

short opencv_resize_coeff(float value) {
    return static_cast<short>(std::lrintf(value * 2048.0f));
}

void interpolate_perspective_cubic(float x, float *coeffs) {
    const float a = -0.75f;
    coeffs[0] = ((a * (x + 1.f) - 5.f * a) * (x + 1.f) + 8.f * a) * (x + 1.f) - 4.f * a;
    coeffs[1] = ((a + 2.f) * x - (a + 3.f)) * x * x + 1.f;
    coeffs[2] = ((a + 2.f) * (1.f - x) - (a + 3.f)) * (1.f - x) * (1.f - x) + 1.f;
    coeffs[3] = 1.f - coeffs[0] - coeffs[1] - coeffs[2];
}

short saturate_perspective_short(float value) {
    long rounded = std::lrint(value);
    rounded = std::max<long>(std::numeric_limits<short>::min(),
                             std::min<long>(std::numeric_limits<short>::max(), rounded));
    return static_cast<short>(rounded);
}

int build_area_axis(int src_size,
                    int dst_size,
                    int *offsets,
                    int *indices,
                    float *weights) {
    double scale = static_cast<double>(src_size) / dst_size;
    int k = 0;
    for (int dst = 0; dst < dst_size; ++dst) {
        if (offsets) {
            offsets[dst] = k;
        }
        double first = dst * scale;
        double last = first + scale;
        double cell_size = std::min(scale, src_size - first);
        int src1 = static_cast<int>(std::ceil(first));
        int src2 = static_cast<int>(std::floor(last));
        src2 = std::min(src2, src_size - 1);
        src1 = std::min(src1, src2);

        auto append = [&](int index, float weight) {
            if (indices) {
                indices[k] = index;
            }
            if (weights) {
                weights[k] = weight;
            }
            ++k;
        };
        if (src1 - first > 1e-3) {
            append(src1 - 1, static_cast<float>((src1 - first) / cell_size));
        }
        for (int src = src1; src < src2; ++src) {
            append(src, static_cast<float>(1.0 / cell_size));
        }
        if (last - src2 > 1e-3) {
            append(src2, static_cast<float>(
                std::min(std::min(last - src2, 1.0), cell_size) / cell_size));
        }
    }
    if (offsets) {
        offsets[dst_size] = k;
    }
    return k;
}

}  // namespace

size_t opencvPerspectiveCubicTableBytes() {
    return static_cast<size_t>(perspective_detail::kCubicTableElements) * sizeof(short);
}

void buildOpenCVPerspectiveCubicTable(short *table) {
    if (!table) {
        return;
    }
    float table_1d[perspective_detail::kInterTabSize][perspective_detail::kCubicKernelSize];
    for (int i = 0; i < perspective_detail::kInterTabSize; ++i) {
        interpolate_perspective_cubic(
            static_cast<float>(i) / perspective_detail::kInterTabSize, table_1d[i]);
    }
    for (int iy = 0; iy < perspective_detail::kInterTabSize; ++iy) {
        for (int ix = 0; ix < perspective_detail::kInterTabSize; ++ix) {
            short *weights = table +
                (iy * perspective_detail::kInterTabSize + ix) * 16;
            int sum = 0;
            for (int ky = 0; ky < 4; ++ky) {
                for (int kx = 0; kx < 4; ++kx) {
                    short value = saturate_perspective_short(
                        table_1d[iy][ky] * table_1d[ix][kx] * perspective_detail::kCoefScale);
                    weights[ky * 4 + kx] = value;
                    sum += value;
                }
            }
            if (sum != perspective_detail::kCoefScale) {
                int diff = sum - perspective_detail::kCoefScale;
                int min_pos = 10;
                int max_pos = 10;
                for (int ky = 2; ky < 4; ++ky) {
                    for (int kx = 2; kx < 4; ++kx) {
                        int pos = ky * 4 + kx;
                        if (weights[pos] < weights[min_pos]) {
                            min_pos = pos;
                        } else if (weights[pos] > weights[max_pos]) {
                            max_pos = pos;
                        }
                    }
                }
                int pos = diff < 0 ? max_pos : min_pos;
                weights[pos] = static_cast<short>(weights[pos] - diff);
            }
        }
    }
}

ResizeTableMeta opencvResizeLinearTableMeta(int dst_width, int dst_height) {
    ResizeTableMeta meta;
    meta.xofs = 0;
    meta.alpha = align_up(meta.xofs + static_cast<size_t>(dst_width) * sizeof(int), alignof(short));
    meta.yofs = align_up(meta.alpha + static_cast<size_t>(dst_width) * 2 * sizeof(short), alignof(int));
    meta.beta = align_up(meta.yofs + static_cast<size_t>(dst_height) * sizeof(int), alignof(short));
    meta.bytes = meta.beta + static_cast<size_t>(dst_height) * 2 * sizeof(short);
    return meta;
}

void buildOpenCVResizeLinearTable(int src_width,
                                  int src_height,
                                  int dst_width,
                                  int dst_height,
                                  int *xofs,
                                  short *alpha,
                                  int *yofs,
                                  short *beta) {
    src_width = std::max(1, src_width);
    src_height = std::max(1, src_height);
    dst_width = std::max(1, dst_width);
    dst_height = std::max(1, dst_height);

    double scale_x = static_cast<double>(src_width) / static_cast<double>(dst_width);
    double scale_y = static_cast<double>(src_height) / static_cast<double>(dst_height);

    for (int dx = 0; dx < dst_width; ++dx) {
        float fx = static_cast<float>((dx + 0.5) * scale_x - 0.5);
        int sx = static_cast<int>(std::floor(fx));
        fx -= static_cast<float>(sx);
        // IPP keeps fractional border weights and replicates source taps later.
        xofs[dx] = sx;
        alpha[dx * 2 + 0] = opencv_resize_coeff(1.f - fx);
        alpha[dx * 2 + 1] = opencv_resize_coeff(fx);
    }

    for (int dy = 0; dy < dst_height; ++dy) {
        float fy = static_cast<float>((dy + 0.5) * scale_y - 0.5);
        int sy = static_cast<int>(std::floor(fy));
        fy -= static_cast<float>(sy);
        yofs[dy] = sy;
        beta[dy * 2 + 0] = opencv_resize_coeff(1.f - fy);
        beta[dy * 2 + 1] = opencv_resize_coeff(fy);
    }
}

ResizeAreaTableMeta opencvResizeAreaTableMeta(int src_width,
                                              int src_height,
                                              int dst_width,
                                              int dst_height) {
    ResizeAreaTableMeta meta;
    meta.x_entries = build_area_axis(src_width, dst_width, nullptr, nullptr, nullptr);
    meta.y_entries = build_area_axis(src_height, dst_height, nullptr, nullptr, nullptr);
    meta.x_offsets = 0;
    meta.x_indices = align_up(meta.x_offsets + static_cast<size_t>(dst_width + 1) * sizeof(int),
                              alignof(int));
    meta.x_weights = align_up(meta.x_indices + static_cast<size_t>(meta.x_entries) * sizeof(int),
                              alignof(float));
    meta.y_offsets = align_up(meta.x_weights + static_cast<size_t>(meta.x_entries) * sizeof(float),
                              alignof(int));
    meta.y_indices = align_up(meta.y_offsets + static_cast<size_t>(dst_height + 1) * sizeof(int),
                              alignof(int));
    meta.y_weights = align_up(meta.y_indices + static_cast<size_t>(meta.y_entries) * sizeof(int),
                              alignof(float));
    meta.bytes = meta.y_weights + static_cast<size_t>(meta.y_entries) * sizeof(float);
    return meta;
}

void buildOpenCVResizeAreaTable(int src_width,
                                int src_height,
                                int dst_width,
                                int dst_height,
                                int *x_offsets,
                                int *x_indices,
                                float *x_weights,
                                int *y_offsets,
                                int *y_indices,
                                float *y_weights) {
    build_area_axis(src_width, dst_width, x_offsets, x_indices, x_weights);
    build_area_axis(src_height, dst_height, y_offsets, y_indices, y_weights);
}

}  // namespace video_pipeline::cuda
