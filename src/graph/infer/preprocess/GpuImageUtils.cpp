#include "graph/infer/preprocess/GpuImageUtils.h"

#include "graph/data/AffineMatrix.h"
#include "graph/cuda/core/GpuWorkspace.h"
#include "graph/data/GpuTensor.h"
#include "graph/cuda/tools/cuda_tools.h"
#include "graph/cuda/kernels/preprocess/PreProcessInternal.cuh"
#include "graph/data/BaseData.h"
#include "graph/data/DetectionBox.h"
#include "utils/Geometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace video_pipeline::infer {

namespace {

size_t reserve_aligned(size_t &total, size_t bytes, size_t alignment) {
    total = (total + alignment - 1) / alignment * alignment;
    size_t offset = total;
    total += bytes;
    return offset;
}

size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

void opencv_interpolate_cubic(float x, float coeffs[4]) {
    constexpr float A = -0.75f;
    coeffs[0] = ((A * (x + 1.f) - 5.f * A) * (x + 1.f) + 8.f * A) * (x + 1.f) - 4.f * A;
    coeffs[1] = ((A + 2.f) * x - (A + 3.f)) * x * x + 1.f;
    coeffs[2] = ((A + 2.f) * (1.f - x) - (A + 3.f)) * (1.f - x) * (1.f - x) + 1.f;
    coeffs[3] = 1.f - coeffs[0] - coeffs[1] - coeffs[2];
}

void build_opencv_resize_cubic_table(int src_width,
                                      int src_height,
                                      int dst_width,
                                      int dst_height,
                                      int *xofs,
                                      float *alpha,
                                      int *yofs,
                                      float *beta) {
    double scale_x = static_cast<double>(src_width) / dst_width;
    double scale_y = static_cast<double>(src_height) / dst_height;
    float coeffs[4];
    for (int dx = 0; dx < dst_width; ++dx) {
        float fx = static_cast<float>((dx + 0.5) * scale_x - 0.5);
        int sx = static_cast<int>(std::floor(fx));
        fx -= static_cast<float>(sx);
        xofs[dx] = sx;
        opencv_interpolate_cubic(fx, coeffs);
        for (int k = 0; k < 4; ++k) {
            alpha[dx * 4 + k] = coeffs[k];
        }
    }
    for (int dy = 0; dy < dst_height; ++dy) {
        float fy = static_cast<float>((dy + 0.5) * scale_y - 0.5);
        int sy = static_cast<int>(std::floor(fy));
        fy -= static_cast<float>(sy);
        yofs[dy] = sy;
        opencv_interpolate_cubic(fy, coeffs);
        for (int k = 0; k < 4; ++k) {
            beta[dy * 4 + k] = coeffs[k];
        }
    }
}

void resize_cubic_color_to_tensor(
    const video_pipeline::graph::GpuImage &image,
    video_pipeline::graph::GpuTensor &output,
    int output_index,
    int dst_width,
    int dst_height,
    uint8_t padding_value,
    const video_pipeline::cuda::Norm &norm,
    cudaStream_t stream,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace) {
    size_t off_x = 0;
    size_t off_alpha = align_up(
        off_x + static_cast<size_t>(dst_width) * sizeof(int), alignof(float));
    size_t off_y = align_up(
        off_alpha + static_cast<size_t>(dst_width) * 4 * sizeof(float), alignof(int));
    size_t off_beta = align_up(
        off_y + static_cast<size_t>(dst_height) * sizeof(int), alignof(float));
    size_t bytes = off_beta + static_cast<size_t>(dst_height) * 4 * sizeof(float);
    auto *host = reinterpret_cast<uint8_t *>(workspace->pinnedData(bytes));
    auto *device = reinterpret_cast<uint8_t *>(workspace->deviceData(bytes));
    build_opencv_resize_cubic_table(
        image.width(), image.height(), dst_width, dst_height,
        reinterpret_cast<int *>(host + off_x),
        reinterpret_cast<float *>(host + off_alpha),
        reinterpret_cast<int *>(host + off_y),
        reinterpret_cast<float *>(host + off_beta));
    checkCudaRuntime(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
    video_pipeline::cuda::resizeCubicRGBToTensorWithTableInvoker(
        image, output, output_index,
        reinterpret_cast<int *>(device + off_x),
        reinterpret_cast<float *>(device + off_alpha),
        reinterpret_cast<int *>(device + off_y),
        reinterpret_cast<float *>(device + off_beta),
        padding_value, norm);
}

}  // namespace

namespace {

struct WarpAffineJob {
    std::shared_ptr<video_pipeline::graph::GpuImage> image;
    video_pipeline::graph::YuvConversionProfile conversion_profile =
        video_pipeline::graph::YuvConversionProfile::LIMITED_LIBSWSCALE;
    std::array<float, 6> inverse_matrix{};
};

}  // namespace

static bool warp_affine_nv12_to_tensor_batch(
    const std::vector<WarpAffineJob> &jobs,
    video_pipeline::graph::GpuTensor &output,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
    int dst_width,
    int dst_height,
    uint8_t const_value,
    const video_pipeline::cuda::Norm &norm,
    video_pipeline::cuda::InterpolationFlags interpolation) {
    const int batch = static_cast<int>(jobs.size());
    if (batch <= 0 || dst_width <= 0 || dst_height <= 0 || !workspace) {
        return false;
    }

    auto stream = output.stream();
    if (!stream) {
        return false;
    }

    video_pipeline::cuda::NV12BatchMetaOffsets offsets;
    size_t total = 0;
    offsets.y = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(void *), alignof(void *));
    offsets.uv = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(void *), alignof(void *));
    offsets.matrices = reserve_aligned(total, static_cast<size_t>(batch) * 6 * sizeof(float), alignof(float));
    offsets.linesizes = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.src_widths = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.src_heights = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.conversion_profiles =
        reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));

    auto *host = reinterpret_cast<uint8_t *>(workspace->pinnedData(total));
    auto *device = reinterpret_cast<uint8_t *>(workspace->deviceData(total));
    auto **y_planes = reinterpret_cast<const uint8_t **>(host + offsets.y);
    auto **uv_planes = reinterpret_cast<const uint8_t **>(host + offsets.uv);
    auto *matrices = reinterpret_cast<float *>(host + offsets.matrices);
    auto *linesizes = reinterpret_cast<int *>(host + offsets.linesizes);
    auto *src_widths = reinterpret_cast<int *>(host + offsets.src_widths);
    auto *src_heights = reinterpret_cast<int *>(host + offsets.src_heights);
    auto *conversion_profiles = reinterpret_cast<int *>(host + offsets.conversion_profiles);

    for (int i = 0; i < batch; ++i) {
        const auto &job = jobs[i];
        if (!job.image || !job.image->isNv12()) {
            return false;
        }
        const auto &image = *job.image;
        y_planes[i] = image.plane(0).basePtr;
        uv_planes[i] = image.plane(1).basePtr;
        std::copy(job.inverse_matrix.begin(), job.inverse_matrix.end(), matrices + i * 6);
        linesizes[i] = image.plane(0).rowStride;
        src_widths[i] = image.width();
        src_heights[i] = image.height();
        conversion_profiles[i] = static_cast<int>(job.conversion_profile);
    }

    checkCudaRuntime(cudaMemcpyAsync(device, host, total, cudaMemcpyHostToDevice, stream));
    video_pipeline::cuda::warpAffineNV12ToTensorBatchInvoker(
        batch, host, device, offsets, output, const_value, norm, interpolation);
    return true;
}

static bool resize_nv12_rois_to_tensor_opencv(
    const std::vector<ResizeJob> &jobs,
    video_pipeline::graph::GpuTensor              &output,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
    int                              dst_width,
    int                              dst_height,
    uint8_t                          const_value,
    const video_pipeline::cuda::Norm                &norm,
    bool                             normalized_padding) {
    int batch = static_cast<int>(jobs.size());
    if (batch <= 0 || dst_width <= 0 || dst_height <= 0) {
        return false;
    }

    auto stream = output.stream();
    if (!workspace || !stream) {
        return false;
    }

    video_pipeline::cuda::NV12ResizeBatchOffsets offsets;
    size_t total = 0;
    offsets.y = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(void *), alignof(void *));
    offsets.uv = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(void *), alignof(void *));
    offsets.linesizes = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.src_widths = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.src_heights = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.conversion_profiles = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.crop_lefts = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.crop_tops = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.crop_widths = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.crop_heights = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.valid_dst_widths = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.valid_dst_heights = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.transpose_sources = reserve_aligned(total, static_cast<size_t>(batch) * sizeof(int), alignof(int));
    offsets.xofs = reserve_aligned(total, static_cast<size_t>(batch) * dst_width * sizeof(int), alignof(int));
    offsets.alpha = reserve_aligned(total, static_cast<size_t>(batch) * dst_width * 2 * sizeof(short), alignof(short));
    offsets.yofs = reserve_aligned(total, static_cast<size_t>(batch) * dst_height * sizeof(int), alignof(int));
    offsets.beta = reserve_aligned(total, static_cast<size_t>(batch) * dst_height * 2 * sizeof(short), alignof(short));

    auto *host = reinterpret_cast<uint8_t *>(workspace->pinnedData(total));
    auto *device = reinterpret_cast<uint8_t *>(workspace->deviceData(total));
    auto **y_planes = reinterpret_cast<const uint8_t **>(host + offsets.y);
    auto **uv_planes = reinterpret_cast<const uint8_t **>(host + offsets.uv);
    auto *linesizes = reinterpret_cast<int *>(host + offsets.linesizes);
    auto *src_widths = reinterpret_cast<int *>(host + offsets.src_widths);
    auto *src_heights = reinterpret_cast<int *>(host + offsets.src_heights);
    auto *conversion_profiles = reinterpret_cast<int *>(host + offsets.conversion_profiles);
    auto *crop_lefts = reinterpret_cast<int *>(host + offsets.crop_lefts);
    auto *crop_tops = reinterpret_cast<int *>(host + offsets.crop_tops);
    auto *crop_widths = reinterpret_cast<int *>(host + offsets.crop_widths);
    auto *crop_heights = reinterpret_cast<int *>(host + offsets.crop_heights);
    auto *valid_dst_widths = reinterpret_cast<int *>(host + offsets.valid_dst_widths);
    auto *valid_dst_heights = reinterpret_cast<int *>(host + offsets.valid_dst_heights);
    auto *transpose_sources = reinterpret_cast<int *>(host + offsets.transpose_sources);
    auto *xofs = reinterpret_cast<int *>(host + offsets.xofs);
    auto *alpha = reinterpret_cast<short *>(host + offsets.alpha);
    auto *yofs = reinterpret_cast<int *>(host + offsets.yofs);
    auto *beta = reinterpret_cast<short *>(host + offsets.beta);

    for (int i = 0; i < batch; ++i) {
        const auto &job = jobs[i];
        if (!job.image || !job.image->isNv12()) {
            return false;
        }
        const auto &image = *job.image;
        int src_width = image.width();
        int src_height = image.height();
        y_planes[i] = image.plane(0).basePtr;
        uv_planes[i] = image.plane(1).basePtr;
        linesizes[i] = image.plane(0).rowStride;
        src_widths[i] = src_width;
        src_heights[i] = src_height;
        conversion_profiles[i] = static_cast<int>(job.conversion_profile);
        crop_lefts[i] = job.crop.left;
        crop_tops[i] = job.crop.top;
        int logical_width = job.transpose_source ? job.crop.height() : job.crop.width();
        int logical_height = job.transpose_source ? job.crop.width() : job.crop.height();
        crop_widths[i] = logical_width;
        crop_heights[i] = logical_height;
        valid_dst_widths[i] = std::max(1, std::min(job.valid_dst_width, dst_width));
        valid_dst_heights[i] = std::max(1, std::min(job.valid_dst_height, dst_height));
        transpose_sources[i] = job.transpose_source ? 1 : 0;
        video_pipeline::cuda::buildOpenCVResizeLinearTable(
            logical_width, logical_height, valid_dst_widths[i], valid_dst_heights[i],
            xofs + static_cast<size_t>(i) * dst_width,
            alpha + static_cast<size_t>(i) * dst_width * 2,
            yofs + static_cast<size_t>(i) * dst_height,
            beta + static_cast<size_t>(i) * dst_height * 2);
    }

    checkCudaRuntime(cudaMemcpyAsync(device, host, total, cudaMemcpyHostToDevice, stream));
    video_pipeline::cuda::resizeNV12RoiToTensorWithTableBatchInvoker(
        batch, device, offsets, output, const_value, norm, normalized_padding);
    return true;
}

float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(v, hi));
}

std::pair<int, int> resize_mult32_shape(float src_h,
                                               float src_w,
                                               int limit_side_len,
                                               const std::string &limit_type) {
    src_h = std::max(1.f, src_h);
    src_w = std::max(1.f, src_w);
    float ratio = 1.f;
    if (limit_type == "min") {
        ratio = limit_side_len / std::min(src_h, src_w);
    } else {
        ratio = limit_side_len / std::max(src_h, src_w);
    }
    int resize_h = static_cast<int>(src_h * ratio);
    int resize_w = static_cast<int>(src_w * ratio);
    resize_h = std::max(static_cast<int>(std::round(resize_h / 32.0f) * 32), 32);
    resize_w = std::max(static_cast<int>(std::round(resize_w / 32.0f) * 32), 32);
    return {resize_h, resize_w};
}

bool has_color_image(const video_pipeline::graph::BaseData::ptr &data) {
    if (!data || !data->GPU_IMAGE) {
        return false;
    }
    auto format = data->GPU_IMAGE->format();
    return format == video_pipeline::graph::GpuPixelFormat::RGB8 ||
           format == video_pipeline::graph::GpuPixelFormat::BGR8;
}

bool has_nv12_image(const video_pipeline::graph::BaseData::ptr &data) {
    return data && data->GPU_IMAGE && data->GPU_IMAGE->isNv12();
}

namespace {

bool solve_linear_8x8(double matrix[8][8], double rhs[8], double result[8]) {
    for (int col = 0; col < 8; ++col) {
        int pivot = col;
        for (int row = col + 1; row < 8; ++row) {
            if (std::abs(matrix[row][col]) > std::abs(matrix[pivot][col])) {
                pivot = row;
            }
        }
        if (std::abs(matrix[pivot][col]) < 1e-12) {
            return false;
        }
        if (pivot != col) {
            for (int k = col; k < 8; ++k) {
                std::swap(matrix[col][k], matrix[pivot][k]);
            }
            std::swap(rhs[col], rhs[pivot]);
        }
        for (int row = col + 1; row < 8; ++row) {
            double factor = matrix[row][col] / matrix[col][col];
            matrix[row][col] = 0.0;
            for (int k = col + 1; k < 8; ++k) {
                matrix[row][k] -= factor * matrix[col][k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    for (int row = 7; row >= 0; --row) {
        double value = rhs[row];
        for (int col = row + 1; col < 8; ++col) {
            value -= matrix[row][col] * result[col];
        }
        result[row] = value / matrix[row][row];
    }
    return true;
}

bool perspective_inverse_matrix(const geometry::Quad &source,
                                       int dst_width,
                                       int dst_height,
                                       video_pipeline::cuda::PerspectiveMatrix &inverse) {
    const double destination[4][2] = {
        {0.0, 0.0}, {static_cast<double>(dst_width), 0.0},
        {static_cast<double>(dst_width), static_cast<double>(dst_height)},
        {0.0, static_cast<double>(dst_height)}};
    double a[8][8]{};
    double b[8]{};
    for (int i = 0; i < 4; ++i) {
        double x = source.points[i].x;
        double y = source.points[i].y;
        double u = destination[i][0];
        double v = destination[i][1];
        a[i][0] = x;
        a[i][1] = y;
        a[i][2] = 1.0;
        a[i][6] = -x * u;
        a[i][7] = -y * u;
        b[i] = u;
        a[i + 4][3] = x;
        a[i + 4][4] = y;
        a[i + 4][5] = 1.0;
        a[i + 4][6] = -x * v;
        a[i + 4][7] = -y * v;
        b[i + 4] = v;
    }
    double forward_values[8]{};
    if (!solve_linear_8x8(a, b, forward_values)) {
        return false;
    }
    double f[9] = {forward_values[0], forward_values[1], forward_values[2],
                   forward_values[3], forward_values[4], forward_values[5],
                   forward_values[6], forward_values[7], 1.0};
    double det = f[0] * (f[4] * f[8] - f[5] * f[7]) -
                 f[1] * (f[3] * f[8] - f[5] * f[6]) +
                 f[2] * (f[3] * f[7] - f[4] * f[6]);
    if (std::abs(det) < 1e-15) {
        return false;
    }
    double inv_det = 1.0 / det;
    float *m = inverse.values;
    m[0] = (f[4] * f[8] - f[5] * f[7]) * inv_det;
    m[1] = (f[2] * f[7] - f[1] * f[8]) * inv_det;
    m[2] = (f[1] * f[5] - f[2] * f[4]) * inv_det;
    m[3] = (f[5] * f[6] - f[3] * f[8]) * inv_det;
    m[4] = (f[0] * f[8] - f[2] * f[6]) * inv_det;
    m[5] = (f[2] * f[3] - f[0] * f[5]) * inv_det;
    m[6] = (f[3] * f[7] - f[4] * f[6]) * inv_det;
    m[7] = (f[1] * f[6] - f[0] * f[7]) * inv_det;
    m[8] = (f[0] * f[4] - f[1] * f[3]) * inv_det;
    return true;
}

}  // namespace

static bool warp_perspective_to_tensor(
    const video_pipeline::graph::GpuImage  &image,
    video_pipeline::graph::YuvConversionProfile conversion_profile,
    const geometry::Quad      &quad,
    video_pipeline::graph::GpuTensor       &output,
    int                        output_index,
    int                        dst_width,
    int                        dst_height,
    const video_pipeline::cuda::Norm          &norm,
    cudaStream_t               stream,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace) {
    if (!workspace || dst_width <= 0 || dst_height <= 0) {
        return false;
    }
    if (!output.deviceData<float>(output_index)) {
        return false;
    }
    auto distance = [](const geometry::Point2f &a, const geometry::Point2f &b) {
        return std::hypot(static_cast<double>(a.x - b.x), static_cast<double>(a.y - b.y));
    };
    int crop_width = static_cast<int>(std::max(distance(quad.points[0], quad.points[1]),
                                               distance(quad.points[2], quad.points[3])));
    int crop_height = static_cast<int>(std::max(distance(quad.points[0], quad.points[3]),
                                                distance(quad.points[1], quad.points[2])));
    if (crop_width <= 0 || crop_height <= 0) {
        return false;
    }

    video_pipeline::cuda::PerspectiveMatrix inverse;
    if (!perspective_inverse_matrix(quad, crop_width, crop_height, inverse)) {
        return false;
    }
    bool rotate_ccw = static_cast<double>(crop_height) / crop_width >= 1.5;
    int rectified_width = rotate_ccw ? crop_height : crop_width;
    int rectified_height = rotate_ccw ? crop_width : crop_height;
    int resize_width = std::min(dst_width, static_cast<int>(std::ceil(
        static_cast<double>(dst_height) * rectified_width / rectified_height)));
    resize_width = std::max(1, resize_width);

    bool use_color_image = image.format() == video_pipeline::graph::GpuPixelFormat::BGR8 ||
                           image.format() == video_pipeline::graph::GpuPixelFormat::RGB8;
    if (use_color_image) {
        if (image.format() != video_pipeline::graph::GpuPixelFormat::BGR8) {
            return false;
        }

        size_t total = 0;
        size_t cubic_offset = reserve_aligned(
            total, video_pipeline::cuda::opencvPerspectiveCubicTableBytes(), alignof(short));
        auto linear = video_pipeline::cuda::opencvResizeLinearTableMeta(resize_width, dst_height);
        size_t linear_offset = reserve_aligned(total, linear.bytes, alignof(int));
        size_t rectified_offset = reserve_aligned(
            total, static_cast<size_t>(rectified_width) * rectified_height * 3, alignof(uint8_t));

        auto *host = reinterpret_cast<uint8_t *>(workspace->pinnedData(total));
        auto *device = reinterpret_cast<uint8_t *>(workspace->deviceData(total));
        video_pipeline::cuda::buildOpenCVPerspectiveCubicTable(reinterpret_cast<short *>(host + cubic_offset));
        video_pipeline::cuda::buildOpenCVResizeLinearTable(
            rectified_width, rectified_height, resize_width, dst_height,
            reinterpret_cast<int *>(host + linear_offset + linear.xofs),
            reinterpret_cast<short *>(host + linear_offset + linear.alpha),
            reinterpret_cast<int *>(host + linear_offset + linear.yofs),
            reinterpret_cast<short *>(host + linear_offset + linear.beta));
        checkCudaRuntime(cudaMemcpyAsync(
            device, host, rectified_offset, cudaMemcpyHostToDevice, stream));

        auto *rectified = device + rectified_offset;
        video_pipeline::graph::GpuImageData rectified_data;
        rectified_data.format = video_pipeline::graph::GpuPixelFormat::BGR8;
        rectified_data.numPlanes = 1;
        rectified_data.planes[0] = {
            rectified_width, rectified_height, rectified_width * 3, rectified};
        auto rectified_image = video_pipeline::graph::GpuImage::wrap(rectified_data, workspace);
        auto *cubic_table = reinterpret_cast<const short *>(device + cubic_offset);
        video_pipeline::cuda::warpPerspectiveBGRInvoker(
            image, *rectified_image, inverse, cubic_table, rotate_ccw, stream,
            video_pipeline::cuda::InterpolationFlags::INTER_CUBIC, video_pipeline::cuda::BorderTypes::BORDER_REPLICATE, 0);
        video_pipeline::cuda::resizePadRGBToTensorWithTableInvoker(
            *rectified_image, 0, 0, rectified_width, rectified_height, output, output_index,
            resize_width, dst_height,
            reinterpret_cast<int *>(device + linear_offset + linear.xofs),
            reinterpret_cast<short *>(device + linear_offset + linear.alpha),
            reinterpret_cast<int *>(device + linear_offset + linear.yofs),
            reinterpret_cast<short *>(device + linear_offset + linear.beta),
            0, norm, true);
    } else {
        if (!image.isNv12()) {
            return false;
        }

        size_t total = 0;
        size_t cubic_offset = reserve_aligned(
            total, video_pipeline::cuda::opencvPerspectiveCubicTableBytes(), alignof(short));
        auto *host = reinterpret_cast<uint8_t *>(workspace->pinnedData(total));
        auto *device = reinterpret_cast<uint8_t *>(workspace->deviceData(total));
        video_pipeline::cuda::buildOpenCVPerspectiveCubicTable(reinterpret_cast<short *>(host + cubic_offset));
        checkCudaRuntime(cudaMemcpyAsync(
            device, host, total, cudaMemcpyHostToDevice, stream));

        auto *cubic_table = reinterpret_cast<const short *>(device + cubic_offset);
        video_pipeline::cuda::warpPerspectiveNV12ToTensorInvoker(
            image, static_cast<int>(conversion_profile), output, output_index,
            resize_width, rectified_width, rectified_height, inverse, cubic_table,
            rotate_ccw, norm,
            video_pipeline::cuda::InterpolationFlags::INTER_CUBIC, video_pipeline::cuda::BorderTypes::BORDER_REPLICATE, 0);
    }
    checkCudaRuntime(cudaGetLastError());
    checkCudaRuntime(cudaStreamSynchronize(stream));
    return true;
}

bool perspective_to_tensor(
    const video_pipeline::graph::GpuImage &image,
    video_pipeline::graph::YuvConversionProfile conversion_profile,
    const geometry::Quad &quad,
    video_pipeline::graph::GpuTensor &output,
    int output_index,
    int dst_width,
    int dst_height,
    const video_pipeline::cuda::Norm &norm,
    cudaStream_t stream,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace) {
    return warp_perspective_to_tensor(
        image, conversion_profile, quad, output, output_index,
        dst_width, dst_height, norm, stream, workspace);
}

video_pipeline::cuda::Norm image_norm_for_format(video_pipeline::cuda::Norm norm, video_pipeline::graph::GpuPixelFormat format) {
    norm.channel_type = format == video_pipeline::graph::GpuPixelFormat::BGR8 ? video_pipeline::cuda::ChannelType::Invert
                                                                 : video_pipeline::cuda::ChannelType::None;
    return norm;
}

ResizeAreaTableView ResizeAreaTable::prepare(int src_width,
                                             int src_height,
                                             int dst_width,
                                             int dst_height,
                                             cudaStream_t stream) {
    if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0 || !stream) {
        return {};
    }
    if (src_width_ != src_width || src_height_ != src_height ||
        dst_width_ != dst_width || dst_height_ != dst_height) {
        meta_ = video_pipeline::cuda::opencvResizeAreaTableMeta(
            src_width, src_height, dst_width, dst_height);
        memory_.setStream(stream);
        auto *host = static_cast<uint8_t *>(memory_.hostData(meta_.bytes));
        video_pipeline::cuda::buildOpenCVResizeAreaTable(
            src_width, src_height, dst_width, dst_height,
            reinterpret_cast<int *>(host + meta_.x_offsets),
            reinterpret_cast<int *>(host + meta_.x_indices),
            reinterpret_cast<float *>(host + meta_.x_weights),
            reinterpret_cast<int *>(host + meta_.y_offsets),
            reinterpret_cast<int *>(host + meta_.y_indices),
            reinterpret_cast<float *>(host + meta_.y_weights));
        auto *device = static_cast<uint8_t *>(memory_.deviceData(meta_.bytes, false));
        checkCudaRuntime(cudaMemcpyAsync(
            device, host, meta_.bytes, cudaMemcpyHostToDevice, stream));
        src_width_ = src_width;
        src_height_ = src_height;
        dst_width_ = dst_width;
        dst_height_ = dst_height;
    }
    return {
        static_cast<const uint8_t *>(memory_.deviceData()),
        &meta_,
        src_width_,
        src_height_,
        dst_width_,
        dst_height_,
    };
}

void ResizeAreaTable::reset() {
    memory_.release();
    meta_ = {};
    src_width_ = 0;
    src_height_ = 0;
    dst_width_ = 0;
    dst_height_ = 0;
}

bool preprocess_letterbox_batch(const video_pipeline::graph::BatchData::ptr &batch_data,
                                video_pipeline::graph::GpuTensor &output,
                                const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
                                int dst_width,
                                int dst_height,
                                uint8_t padding_value,
                                const video_pipeline::cuda::Norm &norm,
                                video_pipeline::cuda::InterpolationFlags interpolation,
                                const ResizeAreaTableView &area_table) {
    if (!batch_data || batch_data->batch_data.empty()) {
        return false;
    }

    const int batch = static_cast<int>(batch_data->batch_data.size());
    auto stream = output.stream();
    if (!workspace || !stream) {
        return false;
    }

    bool all_color_images = std::all_of(
        batch_data->batch_data.begin(), batch_data->batch_data.end(),
        [](const video_pipeline::graph::BaseData::ptr &frame) { return has_color_image(frame); });
    if (all_color_images) {
        size_t matrix_bytes = static_cast<size_t>(batch) * 6 * sizeof(float);
        float *matrix_host = reinterpret_cast<float *>(workspace->pinnedData(matrix_bytes));
        float *matrix_gpu = reinterpret_cast<float *>(workspace->deviceData(matrix_bytes));
        std::vector<video_pipeline::cuda::AffineMatrix> affines(batch);

        // Fill the complete pinned buffer before the asynchronous copy. Reusing one pinned
        // matrix per frame lets the CPU overwrite DMA source memory before the copy completes.
        for (int i = 0; i < batch; ++i) {
            auto &frame = batch_data->batch_data[i];
            const auto &image = *frame->GPU_IMAGE;
            affines[i].compute(image.width(), image.height(), dst_width, dst_height);
            frame->CUDA_AFFINMATRIX = affines[i];
            std::copy_n(affines[i].d2i, 6, matrix_host + static_cast<size_t>(i) * 6);
        }
        checkCudaRuntime(cudaMemcpyAsync(matrix_gpu, matrix_host, matrix_bytes,
                                         cudaMemcpyHostToDevice, stream));

        for (int i = 0; i < batch; ++i) {
            auto &frame = batch_data->batch_data[i];
            const auto &image = *frame->GPU_IMAGE;
            int src_width = image.width();
            int src_height = image.height();

            auto image_norm = image_norm_for_format(norm, image.format());
            double ratio = std::min(static_cast<double>(dst_height) / src_height,
                                    static_cast<double>(dst_width) / src_width);
            int resized_width = static_cast<int>(std::round(src_width * ratio));
            int resized_height = static_cast<int>(std::round(src_height * ratio));
            int pad_left = (dst_width - resized_width) / 2;
            int pad_top = (dst_height - resized_height) / 2;

            bool area_downscale = interpolation == video_pipeline::cuda::InterpolationFlags::INTER_AREA &&
                                  resized_width <= src_width && resized_height <= src_height;
            if (area_downscale) {
                if (!area_table.data || !area_table.meta || area_table.src_width != src_width ||
                    area_table.src_height != src_height || area_table.dst_width != resized_width ||
                    area_table.dst_height != resized_height) {
                    return false;
                }
                const auto &meta = *area_table.meta;
                const auto *table = area_table.data;
                video_pipeline::cuda::resizeAreaPadToTensorWithTableInvoker(
                    image, static_cast<int>(frame->YUV_CONVERSION_PROFILE), output, i,
                    resized_width, resized_height, pad_left, pad_top,
                    reinterpret_cast<const int *>(table + meta.x_offsets),
                    reinterpret_cast<const int *>(table + meta.x_indices),
                    reinterpret_cast<const float *>(table + meta.x_weights),
                    reinterpret_cast<const int *>(table + meta.y_offsets),
                    reinterpret_cast<const int *>(table + meta.y_indices),
                    reinterpret_cast<const float *>(table + meta.y_weights),
                    padding_value, image_norm);
                continue;
            }

            auto effective_interpolation = interpolation == video_pipeline::cuda::InterpolationFlags::INTER_AREA
                                               ? video_pipeline::cuda::InterpolationFlags::INTER_LINEAR
                                               : interpolation;
            video_pipeline::cuda::warpAffineToTensorInvoker(
                image, static_cast<int>(frame->YUV_CONVERSION_PROFILE), output, i,
                matrix_gpu + static_cast<size_t>(i) * 6, padding_value, image_norm,
                effective_interpolation);
        }
        return true;
    }

    bool all_nv12 = std::all_of(
        batch_data->batch_data.begin(), batch_data->batch_data.end(),
        [](const video_pipeline::graph::BaseData::ptr &frame) { return has_nv12_image(frame); });
    if (!all_nv12) {
        return false;
    }

    if (interpolation == video_pipeline::cuda::InterpolationFlags::INTER_AREA) {
        for (int i = 0; i < batch; ++i) {
            auto &frame = batch_data->batch_data[i];
            const auto &image = *frame->GPU_IMAGE;
            int src_width = image.width();
            int src_height = image.height();
            double ratio = std::min(static_cast<double>(dst_height) / src_height,
                                    static_cast<double>(dst_width) / src_width);
            int resized_width = static_cast<int>(std::round(src_width * ratio));
            int resized_height = static_cast<int>(std::round(src_height * ratio));
            int pad_left = (dst_width - resized_width) / 2;
            int pad_top = (dst_height - resized_height) / 2;
            if (!area_table.data || !area_table.meta || area_table.src_width != src_width ||
                area_table.src_height != src_height || area_table.dst_width != resized_width ||
                area_table.dst_height != resized_height) {
                return false;
            }

            video_pipeline::cuda::AffineMatrix affine;
            affine.compute(src_width, src_height, dst_width, dst_height);
            frame->CUDA_AFFINMATRIX = affine;

            const auto &meta = *area_table.meta;
            const auto *table = area_table.data;
            video_pipeline::cuda::resizeAreaPadToTensorWithTableInvoker(
                image, static_cast<int>(frame->YUV_CONVERSION_PROFILE), output, i,
                resized_width, resized_height, pad_left, pad_top,
                reinterpret_cast<const int *>(table + meta.x_offsets),
                reinterpret_cast<const int *>(table + meta.x_indices),
                reinterpret_cast<const float *>(table + meta.x_weights),
                reinterpret_cast<const int *>(table + meta.y_offsets),
                reinterpret_cast<const int *>(table + meta.y_indices),
                reinterpret_cast<const float *>(table + meta.y_weights),
                padding_value, norm);
        }
        return true;
    }

    std::vector<WarpAffineJob> jobs;
    jobs.reserve(batch);
    for (int i = 0; i < batch; ++i) {
        auto &frame = batch_data->batch_data[i];
        const auto &image = *frame->GPU_IMAGE;
        int src_width = image.width();
        int src_height = image.height();

        video_pipeline::cuda::AffineMatrix affine;
        affine.compute(src_width, src_height, dst_width, dst_height);
        frame->CUDA_AFFINMATRIX = affine;
        WarpAffineJob job;
        job.image = frame->GPU_IMAGE;
        job.conversion_profile = frame->YUV_CONVERSION_PROFILE;
        std::copy_n(affine.d2i, 6, job.inverse_matrix.begin());
        jobs.emplace_back(std::move(job));
    }

    return warp_affine_nv12_to_tensor_batch(
        jobs, output, workspace, dst_width, dst_height, padding_value, norm, interpolation);
}

CropBounds expand_crop_bounds(const video_pipeline::graph::BaseData::ptr &data,
                              const DetectBox &box,
                              float expand_ratio) {
    int imgw = std::max(1, data->GPU_IMAGE ? data->GPU_IMAGE->width() : data->FRAME_WIDTH);
    int imgh = std::max(1, data->GPU_IMAGE ? data->GPU_IMAGE->height() : data->FRAME_HEIGHT);

    int xmin = std::max(0, std::min(static_cast<int>(box.left), imgw - 1));
    int ymin = std::max(0, std::min(static_cast<int>(box.top), imgh - 1));
    int xmax = std::max(0, std::min(static_cast<int>(box.right), imgw - 1));
    int ymax = std::max(0, std::min(static_cast<int>(box.bottom), imgh - 1));
    if (xmax <= xmin) {
        xmax = std::min(imgw - 1, xmin + 1);
    }
    if (ymax <= ymin) {
        ymax = std::min(imgh - 1, ymin + 1);
    }

    float h_half = static_cast<float>(ymax - ymin) * (1.f + expand_ratio) * 0.5f;
    float w_half = static_cast<float>(xmax - xmin) * (1.f + expand_ratio) * 0.5f;
    if (h_half > w_half * 4.f / 3.f) {
        w_half = h_half * 0.75f;
    }

    float center_y = (static_cast<float>(ymin) + static_cast<float>(ymax)) * 0.5f;
    float center_x = (static_cast<float>(xmin) + static_cast<float>(xmax)) * 0.5f;

    CropBounds crop;
    crop.top = std::max(0, static_cast<int>(center_y - h_half));
    crop.bottom = std::min(imgh - 1, static_cast<int>(center_y + h_half));
    crop.left = std::max(0, static_cast<int>(center_x - w_half));
    crop.right = std::min(imgw - 1, static_cast<int>(center_x + w_half));
    if (crop.right <= crop.left) {
        crop.right = std::min(imgw, crop.left + 1);
    }
    if (crop.bottom <= crop.top) {
        crop.bottom = std::min(imgh, crop.top + 1);
    }
    return crop;
}

static void resize_color_roi_to_tensor_opencv(const video_pipeline::graph::GpuImage &image,
                                              const CropBounds &crop,
                                              int valid_dst_width,
                                              int valid_dst_height,
                                              video_pipeline::graph::GpuTensor &output,
                                              int output_index,
                                              int dst_width,
                                              int dst_height,
                                              uint8_t const_value,
                                              const video_pipeline::cuda::Norm &norm,
                                              cudaStream_t stream,
                                              const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
                                              bool normalized_padding,
                                              bool transpose_source) {
    int logical_src_width = transpose_source ? crop.height() : crop.width();
    int logical_src_height = transpose_source ? crop.width() : crop.height();
    auto table = video_pipeline::cuda::opencvResizeLinearTableMeta(valid_dst_width, valid_dst_height);

    auto *host = reinterpret_cast<uint8_t *>(workspace->pinnedData(table.bytes));
    auto *device = reinterpret_cast<uint8_t *>(workspace->deviceData(table.bytes));
    auto *xofs_h = reinterpret_cast<int *>(host + table.xofs);
    auto *alpha_h = reinterpret_cast<short *>(host + table.alpha);
    auto *yofs_h = reinterpret_cast<int *>(host + table.yofs);
    auto *beta_h = reinterpret_cast<short *>(host + table.beta);
    video_pipeline::cuda::buildOpenCVResizeLinearTable(logical_src_width, logical_src_height,
                                       valid_dst_width, valid_dst_height,
                                       xofs_h, alpha_h, yofs_h, beta_h);
    checkCudaRuntime(cudaMemcpyAsync(device, host, table.bytes, cudaMemcpyHostToDevice, stream));

    video_pipeline::cuda::resizePadRGBToTensorWithTableInvoker(image, crop.left, crop.top,
                                               crop.width(), crop.height(), output, output_index,
                                               valid_dst_width, valid_dst_height,
                                               reinterpret_cast<int *>(device + table.xofs),
                                               reinterpret_cast<short *>(device + table.alpha),
                                               reinterpret_cast<int *>(device + table.yofs),
                                               reinterpret_cast<short *>(device + table.beta),
                                               const_value, norm, normalized_padding,
                                               transpose_source);
    checkCudaRuntime(cudaGetLastError());
    checkCudaRuntime(cudaStreamSynchronize(stream));
}

static void resize_color_roi_to_tensor_opencv(const video_pipeline::graph::GpuImage &image,
                                              const CropBounds &crop,
                                              video_pipeline::graph::GpuTensor &output,
                                              int output_index,
                                              int dst_width,
                                              int dst_height,
                                              const video_pipeline::cuda::Norm &norm,
                                              cudaStream_t stream,
                                              const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
                                              bool transpose_source) {
    resize_color_roi_to_tensor_opencv(image, crop, dst_width, dst_height, output, output_index,
                                      dst_width, dst_height, 0, norm, stream, workspace, false,
                                      transpose_source);
}

static void resize_color_roi_to_tensor_opencv_cuda(
    const video_pipeline::graph::GpuImage &image,
    const CropBounds &crop,
    int valid_dst_width,
    int valid_dst_height,
    video_pipeline::graph::GpuTensor &output,
    int output_index,
    int dst_width,
    int dst_height,
    uint8_t const_value,
    const video_pipeline::cuda::Norm &norm,
    cudaStream_t stream,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> & /*workspace*/,
    bool normalized_padding,
    video_pipeline::cuda::InterpolationFlags interpolation) {
    video_pipeline::cuda::resizePadRGBToTensorOpenCVCudaInvoker(
        image, crop.left, crop.top, crop.width(), crop.height(), output, output_index,
        valid_dst_width, valid_dst_height, const_value, norm, normalized_padding, interpolation);
    checkCudaRuntime(cudaGetLastError());
    checkCudaRuntime(cudaStreamSynchronize(stream));
}

static void resize_color_roi_to_tensor_opencv_cuda(
    const video_pipeline::graph::GpuImage &image,
    const CropBounds &crop,
    video_pipeline::graph::GpuTensor &output,
    int output_index,
    int dst_width,
    int dst_height,
    const video_pipeline::cuda::Norm &norm,
    cudaStream_t stream,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
    video_pipeline::cuda::InterpolationFlags interpolation) {
    resize_color_roi_to_tensor_opencv_cuda(image, crop, dst_width, dst_height, output, output_index,
                                           dst_width, dst_height, 0, norm, stream, workspace, false,
                                           interpolation);
}

static bool warp_affine_to_tensor_batch(
    const std::vector<WarpAffineJob> &jobs,
    video_pipeline::graph::GpuTensor &output,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
    int dst_width,
    int dst_height,
    uint8_t const_value,
    const video_pipeline::cuda::Norm &norm,
    video_pipeline::cuda::InterpolationFlags interpolation) {
    return warp_affine_nv12_to_tensor_batch(
        jobs, output, workspace, dst_width, dst_height, const_value, norm, interpolation);
}

static bool resize_rois_to_tensor_opencv(
    const std::vector<ResizeJob> &jobs,
    video_pipeline::graph::GpuTensor &output,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
    int dst_width,
    int dst_height,
    uint8_t const_value,
    const video_pipeline::cuda::Norm &norm,
    bool normalized_padding) {
    if (jobs.empty() || !jobs.front().image) {
        return false;
    }
    bool color_image = jobs.front().image->format() == video_pipeline::graph::GpuPixelFormat::RGB8 ||
                       jobs.front().image->format() == video_pipeline::graph::GpuPixelFormat::BGR8;
    for (const auto &job : jobs) {
        if (!job.image) {
            return false;
        }
        bool job_is_color = job.image->format() == video_pipeline::graph::GpuPixelFormat::RGB8 ||
                            job.image->format() == video_pipeline::graph::GpuPixelFormat::BGR8;
        if (job_is_color != color_image) {
            return false;
        }
    }
    if (!color_image) {
        return resize_nv12_rois_to_tensor_opencv(
            jobs, output, workspace, dst_width, dst_height,
            const_value, norm, normalized_padding);
    }

    auto stream = output.stream();
    if (!workspace || !stream) {
        return false;
    }
    for (int i = 0; i < static_cast<int>(jobs.size()); ++i) {
        const auto &job = jobs[i];
        resize_color_roi_to_tensor_opencv(
            *job.image, job.crop, job.valid_dst_width, job.valid_dst_height,
            output, i, dst_width, dst_height, const_value, norm,
            stream, workspace, normalized_padding, job.transpose_source);
    }
    return true;
}


bool resize_to_tensor_batch(
    const std::vector<ResizeJob> &jobs,
    video_pipeline::graph::GpuTensor &output,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
    const ResizeOptions &options) {
    if (jobs.empty() || !jobs.front().image || !workspace || options.output_index != 0) {
        return false;
    }
    bool color_image = jobs.front().image->format() == video_pipeline::graph::GpuPixelFormat::RGB8 ||
                       jobs.front().image->format() == video_pipeline::graph::GpuPixelFormat::BGR8;
    bool all_use_crop = true;
    for (const auto &job : jobs) {
        if (!job.image) {
            return false;
        }
        bool job_is_color = job.image->format() == video_pipeline::graph::GpuPixelFormat::RGB8 ||
                            job.image->format() == video_pipeline::graph::GpuPixelFormat::BGR8;
        if (job_is_color != color_image) {
            return false;
        }
        all_use_crop = all_use_crop && job.use_crop;
    }

    if (color_image) {
        for (int i = 0; i < static_cast<int>(jobs.size()); ++i) {
            auto job_options = options;
            job_options.output_index = i;
            job_options.use_crop = jobs[i].use_crop;
            job_options.crop = jobs[i].crop;
            job_options.valid_dst_width = jobs[i].valid_dst_width;
            job_options.valid_dst_height = jobs[i].valid_dst_height;
            job_options.transpose_source = jobs[i].transpose_source;
            if (!resize_to_tensor(*jobs[i].image, static_cast<int>(jobs[i].conversion_profile),
                                  output, workspace, job_options)) {
                return false;
            }
        }
        return true;
    }
    if (!jobs.front().image->isNv12()) {
        return false;
    }
    if (all_use_crop && options.interpolation == video_pipeline::cuda::InterpolationFlags::INTER_LINEAR) {
        return resize_rois_to_tensor_opencv(
            jobs, output, workspace, options.dst_width, options.dst_height,
            options.padding_value, options.norm, options.normalized_padding);
    }

    std::vector<WarpAffineJob> affine_jobs;
    affine_jobs.reserve(jobs.size());
    for (const auto &job : jobs) {
        video_pipeline::cuda::AffineMatrix affine;
        if (job.use_crop) {
            float sx = static_cast<float>(job.crop.width()) / options.dst_width;
            float sy = static_cast<float>(job.crop.height()) / options.dst_height;
            affine.d2i[0] = sx;
            affine.d2i[1] = 0.f;
            affine.d2i[2] = static_cast<float>(job.crop.left) + 0.5f * sx - 0.5f;
            affine.d2i[3] = 0.f;
            affine.d2i[4] = sy;
            affine.d2i[5] = static_cast<float>(job.crop.top) + 0.5f * sy - 0.5f;
        } else if (options.mode == ResizeMode::Letterbox) {
            affine.compute(job.image->width(), job.image->height(),
                           options.dst_width, options.dst_height);
        } else {
            float sx = static_cast<float>(options.dst_width) / job.image->width();
            float sy = static_cast<float>(options.dst_height) / job.image->height();
            affine.d2i[0] = 1.f / sx;
            affine.d2i[1] = 0.f;
            affine.d2i[2] = 0.5f / sx - 0.5f;
            affine.d2i[3] = 0.f;
            affine.d2i[4] = 1.f / sy;
            affine.d2i[5] = 0.5f / sy - 0.5f;
        }
        WarpAffineJob affine_job;
        affine_job.image = job.image;
        affine_job.conversion_profile = job.conversion_profile;
        std::copy_n(affine.d2i, 6, affine_job.inverse_matrix.begin());
        affine_jobs.emplace_back(std::move(affine_job));
    }
    auto interpolation = options.interpolation == video_pipeline::cuda::InterpolationFlags::INTER_AREA
                             ? video_pipeline::cuda::InterpolationFlags::INTER_LINEAR
                             : options.interpolation;
    return warp_affine_to_tensor_batch(
        affine_jobs, output, workspace, options.dst_width, options.dst_height,
        options.padding_value, options.norm, interpolation);
}

bool resize_to_tensor(
    const video_pipeline::graph::GpuImage &image,
    int conversion_profile,
    video_pipeline::graph::GpuTensor &output,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
    const ResizeOptions &options,
    video_pipeline::cuda::AffineMatrix *affine_output) {
    int output_index = options.output_index;
    int dst_width = options.dst_width;
    int dst_height = options.dst_height;
    auto resize_mode = options.mode;
    auto interpolation = options.interpolation;
    uint8_t padding_value = options.padding_value;
    const auto &norm = options.norm;
    auto stream = output.stream();
    video_pipeline::cuda::AffineMatrix affine;
    if (dst_width <= 0 || dst_height <= 0 || !workspace || !stream) {
        return false;
    }
    bool color_image = image.format() == video_pipeline::graph::GpuPixelFormat::RGB8 ||
                       image.format() == video_pipeline::graph::GpuPixelFormat::BGR8;
    if (!color_image && !image.isNv12()) {
        return false;
    }

    if (options.use_crop) {
        int valid_width = options.valid_dst_width > 0 ? options.valid_dst_width : dst_width;
        int valid_height = options.valid_dst_height > 0 ? options.valid_dst_height : dst_height;
        if (color_image) {
            if (interpolation == video_pipeline::cuda::InterpolationFlags::INTER_CUBIC) {
                resize_color_roi_to_tensor_opencv_cuda(
                    image, options.crop, valid_width, valid_height, output, output_index,
                    dst_width, dst_height, padding_value, norm, stream, workspace,
                    options.normalized_padding, interpolation);
            } else {
                resize_color_roi_to_tensor_opencv(
                    image, options.crop, valid_width, valid_height, output, output_index,
                    dst_width, dst_height, padding_value, norm, stream, workspace,
                    options.normalized_padding, options.transpose_source);
            }
            return true;
        }
        if (options.transpose_source) {
            return false;
        }

        float sx = static_cast<float>(options.crop.width()) / dst_width;
        float sy = static_cast<float>(options.crop.height()) / dst_height;
        affine.d2i[0] = sx;
        affine.d2i[1] = 0.f;
        affine.d2i[2] = static_cast<float>(options.crop.left) + 0.5f * sx - 0.5f;
        affine.d2i[3] = 0.f;
        affine.d2i[4] = sy;
        affine.d2i[5] = static_cast<float>(options.crop.top) + 0.5f * sy - 0.5f;
        if (affine_output) {
            *affine_output = affine;
        }
        constexpr size_t matrix_bytes = 6 * sizeof(float);
        auto *matrix_host = reinterpret_cast<float *>(workspace->pinnedData(matrix_bytes));
        auto *matrix_device = reinterpret_cast<float *>(workspace->deviceData(matrix_bytes));
        std::memcpy(matrix_host, affine.d2i, matrix_bytes);
        checkCudaRuntime(cudaMemcpyAsync(
            matrix_device, matrix_host, matrix_bytes, cudaMemcpyHostToDevice, stream));
        video_pipeline::cuda::warpAffineToTensorInvoker(
            image, conversion_profile, output, output_index, matrix_device,
            padding_value, norm, interpolation);
        return true;
    }

    int src_width = image.width();
    int src_height = image.height();
    int resized_width = dst_width;
    int resized_height = dst_height;
    int pad_left = 0;
    int pad_top = 0;
    if (resize_mode == ResizeMode::Letterbox) {
        double scale = std::min(static_cast<double>(dst_width) / src_width,
                                static_cast<double>(dst_height) / src_height);
        resized_width = std::max(1, static_cast<int>(std::nearbyint(src_width * scale)));
        resized_height = std::max(1, static_cast<int>(std::nearbyint(src_height * scale)));
        pad_left = static_cast<int>(
            std::nearbyint((dst_width - resized_width) * 0.5 - 0.1));
        pad_top = static_cast<int>(
            std::nearbyint((dst_height - resized_height) * 0.5 - 0.1));
        affine.compute(src_width, src_height, dst_width, dst_height);
    } else if (resize_mode == ResizeMode::Stretch) {
        float sx = static_cast<float>(dst_width) / src_width;
        float sy = static_cast<float>(dst_height) / src_height;
        affine.i2d[0] = sx;
        affine.i2d[1] = 0.f;
        affine.i2d[2] = sx * 0.5f - 0.5f;
        affine.i2d[3] = 0.f;
        affine.i2d[4] = sy;
        affine.i2d[5] = sy * 0.5f - 0.5f;
        affine.d2i[0] = 1.f / sx;
        affine.d2i[1] = 0.f;
        affine.d2i[2] = 0.5f / sx - 0.5f;
        affine.d2i[3] = 0.f;
        affine.d2i[4] = 1.f / sy;
        affine.d2i[5] = 0.5f / sy - 0.5f;
    } else {
        return false;
    }
    if (affine_output) {
        *affine_output = affine;
    }

    auto image_norm = image_norm_for_format(norm, image.format());
    bool area_downscale = interpolation == video_pipeline::cuda::InterpolationFlags::INTER_AREA &&
                          resized_width <= src_width && resized_height <= src_height;
    if (area_downscale) {
        auto table = video_pipeline::cuda::opencvResizeAreaTableMeta(
            src_width, src_height, resized_width, resized_height);
        auto *host = reinterpret_cast<uint8_t *>(workspace->pinnedData(table.bytes));
        auto *device = reinterpret_cast<uint8_t *>(workspace->deviceData(table.bytes));
        video_pipeline::cuda::buildOpenCVResizeAreaTable(
            src_width, src_height, resized_width, resized_height,
            reinterpret_cast<int *>(host + table.x_offsets),
            reinterpret_cast<int *>(host + table.x_indices),
            reinterpret_cast<float *>(host + table.x_weights),
            reinterpret_cast<int *>(host + table.y_offsets),
            reinterpret_cast<int *>(host + table.y_indices),
            reinterpret_cast<float *>(host + table.y_weights));
        checkCudaRuntime(cudaMemcpyAsync(
            device, host, table.bytes, cudaMemcpyHostToDevice, stream));
        video_pipeline::cuda::resizeAreaPadToTensorWithTableInvoker(
            image, conversion_profile, output, output_index,
            resized_width, resized_height, pad_left, pad_top,
            reinterpret_cast<const int *>(device + table.x_offsets),
            reinterpret_cast<const int *>(device + table.x_indices),
            reinterpret_cast<const float *>(device + table.x_weights),
            reinterpret_cast<const int *>(device + table.y_offsets),
            reinterpret_cast<const int *>(device + table.y_indices),
            reinterpret_cast<const float *>(device + table.y_weights),
            padding_value, image_norm);
        return true;
    }
    if (interpolation == video_pipeline::cuda::InterpolationFlags::INTER_AREA) {
        interpolation = video_pipeline::cuda::InterpolationFlags::INTER_LINEAR;
    }

    if (color_image && resize_mode == ResizeMode::Letterbox &&
        interpolation == video_pipeline::cuda::InterpolationFlags::INTER_LINEAR) {
        auto table = video_pipeline::cuda::opencvResizeLinearTableMeta(resized_width, resized_height);
        auto *host = reinterpret_cast<uint8_t *>(workspace->pinnedData(table.bytes));
        auto *device = reinterpret_cast<uint8_t *>(workspace->deviceData(table.bytes));
        video_pipeline::cuda::buildOpenCVResizeLinearTable(
            src_width, src_height, resized_width, resized_height,
            reinterpret_cast<int *>(host + table.xofs),
            reinterpret_cast<short *>(host + table.alpha),
            reinterpret_cast<int *>(host + table.yofs),
            reinterpret_cast<short *>(host + table.beta));
        checkCudaRuntime(cudaMemcpyAsync(
            device, host, table.bytes, cudaMemcpyHostToDevice, stream));
        video_pipeline::cuda::resizePadRGBToTensorWithTableInvoker(
            image, 0, 0, src_width, src_height, output, output_index,
            resized_width, resized_height,
            reinterpret_cast<int *>(device + table.xofs),
            reinterpret_cast<short *>(device + table.alpha),
            reinterpret_cast<int *>(device + table.yofs),
            reinterpret_cast<short *>(device + table.beta),
            padding_value, image_norm, false, false, pad_left, pad_top);
        return true;
    }

    if (color_image && resize_mode == ResizeMode::Stretch &&
        interpolation == video_pipeline::cuda::InterpolationFlags::INTER_CUBIC) {
        resize_cubic_color_to_tensor(
            image, output, output_index, dst_width, dst_height,
            padding_value, image_norm, stream, workspace);
        return true;
    }

    constexpr size_t matrix_bytes = 6 * sizeof(float);
    auto *matrix_host = reinterpret_cast<float *>(workspace->pinnedData(matrix_bytes));
    auto *matrix_device = reinterpret_cast<float *>(workspace->deviceData(matrix_bytes));
    std::memcpy(matrix_host, affine.d2i, matrix_bytes);
    checkCudaRuntime(cudaMemcpyAsync(
        matrix_device, matrix_host, matrix_bytes, cudaMemcpyHostToDevice, stream));
    video_pipeline::cuda::warpAffineToTensorInvoker(
        image, conversion_profile, output, output_index, matrix_device,
        padding_value, image_norm, interpolation);
    return true;
}

}  // namespace video_pipeline::infer
