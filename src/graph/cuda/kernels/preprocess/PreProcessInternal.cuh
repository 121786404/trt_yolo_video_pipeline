#pragma once

#include "PreProcess.cuh"
#include "graph/cuda/tools/cuda_tools.h"

#include <cmath>

#include "graph/cuda/kernels/common/PreProcessMath.cuh"

#include <cuda_runtime.h>
#include <cstddef>

namespace video_pipeline::cuda {

static __device__ __forceinline__ void store_tensor_pixel(float *dst,
                                                          int    dst_width,
                                                          int    dst_height,
                                                          int    dx,
                                                          int    dy,
                                                          Norm   norm,
                                                          float  c0,
                                                          float  c1,
                                                          float  c2) {
    if (norm.channel_type == ChannelType::Invert) {
        float tmp = c2;
        c2        = c0;
        c0        = tmp;
    }
    if (norm.type == NormType::MeanStd) {
        c0 = (c0 * norm.alpha - norm.mean[0]) / norm.std[0];
        c1 = (c1 * norm.alpha - norm.mean[1]) / norm.std[1];
        c2 = (c2 * norm.alpha - norm.mean[2]) / norm.std[2];
    } else if (norm.type == NormType::AlphaBeta) {
        c0 = c0 * norm.alpha + norm.beta;
        c1 = c1 * norm.alpha + norm.beta;
        c2 = c2 * norm.alpha + norm.beta;
    }

    int    area    = dst_width * dst_height;
    float *pdst_c0 = dst + dy * dst_width + dx;
    float *pdst_c1 = pdst_c0 + area;
    float *pdst_c2 = pdst_c1 + area;
    *pdst_c0       = c0;
    *pdst_c1       = c1;
    *pdst_c2       = c2;
}

static inline dim3 nv12_tensor_block_2d() {
    return dim3(64, 4, 1);
}

static inline dim3 nv12_tensor_grid_2d(int width, int height, int batch = 1) {
    dim3 block = nv12_tensor_block_2d();
    return dim3((width + block.x - 1) / block.x,
                (height + block.y - 1) / block.y, batch);
}

constexpr int kInterResizeCoefBits = 11;
constexpr int kCastBits            = kInterResizeCoefBits << 1;

template <typename T>
static __inline__ __device__ T limit(T value, T low, T high) {
    return value < low ? low : (value > high ? high : value);
}

static __inline__ __device__ int resize_cast(int value) {
    return (value + (1 << (kCastBits - 1))) >> kCastBits;
}

struct ResizeTableMeta {
    size_t xofs{};
    size_t alpha{};
    size_t yofs{};
    size_t beta{};
    size_t bytes{};
};

struct PerspectiveMatrix {
    float values[9]{};
};

size_t opencvPerspectiveCubicTableBytes();
void buildOpenCVPerspectiveCubicTable(short *table);

ResizeTableMeta opencvResizeLinearTableMeta(int dst_width, int dst_height);
void buildOpenCVResizeLinearTable(int src_width, int src_height,
                                  int dst_width, int dst_height,
                                  int *xofs, short *alpha,
                                  int *yofs, short *beta);

struct NV12BatchMetaOffsets {
    size_t y{};
    size_t uv{};
    size_t matrices{};
    size_t linesizes{};
    size_t src_widths{};
    size_t src_heights{};
    size_t conversion_profiles{};
};

struct NV12ResizeBatchOffsets {
    size_t y{};
    size_t uv{};
    size_t linesizes{};
    size_t src_widths{};
    size_t src_heights{};
    size_t conversion_profiles{};
    size_t crop_lefts{};
    size_t crop_tops{};
    size_t crop_widths{};
    size_t crop_heights{};
    size_t valid_dst_widths{};
    size_t valid_dst_heights{};
    size_t transpose_sources{};
    size_t xofs{};
    size_t alpha{};
    size_t yofs{};
    size_t beta{};
};

void resizePadRGBToTensorWithTableInvoker(
    const video_pipeline::graph::GpuImage &image,
    int crop_left, int crop_top, int crop_width, int crop_height,
    video_pipeline::graph::GpuTensor &output, int output_index,
    int valid_dst_width, int valid_dst_height,
    const int *xofs, const short *alpha, const int *yofs, const short *beta,
    uint8_t const_value, const Norm &norm,
    bool normalized_padding = false, bool transpose_source = false,
    int pad_left = 0, int pad_top = 0);

void resizePadRGBToTensorOpenCVCudaInvoker(
    const video_pipeline::graph::GpuImage &image,
    int crop_left, int crop_top, int crop_width, int crop_height,
    video_pipeline::graph::GpuTensor &output, int output_index,
    int valid_dst_width, int valid_dst_height,
    uint8_t const_value, const Norm &norm,
    bool normalized_padding = false,
    InterpolationFlags interpolation = InterpolationFlags::INTER_LINEAR);

void resizeCubicRGBToTensorWithTableInvoker(
    const video_pipeline::graph::GpuImage &image,
    video_pipeline::graph::GpuTensor &output, int output_index,
    const int *xofs, const float *alpha, const int *yofs, const float *beta,
    uint8_t const_value, const Norm &norm);

void warpPerspectiveBGRInvoker(
    const video_pipeline::graph::GpuImage &source,
    video_pipeline::graph::GpuImage &destination,
    const PerspectiveMatrix &inverse_matrix,
    const short *cubic_table, bool rotate_ccw, cudaStream_t stream,
    InterpolationFlags interpolation = InterpolationFlags::INTER_LINEAR,
    BorderTypes border_mode = BorderTypes::BORDER_CONSTANT,
    uint8_t border_value = 0);

void warpPerspectiveNV12ToTensorInvoker(
    const video_pipeline::graph::GpuImage &image, int conversion_profile,
    video_pipeline::graph::GpuTensor &output, int output_index,
    int valid_dst_width, int rectified_width, int rectified_height,
    const PerspectiveMatrix &inverse_matrix,
    const short *cubic_table, bool rotate_ccw, const Norm &norm,
    InterpolationFlags interpolation = InterpolationFlags::INTER_LINEAR,
    BorderTypes border_mode = BorderTypes::BORDER_CONSTANT,
    uint8_t border_value = 0);

void warpAffineNV12ToTensorBatchInvoker(
    int batch, const uint8_t *host_base, const uint8_t *device_base,
    const NV12BatchMetaOffsets &offsets, video_pipeline::graph::GpuTensor &output,
    uint8_t const_value, const Norm &norm,
    InterpolationFlags interpolation = InterpolationFlags::INTER_LINEAR);

void resizeNV12RoiToTensorWithTableBatchInvoker(
    int batch, const uint8_t *device_base,
    const NV12ResizeBatchOffsets &offsets, video_pipeline::graph::GpuTensor &output,
    uint8_t const_value, const Norm &norm,
    bool normalized_padding = false);

}  // namespace video_pipeline::cuda
