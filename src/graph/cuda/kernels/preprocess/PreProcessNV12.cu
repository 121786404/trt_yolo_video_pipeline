//
// NV12 preprocess kernels.
//

#include "PreProcessInternal.cuh"
#include "graph/cuda/kernels/common/NV12ColorConvert.cuh"
#include "graph/cuda/kernels/common/PerspectiveTransform.cuh"

namespace video_pipeline::cuda {

namespace detail {

void warpAffineBGRToTensor(const video_pipeline::graph::GpuImage &image,
                           video_pipeline::graph::GpuTensor      &output,
                           int                       output_index,
                           float                    *matrix_2_3,
                           uint8_t                   const_value,
                           const Norm               &norm,
                           InterpolationFlags        interpolation,
                           int                       valid_dst_width,
                           int                       valid_dst_height,
                           bool                      clamp_border,
                           bool                      normalized_padding);

void resizeAreaPadBGRToTensorWithTable(const video_pipeline::graph::GpuImage &image,
                                       video_pipeline::graph::GpuTensor      &output,
                                       int                       output_index,
                                       int                       resized_width,
                                       int                       resized_height,
                                       int                       pad_left,
                                       int                       pad_top,
                                       const int                *x_offsets,
                                       const int                *x_indices,
                                       const float              *x_weights,
                                       const int                *y_offsets,
                                       const int                *y_indices,
                                       const float              *y_weights,
                                       uint8_t                   const_value,
                                       const Norm               &norm);

}  // namespace detail

// Values mirror video_pipeline::graph::YuvConversionProfile without coupling CUDA kernels to graph headers.
constexpr int kYuvConversionFullLibswscale    = 0;
constexpr int kYuvConversionFullLibjpeg       = 1;
constexpr int kYuvConversionLimitedLibswscale = 2;
constexpr int kYuvConversionLimitedOpenCV     = 3;

__global__ void resize_area_pad_nv12_to_tensor_table_kernel(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
    int            src_width,
    int            src_height,
    int            conversion_profile,
    float         *dst,
    int            dst_width,
    int            dst_height,
    int            resized_width,
    int            resized_height,
    int            pad_left,
    int            pad_top,
    const int     *x_offsets,
    const int     *x_indices,
    const float   *x_weights,
    const int     *y_offsets,
    const int     *y_indices,
    const float   *y_weights,
    uint8_t        const_value,
    Norm           norm,
    int            edge) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge) {
        return;
    }

    int dx = position % dst_width;
    int dy = position / dst_width;
    int rx = dx - pad_left;
    int ry = dy - pad_top;
    if (rx < 0 || rx >= resized_width || ry < 0 || ry >= resized_height) {
        store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm,
                           const_value, const_value, const_value);
        return;
    }

    float channels[3] = {0.0f, 0.0f, 0.0f};
    int y_begin = y_offsets[ry];
    int y_end   = y_offsets[ry + 1];
    int x_begin = x_offsets[rx];
    int x_end   = x_offsets[rx + 1];
    for (int yi = y_begin; yi < y_end; ++yi) {
        int sy = y_indices[yi];
        float beta = y_weights[yi];
        float horizontal[3] = {0.0f, 0.0f, 0.0f};
        for (int xi = x_begin; xi < x_end; ++xi) {
            int sx = x_indices[xi];
            float alpha = x_weights[xi];
            int b, g, r;
            if (conversion_profile == kYuvConversionFullLibjpeg) {
                sample_nv12_libjpeg_full_bgr_u8(y_plane, uv_plane, linesize, src_width,
                                         src_height, sx, sy, const_value, b, g, r);
            } else if (conversion_profile == kYuvConversionFullLibswscale) {
                sample_nv12_libswscale_full_bgr_u8(y_plane, uv_plane, linesize, src_width,
                                                   src_height, sx, sy, const_value, b, g, r);
            } else if (conversion_profile == kYuvConversionLimitedOpenCV) {
                sample_nv12_opencv_limited_bgr_u8(y_plane, uv_plane, linesize, src_width,
                                                  src_height, sx, sy, const_value, b, g, r);
            } else {
                sample_nv12_libswscale_limited_bgr_u8(y_plane, uv_plane, linesize, src_width,
                                            src_height, sx, sy, const_value, b, g, r);
            }
            horizontal[0] = __fadd_rn(horizontal[0], __fmul_rn(static_cast<float>(b), alpha));
            horizontal[1] = __fadd_rn(horizontal[1], __fmul_rn(static_cast<float>(g), alpha));
            horizontal[2] = __fadd_rn(horizontal[2], __fmul_rn(static_cast<float>(r), alpha));
        }
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            channels[c] = __fadd_rn(channels[c], __fmul_rn(horizontal[c], beta));
        }
    }

#pragma unroll
    for (int c = 0; c < 3; ++c) {
        channels[c] = static_cast<float>(max(0, min(255, __float2int_rn(channels[c]))));
    }
    store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm,
                       channels[0], channels[1], channels[2]);
}

static __device__ __forceinline__ void sample_nv12_bgr_u8(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
    int            src_width,
    int            src_height,
    int            conversion_profile,
    int            x,
    int            y,
    int            const_value,
    int           &b,
    int           &g,
    int           &r) {
    if (conversion_profile == kYuvConversionFullLibjpeg) {
        sample_nv12_libjpeg_full_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height,
                                x, y, const_value, b, g, r);
    } else if (conversion_profile == kYuvConversionFullLibswscale) {
        sample_nv12_libswscale_full_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height,
                                           x, y, const_value, b, g, r);
    } else if (conversion_profile == kYuvConversionLimitedOpenCV) {
        sample_nv12_opencv_limited_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height,
                                          x, y, const_value, b, g, r);
    } else {
        sample_nv12_libswscale_limited_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height,
                                   x, y, const_value, b, g, r);
    }
}

__global__ void resize_nv12_roi_to_tensor_table_batch_kernel(
    const uint8_t *const *y_planes,
    const uint8_t *const *uv_planes,
    const int            *linesizes,
    const int            *src_widths,
    const int            *src_heights,
    const int            *conversion_profiles,
    const int            *crop_lefts,
    const int            *crop_tops,
    const int            *crop_widths,
    const int            *crop_heights,
    const int            *valid_dst_widths,
    const int            *valid_dst_heights,
    const int            *transpose_sources,
    const int            *xofs,
    const short          *alpha,
    const int            *yofs,
    const short          *beta,
    float                *dst,
    int                   dst_width,
    int                   dst_height,
    uint8_t               const_value,
    Norm                  norm,
    bool                  normalized_padding,
    int                   edge) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge) {
        return;
    }

    int n = blockIdx.z;
    int dx = position % dst_width;
    int dy = position / dst_width;
    int area = dst_width * dst_height;
    float *dimg = dst + static_cast<size_t>(n) * 3 * area;
    if (dx >= valid_dst_widths[n] || dy >= valid_dst_heights[n]) {
        if (normalized_padding) {
            dimg[dy * dst_width + dx] = 0.0f;
            dimg[area + dy * dst_width + dx] = 0.0f;
            dimg[2 * area + dy * dst_width + dx] = 0.0f;
        } else {
            store_tensor_pixel(dimg, dst_width, dst_height, dx, dy, norm,
                               const_value, const_value, const_value);
        }
        return;
    }

    int sx = xofs[n * dst_width + dx];
    int sy = yofs[n * dst_height + dy];
    int sx0 = max(0, min(crop_widths[n] - 1, sx));
    int sx1 = max(0, min(crop_widths[n] - 1, sx + 1));
    int sy0 = max(0, min(crop_heights[n] - 1, sy));
    int sy1 = max(0, min(crop_heights[n] - 1, sy + 1));
    int ax0 = alpha[(n * dst_width + dx) * 2];
    int ax1 = alpha[(n * dst_width + dx) * 2 + 1];
    int ay0 = beta[(n * dst_height + dy) * 2];
    int ay1 = beta[(n * dst_height + dy) * 2 + 1];

    int x00, y00, x01, y01, x10, y10, x11, y11;
    if (transpose_sources[n]) {
        x00 = crop_lefts[n] + sy0;
        y00 = crop_tops[n] + sx0;
        x01 = crop_lefts[n] + sy0;
        y01 = crop_tops[n] + sx1;
        x10 = crop_lefts[n] + sy1;
        y10 = crop_tops[n] + sx0;
        x11 = crop_lefts[n] + sy1;
        y11 = crop_tops[n] + sx1;
    } else {
        x00 = crop_lefts[n] + sx0;
        y00 = crop_tops[n] + sy0;
        x01 = crop_lefts[n] + sx1;
        y01 = crop_tops[n] + sy0;
        x10 = crop_lefts[n] + sx0;
        y10 = crop_tops[n] + sy1;
        x11 = crop_lefts[n] + sx1;
        y11 = crop_tops[n] + sy1;
    }

    int p00[3], p01[3], p10[3], p11[3];
    sample_nv12_bgr_u8(y_planes[n], uv_planes[n], linesizes[n], src_widths[n],
                       src_heights[n], conversion_profiles[n], x00, y00, const_value,
                       p00[0], p00[1], p00[2]);
    sample_nv12_bgr_u8(y_planes[n], uv_planes[n], linesizes[n], src_widths[n],
                       src_heights[n], conversion_profiles[n], x01, y01, const_value,
                       p01[0], p01[1], p01[2]);
    sample_nv12_bgr_u8(y_planes[n], uv_planes[n], linesizes[n], src_widths[n],
                       src_heights[n], conversion_profiles[n], x10, y10, const_value,
                       p10[0], p10[1], p10[2]);
    sample_nv12_bgr_u8(y_planes[n], uv_planes[n], linesizes[n], src_widths[n],
                       src_heights[n], conversion_profiles[n], x11, y11, const_value,
                       p11[0], p11[1], p11[2]);

    float channels[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        int h0 = p00[c] * ax0 + p01[c] * ax1;
        int h1 = p10[c] * ax0 + p11[c] * ax1;
        int value = (((ay0 * (h0 >> 4)) >> 16) + ((ay1 * (h1 >> 4)) >> 16) + 2) >> 2;
        channels[c] = static_cast<float>(max(0, min(255, value)));
    }
    store_tensor_pixel(dimg, dst_width, dst_height, dx, dy, norm,
                       channels[0], channels[1], channels[2]);
}

// 融合核：NV12 → 模型输入 tensor。
// full-range(JPEG) 保持已有 YUV 空间插值；limited-range(video) 对齐 FFmpeg/OpenCV：
// 先按源像素 YUV→BGR，再在 BGR 空间做双线性，最后归一化 + CHW。
static __device__ __forceinline__ void nv12_to_tensor_noresize_libswscale_limited_pixel(const uint8_t *y_plane,
                                                                             const uint8_t *uv_plane,
                                                                             int            linesize,
                                                                             float         *dst,
                                                                             int            dst_width,
                                                                             int            dst_height,
                                                                             int            dx,
                                                                             int            dy,
                                                                             Norm           norm) {
    float Yv = y_plane[dy * linesize + dx];
    int   U, V;
    sample_nv12_chroma_pair_nearest(uv_plane, linesize, dst_width, dst_height, dx, dy, U, V);

    float c0, c1, c2;
    yuv_to_bgr_libswscale_limited_range(Yv, static_cast<float>(U), static_cast<float>(V), c0, c1, c2);
    store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm, c0, c1, c2);
}

static __device__ __forceinline__ void nv12_to_tensor_noresize_libjpeg_full_pixel(const uint8_t *y_plane,
                                                                                const uint8_t *uv_plane,
                                                                                int            linesize,
                                                                                float         *dst,
                                                                                int            dst_width,
                                                                                int            dst_height,
                                                                                int            dx,
                                                                                int            dy,
                                                                                Norm           norm) {
    float Yv = y_plane[dy * linesize + dx];
    float Uv = sample_nv12_libjpeg_chroma_fancy(uv_plane, linesize, dst_width, dst_height, dx, dy, 0);
    float Vv = sample_nv12_libjpeg_chroma_fancy(uv_plane, linesize, dst_width, dst_height, dx, dy, 1);

    float c0, c1, c2;
    yuv_to_bgr_libjpeg_full_range(Yv, Uv, Vv, c0, c1, c2);
    store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm, c0, c1, c2);
}

static __device__ __forceinline__ void nv12_to_tensor_noresize_libswscale_full_pixel(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
    float         *dst,
    int            dst_width,
    int            dst_height,
    int            dx,
    int            dy,
    Norm           norm) {
    int b, g, r;
    sample_nv12_libswscale_full_bgr_u8(
        y_plane, uv_plane, linesize, dst_width, dst_height, dx, dy, 0, b, g, r);
    store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm,
                       static_cast<float>(b), static_cast<float>(g), static_cast<float>(r));
}

static __device__ __forceinline__ void nv12_to_tensor_noresize_opencv_limited_pixel(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
    float         *dst,
    int            dst_width,
    int            dst_height,
    int            dx,
    int            dy,
    Norm           norm) {
    int b, g, r;
    sample_nv12_opencv_limited_bgr_u8(
        y_plane, uv_plane, linesize, dst_width, dst_height, dx, dy, 0, b, g, r);
    store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm,
                       static_cast<float>(b), static_cast<float>(g), static_cast<float>(r));
}

static __device__ __forceinline__ void warp_affine_nv12_to_tensor_pixel(const uint8_t      *y_plane,
                                                                        const uint8_t      *uv_plane,
                                                                        int                 linesize,
                                                                        int                 src_width,
                                                                        int                 src_height,
                                                                        int                 conversion_profile,
                                                                        float              *dst,
                                                                        int                 dst_width,
                                                                        int                 dst_height,
                                                                        uint8_t             const_value_st,
                                                                        const float        *matrix_2_3,
                                                                        Norm                norm,
                                                                        int                 dx,
                                                                        int                 dy,
                                                                        InterpolationFlags interpolation) {
    float m_x1 = matrix_2_3[0];
    float m_y1 = matrix_2_3[1];
    float m_z1 = matrix_2_3[2];
    float m_x2 = matrix_2_3[3];
    float m_y2 = matrix_2_3[4];
    float m_z2 = matrix_2_3[5];

    float src_x = m_x1 * dx + m_y1 * dy + m_z1;
    float src_y = m_x2 * dx + m_y2 * dy + m_z2;
    float c0, c1, c2;

    if (src_x <= -1 || src_x >= src_width || src_y <= -1 || src_y >= src_height) {
        c0 = const_value_st;
        c1 = const_value_st;
        c2 = const_value_st;
    } else if (conversion_profile == kYuvConversionFullLibjpeg) {
        if (interpolation == InterpolationFlags::INTER_CUBIC) {
            sample_nv12_libjpeg_full_bgr_cubic(
                y_plane, uv_plane, linesize, src_width, src_height, src_x, src_y, c0, c1, c2);
        } else {
            int X, Y;
            opencv_warp_affine_coord(m_x1, m_y1, m_z1, dx, dy, X);
            opencv_warp_affine_coord(m_x2, m_y2, m_z2, dx, dy, Y);
            sample_nv12_libjpeg_full_bgr_bilinear(
                y_plane, uv_plane, linesize, src_width, src_height, X, Y, const_value_st, c0, c1, c2);
        }
    } else if (conversion_profile == kYuvConversionFullLibswscale) {
        if (interpolation == InterpolationFlags::INTER_CUBIC) {
            sample_nv12_libswscale_full_bgr_cubic(
                y_plane, uv_plane, linesize, src_width, src_height, src_x, src_y, c0, c1, c2);
        } else {
            int X, Y;
            opencv_warp_affine_coord(m_x1, m_y1, m_z1, dx, dy, X);
            opencv_warp_affine_coord(m_x2, m_y2, m_z2, dx, dy, Y);
            sample_nv12_libswscale_full_bgr_bilinear(
                y_plane, uv_plane, linesize, src_width, src_height, X, Y, const_value_st, c0, c1, c2);
        }
    } else if (conversion_profile == kYuvConversionLimitedOpenCV) {
        if (interpolation == InterpolationFlags::INTER_CUBIC) {
            sample_nv12_opencv_limited_bgr_cubic(
                y_plane, uv_plane, linesize, src_width, src_height, src_x, src_y, c0, c1, c2);
        } else {
            int X, Y;
            opencv_warp_affine_coord(m_x1, m_y1, m_z1, dx, dy, X);
            opencv_warp_affine_coord(m_x2, m_y2, m_z2, dx, dy, Y);
            sample_nv12_opencv_limited_bgr_bilinear(
                y_plane, uv_plane, linesize, src_width, src_height, X, Y, const_value_st, c0, c1, c2);
        }
    } else {
        if (interpolation == InterpolationFlags::INTER_CUBIC) {
            sample_nv12_libswscale_limited_bgr_cubic(
                y_plane, uv_plane, linesize, src_width, src_height, src_x, src_y, c0, c1, c2);
        } else {
            int X, Y;
            opencv_warp_affine_coord(m_x1, m_y1, m_z1, dx, dy, X);
            opencv_warp_affine_coord(m_x2, m_y2, m_z2, dx, dy, Y);
            sample_nv12_libswscale_limited_bgr_bilinear(
                y_plane, uv_plane, linesize, src_width, src_height, X, Y, const_value_st, c0, c1, c2);
        }
    }

    store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm, c0, c1, c2);
}

__global__ void nv12_to_tensor_noresize_kernel(const uint8_t *y_plane,
                                               const uint8_t *uv_plane,
                                               int            linesize,
                                               int            conversion_profile,
                                               float         *dst,
                                               int            dst_width,
                                               int            dst_height,
                                               Norm           norm) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dst_width || dy >= dst_height) {
        return;
    }

    if (conversion_profile == kYuvConversionFullLibjpeg) {
        nv12_to_tensor_noresize_libjpeg_full_pixel(y_plane, uv_plane, linesize, dst, dst_width, dst_height, dx, dy, norm);
    } else if (conversion_profile == kYuvConversionFullLibswscale) {
        nv12_to_tensor_noresize_libswscale_full_pixel(
            y_plane, uv_plane, linesize, dst, dst_width, dst_height, dx, dy, norm);
    } else if (conversion_profile == kYuvConversionLimitedOpenCV) {
        nv12_to_tensor_noresize_opencv_limited_pixel(
            y_plane, uv_plane, linesize, dst, dst_width, dst_height, dx, dy, norm);
    } else if (conversion_profile == kYuvConversionLimitedLibswscale) {
        nv12_to_tensor_noresize_libswscale_limited_pixel(y_plane, uv_plane, linesize, dst, dst_width, dst_height, dx, dy, norm);
    } else {
        return;
    }
}

__global__ void nv12_to_tensor_noresize_batch_kernel(const uint8_t *const *y_planes,
                                                     const uint8_t *const *uv_planes,
                                                     const int            *linesizes,
                                                     const int            *conversion_profiles,
                                                     float                *dst,
                                                     int                   dst_width,
                                                     int                   dst_height,
                                                     Norm                  norm) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    int n  = blockIdx.z;
    if (dx >= dst_width || dy >= dst_height) {
        return;
    }

    const uint8_t *y_plane  = y_planes[n];
    const uint8_t *uv_plane = uv_planes[n];
    int            linesize = linesizes[n];
    int    area = dst_width * dst_height;
    float *dimg = dst + (size_t)n * 3 * area;
    if (conversion_profiles[n] == kYuvConversionFullLibjpeg) {
        nv12_to_tensor_noresize_libjpeg_full_pixel(
            y_plane, uv_plane, linesize, dimg, dst_width, dst_height, dx, dy, norm);
    } else if (conversion_profiles[n] == kYuvConversionFullLibswscale) {
        nv12_to_tensor_noresize_libswscale_full_pixel(
            y_plane, uv_plane, linesize, dimg, dst_width, dst_height, dx, dy, norm);
    } else if (conversion_profiles[n] == kYuvConversionLimitedOpenCV) {
        nv12_to_tensor_noresize_opencv_limited_pixel(
            y_plane, uv_plane, linesize, dimg, dst_width, dst_height, dx, dy, norm);
    } else if (conversion_profiles[n] == kYuvConversionLimitedLibswscale) {
        nv12_to_tensor_noresize_libswscale_limited_pixel(
            y_plane, uv_plane, linesize, dimg, dst_width, dst_height, dx, dy, norm);
    } else {
        return;
    }
}

__global__ void warp_affine_nv12_to_tensor_kernel(const uint8_t *y_plane,
                                                  const uint8_t *uv_plane,
                                                  int            linesize,
                                                  int            src_width,
                                                  int            src_height,
                                                  int            conversion_profile,
                                                  float         *dst,
                                                  int            dst_width,
                                                  int            dst_height,
                                                  uint8_t        const_value_st,
                                                  float         *warp_affine_matrix_2_3,
                                                  Norm           norm,
                                                  int            edge,
                                                  InterpolationFlags interpolation) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge) {
        return;
    }

    int   dx = position % dst_width;
    int   dy = position / dst_width;
    warp_affine_nv12_to_tensor_pixel(
        y_plane, uv_plane, linesize, src_width, src_height, conversion_profile,
        dst, dst_width, dst_height,
        const_value_st, warp_affine_matrix_2_3, norm, dx, dy, interpolation);
}


/////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////

namespace {

void warpAffineNV12ToTensor(const video_pipeline::graph::GpuImage &image,
                            int                       conversion_profile,
                            video_pipeline::graph::GpuTensor      &output,
                            int                       output_index,
                            float                    *matrix_2_3,
                            uint8_t                   const_value,
                            const Norm               &norm,
                            InterpolationFlags        interpolation) {
    if (!image.isNv12()) {
        return;
    }
    const auto &y_plane = image.plane(0);
    const auto &uv_plane = image.plane(1);
    const auto *y = y_plane.basePtr;
    const auto *uv = uv_plane.basePtr;
    int linesize = y_plane.rowStride;
    int src_width = image.width();
    int src_height = image.height();
    auto *dst = output.deviceData<float>(output_index);
    int dst_width = output.dim(3);
    int dst_height = output.dim(2);
    auto stream = output.stream();
    if (src_width == dst_width && src_height == dst_height) {
        auto block = nv12_tensor_block_2d();
        auto grid  = nv12_tensor_grid_2d(dst_width, dst_height);
        nv12_to_tensor_noresize_kernel<<<grid, block, 0, stream>>>(
            y, uv, linesize, conversion_profile, dst, dst_width, dst_height, norm);
        return;
    }

    int  jobs  = dst_width * dst_height;
    auto grid  = video_pipeline::cuda::grid_dims(jobs);
    auto block = video_pipeline::cuda::block_dims(jobs);
    warp_affine_nv12_to_tensor_kernel<<<grid, block, 0, stream>>>(
        y, uv, linesize, src_width, src_height, conversion_profile,
        dst, dst_width, dst_height, const_value,
        matrix_2_3, norm, jobs, interpolation);
}

}  // namespace

void warpAffineToTensorInvoker(const video_pipeline::graph::GpuImage &image,
                               int                       conversion_profile,
                               video_pipeline::graph::GpuTensor      &output,
                               int                       output_index,
                               float                    *matrix_2_3,
                               uint8_t                   const_value,
                               const Norm               &norm,
                               InterpolationFlags        interpolation,
                               int                       valid_dst_width,
                               int                       valid_dst_height,
                               bool                      clamp_border,
                               bool                      normalized_padding) {
    if (image.isNv12()) {
        warpAffineNV12ToTensor(image, conversion_profile, output, output_index,
                               matrix_2_3, const_value, norm, interpolation);
        return;
    }
    if (image.format() == video_pipeline::graph::GpuPixelFormat::BGR8 ||
        image.format() == video_pipeline::graph::GpuPixelFormat::RGB8) {
        detail::warpAffineBGRToTensor(
            image, output, output_index, matrix_2_3, const_value, norm, interpolation,
            valid_dst_width, valid_dst_height, clamp_border, normalized_padding);
    }
}

// 批量版：逐图源参数(指针/dims/仿射)用数组，grid.z = batch；核体与单图版完全一致。
__global__ void warp_affine_nv12_to_tensor_batch_kernel(const uint8_t *const *y_planes,
                                                        const uint8_t *const *uv_planes,
                                                        const int            *linesizes,
                                                        const int            *src_widths,
                                                        const int            *src_heights,
                                                        const int            *conversion_profiles,
                                                        float                *dst,
                                                        int                   dst_width,
                                                        int                   dst_height,
                                                        uint8_t               const_value_st,
                                                        const float          *matrices,
                                                        Norm                  norm,
                                                        int                   edge,
                                                        InterpolationFlags   interpolation) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge) {
        return;
    }
    int n = blockIdx.z;  // 图索引

    const uint8_t *y_plane    = y_planes[n];
    const uint8_t *uv_plane   = uv_planes[n];
    int            linesize   = linesizes[n];
    int            src_width  = src_widths[n];
    int            src_height = src_heights[n];
    int            conversion_profile = conversion_profiles[n];
    int            dx         = position % dst_width;
    int            dy         = position / dst_width;
    const float   *m          = matrices + n * 6;
    int            area       = dst_width * dst_height;
    float         *dimg       = dst + static_cast<size_t>(n) * 3 * area;

    warp_affine_nv12_to_tensor_pixel(
        y_plane, uv_plane, linesize, src_width, src_height, conversion_profile,
        dimg, dst_width, dst_height,
        const_value_st, m, norm, dx, dy, interpolation);
}

static void launch_warp_affine_nv12_to_tensor_batch(int                   batch,
                                                    const uint8_t *const *y_planes,
                                                    const uint8_t *const *uv_planes,
                                                    const int            *linesizes,
                                                    const int            *src_widths,
                                                    const int            *src_heights,
                                                    const int            *conversion_profiles,
                                                    float                *dst,
                                                    int                   dst_width,
                                                    int                   dst_height,
                                                    const float          *matrices,
                                                    uint8_t               const_value,
                                                    const Norm           &norm,
                                                    cudaStream_t          stream,
                                                    bool                  all_no_resize,
                                                    InterpolationFlags   interpolation) {
    if (all_no_resize) {
        auto block = nv12_tensor_block_2d();
        auto grid  = nv12_tensor_grid_2d(dst_width, dst_height, batch);
        nv12_to_tensor_noresize_batch_kernel<<<grid, block, 0, stream>>>(
            y_planes, uv_planes, linesizes, conversion_profiles,
            dst, dst_width, dst_height, norm);
        return;
    }

    int  jobs  = dst_width * dst_height;
    auto block = video_pipeline::cuda::block_dims(jobs);
    auto grid  = video_pipeline::cuda::grid_dims(jobs);
    grid.z     = batch;
    warp_affine_nv12_to_tensor_batch_kernel<<<grid, block, 0, stream>>>(
        y_planes, uv_planes, linesizes, src_widths, src_heights, conversion_profiles,
        dst, dst_width, dst_height,
        const_value, matrices, norm, jobs, interpolation);
}

void warpAffineNV12ToTensorBatchInvoker(int                        batch,
                                        const uint8_t              *host_base,
                                        const uint8_t              *device_base,
                                        const NV12BatchMetaOffsets &offsets,
                                        video_pipeline::graph::GpuTensor        &output,
                                        uint8_t                     const_value,
                                        const Norm                 &norm,
                                        InterpolationFlags          interpolation) {
    auto *dst = output.deviceData<float>();
    int dst_width = output.dim(3);
    int dst_height = output.dim(2);
    auto stream = output.stream();
    const auto y_planes  = reinterpret_cast<const uint8_t *const *>(device_base + offsets.y);
    const auto uv_planes = reinterpret_cast<const uint8_t *const *>(device_base + offsets.uv);
    const auto matrices  = reinterpret_cast<const float *>(device_base + offsets.matrices);
    const auto linesizes = reinterpret_cast<const int *>(device_base + offsets.linesizes);
    const auto src_w     = reinterpret_cast<const int *>(device_base + offsets.src_widths);
    const auto src_h     = reinterpret_cast<const int *>(device_base + offsets.src_heights);
    const auto profiles  = reinterpret_cast<const int *>(device_base + offsets.conversion_profiles);

    const auto host_src_w = reinterpret_cast<const int *>(host_base + offsets.src_widths);
    const auto host_src_h = reinterpret_cast<const int *>(host_base + offsets.src_heights);

    bool all_no_resize = batch > 0;
    for (int i = 0; i < batch; ++i) {
        if (host_src_w[i] != dst_width || host_src_h[i] != dst_height) {
            all_no_resize = false;
        }
    }

    launch_warp_affine_nv12_to_tensor_batch(
        batch, y_planes, uv_planes, linesizes, src_w, src_h, profiles, dst, dst_width,
        dst_height, matrices, const_value, norm, stream, all_no_resize, interpolation);
}

namespace {

void resizeAreaPadNV12ToTensorWithTable(
    const video_pipeline::graph::GpuImage &image,
    int            conversion_profile,
    video_pipeline::graph::GpuTensor &output,
    int            output_index,
    int            resized_width,
    int            resized_height,
    int            pad_left,
    int            pad_top,
    const int     *x_offsets,
    const int     *x_indices,
    const float   *x_weights,
    const int     *y_offsets,
    const int     *y_indices,
    const float   *y_weights,
    uint8_t        const_value,
    const Norm    &norm) {
    if (!image.isNv12()) {
        return;
    }
    const auto &y = image.plane(0);
    const auto &uv = image.plane(1);
    const auto *y_plane = y.basePtr;
    const auto *uv_plane = uv.basePtr;
    int linesize = y.rowStride;
    int src_width = image.width();
    int src_height = image.height();
    auto *dst = output.deviceData<float>(output_index);
    int dst_width = output.dim(3);
    int dst_height = output.dim(2);
    auto stream = output.stream();
    int jobs = dst_width * dst_height;
    auto grid  = video_pipeline::cuda::grid_dims(jobs);
    auto block = video_pipeline::cuda::block_dims(jobs);
    resize_area_pad_nv12_to_tensor_table_kernel<<<grid, block, 0, stream>>>(
        y_plane, uv_plane, linesize, src_width, src_height, conversion_profile, dst,
        dst_width, dst_height, resized_width, resized_height, pad_left, pad_top,
        x_offsets, x_indices, x_weights, y_offsets, y_indices, y_weights,
        const_value, norm, jobs);
}

}  // namespace

void resizeAreaPadToTensorWithTableInvoker(
    const video_pipeline::graph::GpuImage &image,
    int                       conversion_profile,
    video_pipeline::graph::GpuTensor      &output,
    int                       output_index,
    int                       resized_width,
    int                       resized_height,
    int                       pad_left,
    int                       pad_top,
    const int                *x_offsets,
    const int                *x_indices,
    const float              *x_weights,
    const int                *y_offsets,
    const int                *y_indices,
    const float              *y_weights,
    uint8_t                   const_value,
    const Norm               &norm) {
    if (image.isNv12()) {
        resizeAreaPadNV12ToTensorWithTable(
            image, conversion_profile, output, output_index, resized_width, resized_height,
            pad_left, pad_top, x_offsets, x_indices, x_weights, y_offsets, y_indices,
            y_weights, const_value, norm);
        return;
    }
    if (image.format() == video_pipeline::graph::GpuPixelFormat::BGR8 ||
        image.format() == video_pipeline::graph::GpuPixelFormat::RGB8) {
        detail::resizeAreaPadBGRToTensorWithTable(
            image, output, output_index, resized_width, resized_height, pad_left, pad_top,
            x_offsets, x_indices, x_weights, y_offsets, y_indices, y_weights,
            const_value, norm);
    }
}

void resizeNV12RoiToTensorWithTableBatchInvoker(
    int                           batch,
    const uint8_t                *device_base,
    const NV12ResizeBatchOffsets &offsets,
    video_pipeline::graph::GpuTensor          &output,
    uint8_t                       const_value,
    const Norm                   &norm,
    bool                          normalized_padding) {
    auto *dst = output.deviceData<float>();
    int dst_width = output.dim(3);
    int dst_height = output.dim(2);
    auto stream = output.stream();
    int jobs = dst_width * dst_height;
    auto grid = video_pipeline::cuda::grid_dims(jobs);
    grid.z = batch;
    auto block = video_pipeline::cuda::block_dims(jobs);
    resize_nv12_roi_to_tensor_table_batch_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t *const *>(device_base + offsets.y),
        reinterpret_cast<const uint8_t *const *>(device_base + offsets.uv),
        reinterpret_cast<const int *>(device_base + offsets.linesizes),
        reinterpret_cast<const int *>(device_base + offsets.src_widths),
        reinterpret_cast<const int *>(device_base + offsets.src_heights),
        reinterpret_cast<const int *>(device_base + offsets.conversion_profiles),
        reinterpret_cast<const int *>(device_base + offsets.crop_lefts),
        reinterpret_cast<const int *>(device_base + offsets.crop_tops),
        reinterpret_cast<const int *>(device_base + offsets.crop_widths),
        reinterpret_cast<const int *>(device_base + offsets.crop_heights),
        reinterpret_cast<const int *>(device_base + offsets.valid_dst_widths),
        reinterpret_cast<const int *>(device_base + offsets.valid_dst_heights),
        reinterpret_cast<const int *>(device_base + offsets.transpose_sources),
        reinterpret_cast<const int *>(device_base + offsets.xofs),
        reinterpret_cast<const short *>(device_base + offsets.alpha),
        reinterpret_cast<const int *>(device_base + offsets.yofs),
        reinterpret_cast<const short *>(device_base + offsets.beta),
        dst, dst_width, dst_height, const_value, norm, normalized_padding, jobs);
}

namespace {

__device__ __forceinline__ void sample_nv12_perspective_bgr(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
    int            src_width,
    int            src_height,
    int            conversion_profile,
    int            x,
    int            y,
    BorderTypes    border_mode,
    uint8_t        border_value,
    int           &b,
    int           &g,
    int           &r) {
    if (border_mode == BorderTypes::BORDER_REPLICATE) {
        x = perspective_detail::clamp_coord(x, src_width);
        y = perspective_detail::clamp_coord(y, src_height);
    } else if (x < 0 || x >= src_width || y < 0 || y >= src_height) {
        b = border_value;
        g = border_value;
        r = border_value;
        return;
    }
    if (conversion_profile == kYuvConversionFullLibjpeg) {
        sample_nv12_libjpeg_full_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height,
                                        x, y, 0, b, g, r);
    } else if (conversion_profile == kYuvConversionFullLibswscale) {
        sample_nv12_libswscale_full_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height,
                                           x, y, 0, b, g, r);
    } else if (conversion_profile == kYuvConversionLimitedOpenCV) {
        sample_nv12_opencv_limited_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height,
                                          x, y, 0, b, g, r);
    } else {
        sample_nv12_libswscale_limited_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height,
                                              x, y, 0, b, g, r);
    }
}

__global__ void warp_perspective_nv12_to_tensor_kernel(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
    int            src_width,
    int            src_height,
    int            conversion_profile,
    float         *dst,
    int            dst_width,
    int            dst_height,
    int            valid_dst_width,
    int            rectified_width,
    int            rectified_height,
    PerspectiveMatrix inverse_matrix,
    const short   *cubic_table,
    bool           rotate_ccw,
    Norm           norm,
    InterpolationFlags interpolation,
    BorderTypes    border_mode,
    uint8_t        border_value,
    int            edge) {
    int position = blockIdx.x * blockDim.x + threadIdx.x;
    if (position >= edge) {
        return;
    }
    int dx = position % dst_width;
    int dy = position / dst_width;

    if (dx >= valid_dst_width) {
        int area = dst_width * dst_height;
        dst[position] = 0.0f;
        dst[area + position] = 0.0f;
        dst[area * 2 + position] = 0.0f;
        return;
    }

    float rectified_x = (static_cast<float>(dx) + 0.5f) * rectified_width /
                            valid_dst_width -
                        0.5f;
    float rectified_y = (static_cast<float>(dy) + 0.5f) * rectified_height /
                            dst_height -
                        0.5f;
    int unrotated_width = rotate_ccw ? rectified_height : rectified_width;
    int qx, qy;
    perspective_detail::perspective_source_coord_q5(
        inverse_matrix, rectified_x, rectified_y, rotate_ccw,
        unrotated_width, qx, qy);

    int output_values[3] = {0, 0, 0};
    if (interpolation == InterpolationFlags::INTER_NEAREST) {
        sample_nv12_perspective_bgr(
            y_plane, uv_plane, linesize, src_width, src_height, conversion_profile,
            (qx + 16) >> perspective_detail::kInterBits,
            (qy + 16) >> perspective_detail::kInterBits,
            border_mode, border_value,
            output_values[0], output_values[1], output_values[2]);
    } else if (interpolation == InterpolationFlags::INTER_LINEAR) {
        int sx = qx >> perspective_detail::kInterBits;
        int sy = qy >> perspective_detail::kInterBits;
        int fx = qx & (perspective_detail::kInterTabSize - 1);
        int fy = qy & (perspective_detail::kInterTabSize - 1);
        int weights[4] = {
            (perspective_detail::kInterTabSize - fx) * (perspective_detail::kInterTabSize - fy) * 32,
            fx * (perspective_detail::kInterTabSize - fy) * 32,
            (perspective_detail::kInterTabSize - fx) * fy * 32,
            fx * fy * 32,
        };
        int sums[3] = {0, 0, 0};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int b, g, r;
            sample_nv12_perspective_bgr(
                y_plane, uv_plane, linesize, src_width, src_height, conversion_profile,
                sx + (i & 1), sy + (i >> 1), border_mode, border_value, b, g, r);
            sums[0] += b * weights[i];
            sums[1] += g * weights[i];
            sums[2] += r * weights[i];
        }
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            output_values[c] = max(
                0, min(255, (sums[c] + perspective_detail::kCoefRoundDelta) >>
                                perspective_detail::kCoefBits));
        }
    } else if (interpolation == InterpolationFlags::INTER_CUBIC) {
        int sx = (qx >> perspective_detail::kInterBits) - 1;
        int sy = (qy >> perspective_detail::kInterBits) - 1;
        int table_index = ((qy & (perspective_detail::kInterTabSize - 1)) *
                               perspective_detail::kInterTabSize +
                           (qx & (perspective_detail::kInterTabSize - 1))) * 16;
        int sums[3] = {0, 0, 0};
#pragma unroll
        for (int ky = 0; ky < 4; ++ky) {
#pragma unroll
            for (int kx = 0; kx < 4; ++kx) {
                int b, g, r;
                sample_nv12_perspective_bgr(
                    y_plane, uv_plane, linesize, src_width, src_height, conversion_profile,
                    sx + kx, sy + ky, border_mode, border_value, b, g, r);
                int weight = cubic_table[table_index + ky * 4 + kx];
                sums[0] += b * weight;
                sums[1] += g * weight;
                sums[2] += r * weight;
            }
        }
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            output_values[c] = max(
                0, min(255, (sums[c] + perspective_detail::kCoefRoundDelta) >>
                                perspective_detail::kCoefBits));
        }
    }
    float b = static_cast<float>(output_values[0]);
    float g = static_cast<float>(output_values[1]);
    float r = static_cast<float>(output_values[2]);
    store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm, b, g, r);
}

}  // namespace

void warpPerspectiveNV12ToTensorInvoker(const video_pipeline::graph::GpuImage &image,
                                        int conversion_profile,
                                        video_pipeline::graph::GpuTensor &output,
                                        int output_index,
                                        int valid_dst_width,
                                        int rectified_width,
                                        int rectified_height,
                                        const PerspectiveMatrix &inverse_matrix,
                                        const short *cubic_table,
                                        bool rotate_ccw,
                                        const Norm &norm,
                                        InterpolationFlags interpolation,
                                        BorderTypes border_mode,
                                        uint8_t border_value) {
    if (!image.isNv12()) {
        return;
    }
    const auto &y = image.plane(0);
    const auto &uv = image.plane(1);
    const auto *y_plane = y.basePtr;
    const auto *uv_plane = uv.basePtr;
    int linesize = y.rowStride;
    int src_width = image.width();
    int src_height = image.height();
    auto *dst = output.deviceData<float>(output_index);
    int dst_width = output.dim(3);
    int dst_height = output.dim(2);
    auto stream = output.stream();
    // OpenCV warpPerspective maps INTER_AREA to INTER_LINEAR (imgwarp.cpp).
    if (interpolation == InterpolationFlags::INTER_AREA) {
        interpolation = InterpolationFlags::INTER_LINEAR;
    }
    int jobs = dst_width * dst_height;
    auto grid  = video_pipeline::cuda::grid_dims(jobs);
    auto block = video_pipeline::cuda::block_dims(jobs);
    warp_perspective_nv12_to_tensor_kernel<<<grid, block, 0, stream>>>(
        y_plane, uv_plane, linesize, src_width, src_height, conversion_profile,
        dst, dst_width, dst_height, valid_dst_width, rectified_width, rectified_height,
        inverse_matrix, cubic_table, rotate_ccw, norm, interpolation,
        border_mode, border_value, jobs);
}

}  // namespace video_pipeline::cuda
