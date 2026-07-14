//
// BGR/RGB preprocess kernels.
//

#include "PreProcessInternal.cuh"
#include "graph/cuda/kernels/common/PerspectiveTransform.cuh"

namespace video_pipeline::cuda {

static __device__ __forceinline__ void sample_bgr_pixel_u8(const uint8_t *src,
                                                           int            src_line_size,
                                                           int            src_width,
                                                           int            src_height,
                                                           int            x,
                                                           int            y,
                                                           int            const_value,
                                                           int           &b,
                                                           int           &g,
                                                           int           &r) {
    if (x < 0 || x >= src_width || y < 0 || y >= src_height) {
        b = const_value;
        g = const_value;
        r = const_value;
        return;
    }
    const uint8_t *pixel = src + static_cast<size_t>(y) * src_line_size + x * 3;
    b = pixel[0];
    g = pixel[1];
    r = pixel[2];
}

static __device__ __forceinline__ void sample_bgr_pixel_clamp_u8(const uint8_t *src,
                                                                 int            src_line_size,
                                                                 int            src_width,
                                                                 int            src_height,
                                                                 int            x,
                                                                 int            y,
                                                                 int           &b,
                                                                 int           &g,
                                                                 int           &r) {
    x = clamp_int(x, 0, src_width - 1);
    y = clamp_int(y, 0, src_height - 1);
    const uint8_t *pixel = src + static_cast<size_t>(y) * src_line_size + x * 3;
    b = pixel[0];
    g = pixel[1];
    r = pixel[2];
}

static __device__ __forceinline__ void sample_bgr_bilinear(const uint8_t *src,
                                                           int            src_line_size,
                                                           int            src_width,
                                                           int            src_height,
                                                           int            X,
                                                           int            Y,
                                                           int            const_value,
                                                           float         &b,
                                                           float         &g,
                                                           float         &r) {
    constexpr int INTER_BITS             = 5;
    constexpr int INTER_TAB_SIZE         = 1 << INTER_BITS;
    constexpr int INTER_REMAP_COEF_BITS  = 15;
    constexpr int INTER_REMAP_COEF_DELTA = 1 << (INTER_REMAP_COEF_BITS - 1);

    int x0 = X >> INTER_BITS;
    int y0 = Y >> INTER_BITS;
    int fx = X & (INTER_TAB_SIZE - 1);
    int fy = Y & (INTER_TAB_SIZE - 1);
    int hx = INTER_TAB_SIZE - fx;
    int hy = INTER_TAB_SIZE - fy;

    int w00 = hx * hy * 32;
    int w01 = fx * hy * 32;
    int w10 = hx * fy * 32;
    int w11 = fx * fy * 32;

    int b00, g00, r00, b01, g01, r01, b10, g10, r10, b11, g11, r11;
    sample_bgr_pixel_u8(src, src_line_size, src_width, src_height, x0, y0, const_value, b00, g00, r00);
    sample_bgr_pixel_u8(src, src_line_size, src_width, src_height, x0 + 1, y0, const_value, b01, g01, r01);
    sample_bgr_pixel_u8(src, src_line_size, src_width, src_height, x0, y0 + 1, const_value, b10, g10, r10);
    sample_bgr_pixel_u8(src, src_line_size, src_width, src_height, x0 + 1, y0 + 1, const_value, b11, g11, r11);

    b = static_cast<float>((b00 * w00 + b01 * w01 + b10 * w10 + b11 * w11 +
                            INTER_REMAP_COEF_DELTA) >>
                           INTER_REMAP_COEF_BITS);
    g = static_cast<float>((g00 * w00 + g01 * w01 + g10 * w10 + g11 * w11 +
                            INTER_REMAP_COEF_DELTA) >>
                           INTER_REMAP_COEF_BITS);
    r = static_cast<float>((r00 * w00 + r01 * w01 + r10 * w10 + r11 * w11 +
                            INTER_REMAP_COEF_DELTA) >>
                           INTER_REMAP_COEF_BITS);
}

static __device__ __forceinline__ void sample_bgr_bilinear_clamp(const uint8_t *src,
                                                                 int            src_line_size,
                                                                 int            src_width,
                                                                 int            src_height,
                                                                 int            X,
                                                                 int            Y,
                                                                 float         &b,
                                                                 float         &g,
                                                                 float         &r) {
    constexpr int INTER_BITS             = 5;
    constexpr int INTER_TAB_SIZE         = 1 << INTER_BITS;
    constexpr int INTER_REMAP_COEF_BITS  = 15;
    constexpr int INTER_REMAP_COEF_DELTA = 1 << (INTER_REMAP_COEF_BITS - 1);

    int x0 = X >> INTER_BITS;
    int y0 = Y >> INTER_BITS;
    int fx = X & (INTER_TAB_SIZE - 1);
    int fy = Y & (INTER_TAB_SIZE - 1);
    int hx = INTER_TAB_SIZE - fx;
    int hy = INTER_TAB_SIZE - fy;

    int w00 = hx * hy * 32;
    int w01 = fx * hy * 32;
    int w10 = hx * fy * 32;
    int w11 = fx * fy * 32;

    int b00, g00, r00, b01, g01, r01, b10, g10, r10, b11, g11, r11;
    sample_bgr_pixel_clamp_u8(src, src_line_size, src_width, src_height, x0, y0, b00, g00, r00);
    sample_bgr_pixel_clamp_u8(src, src_line_size, src_width, src_height, x0 + 1, y0, b01, g01, r01);
    sample_bgr_pixel_clamp_u8(src, src_line_size, src_width, src_height, x0, y0 + 1, b10, g10, r10);
    sample_bgr_pixel_clamp_u8(src, src_line_size, src_width, src_height, x0 + 1, y0 + 1, b11, g11, r11);

    b = static_cast<float>((b00 * w00 + b01 * w01 + b10 * w10 + b11 * w11 +
                            INTER_REMAP_COEF_DELTA) >>
                           INTER_REMAP_COEF_BITS);
    g = static_cast<float>((g00 * w00 + g01 * w01 + g10 * w10 + g11 * w11 +
                            INTER_REMAP_COEF_DELTA) >>
                           INTER_REMAP_COEF_BITS);
    r = static_cast<float>((r00 * w00 + r01 * w01 + r10 * w10 + r11 * w11 +
                            INTER_REMAP_COEF_DELTA) >>
                           INTER_REMAP_COEF_BITS);
}

static __device__ __forceinline__ void sample_bgr_cubic(const uint8_t *src,
                                                        int            src_line_size,
                                                        int            src_width,
                                                        int            src_height,
                                                        float          src_x,
                                                        float          src_y,
                                                        float         &b,
                                                        float         &g,
                                                        float         &r) {
    int   ix = static_cast<int>(floorf(src_x));
    int   iy = static_cast<int>(floorf(src_y));
    float sum_b = 0.f, sum_g = 0.f, sum_r = 0.f;
    for (int yy = -1; yy <= 2; ++yy) {
        float wy = cubic_weight_opencv(src_y - static_cast<float>(iy + yy));
        int   sy = clamp_int(iy + yy, 0, src_height - 1);
        for (int xx = -1; xx <= 2; ++xx) {
            float wx = cubic_weight_opencv(src_x - static_cast<float>(ix + xx));
            int   sx = clamp_int(ix + xx, 0, src_width - 1);
            const uint8_t *pixel = src + static_cast<size_t>(sy) * src_line_size + sx * 3;
            float w = wx * wy;
            sum_b += static_cast<float>(pixel[0]) * w;
            sum_g += static_cast<float>(pixel[1]) * w;
            sum_r += static_cast<float>(pixel[2]) * w;
        }
    }
    b = yuv_to_u8(sum_b);
    g = yuv_to_u8(sum_g);
    r = yuv_to_u8(sum_r);
}

static __device__ __forceinline__ float cubic_weight_opencv_cuda(float x) {
    x = fabsf(x);
    if (x <= 1.0f) {
        return x * x * (1.5f * x - 2.5f) + 1.0f;
    }
    if (x < 2.0f) {
        return x * (x * (-0.5f * x + 2.5f) - 4.0f) + 2.0f;
    }
    return 0.0f;
}

static __device__ __forceinline__ void sample_bgr_cubic_opencv_cuda(const uint8_t *src,
                                                                    int            src_line_size,
                                                                    int            src_width,
                                                                    int            src_height,
                                                                    float          src_x,
                                                                    float          src_y,
                                                                    float         &b,
                                                                    float         &g,
                                                                    float         &r) {
    int xmin = static_cast<int>(ceilf(src_x - 2.0f));
    int xmax = static_cast<int>(floorf(src_x + 2.0f));
    int ymin = static_cast<int>(ceilf(src_y - 2.0f));
    int ymax = static_cast<int>(floorf(src_y + 2.0f));
    float sum_b = 0.0f;
    float sum_g = 0.0f;
    float sum_r = 0.0f;
    float wsum = 0.0f;

    for (int cy = ymin; cy <= ymax; ++cy) {
        float wy = cubic_weight_opencv_cuda(src_y - static_cast<float>(cy));
        int sy = clamp_int(cy, 0, src_height - 1);
        for (int cx = xmin; cx <= xmax; ++cx) {
            float wx = cubic_weight_opencv_cuda(src_x - static_cast<float>(cx));
            float w = wx * wy;
            int sx = clamp_int(cx, 0, src_width - 1);
            const uint8_t *pixel = src + static_cast<size_t>(sy) * src_line_size + sx * 3;
            sum_b += static_cast<float>(pixel[0]) * w;
            sum_g += static_cast<float>(pixel[1]) * w;
            sum_r += static_cast<float>(pixel[2]) * w;
            wsum += w;
        }
    }

    float inv_wsum = wsum == 0.0f ? 0.0f : 1.0f / wsum;
    b = static_cast<float>(max(0, min(255, __float2int_rn(sum_b * inv_wsum))));
    g = static_cast<float>(max(0, min(255, __float2int_rn(sum_g * inv_wsum))));
    r = static_cast<float>(max(0, min(255, __float2int_rn(sum_r * inv_wsum))));
}

static __device__ __forceinline__ void sample_bgr_bilinear_opencv_cuda(const uint8_t *src,
                                                                       int            src_line_size,
                                                                       int            src_width,
                                                                       int            src_height,
                                                                       float          src_x,
                                                                       float          src_y,
                                                                       float         &b,
                                                                       float         &g,
                                                                       float         &r) {
    int x1 = __float2int_rd(src_x);
    int y1 = __float2int_rd(src_y);
    int x2 = x1 + 1;
    int y2 = y1 + 1;
    int x2_read = min(x2, src_width - 1);
    int y2_read = min(y2, src_height - 1);

    float w00 = (static_cast<float>(x2) - src_x) * (static_cast<float>(y2) - src_y);
    float w01 = (src_x - static_cast<float>(x1)) * (static_cast<float>(y2) - src_y);
    float w10 = (static_cast<float>(x2) - src_x) * (src_y - static_cast<float>(y1));
    float w11 = (src_x - static_cast<float>(x1)) * (src_y - static_cast<float>(y1));

    const uint8_t *row0 = src + static_cast<size_t>(y1) * src_line_size;
    const uint8_t *row1 = src + static_cast<size_t>(y2_read) * src_line_size;
    const uint8_t *p00 = row0 + x1 * 3;
    const uint8_t *p01 = row0 + x2_read * 3;
    const uint8_t *p10 = row1 + x1 * 3;
    const uint8_t *p11 = row1 + x2_read * 3;

#pragma unroll
    for (int c = 0; c < 3; ++c) {
        float value = static_cast<float>(p00[c]) * w00 +
                      static_cast<float>(p01[c]) * w01 +
                      static_cast<float>(p10[c]) * w10 +
                      static_cast<float>(p11[c]) * w11;
        int v = __float2int_rn(value);
        v = max(0, min(255, v));
        if (c == 0) {
            b = v;
        }
        if (c == 1) {
            g = v;
        }
        if (c == 2) {
            r = v;
        }
    }
}


__global__ void resize_pad_rgb_to_tensor_table_kernel(const uint8_t *src,
                                                      int            src_line_size,
                                                      int            src_width,
                                                      int            src_height,
                                                      float         *dst,
                                                      int            dst_width,
                                                      int            dst_height,
                                                      int            valid_dst_width,
                                                      int            valid_dst_height,
                                                      const int     *xofs,
                                                      const short   *alpha,
                                                      const int     *yofs,
                                                      const short   *beta,
                                                      uint8_t        const_value_st,
                                                      Norm           norm,
                                                      bool           normalized_padding,
                                                      bool           transpose_source,
                                                      int            pad_left,
                                                      int            pad_top,
                                                      int            edge) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge) {
        return;
    }

    int dx = position % dst_width;
    int dy = position / dst_width;
    int rx = dx - pad_left;
    int ry = dy - pad_top;
    float c0, c1, c2;

    if (valid_dst_width <= 0) {
        valid_dst_width = dst_width;
    }
    if (valid_dst_height <= 0) {
        valid_dst_height = dst_height;
    }
    if (rx < 0 || rx >= valid_dst_width || ry < 0 || ry >= valid_dst_height) {
        if (normalized_padding) {
            int area = dst_width * dst_height;
            dst[dy * dst_width + dx] = 0.0f;
            dst[area + dy * dst_width + dx] = 0.0f;
            dst[area * 2 + dy * dst_width + dx] = 0.0f;
        } else {
            c0 = const_value_st;
            c1 = const_value_st;
            c2 = const_value_st;
            store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm, c0, c1, c2);
        }
        return;
    }

    // CPU OpenCV-compatible path.
    // Reference:
    //   opencv/modules/imgproc/src/resize.cpp
    //   - half-pixel source mapping: lines 3907 and 3964
    //   - fixed-point coeff tables: lines 3947 and 3989
    //   - VResizeLinear<uchar, int, short>: line 1964
    //
    // xofs/yofs + alpha/beta are generated by buildOpenCVResizeLinearTable(), using
    // resize.cpp's half-pixel mapping: src = (dst + 0.5) * scale - 0.5.
    // Coefficients use an 11-bit fixed-point scale, and the vertical
    // pass below mirrors OpenCV's VResizeLinear<uchar, int, short> rounding. Source
    // taps are clamped after lookup to match OpenCV IPP border replication.
    int sx = xofs[rx];
    int sy = yofs[ry];
    int sx0 = max(0, min(src_width - 1, sx));
    int sx1 = max(0, min(src_width - 1, sx + 1));
    int sy0 = max(0, min(src_height - 1, sy));
    int sy1 = max(0, min(src_height - 1, sy + 1));
    int ax0 = alpha[rx * 2 + 0];
    int ax1 = alpha[rx * 2 + 1];
    int ay0 = beta[ry * 2 + 0];
    int ay1 = beta[ry * 2 + 1];

    const uint8_t *p00;
    const uint8_t *p01;
    const uint8_t *p10;
    const uint8_t *p11;
    if (transpose_source) {
        // Paddle PP-Tracking get_crops() first transposes HWC to WHC, then slices
        // [x1:x2, y1:y2]. Read that logical transposed ROI directly from the
        // original row-major image without materializing an intermediate image.
        p00 = src + static_cast<size_t>(sx0) * src_line_size + sy0 * 3;
        p01 = src + static_cast<size_t>(sx1) * src_line_size + sy0 * 3;
        p10 = src + static_cast<size_t>(sx0) * src_line_size + sy1 * 3;
        p11 = src + static_cast<size_t>(sx1) * src_line_size + sy1 * 3;
    } else {
        const uint8_t *row0 = src + static_cast<size_t>(sy0) * src_line_size;
        const uint8_t *row1 = src + static_cast<size_t>(sy1) * src_line_size;
        p00 = row0 + sx0 * 3;
        p01 = row0 + sx1 * 3;
        p10 = row1 + sx0 * 3;
        p11 = row1 + sx1 * 3;
    }

#pragma unroll
    for (int c = 0; c < 3; ++c) {
        int h0 = p00[c] * ax0 + p01[c] * ax1;
        int h1 = p10[c] * ax0 + p11[c] * ax1;
        // OpenCV resize.cpp: VResizeLinear<uchar, int, short> specialization.
        int v = (((ay0 * (h0 >> 4)) >> 16) + ((ay1 * (h1 >> 4)) >> 16) + 2) >> 2;
        v = max(0, min(255, v));
        if (c == 0) {
            c0 = v;
        }
        if (c == 1) {
            c1 = v;
        }
        if (c == 2) {
            c2 = v;
        }
    }

    store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm, c0, c1, c2);
}

// OpenCV CUDA-compatible path.
// References:
//   /home/jinbao.liu/code/opencv_contrib/modules/cudawarping/src/cuda/resize.cu
//   - resize_linear src_x/src_y mapping: lines 243-244
//   - ResizeLinearDispatcher / ResizeCubicDispatcher: lines 547 and 585
//   /home/jinbao.liu/code/opencv/modules/core/include/opencv2/core/cuda/filters.hpp
//   - CubicFilter::bicubicCoeff: line 139
//
// This intentionally does not share the table path above. opencv_contrib/cudawarping
// computes source coordinates in the CUDA kernel as src = dst * (src / dst), without
// the CPU resize half-pixel offset, and uses float interpolation weights. It also
// supports the contrib CUDA CubicFilter branch through InterpolationFlags::INTER_CUBIC.
__global__ void resize_pad_rgb_to_tensor_opencv_cuda_kernel(const uint8_t *src,
                                                           int            src_line_size,
                                                           int            src_width,
                                                           int            src_height,
                                                           float         *dst,
                                                           int            dst_width,
                                                           int            dst_height,
                                                           int            valid_dst_width,
                                                           int            valid_dst_height,
                                                           uint8_t        const_value_st,
                                                           Norm           norm,
                                                           bool           normalized_padding,
                                                           InterpolationFlags interpolation,
                                                           int            edge) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge) {
        return;
    }

    int dx = position % dst_width;
    int dy = position / dst_width;
    float c0, c1, c2;

    if (valid_dst_width <= 0) {
        valid_dst_width = dst_width;
    }
    if (valid_dst_height <= 0) {
        valid_dst_height = dst_height;
    }
    if (dx >= valid_dst_width || dy >= valid_dst_height) {
        if (normalized_padding) {
            int area = dst_width * dst_height;
            dst[dy * dst_width + dx] = 0.0f;
            dst[area + dy * dst_width + dx] = 0.0f;
            dst[area * 2 + dy * dst_width + dx] = 0.0f;
        } else {
            c0 = const_value_st;
            c1 = const_value_st;
            c2 = const_value_st;
            store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm, c0, c1, c2);
        }
        return;
    }

    // Different from resize_pad_rgb_to_tensor_table_kernel:
    // opencv_contrib/cudawarping resize_linear/resize<Filter> uses top-left
    // pixel-origin mapping, not CPU cv::resize's half-pixel-center mapping.
    float scale_x = static_cast<float>(src_width) / static_cast<float>(valid_dst_width);
    float scale_y = static_cast<float>(src_height) / static_cast<float>(valid_dst_height);
    float src_x = static_cast<float>(dx) * scale_x;
    float src_y = static_cast<float>(dy) * scale_y;

    if (interpolation == InterpolationFlags::INTER_CUBIC) {
        // Matches opencv_contrib CubicFilter: A = -0.5, replicate boundary,
        // normalized by accumulated cubic weights.
        sample_bgr_cubic_opencv_cuda(src, src_line_size, src_width, src_height, src_x, src_y,
                                     c0, c1, c2);
    } else {
        // Matches opencv_contrib resize_linear: four-neighbor bilinear in float,
        // then saturate/round to uint8 before normalization.
        sample_bgr_bilinear_opencv_cuda(src, src_line_size, src_width, src_height, src_x, src_y,
                                        c0, c1, c2);
    }

    store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm, c0, c1, c2);
}

__global__ void resize_cubic_rgb_to_tensor_table_kernel(const uint8_t *src,
                                                       int            src_line_size,
                                                       int            src_width,
                                                       int            src_height,
                                                       float         *dst,
                                                       int            dst_width,
                                                       int            dst_height,
                                                       const int     *xofs,
                                                       const float   *alpha,
                                                       const int     *yofs,
                                                       const float   *beta,
                                                       uint8_t        const_value_st,
                                                       Norm           norm,
                                                       int            edge) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge) {
        return;
    }

    int dx = position % dst_width;
    int dy = position / dst_width;
    int sx = xofs[dx];
    int sy = yofs[dy];
    const float *ax = alpha + dx * 4;
    const float *ay = beta + dy * 4;

    float c0 = const_value_st, c1 = const_value_st, c2 = const_value_st;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        float h[4];
#pragma unroll
        for (int ky = 0; ky < 4; ++ky) {
            int yy = clamp_int(sy - 1 + ky, 0, src_height - 1);
            const uint8_t *row = src + static_cast<size_t>(yy) * src_line_size;
            int x0 = clamp_int(sx - 1, 0, src_width - 1);
            int x1 = clamp_int(sx, 0, src_width - 1);
            int x2 = clamp_int(sx + 1, 0, src_width - 1);
            int x3 = clamp_int(sx + 2, 0, src_width - 1);
            float sum = __fmul_rn(static_cast<float>(row[x0 * 3 + c]), ax[0]);
            sum = __fadd_rn(sum, __fmul_rn(static_cast<float>(row[x1 * 3 + c]), ax[1]));
            sum = __fadd_rn(sum, __fmul_rn(static_cast<float>(row[x2 * 3 + c]), ax[2]));
            sum = __fadd_rn(sum, __fmul_rn(static_cast<float>(row[x3 * 3 + c]), ax[3]));
            h[ky] = sum;
        }

        // OpenCV wheel dispatches INTER_CUBIC to IPP. IPP keeps A=-0.75 cubic coefficients
        // in float. This separable float path reproduces that uint8 result.
        float valuef = __fmul_rn(h[0], ay[0]);
        valuef = __fadd_rn(valuef, __fmul_rn(h[1], ay[1]));
        valuef = __fadd_rn(valuef, __fmul_rn(h[2], ay[2]));
        valuef = __fadd_rn(valuef, __fmul_rn(h[3], ay[3]));
        int value = __float2int_rn(valuef);
        value = max(0, min(255, value));
        if (c == 0) {
            c0 = value;
        }
        if (c == 1) {
            c1 = value;
        }
        if (c == 2) {
            c2 = value;
        }
    }

    store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm, c0, c1, c2);
}

__global__ void warp_affine_bgr_to_tensor_kernel(const uint8_t      *src,
                                                 int                 src_line_size,
                                                 int                 src_width,
                                                 int                 src_height,
                                                 float              *dst,
                                                 int                 dst_width,
                                                 int                 dst_height,
                                                 uint8_t             const_value_st,
                                                 float              *warp_affine_matrix_2_3,
                                                 Norm                norm,
                                                 int                 edge,
                                                 InterpolationFlags interpolation,
                                                 int                 valid_dst_width,
                                                 int                 valid_dst_height,
                                                 bool                clamp_border,
                                                 bool                normalized_padding) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge) {
        return;
    }

    int dx = position % dst_width;
    int dy = position / dst_width;
    float c0, c1, c2;

    if (valid_dst_width <= 0) {
        valid_dst_width = dst_width;
    }
    if (valid_dst_height <= 0) {
        valid_dst_height = dst_height;
    }
    if (dx >= valid_dst_width || dy >= valid_dst_height) {
        if (normalized_padding) {
            int area = dst_width * dst_height;
            dst[dy * dst_width + dx] = 0.0f;
            dst[area + dy * dst_width + dx] = 0.0f;
            dst[area * 2 + dy * dst_width + dx] = 0.0f;
        } else {
            c0 = const_value_st;
            c1 = const_value_st;
            c2 = const_value_st;
            store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm, c0, c1, c2);
        }
        return;
    }

    if (src_width == dst_width && src_height == dst_height && valid_dst_width == dst_width &&
        valid_dst_height == dst_height) {
        const uint8_t *pixel = src + static_cast<size_t>(dy) * src_line_size + dx * 3;
        c0 = pixel[0];
        c1 = pixel[1];
        c2 = pixel[2];
    } else {
        float m_x1 = warp_affine_matrix_2_3[0];
        float m_y1 = warp_affine_matrix_2_3[1];
        float m_z1 = warp_affine_matrix_2_3[2];
        float m_x2 = warp_affine_matrix_2_3[3];
        float m_y2 = warp_affine_matrix_2_3[4];
        float m_z2 = warp_affine_matrix_2_3[5];

        float src_x = m_x1 * dx + m_y1 * dy + m_z1;
        float src_y = m_x2 * dx + m_y2 * dy + m_z2;
        if (src_x <= -1 || src_x >= src_width || src_y <= -1 || src_y >= src_height) {
            c0 = const_value_st;
            c1 = const_value_st;
            c2 = const_value_st;
        } else if (interpolation == InterpolationFlags::INTER_CUBIC) {
            sample_bgr_cubic(src, src_line_size, src_width, src_height, src_x, src_y, c0, c1, c2);
        } else {
            int X, Y;
            opencv_warp_affine_coord(m_x1, m_y1, m_z1, dx, dy, X);
            opencv_warp_affine_coord(m_x2, m_y2, m_z2, dx, dy, Y);
            if (clamp_border) {
                sample_bgr_bilinear_clamp(src, src_line_size, src_width, src_height, X, Y, c0, c1, c2);
            } else {
                sample_bgr_bilinear(src, src_line_size, src_width, src_height, X, Y, const_value_st, c0, c1, c2);
            }
        }
    }

    store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm, c0, c1, c2);
}

// OpenCV CPU INTER_AREA-compatible downscale using tables generated by
// buildOpenCVResizeAreaTable(). Reference:
//   opencv/modules/imgproc/src/resize.cpp
//   computeResizeAreaTab() and ResizeArea_Invoker<uchar, float>.
// Keeping double/ceil/floor table generation on CPU avoids per-pixel control
// divergence and preserves OpenCV's float accumulation order in this kernel.
__global__ void resize_area_pad_bgr_to_tensor_table_kernel(const uint8_t *src,
                                                            int            src_line_size,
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
                                                            uint8_t        const_value_st,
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
                           const_value_st, const_value_st, const_value_st);
        return;
    }

    float channels[3] = {0.0f, 0.0f, 0.0f};
    int y_begin = y_offsets[ry];
    int y_end = y_offsets[ry + 1];
    int x_begin = x_offsets[rx];
    int x_end = x_offsets[rx + 1];
    for (int yi = y_begin; yi < y_end; ++yi) {
        int sy = y_indices[yi];
        float beta = y_weights[yi];
        const uint8_t *row = src + static_cast<size_t>(sy) * src_line_size;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            float horizontal = 0.0f;
            for (int xi = x_begin; xi < x_end; ++xi) {
                int sx = x_indices[xi];
                float alpha = x_weights[xi];
                horizontal = __fadd_rn(
                    horizontal, __fmul_rn(static_cast<float>(row[sx * 3 + c]), alpha));
            }
            channels[c] = __fadd_rn(channels[c], __fmul_rn(horizontal, beta));
        }
    }

#pragma unroll
    for (int c = 0; c < 3; ++c) {
        channels[c] = static_cast<float>(max(0, min(255, __float2int_rn(channels[c]))));
    }
    store_tensor_pixel(dst, dst_width, dst_height, dx, dy, norm,
                       channels[0], channels[1], channels[2]);
}

void resizePadRGBToTensorWithTableInvoker(const video_pipeline::graph::GpuImage &image,
                                          int            crop_left,
                                          int            crop_top,
                                          int            crop_width,
                                          int            crop_height,
                                          video_pipeline::graph::GpuTensor &output,
                                          int            output_index,
                                          int            valid_dst_width,
                                          int            valid_dst_height,
                                          const int     *xofs,
                                          const short   *alpha,
                                          const int     *yofs,
                                          const short   *beta,
                                          uint8_t        const_value,
                                          const Norm    &norm,
                                          bool           normalized_padding,
                                          bool           transpose_source,
                                          int            pad_left,
                                          int            pad_top) {
    if (image.format() != video_pipeline::graph::GpuPixelFormat::BGR8 &&
        image.format() != video_pipeline::graph::GpuPixelFormat::RGB8) {
        return;
    }
    const auto &plane = image.plane(0);
    const auto *src = plane.basePtr + static_cast<size_t>(crop_top) * plane.rowStride + crop_left * 3;
    int src_line_size = plane.rowStride;
    int src_width = transpose_source ? crop_height : crop_width;
    int src_height = transpose_source ? crop_width : crop_height;
    auto *dst = output.deviceData<float>(output_index);
    int dst_width = output.dim(3);
    int dst_height = output.dim(2);
    auto stream = output.stream();
    int jobs = dst_width * dst_height;
    auto grid  = video_pipeline::cuda::grid_dims(jobs);
    auto block = video_pipeline::cuda::block_dims(jobs);
    resize_pad_rgb_to_tensor_table_kernel<<<grid, block, 0, stream>>>(
        src, src_line_size, src_width, src_height, dst, dst_width, dst_height,
        valid_dst_width, valid_dst_height, xofs, alpha, yofs, beta, const_value, norm,
        normalized_padding, transpose_source, pad_left, pad_top, jobs);
}

void resizePadRGBToTensorOpenCVCudaInvoker(const video_pipeline::graph::GpuImage &image,
                                           int            crop_left,
                                           int            crop_top,
                                           int            crop_width,
                                           int            crop_height,
                                           video_pipeline::graph::GpuTensor &output,
                                           int            output_index,
                                           int            valid_dst_width,
                                           int            valid_dst_height,
                                           uint8_t        const_value,
                                           const Norm    &norm,
                                           bool           normalized_padding,
                                           InterpolationFlags interpolation) {
    if (image.format() != video_pipeline::graph::GpuPixelFormat::BGR8 &&
        image.format() != video_pipeline::graph::GpuPixelFormat::RGB8) {
        return;
    }
    const auto &plane = image.plane(0);
    const auto *src = plane.basePtr + static_cast<size_t>(crop_top) * plane.rowStride + crop_left * 3;
    int src_line_size = plane.rowStride;
    auto *dst = output.deviceData<float>(output_index);
    int dst_width = output.dim(3);
    int dst_height = output.dim(2);
    auto stream = output.stream();
    int jobs = dst_width * dst_height;
    auto grid  = video_pipeline::cuda::grid_dims(jobs);
    auto block = video_pipeline::cuda::block_dims(jobs);
    resize_pad_rgb_to_tensor_opencv_cuda_kernel<<<grid, block, 0, stream>>>(
        src, src_line_size, crop_width, crop_height, dst, dst_width, dst_height,
        valid_dst_width, valid_dst_height, const_value, norm, normalized_padding, interpolation, jobs);
}

void resizeCubicRGBToTensorWithTableInvoker(const video_pipeline::graph::GpuImage &image,
                                            video_pipeline::graph::GpuTensor      &output,
                                            int                       output_index,
                                            const int     *xofs,
                                            const float   *alpha,
                                            const int     *yofs,
                                            const float   *beta,
                                            uint8_t        const_value,
                                            const Norm    &norm) {
    if (image.format() != video_pipeline::graph::GpuPixelFormat::BGR8 &&
        image.format() != video_pipeline::graph::GpuPixelFormat::RGB8) {
        return;
    }
    const auto &plane = image.plane(0);
    const auto *src = plane.basePtr;
    int src_line_size = plane.rowStride;
    int src_width = image.width();
    int src_height = image.height();
    auto *dst = output.deviceData<float>(output_index);
    int dst_width = output.dim(3);
    int dst_height = output.dim(2);
    auto stream = output.stream();
    int jobs = dst_width * dst_height;
    auto grid  = video_pipeline::cuda::grid_dims(jobs);
    auto block = video_pipeline::cuda::block_dims(jobs);
    resize_cubic_rgb_to_tensor_table_kernel<<<grid, block, 0, stream>>>(
        src, src_line_size, src_width, src_height, dst, dst_width, dst_height,
        xofs, alpha, yofs, beta, const_value, norm, jobs);
}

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
                           bool                      normalized_padding) {
    if (image.format() != video_pipeline::graph::GpuPixelFormat::BGR8 &&
        image.format() != video_pipeline::graph::GpuPixelFormat::RGB8) {
        return;
    }
    const auto &plane = image.plane(0);
    const auto *src = plane.basePtr;
    int src_line_size = plane.rowStride;
    int src_width = image.width();
    int src_height = image.height();
    auto *dst = output.deviceData<float>(output_index);
    int dst_width = output.dim(3);
    int dst_height = output.dim(2);
    auto stream = output.stream();
    int  jobs  = dst_width * dst_height;
    auto grid  = video_pipeline::cuda::grid_dims(jobs);
    auto block = video_pipeline::cuda::block_dims(jobs);

    warp_affine_bgr_to_tensor_kernel<<<grid, block, 0, stream>>>(
        src, src_line_size, src_width, src_height, dst, dst_width, dst_height, const_value,
        matrix_2_3, norm, jobs, interpolation, valid_dst_width, valid_dst_height, clamp_border,
        normalized_padding);
}

}  // namespace detail

namespace detail {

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
                                       const Norm               &norm) {
    if (image.format() != video_pipeline::graph::GpuPixelFormat::BGR8 &&
        image.format() != video_pipeline::graph::GpuPixelFormat::RGB8) {
        return;
    }
    const auto &plane = image.plane(0);
    const auto *src = plane.basePtr;
    int src_line_size = plane.rowStride;
    auto *dst = output.deviceData<float>(output_index);
    int dst_width = output.dim(3);
    int dst_height = output.dim(2);
    auto stream = output.stream();
    int jobs = dst_width * dst_height;
    auto grid  = video_pipeline::cuda::grid_dims(jobs);
    auto block = video_pipeline::cuda::block_dims(jobs);
    resize_area_pad_bgr_to_tensor_table_kernel<<<grid, block, 0, stream>>>(
        src, src_line_size, dst, dst_width, dst_height, resized_width, resized_height,
        pad_left, pad_top, x_offsets, x_indices, x_weights, y_offsets, y_indices,
        y_weights, const_value, norm, jobs);
}

}  // namespace detail

namespace {

__device__ __forceinline__ void sample_perspective_bgr(
    const uint8_t *src,
    int            src_line_size,
    int            src_width,
    int            src_height,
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
    const uint8_t *pixel = src + static_cast<size_t>(y) * src_line_size + x * 3;
    b = pixel[0];
    g = pixel[1];
    r = pixel[2];
}

__global__ void warp_perspective_bgr_kernel(
    const uint8_t *src,
    int            src_line_size,
    int            src_width,
    int            src_height,
    uint8_t       *dst,
    int            dst_width,
    int            dst_height,
    PerspectiveMatrix inverse_matrix,
    const short   *cubic_table,
    bool           rotate_ccw,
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
    int unrotated_width = rotate_ccw ? dst_height : dst_width;
    int qx, qy;
    perspective_detail::perspective_source_coord_q5(
        inverse_matrix, dx, dy, rotate_ccw, unrotated_width, qx, qy);

    int output_values[3] = {0, 0, 0};
    if (interpolation == InterpolationFlags::INTER_NEAREST) {
        int b, g, r;
        sample_perspective_bgr(
            src, src_line_size, src_width, src_height,
            (qx + 16) >> perspective_detail::kInterBits,
            (qy + 16) >> perspective_detail::kInterBits,
            border_mode, border_value, b, g, r);
        output_values[0] = b;
        output_values[1] = g;
        output_values[2] = r;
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
            sample_perspective_bgr(
                src, src_line_size, src_width, src_height,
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
                sample_perspective_bgr(
                    src, src_line_size, src_width, src_height, sx + kx, sy + ky,
                    border_mode, border_value, b, g, r);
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
    uint8_t *output = dst + static_cast<size_t>(position) * 3;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        output[c] = static_cast<uint8_t>(output_values[c]);
    }
}

}  // namespace

void warpPerspectiveBGRInvoker(const video_pipeline::graph::GpuImage &source,
                               video_pipeline::graph::GpuImage &destination,
                               const PerspectiveMatrix &inverse_matrix,
                               const short *cubic_table,
                               bool rotate_ccw,
                               cudaStream_t stream,
                               InterpolationFlags interpolation,
                               BorderTypes border_mode,
                               uint8_t border_value) {
    if ((source.format() != video_pipeline::graph::GpuPixelFormat::BGR8 &&
         source.format() != video_pipeline::graph::GpuPixelFormat::RGB8) ||
        destination.format() != video_pipeline::graph::GpuPixelFormat::BGR8) {
        return;
    }
    const auto &src_plane = source.plane(0);
    const auto &dst_plane = destination.plane(0);
    const auto *src = src_plane.basePtr;
    int src_line_size = src_plane.rowStride;
    int src_width = source.width();
    int src_height = source.height();
    auto *dst = dst_plane.basePtr;
    int dst_width = destination.width();
    int dst_height = destination.height();
    // OpenCV warpPerspective maps INTER_AREA to INTER_LINEAR (imgwarp.cpp).
    if (interpolation == InterpolationFlags::INTER_AREA) {
        interpolation = InterpolationFlags::INTER_LINEAR;
    }
    int jobs = dst_width * dst_height;
    auto grid  = video_pipeline::cuda::grid_dims(jobs);
    auto block = video_pipeline::cuda::block_dims(jobs);
    warp_perspective_bgr_kernel<<<grid, block, 0, stream>>>(
        src, src_line_size, src_width, src_height, dst, dst_width, dst_height,
        inverse_matrix, cubic_table, rotate_ccw, interpolation, border_mode,
        border_value, jobs);
}

}  // namespace video_pipeline::cuda
