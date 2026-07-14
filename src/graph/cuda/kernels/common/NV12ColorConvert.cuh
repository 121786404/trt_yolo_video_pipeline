#pragma once

#include "graph/cuda/kernels/common/PreProcessMath.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace video_pipeline::cuda {

static __device__ __forceinline__ int pmulhw_s16(int value, int coeff) {
    return (value * coeff) >> 16;
}

static __device__ __forceinline__ void yuv_to_bgr_libjpeg_full_range(float  y,
                                                             float  u,
                                                             float  v,
                                                             float &b,
                                                             float &g,
                                                             float &r) {
    int yi = static_cast<int>(y);
    int ui = static_cast<int>(u);
    int vi = static_cast<int>(v);
    int cb = ui - 128;
    int cr = vi - 128;
    constexpr int SCALEBITS      = 16;
    constexpr int ONE_HALF       = 1 << (SCALEBITS - 1);
    constexpr int FIX_1_40200    = static_cast<int>(1.40200f * (1 << SCALEBITS) + 0.5f);
    constexpr int FIX_1_77200    = static_cast<int>(1.77200f * (1 << SCALEBITS) + 0.5f);
    constexpr int FIX_0_71414    = static_cast<int>(0.71414f * (1 << SCALEBITS) + 0.5f);
    constexpr int FIX_0_34414    = static_cast<int>(0.34414f * (1 << SCALEBITS) + 0.5f);
    int rr = yi + ((FIX_1_40200 * cr + ONE_HALF) >> SCALEBITS);
    int bb = yi + ((FIX_1_77200 * cb + ONE_HALF) >> SCALEBITS);
    int gg = yi + (((-FIX_0_34414 * cb + ONE_HALF) + (-FIX_0_71414 * cr)) >> SCALEBITS);
    r      = static_cast<float>(clamp_int(rr, 0, 255));
    b      = static_cast<float>(clamp_int(bb, 0, 255));
    g      = static_cast<float>(clamp_int(gg, 0, 255));
}

static __device__ __forceinline__ void yuv_to_bgr_libswscale_limited_range(float  y,
                                                                float  u,
                                                                float  v,
                                                                float &b,
                                                                float &g,
                                                                float &r) {
    int yi = static_cast<int>(y);
    int ui = static_cast<int>(u);
    int vi = static_cast<int>(v);
    // Match FFmpeg libswscale x86 yuv_420_bgr24_ssse3 for limited-range BT.601.
    int y_term   = pmulhw_s16((yi << 3) - 128, 9539);
    int u_term   = (ui << 3) - 1024;
    int v_term   = (vi << 3) - 1024;
    int b_value  = y_term + pmulhw_s16(u_term, 16525);
    int r_value  = y_term + pmulhw_s16(v_term, 13075);
    int g_chroma = pmulhw_s16(u_term, -3209) + pmulhw_s16(v_term, -6660);
    int g_value  = y_term + g_chroma;
    b            = static_cast<float>(clamp_int(b_value, 0, 255));
    g            = static_cast<float>(clamp_int(g_value, 0, 255));
    r            = static_cast<float>(clamp_int(r_value, 0, 255));
}

static __device__ __forceinline__ void yuv_to_bgr_libswscale_limited_range_u8(int  y,
                                                                   int  u,
                                                                   int  v,
                                                                   int &b,
                                                                   int &g,
                                                                   int &r) {
    int y_term   = pmulhw_s16((y << 3) - 128, 9539);
    int u_term   = (u << 3) - 1024;
    int v_term   = (v << 3) - 1024;
    int b_value  = y_term + pmulhw_s16(u_term, 16525);
    int r_value  = y_term + pmulhw_s16(v_term, 13075);
    int g_chroma = pmulhw_s16(u_term, -3209) + pmulhw_s16(v_term, -6660);
    int g_value  = y_term + g_chroma;
    b            = clamp_int(b_value, 0, 255);
    g            = clamp_int(g_value, 0, 255);
    r            = clamp_int(r_value, 0, 255);
}

// Match FFmpeg libswscale x86 yuvj420p -> bgr24 SSSE3 conversion.  Unlike the
// libjpeg profile, libswscale uses nearest 4:2:0 chroma and pmulhw arithmetic.
static __device__ __forceinline__ void yuv_to_bgr_libswscale_full_range_u8(int  y,
                                                                          int  u,
                                                                          int  v,
                                                                          int &b,
                                                                          int &g,
                                                                          int &r) {
    int u_term   = (u << 3) - 1024;
    int v_term   = (v << 3) - 1024;
    int b_value  = y + pmulhw_s16(u_term, 14516);
    int r_value  = y + pmulhw_s16(v_term, 11485);
    int g_value  = y + pmulhw_s16(u_term, -2819) + pmulhw_s16(v_term, -5850);
    b            = clamp_int(b_value, 0, 255);
    g            = clamp_int(g_value, 0, 255);
    r            = clamp_int(r_value, 0, 255);
}

// OpenCV modules/imgproc/src/color_yuv.simd.hpp: YUV420sp -> RGB, BT.601
// limited-range path (ITUR_BT_601_* constants, 20-bit fixed-point arithmetic).
static __device__ __forceinline__ void yuv_to_bgr_opencv_limited_range_u8(int  y,
                                                                         int  u,
                                                                         int  v,
                                                                         int &b,
                                                                         int &g,
                                                                         int &r) {
    constexpr int SHIFT = 20;
    constexpr int CY    = 1220542;
    constexpr int CUB   = 2116026;
    constexpr int CUG   = -409993;
    constexpr int CVG   = -852492;
    constexpr int CVR   = 1673527;
    int yy = max(0, y - 16) * CY;
    int uu = u - 128;
    int vv = v - 128;
    int round = 1 << (SHIFT - 1);
    b = clamp_int((yy + CUB * uu + round) >> SHIFT, 0, 255);
    g = clamp_int((yy + CUG * uu + CVG * vv + round) >> SHIFT, 0, 255);
    r = clamp_int((yy + CVR * vv + round) >> SHIFT, 0, 255);
}

static __device__ __forceinline__ float sample_nv12_chroma_nearest(const uint8_t *uv_plane,
                                                                   int            linesize,
                                                                   int            src_width,
                                                                   int            src_height,
                                                                   int            dx,
                                                                   int            dy,
                                                                   int            uv_index) {
    int cw = src_width >> 1;
    int ch = src_height >> 1;
    int cx = clamp_int(dx >> 1, 0, cw - 1);
    int cy = clamp_int(dy >> 1, 0, ch - 1);
    return static_cast<float>(uv_plane[cy * linesize + 2 * cx + uv_index]);
}

static __device__ __forceinline__ void sample_nv12_chroma_pair_nearest(const uint8_t *uv_plane,
                                                                       int            linesize,
                                                                       int            src_width,
                                                                       int            src_height,
                                                                       int            dx,
                                                                       int            dy,
                                                                       int           &u,
                                                                       int           &v) {
    int cw = src_width >> 1;
    int ch = src_height >> 1;
    int cx = clamp_int(dx >> 1, 0, cw - 1);
    int cy = clamp_int(dy >> 1, 0, ch - 1);
    auto uv = *reinterpret_cast<const uint16_t *>(uv_plane + cy * linesize + (cx << 1));
    u       = uv & 0xff;
    v       = (uv >> 8) & 0xff;
}

static __device__ __forceinline__ void sample_nv12_libswscale_limited_bgr(const uint8_t *y_plane,
                                                               const uint8_t *uv_plane,
                                                               int            linesize,
                                                               int            src_width,
                                                               int            src_height,
                                                               int            x,
                                                               int            y,
                                                               float         &b,
                                                               float         &g,
                                                               float         &r) {
    int bi, gi, ri;
    x     = clamp_int(x, 0, src_width - 1);
    y     = clamp_int(y, 0, src_height - 1);
    int Y = static_cast<int>(y_plane[y * linesize + x]);
    int U = static_cast<int>(
        sample_nv12_chroma_nearest(uv_plane, linesize, src_width, src_height, x, y, 0));
    int V = static_cast<int>(
        sample_nv12_chroma_nearest(uv_plane, linesize, src_width, src_height, x, y, 1));
    yuv_to_bgr_libswscale_limited_range_u8(Y, U, V, bi, gi, ri);
    b = static_cast<float>(bi);
    g = static_cast<float>(gi);
    r = static_cast<float>(ri);
}

static __device__ __forceinline__ void sample_nv12_libswscale_limited_bgr_u8(const uint8_t *y_plane,
                                                                  const uint8_t *uv_plane,
                                                                  int            linesize,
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
    int Y = static_cast<int>(y_plane[y * linesize + x]);
    int U = static_cast<int>(
        sample_nv12_chroma_nearest(uv_plane, linesize, src_width, src_height, x, y, 0));
    int V = static_cast<int>(
        sample_nv12_chroma_nearest(uv_plane, linesize, src_width, src_height, x, y, 1));
    yuv_to_bgr_libswscale_limited_range_u8(Y, U, V, b, g, r);
}

static __device__ __forceinline__ void sample_nv12_libswscale_full_bgr_u8(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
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
    int Y, U, V;
    Y = y_plane[y * linesize + x];
    sample_nv12_chroma_pair_nearest(uv_plane, linesize, src_width, src_height, x, y, U, V);
    yuv_to_bgr_libswscale_full_range_u8(Y, U, V, b, g, r);
}

static __device__ __forceinline__ void sample_nv12_libswscale_full_bgr(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
    int            src_width,
    int            src_height,
    int            x,
    int            y,
    float         &b,
    float         &g,
    float         &r) {
    int bi, gi, ri;
    x = clamp_int(x, 0, src_width - 1);
    y = clamp_int(y, 0, src_height - 1);
    sample_nv12_libswscale_full_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x, y, 0, bi, gi, ri);
    b = static_cast<float>(bi);
    g = static_cast<float>(gi);
    r = static_cast<float>(ri);
}

static __device__ __forceinline__ void sample_nv12_opencv_limited_bgr_u8(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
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
    int U, V;
    int Y = y_plane[y * linesize + x];
    sample_nv12_chroma_pair_nearest(uv_plane, linesize, src_width, src_height, x, y, U, V);
    yuv_to_bgr_opencv_limited_range_u8(Y, U, V, b, g, r);
}

static __device__ __forceinline__ void sample_nv12_opencv_limited_bgr(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
    int            src_width,
    int            src_height,
    int            x,
    int            y,
    float         &b,
    float         &g,
    float         &r) {
    int bi, gi, ri;
    x = clamp_int(x, 0, src_width - 1);
    y = clamp_int(y, 0, src_height - 1);
    sample_nv12_opencv_limited_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x, y, 0, bi, gi, ri);
    b = static_cast<float>(bi);
    g = static_cast<float>(gi);
    r = static_cast<float>(ri);
}

static __device__ __forceinline__ void sample_nv12_libswscale_limited_bgr_bilinear(const uint8_t *y_plane,
                                                                        const uint8_t *uv_plane,
                                                                        int            linesize,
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
    sample_nv12_libswscale_limited_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x0, y0, const_value, b00, g00, r00);
    sample_nv12_libswscale_limited_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x0 + 1, y0, const_value, b01, g01, r01);
    sample_nv12_libswscale_limited_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x0, y0 + 1, const_value, b10, g10, r10);
    sample_nv12_libswscale_limited_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x0 + 1, y0 + 1, const_value, b11, g11, r11);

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

static __device__ __forceinline__ void sample_nv12_libswscale_full_bgr_bilinear(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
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
    sample_nv12_libswscale_full_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x0, y0, const_value, b00, g00, r00);
    sample_nv12_libswscale_full_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x0 + 1, y0, const_value, b01, g01, r01);
    sample_nv12_libswscale_full_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x0, y0 + 1, const_value, b10, g10, r10);
    sample_nv12_libswscale_full_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x0 + 1, y0 + 1, const_value, b11, g11, r11);
    b = static_cast<float>((b00 * w00 + b01 * w01 + b10 * w10 + b11 * w11 +
                            INTER_REMAP_COEF_DELTA) >> INTER_REMAP_COEF_BITS);
    g = static_cast<float>((g00 * w00 + g01 * w01 + g10 * w10 + g11 * w11 +
                            INTER_REMAP_COEF_DELTA) >> INTER_REMAP_COEF_BITS);
    r = static_cast<float>((r00 * w00 + r01 * w01 + r10 * w10 + r11 * w11 +
                            INTER_REMAP_COEF_DELTA) >> INTER_REMAP_COEF_BITS);
}

static __device__ __forceinline__ void sample_nv12_opencv_limited_bgr_bilinear(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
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
    sample_nv12_opencv_limited_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x0, y0, const_value, b00, g00, r00);
    sample_nv12_opencv_limited_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x0 + 1, y0, const_value, b01, g01, r01);
    sample_nv12_opencv_limited_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x0, y0 + 1, const_value, b10, g10, r10);
    sample_nv12_opencv_limited_bgr_u8(
        y_plane, uv_plane, linesize, src_width, src_height, x0 + 1, y0 + 1, const_value, b11, g11, r11);
    b = static_cast<float>((b00 * w00 + b01 * w01 + b10 * w10 + b11 * w11 +
                            INTER_REMAP_COEF_DELTA) >> INTER_REMAP_COEF_BITS);
    g = static_cast<float>((g00 * w00 + g01 * w01 + g10 * w10 + g11 * w11 +
                            INTER_REMAP_COEF_DELTA) >> INTER_REMAP_COEF_BITS);
    r = static_cast<float>((r00 * w00 + r01 * w01 + r10 * w10 + r11 * w11 +
                            INTER_REMAP_COEF_DELTA) >> INTER_REMAP_COEF_BITS);
}

static __device__ __forceinline__ float sample_nv12_libjpeg_chroma_fancy(const uint8_t *uv_plane,
                                                                 int            linesize,
                                                                 int            src_width,
                                                                 int            src_height,
                                                                 int            dx,
                                                                 int            dy,
                                                                 int            uv_index);

static __device__ __forceinline__ void sample_nv12_libjpeg_full_bgr_u8(const uint8_t *y_plane,
                                                               const uint8_t *uv_plane,
                                                               int            linesize,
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
    int Y = static_cast<int>(y_plane[y * linesize + x]);
    // Full-range JPEG image path must match ImageDecodeNode YUV420->RGB conversion:
    // upsample 4:2:0 chroma with the same fancy filter before cubic RGB resize.
    int U = static_cast<int>(sample_nv12_libjpeg_chroma_fancy(uv_plane, linesize, src_width, src_height, x, y, 0));
    int V = static_cast<int>(sample_nv12_libjpeg_chroma_fancy(uv_plane, linesize, src_width, src_height, x, y, 1));
    float bf, gf, rf;
    yuv_to_bgr_libjpeg_full_range(static_cast<float>(Y), static_cast<float>(U), static_cast<float>(V), bf, gf, rf);
    b = static_cast<int>(bf);
    g = static_cast<int>(gf);
    r = static_cast<int>(rf);
}

static __device__ __forceinline__ void sample_nv12_libjpeg_full_bgr_bilinear(const uint8_t *y_plane,
                                                                     const uint8_t *uv_plane,
                                                                     int            linesize,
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
    sample_nv12_libjpeg_full_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height, x0, y0,
                            const_value, b00, g00, r00);
    sample_nv12_libjpeg_full_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height, x0 + 1, y0,
                            const_value, b01, g01, r01);
    sample_nv12_libjpeg_full_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height, x0, y0 + 1,
                            const_value, b10, g10, r10);
    sample_nv12_libjpeg_full_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height, x0 + 1, y0 + 1,
                            const_value, b11, g11, r11);

    b = static_cast<float>((b00 * w00 + b01 * w01 + b10 * w10 + b11 * w11 +
                            INTER_REMAP_COEF_DELTA) >> INTER_REMAP_COEF_BITS);
    g = static_cast<float>((g00 * w00 + g01 * w01 + g10 * w10 + g11 * w11 +
                            INTER_REMAP_COEF_DELTA) >> INTER_REMAP_COEF_BITS);
    r = static_cast<float>((r00 * w00 + r01 * w01 + r10 * w10 + r11 * w11 +
                            INTER_REMAP_COEF_DELTA) >> INTER_REMAP_COEF_BITS);
}

static __device__ __forceinline__ void sample_nv12_libjpeg_full_bgr_cubic(const uint8_t *y_plane,
                                                                  const uint8_t *uv_plane,
                                                                  int            linesize,
                                                                  int            src_width,
                                                                  int            src_height,
                                                                  float          src_x,
                                                                  float          src_y,
                                                                  float         &b,
                                                                  float         &g,
                                                                  float         &r) {
    int ix = static_cast<int>(floorf(src_x));
    int iy = static_cast<int>(floorf(src_y));
    float sum_b = 0.f, sum_g = 0.f, sum_r = 0.f;
    for (int yy = -1; yy <= 2; ++yy) {
        float wy = cubic_weight_opencv(src_y - static_cast<float>(iy + yy));
        int sy = clamp_int(iy + yy, 0, src_height - 1);
        for (int xx = -1; xx <= 2; ++xx) {
            float wx = cubic_weight_opencv(src_x - static_cast<float>(ix + xx));
            int sx = clamp_int(ix + xx, 0, src_width - 1);
            int pb, pg, pr;
            sample_nv12_libjpeg_full_bgr_u8(y_plane, uv_plane, linesize, src_width, src_height, sx, sy, 0, pb, pg, pr);
            float w = wx * wy;
            sum_b += static_cast<float>(pb) * w;
            sum_g += static_cast<float>(pg) * w;
            sum_r += static_cast<float>(pr) * w;
        }
    }
    b = yuv_to_u8(sum_b);
    g = yuv_to_u8(sum_g);
    r = yuv_to_u8(sum_r);
}

static __device__ __forceinline__ void sample_nv12_libswscale_limited_bgr_cubic(const uint8_t *y_plane,
                                                                     const uint8_t *uv_plane,
                                                                     int            linesize,
                                                                     int            src_width,
                                                                     int            src_height,
                                                                     float          src_x,
                                                                     float          src_y,
                                                                     float         &b,
                                                                     float         &g,
                                                                     float         &r) {
    int ix = static_cast<int>(floorf(src_x));
    int iy = static_cast<int>(floorf(src_y));
    float sum_b = 0.f, sum_g = 0.f, sum_r = 0.f;
    for (int yy = -1; yy <= 2; ++yy) {
        float wy = cubic_weight_opencv(src_y - static_cast<float>(iy + yy));
        int sy = clamp_int(iy + yy, 0, src_height - 1);
        for (int xx = -1; xx <= 2; ++xx) {
            float wx = cubic_weight_opencv(src_x - static_cast<float>(ix + xx));
            int sx = clamp_int(ix + xx, 0, src_width - 1);
            float pb, pg, pr;
            sample_nv12_libswscale_limited_bgr(y_plane, uv_plane, linesize, src_width, src_height, sx, sy, pb, pg, pr);
            float w = wx * wy;
            sum_b += pb * w;
            sum_g += pg * w;
            sum_r += pr * w;
        }
    }
    b = yuv_to_u8(sum_b);
    g = yuv_to_u8(sum_g);
    r = yuv_to_u8(sum_r);
}

static __device__ __forceinline__ void sample_nv12_libswscale_full_bgr_cubic(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
    int            src_width,
    int            src_height,
    float          src_x,
    float          src_y,
    float         &b,
    float         &g,
    float         &r) {
    int ix = static_cast<int>(floorf(src_x));
    int iy = static_cast<int>(floorf(src_y));
    float sum_b = 0.f, sum_g = 0.f, sum_r = 0.f;
    for (int yy = -1; yy <= 2; ++yy) {
        float wy = cubic_weight_opencv(src_y - static_cast<float>(iy + yy));
        int sy = clamp_int(iy + yy, 0, src_height - 1);
        for (int xx = -1; xx <= 2; ++xx) {
            float wx = cubic_weight_opencv(src_x - static_cast<float>(ix + xx));
            int sx = clamp_int(ix + xx, 0, src_width - 1);
            float pb, pg, pr;
            sample_nv12_libswscale_full_bgr(
                y_plane, uv_plane, linesize, src_width, src_height, sx, sy, pb, pg, pr);
            float w = wx * wy;
            sum_b += pb * w;
            sum_g += pg * w;
            sum_r += pr * w;
        }
    }
    b = yuv_to_u8(sum_b);
    g = yuv_to_u8(sum_g);
    r = yuv_to_u8(sum_r);
}

static __device__ __forceinline__ void sample_nv12_opencv_limited_bgr_cubic(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int            linesize,
    int            src_width,
    int            src_height,
    float          src_x,
    float          src_y,
    float         &b,
    float         &g,
    float         &r) {
    int ix = static_cast<int>(floorf(src_x));
    int iy = static_cast<int>(floorf(src_y));
    float sum_b = 0.f, sum_g = 0.f, sum_r = 0.f;
    for (int yy = -1; yy <= 2; ++yy) {
        float wy = cubic_weight_opencv(src_y - static_cast<float>(iy + yy));
        int sy = clamp_int(iy + yy, 0, src_height - 1);
        for (int xx = -1; xx <= 2; ++xx) {
            float wx = cubic_weight_opencv(src_x - static_cast<float>(ix + xx));
            int sx = clamp_int(ix + xx, 0, src_width - 1);
            float pb, pg, pr;
            sample_nv12_opencv_limited_bgr(
                y_plane, uv_plane, linesize, src_width, src_height, sx, sy, pb, pg, pr);
            float w = wx * wy;
            sum_b += pb * w;
            sum_g += pg * w;
            sum_r += pr * w;
        }
    }
    b = yuv_to_u8(sum_b);
    g = yuv_to_u8(sum_g);
    r = yuv_to_u8(sum_r);
}

static __device__ __forceinline__ float sample_nv12_libjpeg_chroma_fancy(const uint8_t *uv_plane,
                                                                 int            linesize,
                                                                 int            src_width,
                                                                 int            src_height,
                                                                 int            dx,
                                                                 int            dy,
                                                                 int            uv_index) {
    int cw = (src_width + 1) >> 1;
    int ch = (src_height + 1) >> 1;
    int cx = dx >> 1;
    int cy = dy >> 1;

    int near_y = clamp_int(cy, 0, ch - 1);
    int far_y  = clamp_int((dy & 1) ? cy + 1 : cy - 1, 0, ch - 1);

    auto colsum = [&](int x) {
        x = clamp_int(x, 0, cw - 1);
        int near_value = uv_plane[near_y * linesize + 2 * x + uv_index];
        int far_value  = uv_plane[far_y * linesize + 2 * x + uv_index];
        return near_value * 3 + far_value;
    };

    int thiscolsum = colsum(cx);
    int value;
    if ((dx & 1) == 0) {
        value = (cx == 0) ? ((thiscolsum * 4 + 8) >> 4)
                          : ((thiscolsum * 3 + colsum(cx - 1) + 8) >> 4);
    } else {
        value = (cx >= cw - 1) ? ((thiscolsum * 4 + 7) >> 4)
                               : ((thiscolsum * 3 + colsum(cx + 1) + 7) >> 4);
    }
    return static_cast<float>(value);
}

}  // namespace video_pipeline::cuda
