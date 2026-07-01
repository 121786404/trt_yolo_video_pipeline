//
// Created by lijin on 2023/12/21.
//

#include <cstdint>
#include "PreProcess.cuh"
#include "cuda_kernels/cuda_tools/cuda_tools.h"
#include <cuda_runtime.h>
#include <iostream>

namespace CUDA {

using namespace CUDATools;

Norm Norm::mean_std(const float mean[3],
                    const float std[3],
                    float       alpha,
                    ChannelType channel_type) {
    Norm out;
    out.type         = NormType::MeanStd;
    out.alpha        = alpha;
    out.channel_type = channel_type;
    memcpy(out.mean, mean, sizeof(out.mean));
    memcpy(out.std, std, sizeof(out.std));
    return out;
}

Norm Norm::alpha_beta(float alpha, float beta, ChannelType channel_type) {
    Norm out;
    out.type         = NormType::AlphaBeta;
    out.alpha        = alpha;
    out.beta         = beta;
    out.channel_type = channel_type;
    return out;
}

Norm Norm::None() {
    return {};
}

#define INTER_RESIZE_COEF_BITS 11
#define INTER_RESIZE_COEF_SCALE (1 << INTER_RESIZE_COEF_BITS)
#define CAST_BITS (INTER_RESIZE_COEF_BITS << 1)
template <typename _T>
static __inline__ __device__ _T limit(_T value, _T low, _T high) {
    return value < low ? low : (value > high ? high : value);
}

static __inline__ __device__ int resize_cast(int value) {
    return (value + (1 << (CAST_BITS - 1))) >> CAST_BITS;
}

__global__ void resize_bilinear_and_normalize_kernel(uint8_t *src,
                                                     int      src_line_size,
                                                     int      src_width,
                                                     int      src_height,
                                                     float   *dst,
                                                     int      dst_width,
                                                     int      dst_height,
                                                     float    sx,
                                                     float    sy,
                                                     Norm     norm,
                                                     int      edge) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge)
        return;

    int   dx    = position % dst_width;
    int   dy    = position / dst_width;
    float src_x = (dx + 0.5f) * sx - 0.5f;
    float src_y = (dy + 0.5f) * sy - 0.5f;
    float c0, c1, c2;

    int y_low  = floorf(src_y);
    int x_low  = floorf(src_x);
    int y_high = limit(y_low + 1, 0, src_height - 1);
    int x_high = limit(x_low + 1, 0, src_width - 1);
    y_low      = limit(y_low, 0, src_height - 1);
    x_low      = limit(x_low, 0, src_width - 1);

    int ly = rint((src_y - y_low) * INTER_RESIZE_COEF_SCALE);
    int lx = rint((src_x - x_low) * INTER_RESIZE_COEF_SCALE);
    int hy = INTER_RESIZE_COEF_SCALE - ly;
    int hx = INTER_RESIZE_COEF_SCALE - lx;
    int w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
    //    float   *pdst = dst + dy * dst_width + dx * 3;
    uint8_t *v1 = src + y_low * src_line_size + x_low * 3;
    uint8_t *v2 = src + y_low * src_line_size + x_high * 3;
    uint8_t *v3 = src + y_high * src_line_size + x_low * 3;
    uint8_t *v4 = src + y_high * src_line_size + x_high * 3;

    c0 = resize_cast(w1 * v1[0] + w2 * v2[0] + w3 * v3[0] + w4 * v4[0]);
    c1 = resize_cast(w1 * v1[1] + w2 * v2[1] + w3 * v3[1] + w4 * v4[1]);
    c2 = resize_cast(w1 * v1[2] + w2 * v2[2] + w3 * v3[2] + w4 * v4[2]);

    if (norm.channel_type == ChannelType::Invert) {
        float t = c2;
        c2      = c0;
        c0      = t;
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

__global__ void warp_perspective_kernel(uint8_t *src,
                                        int      src_line_size,
                                        int      src_width,
                                        int      src_height,
                                        float   *dst,
                                        int      dst_width,
                                        int      dst_height,
                                        uint8_t  const_value_st,
                                        float   *warp_affine_matrix_3_3,
                                        Norm     norm,
                                        int      edge) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge)
        return;

    float m_x1 = warp_affine_matrix_3_3[0];
    float m_y1 = warp_affine_matrix_3_3[1];
    float m_z1 = warp_affine_matrix_3_3[2];

    float m_x2 = warp_affine_matrix_3_3[3];
    float m_y2 = warp_affine_matrix_3_3[4];
    float m_z2 = warp_affine_matrix_3_3[5];

    float m_x3 = warp_affine_matrix_3_3[6];
    float m_y3 = warp_affine_matrix_3_3[7];
    float m_z3 = warp_affine_matrix_3_3[8];

    int dx = position % dst_width;
    int dy = position / dst_width;

    // 原图位置
    float src_x = (m_x1 * dx + m_y1 * dy + m_z1) / (m_x3 * dx + m_y3 * dy + m_z3);
    float src_y = (m_x2 * dx + m_y2 * dy + m_z2) / (m_x3 * dx + m_y3 * dy + m_z3);
    float c0, c1, c2;

    if (src_x <= -1 || src_x >= src_width || src_y <= -1 || src_y >= src_height) {
        // out of range
        c0 = const_value_st;
        c1 = const_value_st;
        c2 = const_value_st;
    } else {
        int y_low  = floorf(src_y);
        int x_low  = floorf(src_x);
        int y_high = y_low + 1;
        int x_high = x_low + 1;

        uint8_t  const_value[] = {const_value_st, const_value_st, const_value_st};
        float    ly            = src_y - y_low;
        float    lx            = src_x - x_low;
        float    hy            = 1 - ly;
        float    hx            = 1 - lx;
        float    w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
        uint8_t *v1 = const_value;
        uint8_t *v2 = const_value;
        uint8_t *v3 = const_value;
        uint8_t *v4 = const_value;
        if (y_low >= 0) {
            if (x_low >= 0)
                v1 = src + y_low * src_line_size + x_low * 3;

            if (x_high < src_width)
                v2 = src + y_low * src_line_size + x_high * 3;
        }

        if (y_high < src_height) {
            if (x_low >= 0)
                v3 = src + y_high * src_line_size + x_low * 3;

            if (x_high < src_width)
                v4 = src + y_high * src_line_size + x_high * 3;
        }

        // same to opencv
        c0 = floorf(w1 * v1[0] + w2 * v2[0] + w3 * v3[0] + w4 * v4[0] + 0.5f);
        c1 = floorf(w1 * v1[1] + w2 * v2[1] + w3 * v3[1] + w4 * v4[1] + 0.5f);
        c2 = floorf(w1 * v1[2] + w2 * v2[2] + w3 * v3[2] + w4 * v4[2] + 0.5f);
    }

    if (norm.channel_type == ChannelType::Invert) {
        float t = c2;
        c2      = c0;
        c0      = t;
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

__global__ void warp_affine_bilinear_and_normalize_plane_kernel(uint8_t *src,
                                                                int      src_line_size,
                                                                int      src_width,
                                                                int      src_height,
                                                                float   *dst,
                                                                int      dst_width,
                                                                int      dst_height,
                                                                uint8_t  const_value_st,
                                                                float   *warp_affine_matrix_2_3,
                                                                Norm     norm,
                                                                int      edge) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge)
        return;

    float m_x1 = warp_affine_matrix_2_3[0];
    float m_y1 = warp_affine_matrix_2_3[1];
    float m_z1 = warp_affine_matrix_2_3[2];
    float m_x2 = warp_affine_matrix_2_3[3];
    float m_y2 = warp_affine_matrix_2_3[4];
    float m_z2 = warp_affine_matrix_2_3[5];

    int   dx    = position % dst_width;
    int   dy    = position / dst_width;
    float src_x = m_x1 * dx + m_y1 * dy + m_z1;
    float src_y = m_x2 * dx + m_y2 * dy + m_z2;
    float c0, c1, c2;

    if (src_x <= -1 || src_x >= src_width || src_y <= -1 || src_y >= src_height) {
        // out of range
        c0 = const_value_st;
        c1 = const_value_st;
        c2 = const_value_st;
    } else {
        int y_low  = floorf(src_y);
        int x_low  = floorf(src_x);
        int y_high = y_low + 1;
        int x_high = x_low + 1;

        uint8_t  const_value[] = {const_value_st, const_value_st, const_value_st};
        float    ly            = src_y - y_low;
        float    lx            = src_x - x_low;
        float    hy            = 1 - ly;
        float    hx            = 1 - lx;
        float    w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
        uint8_t *v1 = const_value;
        uint8_t *v2 = const_value;
        uint8_t *v3 = const_value;
        uint8_t *v4 = const_value;
        if (y_low >= 0) {
            if (x_low >= 0)
                v1 = src + y_low * src_line_size + x_low * 3;

            if (x_high < src_width)
                v2 = src + y_low * src_line_size + x_high * 3;
        }

        if (y_high < src_height) {
            if (x_low >= 0)
                v3 = src + y_high * src_line_size + x_low * 3;

            if (x_high < src_width)
                v4 = src + y_high * src_line_size + x_high * 3;
        }

        // same to opencv
        c0 = floorf(w1 * v1[0] + w2 * v2[0] + w3 * v3[0] + w4 * v4[0] + 0.5f);
        c1 = floorf(w1 * v1[1] + w2 * v2[1] + w3 * v3[1] + w4 * v4[1] + 0.5f);
        c2 = floorf(w1 * v1[2] + w2 * v2[2] + w3 * v3[2] + w4 * v4[2] + 0.5f);
    }

    if (norm.channel_type == ChannelType::Invert) {
        float t = c2;
        c2      = c0;
        c0      = t;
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

// 融合核：先在 NV12/YUV 空间做 仿射缩放(letterbox)+双线性插值 到模型入口尺寸，
// 再逐像素 YUV→RGB（每像素只转 1 次）+ 归一化 + CHW，一次写进模型输入张量。
__global__ void warp_affine_nv12_to_tensor_kernel(const uint8_t *y_plane,
                                                  const uint8_t *uv_plane,
                                                  int            linesize,
                                                  int            src_width,
                                                  int            src_height,
                                                  float         *dst,
                                                  int            dst_width,
                                                  int            dst_height,
                                                  uint8_t        const_value_st,
                                                  float         *warp_affine_matrix_2_3,
                                                  Norm           norm,
                                                  int            edge) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge)
        return;

    int   dx = position % dst_width;
    int   dy = position / dst_width;
    float c0, c1, c2;

    // —— 快路径：源尺寸与模型入口尺寸一致 → 无需缩放，跳过仿射+双线性，按整数坐标直取像素 ——
    // (此时仿射矩阵恒为单位变换、双线性权重恒为 0，结果与一般路径完全一致，仅省掉矩阵乘/16 次
    //  采样/边界判断。解码器已硬件缩放到模型尺寸时即走这里。)
    if (src_width == dst_width && src_height == dst_height) {
        float Yv = y_plane[dy * linesize + dx];
        int   cx = dx >> 1, cy = dy >> 1;
        float Uv = uv_plane[cy * linesize + 2 * cx];
        float Vv = uv_plane[cy * linesize + 2 * cx + 1];
        float t  = 1.164f * (Yv - 16.0f);
        c0       = fminf(fmaxf(t + 2.018f * (Uv - 128.0f), 0.0f), 255.0f);  // B
        c1 = fminf(fmaxf(t - 0.813f * (Vv - 128.0f) - 0.391f * (Uv - 128.0f), 0.0f), 255.0f);  // G
        c2 = fminf(fmaxf(t + 1.596f * (Vv - 128.0f), 0.0f), 255.0f);  // R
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
        // letterbox 填充
        c0 = const_value_st;
        c1 = const_value_st;
        c2 = const_value_st;
    } else {
        // —— 1) 在 YUV 空间双线性插值(resize 到模型尺寸) ——
        // 亮度 Y：源全分辨率，clamp-to-edge
        int   x0 = (int)floorf(src_x), y0 = (int)floorf(src_y);
        float lx = src_x - x0, ly = src_y - y0;
        int   x1 = x0 + 1, y1 = y0 + 1;
        x0 = max(0, min(src_width - 1, x0));
        x1 = max(0, min(src_width - 1, x1));
        y0 = max(0, min(src_height - 1, y0));
        y1 = max(0, min(src_height - 1, y1));
        float Y00 = y_plane[y0 * linesize + x0];
        float Y01 = y_plane[y0 * linesize + x1];
        float Y10 = y_plane[y1 * linesize + x0];
        float Y11 = y_plane[y1 * linesize + x1];
        float Yv  = (1 - ly) * ((1 - lx) * Y00 + lx * Y01) + ly * ((1 - lx) * Y10 + lx * Y11);

        // 色度 U/V：半分辨率(交错)，在 chroma 平面双线性
        int   cw = src_width / 2, ch = src_height / 2;
        float cxf = src_x * 0.5f, cyf = src_y * 0.5f;
        int   cx0 = (int)floorf(cxf), cy0 = (int)floorf(cyf);
        float clx = cxf - cx0, cly = cyf - cy0;
        int   cx1 = cx0 + 1, cy1 = cy0 + 1;
        cx0 = max(0, min(cw - 1, cx0));
        cx1 = max(0, min(cw - 1, cx1));
        cy0 = max(0, min(ch - 1, cy0));
        cy1 = max(0, min(ch - 1, cy1));
        float U00 = uv_plane[cy0 * linesize + 2 * cx0], V00 = uv_plane[cy0 * linesize + 2 * cx0 + 1];
        float U01 = uv_plane[cy0 * linesize + 2 * cx1], V01 = uv_plane[cy0 * linesize + 2 * cx1 + 1];
        float U10 = uv_plane[cy1 * linesize + 2 * cx0], V10 = uv_plane[cy1 * linesize + 2 * cx0 + 1];
        float U11 = uv_plane[cy1 * linesize + 2 * cx1], V11 = uv_plane[cy1 * linesize + 2 * cx1 + 1];
        float Uv = (1 - cly) * ((1 - clx) * U00 + clx * U01) + cly * ((1 - clx) * U10 + clx * U11);
        float Vv = (1 - cly) * ((1 - clx) * V00 + clx * V01) + cly * ((1 - clx) * V10 + clx * V11);

        // —— 2) YUV → RGB（每像素只转一次）——
        float t = 1.164f * (Yv - 16.0f);
        c0      = fminf(fmaxf(t + 2.018f * (Uv - 128.0f), 0.0f), 255.0f);  // B
        c1 = fminf(fmaxf(t - 0.813f * (Vv - 128.0f) - 0.391f * (Uv - 128.0f), 0.0f), 255.0f);  // G
        c2 = fminf(fmaxf(t + 1.596f * (Vv - 128.0f), 0.0f), 255.0f);  // R
    }
    }  // end else(需缩放路径)

    if (norm.channel_type == ChannelType::Invert) {
        float t = c2;
        c2      = c0;
        c0      = t;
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

__global__ void warp_affine_bilinear_and_normalize_focus_kernel(uint8_t *src,
                                                                int      src_line_size,
                                                                int      src_width,
                                                                int      src_height,
                                                                float   *dst,
                                                                int      dst_width,
                                                                int      dst_height,
                                                                uint8_t  const_value_st,
                                                                float   *warp_affine_matrix_1_3,
                                                                Norm     norm,
                                                                int      edge) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge)
        return;

    float m_k  = *warp_affine_matrix_1_3++;
    float m_b0 = *warp_affine_matrix_1_3++;
    float m_b1 = *warp_affine_matrix_1_3++;

    int   dx    = position % dst_width;
    int   dy    = position / dst_width;
    float src_x = m_k * dx + m_b0;
    float src_y = m_k * dy + m_b1;
    float c0, c1, c2;

    if (src_x <= -1 || src_x >= src_width || src_y <= -1 || src_y >= src_height) {
        // out of range
        c0 = const_value_st;
        c1 = const_value_st;
        c2 = const_value_st;
    } else {
        int y_low  = floorf(src_y);
        int x_low  = floorf(src_x);
        int y_high = y_low + 1;
        int x_high = x_low + 1;

        uint8_t  const_value[] = {const_value_st, const_value_st, const_value_st};
        float    ly            = src_y - y_low;
        float    lx            = src_x - x_low;
        float    hy            = 1 - ly;
        float    hx            = 1 - lx;
        float    w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
        uint8_t *v1 = const_value;
        uint8_t *v2 = const_value;
        uint8_t *v3 = const_value;
        uint8_t *v4 = const_value;
        if (y_low >= 0) {
            if (x_low >= 0)
                v1 = src + y_low * src_line_size + x_low * 3;

            if (x_high < src_width)
                v2 = src + y_low * src_line_size + x_high * 3;
        }

        if (y_high < src_height) {
            if (x_low >= 0)
                v3 = src + y_high * src_line_size + x_low * 3;

            if (x_high < src_width)
                v4 = src + y_high * src_line_size + x_high * 3;
        }

        // same to opencv
        c0 = floorf(w1 * v1[0] + w2 * v2[0] + w3 * v3[0] + w4 * v4[0] + 0.5f);
        c1 = floorf(w1 * v1[1] + w2 * v2[1] + w3 * v3[1] + w4 * v4[1] + 0.5f);
        c2 = floorf(w1 * v1[2] + w2 * v2[2] + w3 * v3[2] + w4 * v4[2] + 0.5f);
    }

    if (norm.channel_type == ChannelType::Invert) {
        float t = c2;
        c2      = c0;
        c0      = t;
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

    int after_focus_width  = dst_width / 2;
    int after_focus_height = dst_height / 2;
    int fdx                = dx / 2;
    int fdy                = dy / 2;
    int fc                 = ((dx % 2) << 1) | (dy % 2);

    /**
     *   x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]
     *    4                     fc
     *    3                     [0, 1, 2]
     *    after_focus_height    fdy
     *    after_focus_width     fdx
     *    左乘右加
     **/

    float *pdst_c0 = dst + ((fc * 3 + 0) * after_focus_height + fdy) * after_focus_width + fdx;
    float *pdst_c1 = dst + ((fc * 3 + 1) * after_focus_height + fdy) * after_focus_width + fdx;
    float *pdst_c2 = dst + ((fc * 3 + 2) * after_focus_height + fdy) * after_focus_width + fdx;

    *pdst_c0 = c0;
    *pdst_c1 = c1;
    *pdst_c2 = c2;
}


__global__ void
normalize_feature_kernel(float *feature_array, int num_feature, int feature_length, int edge) {
    /*
    &   1 gz         bi.z   0
    *   1 gy         bi.y   0
    *   N NF         bi.x   ~
    *   1 1          ti.z   0
    *   F FL / 32    ti.y   ~
    *   Q 32         ti.x   ~
    */

    int position = (blockIdx.x * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    if (position >= edge)
        return;

    extern __shared__ float l2_norm[];

    int irow = position / feature_length;
    int icol = position % feature_length;

    if (icol == 0)
        l2_norm[irow] = 0;

    __syncthreads();

    float value = feature_array[position];
    atomicAdd(l2_norm + irow, value * value);

    __syncthreads();
    if (icol == 0)
        l2_norm[irow] = sqrt(l2_norm[irow]);

    __syncthreads();
    feature_array[position] = value / l2_norm[irow];
}

static __device__ uint8_t cast(float value) {
    return value < 0 ? 0 : (value > 255 ? 255 : value);
}

static __global__ void
mask_a_to_b_kernel(const float *src_a, uint8_t *dst_b, int width, int height) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= width * height)
        return;

    dst_b[position] = cast(src_a[position] * 255);
}

/////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////

void warpAffineBilinearAndNormalizePlaneInvoker(uint8_t     *src,
                                                int          src_line_size,
                                                int          src_width,
                                                int          src_height,
                                                float       *dst,
                                                int          dst_width,
                                                int          dst_height,
                                                float       *matrix_2_3,
                                                uint8_t      const_value,
                                                const Norm  &norm,
                                                cudaStream_t stream) {
    int  jobs  = dst_width * dst_height;
    auto grid  = grid_dims(jobs);
    auto block = block_dims(jobs);

    warp_affine_bilinear_and_normalize_plane_kernel<<<grid, block, 0, stream>>>(
        src, src_line_size, src_width, src_height, dst, dst_width, dst_height, const_value,
        matrix_2_3, norm, jobs);
}

void warpAffineNV12ToTensorInvoker(const uint8_t *y,
                                   const uint8_t *uv,
                                   int            linesize,
                                   int            src_width,
                                   int            src_height,
                                   float         *dst,
                                   int            dst_width,
                                   int            dst_height,
                                   float         *matrix_2_3,
                                   uint8_t        const_value,
                                   const Norm    &norm,
                                   cudaStream_t   stream) {
    int  jobs  = dst_width * dst_height;
    auto grid  = grid_dims(jobs);
    auto block = block_dims(jobs);

    warp_affine_nv12_to_tensor_kernel<<<grid, block, 0, stream>>>(
        y, uv, linesize, src_width, src_height, dst, dst_width, dst_height, const_value, matrix_2_3,
        norm, jobs);
}

// 批量版：逐图源参数(指针/dims/仿射)用数组，grid.z = batch；核体与单图版完全一致。
__global__ void warp_affine_nv12_to_tensor_batch_kernel(const uint8_t *const *y_planes,
                                                        const uint8_t *const *uv_planes,
                                                        const int            *linesizes,
                                                        const int            *src_widths,
                                                        const int            *src_heights,
                                                        float                *dst,
                                                        int                   dst_width,
                                                        int                   dst_height,
                                                        uint8_t               const_value_st,
                                                        const float          *matrices,
                                                        Norm                  norm,
                                                        int                   edge) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge)
        return;
    int n = blockIdx.z;  // 图索引

    const uint8_t *y_plane    = y_planes[n];
    const uint8_t *uv_plane   = uv_planes[n];
    int            linesize   = linesizes[n];
    int            src_width  = src_widths[n];
    int            src_height = src_heights[n];
    int dx = position % dst_width;
    int dy = position / dst_width;
    float c0, c1, c2;

    // —— 快路径：源尺寸与模型入口尺寸一致 → 无需缩放，跳过仿射+双线性，按整数坐标直取像素 ——
    // (此时仿射矩阵恒为单位变换、双线性权重恒为 0，结果与一般路径完全一致，仅省掉矩阵乘/16 次
    //  采样/边界判断。解码器已硬件缩放到模型尺寸时即走这里。)
    if (src_width == dst_width && src_height == dst_height) {
        float Yv  = y_plane[dy * linesize + dx];
        int   cx  = dx >> 1, cy = dy >> 1;
        float Uv  = uv_plane[cy * linesize + 2 * cx];
        float Vv  = uv_plane[cy * linesize + 2 * cx + 1];
        float t = 1.164f * (Yv - 16.0f);
        c0      = fminf(fmaxf(t + 2.018f * (Uv - 128.0f), 0.0f), 255.0f);  // B
        c1 = fminf(fmaxf(t - 0.813f * (Vv - 128.0f) - 0.391f * (Uv - 128.0f), 0.0f), 255.0f);  // G
        c2 = fminf(fmaxf(t + 1.596f * (Vv - 128.0f), 0.0f), 255.0f);  // R
    } else {
    const float   *m          = matrices + n * 6;

    float m_x1 = m[0], m_y1 = m[1], m_z1 = m[2];
    float m_x2 = m[3], m_y2 = m[4], m_z2 = m[5];

    float src_x = m_x1 * dx + m_y1 * dy + m_z1;
    float src_y = m_x2 * dx + m_y2 * dy + m_z2;

    if (src_x <= -1 || src_x >= src_width || src_y <= -1 || src_y >= src_height) {
        c0 = const_value_st;
        c1 = const_value_st;
        c2 = const_value_st;
    } else {
        int   x0 = (int)floorf(src_x), y0 = (int)floorf(src_y);
        float lx = src_x - x0, ly = src_y - y0;
        int   x1 = x0 + 1, y1 = y0 + 1;
        x0 = max(0, min(src_width - 1, x0));
        x1 = max(0, min(src_width - 1, x1));
        y0 = max(0, min(src_height - 1, y0));
        y1 = max(0, min(src_height - 1, y1));
        float Y00 = y_plane[y0 * linesize + x0];
        float Y01 = y_plane[y0 * linesize + x1];
        float Y10 = y_plane[y1 * linesize + x0];
        float Y11 = y_plane[y1 * linesize + x1];
        float Yv  = (1 - ly) * ((1 - lx) * Y00 + lx * Y01) + ly * ((1 - lx) * Y10 + lx * Y11);

        int   cw = src_width / 2, ch = src_height / 2;
        float cxf = src_x * 0.5f, cyf = src_y * 0.5f;
        int   cx0 = (int)floorf(cxf), cy0 = (int)floorf(cyf);
        float clx = cxf - cx0, cly = cyf - cy0;
        int   cx1 = cx0 + 1, cy1 = cy0 + 1;
        cx0 = max(0, min(cw - 1, cx0));
        cx1 = max(0, min(cw - 1, cx1));
        cy0 = max(0, min(ch - 1, cy0));
        cy1 = max(0, min(ch - 1, cy1));
        float U00 = uv_plane[cy0 * linesize + 2 * cx0], V00 = uv_plane[cy0 * linesize + 2 * cx0 + 1];
        float U01 = uv_plane[cy0 * linesize + 2 * cx1], V01 = uv_plane[cy0 * linesize + 2 * cx1 + 1];
        float U10 = uv_plane[cy1 * linesize + 2 * cx0], V10 = uv_plane[cy1 * linesize + 2 * cx0 + 1];
        float U11 = uv_plane[cy1 * linesize + 2 * cx1], V11 = uv_plane[cy1 * linesize + 2 * cx1 + 1];
        float Uv = (1 - cly) * ((1 - clx) * U00 + clx * U01) + cly * ((1 - clx) * U10 + clx * U11);
        float Vv = (1 - cly) * ((1 - clx) * V00 + clx * V01) + cly * ((1 - clx) * V10 + clx * V11);

        float t = 1.164f * (Yv - 16.0f);
        c0      = fminf(fmaxf(t + 2.018f * (Uv - 128.0f), 0.0f), 255.0f);  // B
        c1 = fminf(fmaxf(t - 0.813f * (Vv - 128.0f) - 0.391f * (Uv - 128.0f), 0.0f), 255.0f);  // G
        c2 = fminf(fmaxf(t + 1.596f * (Vv - 128.0f), 0.0f), 255.0f);  // R
    }
    }  // end else(需缩放路径)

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
    float *dimg    = dst + (size_t)n * 3 * area;  // 第 n 张图的 CHW 起点
    float *pdst_c0 = dimg + dy * dst_width + dx;
    float *pdst_c1 = pdst_c0 + area;
    float *pdst_c2 = pdst_c1 + area;
    *pdst_c0       = c0;
    *pdst_c1       = c1;
    *pdst_c2       = c2;
}

void warpAffineNV12ToTensorBatchInvoker(int                   batch,
                                        const uint8_t *const *y_planes,
                                        const uint8_t *const *uv_planes,
                                        const int            *linesizes,
                                        const int            *src_widths,
                                        const int            *src_heights,
                                        float                *dst,
                                        int                   dst_width,
                                        int                   dst_height,
                                        const float          *matrices,
                                        uint8_t               const_value,
                                        const Norm           &norm,
                                        cudaStream_t          stream) {
    int  jobs  = dst_width * dst_height;
    auto block = block_dims(jobs);
    auto grid  = grid_dims(jobs);
    grid.z     = batch;  // 每张图一个 z slice

    warp_affine_nv12_to_tensor_batch_kernel<<<grid, block, 0, stream>>>(
        y_planes, uv_planes, linesizes, src_widths, src_heights, dst, dst_width, dst_height,
        const_value, matrices, norm, jobs);
}

void warpAffineBilinearAndNormalizeFocusInvoker(uint8_t     *src,
                                                int          src_line_size,
                                                int          src_width,
                                                int          src_height,
                                                float       *dst,
                                                int          dst_width,
                                                int          dst_height,
                                                float       *matrix_1_3,
                                                uint8_t      const_value,
                                                const Norm  &norm,
                                                cudaStream_t stream) {
    int  jobs  = dst_width * dst_height;
    auto grid  = grid_dims(jobs);
    auto block = block_dims(jobs);

    warp_affine_bilinear_and_normalize_focus_kernel<<<grid, block, 0, stream>>>(
        src, src_line_size, src_width, src_height, dst, dst_width, dst_height, const_value,
        matrix_1_3, norm, jobs);
}

void warpPerspectiveInvoker(uint8_t     *src,
                            int          src_line_size,
                            int          src_width,
                            int          src_height,
                            float       *dst,
                            int          dst_width,
                            int          dst_height,
                            float       *matrix_3_3,
                            uint8_t      const_value,
                            const Norm  &norm,
                            cudaStream_t stream) {
    int  jobs  = dst_width * dst_height;
    auto grid  = grid_dims(jobs);
    auto block = block_dims(jobs);

    warp_perspective_kernel<<<grid, block, 0, stream>>>(src, src_line_size, src_width, src_height,
                                                        dst, dst_width, dst_height, const_value,
                                                        matrix_3_3, norm, jobs);
}

void resizeBilinearAndNormalizeInvoker(uint8_t     *src,
                                       int          src_line_size,
                                       int          src_width,
                                       int          src_height,
                                       float       *dst,
                                       int          dst_width,
                                       int          dst_height,
                                       const Norm  &norm,
                                       cudaStream_t stream) {
    int  jobs  = dst_width * dst_height;
    auto grid  = grid_dims(jobs);
    auto block = block_dims(jobs);

    resize_bilinear_and_normalize_kernel<<<grid, block, 0, stream>>>(
        src, src_line_size, src_width, src_height, dst, dst_width, dst_height,
        src_width / (float)dst_width, src_height / (float)dst_height, norm, jobs);
}

void normFeatureInvoker(float       *feature_array,
                        int          num_feature,
                        int          feature_length,
                        cudaStream_t stream) {
    if (feature_length % 32 != 0) {
        std::cout << "feature_length % 32 != 0" << std::endl;
        return;
    }

    int  jobs  = num_feature * feature_length;
    auto grid  = dim3(num_feature);
    auto block = dim3(feature_length / 32, 32);
    normalize_feature_kernel<<<grid, block, num_feature * sizeof(float), stream>>>(
        feature_array, num_feature, feature_length, jobs);
}

}  // namespace CUDA