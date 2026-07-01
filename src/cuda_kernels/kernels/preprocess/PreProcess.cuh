//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_PREPROCESS_CUH
#define VIDEOPIPELINE_PREPROCESS_CUH

#include <iostream>
#include <cstdint>

namespace CUDA {

enum class NormType : int { None = 0, MeanStd = 1, AlphaBeta = 2 };

enum class ChannelType : int { None = 0, Invert = 1 };

struct Norm {
    float       mean[3]{};
    float       std[3]{};
    float       alpha{}, beta{};
    NormType    type         = NormType::None;
    ChannelType channel_type = ChannelType::None;

    // out = (x * alpha - mean) / std
    static Norm mean_std(const float mean[3],
                         const float std[3],
                         float       alpha        = 1 / 255.0f,
                         ChannelType channel_type = ChannelType::None);

    // out = x * alpha + beta
    static Norm alpha_beta(float       alpha,
                           float       beta         = 0,
                           ChannelType channel_type = ChannelType::None);

    // None
    static Norm None();
};

/*!
 * resizeBilinearAndNormalizeInvoker
 * @details 双线性插值缩放图像并归一化 [0, 255] -> [0, 1]
 * @param src: 输入图像
 * @param src_line_size: 输入图像一行的字节数
 * @param src_width: 输入图像宽度
 * @param src_height: 输入图像高度
 * @param dst: 输出图像
 * @param dst_width: 输出图像宽度
 * @param dst_height: 输出图像高度
 * @param norm: 归一化参数
 * @param stream: cuda流
 */
void resizeBilinearAndNormalizeInvoker(uint8_t     *src,
                                       int          src_line_size,
                                       int          src_width,
                                       int          src_height,
                                       float       *dst,
                                       int          dst_width,
                                       int          dst_height,
                                       const Norm  &norm,
                                       cudaStream_t stream);
/*!
 * warpAffineBilinearAndNormalize Plane
 * @details 仿射变换双线性插值缩放图像并归一化 [0, 255] -> [0, 1]
 * @param src 输入图像
 * @param src_line_size 输入图像一行的字节数
 * @param src_width 输入图像宽度
 * @param src_height 输入图像高度
 * @param dst 输出图像
 * @param dst_width 输出图像宽度
 * @param dst_height 输出图像高度
 * @param matrix_2_3 2x3变换矩阵
 * @param const_value 常量值
 * @param norm 归一化参数
 * @param stream cuda流
 */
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
                                                cudaStream_t stream);

/*!
 * warpAffineNV12ToTensor —— 融合核
 * @details 直接从 GPU 上的 NV12(双平面) 一次完成 仿射缩放(letterbox)+双线性插值+YUV→RGB+归一化+CHW，
 *          省掉中间 BGR buffer。等价于 convertNV12ToBgr + warpAffineBilinearAndNormalizePlane 两步。
 * @param y/uv  NV12 的 Y 平面与交错 UV 平面(device 指针)
 * @param linesize  Y/UV 平面的行字节数(紧凑时 = src_width)
 */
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
                                   cudaStream_t   stream);

/*!
 * @brief 批量 NV12 → 推理张量 融合核（一次 launch 处理整个 batch）
 * @details 各图源参数为【逐图数组】(device 端)，因此天然支持一个 batch 内不同分辨率：
 *          每张图用自己的 (y/uv 指针、linesize、宽高、2x3 仿射) 缩放(letterbox)到统一
 *          dst_width x dst_height，并完成 YUV→RGB + 归一化 + CHW，写入 dst 的第 n 个 slot。
 *          grid.z = batch，blockIdx.z 即图索引。所有数组(指针/dims/矩阵)须在 device 上。
 * @param batch       图片数 N
 * @param y_planes    [N] 各图 Y 平面 device 指针(本身也在 device 数组里)
 * @param uv_planes   [N] 各图 UV 平面 device 指针
 * @param linesizes   [N] 各图行字节数(紧凑 = 宽)
 * @param src_widths  [N] 各图宽
 * @param src_heights [N] 各图高
 * @param dst         批量输出张量基址([N,3,dst_h,dst_w] 连续)
 * @param matrices    [N*6] 各图 2x3 仿射(d2i)，连续存放
 */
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
                                        cudaStream_t          stream);

/*!
 * warpAffineBilinearAndNormalize Focus
 * @details 仿射变换双线性插值缩放图像并归一化 [0, 255] -> [0, 1]
 * @param src 输入图像
 * @param src_line_size 输入图像一行的字节数
 * @param src_width 输入图像宽度
 * @param src_height 输入图像高度
 * @param dst 输出图像
 * @param dst_width 输出图像宽度
 * @param dst_height 输出图像高度
 * @param matrix_2_3 2x3变换矩阵
 * @param const_value 常量值
 * @param norm 归一化参数
 * @param stream cuda流
 */
void warpAffineBilinearAndNormalizeFocusInvoker(uint8_t     *src,
                                                int          src_line_size,
                                                int          src_width,
                                                int          src_height,
                                                float       *dst,
                                                int          dst_width,
                                                int          dst_height,
                                                float       *matrix_2_3,
                                                uint8_t      const_value,
                                                const Norm  &norm,
                                                cudaStream_t stream);

/*!
 * warpPerspective
 * @details 透视变换
 * @param src 输入图像
 * @param src_line_size 输入图像一行的字节数
 * @param src_width 输入图像宽度
 * @param src_height 输入图像高度
 * @param dst 输出图像
 * @param dst_width 输出图像宽度
 * @param dst_height 输出图像高度
 * @param matrix_3_3 3x3变换矩阵
 * @param const_value 常量值
 * @param norm 归一化参数
 * @param stream cuda流
 */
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
                            cudaStream_t stream);

/*!
 * normFeature
 * @details 归一化特征
 * @param feature_array 特征数组
 * @param num_feature 特征数量
 * @param feature_length 特征长度
 * @param stream cuda流
 */
void normFeatureInvoker(float       *feature_array,
                        int          num_feature,
                        int          feature_length,
                        cudaStream_t stream);

}  // namespace CUDA

#endif  // VIDEOPIPELINE_PREPROCESS_CUH
