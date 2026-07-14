//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_PREPROCESS_CUH
#define VIDEOPIPELINE_PREPROCESS_CUH

#include "graph/data/GpuImage.h"
#include "graph/data/GpuTensor.h"
#include "graph/data/ImagePreprocess.h"

#include <cstddef>
#include <cstdint>

namespace video_pipeline::cuda {

using ImagePreprocess::BorderTypes;
using ImagePreprocess::ChannelType;
using ImagePreprocess::InterpolationFlags;
using ImagePreprocess::Norm;
using ImagePreprocess::NormType;
using ImagePreprocess::ResizeAreaTableMeta;

ResizeAreaTableMeta opencvResizeAreaTableMeta(int src_width,
                                              int src_height,
                                              int dst_width,
                                              int dst_height);
void buildOpenCVResizeAreaTable(int    src_width,
                                int    src_height,
                                int    dst_width,
                                int    dst_height,
                                int   *x_offsets,
                                int   *x_indices,
                                float *x_weights,
                                int   *y_offsets,
                                int   *y_indices,
                                float *y_weights);

/*!
 * @brief GPU image -> NCHW FP32 tensor fused affine preprocessing.
 * @details Dispatches by image format. NV12 performs affine sampling, YUV conversion,
 *          normalization and layout conversion in one kernel; BGR/RGB uses the packed-color
 *          affine kernel. conversion_profile is only consumed by the NV12 backend.
 *          The NV12 backend currently uses INTER_LINEAR; the remaining interpolation and
 *          padding options apply to the BGR/RGB backend.
 */
void warpAffineToTensorInvoker(const video_pipeline::graph::GpuImage &image,
                               int                       conversion_profile,
                               video_pipeline::graph::GpuTensor      &output,
                               int                       output_index,
                               float                    *matrix_2_3,
                               uint8_t                   const_value,
                               const Norm               &norm,
                               InterpolationFlags        interpolation = InterpolationFlags::INTER_LINEAR,
                               int                       valid_dst_width = 0,
                               int                       valid_dst_height = 0,
                               bool                      clamp_border = false,
                               bool                      normalized_padding = false);

// Matches cv::resize(..., INTER_AREA) for downscaling, then applies centered
// constant padding and fused normalization into CHW. Dispatches packed color
// and NV12 by image format; conversion_profile is only consumed for NV12.
void resizeAreaPadToTensorWithTableInvoker(const video_pipeline::graph::GpuImage &image,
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
                                           const Norm               &norm);

}  // namespace video_pipeline::cuda

#endif  // VIDEOPIPELINE_PREPROCESS_CUH
