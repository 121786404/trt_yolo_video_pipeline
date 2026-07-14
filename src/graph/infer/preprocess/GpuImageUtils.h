#pragma once

#include "graph/data/AffineMatrix.h"
#include "graph/cuda/core/GpuMemory.h"
#include "graph/data/GpuImage.h"
#include "graph/data/GpuTensor.h"
#include "graph/data/BaseData.h"
#include "graph/data/DetectionBox.h"
#include "graph/data/ImagePreprocess.h"
#include "utils/Geometry.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace video_pipeline::graph {
class GpuWorkspace;
}

namespace video_pipeline::infer {

enum class ResizeMode { Letterbox = 0, Stretch = 1 };

struct CropBounds {
    int left = 0;
    int top = 0;
    int right = 1;
    int bottom = 1;

    int width() const { return std::max(1, right - left); }
    int height() const { return std::max(1, bottom - top); }
};

struct ResizeJob {
    std::shared_ptr<video_pipeline::graph::GpuImage> image;
    video_pipeline::graph::YuvConversionProfile conversion_profile =
        video_pipeline::graph::YuvConversionProfile::LIMITED_LIBSWSCALE;
    CropBounds crop;
    int valid_dst_width = 0;
    int valid_dst_height = 0;
    bool use_crop = false;
    bool transpose_source = false;
};

struct ResizeOptions {
    int output_index = 0;
    int dst_width = 0;
    int dst_height = 0;
    ResizeMode mode = ResizeMode::Stretch;
    ImagePreprocess::InterpolationFlags interpolation =
        ImagePreprocess::InterpolationFlags::INTER_LINEAR;
    uint8_t padding_value = 0;
    ImagePreprocess::Norm norm;
    bool use_crop = false;
    CropBounds crop;
    int valid_dst_width = 0;
    int valid_dst_height = 0;
    bool normalized_padding = false;
    bool transpose_source = false;
};

struct ResizeAreaTableView {
    const uint8_t *data = nullptr;
    const ImagePreprocess::ResizeAreaTableMeta *meta = nullptr;
    int src_width = 0;
    int src_height = 0;
    int dst_width = 0;
    int dst_height = 0;
};

class ResizeAreaTable {
public:
    ResizeAreaTableView prepare(int src_width,
                                int src_height,
                                int dst_width,
                                int dst_height,
                                cudaStream_t stream);
    void reset();

private:
    video_pipeline::graph::GpuBuffer memory_;
    ImagePreprocess::ResizeAreaTableMeta meta_;
    int src_width_ = 0;
    int src_height_ = 0;
    int dst_width_ = 0;
    int dst_height_ = 0;
};

bool resize_to_tensor_batch(
    const std::vector<ResizeJob> &jobs,
    video_pipeline::graph::GpuTensor &output,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
    const ResizeOptions &options);

float clampf(float value, float low, float high);
std::pair<int, int> resize_mult32_shape(float src_height,
                                        float src_width,
                                        int limit_side_len,
                                        const std::string &limit_type);
bool has_color_image(const video_pipeline::graph::BaseData::ptr &data);
bool has_nv12_image(const video_pipeline::graph::BaseData::ptr &data);

bool perspective_to_tensor(
    const video_pipeline::graph::GpuImage &image,
    video_pipeline::graph::YuvConversionProfile conversion_profile,
    const geometry::Quad &quad,
    video_pipeline::graph::GpuTensor &output,
    int output_index,
    int dst_width,
    int dst_height,
    const ImagePreprocess::Norm &norm,
    cudaStream_t stream,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace);

ImagePreprocess::Norm image_norm_for_format(ImagePreprocess::Norm norm,
                                           video_pipeline::graph::GpuPixelFormat format);

bool resize_to_tensor(
    const video_pipeline::graph::GpuImage &image,
    int conversion_profile,
    video_pipeline::graph::GpuTensor &output,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
    const ResizeOptions &options,
    video_pipeline::cuda::AffineMatrix *affine = nullptr);

bool preprocess_letterbox_batch(
    const video_pipeline::graph::BatchData::ptr &batch_data,
    video_pipeline::graph::GpuTensor &output,
    const std::shared_ptr<video_pipeline::graph::GpuWorkspace> &workspace,
    int dst_width,
    int dst_height,
    uint8_t padding_value,
    const ImagePreprocess::Norm &norm,
    ImagePreprocess::InterpolationFlags interpolation,
    const ResizeAreaTableView &area_table = {});

CropBounds expand_crop_bounds(const video_pipeline::graph::BaseData::ptr &data,
                              const DetectBox &box,
                              float expand_ratio);

}  // namespace video_pipeline::infer
