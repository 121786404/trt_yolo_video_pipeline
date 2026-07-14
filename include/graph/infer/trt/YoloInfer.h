//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_YOLOINFER_H
#define VIDEOPIPELINE_YOLOINFER_H

#include "graph/data/AffineMatrix.h"
#include "graph/data/GpuTensor.h"
#include "graph/data/ImagePreprocess.h"
#include "graph/infer/core/DetectionInfo.h"
#include "graph/infer/core/InferInstance.h"
#include "graph/infer/core/InferenceTypes.h"

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace video_pipeline::graph {
class GpuWorkspace;
}

namespace video_pipeline::infer {

class TRTEngine;

class YoloInfer : public InferInstance, public DetectionInfo {
public:
    enum class PreprocessMode { Letterbox = 0, Stretch = 1 };
    using InterpolationFlags = ImagePreprocess::InterpolationFlags;

    using ptr = std::shared_ptr<YoloInfer>;

    YoloInfer(std::string infer_name,
              int         device_id,
              std::string model_path,
              std::string label_path,
              float       score_threshold = 0.25,
              float       nms_threshold   = 0.5,
              int         max_batch_size  = 16,
              PreprocessMode preprocess_mode = PreprocessMode::Letterbox,
              float       input_alpha = 1.0f / 255.0f,
              InterpolationFlags interpolation = InterpolationFlags::INTER_LINEAR,
              std::array<float, 3> input_mean = {0.f, 0.f, 0.f},
              std::array<float, 3> input_std = {1.f, 1.f, 1.f});
    ~YoloInfer() override;

    bool init();

    video_pipeline::graph::BaseData::ptr commit(const video_pipeline::graph::BaseData::ptr &data) override;

private:
    struct OutputBinding {
        std::string                   name;
        video_pipeline::infer::DType                    trt_type{};
        std::shared_ptr<video_pipeline::graph::GpuTensor> tensor;
        std::vector<int>              static_shape;
        std::vector<int>              run_shape;
    };

    void pre_process(video_pipeline::graph::BatchData::ptr &data) override;
    void infer_process(video_pipeline::graph::BatchData::ptr &data) override;
    void post_process(video_pipeline::graph::BatchData::ptr &data) override;

    bool init_bindings();
    bool resize_outputs(int batch_size);
    bool bind_output(OutputBinding &binding, const std::string &name);
    bool has_output(const OutputBinding &binding) const;
    void set_promise_value(const video_pipeline::graph::BaseData::ptr &data, const DetectBoxArray &boxes);

    void image_to_tensor(video_pipeline::graph::BaseData::ptr           &data,
                         std::shared_ptr<video_pipeline::graph::GpuTensor> &tensor,
                         int                            ibatch);
    void image_to_tensor_batch(video_pipeline::graph::BatchData::ptr          &batch_data,
                               std::shared_ptr<video_pipeline::graph::GpuTensor> &tensor);
    void compute_preprocess_matrix(video_pipeline::cuda::AffineMatrix &affine,
                                   int from_w, int from_h,
                                   int to_w, int to_h) const;

    float read_float(const OutputBinding &binding, size_t index) const;
    int   read_int(const OutputBinding &binding, size_t index) const;
    int   dim_at(const OutputBinding &binding, int index, int fallback = 1) const;
    int   volume_from(const OutputBinding &binding, int start_axis) const;
    void  fill_mask(DetectBox &box, int batch_index, int det_index);
    void  fill_keypoints(DetectBox &box, int batch_index, int det_index, float *d2i, int frame_w, int frame_h);

private:
    std::shared_ptr<video_pipeline::infer::TRTEngine> m_trt_engine;
    std::shared_ptr<video_pipeline::graph::GpuTensor> m_input_tensor;
    std::shared_ptr<video_pipeline::graph::GpuWorkspace> m_workspace;
    std::vector<int>              m_input_shapes;
    cudaStream_t                  m_stream = nullptr;
    bool                          m_dynamic = false;

    std::string   m_input_name;
    OutputBinding m_num_output;
    OutputBinding m_boxes_output;
    OutputBinding m_scores_output;
    OutputBinding m_classes_output;
    OutputBinding m_masks_output;
    OutputBinding m_keypoints_output;

    ImagePreprocess::Norm m_normalize;
    PreprocessMode m_preprocess_mode = PreprocessMode::Letterbox;
    float m_input_alpha = 1.0f / 255.0f;
    InterpolationFlags m_interpolation = InterpolationFlags::INTER_LINEAR;
    std::array<float, 3> m_input_mean{0.f, 0.f, 0.f};
    std::array<float, 3> m_input_std{1.f, 1.f, 1.f};

    const int MAX_IMAGE_BBOX = 1024;
};

}  // namespace video_pipeline::infer

#endif  // VIDEOPIPELINE_YOLOINFER_H
