#pragma once

#include "graph/data/GpuTensor.h"
#include "graph/data/ImagePreprocess.h"
#include "graph/infer/core/InferInstance.h"
#include "graph/infer/core/InferenceTypes.h"

#include <array>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace video_pipeline::graph {
class GpuWorkspace;
}

namespace video_pipeline::infer {
class TRTEngine;
}

namespace video_pipeline::graph {

enum class RoiClassifierResizeMode {
    OpenCV = 0,
    OpenCVCudaBilinear,
    OpenCVCudaCubic,
};

struct RoiClassifierConfig {
    std::string engine_path{};
    std::string color_attribute_key{"Color"};
    std::string type_attribute_key{"Type"};
    std::set<int> operate_on_class_ids{};

    int max_batch_size = 32;
    int max_rois       = 64;
    int input_width    = 224;
    int input_height   = 224;
    int min_width      = 0;
    int min_height     = 0;
    int attribute_ttl  = 150;

    float crop_expand_ratio = 0.3f;
    RoiClassifierResizeMode resize_mode = RoiClassifierResizeMode::OpenCV;

    float threshold       = 0.5f;
    float color_threshold = 0.5f;
    float type_threshold  = 0.5f;
    std::array<float, 3> mean{0.485f, 0.456f, 0.406f};
    std::array<float, 3> std{0.229f, 0.224f, 0.225f};
};

class RoiClassifierInfer : public video_pipeline::infer::InferInstance {
public:
    RoiClassifierInfer(std::string infer_name, int device_id, RoiClassifierConfig config);
    ~RoiClassifierInfer() override;

    bool init();
    video_pipeline::graph::BaseData::ptr commit(const video_pipeline::graph::BaseData::ptr &data) override;

private:
    struct FrameState {
        video_pipeline::graph::BaseData::ptr data;
        DetectBoxArray boxes;
        std::vector<int> indices;
    };

    struct RoiRef {
        int frame_index = 0;
        int box_index = 0;
    };

    struct CachedAttributes {
        DetectAttribute color;
        DetectAttribute type;
        int last_frame = -1;
    };

    void pre_process(video_pipeline::graph::BatchData::ptr &batch_data) override;
    void infer_process(video_pipeline::graph::BatchData::ptr &batch_data) override;
    void post_process(video_pipeline::graph::BatchData::ptr &batch_data) override;

    bool should_operate(const DetectBox &box) const;
    std::string cache_key(const video_pipeline::graph::BaseData::ptr &data, const DetectBox &box) const;
    bool apply_cache(const video_pipeline::graph::BaseData::ptr &data, DetectBox &box);
    void process_chunk(const std::vector<RoiRef> &refs, size_t start, size_t end);
    void preprocess_rois(const std::vector<RoiRef> &refs, size_t start, size_t end);
    bool resize_output(int batch_size);
    float read_output_float(size_t index) const;
    void write_attributes(const RoiRef &ref, const float *scores, int score_count);
    void set_promise_value(const video_pipeline::graph::BaseData::ptr &data, const DetectBoxArray &boxes);

private:
    RoiClassifierConfig m_config;
    std::shared_ptr<video_pipeline::infer::TRTEngine> m_engine;
    std::string m_input_name;
    std::string m_output_name;
    std::vector<int> m_input_shape;
    std::vector<int> m_output_shape;
    std::shared_ptr<video_pipeline::graph::GpuTensor> m_input_tensor;
    std::shared_ptr<video_pipeline::graph::GpuTensor> m_output_tensor;
    std::shared_ptr<video_pipeline::graph::GpuWorkspace> m_workspace;
    cudaStream_t m_stream = nullptr;
    ImagePreprocess::Norm m_normalize;
    video_pipeline::infer::DType m_output_dtype = video_pipeline::infer::DType::FLOAT;
    bool m_dynamic = false;
    bool m_initialized = false;
    std::vector<FrameState> m_frame_states;
    std::unordered_map<const video_pipeline::graph::BaseData *, DetectBoxArray> m_pending_boxes;
    std::unordered_map<std::string, CachedAttributes> m_cache;
    std::mutex m_mutex;
};

}  // namespace video_pipeline::graph
