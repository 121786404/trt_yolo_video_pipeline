#pragma once

#include "graph/data/GpuTensor.h"
#include "graph/data/DetectionBox.h"
#include "graph/data/ImagePreprocess.h"
#include "graph/infer/core/InferInstance.h"
#include "graph/infer/core/InferenceTypes.h"

#include <future>
#include <set>
#include <string>
#include <vector>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace video_pipeline::graph {
class GpuWorkspace;
}

namespace video_pipeline::infer {
class TRTEngine;
}

namespace video_pipeline::graph {

struct RoiEmbeddingConfig {
    std::string engine_path{};
    std::set<int> operate_on_class_ids{};
    int max_batch_size = 50;
    int input_width = 64;
    int input_height = 192;
    int max_rois = 50;
    int min_width = 0;
    int min_height = 0;
};

class RoiEmbeddingInfer : public video_pipeline::infer::InferInstance {
public:
    RoiEmbeddingInfer(std::string infer_name, int device_id, RoiEmbeddingConfig config);
    ~RoiEmbeddingInfer() override;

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

    void pre_process(video_pipeline::graph::BatchData::ptr &batch_data) override;
    void infer_process(video_pipeline::graph::BatchData::ptr &batch_data) override;
    void post_process(video_pipeline::graph::BatchData::ptr &batch_data) override;

    bool should_operate(const DetectBox &box) const;
    void process_chunk(const std::vector<RoiRef> &refs, size_t start, size_t end);
    void preprocess_rois(const std::vector<RoiRef> &refs, size_t start, size_t end);
    bool resize_output(int batch_size);
    float read_output_float(size_t index) const;
    void set_promise_value(const video_pipeline::graph::BaseData::ptr &data, const DetectBoxArray &boxes);

private:
    RoiEmbeddingConfig m_config;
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
    std::mutex m_mutex;
};

}  // namespace video_pipeline::graph
