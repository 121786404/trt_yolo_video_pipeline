#pragma once

#include "graph/data/AffineMatrix.h"
#include "graph/data/GpuTensor.h"
#include "graph/data/ImagePreprocess.h"
#include "graph/infer/core/DetectionInfo.h"
#include "graph/infer/core/InferInstance.h"

#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace video_pipeline::graph {
class GpuWorkspace;
}

namespace video_pipeline::infer {

class ResizeAreaTable;
class TRTEngine;

struct FairMotConfig {
    std::string image_input_name{};
    std::string im_shape_input_name{};
    std::string scale_factor_input_name{};
    std::string det_output_name{};
    std::string embedding_output_name{};

    int   input_width    = 576;
    int   input_height   = 320;
    int   max_batch_size = 1;
    int   max_objects    = 500;
    float score_thresh   = 0.4f;
};

class FairMotInfer : public InferInstance, public DetectionInfo {
public:
    FairMotInfer(std::string infer_name,
                 int         device_id,
                 std::string model_path,
                 std::string label_path,
                 FairMotConfig config = {});
    ~FairMotInfer() override;

    bool init();

    video_pipeline::graph::BaseData::ptr commit(const video_pipeline::graph::BaseData::ptr &data) override;
    void stop_accepting() override;

private:
    void pre_process(video_pipeline::graph::BatchData::ptr &batch_data) override;
    void infer_process(video_pipeline::graph::BatchData::ptr &batch_data) override;
    void post_process(video_pipeline::graph::BatchData::ptr &batch_data) override;

    bool init_bindings();
    void image_to_tensor_batch(video_pipeline::graph::BatchData::ptr &batch_data);
    void set_aux_inputs(video_pipeline::graph::BatchData::ptr &batch_data);
    void set_detection_result(const video_pipeline::graph::BaseData::ptr &data, const DetectBoxArray &boxes);
    void fulfill_pending_promises();

private:
    FairMotConfig m_config;
    std::shared_ptr<video_pipeline::infer::TRTEngine> m_trt_engine;
    std::shared_ptr<video_pipeline::graph::GpuTensor> m_input_tensor;
    std::shared_ptr<video_pipeline::graph::GpuTensor> m_im_shape_tensor;
    std::shared_ptr<video_pipeline::graph::GpuTensor> m_scale_factor_tensor;
    std::shared_ptr<video_pipeline::graph::GpuTensor> m_det_tensor;
    std::shared_ptr<video_pipeline::graph::GpuTensor> m_embedding_tensor;
    std::shared_ptr<video_pipeline::graph::GpuWorkspace> m_workspace;
    std::unique_ptr<video_pipeline::infer::ResizeAreaTable> m_area_table;
    std::vector<int> m_input_shape;
    std::vector<int> m_det_shape;
    std::vector<int> m_embedding_shape;
    cudaStream_t m_stream = nullptr;
    ImagePreprocess::Norm m_normalize;
    bool m_dynamic = false;

    std::mutex m_pending_mutex;
    std::vector<std::weak_ptr<std::promise<DetectBoxArray>>> m_pending_promises;
};

}  // namespace video_pipeline::infer
