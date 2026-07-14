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

struct VehiclePlateConfig {
    std::string det_engine_path{};
    std::string rec_engine_path{};
    std::string word_dict_path{};
    std::string attribute_key{"Plate"};
    std::set<int> operate_on_class_ids{};

    int det_limit_side_len = 0;
    std::string det_limit_type{"min"};
    int det_input_width    = 736;
    int det_input_height   = 416;
    int rec_input_width    = 320;
    int rec_input_height   = 48;
    int det_max_batch_size = 32;
    int rec_max_batch_size = 6;
    int max_rois           = 64;
    int min_width          = 20;
    int min_height         = 10;
    int plate_interval     = 10;
    int history_ttl        = 150;
    float det_crop_expand_ratio = 0.0f;

    float det_thresh         = 0.3f;
    float det_box_thresh     = 0.6f;
    float det_unclip_ratio   = 1.5f;
    float rec_min_confidence = 0.0f;
    std::array<float, 3> det_mean{0.485f, 0.456f, 0.406f};
    std::array<float, 3> det_std{0.229f, 0.224f, 0.225f};
};

class VehiclePlateInfer : public video_pipeline::infer::InferInstance {
public:
    VehiclePlateInfer(std::string infer_name, int device_id, VehiclePlateConfig config);
    ~VehiclePlateInfer() override;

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
        int box_index   = 0;
    };

    struct PlateBox;

    struct PlateResult {
        std::string text;
        float confidence = 0.f;
    };

    struct RoiBounds {
        float left   = 0.f;
        float top    = 0.f;
        float right  = 0.f;
        float bottom = 0.f;
    };

    struct CachedPlate {
        std::unordered_map<std::string, int> votes;
        std::string best_text;
        float best_confidence = 0.f;
        int last_frame        = -1;
    };

    void pre_process(video_pipeline::graph::BatchData::ptr &batch_data) override;
    void infer_process(video_pipeline::graph::BatchData::ptr &batch_data) override;
    void post_process(video_pipeline::graph::BatchData::ptr &batch_data) override;

    bool should_operate(const DetectBox &box) const;
    RoiBounds roi_bounds(const video_pipeline::graph::BaseData::ptr &data, const DetectBox &box) const;
    bool should_refresh(const video_pipeline::graph::BaseData::ptr &data, const DetectBox &box) const;
    std::string cache_key(const video_pipeline::graph::BaseData::ptr &data, const DetectBox &box) const;
    bool apply_cache(const video_pipeline::graph::BaseData::ptr &data, DetectBox &box);
    void update_cache(const video_pipeline::graph::BaseData::ptr &data, DetectBox &box, const PlateResult &plate);

    bool load_dictionary();
    bool init_engine(std::shared_ptr<video_pipeline::infer::TRTEngine> &engine,
                     const std::string &path,
                     std::string &input_name,
                     std::string &output_name,
                     std::vector<int> &input_shape,
                     std::vector<int> &output_shape,
                     video_pipeline::infer::DType &output_dtype);
    bool resize_output(std::shared_ptr<video_pipeline::infer::TRTEngine> &engine,
                       const std::string &input_name,
                       const std::string &output_name,
                       const std::shared_ptr<video_pipeline::graph::GpuTensor> &input_tensor,
                       const std::shared_ptr<video_pipeline::graph::GpuTensor> &output_tensor,
                       int batch_size);
    float read_tensor_float(const std::shared_ptr<video_pipeline::graph::GpuTensor> &tensor,
                            video_pipeline::infer::DType dtype,
                            size_t index) const;

    void preprocess_det_rois(const std::vector<RoiRef> &refs, size_t start, size_t end);
    void preprocess_rec_rois(const std::vector<RoiRef> &refs,
                             const std::vector<PlateBox> &plates,
                             size_t start,
                             size_t end);
    std::vector<PlateBox> decode_plate_boxes(const RoiRef &ref, const float *map, int map_h, int map_w);
    PlateResult decode_recognition(const float *scores, int time_steps, int num_classes) const;
    void process_chunk(const std::vector<RoiRef> &refs, size_t start, size_t end);
    void set_promise_value(const video_pipeline::graph::BaseData::ptr &data, const DetectBoxArray &boxes);

private:
    VehiclePlateConfig m_config;
    std::shared_ptr<video_pipeline::infer::TRTEngine> m_det_engine;
    std::shared_ptr<video_pipeline::infer::TRTEngine> m_rec_engine;
    std::string m_det_input_name;
    std::string m_det_output_name;
    std::string m_rec_input_name;
    std::string m_rec_output_name;
    std::vector<int> m_det_input_shape;
    std::vector<int> m_det_output_shape;
    std::vector<int> m_rec_input_shape;
    std::vector<int> m_rec_output_shape;
    video_pipeline::infer::DType m_det_output_dtype = video_pipeline::infer::DType::FLOAT;
    video_pipeline::infer::DType m_rec_output_dtype = video_pipeline::infer::DType::FLOAT;
    std::shared_ptr<video_pipeline::graph::GpuTensor> m_det_input_tensor;
    std::shared_ptr<video_pipeline::graph::GpuTensor> m_det_output_tensor;
    std::shared_ptr<video_pipeline::graph::GpuTensor> m_rec_input_tensor;
    std::shared_ptr<video_pipeline::graph::GpuTensor> m_rec_output_tensor;
    std::shared_ptr<video_pipeline::graph::GpuWorkspace> m_det_workspace;
    std::shared_ptr<video_pipeline::graph::GpuWorkspace> m_rec_workspace;
    cudaStream_t m_stream = nullptr;
    ImagePreprocess::Norm m_det_normalize;
    ImagePreprocess::Norm m_rec_normalize;
    bool m_det_dynamic = false;
    bool m_rec_dynamic = false;
    bool m_initialized = false;
    std::vector<std::string> m_characters;
    std::vector<FrameState> m_frame_states;
    std::unordered_map<const video_pipeline::graph::BaseData *, DetectBoxArray> m_pending_boxes;
    std::unordered_map<std::string, CachedPlate> m_cache;
    std::mutex m_mutex;
};

}  // namespace video_pipeline::graph
