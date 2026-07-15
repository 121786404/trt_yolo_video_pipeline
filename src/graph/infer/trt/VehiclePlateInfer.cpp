#include "graph/cuda/core/CudaPrimaryContext.h"
#include "graph/cuda/core/GpuWorkspace.h"
#include "graph/runtime/ProcessNode.h"
#include "graph/infer/trt/VehiclePlateInfer.h"

#include "graph/cuda/tools/cuda_tools.h"
#include "graph/data/DetectionResultFuture.h"
#include "graph/infer/trt/DBPostProcess.h"
#include "graph/infer/preprocess/GpuImageUtils.h"
#include "graph/infer/trt/TRTEngine.h"
#include "graph/infer/trt/InferUtils.h"
#include "utils/logger.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace video_pipeline::graph {

struct VehiclePlateInfer::PlateBox {
    video_pipeline::infer::geometry::Quad quad;
    float confidence = 0.f;
};

namespace {

std::string replace_cn_code(std::string text) {
    static const std::vector<std::pair<std::string, std::string>> codes = {
        {"浙", "ZJ-"}, {"粤", "GD-"}, {"京", "BJ-"},  {"津", "TJ-"}, {"冀", "HE-"},
        {"晋", "SX-"}, {"蒙", "NM-"}, {"辽", "LN-"},  {"黑", "HLJ-"}, {"沪", "SH-"},
        {"吉", "JL-"}, {"苏", "JS-"}, {"皖", "AH-"},  {"赣", "JX-"}, {"鲁", "SD-"},
        {"豫", "HA-"}, {"鄂", "HB-"}, {"湘", "HN-"},  {"桂", "GX-"}, {"琼", "HI-"},
        {"渝", "CQ-"}, {"川", "SC-"}, {"贵", "GZ-"},  {"云", "YN-"}, {"藏", "XZ-"},
        {"陕", "SN-"}, {"甘", "GS-"}, {"青", "QH-"},  {"宁", "NX-"}, {"闽", "FJ-"},
        {"·", " "},
    };
    for (const auto &kv : codes) {
        size_t pos = 0;
        while ((pos = text.find(kv.first, pos)) != std::string::npos) {
            text.replace(pos, kv.first.size(), kv.second);
            pos += kv.second.size();
        }
    }
    return text;
}

}  // namespace

VehiclePlateInfer::VehiclePlateInfer(std::string infer_name, int device_id, VehiclePlateConfig config)
    : video_pipeline::infer::InferInstance(std::move(infer_name), config.det_engine_path, device_id, config.det_max_batch_size),
      m_config(std::move(config)) {}

VehiclePlateInfer::~VehiclePlateInfer() {
    stop();
    auto context_guard = push_cuda_context();
    if (m_stream) {
        cudaStreamSynchronize(m_stream);
    }
    m_rec_output_tensor.reset();
    m_rec_input_tensor.reset();
    m_det_output_tensor.reset();
    m_det_input_tensor.reset();
    m_rec_workspace.reset();
    m_det_workspace.reset();
    m_rec_engine.reset();
    m_det_engine.reset();
    if (m_stream) {
        cudaStreamDestroy(m_stream);
        m_stream = nullptr;
    }
}

bool VehiclePlateInfer::init_engine(video_pipeline::infer::TRTEngine::ptr &engine,
                                    const std::string &path,
                                    std::string &input_name,
                                    std::string &output_name,
                                    std::vector<int> &input_shape,
                                    std::vector<int> &output_shape,
                                    video_pipeline::infer::DType &output_dtype) {
    if (path.empty()) {
        return false;
    }
    engine = video_pipeline::infer::TRTEngine::CreateShared(path, m_device_id);
    if (!engine) {
        return false;
    }
    engine->print();
    for (int i = 0; i < engine->num_bindings(); ++i) {
        std::string name = engine->binding_name(i);
        if (engine->is_input(i) && input_name.empty()) {
            input_name = name;
            input_shape = engine->static_dims(i);
        } else if (!engine->is_input(i) && output_name.empty()) {
            output_name = name;
            output_shape = engine->static_dims(i);
            output_dtype = engine->dtype(i);
        }
    }
    return !input_name.empty() && !output_name.empty() && input_shape.size() == 4;
}

bool VehiclePlateInfer::load_dictionary() {
    std::ifstream in(m_config.word_dict_path);
    if (!in) {
        ErrorL << "VehiclePlateNode cannot open word_dict_path: " << m_config.word_dict_path;
        return false;
    }
    m_characters.clear();
    m_characters.emplace_back("blank");
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        m_characters.push_back(line);
    }
    m_characters.emplace_back(" ");
    return m_characters.size() > 1;
}

bool VehiclePlateInfer::init() {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_initialized) {
        return true;
    }
    auto context_guard = push_cuda_context();
    if (!context_guard) {
        return false;
    }
    if (!init_engine(m_det_engine, m_config.det_engine_path, m_det_input_name, m_det_output_name,
                     m_det_input_shape, m_det_output_shape, m_det_output_dtype)) {
        ErrorL << "VehiclePlateNode init plate detector engine failed";
        return false;
    }
    if (!init_engine(m_rec_engine, m_config.rec_engine_path, m_rec_input_name, m_rec_output_name,
                     m_rec_input_shape, m_rec_output_shape, m_rec_output_dtype)) {
        ErrorL << "VehiclePlateNode init plate recognizer engine failed";
        return false;
    }
    if (!load_dictionary()) {
        return false;
    }

    m_det_dynamic = m_det_engine->has_dynamic_dim();
    m_rec_dynamic = m_rec_engine->has_dynamic_dim();
    if (m_det_input_shape[2] > 0) {
        m_config.det_input_height = m_det_input_shape[2];
    }
    if (m_det_input_shape[3] > 0) {
        m_config.det_input_width = m_det_input_shape[3];
    }
    if (m_rec_input_shape[2] > 0) {
        m_config.rec_input_height = m_rec_input_shape[2];
    }
    if (m_rec_input_shape[3] > 0) {
        m_config.rec_input_width = m_rec_input_shape[3];
    }
    m_config.det_max_batch_size = std::max(1, m_config.det_max_batch_size);
    m_config.rec_max_batch_size = std::max(1, m_config.rec_max_batch_size);
    m_config.max_rois = std::max(1, m_config.max_rois);
    m_config.plate_interval = std::max(1, m_config.plate_interval);

    checkCudaRuntime(cudaStreamCreate(&m_stream));
    m_det_input_tensor = std::make_shared<video_pipeline::graph::GpuTensor>();
    m_det_input_tensor->setStream(m_stream);
    m_det_workspace = std::make_shared<video_pipeline::graph::GpuWorkspace>(m_device_id, m_stream);
    m_det_output_tensor = std::make_shared<video_pipeline::graph::GpuTensor>(video_pipeline::infer::tensor_dtype(m_det_output_dtype));
    m_det_output_tensor->setStream(m_stream);
    m_rec_input_tensor = std::make_shared<video_pipeline::graph::GpuTensor>();
    m_rec_input_tensor->setStream(m_stream);
    m_rec_workspace = std::make_shared<video_pipeline::graph::GpuWorkspace>(m_device_id, m_stream);
    m_rec_output_tensor = std::make_shared<video_pipeline::graph::GpuTensor>(video_pipeline::infer::tensor_dtype(m_rec_output_dtype));
    m_rec_output_tensor->setStream(m_stream);

    m_det_normalize = ImagePreprocess::Norm::mean_std(m_config.det_mean.data(), m_config.det_std.data(), 1 / 255.0f,
                                           ImagePreprocess::ChannelType::Invert);
    m_rec_normalize = ImagePreprocess::Norm::alpha_beta(1 / 127.5f, -1.0f, ImagePreprocess::ChannelType::Invert);
    m_initialized = true;
    return true;
}

bool VehiclePlateInfer::should_operate(const DetectBox &box) const {
    if (!m_config.operate_on_class_ids.empty() &&
        m_config.operate_on_class_ids.count(box.class_label) == 0) {
        return false;
    }
    float w = box.right - box.left;
    float h = box.bottom - box.top;
    if (w <= 0.f || h <= 0.f) {
        return false;
    }
    if (m_config.min_width > 0 && w < m_config.min_width) {
        return false;
    }
    if (m_config.min_height > 0 && h < m_config.min_height) {
        return false;
    }
    return true;
}

VehiclePlateInfer::RoiBounds VehiclePlateInfer::roi_bounds(const video_pipeline::graph::BaseData::ptr &data,
                                                           const DetectBox &box) const {
    RoiBounds roi;
    if (!data) {
        return roi;
    }
    int w = data->FRAME_WIDTH;
    int h = data->FRAME_HEIGHT;

    if (m_config.det_crop_expand_ratio > 0.f) {
        auto crop = video_pipeline::infer::expand_crop_bounds(data, box, m_config.det_crop_expand_ratio);
        roi.left   = static_cast<float>(crop.left);
        roi.top    = static_cast<float>(crop.top);
        roi.right  = static_cast<float>(crop.right);
        roi.bottom = static_cast<float>(crop.bottom);
        return roi;
    }

    // Paddle crop_image_with_mot converts every box coordinate with int() and
    // then slices image[ymin:ymax, xmin:xmax]. For non-negative coordinates
    // this truncates right/bottom instead of rounding them up.
    roi.left = video_pipeline::infer::clampf(static_cast<float>(static_cast<int>(box.left)),
                                  0.f, static_cast<float>(w - 1));
    roi.top = video_pipeline::infer::clampf(static_cast<float>(static_cast<int>(box.top)),
                                 0.f, static_cast<float>(h - 1));
    roi.right = video_pipeline::infer::clampf(static_cast<float>(static_cast<int>(box.right)),
                                   roi.left + 1.f, static_cast<float>(w));
    roi.bottom = video_pipeline::infer::clampf(static_cast<float>(static_cast<int>(box.bottom)),
                                    roi.top + 1.f, static_cast<float>(h));
    return roi;
}

std::string VehiclePlateInfer::cache_key(const video_pipeline::graph::BaseData::ptr &data, const DetectBox &box) const {
    if (!data || box.track_id < 0) {
        return {};
    }
    std::ostringstream oss;
    oss << data->STREAM_ID << ":" << box.track_id;
    return oss.str();
}

bool VehiclePlateInfer::should_refresh(const video_pipeline::graph::BaseData::ptr &data, const DetectBox &box) const {
    if (!data || box.track_id < 0) {
        return true;
    }
    return data->FRAME_INDEX % m_config.plate_interval == 0;
}

bool VehiclePlateInfer::apply_cache(const video_pipeline::graph::BaseData::ptr &data, DetectBox &box) {
    auto key = cache_key(data, box);
    if (key.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_cache.find(key);
    if (it == m_cache.end()) {
        return false;
    }
    if (m_config.history_ttl > 0 &&
        data->FRAME_INDEX - it->second.last_frame > m_config.history_ttl) {
        m_cache.erase(it);
        return false;
    }
    if (!it->second.best_text.empty()) {
        box.attributes[m_config.attribute_key] = DetectAttribute{it->second.best_text, it->second.best_confidence};
        return true;
    }
    return false;
}

void VehiclePlateInfer::update_cache(const video_pipeline::graph::BaseData::ptr &data, DetectBox &box, const PlateResult &plate) {
    if (!plate.text.empty() && plate.confidence < m_config.rec_min_confidence) {
        return;
    }
    auto key = cache_key(data, box);
    if (key.empty() || plate.text.empty()) {
        box.attributes[m_config.attribute_key] = DetectAttribute{plate.text, plate.confidence};
        return;
    }

    std::lock_guard<std::mutex> lock(m_mutex);
    auto &cached = m_cache[key];
    cached.votes[plate.text]++;
    cached.last_frame = data->FRAME_INDEX;
    if (cached.best_text.empty() || cached.votes[plate.text] > cached.votes[cached.best_text] ||
        (cached.votes[plate.text] == cached.votes[cached.best_text] &&
         plate.confidence > cached.best_confidence)) {
        cached.best_text = plate.text;
        cached.best_confidence = plate.confidence;
    }
    box.attributes[m_config.attribute_key] = DetectAttribute{cached.best_text, cached.best_confidence};
}

bool VehiclePlateInfer::resize_output(video_pipeline::infer::TRTEngine::ptr &engine,
                                      const std::string &input_name,
                                      const std::string &output_name,
                                      const std::shared_ptr<video_pipeline::graph::GpuTensor> &input_tensor,
                                      const std::shared_ptr<video_pipeline::graph::GpuTensor> &output_tensor,
                                      int batch_size) {
    if (engine->has_dynamic_dim() && !engine->set_run_dims(input_name, input_tensor->shape())) {
        ErrorL << "VehiclePlateNode set dynamic input shape failed";
        return false;
    }
    auto run_shape = engine->run_dims(output_name);
    auto dims = video_pipeline::infer::to_i64_dims(run_shape, batch_size);
    if (dims.empty()) {
        return false;
    }
    output_tensor->reshape(dims);
    output_tensor->copyToDevice(false);
    return true;
}

float VehiclePlateInfer::read_tensor_float(const std::shared_ptr<video_pipeline::graph::GpuTensor> &tensor,
                                           video_pipeline::infer::DType dtype,
                                           size_t index) const {
    switch (dtype) {
        case video_pipeline::infer::DType::HALF:
            return video_pipeline::graph::gpuFloat16ToFloat(tensor->hostData<video_pipeline::graph::GpuFloat16>()[index]);
        case video_pipeline::infer::DType::INT32:
            return static_cast<float>(tensor->hostData<int>()[index]);
        case video_pipeline::infer::DType::INT8:
            return static_cast<float>(tensor->hostData<int8_t>()[index]);
        case video_pipeline::infer::DType::UINT8:
            return static_cast<float>(tensor->hostData<uint8_t>()[index]);
        case video_pipeline::infer::DType::FLOAT:
        default:
            return tensor->hostData<float>()[index];
    }
}

void VehiclePlateInfer::preprocess_det_rois(const std::vector<RoiRef> &refs, size_t start, size_t end) {
    int N = static_cast<int>(end - start);
    int target_h = m_config.det_input_height;
    int target_w = m_config.det_input_width;
    if (N == 1 && m_config.det_limit_side_len > 0) {
        const auto &ref = refs[start];
        const auto &state = m_frame_states[ref.frame_index];
        const auto &data = state.data;
        const auto &box = state.boxes[ref.box_index];
        auto roi = roi_bounds(data, box);
        auto shape = video_pipeline::infer::resize_mult32_shape(roi.bottom - roi.top, roi.right - roi.left,
                                         m_config.det_limit_side_len, m_config.det_limit_type);
        target_h = shape.first;
        target_w = shape.second;
    }
    m_det_input_tensor->reshape(N, 3, target_h, target_w);

    bool all_rgb = true;
    for (size_t i = start; i < end; ++i) {
        const auto &ref = refs[i];
        if (!video_pipeline::infer::has_color_image(m_frame_states[ref.frame_index].data)) {
            all_rgb = false;
            break;
        }
    }
    if (all_rgb) {
        auto workspace = m_det_workspace;
        for (int i = 0; i < N; ++i) {
            const auto &ref = refs[start + i];
            auto &state = m_frame_states[ref.frame_index];
            auto &data = state.data;
            const auto &box = state.boxes[ref.box_index];

            auto roi = roi_bounds(data, box);
            int crop_left = static_cast<int>(roi.left);
            int crop_top = static_cast<int>(roi.top);
            int crop_w = std::max(1, static_cast<int>(roi.right - roi.left));
            int crop_h = std::max(1, static_cast<int>(roi.bottom - roi.top));
            int resize_w = target_w;
            int resize_h = target_h;
            if (m_config.det_limit_side_len <= 0) {
                float scale = std::min(static_cast<float>(target_h) / static_cast<float>(crop_h),
                                       static_cast<float>(target_w) / static_cast<float>(crop_w));
                resize_w = std::max(1, static_cast<int>(std::round(crop_w * scale)));
                resize_h = std::max(1, static_cast<int>(std::round(crop_h * scale)));
            }

            // The model normalization uses RGB channel order; invert the BGR source while storing CHW.
            auto det_norm = m_det_normalize;
            video_pipeline::infer::CropBounds crop{crop_left, crop_top, crop_left + crop_w, crop_top + crop_h};
            video_pipeline::infer::ResizeOptions options;
            options.output_index = i;
            options.dst_width = target_w;
            options.dst_height = target_h;
            options.interpolation = ImagePreprocess::InterpolationFlags::INTER_LINEAR;
            options.norm = det_norm;
            options.use_crop = true;
            options.crop = crop;
            options.valid_dst_width = resize_w;
            options.valid_dst_height = resize_h;
            video_pipeline::infer::resize_to_tensor(
                *data->GPU_IMAGE, static_cast<int>(data->YUV_CONVERSION_PROFILE),
                *m_det_input_tensor, workspace, options);
        }
        return;
    }

    std::vector<video_pipeline::infer::ResizeJob> jobs;
    jobs.reserve(N);
    for (int i = 0; i < N; ++i) {
        const auto &ref = refs[start + i];
        auto       &state = m_frame_states[ref.frame_index];
        auto       &data = state.data;
        const auto &box = state.boxes[ref.box_index];
        auto roi = roi_bounds(data, box);
        int crop_left = static_cast<int>(roi.left);
        int crop_top = static_cast<int>(roi.top);
        int crop_w = std::max(1, static_cast<int>(roi.right - roi.left));
        int crop_h = std::max(1, static_cast<int>(roi.bottom - roi.top));
        int resize_w = target_w;
        int resize_h = target_h;
        if (m_config.det_limit_side_len <= 0) {
            float scale = std::min(static_cast<float>(target_h) / static_cast<float>(crop_h),
                                   static_cast<float>(target_w) / static_cast<float>(crop_w));
            resize_w = std::max(1, static_cast<int>(std::round(crop_w * scale)));
            resize_h = std::max(1, static_cast<int>(std::round(crop_h * scale)));
        }
        jobs.push_back({data->GPU_IMAGE,
                        data->YUV_CONVERSION_PROFILE,
                        {crop_left, crop_top, crop_left + crop_w, crop_top + crop_h},
                        resize_w,
                        resize_h,
                        true,
                        false});
    }
    video_pipeline::infer::ResizeOptions options;
    options.dst_width = target_w;
    options.dst_height = target_h;
    options.interpolation = ImagePreprocess::InterpolationFlags::INTER_LINEAR;
    options.norm = m_det_normalize;
    if (!video_pipeline::infer::resize_to_tensor_batch(jobs, *m_det_input_tensor, m_det_workspace, options)) {
        ErrorL << "VehiclePlateNode failed to preprocess NV12 plate detector ROIs";
    }
}

std::vector<VehiclePlateInfer::PlateBox> VehiclePlateInfer::decode_plate_boxes(
    const RoiRef &ref, const float *map, int map_h, int map_w) {
    std::vector<PlateBox> plates;
    if (!map || map_h <= 0 || map_w <= 0) {
        return plates;
    }

    const auto &state = m_frame_states[ref.frame_index];
    const auto &data = state.data;
    const auto &box = state.boxes[ref.box_index];
    auto roi = roi_bounds(data, box);
    float roi_left = roi.left;
    float roi_top = roi.top;
    float roi_w = roi.right - roi.left;
    float roi_h = roi.bottom - roi.top;
    if (roi_w <= 0.f || roi_h <= 0.f) {
        return plates;
    }

    float virtual_w = roi_w;
    float virtual_h = roi_h;
    if (m_config.det_limit_side_len <= 0) {
        float scale = std::min(static_cast<float>(map_h) / roi_h,
                               static_cast<float>(map_w) / roi_w);
        virtual_w = static_cast<float>(map_w) / scale;
        virtual_h = static_cast<float>(map_h) / scale;
    }

    video_pipeline::infer::DBPostProcessConfig config;
    config.threshold = m_config.det_thresh;
    config.box_threshold = m_config.det_box_thresh;
    config.unclip_ratio = m_config.det_unclip_ratio;
    auto db_boxes = video_pipeline::infer::decode_db_boxes(map, map_w, map_h, config);
    for (const auto &db_box : db_boxes) {
        std::array<video_pipeline::infer::geometry::Point2f, 4> scaled_points{};
        for (int i = 0; i < 4; ++i) {
            float px = static_cast<float>(std::nearbyint(
                db_box.quad.points[i].x / static_cast<float>(map_w) * virtual_w));
            float py = static_cast<float>(std::nearbyint(
                db_box.quad.points[i].y / static_cast<float>(map_h) * virtual_h));
            // DBPostProcess clips against shape_list; PlateDetector then clips to the
            // actual vehicle crop and converts the points to image coordinates.
            px = video_pipeline::infer::clampf(px, 0.f, virtual_w);
            py = video_pipeline::infer::clampf(py, 0.f, virtual_h);
            px = video_pipeline::infer::clampf(px, 0.f, std::max(0.f, roi_w - 1.f));
            py = video_pipeline::infer::clampf(py, 0.f, std::max(0.f, roi_h - 1.f));
            scaled_points[i] = {roi_left + px, roi_top + py};
        }
        auto output = video_pipeline::infer::geometry::order_quad(scaled_points);
        float output_w = std::hypot(output.points[1].x - output.points[0].x,
                                    output.points[1].y - output.points[0].y);
        float output_h = std::hypot(output.points[3].x - output.points[0].x,
                                    output.points[3].y - output.points[0].y);
        if (static_cast<int>(output_w) <= 3 || static_cast<int>(output_h) <= 3) {
            continue;
        }
        plates.push_back({output, db_box.confidence});
    }
    std::sort(plates.begin(), plates.end(), [](const PlateBox &a, const PlateBox &b) {
        return a.confidence > b.confidence;
    });
    return plates;
}


void VehiclePlateInfer::preprocess_rec_rois(const std::vector<RoiRef> &refs,
                                            const std::vector<PlateBox> &plates,
                                            size_t start,
                                            size_t end) {
    int N = static_cast<int>(end - start);
    m_rec_input_tensor->reshape(N, 3, m_config.rec_input_height, m_config.rec_input_width);
    auto workspace = m_rec_workspace;
    for (int i = 0; i < N; ++i) {
        const auto &ref   = refs[start + i];
        const auto &plate = plates[start + i];
        auto &data = m_frame_states[ref.frame_index].data;
        if (!video_pipeline::infer::perspective_to_tensor(
                *data->GPU_IMAGE, data->YUV_CONVERSION_PROFILE, plate.quad, *m_rec_input_tensor, i,
                m_config.rec_input_width, m_config.rec_input_height, m_rec_normalize, m_stream,
                workspace)) {
            ErrorL << "VehiclePlateNode perspective crop failed";
        }
    }
}

VehiclePlateInfer::PlateResult VehiclePlateInfer::decode_recognition(
    const float *scores, int time_steps, int num_classes) const {
    PlateResult result;
    if (!scores || time_steps <= 0 || num_classes <= 0) {
        return result;
    }

    int last_idx = -1;
    float conf_sum = 0.f;
    int conf_count = 0;
    for (int t = 0; t < time_steps; ++t) {
        const float *row = scores + static_cast<size_t>(t) * num_classes;
        int best_idx = 0;
        float best_score = row[0];
        for (int c = 1; c < num_classes; ++c) {
            if (row[c] > best_score) {
                best_score = row[c];
                best_idx = c;
            }
        }
        if (best_idx != 0 && best_idx != last_idx &&
            best_idx < static_cast<int>(m_characters.size())) {
            result.text += m_characters[best_idx];
            conf_sum += best_score;
            ++conf_count;
        }
        last_idx = best_idx;
    }
    if (conf_count > 0) {
        result.confidence = conf_sum / conf_count;
    }
    return result;
}

void VehiclePlateInfer::process_chunk(const std::vector<RoiRef> &refs, size_t start, size_t end) {
    if (start >= end) {
        return;
    }
    std::vector<RoiRef> rec_refs;
    std::vector<PlateBox> rec_plates;

    auto ref_key = [](const RoiRef &ref) {
        return std::to_string(ref.frame_index) + ":" + std::to_string(ref.box_index);
    };

    std::unordered_map<std::string, PlateResult> checked_results;
    checked_results.reserve(end - start);
    for (size_t det_idx = start; det_idx < end; ++det_idx) {
        checked_results[ref_key(refs[det_idx])] = PlateResult{};
    }

    // Paddle PP-Vehicle runs plate detection per vehicle crop. Keep that behavior because
    // Resize_Mult32 can produce different H/W for each ROI.
    for (size_t det_idx = start; det_idx < end; ++det_idx) {
        preprocess_det_rois(refs, det_idx, det_idx + 1);
        if (!resize_output(m_det_engine, m_det_input_name, m_det_output_name, m_det_input_tensor,
                           m_det_output_tensor, 1)) {
            continue;
        }

        video_pipeline::infer::TRTEngine::TensorBindings det_bindings{
            {m_det_input_name, m_det_input_tensor},
            {m_det_output_name, m_det_output_tensor},
        };
        if (!m_det_engine->forward(det_bindings, m_stream)) {
            ErrorL << "VehiclePlateNode detector forward failed";
            continue;
        }
        m_det_output_tensor->copyToHost();
        cudaStreamSynchronize(m_stream);

        auto det_dims = m_det_output_tensor->shape();
        if (det_dims.size() < 3) {
            continue;
        }
        int map_h = static_cast<int>(det_dims[det_dims.size() - 2]);
        int map_w = static_cast<int>(det_dims[det_dims.size() - 1]);
        int map_area = map_h * map_w;
        if (map_area <= 0) {
            continue;
        }

        std::vector<float> map(map_area);
        for (int j = 0; j < map_area; ++j) {
            map[j] = read_tensor_float(m_det_output_tensor, m_det_output_dtype, j);
        }
        auto plates = decode_plate_boxes(refs[det_idx], map.data(), map_h, map_w);
        for (const auto &plate : plates) {
            rec_refs.push_back(refs[det_idx]);
            rec_plates.push_back(plate);
        }
    }
    for (size_t rec_start = 0; rec_start < rec_refs.size(); rec_start += static_cast<size_t>(m_config.rec_max_batch_size)) {
        size_t rec_end = std::min(rec_refs.size(), rec_start + static_cast<size_t>(m_config.rec_max_batch_size));
        preprocess_rec_rois(rec_refs, rec_plates, rec_start, rec_end);
        int rec_batch = static_cast<int>(rec_end - rec_start);
        if (!resize_output(m_rec_engine, m_rec_input_name, m_rec_output_name, m_rec_input_tensor,
                           m_rec_output_tensor, rec_batch)) {
            continue;
        }

        video_pipeline::infer::TRTEngine::TensorBindings rec_bindings{
            {m_rec_input_name, m_rec_input_tensor},
            {m_rec_output_name, m_rec_output_tensor},
        };
        if (!m_rec_engine->forward(rec_bindings, m_stream)) {
            ErrorL << "VehiclePlateNode recognizer forward failed";
            continue;
        }
        m_rec_output_tensor->copyToHost();
        cudaStreamSynchronize(m_stream);

        auto rec_dims = m_rec_output_tensor->shape();
        if (rec_dims.size() < 3) {
            continue;
        }
        int time_steps = static_cast<int>(rec_dims[rec_dims.size() - 2]);
        int num_classes = static_cast<int>(rec_dims[rec_dims.size() - 1]);
        int score_count = time_steps * num_classes;
        std::vector<float> scores(score_count);
        for (int i = 0; i < rec_batch; ++i) {
            size_t base = static_cast<size_t>(i) * score_count;
            for (int j = 0; j < score_count; ++j) {
                scores[j] = read_tensor_float(m_rec_output_tensor, m_rec_output_dtype, base + j);
            }
            auto raw = decode_recognition(scores.data(), time_steps, num_classes);
            if (raw.text.size() > 2 && raw.text.size() < 10) {
                raw.text = replace_cn_code(raw.text);
                checked_results[ref_key(rec_refs[rec_start + i])] = raw;
            }
        }
    }

    for (size_t det_idx = start; det_idx < end; ++det_idx) {
        const auto &ref = refs[det_idx];
        auto &state = m_frame_states[ref.frame_index];
        auto &box = state.boxes[ref.box_index];
        update_cache(state.data, box, checked_results[ref_key(ref)]);
    }
}
void VehiclePlateInfer::pre_process(video_pipeline::graph::BatchData::ptr &batch_data) {
    m_frame_states.clear();
    if (!batch_data) {
        return;
    }

    for (auto &data : batch_data->batch_data) {
        if (!data) {
            continue;
        }

        DetectBoxArray input_boxes;
        bool has_input = false;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            auto it = m_pending_boxes.find(data.get());
            if (it != m_pending_boxes.end()) {
                input_boxes = std::move(it->second);
                m_pending_boxes.erase(it);
                has_input = true;
            }
        }
        if (!has_input) {
            set_promise_value(data, {});
            continue;
        }

        FrameState state;
        state.data = data;
        state.boxes = std::move(input_boxes);
        if ((video_pipeline::infer::has_nv12_image(data) || video_pipeline::infer::has_color_image(data)) &&
            !state.boxes.empty()) {
            state.indices.reserve(std::min<int>(state.boxes.size(), m_config.max_rois));
            for (int i = 0; i < static_cast<int>(state.boxes.size()); ++i) {
                auto &box = state.boxes[i];
                box.left = video_pipeline::infer::clampf(box.left, 0.f, static_cast<float>(data->FRAME_WIDTH));
                box.right = video_pipeline::infer::clampf(box.right, 0.f, static_cast<float>(data->FRAME_WIDTH));
                box.top = video_pipeline::infer::clampf(box.top, 0.f, static_cast<float>(data->FRAME_HEIGHT));
                box.bottom = video_pipeline::infer::clampf(box.bottom, 0.f, static_cast<float>(data->FRAME_HEIGHT));
                if (!should_operate(box)) {
                    continue;
                }
                bool has_cache = apply_cache(data, box);
                if (has_cache && !should_refresh(data, box)) {
                    continue;
                }
                if (!should_refresh(data, box) && !has_cache) {
                    continue;
                }
                state.indices.push_back(i);
                if (static_cast<int>(state.indices.size()) >= m_config.max_rois) {
                    break;
                }
            }
        }
        m_frame_states.emplace_back(std::move(state));
    }
}

void VehiclePlateInfer::infer_process(video_pipeline::graph::BatchData::ptr &batch_data) {
    (void)batch_data;
    std::vector<RoiRef> refs;
    for (int frame_idx = 0; frame_idx < static_cast<int>(m_frame_states.size()); ++frame_idx) {
        const auto &state = m_frame_states[frame_idx];
        for (int box_idx : state.indices) refs.push_back({frame_idx, box_idx});
    }
    for (size_t start = 0; start < refs.size(); start += static_cast<size_t>(m_config.det_max_batch_size)) {
        size_t end = std::min(refs.size(), start + static_cast<size_t>(m_config.det_max_batch_size));
        process_chunk(refs, start, end);
    }
}

void VehiclePlateInfer::post_process(video_pipeline::graph::BatchData::ptr &batch_data) {
    (void)batch_data;
    for (auto &state : m_frame_states) {
        set_promise_value(state.data, state.boxes);
    }
    m_frame_states.clear();
}

void VehiclePlateInfer::set_promise_value(const video_pipeline::graph::BaseData::ptr &data, const DetectBoxArray &boxes) {
    if (!data || !data->DETECTBOX_PROMISE) {
        return;
    }
    video_pipeline::graph::trySetDetectionResult(data->DETECTBOX_PROMISE, boxes,
                                "VehiclePlateInfer::set_promise_value");
}

video_pipeline::graph::BaseData::ptr VehiclePlateInfer::commit(const video_pipeline::graph::BaseData::ptr &data) {
    if (!data || m_stopping.load(std::memory_order_relaxed)) {
        return nullptr;
    }

    DetectBoxArray input_boxes;
    video_pipeline::graph::tryGetDetectionResult(data->DETECTBOX_FUTURE, input_boxes,
                                "VehiclePlateInfer::commit");

    auto promise = std::make_shared<std::promise<DetectBoxArray>>();
    data->DETECTBOX_FUTURE = promise->get_future();
    data->DETECTBOX_PROMISE = promise;

    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_pending_boxes[data.get()] = std::move(input_boxes);
    }

    if (m_infer_node->add_data_back(data)) {
        return data;
    }

    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_pending_boxes.erase(data.get());
    }
    data->DETECTBOX_PROMISE = nullptr;
    data->DETECTBOX_FUTURE = {};
    return nullptr;
}
}  // namespace video_pipeline::graph
