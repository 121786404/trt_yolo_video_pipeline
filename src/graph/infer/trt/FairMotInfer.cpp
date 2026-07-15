#include "graph/infer/trt/FairMotInfer.h"
#include "graph/runtime/ProcessNode.h"

#include "graph/cuda/core/CudaPrimaryContext.h"
#include "graph/cuda/core/GpuWorkspace.h"
#include "graph/cuda/tools/cuda_tools.h"
#include "graph/data/DetectionResultFuture.h"
#include "graph/data/DetectionBox.h"
#include "graph/infer/preprocess/GpuImageUtils.h"
#include "graph/infer/trt/TRTEngine.h"
#include "utils/logger.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>
#include <unordered_map>
#include <utility>

namespace video_pipeline::infer {

namespace {

std::vector<int64_t> to_int64_dims(const std::vector<int> &dims) {
    return std::vector<int64_t>(dims.begin(), dims.end());
}

bool shape_has_last_dim(const std::vector<int> &dims, int last_dim) {
    return !dims.empty() && dims.back() == last_dim;
}

int dim_or(const std::vector<int> &dims, int index, int fallback) {
    if (index < 0) {
        index += static_cast<int>(dims.size());
    }
    if (index < 0 || index >= static_cast<int>(dims.size())) {
        return fallback;
    }
    return dims[index] > 0 ? dims[index] : fallback;
}

}  // namespace

FairMotInfer::FairMotInfer(std::string infer_name,
                           int         device_id,
                           std::string model_path,
                           std::string label_path,
                           FairMotConfig config)
    : InferInstance(std::move(infer_name), std::move(model_path), device_id, config.max_batch_size),
      m_config(std::move(config)),
      m_area_table(std::make_unique<video_pipeline::infer::ResizeAreaTable>()) {
    if (!label_path.empty()) {
        load_class_names(label_path);
    }
    set_confidence_threshold(m_config.score_thresh);
    // PaddleDetection's video path converts OpenCV BGR frames to RGB before preprocessing.
    m_normalize = ImagePreprocess::Norm::alpha_beta(1.0f / 255.0f, 0.0f, ImagePreprocess::ChannelType::None);
}

FairMotInfer::~FairMotInfer() {
    stop();
    auto context_guard = push_cuda_context();
    if (m_stream) {
        cudaStreamSynchronize(m_stream);
    }
    m_area_table.reset();
    m_workspace.reset();
    m_embedding_tensor.reset();
    m_det_tensor.reset();
    m_scale_factor_tensor.reset();
    m_im_shape_tensor.reset();
    m_input_tensor.reset();
    m_trt_engine.reset();
    if (m_stream) {
        cudaStreamDestroy(m_stream);
        m_stream = nullptr;
    }
}

bool FairMotInfer::init() {
    auto context_guard = push_cuda_context();
    if (!context_guard) {
        return false;
    }
    m_trt_engine = video_pipeline::infer::TRTEngine::CreateShared(m_model_path, m_device_id);
    if (!m_trt_engine) {
        return false;
    }
    m_trt_engine->print();
    if (!init_bindings()) {
        return false;
    }

    checkCudaRuntime(cudaStreamCreate(&m_stream));
    m_input_tensor = std::make_shared<video_pipeline::graph::GpuTensor>();
    m_input_tensor->setStream(m_stream);
    m_workspace = std::make_shared<video_pipeline::graph::GpuWorkspace>(m_device_id, m_stream);
    m_im_shape_tensor = std::make_shared<video_pipeline::graph::GpuTensor>();
    m_im_shape_tensor->setStream(m_stream);
    m_scale_factor_tensor = std::make_shared<video_pipeline::graph::GpuTensor>();
    m_scale_factor_tensor->setStream(m_stream);
    m_det_tensor = std::make_shared<video_pipeline::graph::GpuTensor>();
    m_det_tensor->setStream(m_stream);
    m_embedding_tensor = std::make_shared<video_pipeline::graph::GpuTensor>();
    m_embedding_tensor->setStream(m_stream);
    return true;
}

bool FairMotInfer::init_bindings() {
    m_dynamic = m_trt_engine->has_dynamic_dim();
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    for (int i = 0; i < m_trt_engine->num_bindings(); ++i) {
        std::string name = m_trt_engine->binding_name(i);
        if (m_trt_engine->is_input(i)) {
            inputs.push_back(name);
        } else {
            outputs.push_back(name);
        }
    }

    for (const auto &name : inputs) {
        if (name == "image" || name.find("image") != std::string::npos) {
            m_config.image_input_name = name;
        } else if (name == "im_shape" || name.find("im_shape") != std::string::npos) {
            m_config.im_shape_input_name = name;
        } else if (name == "scale_factor" || name.find("scale_factor") != std::string::npos) {
            m_config.scale_factor_input_name = name;
        }
    }
    if (m_config.image_input_name.empty() && !inputs.empty()) {
        m_config.image_input_name = inputs[0];
    }

    for (const auto &name : outputs) {
        auto dims = m_trt_engine->static_dims(name);
        if (m_config.det_output_name.empty() && shape_has_last_dim(dims, 6)) {
            m_config.det_output_name = name;
        } else if (m_config.embedding_output_name.empty() && shape_has_last_dim(dims, 128)) {
            m_config.embedding_output_name = name;
        }
    }
    if (m_config.det_output_name.empty() && outputs.size() > 0) {
        m_config.det_output_name = outputs[0];
    }
    if (m_config.embedding_output_name.empty() && outputs.size() > 1) {
        m_config.embedding_output_name = outputs[1];
    }

    if (m_config.image_input_name.empty() || m_config.im_shape_input_name.empty() ||
        m_config.scale_factor_input_name.empty() || m_config.det_output_name.empty() ||
        m_config.embedding_output_name.empty()) {
        ErrorL << "FairMotInfer requires image/im_shape/scale_factor inputs and det/embedding outputs";
        return false;
    }

    m_input_shape = m_trt_engine->static_dims(m_config.image_input_name);
    if (m_input_shape.size() != 4) {
        ErrorL << "FairMotInfer image input must be NCHW";
        return false;
    }
    if (m_input_shape[2] > 0) {
        m_config.input_height = m_input_shape[2];
    }
    if (m_input_shape[3] > 0) {
        m_config.input_width = m_input_shape[3];
    }
    return true;
}

void FairMotInfer::pre_process(video_pipeline::graph::BatchData::ptr &batch_data) {
    int batch_size = static_cast<int>(batch_data->batch_data.size());
    if (batch_size <= 0) {
        return;
    }
    if (batch_size != 1) {
        ErrorL << "FairMOT exported model follows Paddle MOT batch_size=1 path, got batch="
               << batch_size;
        batch_data->batch_data.resize(1);
        batch_size = 1;
    }

    int channels = dim_or(m_input_shape, 1, 3);
    m_input_tensor->reshape(batch_size, channels, m_config.input_height, m_config.input_width);
    m_im_shape_tensor->reshape(batch_size, 2);
    m_scale_factor_tensor->reshape(batch_size, 2);
    image_to_tensor_batch(batch_data);
    set_aux_inputs(batch_data);
}

void FairMotInfer::infer_process(video_pipeline::graph::BatchData::ptr &batch_data) {
    if (batch_data->batch_data.empty()) {
        return;
    }
    if (m_dynamic) {
        if (!m_trt_engine->set_run_dims(m_config.image_input_name, m_input_tensor->shape()) ||
            !m_trt_engine->set_run_dims(m_config.im_shape_input_name, m_im_shape_tensor->shape()) ||
            !m_trt_engine->set_run_dims(m_config.scale_factor_input_name,
                                        m_scale_factor_tensor->shape())) {
            ErrorL << "set FairMOT dynamic input shapes failed";
            batch_data->batch_data.clear();
            return;
        }
    }

    m_det_shape = m_trt_engine->run_dims(m_config.det_output_name);
    m_embedding_shape = m_trt_engine->run_dims(m_config.embedding_output_name);
    if (m_det_shape.empty() || m_embedding_shape.empty()) {
        ErrorL << "invalid FairMOT output shape";
        batch_data->batch_data.clear();
        return;
    }
    m_det_tensor->reshape(to_int64_dims(m_det_shape));
    m_embedding_tensor->reshape(to_int64_dims(m_embedding_shape));
    m_det_tensor->copyToDevice(false);
    m_embedding_tensor->copyToDevice(false);

    video_pipeline::infer::TRTEngine::TensorBindings bindings{
        {m_config.image_input_name, m_input_tensor},
        {m_config.im_shape_input_name, m_im_shape_tensor},
        {m_config.scale_factor_input_name, m_scale_factor_tensor},
        {m_config.det_output_name, m_det_tensor},
        {m_config.embedding_output_name, m_embedding_tensor},
    };
    if (!m_trt_engine->forward(bindings, m_stream)) {
        ErrorL << "FairMOT forward failed";
        batch_data->batch_data.clear();
    }
}

void FairMotInfer::post_process(video_pipeline::graph::BatchData::ptr &batch_data) {
    if (batch_data->batch_data.empty()) {
        return;
    }
    m_det_tensor->copyToHost();
    m_embedding_tensor->copyToHost();

    const float *dets = m_det_tensor->hostData<float>();
    const float *embs = m_embedding_tensor->hostData<float>();
    int det_dim = dim_or(m_det_shape, -1, 6);
    int num_boxes = 0;
    if (m_det_shape.size() >= 2 && m_det_shape.back() == 6) {
        num_boxes = dim_or(m_det_shape, static_cast<int>(m_det_shape.size()) - 2, m_config.max_objects);
    }
    num_boxes = std::min(num_boxes, m_config.max_objects);
    int emb_dim = dim_or(m_embedding_shape, -1, 128);

    auto &frame = batch_data->batch_data[0];
    DetectBoxArray boxes;
    boxes.reserve(num_boxes);
    for (int i = 0; i < num_boxes; ++i) {
        const float *det = dets + static_cast<size_t>(i) * det_dim;
        // PaddleDetection mot_jde_infer.py documents pred_dets as:
        // [class, score, x_min, y_min, x_max, y_max].
        int   cls = static_cast<int>(std::round(det[0]));
        float score = det[1];
        if (!std::isfinite(score) || score <= m_config.score_thresh) {
            continue;
        }

        // Paddle sends the raw detector coordinates into JDETracker. Clipping here changes
        // the Kalman measurements for edge-crossing people and can produce different IDs.
        DetectBox box(det[2], det[3], det[4], det[5], score, cls);
        if (cls >= 0 && cls < static_cast<int>(m_class_names.size())) {
            box.class_name = m_class_names[cls];
        } else {
            box.class_name = std::to_string(cls);
        }
        box.embedding.resize(emb_dim);
        const float *emb = embs + static_cast<size_t>(i) * emb_dim;
        std::copy(emb, emb + emb_dim, box.embedding.begin());
        boxes.emplace_back(std::move(box));
    }
    set_detection_result(frame, boxes);
}

void FairMotInfer::image_to_tensor_batch(video_pipeline::graph::BatchData::ptr &batch_data) {
    if (!batch_data || batch_data->batch_data.empty()) {
        return;
    }

    auto &first_frame = batch_data->batch_data.front();
    bool use_color_image = video_pipeline::infer::has_color_image(first_frame);
    auto interpolation = ImagePreprocess::InterpolationFlags::INTER_AREA;
    video_pipeline::infer::ResizeAreaTableView area_table;
    if (interpolation == ImagePreprocess::InterpolationFlags::INTER_AREA) {
        int src_width = first_frame->GPU_IMAGE ? first_frame->GPU_IMAGE->width() : first_frame->FRAME_WIDTH;
        int src_height = first_frame->GPU_IMAGE ? first_frame->GPU_IMAGE->height() : first_frame->FRAME_HEIGHT;
        double ratio = std::min(static_cast<double>(m_config.input_height) / src_height,
                                static_cast<double>(m_config.input_width) / src_width);
        int resized_width = static_cast<int>(std::round(src_width * ratio));
        int resized_height = static_cast<int>(std::round(src_height * ratio));
        if (resized_width <= src_width && resized_height <= src_height) {
            area_table = m_area_table->prepare(
                src_width, src_height, resized_width, resized_height, m_stream);
        }
    }

    auto preprocess_norm = m_normalize;
    if (!use_color_image) {
        // The NV12 sampler emits BGR. Paddle's FairMOT video path converts each
        // OpenCV BGR frame to RGB before LetterBoxResize and normalization.
        preprocess_norm.channel_type = ImagePreprocess::ChannelType::Invert;
    }
    if (!video_pipeline::infer::preprocess_letterbox_batch(batch_data, *m_input_tensor, m_workspace,
                                                m_config.input_width, m_config.input_height, 128,
                                                preprocess_norm, interpolation, area_table)) {
        ErrorL << "FairMotInfer batch must contain only GPU BGR/RGB images or only GPU NV12 frames";
    }
}

void FairMotInfer::set_aux_inputs(video_pipeline::graph::BatchData::ptr &batch_data) {
    int N = static_cast<int>(batch_data->batch_data.size());
    float *im_shape = m_im_shape_tensor->hostData<float>();
    float *scale_factor = m_scale_factor_tensor->hostData<float>();
    for (int i = 0; i < N; ++i) {
        auto &frame = batch_data->batch_data[i];
        int frame_height = frame->GPU_IMAGE ? frame->GPU_IMAGE->height() : frame->FRAME_HEIGHT;
        int frame_width = frame->GPU_IMAGE ? frame->GPU_IMAGE->width() : frame->FRAME_WIDTH;
        float ratio_h = static_cast<float>(m_config.input_height) / static_cast<float>(frame_height);
        float ratio_w = static_cast<float>(m_config.input_width) / static_cast<float>(frame_width);
        float ratio = std::min(ratio_h, ratio_w);
        im_shape[i * 2] = std::round(frame_height * ratio);
        im_shape[i * 2 + 1] = std::round(frame_width * ratio);
        scale_factor[i * 2] = ratio;
        scale_factor[i * 2 + 1] = ratio;
    }
    m_im_shape_tensor->copyToDevice();
    m_scale_factor_tensor->copyToDevice();
}

void FairMotInfer::set_detection_result(const video_pipeline::graph::BaseData::ptr &data, const DetectBoxArray &boxes) {
    if (!data || !data->DETECTBOX_PROMISE) {
        return;
    }
    video_pipeline::graph::trySetDetectionResult(data->DETECTBOX_PROMISE, boxes,
                                "FairMotInfer::set_detection_result");
}

void FairMotInfer::fulfill_pending_promises() {
    std::lock_guard<std::mutex> lock(m_pending_mutex);
    for (auto &weak_promise : m_pending_promises) {
        auto promise = weak_promise.lock();
        if (!promise) {
            continue;
        }
        video_pipeline::graph::trySetDetectionResult(promise, {}, "FairMotInfer::fulfill_pending_promises");
    }
    m_pending_promises.clear();
}

video_pipeline::graph::BaseData::ptr FairMotInfer::commit(const video_pipeline::graph::BaseData::ptr &data) {
    if (m_stopping.load(std::memory_order_relaxed)) {
        return nullptr;
    }
    auto promise = std::make_shared<std::promise<DetectBoxArray>>();
    data->DETECTBOX_FUTURE = promise->get_future();
    data->DETECTBOX_PROMISE = promise;
    {
        std::lock_guard<std::mutex> lock(m_pending_mutex);
        m_pending_promises.emplace_back(promise);
    }
    if (!m_infer_node->add_data_back(data)) {
        set_detection_result(data, {});
        return nullptr;
    }
    return data;
}

void FairMotInfer::stop_accepting() {
    InferInstance::stop_accepting();
    fulfill_pending_promises();
}

}  // namespace video_pipeline::infer
