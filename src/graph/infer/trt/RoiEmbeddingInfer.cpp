#include "graph/cuda/core/CudaPrimaryContext.h"
#include "graph/cuda/core/GpuWorkspace.h"
#include "graph/runtime/ProcessNode.h"
#include "graph/infer/trt/RoiEmbeddingInfer.h"

#include "graph/cuda/tools/cuda_tools.h"
#include "graph/data/DetectionResultFuture.h"
#include "graph/infer/preprocess/GpuImageUtils.h"
#include "graph/infer/trt/TRTEngine.h"
#include "graph/infer/trt/InferUtils.h"
#include "utils/logger.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <future>
#include <unordered_map>
#include <utility>

namespace video_pipeline::graph {

RoiEmbeddingInfer::RoiEmbeddingInfer(std::string infer_name, int device_id, RoiEmbeddingConfig config)
    : video_pipeline::infer::InferInstance(std::move(infer_name), config.engine_path, device_id, config.max_batch_size),
      m_config(std::move(config)) {}

RoiEmbeddingInfer::~RoiEmbeddingInfer() {
    stop();
    auto context_guard = push_cuda_context();
    if (m_stream) {
        cudaStreamSynchronize(m_stream);
    }
    m_output_tensor.reset();
    m_input_tensor.reset();
    m_workspace.reset();
    m_engine.reset();
    if (m_stream) {
        cudaStreamDestroy(m_stream);
        m_stream = nullptr;
    }
}

bool RoiEmbeddingInfer::init() {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_initialized) {
        return true;
    }
    if (m_config.engine_path.empty()) {
        ErrorL << "RoiEmbeddingInfer engine_path is empty";
        return false;
    }
    auto context_guard = push_cuda_context();
    if (!context_guard) {
        return false;
    }
    m_engine = video_pipeline::infer::TRTEngine::CreateShared(m_config.engine_path, m_device_id);
    if (!m_engine) {
        return false;
    }
    m_engine->print();
    m_dynamic = m_engine->has_dynamic_dim();

    for (int i = 0; i < m_engine->num_bindings(); ++i) {
        std::string name = m_engine->binding_name(i);
        if (m_engine->is_input(i) && m_input_name.empty()) {
            m_input_name = name;
            m_input_shape = m_engine->static_dims(i);
        } else if (!m_engine->is_input(i) && m_output_name.empty()) {
            m_output_name = name;
            m_output_shape = m_engine->static_dims(i);
            m_output_dtype = m_engine->dtype(i);
        }
    }
    if (m_input_name.empty() || m_output_name.empty() || m_input_shape.size() != 4) {
        ErrorL << "RoiEmbeddingInfer requires one NCHW input and one embedding output";
        return false;
    }
    if (m_input_shape[2] > 0) {
        m_config.input_height = m_input_shape[2];
    }
    if (m_input_shape[3] > 0) {
        m_config.input_width = m_input_shape[3];
    }
    if (m_config.max_batch_size <= 0) {
        m_config.max_batch_size = 50;
    }
    if (m_config.max_rois <= 0) {
        m_config.max_rois = m_config.max_batch_size;
    }

    checkCudaRuntime(cudaStreamCreate(&m_stream));
    m_input_tensor = std::make_shared<video_pipeline::graph::GpuTensor>();
    m_input_tensor->setStream(m_stream);
    m_workspace = std::make_shared<video_pipeline::graph::GpuWorkspace>(m_device_id, m_stream);
    m_output_tensor = std::make_shared<video_pipeline::graph::GpuTensor>(video_pipeline::infer::tensor_dtype(m_output_dtype));
    m_output_tensor->setStream(m_stream);

    float mean[] = {0.485f, 0.456f, 0.406f};
    float std[]  = {0.229f, 0.224f, 0.225f};
    m_normalize = ImagePreprocess::Norm::mean_std(mean, std, 1 / 255.0f, ImagePreprocess::ChannelType::Invert);
    m_initialized = true;
    return true;
}

bool RoiEmbeddingInfer::should_operate(const DetectBox &box) const {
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

bool RoiEmbeddingInfer::resize_output(int batch_size) {
    if (m_dynamic && !m_engine->set_run_dims(m_input_name, m_input_tensor->shape())) {
        ErrorL << "RoiEmbeddingInfer set dynamic input shape failed";
        return false;
    }
    auto run_shape = m_engine->run_dims(m_output_name);
    auto dims = video_pipeline::infer::to_i64_dims(run_shape, batch_size);
    if (dims.empty()) {
        return false;
    }
    m_output_tensor->reshape(dims);
    m_output_tensor->copyToDevice(false);
    return true;
}

float RoiEmbeddingInfer::read_output_float(size_t index) const {
    switch (m_output_dtype) {
        case video_pipeline::infer::DType::HALF:
            return video_pipeline::graph::gpuFloat16ToFloat(m_output_tensor->hostData<video_pipeline::graph::GpuFloat16>()[index]);
        case video_pipeline::infer::DType::INT32:
            return static_cast<float>(m_output_tensor->hostData<int>()[index]);
        case video_pipeline::infer::DType::INT8:
            return static_cast<float>(m_output_tensor->hostData<int8_t>()[index]);
        case video_pipeline::infer::DType::UINT8:
            return static_cast<float>(m_output_tensor->hostData<uint8_t>()[index]);
        case video_pipeline::infer::DType::FLOAT:
        default:
            return m_output_tensor->hostData<float>()[index];
    }
}

void RoiEmbeddingInfer::preprocess_rois(const std::vector<RoiRef> &refs, size_t start, size_t end) {
    int N = static_cast<int>(end - start);
    m_input_tensor->reshape(N, 3, m_config.input_height, m_config.input_width);

    const auto &first_ref = refs[start];
    bool use_color_image  = video_pipeline::infer::has_color_image(m_frame_states[first_ref.frame_index].data);
    for (int i = 0; i < N; ++i) {
        const auto &ref  = refs[start + i];
        auto       &data = m_frame_states[ref.frame_index].data;
        if (video_pipeline::infer::has_color_image(data) != use_color_image) {
            ErrorL << "RoiEmbeddingInfer does not support mixed BGR/RGB and NV12 input in one batch";
            return;
        }
    }

    auto workspace = m_workspace;
    if (use_color_image) {
        for (int i = 0; i < N; ++i) {
            const auto &ref   = refs[start + i];
            auto       &state = m_frame_states[ref.frame_index];
            auto       &data  = state.data;
            const auto &box   = state.boxes[ref.box_index];
            int         w     = data->GPU_IMAGE->width();
            int         h     = data->GPU_IMAGE->height();
            int left  = static_cast<int>(std::max(0.f, std::min(box.left, static_cast<float>(w))));
            int top   = static_cast<int>(std::max(0.f, std::min(box.top, static_cast<float>(h))));
            int right = static_cast<int>(std::max(0.f, std::min(box.right, static_cast<float>(w))));
            int bottom =
                static_cast<int>(std::max(0.f, std::min(box.bottom, static_cast<float>(h))));
            right  = std::max(left + 1, std::min(right, w));
            bottom = std::max(top + 1, std::min(bottom, h));

            video_pipeline::infer::CropBounds crop{left, top, right, bottom};
            auto                   norm = m_normalize;
            norm.channel_type           = data->GPU_IMAGE->format() == video_pipeline::graph::GpuPixelFormat::RGB8 ?
                                              ImagePreprocess::ChannelType::Invert :
                                              ImagePreprocess::ChannelType::None;
            video_pipeline::infer::ResizeOptions options;
            options.output_index = i;
            options.dst_width = m_config.input_width;
            options.dst_height = m_config.input_height;
            options.interpolation = ImagePreprocess::InterpolationFlags::INTER_LINEAR;
            options.norm = norm;
            options.use_crop = true;
            options.crop = crop;
            options.valid_dst_width = m_config.input_width;
            options.valid_dst_height = m_config.input_height;
            options.transpose_source = true;
            video_pipeline::infer::resize_to_tensor(
                *data->GPU_IMAGE, static_cast<int>(data->YUV_CONVERSION_PROFILE),
                *m_input_tensor, workspace, options);
        }
    } else {
        std::vector<video_pipeline::infer::ResizeJob> jobs;
        jobs.reserve(N);
        for (int i = 0; i < N; ++i) {
            const auto &ref   = refs[start + i];
            auto       &state = m_frame_states[ref.frame_index];
            auto       &data  = state.data;
            const auto &box   = state.boxes[ref.box_index];
            int         w     = data->GPU_IMAGE->width();
            int         h     = data->GPU_IMAGE->height();
            int left = static_cast<int>(std::max(0.f, std::min(box.left, static_cast<float>(w))));
            int top = static_cast<int>(std::max(0.f, std::min(box.top, static_cast<float>(h))));
            int right = static_cast<int>(std::max(0.f, std::min(box.right, static_cast<float>(w))));
            int bottom = static_cast<int>(std::max(0.f, std::min(box.bottom, static_cast<float>(h))));
            right = std::max(left + 1, std::min(right, w));
            bottom = std::max(top + 1, std::min(bottom, h));
            jobs.push_back({data->GPU_IMAGE, data->YUV_CONVERSION_PROFILE,
                            {left, top, right, bottom}, m_config.input_width,
                            m_config.input_height, true, true});
        }
        auto nv12_norm         = m_normalize;
        nv12_norm.channel_type = ImagePreprocess::ChannelType::None;
        video_pipeline::infer::ResizeOptions options;
        options.dst_width = m_config.input_width;
        options.dst_height = m_config.input_height;
        options.interpolation = ImagePreprocess::InterpolationFlags::INTER_LINEAR;
        options.norm = nv12_norm;
        if (!video_pipeline::infer::resize_to_tensor_batch(jobs, *m_input_tensor, workspace, options)) {
            ErrorL << "RoiEmbeddingInfer failed to preprocess NV12 ROI batch";
        }
    }
}

void RoiEmbeddingInfer::process_chunk(const std::vector<RoiRef> &refs, size_t start, size_t end) {
    if (start >= end) {
        return;
    }
    preprocess_rois(refs, start, end);
    int batch_size = static_cast<int>(end - start);
    if (!resize_output(batch_size)) {
        return;
    }

    video_pipeline::infer::TRTEngine::TensorBindings bindings{
        {m_input_name, m_input_tensor},
        {m_output_name, m_output_tensor},
    };
    if (!m_engine->forward(bindings, m_stream)) {
        ErrorL << "RoiEmbeddingInfer forward failed";
        return;
    }
    m_output_tensor->copyToHost();
    cudaStreamSynchronize(m_stream);

    int feature_dim = video_pipeline::infer::volume_from(m_output_tensor->shape(), 1);
    if (feature_dim <= 0) {
        return;
    }
    for (int i = 0; i < batch_size; ++i) {
        const auto &ref = refs[start + i];
        auto &embedding = m_frame_states[ref.frame_index].boxes[ref.box_index].embedding;
        embedding.resize(feature_dim);
        size_t base = i * static_cast<size_t>(feature_dim);
        double norm = 0.0;
        for (int j = 0; j < feature_dim; ++j) {
            float value = read_output_float(base + j);
            embedding[j] = value;
            norm += static_cast<double>(value) * value;
        }
        if (norm > 0.0) {
            float inv = static_cast<float>(1.0 / std::sqrt(norm));
            for (auto &value : embedding) {
                value *= inv;
            }
        }
    }
}

void RoiEmbeddingInfer::pre_process(video_pipeline::graph::BatchData::ptr &batch_data) {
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
                box.left = std::max(0.f, std::min(box.left, static_cast<float>(data->FRAME_WIDTH)));
                box.right = std::max(0.f, std::min(box.right, static_cast<float>(data->FRAME_WIDTH)));
                box.top = std::max(0.f, std::min(box.top, static_cast<float>(data->FRAME_HEIGHT)));
                box.bottom = std::max(0.f, std::min(box.bottom, static_cast<float>(data->FRAME_HEIGHT)));
                if (should_operate(box)) {
                    state.indices.push_back(i);
                }
                if (static_cast<int>(state.indices.size()) >= m_config.max_rois) {
                    break;
                }
            }
        }

        m_frame_states.emplace_back(std::move(state));
    }
}

void RoiEmbeddingInfer::infer_process(video_pipeline::graph::BatchData::ptr &batch_data) {
    (void)batch_data;
    std::vector<RoiRef> refs;
    for (int frame_idx = 0; frame_idx < static_cast<int>(m_frame_states.size()); ++frame_idx) {
        const auto &state = m_frame_states[frame_idx];
        for (int box_idx : state.indices) {
            refs.push_back({frame_idx, box_idx});
        }
    }
    for (size_t start = 0; start < refs.size(); start += static_cast<size_t>(m_config.max_batch_size)) {
        size_t end = std::min(refs.size(), start + static_cast<size_t>(m_config.max_batch_size));
        process_chunk(refs, start, end);
    }
}

void RoiEmbeddingInfer::post_process(video_pipeline::graph::BatchData::ptr &batch_data) {
    (void)batch_data;
    for (auto &state : m_frame_states) {
        set_promise_value(state.data, state.boxes);
    }
    m_frame_states.clear();
}

void RoiEmbeddingInfer::set_promise_value(const video_pipeline::graph::BaseData::ptr &data, const DetectBoxArray &boxes) {
    if (!data || !data->DETECTBOX_PROMISE) {
        return;
    }
    video_pipeline::graph::trySetDetectionResult(data->DETECTBOX_PROMISE, boxes,
                                "RoiEmbeddingInfer::set_promise_value");
}

video_pipeline::graph::BaseData::ptr RoiEmbeddingInfer::commit(const video_pipeline::graph::BaseData::ptr &data) {
    if (!data || m_stopping.load(std::memory_order_relaxed)) {
        return nullptr;
    }

    auto input_future = data->DETECTBOX_FUTURE;
    DetectBoxArray input_boxes;
    video_pipeline::graph::tryGetDetectionResult(input_future, input_boxes, "RoiEmbeddingInfer::commit");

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
