//
// Created by lijin on 2023/12/21.
//

#include "graph/infer/trt/YoloInfer.h"
#include "graph/runtime/ProcessNode.h"

#include "graph/data/AffineMatrix.h"
#include "graph/data/GpuTensor.h"
#include "graph/cuda/core/CudaPrimaryContext.h"
#include "graph/cuda/core/GpuWorkspace.h"
#include "graph/cuda/tools/cuda_tools.h"
#include "graph/data/DetectionResultFuture.h"
#include "graph/infer/preprocess/GpuImageUtils.h"
#include "graph/infer/trt/InferUtils.h"
#include "graph/infer/trt/TRTEngine.h"
#include "utils/logger.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <future>
#include <numeric>
#include <string>
#include <utility>

namespace video_pipeline::infer {

namespace {


static std::string lower_name(std::string name) {
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return name;
}

static bool contains(const std::string &name, const std::string &pattern) {
    return name.find(pattern) != std::string::npos;
}

static int volume(const std::vector<int> &dims, int start_axis = 0) {
    int out = 1;
    for (int i = start_axis; i < static_cast<int>(dims.size()); ++i) {
        out *= std::max(1, dims[i]);
    }
    return out;
}

static bool is_float_dtype(video_pipeline::infer::DType dtype) {
    return dtype == video_pipeline::infer::DType::FLOAT || dtype == video_pipeline::infer::DType::HALF;
}

static bool same_name(const std::string &lhs, const std::string &rhs) {
    return !lhs.empty() && lhs == rhs;
}

static void affine_project(float *matrix, float x, float y, float *ox, float *oy) {
    *ox = matrix[0] * x + matrix[1] * y + matrix[2];
    *oy = matrix[3] * x + matrix[4] * y + matrix[5];
}

static bool detection_order_less(const DetectBox &lhs, const DetectBox &rhs) {
    constexpr float kScoreTieEpsilon = 1e-5f;
    constexpr float kCoordTieEpsilon = 1e-3f;

    if (std::fabs(lhs.confidence - rhs.confidence) > kScoreTieEpsilon) {
        return lhs.confidence > rhs.confidence;
    }

    auto coord_less = [](float a, float b) {
        return std::fabs(a - b) > kCoordTieEpsilon && a < b;
    };
    if (coord_less(lhs.top, rhs.top)) {
        return true;
    }
    if (coord_less(rhs.top, lhs.top)) {
        return false;
    }
    if (coord_less(lhs.left, rhs.left)) {
        return true;
    }
    if (coord_less(rhs.left, lhs.left)) {
        return false;
    }
    if (coord_less(lhs.bottom, rhs.bottom)) {
        return true;
    }
    if (coord_less(rhs.bottom, lhs.bottom)) {
        return false;
    }
    if (coord_less(lhs.right, rhs.right)) {
        return true;
    }
    if (coord_less(rhs.right, lhs.right)) {
        return false;
    }
    return lhs.class_label < rhs.class_label;
}

}  // namespace

YoloInfer::YoloInfer(std::string infer_name,
                                       int         device_id,
                                       std::string model_path,
                                       std::string label_path,
                                       float       score_threshold,
                                       float       nms_threshold,
                                       int         max_batch_size,
                                       PreprocessMode preprocess_mode,
                                       float       input_alpha,
                                       InterpolationFlags interpolation,
                                       std::array<float, 3> input_mean,
                                       std::array<float, 3> input_std)
    : InferInstance(std::move(infer_name), std::move(model_path), device_id, max_batch_size),
      m_preprocess_mode(preprocess_mode),
      m_input_alpha(input_alpha),
      m_interpolation(interpolation),
      m_input_mean(input_mean),
      m_input_std(input_std) {
    load_class_names(label_path);
    set_confidence_threshold(score_threshold);
    set_nms_threshold(nms_threshold);
}

YoloInfer::~YoloInfer() {
    stop();
    auto context_guard = push_cuda_context();
    if (m_stream) {
        cudaStreamSynchronize(m_stream);
    }
    m_workspace.reset();
    m_keypoints_output.tensor.reset();
    m_masks_output.tensor.reset();
    m_classes_output.tensor.reset();
    m_scores_output.tensor.reset();
    m_boxes_output.tensor.reset();
    m_num_output.tensor.reset();
    m_input_tensor.reset();
    m_trt_engine.reset();
    if (m_stream) {
        cudaStreamDestroy(m_stream);
        m_stream = nullptr;
    }
}

bool YoloInfer::init() {
    auto context_guard = push_cuda_context();
    if (!context_guard) {
        return false;
    }
    m_trt_engine = video_pipeline::infer::TRTEngine::CreateShared(m_model_path, m_device_id);
    if (!m_trt_engine) {
        return false;
    }

    m_trt_engine->print();
    m_dynamic = m_trt_engine->has_dynamic_dim();

    checkCudaRuntime(cudaStreamCreate(&m_stream));

    if (!init_bindings()) {
        return false;
    }

    m_input_tensor = std::make_shared<video_pipeline::graph::GpuTensor>();
    m_input_tensor->setStream(m_stream);
    m_workspace = std::make_shared<video_pipeline::graph::GpuWorkspace>(m_device_id, m_stream);

    m_normalize = ImagePreprocess::Norm::mean_std(m_input_mean.data(), m_input_std.data(), m_input_alpha,
                                       ImagePreprocess::ChannelType::Invert);
    return true;
}

bool YoloInfer::bind_output(OutputBinding &binding, const std::string &name) {
    if (name.empty()) {
        return false;
    }
    binding.name         = name;
    binding.trt_type     = m_trt_engine->dtype(name);
    binding.static_shape = m_trt_engine->static_dims(name);
    binding.run_shape    = binding.static_shape;
    binding.tensor       = std::make_shared<video_pipeline::graph::GpuTensor>(video_pipeline::infer::tensor_dtype(binding.trt_type));
    binding.tensor->setStream(m_stream);
    return true;
}

bool YoloInfer::has_output(const OutputBinding &binding) const {
    return !binding.name.empty() && binding.tensor != nullptr;
}

bool YoloInfer::init_bindings() {
    std::vector<std::string> outputs;
    std::unordered_map<std::string, std::vector<int>> dims_by_name;
    std::unordered_map<std::string, video_pipeline::infer::DType> dtype_by_name;

    for (int i = 0; i < m_trt_engine->num_bindings(); ++i) {
        std::string name = m_trt_engine->binding_name(i);
        if (m_trt_engine->is_input(i)) {
            if (m_input_name.empty()) {
                m_input_name   = name;
                m_input_shapes = m_trt_engine->static_dims(i);
            }
            continue;
        }
        outputs.push_back(name);
        dims_by_name[name]  = m_trt_engine->static_dims(i);
        dtype_by_name[name] = m_trt_engine->dtype(i);
    }

    if (m_input_name.empty() || m_input_shapes.size() != 4) {
        ErrorL << "YoloInfer requires one NCHW input";
        return false;
    }

    std::string num_name;
    std::string boxes_name;
    std::string scores_name;
    std::string classes_name;
    std::string masks_name;
    std::string keypoints_name;

    for (const auto &name : outputs) {
        std::string lname = lower_name(name);
        auto        dims  = dims_by_name[name];
        auto        dtype = dtype_by_name[name];
        int         rank  = static_cast<int>(dims.size());
        int         last  = rank > 0 ? dims.back() : 1;

        if (num_name.empty() && (contains(lname, "num") || contains(lname, "count")) &&
            volume(dims, 1) <= 4) {
            num_name = name;
        }
        if (boxes_name.empty() && (contains(lname, "box") || contains(lname, "bbox")) &&
            rank == 3 && (last == 4 || last == 5) && is_float_dtype(dtype)) {
            boxes_name = name;
        }
        if (scores_name.empty() && (contains(lname, "score") || contains(lname, "conf")) &&
            rank == 2 && is_float_dtype(dtype)) {
            scores_name = name;
        }
        if (classes_name.empty() && (contains(lname, "class") || contains(lname, "label")) &&
            rank == 2) {
            classes_name = name;
        }
        if (masks_name.empty() && (contains(lname, "mask") || contains(lname, "seg")) &&
            rank == 4 && is_float_dtype(dtype)) {
            masks_name = name;
        }
        if (keypoints_name.empty() &&
            (contains(lname, "kpt") || contains(lname, "keypoint") || contains(lname, "pose")) &&
            rank == 4 && (last == 2 || last == 3) && is_float_dtype(dtype)) {
            keypoints_name = name;
        }
    }

    for (const auto &name : outputs) {
        auto dims  = dims_by_name[name];
        auto dtype = dtype_by_name[name];
        int  rank  = static_cast<int>(dims.size());
        int  last  = rank > 0 ? dims.back() : 1;

        if (num_name.empty() && volume(dims, 1) <= 4) {
            num_name = name;
        } else if (boxes_name.empty() && rank == 3 && (last == 4 || last == 5) &&
                   is_float_dtype(dtype)) {
            boxes_name = name;
        } else if (scores_name.empty() && rank == 2 && is_float_dtype(dtype)) {
            scores_name = name;
        } else if (classes_name.empty() && rank == 2) {
            classes_name = name;
        }
        if (keypoints_name.empty() && !same_name(name, masks_name) && rank == 4 &&
            (last == 2 || last == 3) && is_float_dtype(dtype)) {
            keypoints_name = name;
        } else if (masks_name.empty() && !same_name(name, keypoints_name) && rank == 4 &&
                   is_float_dtype(dtype)) {
            masks_name = name;
        }
    }

    if (!bind_output(m_num_output, num_name) || !bind_output(m_boxes_output, boxes_name) ||
        !bind_output(m_scores_output, scores_name) ||
        !bind_output(m_classes_output, classes_name)) {
        ErrorL << "YoloInfer requires post-NMS outputs: num, boxes, scores, classes";
        return false;
    }
    bind_output(m_masks_output, masks_name);
    bind_output(m_keypoints_output, keypoints_name);

    InfoL << "YoloInfer input=" << m_input_name
          << " num=" << m_num_output.name
          << " boxes=" << m_boxes_output.name
          << " scores=" << m_scores_output.name
          << " classes=" << m_classes_output.name
          << " masks=" << (has_output(m_masks_output) ? m_masks_output.name : "-")
          << " keypoints=" << (has_output(m_keypoints_output) ? m_keypoints_output.name : "-");
    return true;
}

bool YoloInfer::resize_outputs(int batch_size) {
    OutputBinding *outputs[] = {
        &m_num_output,
        &m_boxes_output,
        &m_scores_output,
        &m_classes_output,
        &m_masks_output,
        &m_keypoints_output,
    };
    for (auto *binding : outputs) {
        if (!has_output(*binding)) {
            continue;
        }
        binding->run_shape = m_trt_engine->run_dims(binding->name);
        auto dims = video_pipeline::infer::to_i64_dims(binding->run_shape, batch_size);
        if (dims.empty()) {
            ErrorL << "Invalid output shape: " << binding->name;
            return false;
        }
        binding->tensor->reshape(dims);
        binding->tensor->copyToDevice(false);
    }
    return true;
}

void YoloInfer::pre_process(video_pipeline::graph::BatchData::ptr &data) {
    int batch_size = static_cast<int>(data->batch_data.size());
    if (batch_size <= 0) {
        return;
    }

    int alloc_batch = m_dynamic ? batch_size : std::max(1, m_input_shapes[0]);
    m_input_tensor->reshape(alloc_batch, m_input_shapes[1], m_input_shapes[2], m_input_shapes[3]);
    image_to_tensor_batch(data, m_input_tensor);
}

void YoloInfer::infer_process(video_pipeline::graph::BatchData::ptr &data) {
    int batch_size = static_cast<int>(data->batch_data.size());
    if (batch_size <= 0) {
        return;
    }

    if (m_dynamic && !m_trt_engine->set_run_dims(m_input_name, m_input_tensor->shape())) {
        ErrorL << "set dynamic input shape failed";
        data->batch_data.clear();
        return;
    }

    if (!resize_outputs(batch_size)) {
        data->batch_data.clear();
        return;
    }

    video_pipeline::infer::TRTEngine::TensorBindings bindings{
        {m_input_name, m_input_tensor},
        {m_num_output.name, m_num_output.tensor},
        {m_boxes_output.name, m_boxes_output.tensor},
        {m_scores_output.name, m_scores_output.tensor},
        {m_classes_output.name, m_classes_output.tensor},
    };
    if (has_output(m_masks_output)) {
        bindings[m_masks_output.name] = m_masks_output.tensor;
    }
    if (has_output(m_keypoints_output)) {
        bindings[m_keypoints_output.name] = m_keypoints_output.tensor;
    }

    if (!m_trt_engine->forward(bindings, m_stream)) {
        ErrorL << "YoloInfer forward failed";
        data->batch_data.clear();
    }
}

float YoloInfer::read_float(const OutputBinding &binding, size_t index) const {
    switch (binding.trt_type) {
        case video_pipeline::infer::DType::HALF:
            return video_pipeline::graph::gpuFloat16ToFloat(binding.tensor->hostData<video_pipeline::graph::GpuFloat16>()[index]);
        case video_pipeline::infer::DType::INT32:
            return static_cast<float>(binding.tensor->hostData<int>()[index]);
        case video_pipeline::infer::DType::INT8:
            return static_cast<float>(binding.tensor->hostData<int8_t>()[index]);
        case video_pipeline::infer::DType::UINT8:
            return static_cast<float>(binding.tensor->hostData<uint8_t>()[index]);
        case video_pipeline::infer::DType::FLOAT:
        default:
            return binding.tensor->hostData<float>()[index];
    }
}

int YoloInfer::read_int(const OutputBinding &binding, size_t index) const {
    switch (binding.trt_type) {
        case video_pipeline::infer::DType::INT32:
            return binding.tensor->hostData<int>()[index];
        case video_pipeline::infer::DType::INT8:
            return static_cast<int>(binding.tensor->hostData<int8_t>()[index]);
        case video_pipeline::infer::DType::UINT8:
            return static_cast<int>(binding.tensor->hostData<uint8_t>()[index]);
        case video_pipeline::infer::DType::HALF:
            return static_cast<int>(std::round(video_pipeline::graph::gpuFloat16ToFloat(binding.tensor->hostData<video_pipeline::graph::GpuFloat16>()[index])));
        case video_pipeline::infer::DType::FLOAT:
        default:
            return static_cast<int>(std::round(binding.tensor->hostData<float>()[index]));
    }
}

int YoloInfer::dim_at(const OutputBinding &binding, int index, int fallback) const {
    const auto &dims = binding.tensor->shape();
    if (index < 0) {
        index += static_cast<int>(dims.size());
    }
    if (index < 0 || index >= static_cast<int>(dims.size())) {
        return fallback;
    }
    return static_cast<int>(dims[index]);
}

int YoloInfer::volume_from(const OutputBinding &binding, int start_axis) const {
    const auto &dims = binding.tensor->shape();
    int out = 1;
    for (int i = start_axis; i < static_cast<int>(dims.size()); ++i) {
        out *= static_cast<int>(dims[i]);
    }
    return out;
}

void YoloInfer::fill_mask(DetectBox &box, int batch_index, int det_index) {
    if (!has_output(m_masks_output)) {
        return;
    }
    int mask_count = dim_at(m_masks_output, 1, 0);
    int mask_h     = dim_at(m_masks_output, 2, 0);
    int mask_w     = dim_at(m_masks_output, 3, 0);
    if (det_index >= mask_count || mask_h <= 0 || mask_w <= 0) {
        return;
    }

    int batch_stride = std::max(1, volume_from(m_masks_output, 1));
    int det_stride   = mask_h * mask_w;
    size_t base = static_cast<size_t>(batch_index) * batch_stride +
                  static_cast<size_t>(det_index) * det_stride;

    box.mask_width  = mask_w;
    box.mask_height = mask_h;
    box.mask.resize(static_cast<size_t>(det_stride));
    for (int i = 0; i < det_stride; ++i) {
        box.mask[i] = read_float(m_masks_output, base + i) > 0.5f ? 1 : 0;
    }
}

void YoloInfer::fill_keypoints(DetectBox &box,
                               int        batch_index,
                               int        det_index,
                               float     *d2i,
                               int        frame_w,
                               int        frame_h) {
    if (!has_output(m_keypoints_output)) {
        return;
    }
    int det_count = dim_at(m_keypoints_output, 1, 0);
    int nkpt      = dim_at(m_keypoints_output, 2, 0);
    int ndim      = dim_at(m_keypoints_output, 3, 0);
    if (det_index >= det_count || nkpt <= 0 || ndim < 2) {
        return;
    }

    int batch_stride = std::max(1, volume_from(m_keypoints_output, 1));
    int det_stride   = nkpt * ndim;
    size_t base = static_cast<size_t>(batch_index) * batch_stride +
                  static_cast<size_t>(det_index) * det_stride;

    box.keypoints.reserve(nkpt);
    for (int i = 0; i < nkpt; ++i) {
        size_t offset = base + static_cast<size_t>(i) * ndim;
        float  x      = read_float(m_keypoints_output, offset);
        float  y      = read_float(m_keypoints_output, offset + 1);
        float  ox = 0.f, oy = 0.f;
        affine_project(d2i, x, y, &ox, &oy);
        ox = std::min(std::max(ox, 0.f), static_cast<float>(frame_w));
        oy = std::min(std::max(oy, 0.f), static_cast<float>(frame_h));

        DetectKeyPoint keypoint;
        keypoint.x          = ox;
        keypoint.y          = oy;
        keypoint.confidence = ndim > 2 ? read_float(m_keypoints_output, offset + 2) : 1.f;
        box.keypoints.emplace_back(keypoint);
    }
}

void YoloInfer::post_process(video_pipeline::graph::BatchData::ptr &data) {
    int batch_size = static_cast<int>(data->batch_data.size());
    if (batch_size <= 0) {
        return;
    }

    m_num_output.tensor->copyToHost();
    m_boxes_output.tensor->copyToHost();
    m_scores_output.tensor->copyToHost();
    m_classes_output.tensor->copyToHost();
    if (has_output(m_masks_output)) {
        m_masks_output.tensor->copyToHost();
    }
    if (has_output(m_keypoints_output)) {
        m_keypoints_output.tensor->copyToHost();
    }

    int max_det       = dim_at(m_boxes_output, 1, MAX_IMAGE_BBOX);
    int box_dim       = dim_at(m_boxes_output, 2, 4);
    int num_stride    = std::max(1, volume_from(m_num_output, 1));
    int boxes_stride  = std::max(1, volume_from(m_boxes_output, 1));
    int scores_stride = std::max(1, volume_from(m_scores_output, 1));
    int class_stride  = std::max(1, volume_from(m_classes_output, 1));

    for (int ib = 0; ib < batch_size; ++ib) {
        int count = read_int(m_num_output, static_cast<size_t>(ib) * num_stride);
        count = std::max(0, std::min({count, max_det, MAX_IMAGE_BBOX}));

        DetectBoxArray output;
        output.reserve(count);
        auto &frame = data->batch_data[ib];

        for (int i = 0; i < count; ++i) {
            size_t box_base = static_cast<size_t>(ib) * boxes_stride + static_cast<size_t>(i) * box_dim;
            float score = read_float(m_scores_output, static_cast<size_t>(ib) * scores_stride + i);
            if (score < m_confidence_threshold) {
                continue;
            }

            int label = read_int(m_classes_output, static_cast<size_t>(ib) * class_stride + i);
            float x1 = read_float(m_boxes_output, box_base + 0);
            float y1 = read_float(m_boxes_output, box_base + 1);
            float x2 = read_float(m_boxes_output, box_base + 2);
            float y2 = read_float(m_boxes_output, box_base + 3);

            float ox1, oy1, ox2, oy2;
            if (m_preprocess_mode == PreprocessMode::Stretch) {
                // OpenCV resize uses half-pixel coordinates while sampling pixels, but
                // PaddleDetection restores PP-YOLOE boxes with scale_factor only. Reusing
                // the sampling matrix here adds (scale - 1) / 2 to every box coordinate.
                const float scale_x = static_cast<float>(frame->FRAME_WIDTH) /
                                      static_cast<float>(m_input_shapes[3]);
                const float scale_y = static_cast<float>(frame->FRAME_HEIGHT) /
                                      static_cast<float>(m_input_shapes[2]);
                ox1 = x1 * scale_x;
                oy1 = y1 * scale_y;
                ox2 = x2 * scale_x;
                oy2 = y2 * scale_y;
            } else {
                affine_project(frame->CUDA_AFFINMATRIX.d2i, x1, y1, &ox1, &oy1);
                affine_project(frame->CUDA_AFFINMATRIX.d2i, x2, y2, &ox2, &oy2);
            }
            if (ox1 > ox2) {
                std::swap(ox1, ox2);
            }
            if (oy1 > oy2) {
                std::swap(oy1, oy2);
            }

            float W = static_cast<float>(frame->FRAME_WIDTH);
            float H = static_cast<float>(frame->FRAME_HEIGHT);
            ox1 = std::min(std::max(ox1, 0.f), W);
            oy1 = std::min(std::max(oy1, 0.f), H);
            ox2 = std::min(std::max(ox2, 0.f), W);
            oy2 = std::min(std::max(oy2, 0.f), H);
            if (ox2 <= ox1 || oy2 <= oy1) {
                continue;
            }

            DetectBox box(ox1, oy1, ox2, oy2, score, label);
            if (box_dim >= 5) {
                box.has_rotation = true;
                box.rotation     = read_float(m_boxes_output, box_base + 4);
            }
            fill_mask(box, ib, i);
            fill_keypoints(box, ib, i, frame->CUDA_AFFINMATRIX.d2i, frame->FRAME_WIDTH, frame->FRAME_HEIGHT);
            if (label >= 0 && label < static_cast<int>(m_class_names.size())) {
                box.class_name = m_class_names[label];
            }
            output.emplace_back(std::move(box));
        }

        // EfficientNMS does not guarantee a stable order for equal-score boxes
        // across batch lanes. DeepSORT consumes detections in order when it
        // creates tracks, so normalize ties before handing results downstream.
        std::stable_sort(output.begin(), output.end(), detection_order_less);
        set_promise_value(frame, output);
    }
}

void YoloInfer::set_promise_value(const video_pipeline::graph::BaseData::ptr &data, const DetectBoxArray &boxes) {
    if (!data || !data->DETECTBOX_PROMISE) {
        return;
    }
    video_pipeline::graph::trySetDetectionResult(data->DETECTBOX_PROMISE, boxes,
                                "YoloInfer::set_promise_value");
}

void YoloInfer::compute_preprocess_matrix(video_pipeline::cuda::AffineMatrix &affine,
                                       int from_w, int from_h,
                                       int to_w, int to_h) const {
    if (m_preprocess_mode == PreprocessMode::Stretch) {
        float sx = static_cast<float>(to_w) / static_cast<float>(from_w);
        float sy = static_cast<float>(to_h) / static_cast<float>(from_h);
        affine.i2d[0] = sx;
        affine.i2d[1] = 0.f;
        affine.i2d[2] = sx * 0.5f - 0.5f;
        affine.i2d[3] = 0.f;
        affine.i2d[4] = sy;
        affine.i2d[5] = sy * 0.5f - 0.5f;
        affine.d2i[0] = 1.f / sx;
        affine.d2i[1] = 0.f;
        affine.d2i[2] = 0.5f / sx - 0.5f;
        affine.d2i[3] = 0.f;
        affine.d2i[4] = 1.f / sy;
        affine.d2i[5] = 0.5f / sy - 0.5f;
        return;
    }
    affine.compute(from_w, from_h, to_w, to_h);
}

void YoloInfer::image_to_tensor(video_pipeline::graph::BaseData::ptr           &data,
                                         std::shared_ptr<video_pipeline::graph::GpuTensor> &tensor,
                                         int                            ibatch) {
    int input_w = tensor->dim(3);
    int input_h = tensor->dim(2);
    if (!data->GPU_IMAGE ||
        (!video_pipeline::infer::has_color_image(data) && !video_pipeline::infer::has_nv12_image(data))) {
        ErrorL << "YoloInfer input requires an NV12, RGB8, or BGR8 GPU image";
        return;
    }

    auto interpolation = m_interpolation;
    auto resize_mode = m_preprocess_mode == PreprocessMode::Stretch
                           ? video_pipeline::infer::ResizeMode::Stretch
                           : video_pipeline::infer::ResizeMode::Letterbox;

    video_pipeline::infer::ResizeOptions options;
    options.output_index = ibatch;
    options.dst_width = input_w;
    options.dst_height = input_h;
    options.mode = resize_mode;
    options.interpolation = interpolation;
    options.padding_value = 114;
    options.norm = m_normalize;

    video_pipeline::cuda::AffineMatrix affine;
    if (!video_pipeline::infer::resize_to_tensor(
            *data->GPU_IMAGE, static_cast<int>(data->YUV_CONVERSION_PROFILE),
            *tensor, m_workspace, options, &affine)) {
        ErrorL << "YoloInfer resize preprocessing failed";
        return;
    }
    data->CUDA_AFFINMATRIX = affine;
}

void YoloInfer::image_to_tensor_batch(video_pipeline::graph::BatchData::ptr          &batch_data,
                                               std::shared_ptr<video_pipeline::graph::GpuTensor> &tensor) {
    int N = static_cast<int>(batch_data->batch_data.size());
    if (N == 0) {
        return;
    }

    bool all_nv12 = true;
    for (const auto &frame : batch_data->batch_data) {
        bool use_rgb = video_pipeline::infer::has_color_image(frame);
        if (use_rgb || !video_pipeline::infer::has_nv12_image(frame)) {
            all_nv12 = false;
            break;
        }
    }
    if (!all_nv12 || m_interpolation == InterpolationFlags::INTER_AREA) {
        for (int i = 0; i < N; ++i) {
            image_to_tensor(batch_data->batch_data[i], tensor, i);
        }
        return;
    }

    int input_w = tensor->dim(3);
    int input_h = tensor->dim(2);

    std::vector<video_pipeline::infer::ResizeJob> jobs;
    jobs.reserve(N);
    for (int i = 0; i < N; ++i) {
        auto    &frame = batch_data->batch_data[i];
        const auto &image = *frame->GPU_IMAGE;
        int      w     = image.width();
        int      h     = image.height();

        video_pipeline::cuda::AffineMatrix affine;
        compute_preprocess_matrix(affine, w, h, input_w, input_h);
        frame->CUDA_AFFINMATRIX = affine;
        video_pipeline::infer::ResizeJob job;
        job.image = frame->GPU_IMAGE;
        job.conversion_profile = frame->YUV_CONVERSION_PROFILE;
        jobs.emplace_back(std::move(job));
    }

    auto interpolation = m_interpolation == InterpolationFlags::INTER_CUBIC
                             ? ImagePreprocess::InterpolationFlags::INTER_CUBIC
                             : ImagePreprocess::InterpolationFlags::INTER_LINEAR;
    video_pipeline::infer::ResizeOptions options;
    options.dst_width = input_w;
    options.dst_height = input_h;
    options.mode = m_preprocess_mode == PreprocessMode::Stretch
                       ? video_pipeline::infer::ResizeMode::Stretch
                       : video_pipeline::infer::ResizeMode::Letterbox;
    options.interpolation = interpolation;
    options.padding_value = 114;
    options.norm = m_normalize;
    if (!video_pipeline::infer::resize_to_tensor_batch(jobs, *tensor, m_workspace, options)) {
        ErrorL << "YoloInfer NV12 batch preprocessing failed";
    }
}

video_pipeline::graph::BaseData::ptr YoloInfer::commit(const video_pipeline::graph::BaseData::ptr &data) {
    if (m_stopping.load(std::memory_order_relaxed)) {
        return nullptr;
    }

    auto promise = std::make_shared<std::promise<DetectBoxArray>>();
    data->DETECTBOX_FUTURE  = promise->get_future();
    data->DETECTBOX_PROMISE = promise;

    if (m_infer_node->add_data_back(data)) {
        return data;
    }

    data->DETECTBOX_PROMISE = nullptr;
    data->DETECTBOX_FUTURE  = {};
    return nullptr;
}

}  // namespace video_pipeline::infer
