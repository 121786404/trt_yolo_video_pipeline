//
// Created by lijin on 2023/12/21.
//

#include "graph/infer/triton/client/YoloDetectionInfer.h"
#include "graph/runtime/ProcessNode.h"
#include "graph/cuda/core/CudaPrimaryContext.h"
#include "graph/cuda/core/GpuTensorPool.h"
#include "graph/cuda/core/GpuWorkspace.h"
#include "graph/cuda/tools/cuda_tools.h"
#include "graph/data/DetectionBox.h"
#include "graph/data/DetectionResultFuture.h"
#include "graph/infer/preprocess/GpuImageUtils.h"
#include "utils/TimeTicker.h"
#include "utils/logger.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <future>
#include <cstring>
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

YoloDetectionInfer::YoloDetectionInfer(std::string infer_name,
                                       int         device_id,
                                       std::string triton_url,
                                       std::string model_path,
                                       std::string label_path,
                                       YoloType    type,
                                       float       score_threshold,
                                       float       nms_threshold,
                                       int         max_batch_size)
    : InferInstance(std::move(infer_name), std::move(model_path), device_id, max_batch_size),
      m_tensor_allocator(std::make_shared<video_pipeline::graph::GpuTensorPool>(20)) {
    load_class_names(label_path);
    set_confidence_threshold(score_threshold);
    set_nms_threshold(nms_threshold);
    m_type       = type;
    m_triton_url = std::move(triton_url);
}

YoloDetectionInfer::~YoloDetectionInfer() {
    stop();
    auto context_guard = push_cuda_context();
    m_classes_output.reset();
    m_scores_output.reset();
    m_boxes_output.reset();
    m_num_output.reset();
    m_workspace.reset();
    m_tensor_allocator.reset();
    m_triton_client.reset();
}

bool YoloDetectionInfer::init() {
    auto context_guard = push_cuda_context();
    if (!context_guard) {
        return false;
    }
    m_triton_client =
        std::make_shared<video_pipeline::infer::triton::TritonGrpcClient>(m_device_id);
    if (!m_triton_client->init_client(m_triton_url, false)) {
        return false;
    }
    if (!m_triton_client->init_model_infer(m_model_path, video_pipeline::infer::triton::CUDASHM)) {
        return false;
    }

    const auto model = m_triton_client->get_model_infer();
    if (!model) {
        return false;
    }

    auto input_it = model->m_input_shape.find("images");
    if (input_it == model->m_input_shape.end()) {
        if (model->m_input_shape.empty()) {
            ErrorL << "Triton YOLO model has no input";
            return false;
        }
        input_it = model->m_input_shape.begin();
    }
    m_input_name   = input_it->first;
    m_input_shapes = input_it->second;
    if (m_input_shapes.size() != 4) {
        ErrorL << "Triton YOLO expects NCHW input, got dims=" << m_input_shapes.size();
        return false;
    }

    for (const auto &item : model->m_output_shape) {
        const std::string lowered = lower_name(item.first);
        if (m_num_output_name.empty() && (contains(lowered, "num") || contains(lowered, "count"))) {
            m_num_output_name = item.first;
        } else if (m_boxes_output_name.empty() && contains(lowered, "box")) {
            m_boxes_output_name = item.first;
        } else if (m_scores_output_name.empty() &&
                   (contains(lowered, "score") || contains(lowered, "conf"))) {
            m_scores_output_name = item.first;
        } else if (m_classes_output_name.empty() &&
                   (contains(lowered, "class") || contains(lowered, "label"))) {
            m_classes_output_name = item.first;
        }
    }
    if (m_num_output_name.empty() || m_boxes_output_name.empty() || m_scores_output_name.empty() ||
        m_classes_output_name.empty()) {
        ErrorL << "Triton YOLO requires post-NMS outputs: num_dets, det_boxes, det_scores, det_classes";
        return false;
    }

    if (m_type == YoloType::V5 || m_type == YoloType::V3 || m_type == YoloType::V7 ||
        m_type == YoloType::V8) {
        m_normalize  = ImagePreprocess::Norm::alpha_beta(1 / 255.0f, 0.0f, ImagePreprocess::ChannelType::Invert);
    } else if (m_type == YoloType::X) {
        float mean[] = {0.485, 0.456, 0.406};
        float std[]  = {0.229, 0.224, 0.225};
        m_normalize  = ImagePreprocess::Norm::mean_std(mean, std, 1 / 255.0f, ImagePreprocess::ChannelType::Invert);
        m_normalize  = ImagePreprocess::Norm::None();
    } else {
        ErrorL << "not support type";
        return false;
    }
    InfoL << "Triton YoloDetectionInfer input=" << m_input_name
          << " num=" << m_num_output_name
          << " boxes=" << m_boxes_output_name
          << " scores=" << m_scores_output_name
          << " classes=" << m_classes_output_name;
    m_workspace = std::make_shared<video_pipeline::graph::GpuWorkspace>(m_device_id);
    return true;
}

void YoloDetectionInfer::pre_process(video_pipeline::graph::BatchData::ptr &data) {
    int batch_size = data->batch_data.size();
    data->BATCH_INPUT_TENSOR = m_tensor_allocator->query();
    auto &input_tensor = data->BATCH_INPUT_TENSOR->data();
    if (!input_tensor) {
        input_tensor = std::make_shared<video_pipeline::graph::GpuTensor>();
        cudaStream_t stream;
        checkCudaRuntime(cudaStreamCreate(&stream));
        input_tensor->setStream(stream, true);
    }
    m_workspace->setStream(input_tensor->stream());
    input_tensor->reshape(batch_size, m_input_shapes[1], m_input_shapes[2], m_input_shapes[3]);
    // 整个 batch 一次 launch（逐图源参数走 device 数组，天然支持混分辨率）
    image_to_tensor_batch(data, input_tensor);
}

void YoloDetectionInfer::infer_process(video_pipeline::graph::BatchData::ptr &batch_data) {
    TimeTicker();
    if (!m_triton_client->AddInput(m_input_name, batch_data->BATCH_INPUT_TENSOR->data()) ||
        !m_triton_client->infer() || !m_triton_client->GetOutput(m_num_output_name, m_num_output) ||
        !m_triton_client->GetOutput(m_boxes_output_name, m_boxes_output) ||
        !m_triton_client->GetOutput(m_scores_output_name, m_scores_output) ||
        !m_triton_client->GetOutput(m_classes_output_name, m_classes_output)) {
        ErrorL << "Triton YOLO infer/get output failed";
        for (auto &frame : batch_data->batch_data) {
            if (frame && frame->DETECTBOX_PROMISE) {
                video_pipeline::graph::trySetDetectionResult(frame->DETECTBOX_PROMISE, {},
                                            "YoloDetectionInfer::infer_process");
            }
        }
        batch_data->batch_data.clear();
    }
}

void YoloDetectionInfer::post_process(video_pipeline::graph::BatchData::ptr &batch_data) {
    int batch_size = static_cast<int>(batch_data->batch_data.size());
    if (batch_size <= 0) {
        return;
    }

    m_num_output->copyToHost();
    m_boxes_output->copyToHost();
    m_scores_output->copyToHost();
    m_classes_output->copyToHost();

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
        auto &frame = batch_data->batch_data[ib];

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
            affine_project(frame->CUDA_AFFINMATRIX.d2i, x1, y1, &ox1, &oy1);
            affine_project(frame->CUDA_AFFINMATRIX.d2i, x2, y2, &ox2, &oy2);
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
            if (label >= 0 && label < static_cast<int>(m_class_names.size())) {
                box.class_name = m_class_names[label];
            }
            output.emplace_back(std::move(box));
        }
        std::stable_sort(output.begin(), output.end(), detection_order_less);
        video_pipeline::graph::trySetDetectionResult(frame->DETECTBOX_PROMISE, output,
                                    "YoloDetectionInfer::post_process");
    }
    if (batch_data->BATCH_INPUT_TENSOR) {
        batch_data->BATCH_INPUT_TENSOR->release();
    }
}

float YoloDetectionInfer::read_float(const video_pipeline::graph::GpuTensor::ptr &tensor, size_t index) const {
    if (!tensor) {
        return 0.f;
    }
    switch (tensor->dtype()) {
        case video_pipeline::graph::GpuDataType::FP16:
            return video_pipeline::graph::gpuFloat16ToFloat(tensor->hostData<video_pipeline::graph::GpuFloat16>()[index]);
        case video_pipeline::graph::GpuDataType::INT32:
            return static_cast<float>(tensor->hostData<int>()[index]);
        case video_pipeline::graph::GpuDataType::INT8:
            return static_cast<float>(tensor->hostData<int8_t>()[index]);
        case video_pipeline::graph::GpuDataType::UINT8:
            return static_cast<float>(tensor->hostData<uint8_t>()[index]);
        case video_pipeline::graph::GpuDataType::FP32:
        default:
            return tensor->hostData<float>()[index];
    }
}

int YoloDetectionInfer::read_int(const video_pipeline::graph::GpuTensor::ptr &tensor, size_t index) const {
    if (!tensor) {
        return 0;
    }
    switch (tensor->dtype()) {
        case video_pipeline::graph::GpuDataType::INT32:
            return tensor->hostData<int>()[index];
        case video_pipeline::graph::GpuDataType::INT8:
            return static_cast<int>(tensor->hostData<int8_t>()[index]);
        case video_pipeline::graph::GpuDataType::UINT8:
            return static_cast<int>(tensor->hostData<uint8_t>()[index]);
        case video_pipeline::graph::GpuDataType::FP16:
            return static_cast<int>(std::round(video_pipeline::graph::gpuFloat16ToFloat(tensor->hostData<video_pipeline::graph::GpuFloat16>()[index])));
        case video_pipeline::graph::GpuDataType::FP32:
        default:
            return static_cast<int>(std::round(tensor->hostData<float>()[index]));
    }
}

int YoloDetectionInfer::dim_at(const video_pipeline::graph::GpuTensor::ptr &tensor, int index, int fallback) const {
    if (!tensor) {
        return fallback;
    }
    const auto &dims = tensor->shape();
    if (index < 0) {
        index += static_cast<int>(dims.size());
    }
    if (index < 0 || index >= static_cast<int>(dims.size())) {
        return fallback;
    }
    return static_cast<int>(dims[index]);
}

int YoloDetectionInfer::volume_from(const video_pipeline::graph::GpuTensor::ptr &tensor, int start_axis) const {
    if (!tensor) {
        return 1;
    }
    const auto &dims = tensor->shape();
    int out = 1;
    for (int i = start_axis; i < static_cast<int>(dims.size()); ++i) {
        out *= static_cast<int>(std::max<int64_t>(1, dims[i]));
    }
    return out;
}

void YoloDetectionInfer::image_to_tensor(video_pipeline::graph::BaseData::ptr           &data,
                                         std::shared_ptr<video_pipeline::graph::GpuTensor> &tensor,
                                         int                            ibatch) {
    if (!data->GPU_IMAGE || !data->GPU_IMAGE->isNv12()) {
        ErrorL << "Triton YOLO requires an NV12 GPU image";
        return;
    }
    const auto &image = *data->GPU_IMAGE;
    int w = image.width();
    int h = image.height();

    int                     input_w = tensor->dim(3);
    int                     input_h = tensor->dim(2);
    video_pipeline::cuda::AffineMatrix affin_matrix;
    affin_matrix.compute(w, h, input_w, input_h);
    // 存放affin_matrix的tensor
    auto affin_matrix_tensor = std::make_shared<video_pipeline::graph::GpuTensor>();
    affin_matrix_tensor->setStream(tensor->stream());
    affin_matrix_tensor->reshape(sizeof(affin_matrix.d2i) * 2);
    data->CUDA_AFFINMATRIX_TENSOR = affin_matrix_tensor;
    data->CUDA_AFFINMATRIX        = affin_matrix;

    // workspace 只需放仿射矩阵的 host 暂存（融合核免去中间 BGR buffer）
    size_t size_matrix = (sizeof(affin_matrix.d2i) + 31) / 32 * 32;
    auto   workspace   = m_workspace;
    float *matrix_host = (float *)workspace->pinnedData(size_matrix);
    auto   stream      = tensor->stream();

    memcpy(matrix_host, affin_matrix.d2i, sizeof(affin_matrix.d2i));
    checkCudaRuntime(cudaMemcpyAsync(affin_matrix_tensor->deviceData(), matrix_host,
                                     sizeof(affin_matrix.d2i), cudaMemcpyHostToDevice, stream));

    video_pipeline::infer::ResizeOptions options;
    options.output_index = ibatch;
    options.dst_width = input_w;
    options.dst_height = input_h;
    options.mode = video_pipeline::infer::ResizeMode::Letterbox;
    options.interpolation = ImagePreprocess::InterpolationFlags::INTER_LINEAR;
    options.padding_value = 114;
    options.norm = m_normalize;
    if (!video_pipeline::infer::resize_to_tensor(
            image, static_cast<int>(data->YUV_CONVERSION_PROFILE),
            *tensor, m_workspace, options, &affin_matrix)) {
        ErrorL << "Triton YOLO resize preprocessing failed";
    }

    //    tensor->synchronize();
}

void YoloDetectionInfer::image_to_tensor_batch(video_pipeline::graph::BatchData::ptr          &batch_data,
                                               std::shared_ptr<video_pipeline::graph::GpuTensor> &tensor) {
    int N = (int)batch_data->batch_data.size();
    if (N == 0) {
        return;
    }
    int input_w = tensor->dim(3);
    int input_h = tensor->dim(2);

    auto stream = tensor->stream();
    std::vector<video_pipeline::infer::ResizeJob> jobs;
    jobs.reserve(N);
    for (int i = 0; i < N; ++i) {
        auto    &d = batch_data->batch_data[i];
        if (!d->GPU_IMAGE || !d->GPU_IMAGE->isNv12()) {
            ErrorL << "Triton YOLO batch contains a non-NV12 GPU image";
            return;
        }
        const auto &image = *d->GPU_IMAGE;
        int      w = image.width(), h = image.height();

        video_pipeline::cuda::AffineMatrix affin;
        affin.compute(w, h, input_w, input_h);
        video_pipeline::infer::ResizeJob job;
        job.image = d->GPU_IMAGE;
        job.conversion_profile = d->YUV_CONVERSION_PROFILE;
        jobs.emplace_back(std::move(job));

        // 后处理 decode 仍需每图的仿射矩阵(GPU)，逐图各存一份
        auto amt = std::make_shared<video_pipeline::graph::GpuTensor>();
        amt->setStream(stream);
        amt->reshape(sizeof(affin.d2i) * 2);
        memcpy(amt->hostData(), affin.d2i, sizeof(affin.d2i));
        checkCudaRuntime(cudaMemcpyAsync(amt->deviceData(), amt->hostData(), sizeof(affin.d2i),
                                         cudaMemcpyHostToDevice, stream));
        d->CUDA_AFFINMATRIX_TENSOR = amt;
        d->CUDA_AFFINMATRIX        = affin;
    }

    video_pipeline::infer::ResizeOptions options;
    options.dst_width = input_w;
    options.dst_height = input_h;
    options.mode = video_pipeline::infer::ResizeMode::Letterbox;
    options.interpolation = ImagePreprocess::InterpolationFlags::INTER_LINEAR;
    options.padding_value = 114;
    options.norm = m_normalize;
    if (!video_pipeline::infer::resize_to_tensor_batch(jobs, *tensor, m_workspace, options)) {
        ErrorL << "Triton YOLO NV12 batch preprocessing failed";
    }
}

video_pipeline::graph::BaseData::ptr YoloDetectionInfer::commit(const video_pipeline::graph::BaseData::ptr &data) {
    // promise 必须在 add_data_back 之前赋值给 data：worker 一旦 pop 到 data 就会访问
    // DETECTBOX_PROMISE，若入队后再赋值则存在 worker 提前解引用空指针的竞态。
    auto box_array_promise = std::make_shared<std::promise<DetectBoxArray>>();
    data->DETECTBOX_FUTURE  = box_array_promise->get_future();
    data->DETECTBOX_PROMISE = box_array_promise;

    if (m_infer_node->add_data_back(data)) {
        return data;
    }
    // 入队失败：清掉 promise/future，避免调用方在 future 上永久阻塞
    data->DETECTBOX_PROMISE = nullptr;
    data->DETECTBOX_FUTURE  = {};
    ErrorL << "数据添加失败 id: " << data->FRAME_INDEX;
    return nullptr;
}

}  // namespace video_pipeline::infer
