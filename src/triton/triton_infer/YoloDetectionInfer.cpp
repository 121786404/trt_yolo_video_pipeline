//
// Created by lijin on 2023/12/21.
//

#include "YoloDetectionInfer.h"
#include "cuda_kernels/cuda_tools/cuda_tools.h"
#include "graph/core/common/DetectionBox.h"
#include "utils/TimeTicker.h"
#include "utils/logger.h"

#include <utility>

namespace infer {

static void affine_project(float *matrix, float x, float y, float *ox, float *oy) {
    *ox = matrix[0] * x + matrix[1] * y + matrix[2];
    *oy = matrix[3] * x + matrix[4] * y + matrix[5];
}

YoloDetectionInfer::YoloDetectionInfer(std::string infer_name,
                                       int         device_id,
                                       std::string triton_url,
                                       std::string model_path,
                                       std::string label_path,
                                       YoloType    type,
                                       float       score_threshold,
                                       float       nms_threshold,
                                       int         max_batch_size)
    : InferInstance(std::move(infer_name), std::move(model_path), device_id, max_batch_size) {
    load_class_names(label_path);
    set_confidence_threshold(score_threshold);
    set_nms_threshold(nms_threshold);
    m_type       = type;
    m_triton_url = std::move(triton_url);
}

bool YoloDetectionInfer::init() {
    m_triton_client = std::make_shared<triton_client::TritonGrpcClient>();
    if (!m_triton_client->init_client(m_triton_url, false)) {
        return false;
    }
    if (!m_triton_client->init_model_infer(m_model_path, triton_client::CUDASHM)) {
        return false;
    }

    m_input_shapes  = m_triton_client->get_model_infer()->m_input_shape["images"];
    m_output_shapes = m_triton_client->get_model_infer()->m_output_shape["output0"];

    if (m_type == YoloType::V5 || m_type == YoloType::V3 || m_type == YoloType::V7) {
        m_normalize  = CUDA::Norm::alpha_beta(1 / 255.0f, 0.0f, CUDA::ChannelType::Invert);
        m_class_nums = m_output_shapes[2] - 5;
    } else if (m_type == YoloType::V8) {
        m_normalize  = CUDA::Norm::alpha_beta(1 / 255.0f, 0.0f, CUDA::ChannelType::Invert);
        m_class_nums = m_output_shapes[2] - 4;
    }  else if (m_type == YoloType::X) {
        float mean[] = {0.485, 0.456, 0.406};
        float std[]  = {0.229, 0.224, 0.225};
        m_normalize  = CUDA::Norm::mean_std(mean, std, 1 / 255.0f, CUDA::ChannelType::Invert);
        m_normalize  = CUDA::Norm::None();
        m_class_nums = m_output_shapes[2] - 5;
    } else {
        ErrorL << "not support type";
        return false;
    }
    return true;
}

void YoloDetectionInfer::pre_process(Data::BatchData::ptr &data) {
//    TimeTicker();
    int batch_size = data->batch_data.size();
    DebugL << "batch_size: " << batch_size;
    data->BATCH_INPUT_TENSOR = m_tensor_allocator->query();
    data->BATCH_OUTPUT_TENSOR = m_tensor_allocator->query();
    auto &input_tensor = data->BATCH_INPUT_TENSOR->data();
    auto &output_tensor = data->BATCH_OUTPUT_TENSOR->data();
    if(!input_tensor){
        input_tensor = std::make_shared<CUDA::Tensor>();
        input_tensor->set_workspace(std::make_shared<CUDA::MixMemory>());
        CUDA::CUStream stream;
        checkCudaRuntime(cudaStreamCreate(&stream));
        input_tensor->set_stream(stream, true);
    }
    if(!output_tensor){
        output_tensor = std::make_shared<CUDA::Tensor>();
    }
    input_tensor->resize(batch_size, m_input_shapes[1], m_input_shapes[2], m_input_shapes[3]);
    output_tensor->resize(batch_size, m_output_shapes[1], m_output_shapes[2]);
    // 整个 batch 一次 launch（逐图源参数走 device 数组，天然支持混分辨率）
    image_to_tensor_batch(data, input_tensor);
}

void YoloDetectionInfer::infer_process(Data::BatchData::ptr &batch_data) {
    TimeTicker();
    m_triton_client->AddInput("images", batch_data->BATCH_INPUT_TENSOR->data());
    m_triton_client->infer();
    m_triton_client->GetOutput("output0", batch_data->BATCH_OUTPUT_TENSOR->data());
}

void YoloDetectionInfer::post_process(Data::BatchData::ptr &batch_data) {
//    TimeTicker();
    int          batch_size = batch_data->batch_data.size();
    CUDA::CUStream stream = batch_data->BATCH_INPUT_TENSOR->data()->get_stream();
    CUDA::Tensor output_array_device(CUDA::DataType::FP32);
    output_array_device.resize(batch_size, 32 + MAX_IMAGE_BBOX * NUM_BOX_ELEMENT).to_gpu();
    for (int ibatch = 0; ibatch < batch_size; ++ibatch) {
        float *image_based_output = batch_data->BATCH_OUTPUT_TENSOR->data()->gpu<float>(ibatch);
        float *output_array_ptr   = output_array_device.gpu<float>(ibatch);
        auto   affine_matrix      = batch_data->batch_data[ibatch]
                                 ->CUDA_AFFINMATRIX_TENSOR
                                 ->gpu<float>();
        checkCudaRuntime(cudaMemsetAsync(output_array_ptr, 0, sizeof(int), stream));
        if (m_type == YoloType::V8 ) {
            CUDA::decode_detect_yolov8_kernel_invoker(image_based_output, m_output_shapes[1],
                                                      m_class_nums, m_output_shapes[2],
                                                      m_confidence_threshold, affine_matrix,
                                                      output_array_ptr, MAX_IMAGE_BBOX, stream);
        } else {
            CUDA::decode_kernel_common_invoker(image_based_output, m_output_shapes[1], m_class_nums,
                                               m_output_shapes[2], m_confidence_threshold,
                                               affine_matrix, output_array_ptr, MAX_IMAGE_BBOX,
                                               stream);
        }
        CUDA::nms_kernel_invoker(output_array_ptr, m_nms_threshold, MAX_IMAGE_BBOX, stream);
    }
    // 同步
    output_array_device.to_cpu();

    for (int ibatch = 0; ibatch < batch_size; ++ibatch) {
        float         *parray = output_array_device.cpu<float>(ibatch);
        int            count  = std::min(MAX_IMAGE_BBOX, (int)*parray);
        DetectBoxArray boxArray;
        for (int i = 0; i < count; ++i) {
            float *pbox     = parray + 1 + i * NUM_BOX_ELEMENT;
            int    label    = pbox[5];
            int    keepflag = pbox[6];
            if (keepflag == 1) {
                // x y w h conf label
                DetectBox box  = {pbox[0], pbox[1], pbox[2], pbox[3], pbox[4], label};
                box.class_name = m_class_names[label];
                boxArray.emplace_back(box);
            }
        }
        batch_data->batch_data[ibatch]->DETECTBOX_PROMISE->set_value(boxArray);
    }
    batch_data->BATCH_INPUT_TENSOR->release();
    batch_data->BATCH_OUTPUT_TENSOR->release();
}

void YoloDetectionInfer::image_to_tensor(Data::BaseData::ptr           &data,
                                         std::shared_ptr<CUDA::Tensor> &tensor,
                                         int                            ibatch) {
    cudaSetDevice(m_device_id);
    // NV12 链路：输入为 GPU 上的 NV12 帧（Y + UV 连续，stride = 宽），与主线一致
    int      w      = data->FRAME_WIDTH;
    int      h      = data->FRAME_HEIGHT;
    uint8_t *y_gpu  = (uint8_t *)data->GPU_NV12->gpu();
    uint8_t *uv_gpu = y_gpu + (size_t)w * h;

    int                     input_w = tensor->size(3);
    int                     input_h = tensor->size(2);
    CUDATools::AffineMatrix affin_matrix;
    affin_matrix.compute(w, h, input_w, input_h);
    // 存放affin_matrix的tensor
    auto affin_matrix_tensor = std::make_shared<CUDA::Tensor>();
    affin_matrix_tensor->resize(sizeof(affin_matrix.d2i) * 2);
    data->CUDA_AFFINMATRIX_TENSOR = affin_matrix_tensor;
    data->CUDA_AFFINMATRIX        = affin_matrix;

    // workspace 只需放仿射矩阵的 host 暂存（融合核免去中间 BGR buffer）
    size_t size_matrix = iLogger::upbound(sizeof(affin_matrix.d2i), 32);
    auto   workspace   = tensor->get_workspace();
    float *matrix_host = (float *)workspace->cpu(size_matrix);
    auto   stream      = tensor->get_stream();

    memcpy(matrix_host, affin_matrix.d2i, sizeof(affin_matrix.d2i));
    checkCudaRuntime(cudaMemcpyAsync(affin_matrix_tensor->gpu(), matrix_host,
                                     sizeof(affin_matrix.d2i), cudaMemcpyHostToDevice, stream));

    // 融合核：NV12(GPU) 一步完成 仿射缩放(letterbox)+YUV→RGB+归一化+CHW → 输入张量，无中间 BGR
    CUDA::warpAffineNV12ToTensorInvoker(y_gpu, uv_gpu, w /*linesize*/, w, h,
                                        tensor->gpu<float>(ibatch), input_w, input_h,
                                        affin_matrix_tensor->gpu<float>(), 114, m_normalize, stream);

    //    tensor->synchronize();
}

void YoloDetectionInfer::image_to_tensor_batch(Data::BatchData::ptr          &batch_data,
                                               std::shared_ptr<CUDA::Tensor> &tensor) {
    cudaSetDevice(m_device_id);
    int N = (int)batch_data->batch_data.size();
    if (N == 0)
        return;
    int input_w = tensor->size(3);
    int input_h = tensor->size(2);

    // 逐图元数据连续布局(device 端): y_ptrs | uv_ptrs | matrices(N*6) | linesizes | src_w | src_h
    size_t off_y   = 0;
    size_t off_uv  = off_y + (size_t)N * sizeof(void *);
    size_t off_mat = off_uv + (size_t)N * sizeof(void *);
    size_t off_ls  = off_mat + (size_t)N * 6 * sizeof(float);
    size_t off_sw  = off_ls + (size_t)N * sizeof(int);
    size_t off_sh  = off_sw + (size_t)N * sizeof(int);
    size_t total   = off_sh + (size_t)N * sizeof(int);

    auto     workspace = tensor->get_workspace();
    uint8_t *hbase     = (uint8_t *)workspace->cpu(total);
    uint8_t *dbase     = (uint8_t *)workspace->gpu(total);
    auto     stream    = tensor->get_stream();

    const uint8_t **h_y   = (const uint8_t **)(hbase + off_y);
    const uint8_t **h_uv  = (const uint8_t **)(hbase + off_uv);
    float          *h_mat = (float *)(hbase + off_mat);
    int            *h_ls  = (int *)(hbase + off_ls);
    int            *h_sw  = (int *)(hbase + off_sw);
    int            *h_sh  = (int *)(hbase + off_sh);

    for (int i = 0; i < N; ++i) {
        auto    &d = batch_data->batch_data[i];
        int      w = d->FRAME_WIDTH, h = d->FRAME_HEIGHT;
        uint8_t *y = (uint8_t *)d->GPU_NV12->gpu();
        h_y[i]     = y;
        h_uv[i]    = y + (size_t)w * h;
        h_ls[i]    = w;
        h_sw[i]    = w;
        h_sh[i]    = h;

        CUDATools::AffineMatrix affin;
        affin.compute(w, h, input_w, input_h);
        memcpy(h_mat + i * 6, affin.d2i, sizeof(affin.d2i));

        // 后处理 decode 仍需每图的仿射矩阵(GPU)，逐图各存一份
        auto amt = std::make_shared<CUDA::Tensor>();
        amt->resize(sizeof(affin.d2i) * 2);
        memcpy(amt->cpu(), affin.d2i, sizeof(affin.d2i));
        checkCudaRuntime(cudaMemcpyAsync(amt->gpu(), amt->cpu(), sizeof(affin.d2i),
                                         cudaMemcpyHostToDevice, stream));
        d->CUDA_AFFINMATRIX_TENSOR = amt;
        d->CUDA_AFFINMATRIX        = affin;
    }

    // 一次性把全部逐图元数据传到 device
    checkCudaRuntime(cudaMemcpyAsync(dbase, hbase, total, cudaMemcpyHostToDevice, stream));

    // 一次 launch 处理整个 batch
    CUDA::warpAffineNV12ToTensorBatchInvoker(
        N, (const uint8_t *const *)(dbase + off_y), (const uint8_t *const *)(dbase + off_uv),
        (const int *)(dbase + off_ls), (const int *)(dbase + off_sw),
        (const int *)(dbase + off_sh), tensor->gpu<float>(), input_w, input_h,
        (const float *)(dbase + off_mat), 114, m_normalize, stream);
}

Data::BaseData::ptr YoloDetectionInfer::commit(const Data::BaseData::ptr &data) {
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

}  // namespace infer