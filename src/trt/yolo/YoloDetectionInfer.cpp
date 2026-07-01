//
// Created by lijin on 2023/12/21.
//

#include "YoloDetectionInfer.h"
#include "cuda_kernels/cuda_tools/cuda_tools.h"
#include "graph/core/common/DetectionBox.h"
#include "utils/logger.h"

#include <utility>

namespace infer {

static void affine_project(float *matrix, float x, float y, float *ox, float *oy) {
    *ox = matrix[0] * x + matrix[1] * y + matrix[2];
    *oy = matrix[3] * x + matrix[4] * y + matrix[5];
}

YoloDetectionInfer::YoloDetectionInfer(std::string infer_name,
                                       int         device_id,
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
    m_type = type;
}

bool YoloDetectionInfer::init() {
    m_trt_engine = TRT::TRTEngine::CreateShared(m_model_path, m_device_id);
    if (!m_trt_engine) {
        return false;
    }
    m_trt_engine->print();
    m_dynamic       = m_trt_engine->has_dynamic_dim();
    m_input_shapes  = m_trt_engine->static_dims(0);
    m_output_shapes = m_trt_engine->static_dims(1);
    m_output_tensor = std::make_shared<CUDA::Tensor>();
    //    m_affin_matrix_tensor = std::make_shared<CUDA::Tensor>();
    m_input_tensor   = std::make_shared<CUDA::Tensor>();
    m_segment_tensor = std::make_shared<CUDA::Tensor>();
    m_input_tensor->set_workspace(std::make_shared<CUDA::MixMemory>());

    // 每个实例一条【独立的非默认 CUDA stream】，让 pre/infer/post 全程跑在它上面。
    // 否则全部实例都用默认流 stream0 → 串行(TRT 也会警告 "Using default stream")，
    // 多实例加了也并行不起来。tensor 与 forward 必须同一条 stream 才不会 race。
    cudaSetDevice(m_device_id);
    checkCudaRuntime(cudaStreamCreate(&m_stream));
    m_input_tensor->set_stream(m_stream);
    m_output_tensor->set_stream(m_stream);
    m_segment_tensor->set_stream(m_stream);
    m_has_segmegt = m_type == YoloType::V8Seg;
    if (m_has_segmegt) {
        // 两个输出按【维度数】判定角色：proto(分割原型)是 4 维 [N,32,h,w]，检测输出是 3 维
        // [N,anchors,attrs]。同时记录各自的 tensor 名字，推理时按名字绑定，与输出顺序无关
        // （不同导出工具 det/proto 的绑定顺序可能相反）。
        m_input_name   = m_trt_engine->binding_name(0);
        std::string n1 = m_trt_engine->binding_name(1);
        std::string n2 = m_trt_engine->binding_name(2);
        auto        d1 = m_trt_engine->static_dims(1);
        auto        d2 = m_trt_engine->static_dims(2);
        if (d1.size() == 4) {  // binding1=proto, binding2=det
            m_segment_shapes  = d1;
            m_seg_output_name = n1;
            m_output_shapes   = d2;
            m_det_output_name = n2;
        } else {  // binding1=det, binding2=proto
            m_output_shapes   = d1;
            m_det_output_name = n1;
            m_segment_shapes  = d2;
            m_seg_output_name = n2;
        }
    }
    if (m_type == YoloType::V5 || m_type == YoloType::V3 || m_type == YoloType::V7) {
        m_normalize  = CUDA::Norm::alpha_beta(1 / 255.0f, 0.0f, CUDA::ChannelType::Invert);
        m_class_nums = m_output_shapes[2] - 5;
    } else if (m_type == YoloType::V8) {
        m_normalize  = CUDA::Norm::alpha_beta(1 / 255.0f, 0.0f, CUDA::ChannelType::Invert);
        m_class_nums = m_output_shapes[2] - 4;
    } else if (m_type == YoloType::V8Seg) {
        m_normalize  = CUDA::Norm::alpha_beta(1 / 255.0f, 0.0f, CUDA::ChannelType::Invert);
        m_class_nums = m_output_shapes[2] - 4 - m_segment_shapes[1];
    } else if (m_type == YoloType::X) {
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
    int batch_size = data->batch_data.size();
    DebugL << "batch_size: " << batch_size;
    // 静态引擎：输入/输出 tensor 固定到引擎 batch(如 32)，只填前 batch_size 张(其余 padding，
    // 后处理只取前 batch_size 个)，满足静态 shape + CUDA Graph 的固定地址/尺寸要求。
    // 动态引擎：按实际 batch_size 分配(行为不变)。
    int alloc_batch = m_dynamic ? batch_size : m_output_shapes[0];
    m_input_tensor->resize(alloc_batch, m_input_shapes[1], m_input_shapes[2], m_input_shapes[3]);
    m_output_tensor->resize(alloc_batch, m_output_shapes[1], m_output_shapes[2]);
    // 整个 batch 一次 launch（逐图源参数走 device 数组，天然支持混分辨率）；只处理前 batch_size 张
    image_to_tensor_batch(data, m_input_tensor);
}

void YoloDetectionInfer::infer_process(Data::BatchData::ptr &data) {
    int infer_batch_size = data->batch_data.size();
    int model_batch_size = m_output_shapes[0];
    if (infer_batch_size !=
        model_batch_size) {  // 当模型单次推理batch_size不等于infer_batch时，需要重新设置模型的batch_size
        if (m_dynamic) {
            if (!m_trt_engine->set_run_dims(0, m_input_tensor->dims())) {
                ErrorL << "设置推理batch失败！";
                data->batch_data.clear();
                return;
            }
        } else {
            if (infer_batch_size > model_batch_size) {
                ErrorL << "静态模型的单次推理batch大小不能超过模型配置本身！";
                data->batch_data.clear();
                return;
            }
        }
    }
    bool ok;
    if (m_has_segmegt) {
        // 静态引擎固定到引擎 batch(proto 输出地址固定，满足 CUDA Graph)；动态按实际 batch。
        int seg_alloc = m_dynamic ? infer_batch_size : m_output_shapes[0];
        m_segment_tensor->resize(seg_alloc, m_segment_shapes[1], m_segment_shapes[2],
                                 m_segment_shapes[3]);
        m_segment_tensor->to_gpu();
        // 按名字绑定：det/proto 各自绑到自己的输出名，不依赖引擎 IO 顺序
        ok = m_trt_engine->forward({{m_input_name, m_input_tensor->gpu()},
                                    {m_det_output_name, m_output_tensor->gpu()},
                                    {m_seg_output_name, m_segment_tensor->gpu()}},
                                   m_stream, nullptr);
    } else {
        std::vector<void *> bindings = {m_input_tensor->gpu(), m_output_tensor->gpu()};
        ok                           = m_trt_engine->forward(bindings, m_stream, nullptr);
    }
    if (!ok) {
        std::cout << "forward failed" << std::endl;
        data->batch_data.clear();
        return;
    }
}

void YoloDetectionInfer::post_process(Data::BatchData::ptr &data) {
    int          batch_size = data->batch_data.size();
    CUDA::Tensor output_array_device(CUDA::DataType::FP32);
    output_array_device.set_stream(m_stream);  // 与 decode/nms 核同一条 stream，避免 D2H 跨流 race
    output_array_device.resize(batch_size, 32 + MAX_IMAGE_BBOX * NUM_BOX_ELEMENT).to_gpu();

    // 批量后处理：blockIdx.z=图索引，decode/nms 各一次 launch 覆盖整 batch（替代逐图循环）。
    // 先一次性清零整个输出数组（含每图计数器），替代逐图 cudaMemsetAsync。
    checkCudaRuntime(
        cudaMemsetAsync(output_array_device.gpu<float>(), 0, output_array_device.bytes(), m_stream));
    if (m_type == YoloType::V8 || m_type == YoloType::V8Seg) {
        CUDA::decode_detect_yolov8_batch_invoker(
            m_output_tensor->gpu<float>(), batch_size, m_output_shapes[1], m_class_nums,
            m_output_shapes[2], m_confidence_threshold, m_affine_gpu_base,
            output_array_device.gpu<float>(), MAX_IMAGE_BBOX, m_stream);
        CUDA::nms_batch_invoker(output_array_device.gpu<float>(), batch_size, m_nms_threshold,
                                MAX_IMAGE_BBOX, m_stream);
    } else {
        for (int ibatch = 0; ibatch < batch_size; ++ibatch) {
            float *image_based_output = m_output_tensor->gpu<float>(ibatch);
            float *output_array_ptr   = output_array_device.gpu<float>(ibatch);
            float *affine_matrix      = m_affine_gpu_base + (size_t)ibatch * 6;
            CUDA::decode_kernel_common_invoker(image_based_output, m_output_shapes[1], m_class_nums,
                                               m_output_shapes[2], m_confidence_threshold,
                                               affine_matrix, output_array_ptr, MAX_IMAGE_BBOX,
                                               m_stream);
            CUDA::nms_kernel_invoker(output_array_ptr, m_nms_threshold, MAX_IMAGE_BBOX, m_stream);
        }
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
                // decode kernel 只做 affine 反投影、不裁边：框可能越界(模型 overshoot)。
                // FRAME_HEIGHT 已是解码器裁好的真实显示高(如 1080)，按帧尺寸夹回 [0,W]/[0,H]，
                // 避免对外(KeyframePost/OSD)出现超出画面的框。seg 的 mask 投影也用夹后的 pbox。
                float W = (float)data->batch_data[ibatch]->FRAME_WIDTH;
                float H = (float)data->batch_data[ibatch]->FRAME_HEIGHT;
                pbox[0] = std::min(std::max(pbox[0], 0.f), W);
                pbox[1] = std::min(std::max(pbox[1], 0.f), H);
                pbox[2] = std::min(std::max(pbox[2], 0.f), W);
                pbox[3] = std::min(std::max(pbox[3], 0.f), H);
                // x y w h conf label
                DetectBox box  = {pbox[0], pbox[1], pbox[2], pbox[3], pbox[4], label};
                box.class_name = m_class_names[label];

                if (m_has_segmegt) {
                    int row_index = pbox[7];

                    // 获取选中框对于的最后32个mask权重
                    float *mask_weights =
                        m_output_tensor->gpu<float>(ibatch, row_index) + m_class_nums + 4;

                    float *mask_weights2 =
                        m_output_tensor->gpu<float>() +
                        (ibatch * m_output_shapes[1] + row_index) * m_output_shapes[2] +
                        m_class_nums + 4;

                    if (mask_weights != mask_weights2) {
                        std::cout << "mask_weights != mask_weights2" << std::endl;
                    }

                    // 此时的pbox是相对原图的坐标，而mask是相对与模型160x160的坐标，需要转换
                    float left, top, right, bottom;
                    auto  affin_matrix = data->batch_data[ibatch]->CUDA_AFFINMATRIX;
                    affine_project(affin_matrix.i2d, pbox[0], pbox[1], &left, &top);
                    affine_project(affin_matrix.i2d, pbox[2], pbox[3], &right, &bottom);

                    float scale_to_predict_x = m_segment_shapes[3] / (float)m_input_shapes[3];
                    float scale_to_predict_y = m_segment_shapes[2] / (float)m_input_shapes[2];

                    // 此时box_width和box_height是相对于640 × 640的
                    float box_width  = right - left;
                    float box_height = bottom - top;

                    // 此时的mask_out是当前框相对于160×160的mask宽高
                    int mask_out_width  = box_width * scale_to_predict_x + 0.5f;
                    int mask_out_height = box_height * scale_to_predict_y + 0.5f;

                    if (mask_out_width > 0 && mask_out_height > 0) {
                        if (!m_segment_tensor_cache) {
                            // 第一次进入初始化缓存
                            // box_mask的内存申请
                            m_segment_tensor_cache =
                                std::make_shared<CUDA::Tensor>(CUDA::DataType::UINT8);
                        }
                        int bytes_of_mask_out = mask_out_width * mask_out_height;
                        // cpu的申请内存（普通 buffer，去 OpenCV）
                        box.mask.resize(bytes_of_mask_out);
                        box.mask_width  = mask_out_width;
                        box.mask_height = mask_out_height;
                        m_segment_tensor_cache->resize(bytes_of_mask_out);
                        m_segment_tensor_cache->to_gpu();

                        // 解码mask
                        CUDA::decode_single_mask(
                            left * scale_to_predict_x, top * scale_to_predict_y,
                            mask_weights,                                  // 1x32
                            m_segment_tensor->gpu<float>(ibatch),          // 32x160x160
                            m_segment_shapes[3],                           // 160
                            m_segment_shapes[2],                           // 160
                            m_segment_tensor_cache->gpu<unsigned char>(),  // 实际目标的掩码大小
                            m_segment_shapes[1], mask_out_width, mask_out_height, m_stream);

                        // 将mask拷贝到cpu
                        checkCudaKernel(cudaMemcpyAsync(
                            box.mask.data(), m_segment_tensor_cache->gpu<unsigned char>(),
                            m_segment_tensor_cache->bytes(), cudaMemcpyDeviceToHost, m_stream));
                        // 同步
                        checkCudaRuntime(cudaStreamSynchronize(m_stream));
                    }
                }

                boxArray.emplace_back(box);
            }
        }
        data->batch_data[ibatch]->DETECTBOX_PROMISE->set_value(boxArray);
    }
}

void YoloDetectionInfer::image_to_tensor(Data::BaseData::ptr           &data,
                                         std::shared_ptr<CUDA::Tensor> &tensor,
                                         int                            ibatch) {
    cudaSetDevice(m_device_id);
    // NV12 链路：输入为 GPU 上的 NV12 帧（Y + UV 连续，stride = 宽）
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

        // 后处理 decode 需要每图的仿射矩阵(GPU)。矩阵已随元数据连续布局在 workspace
        // (dbase+off_mat)里、下面一次性上传，无需再为每图单独 new Tensor + cudaMalloc/
        // cudaMallocHost(那是每帧 N 次的分配 churn，会做设备级同步把多实例串死)。
        // 这里只存 host 仿射结构(seg mask 投影要用，值类型不分配)。
        d->CUDA_AFFINMATRIX = affin;
    }

    // 一次性把全部逐图元数据传到 device
    checkCudaRuntime(cudaMemcpyAsync(dbase, hbase, total, cudaMemcpyHostToDevice, stream));
    // 记录本 batch 矩阵区在 device 的基址，供 post_process 按 ibatch*6 取每图仿射。
    // pre→infer→post 同实例顺序执行，workspace 在本 batch 的 post 期间不会被下个 batch 覆盖。
    m_affine_gpu_base = (float *)(dbase + off_mat);

    // 一次 launch 处理整个 batch
    CUDA::warpAffineNV12ToTensorBatchInvoker(
        N, (const uint8_t *const *)(dbase + off_y), (const uint8_t *const *)(dbase + off_uv),
        (const int *)(dbase + off_ls), (const int *)(dbase + off_sw),
        (const int *)(dbase + off_sh), tensor->gpu<float>(), input_w, input_h,
        (const float *)(dbase + off_mat), 114, m_normalize, stream);
}

Data::BaseData::ptr YoloDetectionInfer::commit(const Data::BaseData::ptr &data) {
    // stop_accepting() 被调用后直接丢帧，让 trt_node worker 不再阻塞在 Push(BLOCK)
    if (m_stopping.load(std::memory_order_relaxed)) return nullptr;
    bool res = m_infer_node->add_data_back(data);
    if (res) {
        std::shared_ptr<std::promise<DetectBoxArray>> box_array_promise =
            std::make_shared<std::promise<DetectBoxArray>>();
        std::shared_future<DetectBoxArray> box_array_future = box_array_promise->get_future();
        data->DETECTBOX_FUTURE                              = box_array_future;
        data->DETECTBOX_PROMISE                             = box_array_promise;
        return data;
    }
    return nullptr;
}

}  // namespace infer