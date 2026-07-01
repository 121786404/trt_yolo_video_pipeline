//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_YOLODETECTIONINFER_H
#define VIDEOPIPELINE_YOLODETECTIONINFER_H

#include "cuda_kernels/cuda_tools/AffineMatrix.h"
#include "cuda_kernels/cuda_tools/Tensor.h"
#include "cuda_kernels/cuda_tools/monopoly_allocator.hpp"
#include "cuda_kernels/kernels/postprocess/PostProcess.cuh"
#include "cuda_kernels/kernels/preprocess/PreProcess.cuh"
#include "graph/core/common/DetectionBox.h"
#include "graph/core/common/IDetectionInfo.h"
#include "infer/InferInstance.h"
#include "trt/trt_engine/TRTEngine.h"

namespace infer {

enum YoloType { V5, X, V3, V7, V8, V8Seg };

class YoloDetectionInfer : public InferInstance, public IDetectInfo {
public:
    typedef std::shared_ptr<YoloDetectionInfer> ptr;

    YoloDetectionInfer(std::string infer_name,
                       int         device_id,
                       std::string model_path,
                       std::string label_path,
                       YoloType    type,
                       float       score_threshold = 0.25,
                       float       nms_threshold   = 0.5,
                       int         max_batch_size  = 16);

public:
    /**
     * @brief 初始化推理实例
     * @return 是否初始化成功
     */
    bool init();

    Data::BaseData::ptr commit(const Data::BaseData::ptr &data) override;

private:
    void pre_process(Data::BatchData::ptr &data) override;
    void post_process(Data::BatchData::ptr &data) override;
    void infer_process(Data::BatchData::ptr &data) override;

private:
    void image_to_tensor(Data::BaseData::ptr           &data,
                         std::shared_ptr<CUDA::Tensor> &tensor,
                         int                            ibatch);
    // 批量前处理：整个 batch 一次 launch，逐图源参数(指针/dims/仿射)走 device 数组
    void image_to_tensor_batch(Data::BatchData::ptr          &batch_data,
                               std::shared_ptr<CUDA::Tensor> &tensor);

private:
    TRT::TRTEngine::ptr                              m_trt_engine;
    std::shared_ptr<MonopolyAllocator<CUDA::Tensor>> m_tensor_allocator;  // 输入显存分配器
    std::shared_ptr<CUDA::Tensor>                    m_input_tensor;
    std::shared_ptr<CUDA::Tensor>                    m_output_tensor;
    std::shared_ptr<CUDA::Tensor>                    m_segment_tensor;
    std::shared_ptr<CUDA::Tensor>                    m_segment_tensor_cache;
    std::vector<int>                                 m_input_shapes;
    std::vector<int>                                 m_output_shapes;
    CUDA::CUStream                                   m_stream = nullptr;
    float                                           *m_affine_gpu_base = nullptr;  // 本 batch 矩阵区(workspace)的 device 基址
    YoloType                                         m_type;
    bool                                             m_dynamic     = false;
    bool                                             m_has_segmegt = false;
    // 按名字绑定用：输入/检测输出/proto 输出的 tensor 名（seg 双输出，顺序不固定）
    std::string                                      m_input_name;
    std::string                                      m_det_output_name;
    std::string                                      m_seg_output_name;
    std::vector<int>                                 m_segment_shapes;
    CUDA::Norm                                       m_normalize;

    const int MAX_IMAGE_BBOX  = 1024;
    const int NUM_BOX_ELEMENT = 8;  // left, top, right, bottom, confidence, class, keepflag
};

}  // namespace infer

#endif  // VIDEOPIPELINE_YOLODETECTIONINFER_H
