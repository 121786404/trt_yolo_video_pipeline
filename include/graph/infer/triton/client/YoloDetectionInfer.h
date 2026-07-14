//
// Created by lijin on 2024/7/25.
//

#ifndef VIDEOPIPELINE_YOLODETECTIONINFER_H
#define VIDEOPIPELINE_YOLODETECTIONINFER_H

#include "graph/infer/triton/client/TritonGrpcClient.h"
#include "graph/data/GpuTensor.h"
#include "graph/data/DetectionBox.h"
#include "graph/data/ImagePreprocess.h"
#include "graph/infer/core/DetectionInfo.h"
#include "graph/infer/core/InferInstance.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace video_pipeline::graph {
class GpuTensorPool;
class GpuWorkspace;
}

namespace video_pipeline::infer {

enum YoloType { V5, X, V3, V7, V8};

class YoloDetectionInfer : public InferInstance, public DetectionInfo {
public:
    typedef std::shared_ptr<YoloDetectionInfer> ptr;

    YoloDetectionInfer(std::string infer_name,
                       int         device_id,
                       std::string triton_url,
                       std::string model_path,
                       std::string label_path,
                       YoloType    type,
                       float       score_threshold = 0.25,
                       float       nms_threshold   = 0.5,
                       int         max_batch_size  = 16);
    ~YoloDetectionInfer() override;

public:
    /**
     * @brief 初始化推理实例
     * @return 是否初始化成功
     */
    bool init();

    video_pipeline::graph::BaseData::ptr commit(const video_pipeline::graph::BaseData::ptr &data) override;

private:
    void pre_process(video_pipeline::graph::BatchData::ptr &data) override;
    void post_process(video_pipeline::graph::BatchData::ptr &batch_data) override;
    void infer_process(video_pipeline::graph::BatchData::ptr &batch_data) override;

private:
    void image_to_tensor(video_pipeline::graph::BaseData::ptr           &data,
                         std::shared_ptr<video_pipeline::graph::GpuTensor> &tensor,
                         int                            ibatch);
    // 批量前处理：整个 batch 一次 launch，逐图源参数(指针/dims/仿射)走 device 数组
    void image_to_tensor_batch(video_pipeline::graph::BatchData::ptr          &batch_data,
                               std::shared_ptr<video_pipeline::graph::GpuTensor> &tensor);
    float read_float(const video_pipeline::graph::GpuTensor::ptr &tensor, size_t index) const;
    int   read_int(const video_pipeline::graph::GpuTensor::ptr &tensor, size_t index) const;
    int   dim_at(const video_pipeline::graph::GpuTensor::ptr &tensor, int index, int fallback = 1) const;
    int   volume_from(const video_pipeline::graph::GpuTensor::ptr &tensor, int start_axis) const;

private:
    video_pipeline::infer::triton::TritonGrpcClient::ptr             m_triton_client;
    std::shared_ptr<video_pipeline::graph::GpuTensorPool> m_tensor_allocator;
    std::vector<int64_t>                             m_input_shapes;
    std::string                                      m_input_name;
    std::string                                      m_num_output_name;
    std::string                                      m_boxes_output_name;
    std::string                                      m_scores_output_name;
    std::string                                      m_classes_output_name;
    video_pipeline::graph::GpuTensor::ptr                                m_num_output;
    video_pipeline::graph::GpuTensor::ptr                                m_boxes_output;
    video_pipeline::graph::GpuTensor::ptr                                m_scores_output;
    video_pipeline::graph::GpuTensor::ptr                                m_classes_output;
    std::shared_ptr<video_pipeline::graph::GpuWorkspace>                 m_workspace;

    YoloType         m_type;
    ImagePreprocess::Norm m_normalize;

    const int MAX_IMAGE_BBOX  = 1024;

    std::string m_triton_url;
};

}  // namespace video_pipeline::infer

#endif  // VIDEOPIPELINE_YOLODETECTIONINFER_H
