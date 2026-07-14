//
// 吞吐基准流水线：NVDEC 解码 -> 推理 -> FPS 计数 sink。
// 不画框(OSD)、不编码，仅测"解码 + 检测"的每路吞吐。
//
#pragma once

#include "graph/runtime/Pipeline.h"
#include "graph/infer/core/Infer.h"

namespace video_pipeline::graph {

class YoloDetectBenchPipeline : public Pipeline {
public:
    typedef std::shared_ptr<YoloDetectBenchPipeline> ptr;

    YoloDetectBenchPipeline(std::string              task_name,
                            std::string              input_url,
                            const video_pipeline::infer::Infer::ptr &trt_instance);

private:
    bool Init() override;

private:
    video_pipeline::infer::Infer::ptr m_yolo_infer;
    std::string       m_input_url;
};

}  // namespace video_pipeline::graph
