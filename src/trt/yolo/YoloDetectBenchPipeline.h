//
// 吞吐基准流水线：NVDEC 解码 -> 推理 -> FPS 计数 sink。
// 不画框(OSD)、不编码，仅测"解码 + 检测"的每路吞吐。
//
#pragma once

#include "graph/pipeline/Pipeline.h"
#include "infer/Infer.h"

namespace pipeline {

class YoloDetectBenchPipeline : public Pipeline {
public:
    typedef std::shared_ptr<YoloDetectBenchPipeline> ptr;

    YoloDetectBenchPipeline(std::string              task_name,
                            std::string              input_url,
                            const infer::Infer::ptr &trt_instance);

private:
    bool Init() override;

private:
    infer::Infer::ptr m_trt_instance;
    std::string       m_input_url;
};

}  // namespace pipeline
