//
// Created by lijin on 2023/12/22.
//

#ifndef VIDEOPIPELINE_TRITONYOLODETECTPIPELINE_H
#define VIDEOPIPELINE_TRITONYOLODETECTPIPELINE_H

#include "graph/data/Mp4RecordControlData.h"
#include "graph/runtime/Pipeline.h"
#include "graph/infer/core/Infer.h"


namespace video_pipeline::graph {

class TritonYoloDetectPipeline : public Pipeline {
public:
    typedef std::shared_ptr<TritonYoloDetectPipeline> ptr;

    ~TritonYoloDetectPipeline();
    void Stop() override;

    explicit TritonYoloDetectPipeline(std::string              task_name,
                                std::string              input_url,
                                std::string              output_url,
                                const video_pipeline::infer::Infer::ptr &trt_instance,
                                int                      output_width   = 1920,
                                int                      output_height  = 1080,
                                int                      output_fps     = 25,
                                int                      output_bitrate = 1024 * 1024 * 2);

public:
    void add_record_task(const video_pipeline::graph::Mp4RecordControlData::ptr &record_task);

private:
    bool Init() override;

private:
    video_pipeline::infer::Infer::ptr m_yolo_infer;
    std::string       m_input_url;      // rtsp url or video file path
    std::string       m_output_url;     // rtmp url
    int               m_output_width   = 1920;
    int               m_output_height  = 1080;
    int               m_output_fps     = 25;
    int               m_output_bitrate = 1024 * 1024 * 2;
};

}  // namespace video_pipeline::graph

#endif  // VIDEOPIPELINE_TRITONYOLODETECTPIPELINE_H
