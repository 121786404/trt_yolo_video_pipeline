//
// Created by lijin on 2023/12/22.
//

#ifndef VIDEOPIPELINE_YOLODETECTPIPELINE_H
#define VIDEOPIPELINE_YOLODETECTPIPELINE_H

#include "graph/runtime/Pipeline.h"
#include "graph/infer/core/Infer.h"

#include <libavcodec/avcodec.h>

#include <memory>
#include <string>

namespace video_pipeline::graph {
class Mp4RecordControlData;
}

namespace video_pipeline::graph {

class YoloDetectPipeline : public Pipeline {
public:
    typedef std::shared_ptr<YoloDetectPipeline> ptr;

    explicit YoloDetectPipeline(std::string              task_name,
                                std::string              input_url,
                                std::string              output_url,
                                const video_pipeline::infer::Infer::ptr &trt_instance,
                                int                      output_width   = 1920,
                                int                      output_height  = 1080,
                                int                      output_fps     = 25,
                                int                      output_bitrate = 1024 * 1024 * 2);
    ~YoloDetectPipeline();
    void Stop() override;

public:
    void add_record_task(const std::shared_ptr<video_pipeline::graph::Mp4RecordControlData> &record_task);

    // 源视频分辨率(Init/Start 后才有效，从解封装读到的真实宽高)。录制等需要源尺寸的场景用它，
    // 不必手写死。
    void get_source_resolution(int &width, int &height) const {
        width  = m_src_width;
        height = m_src_height;
    }
    void SetOutputCodecId(AVCodecID codec_id) { m_output_codec_id = codec_id; }

private:
    bool Init() override;

private:
    video_pipeline::infer::Infer::ptr m_yolo_infer;
    std::string       m_input_url;      // rtsp url or video file path
    std::string       m_output_url;     // rtmp url
    int               m_src_width      = 0;  // 源视频宽(从解封装读)
    int               m_src_height     = 0;  // 源视频高
    int               m_output_width   = 1920;
    int               m_output_height  = 1080;
    int               m_output_fps      = 25;
    int               m_output_bitrate  = 1024 * 1024 * 2;
    AVCodecID         m_output_codec_id = AV_CODEC_ID_H264;
};

}  // namespace video_pipeline::graph

#endif  // VIDEOPIPELINE_YOLODETECTPIPELINE_H
