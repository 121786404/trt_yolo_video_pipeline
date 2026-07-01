//
// Created by lijin on 2023/12/22.
//

#ifndef VIDEOPIPELINE_YOLODETECTPIPELINE_H
#define VIDEOPIPELINE_YOLODETECTPIPELINE_H

#include "ffmpeg/core/Encoder.h"
#include "ffmpeg/record/Mp4RecordControlData.h"
#include "graph/pipeline/Pipeline.h"
#include "infer/Infer.h"


namespace pipeline {

class YoloDetectPipeline : public Pipeline {
public:
    typedef std::shared_ptr<YoloDetectPipeline> ptr;

    explicit YoloDetectPipeline(std::string              task_name,
                                std::string              input_url,
                                std::string              output_url,
                                const infer::Infer::ptr &trt_instance,
                                int                      output_width   = 1920,
                                int                      output_height  = 1080,
                                int                      output_fps     = 25,
                                int                      output_bitrate = 1024 * 1024 * 2);
    ~YoloDetectPipeline();
    void Stop() override;

public:
    void add_record_task(const Data::Mp4RecordControlData::ptr &record_task);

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
    infer::Infer::ptr m_trt_instance;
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

}  // namespace pipeline

#endif  // VIDEOPIPELINE_YOLODETECTPIPELINE_H
