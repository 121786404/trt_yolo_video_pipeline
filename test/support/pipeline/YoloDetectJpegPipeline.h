//
// 检测 + OSD + NVJPEG 抽帧存图 流水线：
//   NVDEC 解码(GPU NV12) -> yolov8 推理 -> cuOSD 画框 -> 每秒一帧 NVJPEG 存 jpg。
// 不含 NVENC 视频编码/推流，故在 Iluvatar Corex 平台同样可用(corex 有 NVDEC+NVJPEG，无 NVENC)。
//
#ifndef VIDEOPIPELINE_YOLODETECTJPEGPIPELINE_H
#define VIDEOPIPELINE_YOLODETECTJPEGPIPELINE_H

#include "graph/runtime/Pipeline.h"
#include "graph/infer/core/Infer.h"

namespace video_pipeline::graph {

class YoloDetectJpegPipeline : public Pipeline {
public:
    typedef std::shared_ptr<YoloDetectJpegPipeline> ptr;

    explicit YoloDetectJpegPipeline(std::string              task_name,
                                    std::string              input_url,
                                    const video_pipeline::infer::Infer::ptr &trt_instance,
                                    std::string              jpeg_out_dir,
                                    double                   jpeg_interval_sec = 1.0,
                                    int                      device_id = 0);

private:
    bool Init() override;

private:
    video_pipeline::infer::Infer::ptr m_yolo_infer;
    std::string       m_input_url;
    std::string       m_jpeg_out_dir;
    double            m_jpeg_interval_sec = 1.0;
    int               m_device_id = 0;
};

}  // namespace video_pipeline::graph

#endif  // VIDEOPIPELINE_YOLODETECTJPEGPIPELINE_H
