//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_JPEGRECORDTASK_H
#define VIDEOPIPELINE_JPEGRECORDTASK_H

#include "RecordTask.h"
#ifdef ENABLE_NVJPEG
#include "graph/codec/NvJpegEncoder.h"
#endif

namespace video_pipeline::record {

class JpegRecordTask : public RecordTask {
public:
    typedef std::shared_ptr<JpegRecordTask> ptr;

public:
    explicit JpegRecordTask(RecordConfig config);
    ~JpegRecordTask() override;

private:
    void record_handler(video_pipeline::graph::BaseData::ptr data) override;

#ifdef ENABLE_NVJPEG
    video_pipeline::codec::NvJpegEncoder m_jpeg;  // NVJPEG 硬件 jpg 编码
#endif
};

}  // namespace video_pipeline::record

#endif  // VIDEOPIPELINE_JPEGRECORDTASK_H
