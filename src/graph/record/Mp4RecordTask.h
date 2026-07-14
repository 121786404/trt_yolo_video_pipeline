//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_MP4RECORDTASK_H
#define VIDEOPIPELINE_MP4RECORDTASK_H

#include "RecordTask.h"
#include "graph/codec/Enmuxer.h"
#include "graph/codec/HardwareEncoder.h"

namespace video_pipeline::record {

class Mp4RecordTask : public RecordTask {
public:
    typedef std::shared_ptr<Mp4RecordTask> ptr;
    std::shared_ptr<video_pipeline::codec::Enmuxer>       m_enmuxer;
#ifdef ENABLE_NVENC
    std::shared_ptr<video_pipeline::codec::HardwareEncoder> m_hardware_encoder;
#endif

private:
    bool    m_encoding_started = false;
    int64_t m_first_pts        = AV_NOPTS_VALUE;

public:
    explicit Mp4RecordTask(RecordConfig config);
    ~Mp4RecordTask() override;

private:
    void record_handler(video_pipeline::graph::BaseData::ptr data) override;
    void finish();

    bool m_finished = false;
};

}  // namespace video_pipeline::record

#endif  // VIDEOPIPELINE_MP4RECORDTASK_H
