//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_MP4RECORDTASK_H
#define VIDEOPIPELINE_MP4RECORDTASK_H

#include "RecordTask.h"
#include "ffmpeg/core/Enmuxer.h"
#ifdef ENABLE_NVENC
#if defined(__ILUVATAR__)
#include "ffmpeg/core/IxEncoder.h"
#else
#include "ffmpeg/core/NvEncoder.h"
#endif
#endif

namespace record {

class Mp4RecordTask : public RecordTask {
public:
    typedef std::shared_ptr<Mp4RecordTask> ptr;
    std::shared_ptr<FFmpeg::Enmuxer>       m_enmuxer;
#ifdef ENABLE_NVENC
#if defined(__ILUVATAR__)
    std::shared_ptr<FFmpeg::IxEncoder> m_nvenc;
#else
    std::shared_ptr<FFmpeg::NvEncoder> m_nvenc;
#endif
#endif

private:
    bool m_encoding_started = false;  // 首帧时重置 m_create_time，避免解码器热启动延迟导致立即超时

public:
    explicit Mp4RecordTask(RecordConfig config);

private:
    void record_handler(Data::BaseData::ptr data) override;
};

}  // namespace record

#endif  // VIDEOPIPELINE_MP4RECORDTASK_H
