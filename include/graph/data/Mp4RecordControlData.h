//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_MP4RECORDCONTROLDATA_H
#define VIDEOPIPELINE_MP4RECORDCONTROLDATA_H

#include "graph/data/ControlData.h"
#include "graph/record/RecordConfig.h"
namespace video_pipeline::graph {

class Mp4RecordControlData : public ControlData {
public:
    using ptr = std::shared_ptr<Mp4RecordControlData>;

    explicit Mp4RecordControlData(video_pipeline::record::RecordConfig config)
        : ControlData(ControlType::VIDEO_RECORD), m_record_config(config) {}

    ~Mp4RecordControlData() override = default;

    video_pipeline::record::RecordConfig get_record_config() const {
        return m_record_config;
    }

private:
    video_pipeline::record::RecordConfig m_record_config;
};

}  // namespace video_pipeline::graph
#endif  // VIDEOPIPELINE_MP4RECORDCONTROLDATA_H
