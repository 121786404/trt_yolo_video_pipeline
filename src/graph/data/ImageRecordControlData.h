//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_IMAGERECORDCONTROLDATA_H
#define VIDEOPIPELINE_IMAGERECORDCONTROLDATA_H

#include "graph/record/RecordConfig.h"
#include "graph/data/ControlData.h"

namespace video_pipeline::graph {

class ImageRecordControlData : public ControlData {
public:
    using ptr = std::shared_ptr<ImageRecordControlData>;

    explicit ImageRecordControlData(video_pipeline::record::RecordConfig config)
        : ControlData(ControlType::IMAGE_RECORD), m_record_config(config) {}

    ~ImageRecordControlData() override = default;

    video_pipeline::record::RecordConfig get_record_config() const {
        return m_record_config;
    }

private:
    video_pipeline::record::RecordConfig m_record_config;
};

}  // namespace video_pipeline::graph

#endif  // VIDEOPIPELINE_IMAGERECORDCONTROLDATA_H
