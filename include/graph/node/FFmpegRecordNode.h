//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_RECORDNODE_H
#define VIDEOPIPELINE_RECORDNODE_H

#include "graph/runtime/ProcessNode.h"

#include <list>
#include <memory>
#include <string>

namespace video_pipeline::record {
class RecordTask;
}

namespace video_pipeline::graph {

class FFmpegRecordNode : public video_pipeline::graph::Node {
public:
    typedef std::shared_ptr<FFmpegRecordNode> ptr;
    explicit FFmpegRecordNode(const std::string &name);
    ~FFmpegRecordNode() override;


protected:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override;

    std::list<std::shared_ptr<video_pipeline::record::RecordTask>> m_record_task_list;
};

}  // namespace video_pipeline::graph

#endif  // VIDEOPIPELINE_RECORDNODE_H
