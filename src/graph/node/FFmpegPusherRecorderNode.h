//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_STREAMPUSHERANDRECORDER_H
#define VIDEOPIPELINE_STREAMPUSHERANDRECORDER_H

#include "graph/node/FFmpegOutputNode.h"
#include <list>
#include <memory>
#include <string>

namespace video_pipeline::record {
class RecordTask;
}

namespace video_pipeline::graph {

/**
 * @brief 推流和视频录制封装在一起，录制mp4的数据复用推流的数据，节约性能
 *        缺点是录制视频的尺寸和推流的尺寸必须一致
 */
class FFmpegPusherRecorderNode : public FFmpegOutputNode {
public:
    typedef std::shared_ptr<FFmpegPusherRecorderNode> ptr;

    explicit FFmpegPusherRecorderNode(std::string name,
                                      std::string open_source,
                                      int         from_width,
                                      int         from_height,
                                      int         from_format,
                                      int         to_width,
                                      int         to_height,
                                      int         to_format,
                                      int         fps     = 25,
                                      int         bitrate = 1024 * 1024 * 2);

    ~FFmpegPusherRecorderNode();

private:
    std::list<std::shared_ptr<video_pipeline::record::RecordTask>> m_record_task_list;

private:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override;
};

}  // namespace video_pipeline::graph

#endif  // VIDEOPIPELINE_STREAMPUSHERANDRECORDER_H
