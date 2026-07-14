//
// Created by lijin on 2023/12/19.
//

#ifndef VIDEOPIPELINE_INFER_H
#define VIDEOPIPELINE_INFER_H

#include "graph/data/BaseData.h"

#include <memory>
#include <vector>

namespace video_pipeline::infer {

class Infer {
public:
    using ptr = std::shared_ptr<Infer>;

    virtual ~Infer() = default;

public:
    virtual video_pipeline::graph::BaseData::ptr commit(const video_pipeline::graph::BaseData::ptr &data) = 0;

    // 停止接收新帧：唤醒所有卡在 Push(BLOCK) 的线程，阻止后续 commit() 入队。
    // 在 pipeline 析构时调用，防止 trt_node worker 因推理队列满而永久阻塞。
    virtual void stop_accepting() {}

    // 完全停止：先 stop_accepting()，再停止推理线程并等待退出。
    // video_pipeline::graph::Wait() 调用，确保推理线程在析构前已退出，否则 ~InferInstance() 会挂死。
    virtual void stop() { stop_accepting(); }

    std::vector<video_pipeline::graph::BaseData::ptr> commits(const std::vector<video_pipeline::graph::BaseData::ptr> &batch_data) {
        std::vector<video_pipeline::graph::BaseData::ptr> results;
        results.reserve(batch_data.size());
        for (auto &data : batch_data) {
            results.push_back(commit(data));
        }
        return results;
    }
};

}  // namespace video_pipeline::infer

#endif  // VIDEOPIPELINE_INFER_H
