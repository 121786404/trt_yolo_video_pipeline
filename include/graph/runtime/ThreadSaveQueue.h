//
// Created by lijin on 2023/12/18.
//

#ifndef TRT_YOLOV8_THREADSAVEQUEUE_H
#define TRT_YOLOV8_THREADSAVEQUEUE_H

#include "graph/data/BaseData.h"

#include <condition_variable>
#include <list>
#include <memory>
#include <mutex>
#include <vector>

namespace video_pipeline::graph {

enum BufferOverStrategy {
    DROP_EARLY,
    DROP_LATE,
    CLEAR,
    BLOCK
};

class ThreadSaveQueue {
public:
    using ptr = std::shared_ptr<ThreadSaveQueue>;

    bool Push(const video_pipeline::graph::BaseData::ptr &data, bool *flushing = nullptr);
    bool Pop(video_pipeline::graph::BaseData::ptr &data);
    bool PopList(std::vector<video_pipeline::graph::BaseData::ptr> &data_list, int max_num);
    void push_front(const video_pipeline::graph::BaseData::ptr &data);
    void set_max_size(int size);
    int  size();
    void clear();
    void set_flushing(bool flushing);
    void setCond(std::shared_ptr<std::condition_variable> &cond);
    void set_buffer_strategy(BufferOverStrategy strategy);

private:
    std::mutex                               m_mutex;
    std::shared_ptr<std::condition_variable> m_work_cond;
    std::condition_variable                  m_self_cond;
    std::list<video_pipeline::graph::BaseData::ptr>           m_list;
    int                                      max_number       = 50;
    BufferOverStrategy                       m_buffer_strategy = BufferOverStrategy::BLOCK;
    bool                                     m_flushing       = false;
};

}  // namespace video_pipeline::graph

#endif  // TRT_YOLOV8_THREADSAVEQUEUE_H
