//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_RECORDTASK_H
#define VIDEOPIPELINE_RECORDTASK_H

#include "graph/data/BaseData.h"
#include "graph/record/RecordConfig.h"
#include "utils/ThreadsafeQueue.h"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace video_pipeline::record {

// 视频录制任务，任务启动会创建一个线程，线程中不断从队列中取数据，然后写入文件
class RecordTask : public std::enable_shared_from_this<RecordTask> {
public:
    typedef std::shared_ptr<RecordTask>                         ptr;
    typedef std::function<void(std::string, int, RecordConfig)> RecordEvent_CB;

protected:
    RecordConfig   m_config;                                // 录制配置
    std::atomic<RecordStatus> record_status{RecordStatus::NO_START};  // 录制状态
    RecordEvent_CB record_complete_cb;                      // 录制结束回调
    int64_t        m_create_time;                           // 任务创建时间

    std::thread                                 m_thread;   // 工作线程
    video_pipeline::utils::ThreadsafeQueue<video_pipeline::graph::BaseData::ptr> m_queue;    // 数据队列
    std::mutex                                  m_mutex;    // 互斥锁
    std::condition_variable                     m_cond;     // 条件变量
protected:
    virtual void worker();

    virtual void record_handler(video_pipeline::graph::BaseData::ptr data) = 0;

public:
    RecordTask() = delete;

    explicit RecordTask(RecordConfig config);

    virtual ~RecordTask();

    void Start();

    void Stop();

    void set_record_complete_cb(RecordEvent_CB cb);

    RecordStatus get_record_status();

    void push(video_pipeline::graph::BaseData::ptr data);
};

}  // namespace video_pipeline::record

#endif  // VIDEOPIPELINE_RECORDTASK_H
