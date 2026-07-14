//
// Created by lijin on 2023/12/21.
//

#include "RecordTask.h"
#include <utility>

namespace video_pipeline::record {
RecordTask::RecordTask(RecordConfig config) : m_config(std::move(config)) {
    m_create_time = time(nullptr);
}

RecordTask::~RecordTask() {
    Stop();
}

void RecordTask::Start() {
    if (record_status.load() != RecordStatus::NO_START) {
        return;
    }
    record_status.store(RecordStatus::STARTING);
    m_thread      = std::thread(&RecordTask::worker, this);
}

void RecordTask::worker() {
    while (true) {
        video_pipeline::graph::BaseData::ptr data;
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_cond.wait(lock, [this] {
                return record_status.load() != RecordStatus::STARTING || !m_queue.empty();
            });
            if (record_status.load() != RecordStatus::STARTING) {
                break;
            }
        }
        if (m_queue.try_pop(data)) {
            record_handler(data);
        }
    }
}

void RecordTask::Stop() {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        record_status.store(RecordStatus::COMPLETED);
    }
    m_cond.notify_all();
    if (m_thread.joinable()) {
        m_thread.join();
        std::cout << "RecordTask Stop" << std::endl;
    }
}

void RecordTask::set_record_complete_cb(RecordTask::RecordEvent_CB cb) {
    record_complete_cb = std::move(cb);
}

RecordStatus RecordTask::get_record_status() {
    return record_status.load();
}

void RecordTask::push(video_pipeline::graph::BaseData::ptr data) {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (record_status.load() != RecordStatus::STARTING) {
            return;
        }
        m_queue.push(std::move(data));
    }
    m_cond.notify_one();
}

}  // namespace video_pipeline::record
   // record
