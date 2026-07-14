#include "graph/runtime/ThreadSaveQueue.h"

#include "utils/logger.h"

#include <stdexcept>

namespace video_pipeline::graph {

bool ThreadSaveQueue::Push(const video_pipeline::graph::BaseData::ptr &data, bool *flushing) {
    if (flushing) {
        *flushing = false;
    }
    std::unique_lock<std::mutex> lock(m_mutex);
    if (m_flushing) {
        if (flushing) {
            *flushing = true;
        }
        return false;
    }
    if (m_list.size() >= max_number) {
        switch (m_buffer_strategy) {
            case BufferOverStrategy::DROP_EARLY: {
                if (m_list.front()->get_data_type() == video_pipeline::graph::DataType::FRAME) {
                    m_list.pop_front();
                    m_list.push_back(data);
                    lock.unlock();
                    m_work_cond->notify_one();
                    return true;
                }
                break;
            }
            case BufferOverStrategy::DROP_LATE: {
                if (m_list.front()->get_data_type() == video_pipeline::graph::DataType::FRAME) {
                    lock.unlock();
                    m_work_cond->notify_one();
                    return false;
                }
                ErrorL << "缓冲队列满，丢弃最新的帧";
                break;
            }
            case BufferOverStrategy::CLEAR: {
                m_list.clear();
                DebugL << "清空缓冲队列，丢弃所有数据，重新添加数据";
                lock.unlock();
                m_work_cond->notify_one();
                return false;
            }
            case BufferOverStrategy::BLOCK: {
                m_self_cond.wait(lock, [this] {
                    return m_flushing || m_list.size() < max_number;
                });
                if (m_flushing) {
                    if (flushing) {
                        *flushing = true;
                    }
                    return false;
                }
                m_list.push_back(data);
                lock.unlock();
                m_work_cond->notify_one();
                return true;
            }
            default:
                throw std::runtime_error("unknown buffer over strategy");
        }
    } else {
        m_list.push_back(data);
        lock.unlock();
        m_work_cond->notify_one();
        return true;
    }
    return false;
}

bool ThreadSaveQueue::Pop(video_pipeline::graph::BaseData::ptr &data) {
    std::unique_lock<std::mutex> lock(m_mutex);
    if (m_flushing || m_list.empty()) {
        return false;
    }
    data = m_list.front();
    m_list.pop_front();
    lock.unlock();
    if (m_buffer_strategy == BufferOverStrategy::BLOCK) {
        m_self_cond.notify_one();
    }
    return true;
}

bool ThreadSaveQueue::PopList(std::vector<video_pipeline::graph::BaseData::ptr> &data_list, int max_num) {
    std::unique_lock<std::mutex> lock(m_mutex);
    if (m_flushing || m_list.empty()) {
        return false;
    }
    for (int i = 0; i < max_num; ++i) {
        if (m_list.empty()) {
            break;
        }
        data_list.push_back(m_list.front());
        m_list.pop_front();
    }
    lock.unlock();
    if (m_buffer_strategy == BufferOverStrategy::BLOCK) {
        m_self_cond.notify_one();
    }
    return true;
}

void ThreadSaveQueue::push_front(const video_pipeline::graph::BaseData::ptr &data) {
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_flushing) {
            return;
        }
        m_list.push_front(data);
    }
    m_work_cond->notify_one();
}

void ThreadSaveQueue::set_max_size(int size) {
    std::unique_lock<std::mutex> lock(m_mutex);
    max_number = size > 0 ? size : 1;
}

int ThreadSaveQueue::size() {
    std::unique_lock<std::mutex> lock(m_mutex);
    return static_cast<int>(m_list.size());
}

void ThreadSaveQueue::clear() {
    std::unique_lock<std::mutex> lock(m_mutex);
    m_list.clear();
    lock.unlock();
    m_self_cond.notify_all();
}

void ThreadSaveQueue::set_flushing(bool flushing) {
    std::shared_ptr<std::condition_variable> work_cond;
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_flushing = flushing;
        work_cond   = m_work_cond;
    }
    if (flushing) {
        m_self_cond.notify_all();
        if (work_cond) {
            work_cond->notify_all();
        }
    }
}

void ThreadSaveQueue::setCond(std::shared_ptr<std::condition_variable> &cond) {
    std::unique_lock<std::mutex> lock(m_mutex);
    m_work_cond = cond;
}

void ThreadSaveQueue::set_buffer_strategy(BufferOverStrategy strategy) {
    std::unique_lock<std::mutex> lock(m_mutex);
    m_buffer_strategy = strategy;
}

}  // namespace video_pipeline::graph
