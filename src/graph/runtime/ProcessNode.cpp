//
// Created by lijin on 2023/12/18.
//

#include "graph/runtime/ProcessNode.h"

#include <chrono>
#include <thread>
#include <utility>

namespace video_pipeline::graph {

std::string Node::getName() {
    return m_name;
}

void Node::setName(const std::string &name) {
    m_name = name;
}

Node::~Node() {
    Stop();
}
Node::Node(std::string name, NODE_TYPE type) : m_name(std::move(name)), m_type(type) {}

void Node::Start() {
    std::lock_guard<std::mutex> lifecycle_lock(m_lifecycle_mutex);
    if (!m_run) {
        std::for_each(m_input_buffers.begin(), m_input_buffers.end(),
                      [&](const auto &item) { item.second->set_flushing(false); });
        std::for_each(m_output_buffers.begin(), m_output_buffers.end(),
                      [&](const auto &item) { item.second->set_flushing(false); });
        m_run = true;
        if (before_start_cb) {
            if (before_start_cb(getName(), StatusCode::OK, "节点开始线程启动") != 0) {
                throw std::runtime_error("节点初始化失败");
            }
        }
        m_worker = std::thread(&Node::worker, this);
        // todo 这里需要等待线程启动完成才能同步执行
        if (after_start_cb) {
            after_start_cb(getName(), StatusCode::OK, "节点线程启动完成");
        }
    } else {
        throw std::runtime_error("线程重复启动");
    }
}

void Node::Stop() {
    std::lock_guard<std::mutex> lifecycle_lock(m_lifecycle_mutex);
    stop_task_unlocked();
    join_task_unlocked();
}

void Node::StopTask() {
    std::lock_guard<std::mutex> lifecycle_lock(m_lifecycle_mutex);
    stop_task_unlocked();
}

void Node::JoinTask() {
    std::lock_guard<std::mutex> lifecycle_lock(m_lifecycle_mutex);
    join_task_unlocked();
}

void Node::stop_task_unlocked() {
    std::for_each(m_input_buffers.begin(), m_input_buffers.end(),
                  [&](const auto &item) {
                      item.second->set_flushing(true);
                  });
    std::for_each(m_output_buffers.begin(), m_output_buffers.end(),
                  [&](const auto &item) {
                      item.second->set_flushing(true);
                  });
    // Match GstTask: update the wait predicate and signal its condition variable
    // while holding the same lock. Atomic m_run alone cannot prevent a wakeup
    // from being lost between the worker's predicate check and condvar wait.
    std::lock_guard<std::mutex> lock(m_base_mutex);
    m_run = false;
    m_base_cond->notify_all();
}

void Node::join_task_unlocked() {
    if (!m_worker.joinable()) {
        return;
    }

    if (m_worker.get_id() == std::this_thread::get_id()) {
        std::cerr << getName() << ": cannot join node from its worker thread" << std::endl;
        return;
    }

    m_worker.join();
    std::for_each(m_input_buffers.begin(), m_input_buffers.end(),
                  [&](const auto &item) { item.second->clear(); });
    std::for_each(m_output_buffers.begin(), m_output_buffers.end(),
                  [&](const auto &item) { item.second->clear(); });
    if (exit_cb) {
        exit_cb(getName(), StatusCode::NodeExit, "节点线程退出");
    }
    std::cout << getName() << " exit" << std::endl;
}

void Node::add_input(const std::string &tag, QUEUE queue) {
    std::unique_lock<std::mutex> lk(m_base_mutex);
    queue->setCond(m_base_cond);
    m_input_buffers.insert(make_pair(tag, queue));
}

void Node::add_output(const std::string &tag, QUEUE queue) {
    std::unique_lock<std::mutex> lk(m_base_mutex);
    m_output_buffers.insert(make_pair(tag, queue));
}

void Node::del_input(const std::string &tag) {
    std::unique_lock<std::mutex> lk(m_base_mutex);
    if (m_input_buffers.find(tag) != m_input_buffers.end()) {
        m_input_buffers.erase(tag);
    }
}

void Node::del_output(const std::string &tag) {
    std::unique_lock<std::mutex> lk(m_base_mutex);
    if (m_output_buffers.find(tag) != m_output_buffers.end()) {
        m_output_buffers.erase(tag);
    }
}

void Node::worker() {
    while (m_run) {
        auto datas = get_input_datas();
        if (!datas->batch_data.empty()) {
            if (batch_data_handler_hooker) {
                // 控制消息不能进入推理 batch。按原 FIFO 顺序分段处理：先完成 EOS 前面的
                // 帧 batch，再透传 EOS，随后才处理 EOS 后面的数据。
                auto frame_batch = std::make_shared<video_pipeline::graph::BatchData>(video_pipeline::graph::DataType::FRAME);
                auto flush_frame_batch = [&]() {
                    if (frame_batch->batch_data.empty()) return;
                    auto res = batch_data_handler_hooker(frame_batch);
                    send_output_datas(res);
                    frame_batch = std::make_shared<video_pipeline::graph::BatchData>(video_pipeline::graph::DataType::FRAME);
                };
                for (auto &data : datas->batch_data) {
                    if (data && data->get_data_type() == video_pipeline::graph::DataType::CONTROL) {
                        flush_frame_batch();
                        send_output_data(sink_event(data));
                    } else {
                        frame_batch->batch_data.push_back(data);
                    }
                }
                flush_frame_batch();
                continue;
            }
            auto &batch_data = datas->batch_data;
            for (auto &data : batch_data) {
                if (data && data->get_data_type() == video_pipeline::graph::DataType::CONTROL) {
                    data = sink_event(data);
                } else if (data_handler_hooker) {
                    data = data_handler_hooker(data);
                } else {
                    data = handle_data(data);
                }
                send_output_data(data);
            }
        } else {
            std::unique_lock<std::mutex> lk(m_base_mutex);
            // 带谓词防止 Stop() 的 notify_all() 在 wait() 之前触发导致信号丢失后永久阻塞
            m_base_cond->wait(lk, [this] {
                if (!m_run) return true;
                for (auto &item : m_input_buffers)
                    if (item.second->size() > 0) return true;
                return false;
            });
            continue;
        }
    }
}

video_pipeline::graph::BatchData::ptr Node::get_input_datas() {
    video_pipeline::graph::BatchData::ptr datas = std::make_shared<video_pipeline::graph::BatchData>(video_pipeline::graph::DataType::FRAME);
    auto                 pop_once = [&]() {
        for (auto &item : m_input_buffers) {
            int want = m_get_data_max_num - (int)datas->batch_data.size();
            if (want <= 0)
                break;
            item.second->PopList(datas->batch_data, want);
        }
    };
    pop_once();
    // 攒批：已有帧但未攒够 target 且未超时，则短暂等待后继续取，把静态 batch 填满。
    // (空队列不等待，交给 worker 的条件变量阻塞，避免空转。)
    if (m_accumulate_target > 0 && !datas->batch_data.empty() &&
        (int)datas->batch_data.size() < m_accumulate_target) {
        auto start = std::chrono::steady_clock::now();
        while (m_run && (int)datas->batch_data.size() < m_accumulate_target) {
            auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - start)
                                  .count();
            if (elapsed_us >= m_accumulate_timeout_us)
                break;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            pop_once();
        }
    }
    return datas;
}

void Node::send_output_data(const video_pipeline::graph::BaseData::ptr &data) {
    if (!data) {
        return;
    }
    for (auto &item : m_output_buffers) {
        bool flushing = false;
        if (!item.second->Push(data, &flushing) && !flushing) {
            if (buffer_over_cb) {
                buffer_over_cb(getName(), StatusCode::NodeBufferOver, item.first + "缓冲队列已满");
            }
        }
//        ErrorL << getName() + "送入：" << data->FRAME_INDEX;
    }
}
void Node::send_output_datas(const video_pipeline::graph::BatchData::ptr &datas) {
    auto &batch_data = datas->batch_data;
    for (auto &data : batch_data) {
        send_output_data(data);
    }
}

video_pipeline::graph::BaseData::ptr Node::handle_data(video_pipeline::graph::BaseData::ptr data) {
    return data;
}

video_pipeline::graph::BaseData::ptr Node::sink_event(video_pipeline::graph::BaseData::ptr event) {
    return event;
}

bool Node::add_data_back(const video_pipeline::graph::BaseData::ptr &data) {
    return m_input_buffers.begin()->second->Push(data);
}

void Node::add_data(const video_pipeline::graph::BaseData::ptr &data) {
    m_input_buffers.begin()->second->push_front(data);
}
void Node::add_datas(const std::vector<video_pipeline::graph::BaseData::ptr> &datas) {
    for (auto &data : datas) {
        add_data(data);
    }
}

NODE_TYPE Node::getType() {
    return m_type;
}

void Node::set_get_data_max_num(int num) {
    std::unique_lock<std::mutex> lk(m_base_mutex);
    m_get_data_max_num = num;
}

void Node::set_batch_accumulate(int target, int timeout_us) {
    std::unique_lock<std::mutex> lk(m_base_mutex);
    m_accumulate_target     = target;
    m_accumulate_timeout_us = timeout_us;
}

void Node::set_extra_input_callback(Node::ExtraInputCallBack callback) {
    std::unique_lock<std::mutex> lk(m_base_mutex);
    m_extra_input_callback = std::move(callback);
}

void Node::add_extra_data(const video_pipeline::graph::BaseData::ptr &data) {
    std::unique_lock<std::mutex> lk(m_base_mutex);
    if (m_extra_input_callback) {
        m_extra_input_callback(data);
    }
}
bool Node::Init() {
    return true;
}

}  // namespace video_pipeline::graph
