//
// Created by lijin on 2023/12/6.
//

#include "graph/runtime/Pipeline.h"
#include "graph/runtime/ProcessNode.h"
#include "utils/SignalHandler.h"
#include <thread>
#include <chrono>

namespace video_pipeline::graph {

void Pipeline::Start() {
    std::lock_guard<std::mutex> lifecycle_lock(m_lifecycle_mutex);
    if (!m_initialized) {
        if (!Init()) {
            throw std::runtime_error("Pipeline init failed");
        }
    }
    for (auto &node : m_nodes) {
        node.second->Start();
    }
}

void Pipeline::Stop() {
    std::lock_guard<std::mutex> lifecycle_lock(m_lifecycle_mutex);
    // 对齐 GStreamer 的 gst_task_stop()/gst_task_join()：先让整条图进入
    // flushing，解除所有阻塞的 push/pop，再等待各节点工作线程退出。
    for (auto &node : m_nodes) {
        node.second->StopTask();
    }
    for (auto &node : m_nodes) {
        node.second->JoinTask();
    }
}

Pipeline::~Pipeline() {
    Stop();
}

void Pipeline::Wait() {
    // 等输入节点自然读完（m_run 被 FFmpegReadNode 在 EOF 时置 false）
    while (!video_pipeline::utils::terminationRequested()) {
        bool src_running = false;
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            for (auto &node : m_nodes) {
                if (node.second->getType() == video_pipeline::graph::NODE_TYPE::SRC_NODE &&
                    node.second->is_running()) {
                    src_running = true;
                    break;
                }
            }
        }
        if (!src_running) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    // 输入结束，停止下游（清队列、唤醒阻塞的 worker、join 线程）
    Stop();
}

}  // namespace video_pipeline::graph
