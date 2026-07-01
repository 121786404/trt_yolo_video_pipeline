//
// Created by lijin on 2023/12/6.
//

#include "Pipeline.h"
#include <thread>
#include <chrono>

namespace pipeline {

void Pipeline::Start() {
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
    for (auto &node : m_nodes) {
        node.second->Stop();
    }
}

Pipeline::~Pipeline() {
    Stop();
}

void Pipeline::Wait() {
    // 等输入节点自然读完（m_run 被 FFmpegReadNode 在 EOF 时置 false）
    while (true) {
        bool src_running = false;
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            for (auto &node : m_nodes) {
                if (node.second->getType() == GraphCore::NODE_TYPE::SRC_NODE &&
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

}  // namespace pipeline
