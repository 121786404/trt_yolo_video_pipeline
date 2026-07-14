//
// 流水线终点 sink：消费推理结果，并阻塞等该帧推理真正完成(future.get)，
// 保证下游/统计看到的是"解码+推理"端到端结果而非仅入队。
//
// 统计(每路 fps + 全局吞吐/丢帧)默认【不编译】：仅当全局宏 ENABLE_BENCH_STATS 打开时启用，
// 用于压测分析瓶颈。该宏必须是【全局】定义(见 CMakeLists)，否则本类在不同 .o 里布局/实现
// 不一致 → ODR 违例/堆破坏。
//
#pragma once

#include "graph/data/BaseData.h"
#include "graph/runtime/ProcessNode.h"

#include <exception>
#include <iostream>

#ifdef ENABLE_BENCH_STATS
#include <atomic>
#include <chrono>
#endif

namespace video_pipeline::graph {

#ifdef ENABLE_BENCH_STATS
// 全局计数(仅 ENABLE_BENCH_STATS)：
//   g_inferred = 完成推理(到达 sink)的帧数；g_dropped = 解码出但因推理跟不上被丢弃的帧数。
//   解码总量 ≈ g_inferred + g_dropped。丢帧率高 = 推理瓶颈；丢帧≈0 = 解码瓶颈。
inline std::atomic<long> g_inferred{0};
inline std::atomic<long> g_dropped{0};
#endif

class FpsCountNode : public video_pipeline::graph::Node {
public:
    typedef std::shared_ptr<FpsCountNode> ptr;

    explicit FpsCountNode(std::string name, double report_interval_sec = 2.0)
        : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::DES_NODE) {
#ifdef ENABLE_BENCH_STATS
        m_interval = report_interval_sec;
        m_last     = std::chrono::steady_clock::now();
#else
        (void)report_interval_sec;
#endif
    }

private:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override {
        if (!data) {
            return nullptr;
        }
        // sink 的本职：阻塞直到该帧推理完成，再丢弃(不向下游转发)。
        if (data->DETECTBOX_FUTURE.valid()) {
            try {
                (void)data->DETECTBOX_FUTURE.get();
            } catch (const std::exception &error) {
                std::cerr << "FpsCountNode: detection producer failed: " << error.what()
                          << std::endl;
            }
        }

#ifdef ENABLE_BENCH_STATS
        m_count++;
        m_total++;
        g_inferred.fetch_add(1, std::memory_order_relaxed);
        auto   now     = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - m_last).count();
        if (elapsed >= m_interval) {
            double fps = m_count / elapsed;
            std::cout << getName() << "  fps=" << fps << "  (total=" << m_total << ")"
                      << std::endl;
            m_count = 0;
            m_last  = now;
        }
#endif
        return nullptr;  // sink：不转发
    }

#ifdef ENABLE_BENCH_STATS
private:
    double                                m_interval = 2.0;
    long                                  m_count    = 0;
    long                                  m_total    = 0;
    std::chrono::steady_clock::time_point m_last;
#endif
};

}  // namespace video_pipeline::graph
