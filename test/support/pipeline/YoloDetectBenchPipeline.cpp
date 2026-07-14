//
// 吞吐基准流水线实现：NVDEC 解码 -> 推理 -> FPS 计数 sink。
//
#include "YoloDetectBenchPipeline.h"

#include "graph/node/FFmpegReadNode.h"
#include "support/node/FpsCountNode.h"
#include "graph/node/YoloInferNode.h"

#include <iostream>

namespace video_pipeline::graph {

YoloDetectBenchPipeline::YoloDetectBenchPipeline(std::string              task_name,
                                                 std::string              input_url,
                                                 const video_pipeline::infer::Infer::ptr &trt_instance)
    : Pipeline(std::move(task_name)),
      m_yolo_infer(trt_instance),
      m_input_url(std::move(input_url)) {}

bool YoloDetectBenchPipeline::Init() {
    if (m_initialized) {
        return true;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_yolo_infer) {
        std::cerr << "trt实例不存在" << std::endl;
        return false;
    }
    // 解码节点：NVDEC 硬解，输出 GPU NV12。cycle=true：循环播放，保证吞吐压测能跑到稳态
    // (短视频也不会中途放完导致测到收尾期)。
    auto read_node = std::make_shared<video_pipeline::graph::FFmpegReadNode>("read_" + m_task_name, m_input_url,
                                                            /*cycle=*/true);
    // 解码器直接硬件缩放输出到 640x352(模型输入尺寸)，省下游预处理缩放。须在 Init() 前设置。
    read_node->set_decode_target(640, 352);
    ASSERT_INIT(read_node->Init());

    auto trt_node = std::make_shared<video_pipeline::graph::YoloInferNode>("infer_" + m_task_name);
    trt_node->set_yolo_infer(m_yolo_infer);

    // FPS sink：以 task_name 命名，日志里即可区分每一路。
    auto fps_node = std::make_shared<video_pipeline::graph::FpsCountNode>(m_task_name);

    // 解码快于推理时 read->infer 队列会溢出丢帧。默认回调会为每次丢帧刷日志(海量日志反吃
    // CPU)，这里改为【静默计数】：read 端丢帧 = 解码出来但推理跟不上而丢的帧，用于判断
    // 解码 vs 推理 谁是瓶颈(丢帧率高=推理瓶颈)。
    read_node->set_buffer_over_cb([](std::string, int, std::string) -> int {
#ifdef ENABLE_BENCH_STATS
        video_pipeline::graph::g_dropped.fetch_add(1, std::memory_order_relaxed);  // 统计被丢帧(默认不编译)
#endif
        return 0;  // 静默丢帧，避免默认回调海量日志吃 CPU
    });
    trt_node->set_buffer_over_cb([](std::string, int, std::string) -> int { return 0; });

    video_pipeline::graph::LinkNode(read_node, trt_node, 4, video_pipeline::graph::BufferOverStrategy::DROP_EARLY);
    video_pipeline::graph::LinkNode(trt_node, fps_node, 4, video_pipeline::graph::BufferOverStrategy::DROP_EARLY);

    m_nodes["read"]  = read_node;
    m_nodes["infer"] = trt_node;
    m_nodes["fps"]   = fps_node;

    m_initialized = true;
    return true;
}

}  // namespace video_pipeline::graph
