//
// 检测 + OSD + NVJPEG 抽帧存图 流水线实现。
//
#include "YoloDetectJpegPipeline.h"

#include "graph/node/FFmpegReadNode.h"
#include "graph/node/ImageDrawNode.h"
#include "graph/node/JpegSaveNode.h"
#include "graph/node/YoloInferNode.h"

#include <iostream>

namespace video_pipeline::graph {

YoloDetectJpegPipeline::YoloDetectJpegPipeline(std::string              task_name,
                                               std::string              input_url,
                                               const video_pipeline::infer::Infer::ptr &trt_instance,
                                               std::string              jpeg_out_dir,
                                               double                   jpeg_interval_sec,
                                               int                      device_id)
    : Pipeline(std::move(task_name)),
      m_yolo_infer(trt_instance),
      m_input_url(std::move(input_url)),
      m_jpeg_out_dir(std::move(jpeg_out_dir)),
      m_jpeg_interval_sec(jpeg_interval_sec),
      m_device_id(device_id) {}

bool YoloDetectJpegPipeline::Init() {
    if (m_initialized) {
        return true;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_yolo_infer) {
        std::cerr << "trt实例不存在" << std::endl;
        return false;
    }

    // 解码：NVDEC 硬解，输出 GPU NV12。cycle=true 循环播放(短视频也能持续跑)。
    auto read_node = std::make_shared<video_pipeline::graph::FFmpegReadNode>(
        "read_" + m_task_name, m_input_url, /*cycle=*/true, m_device_id);
    ASSERT_INIT(read_node->Init());

    // 推理
    auto trt_node = std::make_shared<video_pipeline::graph::YoloInferNode>("infer_" + m_task_name);
    trt_node->set_yolo_infer(m_yolo_infer);

    // OSD：cuOSD 在 GPU NV12 上画框/文字
    auto draw_node = std::make_shared<video_pipeline::graph::ImageDrawNode>(
        "draw_" + m_task_name, m_device_id);

    // NVJPEG 抽帧存图：每路一个实例，每 m_jpeg_interval_sec 秒存 1 帧(已画框)
    auto jpeg_node =
        std::make_shared<video_pipeline::graph::JpegSaveNode>(
            m_task_name, m_jpeg_out_dir, m_jpeg_interval_sec, m_device_id);

    // 解码快于推理时丢帧静默处理，避免默认回调海量日志吃 CPU。
    read_node->set_buffer_over_cb([](std::string, int, std::string) -> int { return 0; });
    trt_node->set_buffer_over_cb([](std::string, int, std::string) -> int { return 0; });
    draw_node->set_buffer_over_cb([](std::string, int, std::string) -> int { return 0; });

    video_pipeline::graph::LinkNode(read_node, trt_node);
    video_pipeline::graph::LinkNode(trt_node, draw_node);
    video_pipeline::graph::LinkNode(draw_node, jpeg_node);

    m_nodes["read"]  = read_node;
    m_nodes["infer"] = trt_node;
    m_nodes["draw"]  = draw_node;
    m_nodes["jpeg"]  = jpeg_node;

    m_initialized = true;
    return true;
}

}  // namespace video_pipeline::graph
