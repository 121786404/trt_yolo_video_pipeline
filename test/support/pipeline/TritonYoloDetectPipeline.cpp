//
// Created by lijin on 2023/12/22.
//

#include "TritonYoloDetectPipeline.h"
#include "graph/node/FFmpegOutputNode.h"
#include "graph/node/FFmpegReadNode.h"
#include "graph/node/FFmpegRecordNode.h"
#include "graph/node/ImageDrawNode.h"

#include "graph/node/YoloInferNode.h"

#include <iostream>
namespace video_pipeline::graph {

TritonYoloDetectPipeline::~TritonYoloDetectPipeline() {
    Stop();
}

void TritonYoloDetectPipeline::Stop() {
    if (m_yolo_infer) {
        m_yolo_infer->stop_accepting();
    }
    video_pipeline::graph::Pipeline::Stop();
    if (m_yolo_infer) {
        m_yolo_infer->stop();
    }
}

TritonYoloDetectPipeline::TritonYoloDetectPipeline(std::string              task_name,
                                       std::string              input_url,
                                       std::string              output_url,
                                       const video_pipeline::infer::Infer::ptr &trt_instance,
                                       int                      output_width,
                                       int                      output_height,
                                       int                      output_fps,
                                       int                      output_bitrate)
    : Pipeline(std::move(task_name)),
      m_input_url(std::move(input_url)),
      m_output_url(std::move(output_url)),
      m_output_width(output_width),
      m_output_height(output_height),
      m_output_fps(output_fps),
      m_output_bitrate(output_bitrate),
      m_yolo_infer(trt_instance) {}

bool TritonYoloDetectPipeline::Init() {
    if (m_initialized) {
        return true;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_yolo_infer) {
        std::cerr << "trt实例不存在" << std::endl;
        return false;
    }
    auto ffmpeg_input_node =
        std::make_shared<video_pipeline::graph::FFmpegReadNode>("ffmpeg_input_node", m_input_url);
    ASSERT_INIT(ffmpeg_input_node->Init());
    auto trt_node      = std::make_shared<video_pipeline::graph::YoloInferNode>("trt_node");
    auto trt_draw_node = std::make_shared<video_pipeline::graph::ImageDrawNode>("trt_draw_node");

    auto [input_w, input_h, fps, bitrate] = ffmpeg_input_node->get_video_info();
    auto record_node = std::make_shared<video_pipeline::graph::FFmpegRecordNode>("record_node");

    trt_node->set_yolo_infer(m_yolo_infer);

    video_pipeline::graph::LinkNode(ffmpeg_input_node, trt_node);
    video_pipeline::graph::LinkNode(trt_node, trt_draw_node);
    video_pipeline::graph::LinkNode(trt_draw_node, record_node);

    m_nodes["ffmpeg_input_node"]  = ffmpeg_input_node;
    m_nodes["trt_node"]           = trt_node;
    m_nodes["trt_draw_node"]      = trt_draw_node;
    m_nodes["record_node"]        = record_node;

    // 输出推流节点依赖硬件编码(NVENC/IxEncoder)。编译期用 ENABLE_NVENC 隔离：无编码器的平台
    // (如 MR-V100 关 NVENC)整段不编入，链退化为 解码→推理→画框，仍可端到端验证；
    // 有编码器时再按 输出 URL 是否为空 决定是否建输出节点(运行期可选不推流)。
#if defined(ENABLE_NVENC)
    if (!m_output_url.empty()) {
        auto ffmpeg_output_node =
            std::make_shared<video_pipeline::graph::FFmpegOutputNode>("ffmpeg_output_node", m_output_url, input_w,
                                                     input_h, AV_PIX_FMT_BGR24, m_output_width,
                                                     m_output_height, AV_PIX_FMT_YUV420P, fps, bitrate);
        ASSERT_INIT(ffmpeg_output_node->Init());

        // 当读取节点超时, 在回调中会同步重启输出节点
        std::weak_ptr<video_pipeline::graph::FFmpegOutputNode> weak_ffmpeg_output_node = ffmpeg_output_node;
        auto ffmpeg_read_reconnect_cb = [weak_ffmpeg_output_node](std::string tag, int code,
                                                                  std::string msg) {
            std::cout << tag << "code:" << code << "msg:" << msg << std::endl;
            std::cout << "ffmpeg读取节点重启成功，准备重启输出节点" << std::endl;
            auto true_ffmpeg_output_node = weak_ffmpeg_output_node.lock();
            if (!true_ffmpeg_output_node) {
                std::cerr << "输出节点已经销毁" << std::endl;
                return -1;
            }
            int success = true_ffmpeg_output_node->Reconnect();
            return success;
        };
        ffmpeg_input_node->set_timeout_cb(ffmpeg_read_reconnect_cb);

        video_pipeline::graph::LinkNode(trt_draw_node, ffmpeg_output_node);
        m_nodes["ffmpeg_output_node"] = ffmpeg_output_node;
    }
#endif  // ENABLE_NVENC

    m_initialized = true;
    return true;
}

void TritonYoloDetectPipeline::add_record_task(const video_pipeline::graph::Mp4RecordControlData::ptr &record_task) {
    m_nodes["record_node"]->add_extra_data(record_task);
}
}  // namespace video_pipeline::graph
