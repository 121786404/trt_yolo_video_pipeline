//
// Created by lijin on 2023/12/22.
//

#include "YoloDetectPipeline.h"
#include "ffmpeg/ffmpeg_node/FFmpegOutputNode.h"
#include "ffmpeg/ffmpeg_node/FFmpegReadNode.h"
#include "ffmpeg/ffmpeg_node/FFmpegRecordNode.h"
#include "graph/common_node/FpsCountNode.h"
#include "graph/common_node/ImageDrawNode.hpp"

#include "infer/InferNode.h"
namespace pipeline {

YoloDetectPipeline::YoloDetectPipeline(std::string              task_name,
                                       std::string              input_url,
                                       std::string              output_url,
                                       const infer::Infer::ptr &trt_instance,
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
      m_trt_instance(trt_instance) {}

YoloDetectPipeline::~YoloDetectPipeline() {
    // 析构时 virtual dispatch 不可用，显式 stop()（幂等）。
    // stop() = stop_accepting() + m_infer_node->Stop()，完全停推理线程后
    // Pipeline::~Pipeline()→Stop() 才能干净退出，不挂死在 Push(BLOCK) 或 join。
    if (m_trt_instance) m_trt_instance->stop();
}

void YoloDetectPipeline::Stop() {
    // Wait() 调到这里：stop() = stop_accepting() + m_infer_node->Stop()。
    // 先完全停推理线程，再停各 pipeline 节点，与析构顺序一致且不挂死。
    if (m_trt_instance) m_trt_instance->stop();
    Pipeline::Stop();
}

bool YoloDetectPipeline::Init() {
    if (m_initialized) {
        return true;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_trt_instance) {
        std::cerr << "trt实例不存在" << std::endl;
        return false;
    }
    auto ffmpeg_input_node =
        std::make_shared<Node::FFmpegReadNode>("ffmpeg_input_node", m_input_url, /*cycle=*/false);
    ASSERT_INIT(ffmpeg_input_node->Init());
    auto trt_node      = std::make_shared<Node::InferNode>("trt_node");
    auto trt_draw_node = std::make_shared<Node::ImageDrawNode>("trt_draw_node");

    auto [input_w, input_h, fps, bitrate] = ffmpeg_input_node->get_video_info();
    m_src_width                           = input_w;  // 存源分辨率，供 get_source_resolution / 录制用
    m_src_height                          = input_h;
    auto ffmpeg_output_node = std::make_shared<Node::FFmpegOutputNode>(
        "ffmpeg_output_node", m_output_url, input_w, input_h, AV_PIX_FMT_BGR24, m_output_width,
        m_output_height, AV_PIX_FMT_YUV420P, fps, bitrate, m_output_codec_id);
    ASSERT_INIT(ffmpeg_output_node->Init());
    auto record_node = std::make_shared<Node::FFmpegRecordNode>("record_node");

    trt_node->set_trt_instance(m_trt_instance);

    // 当读取节点超时, 在回调中会同步重启输出节点
    std::weak_ptr<Node::FFmpegOutputNode> weak_ffmpeg_output_node = ffmpeg_output_node;
    auto ffmpeg_read_reconnect_cb =  [weak_ffmpeg_output_node](std::string tag, int code, std::string msg) {
        InfoL << tag << "code:" << code << "msg:" << msg;
        InfoL << "ffmpeg读取节点重启成功，准备重启输出节点";
        auto true_ffmpeg_output_node = weak_ffmpeg_output_node.lock();
        if (!true_ffmpeg_output_node) {
            ErrorL << "输出节点已经销毁";
            return -1;
        }
        int success = true_ffmpeg_output_node->Reconnect();
        return  success;
    };
    // 设置读取节点超时回调函数
    ffmpeg_input_node->set_timeout_cb(ffmpeg_read_reconnect_cb);


    GraphCore::LinkNode(ffmpeg_input_node, trt_node);
    GraphCore::LinkNode(trt_node, trt_draw_node);
    GraphCore::LinkNode(trt_draw_node, ffmpeg_output_node);
    GraphCore::LinkNode(trt_draw_node, record_node);

    m_nodes["ffmpeg_input_node"]  = ffmpeg_input_node;
    m_nodes["trt_node"]           = trt_node;
    m_nodes["trt_draw_node"]      = trt_draw_node;
    m_nodes["ffmpeg_output_node"] = ffmpeg_output_node;
    m_nodes["record_node"]        = record_node;

#ifdef ENABLE_BENCH_STATS
    // 统计模式下挂一个 FpsCountNode sink，累积全局帧计数供 N-1-N 主函数汇总打印
    auto fps_node = std::make_shared<Node::FpsCountNode>("fps_" + m_task_name);
    GraphCore::LinkNode(trt_draw_node, fps_node);
    m_nodes["fps_count_node"] = fps_node;
#endif

    m_initialized = true;
    return true;
}

void YoloDetectPipeline::add_record_task(const Data::Mp4RecordControlData::ptr &record_task) {
    m_nodes["record_node"]->add_extra_data(record_task);
}
}  // namespace pipeline
