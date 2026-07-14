//
// Created by Lenovo on 24-7-25.
//

#include "support/pipeline/TritonYoloDetectPipeline.h"
#include "graph/infer/triton/client/YoloDetectionInfer.h"
#include "utils/SignalHandler.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>

int main() {
    video_pipeline::utils::installTerminationSignalHandlers();

    std::cout << "test triton yolo pipeline" << std::endl;

    // 流水线数量，即视频流数量
    // ps：这里只是示例，实际应用中可以根据实际情况修改，输入的视频都是同一个视频流
    int         stream_num        = 1;
    std::string input_stream_url  = "resource/test_video/car_test_1080p.mp4";  // 本地视频当输入流
    std::string output_stream_url = "output/test_triton_yolo_pipeline/triton_pipe_out.flv";          // 推流输出(需 NVENC；MR 关 NVENC 时编译期跳过输出节点)
    std::string model_path        = "yolov8_fp16_trt";                   // triton 模型名
    std::string label_path        = "resource/labels/coco.labels";
    std::string triton_client_uri = "localhost:8001"; // triton grpc uri
    std::filesystem::create_directories("output/test_triton_yolo_pipeline");
    int         max_batch_size    = 4;    // 最大batch数
    float       config_threshold  = 0.25;  // 检测阈值
    float       nms_threshold     = 0.5;   // nms阈值

    auto             type = video_pipeline::infer::YoloType::V8;  // 模型类型

    // 创建多卡多实例推理对象
    auto trt_instance =
        std::make_shared<video_pipeline::infer::YoloDetectionInfer>(
            "triton_instance", 0, triton_client_uri, model_path, label_path, type, config_threshold,
            nms_threshold, max_batch_size);
    if (!trt_instance->init()) {
        std::cout << "init failed" << std::endl;
        return -1;
    }

    // 添加多个流水线都用同一个多实例推理推理对象
    std::shared_ptr<video_pipeline::graph::TritonYoloDetectPipeline> pipeline_list[stream_num];
    for(int i = 0; i < stream_num; i++){
        // 创建处理pipeline
        auto pipeline = std::make_shared<video_pipeline::graph::TritonYoloDetectPipeline>(
            "test_pipeline_"+std::to_string(i),
            input_stream_url,
            output_stream_url,
            trt_instance,
            1280, 720
        );
        // 启动流水线
        pipeline->Start();
        pipeline_list[i] = pipeline;
    }

    // 跑一段时间后自动退出，也允许 SIGINT/SIGTERM 提前触发正常 Stop()。
    video_pipeline::utils::waitForTerminationSignalFor(std::chrono::seconds(20));
    for (auto &pipeline : pipeline_list) {
        pipeline->Stop();
    }
}
