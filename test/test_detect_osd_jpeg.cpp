//
// 示例：单卡 N 路 1080P 解码 + YOLO 推理 + cuOSD 画框 + NVJPEG 每秒抽 1 帧存 jpg。
// 全 GPU NV12 链路，不含 NVENC 视频编码，故 Iluvatar Corex 平台同样可用。
//
// 用法: ./test_yolo_detect_jpeg [stream_num=32] [instance_num=1] [video] [engine] [out_dir] [interval_sec=1.0]
//   stream_num   : 视频路数(默认 32)
//   instance_num : 推理实例数(都在 GPU0，默认 1)
//   video        : 输入视频(默认 1080P vehicle_count.mp4)
//   engine       : IxRT/TensorRT 引擎
//   out_dir      : jpg 输出目录(默认 output/test_detect_osd_jpeg)
//   interval_sec : 每路抽帧间隔秒(默认 1.0 = 每秒一帧)
//
#include "graph/infer/core/MultipleInferenceInstances.h"
#include "support/pipeline/YoloDetectJpegPipeline.h"
#include "graph/infer/trt/YoloInfer.h"
#include "utils/SignalHandler.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

int main(int argc, char **argv) {
    video_pipeline::utils::installTerminationSignalHandlers();
    int         stream_num   = argc > 1 ? std::atoi(argv[1]) : 32;
    int         instance_num = argc > 2 ? std::atoi(argv[2]) : 1;
    std::string input_url    = argc > 3 ? argv[3] : "resource/test_video/car_test_1080p.mp4";
    std::string model_path   = argc > 4 ? argv[4] : "resource/models/yolo/yolov8/yolov8s.640x352.dynamic_b32.engine";
    std::string out_dir      = argc > 5 ? argv[5] : "output/test_detect_osd_jpeg";
    double      interval_sec = argc > 6 ? std::atof(argv[6]) : 1.0;
    std::string label_path   = "resource/labels/coco.labels";

    int   max_batch_size   = 32;
    float config_threshold = 0.25;
    float nms_threshold    = 0.5;

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);

    // 单卡：所有推理实例都在 device 0。
    std::vector<int> device_list(instance_num, 0);

    auto trt_instance =
        std::make_shared<video_pipeline::infer::MultipleInferenceInstances<video_pipeline::infer::YoloInfer>>(
            "jpeg_inst", device_list, model_path, label_path, config_threshold,
            nms_threshold, max_batch_size);
    if (!trt_instance->init()) {
        std::cout << "init failed" << std::endl;
        return -1;
    }

    std::cout << "==== " << stream_num << " 路 / " << instance_num << " 实例(GPU0) / " << model_path
              << "\n     解码+推理+OSD+NVJPEG(每 " << interval_sec << "s 存1帧) -> " << out_dir
              << " ====" << std::endl;

    std::vector<video_pipeline::graph::YoloDetectJpegPipeline::ptr> pipes;
    pipes.reserve(stream_num);
    for (int i = 0; i < stream_num; ++i) {
        auto p = std::make_shared<video_pipeline::graph::YoloDetectJpegPipeline>(
            "path_" + std::to_string(i), input_url, trt_instance, out_dir, interval_sec);
        p->Start();
        pipes.push_back(p);
    }

    std::cout << stream_num << " 路已启动。Ctrl-C 结束。" << std::endl;
    // 管道使用 cycle=true，收到 SIGINT/SIGTERM 后回到主线程执行 Stop()。
    video_pipeline::utils::waitForTerminationSignal();

    for (auto &p : pipes) {
        p->Stop();
    }

    // 统计输出目录里生成的 jpg 数量
    int n = 0;
    for (auto &e : std::filesystem::directory_iterator(out_dir, ec)) {
        if (e.path().extension() == ".jpg") {
            ++n;
        }
    }
    std::cout << "已结束。共保存 " << n << " 张 jpg 到 " << out_dir << std::endl;
    return 0;
}
