//
// 示例：多卡 N 路 1080P 解码 + YOLO 推理 + cuOSD 画框 + NVJPEG 每秒抽 1 帧存 jpg。
// 全 GPU NV12 链路，不含 NVENC 视频编码，故 Iluvatar Corex 平台同样可用。
//
// 用法: ./test_yolo_detect_jpeg [stream_num=32] [instances_per_device=1] [video] [engine] [out_dir] [interval_sec=1.0] [devices=0]
//   stream_num   : 视频路数(默认 32)
//   instances_per_device : 每张卡的推理实例数(默认 1)
//   devices      : 逗号分隔的逻辑 GPU 编号(默认 0)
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
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace {

std::vector<int> parse_device_ids(const std::string &value) {
    std::vector<int> devices;
    std::stringstream stream(value);
    std::string token;
    while (std::getline(stream, token, ',')) {
        if (!token.empty()) {
            devices.push_back(std::stoi(token));
        }
    }
    return devices;
}

}  // namespace

int main(int argc, char **argv) {
    video_pipeline::utils::installTerminationSignalHandlers();
    int         stream_num           = argc > 1 ? std::atoi(argv[1]) : 32;
    int         instances_per_device = argc > 2 ? std::atoi(argv[2]) : 1;
    std::string input_url    = argc > 3 ? argv[3] : "resource/test_video/car_test_1080p.mp4";
    std::string model_path   = argc > 4 ? argv[4] : "resource/models/yolo/yolov8/yolov8s.640x352.dynamic_b32.engine";
    std::string out_dir      = argc > 5 ? argv[5] : "output/test_detect_osd_jpeg";
    double      interval_sec = argc > 6 ? std::atof(argv[6]) : 1.0;
    std::string device_arg   = argc > 7 ? argv[7] : "0";
    std::string label_path   = "resource/labels/coco.labels";

    int   max_batch_size   = 32;
    float config_threshold = 0.25;
    float nms_threshold    = 0.5;

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);

    auto device_ids = parse_device_ids(device_arg);
    if (device_ids.empty() || instances_per_device <= 0) {
        std::cerr << "device list and instances per device must be non-empty" << std::endl;
        return -1;
    }

    using YoloInstances =
        video_pipeline::infer::MultipleInferenceInstances<video_pipeline::infer::YoloInfer>;
    std::vector<std::shared_ptr<YoloInstances>> infer_per_device;
    infer_per_device.reserve(device_ids.size());
    for (const auto device_id : device_ids) {
        std::vector<int> instance_devices(instances_per_device, device_id);
        auto instances = std::make_shared<YoloInstances>(
            "jpeg_inst_gpu_" + std::to_string(device_id), instance_devices, model_path,
            label_path, config_threshold, nms_threshold, max_batch_size);
        if (!instances->init()) {
            std::cerr << "init failed on device " << device_id << std::endl;
            return -1;
        }
        infer_per_device.push_back(std::move(instances));
    }

    std::cout << "==== " << stream_num << " 路 / " << instances_per_device
              << " 实例/卡, devices=" << device_arg << " / " << model_path
              << "\n     解码+推理+OSD+NVJPEG(每 " << interval_sec << "s 存1帧) -> " << out_dir
              << " ====" << std::endl;

    std::vector<video_pipeline::graph::YoloDetectJpegPipeline::ptr> pipes;
    pipes.reserve(stream_num);
    for (int i = 0; i < stream_num; ++i) {
        size_t device_slot = static_cast<size_t>(i) % device_ids.size();
        auto p = std::make_shared<video_pipeline::graph::YoloDetectJpegPipeline>(
            "path_" + std::to_string(i), input_url, infer_per_device[device_slot], out_dir,
            interval_sec, device_ids[device_slot]);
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
