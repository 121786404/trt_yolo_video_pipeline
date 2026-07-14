//
// 单张图片测试：FFmpeg 软件解码 JPG/PNG -> yolov8 推理 -> cuOSD 画框 -> NVJPEG 存 jpg。
// 复用 FFmpegReadNode(use_hw=false)，不新增图片专用 node。
//
// 用法: ./test_image_detect_osd_jpeg [image] [engine] [out_dir]
//   image   : 输入图片(默认 resource/test_img/car.jpg)
//   engine  : IxRT/TensorRT 引擎
//   out_dir : jpg 输出目录(默认 output/test_image_detect_osd_jpeg)
//
#include "graph/node/FFmpegReadNode.h"
#include "graph/node/ImageDrawNode.h"
#include "graph/node/JpegSaveNode.h"
#include "graph/runtime/ProcessNode.h"
#include "graph/node/YoloInferNode.h"
#include "graph/infer/core/MultipleInferenceInstances.h"
#include "graph/infer/trt/YoloInfer.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

int main(int argc, char **argv) {
    std::string image_path = argc > 1 ? argv[1] : "resource/test_img/car.jpg";
    std::string model_path = argc > 2 ? argv[2] : "resource/models/yolo/yolov8/yolov8s.640x352.dynamic_b32.engine";
    std::string out_dir    = argc > 3 ? argv[3] : "output/test_image_detect_osd_jpeg";
    std::string label_path = "resource/labels/coco.labels";

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);

    std::vector<int> device_list{0};
    auto trt_instance =
        std::make_shared<video_pipeline::infer::MultipleInferenceInstances<video_pipeline::infer::YoloInfer>>(
            "image_jpeg_inst", device_list, model_path, label_path,
            0.25f, 0.5f, 32);
    if (!trt_instance->init()) {
        std::cout << "init failed" << std::endl;
        return -1;
    }

    auto read_node = std::make_shared<video_pipeline::graph::FFmpegReadNode>(
        "image_read", image_path, /*use_hw=*/false, /*cycle=*/false);
    if (!read_node->Init()) {
        std::cout << "read node init failed" << std::endl;
        return -1;
    }

    auto infer_node = std::make_shared<video_pipeline::graph::YoloInferNode>("image_infer");
    infer_node->set_yolo_infer(trt_instance);
    auto draw_node = std::make_shared<video_pipeline::graph::ImageDrawNode>("image_draw");
    auto jpeg_node = std::make_shared<video_pipeline::graph::JpegSaveNode>("image_result", out_dir, 0.0);

    video_pipeline::graph::LinkNode(read_node, infer_node);
    video_pipeline::graph::LinkNode(infer_node, draw_node);
    video_pipeline::graph::LinkNode(draw_node, jpeg_node);

    jpeg_node->Start();
    draw_node->Start();
    infer_node->Start();
    read_node->Start();

    while (read_node->is_running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    read_node->Stop();
    std::this_thread::sleep_for(std::chrono::seconds(3));
    infer_node->Stop();
    draw_node->Stop();
    jpeg_node->Stop();
    trt_instance->stop();

    int count = 0;
    for (auto &entry : std::filesystem::directory_iterator(out_dir, ec)) {
        if (entry.path().extension() == ".jpg") {
            ++count;
        }
    }
    std::cout << "saved " << count << " jpg file(s) to " << out_dir << std::endl;
    return count > 0 ? 0 : -1;
}
