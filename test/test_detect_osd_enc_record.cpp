//
// Created by jin_l on 2024/4/15.
//

#include "graph/infer/core/MultipleInferenceInstances.h"
#include "graph/data/Mp4RecordControlData.h"
#include "support/pipeline/YoloDetectPipeline.h"
#include "graph/infer/trt/YoloInfer.h"
#include "utils/SignalHandler.h"

#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    video_pipeline::utils::installTerminationSignalHandlers();
    std::string input_stream_url  = argc > 1 ? argv[1] : "resource/test_video/car_test_1080p.mp4";
    std::string output_stream_url = argc > 2 ? argv[2] : "output/test_detect_osd_enc_record/record_out.flv";
    std::string model_path        = argc > 3 ? argv[3] : "resource/models/yolo/yolov8/yolov8s.640x352.dynamic_b32.engine";
    std::string label_path        = argc > 4 ? argv[4] : "resource/labels/coco.labels";
    std::filesystem::create_directories("output/test_detect_osd_enc_record");
    int         max_batch_size    = 32;    // 最大batch数
    float       config_threshold  = 0.25;  // 检测阈值
    float       nms_threshold     = 0.5;   // nms阈值

    // 模型实例数量列表，每个元素代表该实例在哪张卡上。统一单卡(都在 device 0)，不要跨卡。
    std::vector<int> device_list{0};

    // 创建多卡多实例推理对象
    auto trt_instance =
        std::make_shared<video_pipeline::infer::MultipleInferenceInstances<video_pipeline::infer::YoloInfer>>(
            "trt_instance", device_list, model_path, label_path, config_threshold,
            nms_threshold, max_batch_size);
    if (!trt_instance->init()) {
        std::cout << "init failed" << std::endl;
        return -1;
    }

    // 创建处理pipeline
    auto pipeline = std::make_shared<video_pipeline::graph::YoloDetectPipeline>(
        "test_pipeline", input_stream_url, output_stream_url, trt_instance);

    // 启动流水线
    pipeline->Start();

    video_pipeline::record::RecordConfig record_config;
    record_config.record_type = video_pipeline::record::RecordType::VIDEO_RECORD;  // 录制类型 mp4视频
    record_config.file_name   = "test.record.mp4";                 // 录制文件名
    record_config.save_path   = "output/test_detect_osd_enc_record/";                              // 录制文件保存路径
    record_config.duration    = 2;                                // 录制时长 60s
    // 源/目标宽高需与源视频一致。从 pipeline 自动读取真实分辨率(Start 后有效)，不再手写死，
    // 这样换任意分辨率的视频都无需改代码。
    int src_w = 0, src_h = 0;
    pipeline->get_source_resolution(src_w, src_h);
    record_config.src_width  = src_w;  // 源视频宽
    record_config.src_height = src_h;  // 源视频高
    record_config.dst_width  = src_w;  // 目标宽(与源一致)
    record_config.dst_height = src_h;  // 目标高

    // 向流水线中添加录制任务
    pipeline->add_record_task(std::make_shared<video_pipeline::graph::Mp4RecordControlData>(record_config));

    video_pipeline::utils::waitForTerminationSignal();
    pipeline->Stop();
    return 0;
}
