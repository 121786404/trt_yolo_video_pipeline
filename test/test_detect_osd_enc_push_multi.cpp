// N-1-M: N路解码 → 1个推理实例 → M路编码（M≤N，前M路有输出，其余只推理不编码）
// 用法: ./test_yolo_detect_multi <dec_num> <enc_num> <input> <output_prefix> <engine> <labels>
// 示例: ./test_yolo_detect_multi 36 12 resource/test_video/car_test_1080p.mp4 output/test_detect_osd_enc_push_multi/multi_out_ \
//           resource/models/yolo/yolov8/yolov8s.640x352.dynamic_b32.engine resource/labels/coco.labels
// 兼容旧用法（仅传 dec_num，enc_num=dec_num）:
//   ./test_yolo_detect_multi 4 resource/test_video/car_test_1080p.mp4 output/test_detect_osd_enc_push_multi/multi_out_ <engine> <labels>

#include "support/node/FpsCountNode.h"
#include "graph/infer/core/MultipleInferenceInstances.h"
#include "support/pipeline/YoloDetectPipeline.h"
#include "graph/infer/trt/YoloInfer.h"
#include "utils/SignalHandler.h"

extern "C" {
#include <libavcodec/avcodec.h>
}

#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    video_pipeline::utils::installTerminationSignalHandlers();
    // 解析参数：若 argv[2] 是纯数字则认为是新格式（dec enc input ...），否则旧格式（dec input ...）
    int         dec_num, enc_num;
    std::string input_stream_url, output_prefix, model_path, label_path;

    auto is_number = [](const std::string &s) {
        return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
    };

    if (argc > 2 && is_number(argv[2])) {
        // 新格式: dec_num enc_num input output_prefix engine labels
        dec_num          = argc > 1 ? std::stoi(argv[1]) : 36;
        enc_num          = argc > 2 ? std::stoi(argv[2]) : 12;
        input_stream_url = argc > 3 ? argv[3] : "resource/test_video/car_test_1080p.mp4";
        output_prefix    = argc > 4 ? argv[4] : "output/test_detect_osd_enc_push_multi/multi_out_";
        model_path       = argc > 5 ? argv[5] : "resource/models/yolo/yolov8/yolov8s.640x352.dynamic_b32.engine";
        label_path       = argc > 6 ? argv[6] : "resource/labels/coco.labels";
    } else {
        // 旧格式: dec_num input output_prefix engine labels（enc_num = dec_num）
        dec_num          = argc > 1 ? std::stoi(argv[1]) : 4;
        enc_num          = dec_num;
        input_stream_url = argc > 2 ? argv[2] : "resource/test_video/car_test_1080p.mp4";
        output_prefix    = argc > 3 ? argv[3] : "output/test_detect_osd_enc_push_multi/multi_out_";
        model_path       = argc > 4 ? argv[4] : "resource/models/yolo/yolov8/yolov8s.640x352.dynamic_b32.engine";
        label_path       = argc > 5 ? argv[5] : "resource/labels/coco.labels";
    }

    if (enc_num > dec_num) enc_num = dec_num;
    std::cout << "N-1-M: dec=" << dec_num << " enc=" << enc_num << std::endl;

    bool output_is_stream = output_prefix.find("rtsp://") != std::string::npos ||
                            output_prefix.find("rtmp://") != std::string::npos;
    if (!output_is_stream) {
        auto parent = std::filesystem::path(output_prefix).parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
    }

    int   max_batch_size   = 32;
    float config_threshold = 0.25;
    float nms_threshold    = 0.5;

    std::vector<int> device_list{0};  // 单卡单实例

    auto trt_instance =
        std::make_shared<video_pipeline::infer::MultipleInferenceInstances<video_pipeline::infer::YoloInfer>>(
            "trt_instance", device_list, model_path, label_path, config_threshold,
            nms_threshold, max_batch_size);
    if (!trt_instance->init()) {
        std::cout << "init failed" << std::endl;
        return -1;
    }

#ifdef ENABLE_BENCH_STATS
    auto t_start = std::chrono::steady_clock::now();
#endif

    std::vector<std::shared_ptr<video_pipeline::graph::YoloDetectPipeline>> pipeline_list;
    for (int i = 0; i < dec_num; i++) {
        // 前 enc_num 路有输出（编码），其余传空串（只推理，不编码）
        // RTSP/RTMP：URL 后直接拼流编号，无扩展名；mp4→.mp4；否则→.flv
        bool is_stream = output_prefix.find("rtsp://") != std::string::npos ||
                         output_prefix.find("rtmp://") != std::string::npos;
        std::string ext = is_stream ? "" :
                          (output_prefix.find("mp4") != std::string::npos ? ".mp4" : ".flv");
        std::string out_url = (i < enc_num) ? (output_prefix + std::to_string(i) + ext) : "";
        auto pipeline = std::make_shared<video_pipeline::graph::YoloDetectPipeline>(
            "pipeline_" + std::to_string(i),
            input_stream_url,
            out_url,
            trt_instance);
        pipeline->SetOutputCodecId(AV_CODEC_ID_H264);
        pipeline->Start();
        pipeline_list.push_back(pipeline);
    }

    for (auto &p : pipeline_list) p->Wait();

#ifdef ENABLE_BENCH_STATS
    double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();
    long inferred = video_pipeline::graph::g_inferred.load();
    long dropped  = video_pipeline::graph::g_dropped.load();
    long total    = inferred + dropped;
    std::cout << "\n========== 吞吐统计 ==========\n"
              << "  dec=" << dec_num << "  enc=" << enc_num << "\n"
              << "  elapsed   : " << elapsed << " s\n"
              << "  inferred  : " << inferred << " frames\n"
              << "  dropped   : " << dropped  << " frames\n"
              << "  total_fps : " << total    / elapsed << " fps  (解码+推理)\n"
              << "  infer_fps : " << inferred / elapsed << " fps  (到达 sink)\n"
              << "==============================\n";
#endif
}
