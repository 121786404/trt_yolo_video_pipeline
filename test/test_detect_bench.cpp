//
// 吞吐基准：单卡(device 0) 跑 N 路视频解码 + yolov8s 检测，不画框、不编码。
//
// 注意：吞吐/丢帧统计默认【不编译】(每路 fps、全局丢帧率)。要看数据须打开【全局】宏
// ENABLE_BENCH_STATS 重新编译(见 CMakeLists 中被注释的 add_compile_definitions)。
// 否则本程序仅静默跑流水线，回车退出。
//
// 用法: ./test_bench_detect [stream_num=96] [instance_num=1] [video] [engine]
//   stream_num   : 视频路数(默认 96)
//   instance_num : 推理实例数(都在 GPU0，默认 1)
//
// 基准结论(单张 A40, 720p, yolov8s 640x352 静态 batch=32, fp16)：~2196 fps(算力上限 2721
// 的 81%)。关键优化：① 修 BLOCK 队列死锁；② 每实例独立 CUDA stream；③ GpuAllocator 使用
// cudaMallocAsync(默认池+release阈值MAX) 消除每帧分配的设备级同步 + NV12 稳定指针复用池；
// ④ 静态 batch=32 + 攒批(get_input_datas 等到攒满再推) + 【单实例】。
//   单实例反而比多实例快：多实例多线程抢同一 primary context 的发核锁(nsys 显示 cuLaunchKernel
//   81% 阻塞)，单实例无争用、batch 又被攒满，直接冲到算力上限。CUDA Graph 在此无收益(发核串行
//   是多实例才有的问题)，已不用。
//
#include "support/node/FpsCountNode.h"  // 全局 g_inferred / g_dropped
#include "graph/infer/core/MultipleInferenceInstances.h"
#include "support/pipeline/YoloDetectBenchPipeline.h"
#include "graph/infer/trt/YoloInfer.h"
#include "utils/SignalHandler.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char **argv) {
    video_pipeline::utils::installTerminationSignalHandlers();
    int         stream_num   = argc > 1 ? std::atoi(argv[1]) : 96;
    int         instance_num = argc > 2 ? std::atoi(argv[2]) : 1;
    std::string input_url    = argc > 3 ? argv[3] : "resource/test_video/car_test_1080p.mp4";
    // 默认用【静态 batch=32】引擎。需先用 trtexec 以 min=opt=max=32x3x352x640 转出。
    std::string model_path = argc > 4 ? argv[4] : "resource/models/yolo/yolov8/yolov8s.640x352.dynamic_b32.engine";
    std::string label_path = "resource/labels/coco.labels";

    int   max_batch_size   = 32;
    float config_threshold = 0.25;
    float nms_threshold    = 0.5;

    // 单卡：所有推理实例都在 device 0（绝不跨卡）。
    std::vector<int> device_list(instance_num, 0);

    auto trt_instance =
        std::make_shared<video_pipeline::infer::MultipleInferenceInstances<video_pipeline::infer::YoloInfer>>(
            "bench_inst", device_list, model_path, label_path, config_threshold,
            nms_threshold, max_batch_size);
    if (!trt_instance->init()) {
        std::cout << "init failed" << std::endl;
        return -1;
    }

    std::cout << "==== 基准: " << stream_num << " 路 / " << instance_num
              << " 个推理实例(GPU0) / " << model_path << " ====" << std::endl;

    std::vector<video_pipeline::graph::YoloDetectBenchPipeline::ptr> pipes;
    pipes.reserve(stream_num);
    for (int i = 0; i < stream_num; ++i) {
        auto p = std::make_shared<video_pipeline::graph::YoloDetectBenchPipeline>(
            "path_" + std::to_string(i), input_url, trt_instance);
        p->Start();
        pipes.push_back(p);
    }

    std::cout << stream_num << " 路已启动。Ctrl-C 结束。" << std::endl;

#ifdef ENABLE_BENCH_STATS
    // 监控线程：每 2s 打印全局 解码/推理完成/丢帧 —— 判断瓶颈(默认不编译)。
    // 丢帧率高 = 推理跟不上(推理瓶颈)；丢帧≈0 = 推理消化得了(解码瓶颈)。
    std::atomic<bool> running{true};
    std::thread       monitor([&running]() {
        long prev_inf = 0, prev_drop = 0;
        while (running.load()) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            long inf = video_pipeline::graph::g_inferred.load(), drop = video_pipeline::graph::g_dropped.load();
            long d_inf = inf - prev_inf, d_drop = drop - prev_drop;
            prev_inf = inf;
            prev_drop = drop;
            long decoded = d_inf + d_drop;
            std::printf("[全局/2s] 解码=%ld  推理完成=%ld  丢帧=%ld  丢帧率=%.1f%%  "
                        "(解码fps=%.0f 推理fps=%.0f)\n",
                        decoded, d_inf, d_drop, decoded ? 100.0 * d_drop / decoded : 0.0,
                        decoded / 2.0, d_inf / 2.0);
            std::fflush(stdout);
        }
    });
#endif

    video_pipeline::utils::waitForTerminationSignal();

#ifdef ENABLE_BENCH_STATS
    running = false;
    monitor.join();
#endif
    for (auto &pipe : pipes) {
        pipe->Stop();
    }
    return 0;
}
