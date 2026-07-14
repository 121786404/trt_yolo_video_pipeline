//
// 纯转码用例(无推理)：N 路 拉流 → 硬件解码(可选硬件缩放) → 硬件重编码(H264/H265) → 写 MP4。
// 链路：FFmpegReadNode(NVDEC/IxDecoder) → FFmpegOutputNode(NVENC/IxEncoder + mp4 muxer)。
// 全程 GPU NV12，解码缩放由 set_decode_target 走硬件(Ix scaleDown / Nv ulTargetWidth)。
//
// 用法: ./test_transcode [stream_num=40] [input] [out_prefix] [codec=h265] [WxH=832x480]
//   stream_num : 转码路数(默认 40，单卡 VPU 编码上限实测 44 路)
//   input      : 输入视频(默认 1080P H264 car_test_1080p.mp4)
//   out_prefix : 输出前缀，实际写 <prefix><i>.mp4(默认 output/test_transcode/transcode_)
//   codec      : 输出编码 h264 / h265(默认 h265)
//   WxH        : 解码硬件缩放输出尺寸，0 = 不缩放(默认 832x480，宽自动 64 对齐)
//
// 默认即为：40 路 1080P H264 → 40 路 480P H265(各路 ~33fps，合计 ~1330fps)
//   ./test_transcode
//
#include "graph/node/FFmpegOutputNode.h"
#include "graph/node/FFmpegReadNode.h"
#include "support/node/FpsCountNode.h"
#include "graph/runtime/ProcessNode.h"
#include "utils/SignalHandler.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/pixfmt.h>
}

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char **argv) {
    video_pipeline::utils::installTerminationSignalHandlers();
    int         stream_num = argc > 1 ? std::atoi(argv[1]) : 40;
    std::string input_url  = argc > 2 ? argv[2] : "resource/test_video/car_test_1080p.mp4";
    std::string out_prefix = argc > 3 ? argv[3] : "output/test_transcode/transcode_";
    std::string codec_str  = argc > 4 ? argv[4] : "h265";
    std::string scale_str  = argc > 5 ? argv[5] : "832x480";
    std::string decode_str = argc > 6 ? argv[6] : "hw";
    bool        use_hw_decode = decode_str != "sw";

    std::filesystem::create_directories(std::filesystem::path(out_prefix).parent_path());

    AVCodecID codec_id =
        (codec_str == "h265" || codec_str == "hevc") ? AV_CODEC_ID_HEVC : AV_CODEC_ID_H264;

    // 解析缩放尺寸(0 或 "0" 表示不缩放，输出 = 源分辨率)
    int target_w = 0, target_h = 0;
    if (scale_str != "0" && sscanf(scale_str.c_str(), "%dx%d", &target_w, &target_h) != 2) {
        target_w = target_h = 0;
    }

    // Corex VPU 缩放器会把输出宽度【向上对齐到 64 的倍数】，若请求宽非 64 倍数，解码实际
    // 输出宽 ≠ 请求宽，而编码器仍按请求宽配置 → 尺寸不符 → 静默生成坏文件(0 字节/SPS 缺失)。
    // 故这里预先把宽对齐到 64，保证 解码输出宽 == 编码配置宽。高度无 64 约束，仅对齐到 2。
    if (target_w > 0) {
        int aligned_w = (target_w + 63) / 64 * 64;
        int aligned_h = (target_h + 1) / 2 * 2;
        if (aligned_w != target_w)
            std::cerr << "缩放宽 " << target_w << " 非 64 倍数，已对齐到 " << aligned_w
                      << "(Corex VPU 缩放宽必须 64 对齐，否则输出损坏)" << std::endl;
        target_w = aligned_w;
        target_h = aligned_h;
    }

    std::cout << "转码: " << stream_num << " 路  输入=" << input_url
              << "  输出编码=" << (codec_id == AV_CODEC_ID_HEVC ? "H265" : "H264")
              << "  缩放=" << (target_w > 0 ? scale_str : std::string("不缩放"))
              << "  解码=" << (use_hw_decode ? "硬件" : "软件") << std::endl;

    // 每路一对 读取/输出 节点 + 一个 fps sink(挂在 output 之后，统计每路实际编码出的帧率)
    std::vector<video_pipeline::graph::FFmpegReadNode::ptr>   readers;
    std::vector<video_pipeline::graph::FFmpegOutputNode::ptr> outputs;
    std::vector<video_pipeline::graph::FpsCountNode::ptr>     fps_nodes;
    readers.reserve(stream_num);
    outputs.reserve(stream_num);
    fps_nodes.reserve(stream_num);

    for (int i = 0; i < stream_num; ++i) {
        auto read_node = std::make_shared<video_pipeline::graph::FFmpegReadNode>(
            "read_" + std::to_string(i), input_url, use_hw_decode, /*cycle=*/false);
        if (use_hw_decode && target_w > 0)
            read_node->set_decode_target(target_w, target_h);  // 解码端硬件缩放
        if (!read_node->Init()) {
            std::cerr << "read_" << i << " init 失败" << std::endl;
            return -1;
        }

        auto [src_w, src_h, fps, bitrate] = read_node->get_video_info();
        // 编码尺寸：缩放则用目标尺寸，否则用源尺寸(NVENC 直接编码解码出的 NV12，无再缩放)
        int enc_w = (use_hw_decode && target_w > 0) ? target_w : src_w;
        int enc_h = (use_hw_decode && target_h > 0) ? target_h : src_h;

        std::string out_url = out_prefix + std::to_string(i) + ".mp4";
        auto        output_node = std::make_shared<video_pipeline::graph::FFmpegOutputNode>(
            "out_" + std::to_string(i), out_url, enc_w, enc_h, AV_PIX_FMT_BGR24, enc_w, enc_h,
            AV_PIX_FMT_YUV420P, fps > 0 ? fps : 25, bitrate, codec_id);
        if (!output_node->Init()) {
            std::cerr << "out_" << i << " init 失败" << std::endl;
            return -1;
        }

        // fps sink：output 编码后把帧转发给它，按节点名每 2s 打印该路 fps(需 ENABLE_BENCH_STATS)
        auto fps_node = std::make_shared<video_pipeline::graph::FpsCountNode>("fps_" + std::to_string(i));

        video_pipeline::graph::LinkNode(read_node, output_node);
        video_pipeline::graph::LinkNode(output_node, fps_node);
        readers.push_back(read_node);
        outputs.push_back(output_node);
        fps_nodes.push_back(fps_node);
    }

    // 启动顺序：sink → output → read(源最后)，避免源出帧时下游还没就绪
    for (auto &f : fps_nodes)
        f->Start();
    for (auto &o : outputs)
        o->Start();
    for (auto &r : readers)
        r->Start();

    std::cout << stream_num << " 路转码已启动，等待全部读完..." << std::endl;
    auto t0 = std::chrono::steady_clock::now();

    // 等所有源节点读到 EOF(cycle=false 时 m_run 自动置 false)
    while (!video_pipeline::utils::terminationRequested()) {
        bool any_running = false;
        for (auto &r : readers) {
            if (r->is_running()) {
                any_running = true;
                break;
            }
        }
        if (!any_running)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    // 停止下游：清队列、唤醒阻塞 worker、join 线程，并触发 OutputNode 析构冲刷尾帧写 trailer
    for (auto &r : readers)
        r->Stop();
    for (auto &o : outputs)
        o->Stop();
    for (auto &f : fps_nodes)
        f->Stop();

    auto secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "转码完成，用时 " << secs << "s，输出: " << out_prefix << "0.mp4 .. "
              << out_prefix << (stream_num - 1) << ".mp4" << std::endl;
    return 0;
}
