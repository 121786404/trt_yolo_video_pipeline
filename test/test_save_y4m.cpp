#include "graph/node/FFmpegReadNode.h"
#include "graph/node/RawFrameOutputNode.h"
#include "graph/runtime/ProcessNode.h"
#include "utils/SignalHandler.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char **argv) {
    video_pipeline::utils::installTerminationSignalHandlers();
    int         stream_num = argc > 1 ? std::atoi(argv[1]) : 2;
    std::string input_url  = argc > 2 ? argv[2] : "resource/test_video/car_test_1080p.mp4";
    std::string out_prefix = argc > 3 ? argv[3] : "output/test_save_y4m/raw_frame_";
    int         max_frames = argc > 4 ? std::atoi(argv[4]) : 100;
    std::string decode_mode = argc > 5 ? argv[5] : "hw";
    bool        use_hw_decode = decode_mode == "hw";

    std::filesystem::create_directories(std::filesystem::path(out_prefix).parent_path());

    std::vector<video_pipeline::graph::FFmpegReadNode::ptr>    readers;
    std::vector<video_pipeline::graph::RawFrameOutputNode::ptr> writers;
    readers.reserve(stream_num);
    writers.reserve(stream_num);

    for (int i = 0; i < stream_num; ++i) {
        auto reader = std::make_shared<video_pipeline::graph::FFmpegReadNode>(
            "read_" + std::to_string(i), input_url, use_hw_decode, /*cycle=*/false);
        if (!reader->Init()) {
            std::cerr << "reader init failed" << std::endl;
            return -1;
        }

        auto [width, height, fps, bitrate] = reader->get_video_info();
        (void)bitrate;
        auto writer = std::make_shared<video_pipeline::graph::RawFrameOutputNode>(
            "y4m_" + std::to_string(i), out_prefix + std::to_string(i) + ".y4m",
            width, height, fps > 0 ? fps : 25, max_frames);
        if (!writer->Init()) {
            std::cerr << "writer init failed" << std::endl;
            return -1;
        }

        video_pipeline::graph::LinkNode(reader, writer);
        readers.push_back(reader);
        writers.push_back(writer);
    }

    for (auto &writer : writers) {
        writer->Start();
    }
    for (auto &reader : readers) {
        reader->Start();
    }

    while (!video_pipeline::utils::terminationRequested()) {
        bool any_running = false;
        for (auto &reader : readers) {
            if (reader->is_running()) {
                any_running = true;
                break;
            }
        }
        if (!any_running) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    for (auto &reader : readers) {
        reader->Stop();
    }
    if (!video_pipeline::utils::terminationRequested()) {
        std::this_thread::sleep_for(std::chrono::seconds(5));
    }
    for (auto &writer : writers) {
        writer->Stop();
    }

    std::cout << "saved y4m streams=" << stream_num << " decode=" << decode_mode
              << " prefix=" << out_prefix << std::endl;
    return 0;
}
