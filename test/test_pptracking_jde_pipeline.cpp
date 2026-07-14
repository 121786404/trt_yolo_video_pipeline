// PP-Tracking JDE/FairMOT pipeline corresponding to:
// https://github.com/PaddlePaddle/PaddleDetection/tree/release/2.9/deploy/pptracking/python#1-FairMOT模型导出和预测
//
// Default pipeline:
//   hardware decode(NV12) -> FairMotInfer -> JDETracker -> cuOSD(NV12) -> IxEncoder -> MP4.
// Software decode and sequential soft/hardware comparison remain available through mode=sw|both.
//
// Usage:
//   ./test_pptracking_jde_pipeline <streams> <input|input_dir|comma_inputs>
//       <output_prefix> <fairmot_engine> <labels> [max_batch] [infer_interval] [max_frames]
//       [mode=hw|sw|both]

#include "graph/node/FFmpegOutputNode.h"
#include "graph/node/FFmpegReadNode.h"
#include "graph/node/ImageDrawNode.h"
#include "graph/data/ControlData.h"
#include "graph/runtime/Pipeline.h"
#include "graph/infer/core/Infer.h"
#include "graph/node/TrackNode.h"
#include "graph/infer/trt/FairMotInfer.h"
#include "graph/node/FairMotInferNode.h"
#include "utils/SignalHandler.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

bool is_video_file(const std::filesystem::path &path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return ext == ".mp4" || ext == ".mkv" || ext == ".avi" || ext == ".mov" ||
           ext == ".h264" || ext == ".h265";
}

std::vector<std::string> parse_input_urls(const std::string &input, int streams) {
    std::vector<std::string> urls;
    if (input.find(',') != std::string::npos) {
        std::stringstream ss(input);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                urls.push_back(item);
            }
        }
    } else if (std::filesystem::is_directory(input)) {
        for (const auto &entry : std::filesystem::recursive_directory_iterator(input)) {
            if (entry.is_regular_file() && is_video_file(entry.path())) {
                urls.push_back(entry.path().string());
            }
        }
        std::sort(urls.begin(), urls.end());
    } else {
        urls.push_back(input);
    }
    std::vector<std::string> selected;
    if (urls.empty()) {
        return selected;
    }
    for (int i = 0; i < streams; ++i) selected.push_back(urls[i % urls.size()]);
    return selected;
}

std::map<int, std::string> load_labels(const std::string &path) {
    std::ifstream in(path);
    std::map<int, std::string> labels;
    std::string line;
    int id = 0;
    while (std::getline(in, line)) {
        if (!line.empty()) {
            labels[id] = line;
        }
        ++id;
    }
    return labels;
}

class FrameLimitNode : public video_pipeline::graph::Node {
public:
    FrameLimitNode(std::string name, video_pipeline::graph::Node::ptr source, int max_frames)
        : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::MID_NODE),
          m_source(std::move(source)),
          m_max_frames(max_frames) {}

private:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override {
        if (m_max_frames <= 0) {
            return data;
        }
        if (m_count >= m_max_frames) {
            return nullptr;
        }
        ++m_count;
        if (m_count >= m_max_frames && m_source && !m_stop_requested) {
            m_stop_requested = true;
            // 与 gst_task_stop() 一致：这里只请求源任务停止，join 由 pipeline
            // 控制线程统一执行，避免从 streaming thread 改变 pipeline 状态。
            m_source->StopTask();
            send_output_data(data);
            auto eos = std::make_shared<video_pipeline::graph::ControlData>(video_pipeline::graph::ControlType::EOS);
            eos->data_name = getName();
            send_output_data(eos);
            return nullptr;
        }
        return data;
    }

    video_pipeline::graph::Node::ptr m_source;
    int m_max_frames = 0;
    int m_count = 0;
    bool m_stop_requested = false;
};

class EosCollector {
public:
    explicit EosCollector(size_t expected_sinks) : m_expected_sinks(expected_sinks) {}

    void post_eos() {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_eos_sinks < m_expected_sinks) {
            ++m_eos_sinks;
        }
        if (m_eos_sinks == m_expected_sinks) {
            m_cv.notify_all();
        }
    }

    bool wait_eos_for(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout,
                             [this] { return m_eos_sinks == m_expected_sinks; });
    }

private:
    size_t                  m_expected_sinks = 0;
    size_t                  m_eos_sinks      = 0;
    std::mutex              m_mutex;
    std::condition_variable m_cv;
};

class EosSinkNode : public video_pipeline::graph::Node {
public:
    EosSinkNode(std::string name, std::shared_ptr<EosCollector> eos_collector)
        : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::DES_NODE),
          m_eos_collector(std::move(eos_collector)) {}

private:
    video_pipeline::graph::BaseData::ptr sink_event(video_pipeline::graph::BaseData::ptr event) override {
        auto control = std::dynamic_pointer_cast<video_pipeline::graph::ControlData>(event);
        if (control && control->get_control_type() == video_pipeline::graph::ControlType::EOS &&
            m_eos_collector) {
            m_eos_collector->post_eos();
        }
        return nullptr;
    }

    std::shared_ptr<EosCollector> m_eos_collector;
};

struct PPTrackingJDEConfig {
    std::vector<std::string> input_urls;
    std::vector<std::string> output_urls;
    video_pipeline::infer::Infer::ptr fairmot;
    video_pipeline::graph::TrackNodeConfig track_config;
    std::map<int, std::string> class_names;
    int infer_interval = 1;
    int max_frames_per_stream = 0;
    int output_fps = 25;
    int output_bitrate = 2 * 1024 * 1024;
    bool use_hw_decode = true;
    video_pipeline::graph::FFmpegReadOutputFormat read_output_format = video_pipeline::graph::FFmpegReadOutputFormat::NV12;
    video_pipeline::graph::FFmpegEncodeMode encode_mode = video_pipeline::graph::FFmpegEncodeMode::Hardware;
};

class PPTrackingJDEPipeline : public video_pipeline::graph::Pipeline {
public:
    PPTrackingJDEPipeline(std::string name, PPTrackingJDEConfig config)
        : Pipeline(std::move(name)),
          m_config(std::move(config)),
          m_eos_collector(std::make_shared<EosCollector>(m_config.input_urls.size())) {}

    ~PPTrackingJDEPipeline() override {
        Stop();
    }

    void Stop() override {
        if (m_config.fairmot) {
            m_config.fairmot->stop_accepting();
        }
        video_pipeline::graph::Pipeline::Stop();
        if (m_config.fairmot) {
            m_config.fairmot->stop();
        }
    }

    void WaitEos() {
        while (!video_pipeline::utils::terminationRequested() &&
               !m_eos_collector->wait_eos_for(std::chrono::milliseconds(100))) {
        }
        Stop();
    }

    bool Init() override {
        if (m_initialized) {
            return true;
        }
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_config.fairmot) {
            return false;
        }
        if (m_config.output_urls.size() < m_config.input_urls.size()) {
            m_config.output_urls.resize(m_config.input_urls.size());
        }

        for (size_t i = 0; i < m_config.input_urls.size(); ++i) {
            auto read = std::make_shared<video_pipeline::graph::FFmpegReadNode>(
                "read_" + std::to_string(i), m_config.input_urls[i], m_config.use_hw_decode, false,
                m_config.read_output_format);
            ASSERT_INIT(read->Init());
            auto [input_w, input_h, fps, bitrate] = read->get_video_info();

            video_pipeline::graph::Node::ptr read_tail = read;
            if (m_config.max_frames_per_stream > 0) {
                auto limit = std::make_shared<FrameLimitNode>(
                    "frame_limit_" + std::to_string(i), read, m_config.max_frames_per_stream);
                video_pipeline::graph::LinkNode(
                    read_tail, limit, 4, video_pipeline::graph::BufferOverStrategy::BLOCK);
                m_nodes[limit->getName()] = limit;
                read_tail = limit;
            }

            auto infer_node = std::make_shared<video_pipeline::graph::FairMotInferNode>(
                "fairmot_interval_" + std::to_string(i), static_cast<int>(i),
                m_config.infer_interval, m_config.fairmot);
            auto track_node = std::make_shared<video_pipeline::graph::TrackNode>(
                "jde_track_" + std::to_string(i), m_config.track_config);
            auto draw = std::make_shared<video_pipeline::graph::ImageDrawNode>("draw_" + std::to_string(i));
            video_pipeline::graph::ImageDrawConfig draw_config;
            draw_config.show_track_id = true;
            draw_config.show_object_count = true;
            draw_config.show_class_count = true;
            draw_config.text_size = 12;
            draw_config.class_names = m_config.class_names;
            draw->set_config(draw_config);

            auto output = std::make_shared<video_pipeline::graph::FFmpegOutputNode>(
                "output_" + std::to_string(i), m_config.output_urls[i], input_w, input_h,
                AV_PIX_FMT_BGR24, input_w, input_h, AV_PIX_FMT_YUV420P,
                fps > 0 ? fps : m_config.output_fps,
                bitrate > 0 ? bitrate : m_config.output_bitrate,
                AV_CODEC_ID_HEVC, m_config.encode_mode);
            ASSERT_INIT(output->Init());
            auto eos_sink = std::make_shared<EosSinkNode>(
                "eos_sink_" + std::to_string(i), m_eos_collector);

            video_pipeline::graph::LinkNode(
                read_tail, infer_node, 4, video_pipeline::graph::BufferOverStrategy::BLOCK);
            video_pipeline::graph::LinkNode(
                infer_node, track_node, 4, video_pipeline::graph::BufferOverStrategy::BLOCK);
            video_pipeline::graph::LinkNode(
                track_node, draw, 4, video_pipeline::graph::BufferOverStrategy::BLOCK);
            video_pipeline::graph::LinkNode(
                draw, output, 4, video_pipeline::graph::BufferOverStrategy::BLOCK);
            video_pipeline::graph::LinkNode(
                output, eos_sink, 4, video_pipeline::graph::BufferOverStrategy::BLOCK);

            m_nodes[read->getName()] = read;
            m_nodes[infer_node->getName()] = infer_node;
            m_nodes[track_node->getName()] = track_node;
            m_nodes[draw->getName()] = draw;
            m_nodes[output->getName()] = output;
            m_nodes[eos_sink->getName()] = eos_sink;
        }

        m_initialized = true;
        return true;
    }

private:
    PPTrackingJDEConfig m_config;
    std::shared_ptr<EosCollector> m_eos_collector;
};

}  // namespace

int main(int argc, char **argv) {
    video_pipeline::utils::installTerminationSignalHandlers();
    int streams = argc > 1 ? std::stoi(argv[1]) : 8;
    std::string input = argc > 2 ? argv[2] : "resource/test_video/person.mp4";
    std::string output_prefix = argc > 3 ? argv[3] : "output/test_pptracking_jde_pipeline/fairmot_";
    std::string fairmot_engine = argc > 4 ? argv[4] :
        "resource/models/pptracking/fairmot_hrnetv2_w18_dlafpn_30e_576x320/"
        "fairmot_hrnetv2_w18_dlafpn_30e_576x320.dynamic_b32.fp16.engine";
    std::string labels = argc > 5 ? argv[5] : "resource/labels/fairmot_person.labels";
    int max_batch = argc > 6 ? std::stoi(argv[6]) : 1;
    int infer_interval = argc > 7 ? std::stoi(argv[7]) : 5;
    int max_frames = argc > 8 ? std::stoi(argv[8]) : 0;
    std::string mode = argc > 9 ? argv[9] : "hw";
    if (mode != "both" && mode != "sw" && mode != "hw") {
        std::cerr << "invalid mode: " << mode << " (expected both|sw|hw)" << std::endl;
        return -1;
    }

    auto input_urls = parse_input_urls(input, streams);
    if (input_urls.empty()) {
        std::cerr << "no input videos found: " << input << std::endl;
        return -1;
    }
    auto class_names = load_labels(labels);
    bool is_stream = output_prefix.find("rtsp://") != std::string::npos ||
                     output_prefix.find("rtmp://") != std::string::npos;
    if (!is_stream) {
        std::filesystem::create_directories(std::filesystem::path(output_prefix).parent_path());
    }

    auto run_pipeline = [&](const std::string &mode_name,
                            bool use_hw_decode,
                            video_pipeline::graph::FFmpegReadOutputFormat read_format,
                            video_pipeline::graph::FFmpegEncodeMode encode_mode) {
        video_pipeline::infer::FairMotConfig fairmot_config;
        fairmot_config.input_width = 576;
        fairmot_config.input_height = 320;
        fairmot_config.max_batch_size = std::max(1, max_batch);
        fairmot_config.max_objects = 500;
        fairmot_config.score_thresh = 0.4f;

        auto fairmot = std::make_shared<video_pipeline::infer::FairMotInfer>(
            "fairmot_jde_" + mode_name, 0, fairmot_engine, labels, fairmot_config);
        if (!fairmot->init()) {
            std::cerr << "init FairMOT failed for " << mode_name << std::endl;
            return false;
        }

        PPTrackingJDEConfig config;
        config.input_urls = input_urls;
        config.fairmot = fairmot;
        config.infer_interval = infer_interval;
        config.max_frames_per_stream = max_frames;
        config.use_hw_decode = use_hw_decode;
        config.read_output_format = read_format;
        config.encode_mode = encode_mode;
        config.class_names = class_names;
        for (size_t i = 0; i < input_urls.size(); ++i) {
            config.output_urls.push_back(output_prefix + mode_name + "_" + std::to_string(i) +
                                         (is_stream ? "" : ".mp4"));
        }

        config.track_config.type = video_pipeline::graph::TrackerType::JDETracker;
        config.track_config.jde.use_byte = false;
        config.track_config.jde.num_classes = static_cast<int>(class_names.size());
        config.track_config.jde.max_lost_frames = 0;
        config.track_config.jde.track_buffer = 30;
        config.track_config.jde.lambda = 0.98f;
        config.track_config.jde.det_thresh = 0.3f;
        config.track_config.jde.conf_thres = 0.4f;
        config.track_config.jde.low_conf_thres = 0.2f;
        config.track_config.jde.match_thres = 0.8f;
        config.track_config.jde.first_match_thresh = 0.4f;
        config.track_config.jde.second_match_thresh = 0.5f;
        config.track_config.jde.unconfirmed_match_thresh = 0.7f;
        config.track_config.jde.duplicate_iou_thresh = 0.15f;
        config.track_config.jde.smooth_alpha = 0.9f;
        config.track_config.jde.min_box_area = 200.f;
        config.track_config.jde.vertical_ratio = 1.6f;

        auto pipeline = std::make_shared<PPTrackingJDEPipeline>(
            "pptracking_jde_" + mode_name, std::move(config));
        pipeline->Start();
        pipeline->WaitEos();
        return true;
    };

    if ((mode == "both" || mode == "sw") &&
        !run_pipeline("sw", false, video_pipeline::graph::FFmpegReadOutputFormat::BGR,
                      video_pipeline::graph::FFmpegEncodeMode::Software)) return -1;
    if (video_pipeline::utils::terminationRequested()) {
        return 0;
    }
    if ((mode == "both" || mode == "hw") &&
        !run_pipeline("hw", true, video_pipeline::graph::FFmpegReadOutputFormat::NV12,
                      video_pipeline::graph::FFmpegEncodeMode::Hardware)) return -1;
    return 0;
}
