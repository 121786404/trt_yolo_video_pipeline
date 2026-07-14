// DeepSORT SDE pipeline:
// decode -> PPYOLOE/YoloInfer detector -> ROI ReID -> DeepSORT -> OSD -> encode.
//
// Usage:
//   ./test_pptracking_deepsort_pipeline <streams> <input|input_dir|comma_inputs> <output_prefix>
//       <det_engine> <labels> <reid_engine> [max_batch] [infer_interval] [max_frames] [use_hw_decode]
//       [vehicle_attr_engine] [plate_det_engine] [plate_rec_engine] [plate_dict]

#include "graph/node/FFmpegOutputNode.h"
#include "graph/node/FFmpegReadNode.h"
#include "graph/node/ImageDrawNode.h"
#include "graph/runtime/Pipeline.h"
#include "graph/infer/core/MultipleInferenceInstances.h"
#include "graph/node/RoiClassifierNode.h"
#include "graph/node/VehiclePlateNode.h"
#include "graph/infer/trt/RoiClassifierInfer.h"
#include "graph/infer/trt/RoiEmbeddingInfer.h"
#include "graph/infer/trt/VehiclePlateInfer.h"
#include "graph/node/TrackNode.h"
#include "graph/node/RoiEmbeddingNode.h"
#include "graph/infer/trt/YoloInfer.h"
#include "utils/SignalHandler.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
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
            if (!item.empty()) urls.push_back(item);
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
    if (urls.empty()) return selected;
    selected.reserve(streams);
    for (int i = 0; i < streams; ++i) selected.push_back(urls[i % urls.size()]);
    return selected;
}

std::map<int, std::string> load_labels(const std::string &path) {
    std::ifstream in(path);
    std::map<int, std::string> labels;
    std::string line;
    int id = 0;
    while (std::getline(in, line)) {
        if (!line.empty()) labels[id] = line;
        ++id;
    }
    return labels;
}

class IntervalInferNode : public video_pipeline::graph::Node {
public:
    IntervalInferNode(std::string name, int stream_id, int infer_interval, video_pipeline::infer::Infer::ptr infer)
        : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::MID_NODE),
          m_stream_id(stream_id),
          m_infer_interval(std::max(1, infer_interval)),
          m_infer(std::move(infer)) {}

private:
    static video_pipeline::graph::BaseData::ptr publish_detections(
        const video_pipeline::graph::BaseData::ptr &data, const DetectBoxArray &boxes) {
        if (!data) return nullptr;
        auto promise = std::make_shared<std::promise<DetectBoxArray>>();
        data->DETECTBOX_FUTURE = promise->get_future();
        data->DETECTBOX_PROMISE = promise;
        promise->set_value(boxes);
        return data;
    }

    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override {
        data->STREAM_ID = m_stream_id;
        if (data->FRAME_INDEX % m_infer_interval != 0) {
            // Paddle mot_sde_infer.py reuses the previous postprocessed
            // detections before running ReID again on the current frame.
            return publish_detections(data, m_previous_detections);
        }

        auto result = m_infer ? m_infer->commit(data) : data;
        if (!result) return nullptr;

        DetectBoxArray boxes;
        try {
            boxes = result->DETECTBOX_FUTURE.get();
        } catch (...) {
            boxes.clear();
        }
        m_previous_detections = boxes;
        return publish_detections(result, boxes);
    }

    int m_stream_id = 0;
    int m_infer_interval = 1;
    video_pipeline::infer::Infer::ptr m_infer;
    DetectBoxArray m_previous_detections;
};

class FrameLimitNode : public video_pipeline::graph::Node {
public:
    FrameLimitNode(std::string name, video_pipeline::graph::Node::ptr source, int max_frames)
        : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::MID_NODE),
          m_source(std::move(source)),
          m_max_frames(max_frames) {}

private:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override {
        if (m_max_frames <= 0) return data;
        if (m_count >= m_max_frames) return nullptr;
        ++m_count;
        if (m_count >= m_max_frames && m_source && !m_stop_requested) {
            m_stop_requested = true;
            m_source->StopTask();
        }
        return data;
    }

    video_pipeline::graph::Node::ptr m_source;
    int m_max_frames = 0;
    int m_count = 0;
    bool m_stop_requested = false;
};

struct DeepSORTPipelineConfig {
    std::vector<std::string> input_urls;
    std::vector<std::string> output_urls;
    video_pipeline::infer::Infer::ptr detector;
    video_pipeline::graph::RoiEmbeddingConfig reid_config;
    video_pipeline::graph::RoiClassifierConfig vehicle_attr_config;
    video_pipeline::graph::VehiclePlateConfig vehicle_plate_config;
    video_pipeline::graph::TrackNodeConfig track_config;
    std::map<int, std::string> class_names;
    int infer_interval = 1;
    int max_frames_per_stream = 0;
    int output_fps = 25;
    int output_bitrate = 2 * 1024 * 1024;
    bool use_hw_decode = true;
    int drain_after_eof_ms = 0;
};

class DeepSORTPipeline : public video_pipeline::graph::Pipeline {
public:
    DeepSORTPipeline(std::string name, DeepSORTPipelineConfig config)
        : Pipeline(std::move(name)), m_config(std::move(config)) {}

    ~DeepSORTPipeline() override {
        Stop();
    }

    void Stop() override {
        if (m_config.detector) {
            m_config.detector->stop_accepting();
        }
        if (m_vehicle_attr_infer) {
            m_vehicle_attr_infer->stop_accepting();
        }
        if (m_vehicle_plate_infer) {
            m_vehicle_plate_infer->stop_accepting();
        }
        video_pipeline::graph::Pipeline::Stop();
        if (m_config.detector) {
            m_config.detector->stop();
        }
        if (m_vehicle_attr_infer) {
            m_vehicle_attr_infer->stop();
        }
        if (m_vehicle_plate_infer) {
            m_vehicle_plate_infer->stop();
        }
    }

    void WaitDone() {
        while (!video_pipeline::utils::terminationRequested()) {
            bool src_running = false;
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                for (auto &node : m_nodes) {
                    if (node.second->getType() == video_pipeline::graph::NODE_TYPE::SRC_NODE &&
                        node.second->is_running()) {
                        src_running = true;
                        break;
                    }
                }
            }
            if (!src_running) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (m_config.drain_after_eof_ms > 0 && !video_pipeline::utils::terminationRequested()) {
            video_pipeline::utils::waitForTerminationSignalFor(
                std::chrono::milliseconds(m_config.drain_after_eof_ms));
        }
        Stop();
    }

    bool Init() override {
        if (m_initialized) return true;
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_config.detector) return false;
        if (m_config.output_urls.size() < m_config.input_urls.size()) {
            m_config.output_urls.resize(m_config.input_urls.size());
        }

        auto shared_reid_infer = std::make_shared<video_pipeline::graph::RoiEmbeddingInfer>(
            "reid_embedding", 0, m_config.reid_config);
        ASSERT_INIT(shared_reid_infer->init());
        if (!m_config.vehicle_attr_config.engine_path.empty()) {
            m_vehicle_attr_infer = std::make_shared<video_pipeline::graph::RoiClassifierInfer>(
                "vehicle_attribute", 0, m_config.vehicle_attr_config);
            ASSERT_INIT(m_vehicle_attr_infer->init());
        }
        if (!m_config.vehicle_plate_config.det_engine_path.empty() &&
            !m_config.vehicle_plate_config.rec_engine_path.empty() &&
            !m_config.vehicle_plate_config.word_dict_path.empty()) {
            m_vehicle_plate_infer = std::make_shared<video_pipeline::graph::VehiclePlateInfer>(
                "vehicle_plate", 0, m_config.vehicle_plate_config);
            ASSERT_INIT(m_vehicle_plate_infer->init());
        }

        for (size_t i = 0; i < m_config.input_urls.size(); ++i) {
            auto read = std::make_shared<video_pipeline::graph::FFmpegReadNode>(
                "read_" + std::to_string(i), m_config.input_urls[i], m_config.use_hw_decode, false,
                m_config.use_hw_decode ? video_pipeline::graph::FFmpegReadOutputFormat::NV12
                                       : video_pipeline::graph::FFmpegReadOutputFormat::BGR);
            ASSERT_INIT(read->Init());
            auto [input_w, input_h, fps, bitrate] = read->get_video_info();

            video_pipeline::graph::Node::ptr read_tail = read;
            if (m_config.max_frames_per_stream > 0) {
                auto limit = std::make_shared<FrameLimitNode>(
                    "frame_limit_" + std::to_string(i), read, m_config.max_frames_per_stream);
                video_pipeline::graph::LinkNode(read_tail, limit);
                m_nodes[limit->getName()] = limit;
                read_tail = limit;
            }

            auto infer_node = std::make_shared<IntervalInferNode>(
                "det_interval_" + std::to_string(i), static_cast<int>(i),
                m_config.infer_interval, m_config.detector);
            auto reid_node = std::make_shared<video_pipeline::graph::RoiEmbeddingNode>(
                "reid_" + std::to_string(i), shared_reid_infer);
            ASSERT_INIT(reid_node->Init());
            auto track_node_config = m_config.track_config;
            track_node_config.type = video_pipeline::graph::TrackerType::DeepSORTTracker;
            auto track_node = std::make_shared<video_pipeline::graph::TrackNode>(
                "track_" + std::to_string(i), track_node_config);
            auto attr_node = m_vehicle_attr_infer
                ? std::make_shared<video_pipeline::graph::RoiClassifierNode>(
                      "vehicle_attr_" + std::to_string(i), m_vehicle_attr_infer)
                : nullptr;
            if (attr_node) ASSERT_INIT(attr_node->Init());
            auto plate_node = m_vehicle_plate_infer
                ? std::make_shared<video_pipeline::graph::VehiclePlateNode>(
                      "vehicle_plate_" + std::to_string(i), m_vehicle_plate_infer)
                : nullptr;
            if (plate_node) ASSERT_INIT(plate_node->Init());
            auto draw = std::make_shared<video_pipeline::graph::ImageDrawNode>("draw_" + std::to_string(i));
            video_pipeline::graph::ImageDrawConfig draw_config;
            draw_config.show_track_id = true;
            draw_config.show_attributes = true;
            draw_config.show_object_count = true;
            draw_config.show_class_count = true;
            draw_config.text_size = 12;
            draw_config.count_class_ids = {0};
            draw_config.class_names = m_config.class_names;
            draw->set_config(draw_config);
            auto output = std::make_shared<video_pipeline::graph::FFmpegOutputNode>(
                "output_" + std::to_string(i), m_config.output_urls[i], input_w, input_h,
                AV_PIX_FMT_BGR24, input_w, input_h, AV_PIX_FMT_YUV420P,
                fps > 0 ? fps : m_config.output_fps,
                bitrate > 0 ? bitrate : m_config.output_bitrate,
                AV_CODEC_ID_HEVC,
                m_config.use_hw_decode ? video_pipeline::graph::FFmpegEncodeMode::Hardware
                                       : video_pipeline::graph::FFmpegEncodeMode::Software);
            ASSERT_INIT(output->Init());

            video_pipeline::graph::LinkNode(read_tail, infer_node);
            video_pipeline::graph::LinkNode(infer_node, reid_node);
            video_pipeline::graph::LinkNode(reid_node, track_node);
            video_pipeline::graph::Node::ptr box_tail = track_node;
            if (attr_node) {
                video_pipeline::graph::LinkNode(box_tail, attr_node);
                box_tail = attr_node;
            }
            if (plate_node) {
                video_pipeline::graph::LinkNode(box_tail, plate_node);
                box_tail = plate_node;
            }
            video_pipeline::graph::LinkNode(box_tail, draw);
            video_pipeline::graph::LinkNode(draw, output);

            m_nodes[read->getName()] = read;
            m_nodes[infer_node->getName()] = infer_node;
            m_nodes[reid_node->getName()] = reid_node;
            m_nodes[track_node->getName()] = track_node;
            if (attr_node) m_nodes[attr_node->getName()] = attr_node;
            if (plate_node) m_nodes[plate_node->getName()] = plate_node;
            m_nodes[draw->getName()] = draw;
            m_nodes[output->getName()] = output;
        }
        m_initialized = true;
        return true;
    }

private:
    DeepSORTPipelineConfig m_config;
    std::shared_ptr<video_pipeline::graph::RoiClassifierInfer> m_vehicle_attr_infer;
    std::shared_ptr<video_pipeline::graph::VehiclePlateInfer> m_vehicle_plate_infer;
};

}  // namespace

int main(int argc, char **argv) {
    video_pipeline::utils::installTerminationSignalHandlers();
    int streams = argc > 1 ? std::stoi(argv[1]) : 8;
    std::string input = argc > 2 ? argv[2] : "resource/test_video/bdd100k_demo.mp4";
    std::string output_prefix = argc > 3 ? argv[3] : "output/test_pptracking_deepsort_pipeline/deepsort_";
    std::string det_engine = argc > 4 ? argv[4] : "resource/models/ppvehicle/mot_ppyoloe_l_36e_ppvehicle/mot_ppyoloe_l_36e_ppvehicle.fullgraph.trtyolo.dynamic_b32.fp16.engine";
    std::string labels = argc > 5 ? argv[5] : "resource/labels/fairmot_vehicle.labels";
    std::string reid_engine = argc > 6 ? argv[6] : "resource/models/ppvehicle/deepsort_pplcnet_vehicle/deepsort_pplcnet_vehicle.dynamic_b50.fp16.engine";
    int max_batch = argc > 7 ? std::stoi(argv[7]) : 32;
    int infer_interval = argc > 8 ? std::stoi(argv[8]) : 5;
    int max_frames = argc > 9 ? std::stoi(argv[9]) : 0;
    bool use_hw_decode = argc > 10 ? std::stoi(argv[10]) != 0 : true;
    std::string attr_engine = argc > 11 ? argv[11] : "resource/models/ppvehicle/vehicle_attribute_model/vehicle_attribute_model.dynamic_b32.fp16.engine";
    std::string plate_det_engine = argc > 12 ? argv[12] : "resource/models/ppvehicle/plate_det/ch_PP-OCRv3_det.736x416.dynamic_b32.fp16.engine";
    std::string plate_rec_engine = argc > 13 ? argv[13] : "resource/models/ppvehicle/plate_rec/ch_PP-OCRv3_rec.dynamic_b6.fp16.engine";
    std::string plate_dict = argc > 14 ? argv[14] : "resource/labels/ppvehicle_plate_rec_word_dict.txt";

    std::vector<int> devices{0};
    // PPTracking Python 推理读取 infer_cfg.yml 后构造 Resize(interp=2)，对应 OpenCV INTER_CUBIC。
    auto detector = std::make_shared<video_pipeline::infer::MultipleInferenceInstances<video_pipeline::infer::YoloInfer>>(
        "ppyoloe_detector", devices, det_engine, labels, 0.5f, 0.5f, max_batch,
        video_pipeline::infer::YoloInfer::PreprocessMode::Stretch, 1.0f,
        video_pipeline::infer::YoloInfer::InterpolationFlags::INTER_CUBIC);
    if (!detector->init()) {
        std::cerr << "init detector failed" << std::endl;
        return -1;
    }

    DeepSORTPipelineConfig config;
    config.input_urls = parse_input_urls(input, streams);
    if (config.input_urls.empty()) {
        std::cerr << "no input videos found: " << input << std::endl;
        return -1;
    }
    bool is_stream = output_prefix.find("rtsp://") != std::string::npos ||
                     output_prefix.find("rtmp://") != std::string::npos;
    if (!is_stream) std::filesystem::create_directories(std::filesystem::path(output_prefix).parent_path());
    for (size_t i = 0; i < config.input_urls.size(); ++i) {
        config.output_urls.push_back(output_prefix + std::to_string(i) + (is_stream ? "" : ".mp4"));
    }
    config.detector = detector;
    config.infer_interval = infer_interval;
    config.max_frames_per_stream = max_frames;
    config.use_hw_decode = use_hw_decode;
    config.drain_after_eof_ms = max_frames > 0 ? std::max(1000, max_frames * 1000 / 25 + 1000) : 10000;
    config.class_names = load_labels(labels);

    config.reid_config.engine_path = reid_engine;
    config.reid_config.max_batch_size = 50;
    config.reid_config.max_rois = 50;
    config.reid_config.input_width = 64;
    config.reid_config.input_height = 192;
    config.reid_config.operate_on_class_ids = {0};

    config.vehicle_attr_config.engine_path = attr_engine;
    config.vehicle_attr_config.max_batch_size = 32;
    config.vehicle_attr_config.max_rois = 64;
    config.vehicle_attr_config.input_width = 256;
    config.vehicle_attr_config.input_height = 192;
    config.vehicle_attr_config.operate_on_class_ids = {0};
    config.vehicle_attr_config.color_threshold = 0.5f;
    config.vehicle_attr_config.type_threshold = 0.5f;
    config.vehicle_attr_config.attribute_ttl = 150;

    config.vehicle_plate_config.det_engine_path = plate_det_engine;
    config.vehicle_plate_config.rec_engine_path = plate_rec_engine;
    config.vehicle_plate_config.word_dict_path = plate_dict;
    config.vehicle_plate_config.operate_on_class_ids = {0};
    config.vehicle_plate_config.det_max_batch_size = 32;
    config.vehicle_plate_config.rec_max_batch_size = 6;
    config.vehicle_plate_config.max_rois = 64;
    config.vehicle_plate_config.plate_interval = 10;
    config.vehicle_plate_config.history_ttl = 150;

    config.track_config.type = video_pipeline::graph::TrackerType::DeepSORTTracker;
    config.track_config.deepsort.budget = 100;
    config.track_config.deepsort.max_age = 70;
    config.track_config.deepsort.n_init = 3;
    config.track_config.deepsort.matching_threshold = 0.2f;
    config.track_config.deepsort.max_iou_distance = 0.9f;
    config.track_config.deepsort.vertical_ratio = -1.f;

    auto pipeline = std::make_shared<DeepSORTPipeline>("pptracking_deepsort_pipeline", config);
    pipeline->Start();
    pipeline->WaitDone();
    return 0;
}
