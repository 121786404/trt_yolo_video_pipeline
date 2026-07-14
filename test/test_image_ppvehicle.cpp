//
// PP-Vehicle image demo:
// ImageDecodeNode software JPEG decode -> PP-YOLOE vehicle det -> vehicle attribute -> PP-OCRv3 plate det/rec.
// Paddle baseline command used for the same default image, run from /root/code/PaddleDetection
// with VEHICLE_ATTR enabled in deploy/pipeline/config/infer_cfg_ppvehicle.yml:
//   python deploy/pipeline/pipeline.py --config deploy/pipeline/config/infer_cfg_ppvehicle.yml --image_file=/root/code/trt_yolo_video_pipeline/resource/test_img/car_plate_720p.jpg
//
// Usage:
//   ./test_image_ppvehicle [--mode=bgr|nv12|both]
//       [--attr-resize=opencv|opencv_cuda_bilinear|opencv_cuda_cubic]
//       [image] [det_engine] [out_dir] [labels]
//       [attr_engine] [plate_det_engine] [plate_rec_engine] [plate_dict]
//

#include "graph/node/ImageDecodeNode.h"
#include "graph/runtime/ProcessNode.h"
#include "graph/infer/core/MultipleInferenceInstances.h"
#include "graph/infer/trt/RoiClassifierInfer.h"
#include "graph/node/RoiClassifierNode.h"
#include "graph/infer/trt/VehiclePlateInfer.h"
#include "graph/node/VehiclePlateNode.h"
#include "graph/infer/trt/YoloInfer.h"
#include "graph/node/YoloInferNode.h"
#include "support/DetectionBoxFormat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

enum class RunMode { BGR, NV12, Both };

struct RunResult {
    std::string    dump_path;
    DetectBoxArray boxes;
    int            frame_index = -1;
    int            stream_id   = -1;
    bool           done        = false;
    bool           ok          = true;
    std::string    error;
    std::mutex     mutex;
    std::condition_variable cv;
};

class ResultCollectNode : public video_pipeline::graph::Node {
public:
    ResultCollectNode(std::string name, std::shared_ptr<RunResult> result)
        : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::DES_NODE),
          m_result(std::move(result)) {}

private:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override {
        DetectBoxArray boxes;
        try {
            boxes = data->DETECTBOX_FUTURE.get();
        } catch (...) {
        }

        if (m_result && !m_result->dump_path.empty()) {
            std::ofstream dump(m_result->dump_path, std::ios::trunc);
            video_pipeline::utils::write_detect_boxes(dump, data->FRAME_INDEX, data->STREAM_ID, boxes);
        }

        if (m_result) {
            {
                std::lock_guard<std::mutex> lock(m_result->mutex);
                m_result->boxes       = boxes;
                m_result->frame_index = data->FRAME_INDEX;
                m_result->stream_id   = data->STREAM_ID;
                m_result->done        = true;
            }
            m_result->cv.notify_all();
        }
        return nullptr;
    }

    std::shared_ptr<RunResult> m_result;
};

struct TestConfig {
    std::string image_path;
    std::string det_engine;
    std::string out_dir;
    std::string labels;
    std::string attr_engine;
    std::string plate_det_engine;
    std::string plate_rec_engine;
    std::string plate_dict;
    video_pipeline::graph::RoiClassifierResizeMode attr_resize_mode = video_pipeline::graph::RoiClassifierResizeMode::OpenCV;
};

video_pipeline::graph::RoiClassifierConfig make_attr_config(const TestConfig &config) {
    video_pipeline::graph::RoiClassifierConfig attr_config;
    attr_config.engine_path           = config.attr_engine;
    attr_config.operate_on_class_ids  = {0};
    attr_config.max_batch_size        = 32;
    attr_config.max_rois              = 32;
    attr_config.input_width           = 256;
    attr_config.input_height          = 192;
    attr_config.attribute_ttl         = 1;
    attr_config.crop_expand_ratio     = 0.3f;
    attr_config.color_threshold       = 0.5f;
    attr_config.type_threshold        = 0.5f;
    attr_config.resize_mode           = config.attr_resize_mode;
    return attr_config;
}

video_pipeline::graph::VehiclePlateConfig make_plate_config(const TestConfig &config) {
    video_pipeline::graph::VehiclePlateConfig plate_config;
    plate_config.det_engine_path       = config.plate_det_engine;
    plate_config.rec_engine_path       = config.plate_rec_engine;
    plate_config.word_dict_path        = config.plate_dict;
    plate_config.operate_on_class_ids  = {0};
    plate_config.det_limit_side_len    = 0;
    plate_config.det_input_height      = 640;
    plate_config.det_input_width       = 640;
    plate_config.det_max_batch_size    = 32;
    plate_config.rec_max_batch_size    = 6;
    plate_config.max_rois              = 64;
    plate_config.det_crop_expand_ratio = 0.3f;
    plate_config.plate_interval        = 1;
    plate_config.history_ttl           = 1;
    return plate_config;
}

void stop_infers(const std::shared_ptr<video_pipeline::infer::MultipleInferenceInstances<video_pipeline::infer::YoloInfer>> &detector,
                 const std::shared_ptr<video_pipeline::graph::RoiClassifierInfer> &attr_infer,
                 const std::shared_ptr<video_pipeline::graph::VehiclePlateInfer> &plate_infer) {
    if (plate_infer) plate_infer->stop();
    if (attr_infer) attr_infer->stop();
    if (detector) detector->stop();
}

std::shared_ptr<RunResult> run_case(const TestConfig &config,
                                    const std::string &case_name,
                                    video_pipeline::graph::ImageDecodeOutputFormat output_format) {
    auto result              = std::make_shared<RunResult>();
    result->dump_path        = config.out_dir + "/ppvehicle_result_" + case_name + ".txt";
    std::remove(result->dump_path.c_str());

    std::vector<int> devices{0};
    auto detector = std::make_shared<video_pipeline::infer::MultipleInferenceInstances<video_pipeline::infer::YoloInfer>>(
        "image_ppvehicle_detector_" + case_name, devices, config.det_engine, config.labels,
        0.5f, 0.5f, 32, video_pipeline::infer::YoloInfer::PreprocessMode::Stretch, 1.0f,
        video_pipeline::infer::YoloInfer::InterpolationFlags::INTER_CUBIC);
    if (!detector->init()) {
        result->ok    = false;
        result->error = "init detector failed";
        stop_infers(detector, nullptr, nullptr);
        return result;
    }

    auto attr_infer = std::make_shared<video_pipeline::graph::RoiClassifierInfer>(
        "image_vehicle_attr_" + case_name, 0, make_attr_config(config));
    if (!attr_infer->init()) {
        result->ok    = false;
        result->error = "init attribute infer failed";
        stop_infers(detector, attr_infer, nullptr);
        return result;
    }

    auto plate_infer = std::make_shared<video_pipeline::graph::VehiclePlateInfer>(
        "image_vehicle_plate_" + case_name, 0, make_plate_config(config));
    if (!plate_infer->init()) {
        result->ok    = false;
        result->error = "init plate infer failed";
        stop_infers(detector, attr_infer, plate_infer);
        return result;
    }

    video_pipeline::graph::ImageDecodeConfig decode_config;
    decode_config.image_path    = config.image_path;
    decode_config.use_hw        = false;
    decode_config.fallback_sw   = true;
    decode_config.output_format = output_format;
    auto read_node = std::make_shared<video_pipeline::graph::ImageDecodeNode>("image_read_" + case_name, decode_config);
    if (!read_node->Init()) {
        result->ok    = false;
        result->error = "read node init failed";
        stop_infers(detector, attr_infer, plate_infer);
        return result;
    }

    auto infer_node = std::make_shared<video_pipeline::graph::YoloInferNode>("vehicle_det_" + case_name);
    infer_node->set_yolo_infer(detector);
    auto attr_node = std::make_shared<video_pipeline::graph::RoiClassifierNode>("vehicle_attr_" + case_name, attr_infer);
    if (!attr_node->Init()) {
        result->ok    = false;
        result->error = "attribute node init failed";
        stop_infers(detector, attr_infer, plate_infer);
        return result;
    }
    auto plate_node = std::make_shared<video_pipeline::graph::VehiclePlateNode>("vehicle_plate_" + case_name, plate_infer);
    if (!plate_node->Init()) {
        result->ok    = false;
        result->error = "plate node init failed";
        stop_infers(detector, attr_infer, plate_infer);
        return result;
    }
    auto collect_node = std::make_shared<ResultCollectNode>("ppvehicle_collect_" + case_name, result);

    video_pipeline::graph::LinkNode(read_node, infer_node);
    video_pipeline::graph::LinkNode(infer_node, attr_node);
    video_pipeline::graph::LinkNode(attr_node, plate_node);
    video_pipeline::graph::LinkNode(plate_node, collect_node);

    collect_node->Start();
    plate_node->Start();
    attr_node->Start();
    infer_node->Start();
    read_node->Start();

    while (read_node->is_running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    read_node->Stop();

    {
        std::unique_lock<std::mutex> lock(result->mutex);
        if (!result->cv.wait_for(lock, std::chrono::seconds(10), [&] { return result->done; })) {
            result->ok    = false;
            result->error = "timeout waiting ppvehicle result";
        }
    }

    infer_node->Stop();
    attr_node->Stop();
    plate_node->Stop();
    collect_node->Stop();
    stop_infers(detector, attr_infer, plate_infer);

    return result;
}

bool compare_results(const RunResult &bgr, const RunResult &nv12) {
    bool  ok             = true;
    float max_coord_diff = 0.0f;
    float max_box_conf   = 0.0f;
    float max_attr_conf  = 0.0f;

    if (!bgr.ok || !nv12.ok) {
        std::cerr << "case failed: BGR=" << bgr.error << ", NV12=" << nv12.error << std::endl;
        return false;
    }

    if (bgr.boxes.size() != nv12.boxes.size()) {
        std::cerr << "box count mismatch: BGR=" << bgr.boxes.size()
                  << ", NV12=" << nv12.boxes.size() << std::endl;
        ok = false;
    }
    if (bgr.boxes.empty()) {
        std::cerr << "no PPVehicle result" << std::endl;
        ok = false;
    }

    const size_t count = std::min(bgr.boxes.size(), nv12.boxes.size());
    for (size_t i = 0; i < count; ++i) {
        const auto &a = bgr.boxes[i];
        const auto &b = nv12.boxes[i];
        if (a.class_label != b.class_label) {
            std::cerr << "class mismatch at box " << i << ": " << a.class_label
                      << " vs " << b.class_label << std::endl;
            ok = false;
        }
        if (a.class_name != b.class_name) {
            std::cerr << "class name mismatch at box " << i << ": " << a.class_name
                      << " vs " << b.class_name << std::endl;
            ok = false;
        }
        max_coord_diff = std::max(max_coord_diff, std::fabs(a.left - b.left));
        max_coord_diff = std::max(max_coord_diff, std::fabs(a.top - b.top));
        max_coord_diff = std::max(max_coord_diff, std::fabs(a.right - b.right));
        max_coord_diff = std::max(max_coord_diff, std::fabs(a.bottom - b.bottom));
        max_box_conf = std::max(max_box_conf, std::fabs(a.confidence - b.confidence));

        if (a.attributes.size() != b.attributes.size()) {
            std::cerr << "attribute count mismatch at box " << i << ": "
                      << a.attributes.size() << " vs " << b.attributes.size() << std::endl;
            ok = false;
        }
        for (const auto &kv : a.attributes) {
            auto it = b.attributes.find(kv.first);
            if (it == b.attributes.end()) {
                std::cerr << "missing NV12 attribute at box " << i << ": " << kv.first << std::endl;
                ok = false;
                continue;
            }
            if (kv.second.label != it->second.label) {
                std::cerr << "attribute label mismatch at box " << i << ", key " << kv.first
                          << ": " << kv.second.label << " vs " << it->second.label << std::endl;
                ok = false;
            }
            max_attr_conf =
                std::max(max_attr_conf, std::fabs(kv.second.confidence - it->second.confidence));
        }
    }

    if (max_coord_diff > 2.0f) {
        std::cerr << "box coordinate diff too large: " << max_coord_diff << std::endl;
        ok = false;
    }
    if (max_box_conf > 0.05f) {
        std::cerr << "box confidence diff too large: " << max_box_conf << std::endl;
        ok = false;
    }
    if (max_attr_conf > 0.1f) {
        std::cerr << "attribute confidence diff too large: " << max_attr_conf << std::endl;
        ok = false;
    }

    std::cout << "compare summary: max_coord_abs=" << max_coord_diff
              << ", max_box_conf_abs=" << max_box_conf
              << ", max_attr_conf_abs=" << max_attr_conf << std::endl;
    return ok;
}

RunMode parse_mode(const std::string &mode) {
    if (mode == "bgr") return RunMode::BGR;
    if (mode == "nv12") return RunMode::NV12;
    return RunMode::Both;
}

video_pipeline::graph::RoiClassifierResizeMode parse_attr_resize(const std::string &mode) {
    if (mode == "opencv_cuda_bilinear") return video_pipeline::graph::RoiClassifierResizeMode::OpenCVCudaBilinear;
    if (mode == "opencv_cuda_cubic") return video_pipeline::graph::RoiClassifierResizeMode::OpenCVCudaCubic;
    return video_pipeline::graph::RoiClassifierResizeMode::OpenCV;
}

}  // namespace

int main(int argc, char **argv) {
    RunMode mode = RunMode::Both;
    video_pipeline::graph::RoiClassifierResizeMode attr_resize_mode = video_pipeline::graph::RoiClassifierResizeMode::OpenCV;
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        const std::string mode_prefix = "--mode=";
        const std::string attr_resize_prefix = "--attr-resize=";
        if (arg.rfind(mode_prefix, 0) == 0) {
            mode = parse_mode(arg.substr(mode_prefix.size()));
        } else if (arg.rfind(attr_resize_prefix, 0) == 0) {
            attr_resize_mode = parse_attr_resize(arg.substr(attr_resize_prefix.size()));
        } else {
            args.emplace_back(std::move(arg));
        }
    }

    TestConfig config;
    config.image_path = args.size() > 0 ? args[0] : "resource/test_img/car_plate_720p.jpg";
    config.det_engine = args.size() > 1 ? args[1] :
        "resource/models/ppvehicle/mot_ppyoloe_l_36e_ppvehicle/"
        "mot_ppyoloe_l_36e_ppvehicle.fullgraph.trtyolo.dynamic_b32.fp16.engine";
    config.out_dir = args.size() > 2 ? args[2] : "output/test_image_ppvehicle";
    config.labels = args.size() > 3 ? args[3] : "resource/labels/fairmot_vehicle.labels";
    config.attr_engine = args.size() > 4 ? args[4] :
        "resource/models/ppvehicle/vehicle_attribute_model/vehicle_attribute_model.dynamic_b32.fp16.engine";
    config.plate_det_engine = args.size() > 5 ? args[5] :
        "resource/models/ppvehicle/plate_det/ch_PP-OCRv3_det.640x640.dynamic_b32.fp16.engine";
    config.plate_rec_engine = args.size() > 6 ? args[6] :
        "resource/models/ppvehicle/plate_rec/ch_PP-OCRv3_rec.dynamic_b6.fp16.engine";
    config.plate_dict = args.size() > 7 ? args[7] :
        "resource/labels/ppvehicle_plate_rec_word_dict.txt";
    config.attr_resize_mode = attr_resize_mode;

    std::error_code directory_error;
    std::filesystem::create_directories(config.out_dir, directory_error);
    if (directory_error) {
        std::cerr << "create output directory failed: " << directory_error.message() << std::endl;
        return -1;
    }

    std::shared_ptr<RunResult> bgr;
    std::shared_ptr<RunResult> nv12;
    if (mode == RunMode::BGR || mode == RunMode::Both) {
        bgr = run_case(config, "bgr", video_pipeline::graph::ImageDecodeOutputFormat::BGR);
        std::cout << "BGR result:\n"
                  << video_pipeline::utils::format_detect_boxes(bgr->frame_index, bgr->stream_id, bgr->boxes);
        std::cout << "BGR result file: " << bgr->dump_path << std::endl;
        if (!bgr->ok) {
            std::cerr << "BGR failed: " << bgr->error << std::endl;
            return 1;
        }
    }
    if (mode == RunMode::NV12 || mode == RunMode::Both) {
        nv12 = run_case(config, "nv12", video_pipeline::graph::ImageDecodeOutputFormat::NV12);
        std::cout << "NV12 result:\n"
                  << video_pipeline::utils::format_detect_boxes(nv12->frame_index, nv12->stream_id, nv12->boxes);
        std::cout << "NV12 result file: " << nv12->dump_path << std::endl;
        if (!nv12->ok) {
            std::cerr << "NV12 failed: " << nv12->error << std::endl;
            return 1;
        }
    }

    if (mode == RunMode::Both) {
        return compare_results(*bgr, *nv12) ? 0 : 1;
    }
    return 0;
}
