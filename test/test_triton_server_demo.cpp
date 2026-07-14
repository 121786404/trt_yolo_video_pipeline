//
// Created by Lenovo on 24-7-31.
//

#include "graph/data/GpuTensor.h"
#include "graph/infer/triton/server/TritonServer.h"

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

int main() {
    std::string model_repository_path = "resource/triton_model_repository";
    std::string model_name            = "yolov8_fp16_trt";
    std::string model_version         = "1";

    int verbose_level = 0;
    TRITON_SERVER_DEFAULT_INIT(model_repository_path, verbose_level);

    auto                 inputs      = std::make_shared<video_pipeline::infer::triton::TritonTensor>();
    std::vector<int64_t> input_shape = {1, 3, 352, 640};
    inputs->tensors["images"]        = std::make_shared<video_pipeline::graph::GpuTensor>();
    inputs->tensors["images"]->reshape(input_shape).fill(2);

    auto outputs                = std::make_shared<video_pipeline::infer::triton::TritonTensor>();
    outputs->tensors["det_scores"] = std::make_shared<video_pipeline::graph::GpuTensor>();

    for (int i = 0; i < 1; ++i) {
        video_pipeline::infer::triton::TritonServer::Instance().infer(model_name, model_version, inputs, outputs);
    }

    auto *n = outputs->tensors["det_scores"]->hostData<float>();
    for (int i = 0; i < 10; ++i) {
        std::cout << n[i] << std::endl;
    }

    TRITON_SERVER_UNINIT();
    return 0;
}
