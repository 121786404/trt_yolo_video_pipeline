//
// Created by Lenovo on 24-7-12.
//

#include "graph/infer/triton/client/TritonHttpClient.h"

#include <iostream>
#include <memory>
#include <string>

int main() {

    std::string url = "localhost:8000";

    video_pipeline::infer::triton::TritonHttpClient::ptr client = std::make_shared<video_pipeline::infer::triton::TritonHttpClient>();
    client->init_client(url, false);
    std::string repository_index = client->get_repository_index();
    std::cout << repository_index << std::endl;

    std::cout<< "model config: " << client->get_model_config("yolov8_fp16_trt") << std::endl;

    std::cout<< "model metadata: " << client->get_model_metadata("yolov8_fp16_trt") << std::endl;

    // 卸载/重载需 server 以 --model-control-mode=explicit 启动
    client->unload_model("yolov8_fp16_trt");
    std::cout <<"unload: " <<client->get_repository_index() << std::endl;

    client->load_model("yolov8_fp16_trt");
    std::cout <<"reload: " <<client->get_repository_index() << std::endl;

    return 0;
}
