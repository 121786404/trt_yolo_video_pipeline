//
// Created by Lenovo on 24-7-12.
//

#include "triton/triton_client/TritonHttpClient.h"



int main() {

    std::string url = "localhost:8000";

    triton_client::TritonHttpClient::ptr client = std::make_shared<triton_client::TritonHttpClient>();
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