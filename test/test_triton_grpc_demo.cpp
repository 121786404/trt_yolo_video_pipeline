//
// Created by Lenovo on 24-7-12.
//

#include "graph/data/GpuTensor.h"
#include "graph/infer/triton/client/TritonGrpcClient.h"

#include <iostream>
#include <memory>
#include <string>

int main() {
    // 1、初始化客户端链接
    std::string url = "localhost:8001";
    video_pipeline::infer::triton::TritonGrpcClient::ptr client =
        std::make_shared<video_pipeline::infer::triton::TritonGrpcClient>();
    client->init_client(url, false);

    // 2、初始化推理输出输出对象
    client->init_model_infer("yolov8_fp16_trt", video_pipeline::infer::triton::DateTransMode::CUDASHM);

    // 3、构建输入数据(引擎为 640x352 -> NCHW 1x3x352x640)
    video_pipeline::graph::GpuTensor::ptr input = std::make_shared<video_pipeline::graph::GpuTensor>();
    input->reshape({1, 3, 352, 640});
    input->fill(1);

    // 4、设置输入数据
    client->AddInput("images", input);

    // 5、执行推理
    for (int i = 0; i < 100; ++i) {
        client->infer();
    }

    // 6、获取输出数据
    video_pipeline::graph::GpuTensor::ptr output;
    client->GetOutput("det_scores", output);
    std::cout << "GpuTensor dtype=" << video_pipeline::graph::gpuDataTypeName(output->dtype())
              << " rank=" << output->rank() << " bytes=" << output->sizeBytes() << std::endl;

    return 0;
}
