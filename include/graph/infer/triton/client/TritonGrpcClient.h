//
// Created by lijin on 24-7-9.
//

#ifndef VIDEOPIPELINE_TRITONGRPCCLIENT_H
#define VIDEOPIPELINE_TRITONGRPCCLIENT_H

#include "graph/infer/triton/client/TritonClient.h"
#include "grpc_client.h"

#include <memory>
#include <string>

namespace video_pipeline::graph {
class CudaPrimaryContext;
}

namespace video_pipeline::infer::triton {

class TritonGrpcClient : public TritonClient {
public:
    typedef std::shared_ptr<TritonGrpcClient> ptr;

    explicit TritonGrpcClient(int device_id = 0);
    ~TritonGrpcClient();

public:
    bool init_client(const std::string &url, bool verbose);

    // 获取repository index
    std::string get_repository_index();

    void load_model(const std::string &model_name) override;

    void unload_model(const std::string &model_name) override;

    bool IsModelReady(const std::string &model_name) override;

    bool infer();

    TritonModelInfer::ptr get_model_infer() const;

    bool init_model_infer(const std::string &model_name, DateTransMode mode);

    /**
     *  对模型输入头添加输入
     *  @param input_name 输入名称
     *  @param tensor 输入数据
     *  @return
     */
    bool AddInput(const std::string &input_name, const video_pipeline::graph::GpuTensor::ptr &tensor);

    /**
     * 获取模型输出
     * @param output_name 输出名称
     * @param output 输出数据 <std::string, tensor>
     * @return
     */
    bool GetOutput(const std::string &output_name, video_pipeline::graph::GpuTensor::ptr &output);

private:
    bool Infer(TritonModelInfer::ptr model_infer) override;

    TritonModelInfer::ptr CreateModelInfer(const std::string &model_name,
                                           DateTransMode      mode) override;

    bool InitSharedMemory(TritonModelInfer::ptr model_infer) override;

    bool InitCudaSharedMemory(TritonModelInfer::ptr model_infer) override;

    bool UnInitSharedMemory(const TritonModelInfer::ptr &model_infer);

    bool UnInitCudaSharedMemory(const TritonModelInfer::ptr &model_infer);

private:
    // Keep the CUDA IPC allocations alive in the exact primary context until
    // after the model state has released them.
    std::unique_ptr<video_pipeline::graph::CudaPrimaryContext> m_cuda_context;
    int                                                        m_device_id = 0;
    std::unique_ptr<tc::InferenceServerGrpcClient> m_client      = nullptr;
    std::shared_ptr<TritonModelInfer>              m_model_infer = nullptr;
};

}  // namespace video_pipeline::infer::triton

#endif  // VIDEOPIPELINE_TRITONGRPCCLIENT_H
