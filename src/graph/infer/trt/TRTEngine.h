//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_TRTm_engineH
#define VIDEOPIPELINE_TRTm_engineH

#include "EngineContext.h"
#include "graph/cuda/core/CudaPrimaryContext.h"
#include "graph/data/GpuTensor.h"
#include "graph/infer/core/InferenceTypes.h"
#include <cstring>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace video_pipeline::infer {

class TRTEngine {
public:
    typedef std::shared_ptr<TRTEngine> ptr;
    using TensorBindings =
        std::unordered_map<std::string, std::shared_ptr<video_pipeline::graph::GpuTensor>>;

    TRTEngine() = default;

    static std::shared_ptr<TRTEngine> CreateShared(const std::string &file, int device_id = 0);

    virtual ~TRTEngine();

public:
    bool construct(const void *data, size_t size);

    /**
     * @brief load trt engine from file
     * @param file    trt engine file path
     * @param device_id     gpu device id
     * @return
     */
    bool load(const std::string &file, int device_id = 0);

    void setup();

    /**
     * @brief get binding index by name
     * @param name
     * @return
     */
    virtual int index(const std::string &name);

    // 按名字绑定 GpuTensor，与引擎 IO 顺序无关；device 指针只在实现内交给推理 ABI。
    // 多输出(如分割 det+proto)且不同导出工具输出顺序不一致时，用名字绑定更稳。
    virtual bool forward(const TensorBindings &named_bindings, cudaStream_t stream);

    // 把 binding 下标映射到 IO tensor 名字（public，供上层按名字绑定/取名）
    const char *binding_name(int ibinding);

    virtual std::vector<int> run_dims(const std::string &name);

    virtual std::vector<int> run_dims(int ibinding);

    virtual std::vector<int> static_dims(const std::string &name);

    virtual std::vector<int> static_dims(int ibinding);

    virtual int num_bindings();

    virtual bool is_input(int ibinding);

    virtual bool set_run_dims(const std::string &name, const std::vector<int64_t> &dims);

    virtual bool set_run_dims(int ibinding, const std::vector<int64_t> &dims);

    virtual int numel(const std::string &name);

    virtual int numel(int ibinding);

    virtual DType dtype(const std::string &name);

    virtual DType dtype(int ibinding);

    virtual bool has_dynamic_dim();

    virtual void print();

    int  get_device_id() const;
    void set_device_id(int device_id);

private:
    bool ensure_cuda_context();
    video_pipeline::graph::CudaContextGuard push_cuda_context() const;

private:
    int                                  m_device_id = 0;
    // Declared before TensorRT objects so the retained primary context is
    // released after the runtime, engine and execution context.
    std::unique_ptr<video_pipeline::graph::CudaPrimaryContext> m_cuda_context;
    std::shared_ptr<EngineContext>       m_context;
    std::unordered_map<std::string, int> binding_name_to_index_;
    std::vector<std::string>             m_binding_names;  // index -> tensor name
};

}  // namespace video_pipeline::infer

#endif  // VIDEOPIPELINE_TRTm_engineH
