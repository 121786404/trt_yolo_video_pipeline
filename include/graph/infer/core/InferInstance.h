//
// Created by lijin on 2023/12/20.
//

#ifndef VIDEOPIPELINE_INFERIMP_H
#define VIDEOPIPELINE_INFERIMP_H

#include "graph/infer/core/Infer.h"
#include <atomic>
#include <memory>
#include <string>

namespace video_pipeline::graph {
class CudaContextGuard;
class CudaPrimaryContext;
class Node;
class ThreadSaveQueue;
}

namespace video_pipeline::infer {

class InferInstance : public Infer {
public:
    using ptr       = std::shared_ptr<InferInstance>;
    InferInstance() = delete;

    explicit InferInstance(std::string infer_name,
                           std::string model_path,
                           int         device_id      = 0,
                           int         max_batch_size = 16);
    virtual ~InferInstance();

    // 清空推理队列并设 m_stopping，唤醒所有卡在 Push(BLOCK) 的线程，
    // 阻止后续 commit() 继续入队。在 pipeline 析构时调用以避免 join() 挂死。
    void stop_accepting() override;

    // 完全停止推理线程（stop_accepting + m_infer_node->Stop()）。
    // video_pipeline::graph::Wait() 调 YoloDetectPipeline::Stop() 时触发，确保析构前线程已退出。
    void stop() override;

protected:
    video_pipeline::graph::CudaContextGuard push_cuda_context() const;

    virtual void pre_process(video_pipeline::graph::BatchData::ptr &batch_data) {}
    virtual void post_process(video_pipeline::graph::BatchData::ptr &batch_data) {}
    virtual void infer_process(video_pipeline::graph::BatchData::ptr &batch_data) {}

protected:
    // Declared before CUDA-backed resources so the retained primary context is released last.
    std::unique_ptr<video_pipeline::graph::CudaPrimaryContext> m_cuda_context;
    std::shared_ptr<video_pipeline::graph::Node>            m_infer_node;
    std::shared_ptr<video_pipeline::graph::ThreadSaveQueue> m_input_queue;   // 推理入队 BLOCK 队列
    std::atomic<bool>                m_stopping{false};

    std::string m_infer_name;
    std::string m_model_path;
    int         m_device_id      = 0;
    int         m_max_batch_size = 16;
};

}  // namespace video_pipeline::infer

#endif  // VIDEOPIPELINE_INFERIMP_H
