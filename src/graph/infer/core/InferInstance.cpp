//
// Created by lijin on 2023/12/20.
//

#include "graph/infer/core/InferInstance.h"
#include "graph/cuda/core/CudaPrimaryContext.h"
#include "graph/runtime/ProcessNode.h"
#include "utils/TimeTicker.h"

#include <cstdlib>
#include <utility>

namespace video_pipeline::infer {

InferInstance::InferInstance(std::string infer_name,
                             std::string model_path,
                             int         device_id,
                             int         max_batch_size)
    : m_infer_name(std::move(infer_name)),
      m_device_id(device_id),
      m_model_path(std::move(model_path)),
      m_max_batch_size(max_batch_size) {
    m_cuda_context = std::make_unique<video_pipeline::graph::CudaPrimaryContext>(m_device_id);
    m_infer_node = std::make_shared<video_pipeline::graph::Node>(m_infer_name + "_infer_process",
                                                     video_pipeline::graph::NODE_TYPE::DES_NODE);
    m_infer_node->set_get_data_max_num(m_max_batch_size);
    // 攒批：每批最多等 kBatchAccumulateUs 微秒攒到 max_batch 再推 —— 填满 batch、提高 GPU
    // 利用率(否则贪心取批只攒到 到达速率×处理耗时)。高载荷下队列已积压、初次即取满，几乎不等；
    // 中等载荷下至多引入这么多延迟换取更大 batch。
    static constexpr int kBatchAccumulateUs = 5000;  // 5ms
    m_infer_node->set_batch_accumulate(m_max_batch_size, kBatchAccumulateUs);
    m_infer_node->set_batch_data_handler_hooker(
        [this](video_pipeline::graph::BatchData::ptr &batch_data) -> video_pipeline::graph::BatchData::ptr {
            auto context_guard = push_cuda_context();
            if (!context_guard) {
                batch_data->batch_data.clear();
                return batch_data;
            }
            TimeTicker();
            pre_process(batch_data);
            infer_process(batch_data);
            post_process(batch_data);
            return batch_data;
        });
    auto queue = std::make_shared<video_pipeline::graph::ThreadSaveQueue>();
    queue->set_max_size(m_max_batch_size > 16 ? m_max_batch_size * 2 : 32);
    m_input_queue = queue;  // 保存引用，供 stop_accepting() 唤醒 BLOCK 等待者
    m_infer_node->add_input(m_infer_name + "_data_input", queue);
    m_infer_node->Start();
}

video_pipeline::graph::CudaContextGuard InferInstance::push_cuda_context() const {
    return m_cuda_context ? m_cuda_context->push()
                          : video_pipeline::graph::CudaContextGuard(nullptr);
}

void InferInstance::stop_accepting() {
    // 对齐 GstDataQueue flushing：后续 Push 立即失败，并唤醒所有 BLOCK 提交线程。
    if (m_stopping.exchange(true)) return;
    if (m_input_queue) {
        m_input_queue->set_flushing(true);
        m_input_queue->clear();
    }
}

void InferInstance::stop() {
    stop_accepting();
    // m_infer_node->Stop() 同时负责唤醒推理线程（notify m_base_cond）并 join，
    // 避免 ~InferInstance() 里 join 卡死（clear() 只唤醒 m_self_cond，不唤醒 m_work_cond）。
    m_infer_node->Stop();
}

InferInstance::~InferInstance() {
    stop_accepting();        // 析构前先唤醒所有 BLOCK 等待者
    m_infer_node->Stop();
}

}  // namespace video_pipeline::infer
