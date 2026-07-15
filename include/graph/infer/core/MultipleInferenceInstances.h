//
// Created by lijin on 2023/12/20.
//

#ifndef VIDEOPIPELINE_MULTIPLEINFERENCEINSTANCES_H
#define VIDEOPIPELINE_MULTIPLEINFERENCEINSTANCES_H

#include "graph/infer/core/Infer.h"

#include <atomic>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace video_pipeline::infer {

template <typename INFER_INSTANCE>
class MultipleInferenceInstances : public Infer {
public:
    using ptr = std::shared_ptr<MultipleInferenceInstances>;

    MultipleInferenceInstances() = delete;

    template <typename... Args>
    explicit MultipleInferenceInstances(const std::string &infer_name,
                                        std::vector<int>   device_list,
                                        Args &&...args) {
        if (device_list.empty()) {
            throw std::invalid_argument("MultipleInferenceInstances requires at least one device");
        }
        m_infer_name = infer_name;
        m_device_id_list.reserve(device_list.size());
        m_infer_list.reserve(device_list.size());
        for (const auto device_id : device_list) {
            m_device_id_list.push_back(device_id);
            m_infer_list.push_back(std::make_shared<INFER_INSTANCE>(infer_name, device_id,
                                                                    std::forward<Args>(args)...));
        }
    }

    ~MultipleInferenceInstances() override {
        stop();
    }

    video_pipeline::graph::BaseData::ptr commit(const video_pipeline::graph::BaseData::ptr &data) override {
        return m_infer_list[get_infer_index()]->commit(data);
    }

    void stop_accepting() override {
        for (auto &inst : m_infer_list) {
            inst->stop_accepting();
        }
    }

    void stop() override {
        for (auto &inst : m_infer_list) {
            inst->stop();
        }
    }

    bool init() {
        bool ret = true;
        for (auto &infer_instance : m_infer_list) {
            ret &= infer_instance->init();
        }
        return ret;
    }

private:
    size_t get_infer_index() {
        return m_next_infer_index.fetch_add(1, std::memory_order_relaxed) % m_infer_list.size();
    }

private:
    std::vector<std::shared_ptr<INFER_INSTANCE>> m_infer_list;
    std::vector<int>                             m_device_id_list;
    std::atomic_size_t m_next_infer_index{0};
    std::string        m_infer_name;
};

}  // namespace video_pipeline::infer

#endif  // VIDEOPIPELINE_MULTIPLEINFERENCEINSTANCES_H
