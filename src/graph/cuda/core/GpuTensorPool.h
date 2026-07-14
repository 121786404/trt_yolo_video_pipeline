#pragma once

#include "graph/data/GpuTensor.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <vector>

namespace video_pipeline::graph {

class GpuTensorPool {
    class Lease;

public:
    explicit GpuTensorPool(int size)
        : capacity_(size), num_available_(size) {
        leases_.reserve(size);
        for (int i = 0; i < size; ++i) {
            leases_.emplace_back(new Lease(this));
        }
    }

    ~GpuTensorPool() {
        run_ = false;
        available_cv_.notify_all();

        std::unique_lock<std::mutex> lock(mutex_);
        exit_cv_.wait(lock, [this]() { return waiting_threads_ == 0; });
    }

    video_pipeline::graph::GpuTensorLease::ptr query(int timeout_ms = 10000) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!run_) {
            return nullptr;
        }

        if (num_available_ == 0) {
            ++waiting_threads_;
            const bool available = available_cv_.wait_for(
                lock, std::chrono::milliseconds(timeout_ms),
                [this]() { return num_available_ > 0 || !run_; });
            --waiting_threads_;
            exit_cv_.notify_one();

            if (!available || num_available_ == 0 || !run_) {
                return nullptr;
            }
        }

        auto lease = std::find_if(
            leases_.begin(), leases_.end(),
            [](const std::shared_ptr<Lease> &item) { return item->available_; });
        if (lease == leases_.end()) {
            return nullptr;
        }

        (*lease)->available_ = false;
        --num_available_;
        return *lease;
    }

    int num_available() const {
        return num_available_;
    }

    int capacity() const {
        return capacity_;
    }

private:
    class Lease final : public video_pipeline::graph::GpuTensorLease {
    public:
        using ptr = std::shared_ptr<Lease>;

        std::shared_ptr<GpuTensor> &data() override {
            return data_;
        }

        void release() override {
            pool_->release(this);
        }

    private:
        explicit Lease(GpuTensorPool *pool) : pool_(pool) {}

        friend class GpuTensorPool;
        GpuTensorPool             *pool_ = nullptr;
        std::shared_ptr<GpuTensor> data_;
        bool                       available_ = true;
    };

    void release(Lease *lease) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!lease->available_) {
            lease->available_ = true;
            ++num_available_;
            available_cv_.notify_one();
        }
    }

    std::mutex              mutex_;
    std::condition_variable available_cv_;
    std::condition_variable exit_cv_;
    std::vector<Lease::ptr> leases_;
    int                     capacity_ = 0;
    volatile int            num_available_ = 0;
    volatile int            waiting_threads_ = 0;
    volatile bool           run_ = true;
};

}  // namespace video_pipeline::graph
