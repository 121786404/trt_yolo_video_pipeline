#pragma once

#include "graph/data/GpuTensor.h"
#include "graph/infer/trt/TRTEngine.h"

#include <cstdint>
#include <vector>

namespace video_pipeline::infer {

inline video_pipeline::graph::GpuDataType tensor_dtype(video_pipeline::infer::DType dtype) {
    switch (dtype) {
        case video_pipeline::infer::DType::INT32: return video_pipeline::graph::GpuDataType::INT32;
        case video_pipeline::infer::DType::UINT8: return video_pipeline::graph::GpuDataType::UINT8;
        case video_pipeline::infer::DType::INT8: return video_pipeline::graph::GpuDataType::INT8;
        case video_pipeline::infer::DType::HALF: return video_pipeline::graph::GpuDataType::FP16;
        case video_pipeline::infer::DType::FLOAT:
        default: return video_pipeline::graph::GpuDataType::FP32;
    }
}

inline std::vector<int64_t> to_i64_dims(std::vector<int> dims, int batch_size) {
    for (auto &dim : dims) {
        if (dim < 0) {
            dim = batch_size;
        }
    }
    return std::vector<int64_t>(dims.begin(), dims.end());
}

inline int volume_from(const std::vector<int64_t> &dims, int start_axis) {
    int out = 1;
    for (int i = start_axis; i < static_cast<int>(dims.size()); ++i) {
        out *= static_cast<int>(dims[i]);
    }
    return out;
}

}  // namespace video_pipeline::infer
