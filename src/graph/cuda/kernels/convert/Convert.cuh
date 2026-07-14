#pragma once

#include "graph/data/GpuImage.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace video_pipeline::cuda {

void convertYUV420PlanarToBGRInvoker(const video_pipeline::graph::GpuImage &source,
                                     video_pipeline::graph::GpuImage &output,
                                     cudaStream_t   stream);

void packYUV420PlanarToNV12Invoker(const video_pipeline::graph::GpuImage &source,
                                   video_pipeline::graph::GpuImage &output,
                                   cudaStream_t   stream);

}  // namespace video_pipeline::cuda
