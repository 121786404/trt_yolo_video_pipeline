// SPDX-FileCopyrightText: Copyright (c) 2022-2025 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//
// Image descriptors follow CV-CUDA v0.16.0, with a deliberately small format
// set used by this pipeline and project-local names. This descriptor owns only
// storage layout; graph-level YuvConversionProfile is the conversion source of truth.
#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace video_pipeline::graph {

class GpuBuffer;

enum class GpuPixelFormat : int {
    UNKNOWN = 0,
    NV12,
    YUV420P,
    BGR8,
    RGB8,
    GRAY8,
};

struct GpuImagePlane {
    int32_t  width = 0;
    int32_t  height = 0;
    int32_t  rowStride = 0;
    uint8_t *basePtr = nullptr;
};

constexpr int kGpuImageMaxPlanes = 4;

struct GpuImageData {
    GpuPixelFormat format = GpuPixelFormat::UNKNOWN;
    int32_t numPlanes = 0;
    std::array<GpuImagePlane, kGpuImageMaxPlanes> planes{};
};

class GpuImage : public std::enable_shared_from_this<GpuImage> {
public:
    using Cleanup = std::function<void(const GpuImageData &)>;

    static std::shared_ptr<GpuImage> createNv12(
        int width, int height, int rowStride, cudaStream_t stream = nullptr, int deviceId = -1);

    static std::shared_ptr<GpuImage> createYuv420p(
        int width, int height, int yRowStride, int uvRowStride,
        cudaStream_t stream = nullptr, int deviceId = -1);

    static std::shared_ptr<GpuImage> createPacked(
        int width, int height, GpuPixelFormat format, int rowStride = 0,
        cudaStream_t stream = nullptr, int deviceId = -1);

    static std::shared_ptr<GpuImage> wrap(
        const GpuImageData &data, std::shared_ptr<void> owner = {}, Cleanup cleanup = {});

    ~GpuImage();
    GpuImage(const GpuImage &) = delete;
    GpuImage &operator=(const GpuImage &) = delete;

    const GpuImageData &data() const { return data_; }
    const GpuImagePlane &plane(int index) const;
    int width() const;
    int height() const;
    GpuPixelFormat format() const { return data_.format; }
    bool isNv12() const { return data_.format == GpuPixelFormat::NV12; }
    bool isYuv420p() const { return data_.format == GpuPixelFormat::YUV420P; }

private:
    GpuImage() = default;
    static int packedChannels(GpuPixelFormat format);
    void validate() const;

    GpuImageData data_;
    std::shared_ptr<GpuBuffer> storage_;
    std::shared_ptr<void> externalOwner_;
    Cleanup cleanup_;
};

}  // namespace video_pipeline::graph
