// SPDX-FileCopyrightText: Copyright (c) 2022-2025 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//
// Tensor descriptors follow CV-CUDA v0.16.0. The owning class retains the
// pipeline's dual host/device cache and stream-aware allocation behavior.
#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace video_pipeline::graph {

class GpuBuffer;

struct GpuFloat16 {
    uint16_t value;
};

enum class GpuDataLocation : int {
    UNINITIALIZED = 0,
    DEVICE,
    HOST,
};

enum class GpuDataType : int {
    UNKNOWN = -1,
    INT8,
    INT16,
    INT32,
    INT64,
    UINT8,
    UINT16,
    UINT32,
    UINT64,
    FP16,
    FP32,
    FP64,
};

constexpr int kGpuTensorMaxRank = 15;

struct GpuTensorLayout {
    std::array<char, kGpuTensorMaxRank + 1> labels{};

    GpuTensorLayout() = default;
    explicit GpuTensorLayout(const char *value);
    const char *c_str() const { return labels.data(); }
};

struct GpuTensorData {
    GpuDataType dtype = GpuDataType::UNKNOWN;
    GpuTensorLayout layout;
    int32_t rank = 0;
    std::array<int64_t, kGpuTensorMaxRank> shape{};
    std::array<int64_t, kGpuTensorMaxRank> strides{};
    uint8_t *basePtr = nullptr;
};

int gpuDataTypeSize(GpuDataType dtype);
const char *gpuDataTypeName(GpuDataType dtype);
GpuDataType gpuDataTypeFromName(const std::string &name);
int64_t gpuShapeElementCount(const std::vector<int64_t> &shape);
float gpuFloat16ToFloat(GpuFloat16 value);
GpuFloat16 gpuFloatToFloat16(float value);

class GpuTensor {
public:
    using ptr = std::shared_ptr<GpuTensor>;

    explicit GpuTensor(GpuDataType dtype = GpuDataType::FP32, int deviceId = -1);
    GpuTensor(const std::vector<int64_t> &shape,
              GpuDataType dtype = GpuDataType::FP32,
              GpuTensorLayout layout = {}, int deviceId = -1);
    GpuTensor(int n, int c, int h, int w,
              GpuDataType dtype = GpuDataType::FP32, int deviceId = -1);
    ~GpuTensor();

    GpuTensor(const GpuTensor &) = delete;
    GpuTensor &operator=(const GpuTensor &) = delete;

    GpuTensor &reshape(const std::vector<int64_t> &shape);
    GpuTensor &reshape(int64_t rank, const int64_t *shape);

    template <typename... Dims>
    GpuTensor &reshape(int64_t first, Dims... rest) {
        const int64_t values[] = {first, static_cast<int64_t>(rest)...};
        return reshape(static_cast<int64_t>(sizeof...(rest) + 1), values);
    }

    int rank() const { return static_cast<int>(shape_.size()); }
    int64_t dim(int index) const { return shape_.at(index); }
    const std::vector<int64_t> &shape() const { return shape_; }
    const std::vector<size_t> &strides() const { return strides_; }
    int64_t elementCount(int startAxis = 0) const;
    int64_t elementOffset(int64_t rank, const int64_t *indices) const;
    size_t sizeBytes() const { return sizeBytes_; }
    int elementSize() const { return gpuDataTypeSize(dtype_); }
    GpuDataType dtype() const { return dtype_; }
    GpuDataLocation location() const { return location_; }
    bool empty() const;

    GpuTensor &copyToDevice(bool copy = true);
    GpuTensor &copyToHost(bool copy = true);
    GpuTensor &fill(float value);
    GpuTensor &release();
    GpuTensor &synchronize();

    void *deviceData() const;
    void *hostData() const;

    template <typename T>
    T *deviceData() { return static_cast<T *>(deviceData()); }
    template <typename T>
    const T *deviceData() const { return static_cast<const T *>(deviceData()); }
    template <typename T>
    T *hostData() { return static_cast<T *>(hostData()); }
    template <typename T>
    const T *hostData() const { return static_cast<const T *>(hostData()); }

    template <typename T, typename... Indices>
    T *deviceData(int64_t first, Indices... rest) {
        const int64_t indices[] = {first, static_cast<int64_t>(rest)...};
        return deviceData<T>() + elementOffset(sizeof...(rest) + 1, indices);
    }

    template <typename T, typename... Indices>
    T *hostData(int64_t first, Indices... rest) {
        const int64_t indices[] = {first, static_cast<int64_t>(rest)...};
        return hostData<T>() + elementOffset(sizeof...(rest) + 1, indices);
    }

    GpuTensor &setStream(cudaStream_t stream, bool owner = false);
    cudaStream_t stream() const { return stream_; }
    int deviceId() const { return deviceId_; }

    GpuTensor &setLayout(GpuTensorLayout layout) {
        layout_ = layout;
        return *this;
    }
    const GpuTensorLayout &layout() const { return layout_; }
    GpuTensorData exportData() const;

private:
    void updateStrides();
    void updateSize();

    std::vector<int64_t> shape_;
    std::vector<size_t> strides_;
    size_t sizeBytes_ = 0;
    GpuDataType dtype_ = GpuDataType::FP32;
    GpuDataLocation location_ = GpuDataLocation::UNINITIALIZED;
    GpuTensorLayout layout_;
    int deviceId_ = 0;
    cudaStream_t stream_ = nullptr;
    bool ownsStream_ = false;
    std::shared_ptr<GpuBuffer> storage_;
};

// Ownership contract for a reusable inference tensor. The backing pool remains
// private to the inference implementation.
class GpuTensorLease {
public:
    using ptr = std::shared_ptr<GpuTensorLease>;

    virtual ~GpuTensorLease() = default;

    virtual std::shared_ptr<GpuTensor> &data() = 0;
    virtual void release() = 0;
};

}  // namespace video_pipeline::graph
