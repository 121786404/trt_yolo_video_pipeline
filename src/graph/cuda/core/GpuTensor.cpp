#include "graph/data/GpuTensor.h"

#include "graph/cuda/core/GpuMemory.h"
#include "graph/cuda/tools/cuda_tools.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace video_pipeline::graph {

GpuTensorLayout::GpuTensorLayout(const char *value) {
    if (!value) {
        return;
    }
    size_t length = std::strlen(value);
    if (length > kGpuTensorMaxRank) {
        throw std::invalid_argument("GPU tensor layout exceeds maximum rank");
    }
    std::memcpy(labels.data(), value, length);
}

int gpuDataTypeSize(GpuDataType dtype) {
    switch (dtype) {
        case GpuDataType::INT8:
        case GpuDataType::UINT8: return 1;
        case GpuDataType::INT16:
        case GpuDataType::UINT16:
        case GpuDataType::FP16: return 2;
        case GpuDataType::INT32:
        case GpuDataType::UINT32:
        case GpuDataType::FP32: return 4;
        case GpuDataType::INT64:
        case GpuDataType::UINT64:
        case GpuDataType::FP64: return 8;
        default: return 0;
    }
}

const char *gpuDataTypeName(GpuDataType dtype) {
    switch (dtype) {
        case GpuDataType::INT8: return "INT8";
        case GpuDataType::INT16: return "INT16";
        case GpuDataType::INT32: return "INT32";
        case GpuDataType::INT64: return "INT64";
        case GpuDataType::UINT8: return "UINT8";
        case GpuDataType::UINT16: return "UINT16";
        case GpuDataType::UINT32: return "UINT32";
        case GpuDataType::UINT64: return "UINT64";
        case GpuDataType::FP16: return "FP16";
        case GpuDataType::FP32: return "FP32";
        case GpuDataType::FP64: return "FP64";
        default: return "UNKNOWN";
    }
}

GpuDataType gpuDataTypeFromName(const std::string &name) {
    for (int value = static_cast<int>(GpuDataType::INT8);
         value <= static_cast<int>(GpuDataType::FP64); ++value) {
        auto dtype = static_cast<GpuDataType>(value);
        if (name == gpuDataTypeName(dtype)) {
            return dtype;
        }
    }
    throw std::invalid_argument("unsupported GPU tensor data type: " + name);
}

int64_t gpuShapeElementCount(const std::vector<int64_t> &shape) {
    int64_t count = shape.empty() ? 0 : 1;
    for (int64_t dim : shape) {
        if (dim <= 0) {
            throw std::invalid_argument("GPU tensor shape dimensions must be positive");
        }
        count *= dim;
    }
    return count;
}

float gpuFloat16ToFloat(GpuFloat16 value) {
    __half half;
    static_assert(sizeof(half) == sizeof(value), "unexpected FP16 storage size");
    std::memcpy(&half, &value, sizeof(half));
    return __half2float(half);
}

GpuFloat16 gpuFloatToFloat16(float value) {
    __half half = __float2half(value);
    GpuFloat16 result;
    static_assert(sizeof(half) == sizeof(result), "unexpected FP16 storage size");
    std::memcpy(&result, &half, sizeof(result));
    return result;
}

GpuTensor::GpuTensor(GpuDataType dtype, int deviceId)
    : dtype_(dtype), storage_(std::make_shared<GpuBuffer>(deviceId)) {
    deviceId_ = storage_->deviceId();
}

GpuTensor::GpuTensor(const std::vector<int64_t> &shape, GpuDataType dtype,
                     GpuTensorLayout layout, int deviceId)
    : GpuTensor(dtype, deviceId) {
    layout_ = layout;
    reshape(shape);
}

GpuTensor::GpuTensor(int n, int c, int h, int w, GpuDataType dtype, int deviceId)
    : GpuTensor({n, c, h, w}, dtype, GpuTensorLayout("NCHW"), deviceId) {}

GpuTensor::~GpuTensor() {
    release();
}

GpuTensor &GpuTensor::reshape(const std::vector<int64_t> &shape) {
    return reshape(static_cast<int64_t>(shape.size()), shape.data());
}

GpuTensor &GpuTensor::reshape(int64_t rank, const int64_t *shape) {
    if (rank < 0 || rank > kGpuTensorMaxRank) {
        throw std::invalid_argument("invalid GPU tensor rank");
    }
    std::vector<int64_t> next(rank);
    for (int i = 0; i < rank; ++i) {
        int64_t dim = shape[i];
        if (dim == -1) {
            if (shape_.size() != static_cast<size_t>(rank)) {
                throw std::invalid_argument("-1 dimension requires an existing shape");
            }
            dim = shape_[i];
        }
        if (dim <= 0) {
            throw std::invalid_argument("GPU tensor dimensions must be positive");
        }
        next[i] = dim;
    }
    size_t oldSize = sizeBytes_;
    shape_ = std::move(next);
    updateStrides();
    updateSize();
    if (sizeBytes_ > oldSize) {
        location_ = GpuDataLocation::UNINITIALIZED;
    }
    return *this;
}

void GpuTensor::updateStrides() {
    strides_.resize(shape_.size());
    size_t stride = elementSize();
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
        strides_[i] = stride;
        stride *= static_cast<size_t>(shape_[i]);
    }
}

void GpuTensor::updateSize() {
    sizeBytes_ = static_cast<size_t>(elementCount()) * elementSize();
}

int64_t GpuTensor::elementCount(int startAxis) const {
    if (startAxis < 0 || startAxis >= static_cast<int>(shape_.size())) {
        return 0;
    }
    int64_t count = 1;
    for (size_t i = startAxis; i < shape_.size(); ++i) {
        count *= shape_[i];
    }
    return count;
}

int64_t GpuTensor::elementOffset(int64_t rank, const int64_t *indices) const {
    if (rank < 0 || rank > static_cast<int64_t>(shape_.size())) {
        throw std::out_of_range("GPU tensor index rank");
    }
    int64_t offset = 0;
    for (int64_t i = 0; i < rank; ++i) {
        if (indices[i] < 0 || indices[i] >= shape_[i]) {
            throw std::out_of_range("GPU tensor index");
        }
        offset += indices[i] * static_cast<int64_t>(strides_[i] / elementSize());
    }
    return offset;
}

bool GpuTensor::empty() const {
    return !storage_->hostData() && !storage_->deviceData();
}

GpuTensor &GpuTensor::copyToDevice(bool copy) {
    if (location_ == GpuDataLocation::DEVICE) {
        return *this;
    }
    storage_->deviceData(sizeBytes_, false);
    if (copy && storage_->hostData()) {
        auto contextGuard = storage_->activateContext();
        if (!contextGuard) {
            throw std::runtime_error("failed to activate GPU tensor context");
        }
        checkCudaRuntime(cudaMemcpyAsync(storage_->deviceData(), storage_->hostData(),
                                         sizeBytes_, cudaMemcpyHostToDevice, stream_));
    }
    location_ = GpuDataLocation::DEVICE;
    return *this;
}

GpuTensor &GpuTensor::copyToHost(bool copy) {
    if (location_ == GpuDataLocation::HOST) {
        return *this;
    }
    storage_->hostData(sizeBytes_);
    if (copy && storage_->deviceData()) {
        auto contextGuard = storage_->activateContext();
        if (!contextGuard) {
            throw std::runtime_error("failed to activate GPU tensor context");
        }
        checkCudaRuntime(cudaMemcpyAsync(storage_->hostData(), storage_->deviceData(),
                                         sizeBytes_, cudaMemcpyDeviceToHost, stream_));
        checkCudaRuntime(cudaStreamSynchronize(stream_));
    }
    location_ = GpuDataLocation::HOST;
    return *this;
}

void *GpuTensor::deviceData() const {
    const_cast<GpuTensor *>(this)->copyToDevice(true);
    return storage_->deviceData();
}

void *GpuTensor::hostData() const {
    const_cast<GpuTensor *>(this)->copyToHost(true);
    return storage_->hostData();
}

GpuTensor &GpuTensor::setStream(cudaStream_t stream, bool owner) {
    if (ownsStream_ && stream_ && stream_ != stream) {
        auto contextGuard = storage_->activateContext();
        if (!contextGuard) {
            throw std::runtime_error("failed to activate GPU tensor context");
        }
        checkCudaRuntime(cudaStreamDestroy(stream_));
    }
    stream_ = stream;
    ownsStream_ = owner;
    storage_->setStream(stream);
    return *this;
}

GpuTensor &GpuTensor::synchronize() {
    auto contextGuard = storage_->activateContext();
    if (!contextGuard) {
        throw std::runtime_error("failed to activate GPU tensor context");
    }
    checkCudaRuntime(cudaStreamSynchronize(stream_));
    return *this;
}

template <typename T>
void fillValues(T *data, size_t count, T value) {
    std::fill(data, data + count, value);
}

GpuTensor &GpuTensor::fill(float value) {
    copyToHost(false);
    size_t count = static_cast<size_t>(elementCount());
    switch (dtype_) {
        case GpuDataType::FP32:
            fillValues(static_cast<float *>(storage_->hostData()), count, value);
            break;
        case GpuDataType::FP16: {
            __half half = __float2half(value);
            fillValues(reinterpret_cast<__half *>(storage_->hostData()), count, half);
            break;
        }
        case GpuDataType::INT32:
            fillValues(static_cast<int32_t *>(storage_->hostData()), count,
                       static_cast<int32_t>(value));
            break;
        case GpuDataType::UINT8:
            fillValues(static_cast<uint8_t *>(storage_->hostData()), count,
                       static_cast<uint8_t>(value));
            break;
        default:
            throw std::invalid_argument("fill is not implemented for this GPU tensor type");
    }
    location_ = GpuDataLocation::HOST;
    return *this;
}

GpuTensor &GpuTensor::release() {
    if (storage_) {
        storage_->release();
    }
    shape_.clear();
    strides_.clear();
    sizeBytes_ = 0;
    location_ = GpuDataLocation::UNINITIALIZED;
    if (ownsStream_ && stream_) {
        auto contextGuard = storage_->activateContext();
        if (!contextGuard) {
            throw std::runtime_error("failed to activate GPU tensor context");
        }
        checkCudaRuntime(cudaStreamDestroy(stream_));
    }
    ownsStream_ = false;
    stream_ = nullptr;
    return *this;
}

GpuTensorData GpuTensor::exportData() const {
    GpuTensorData result;
    result.dtype = dtype_;
    result.layout = layout_;
    result.rank = rank();
    for (int i = 0; i < result.rank; ++i) {
        result.shape[i] = shape_[i];
        result.strides[i] = static_cast<int64_t>(strides_[i]);
    }
    result.basePtr = static_cast<uint8_t *>(deviceData());
    return result;
}

}  // namespace video_pipeline::graph
