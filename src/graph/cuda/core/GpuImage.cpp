#include "graph/data/GpuImage.h"

#include "graph/cuda/core/GpuMemory.h"

#include <stdexcept>

namespace video_pipeline::graph {

int GpuImage::packedChannels(GpuPixelFormat format) {
    switch (format) {
        case GpuPixelFormat::BGR8:
        case GpuPixelFormat::RGB8: return 3;
        case GpuPixelFormat::GRAY8: return 1;
        default: return 0;
    }
}

std::shared_ptr<GpuImage> GpuImage::createNv12(
    int width, int height, int rowStride, cudaStream_t stream, int deviceId) {
    if (width <= 0 || height <= 0 || (width & 1) || (height & 1)) {
        throw std::invalid_argument("NV12 dimensions must be positive and even");
    }
    if (rowStride == 0) {
        rowStride = width;
    }
    if (rowStride < width) {
        throw std::invalid_argument("NV12 row stride is smaller than width");
    }

    auto image = std::shared_ptr<GpuImage>(new GpuImage());
    image->storage_ = std::make_shared<GpuBuffer>(deviceId);
    image->storage_->setStream(stream);
    size_t yBytes = static_cast<size_t>(rowStride) * height;
    size_t total = yBytes + static_cast<size_t>(rowStride) * (height / 2);
    auto *base = static_cast<uint8_t *>(image->storage_->deviceData(total, false));

    image->data_.format = GpuPixelFormat::NV12;
    image->data_.numPlanes = 2;
    image->data_.planes[0] = {width, height, rowStride, base};
    image->data_.planes[1] = {width / 2, height / 2, rowStride, base + yBytes};
    return image;
}

std::shared_ptr<GpuImage> GpuImage::createYuv420p(
    int width, int height, int yRowStride, int uvRowStride,
    cudaStream_t stream, int deviceId) {
    if (width <= 0 || height <= 0 || (width & 1) || (height & 1)) {
        throw std::invalid_argument("YUV420P dimensions must be positive and even");
    }
    if (yRowStride == 0) {
        yRowStride = width;
    }
    if (uvRowStride == 0) {
        uvRowStride = width / 2;
    }
    if (yRowStride < width || uvRowStride < width / 2) {
        throw std::invalid_argument("YUV420P row stride is too small");
    }

    auto image = std::shared_ptr<GpuImage>(new GpuImage());
    image->storage_ = std::make_shared<GpuBuffer>(deviceId);
    image->storage_->setStream(stream);
    size_t yBytes = static_cast<size_t>(yRowStride) * height;
    size_t uvBytes = static_cast<size_t>(uvRowStride) * (height / 2);
    auto *base = static_cast<uint8_t *>(image->storage_->deviceData(
        yBytes + uvBytes * 2, false));

    image->data_.format = GpuPixelFormat::YUV420P;
    image->data_.numPlanes = 3;
    image->data_.planes[0] = {width, height, yRowStride, base};
    image->data_.planes[1] = {width / 2, height / 2, uvRowStride, base + yBytes};
    image->data_.planes[2] = {width / 2, height / 2, uvRowStride, base + yBytes + uvBytes};
    return image;
}

std::shared_ptr<GpuImage> GpuImage::createPacked(
    int width, int height, GpuPixelFormat format, int rowStride,
    cudaStream_t stream, int deviceId) {
    int channels = packedChannels(format);
    if (width <= 0 || height <= 0 || channels == 0) {
        throw std::invalid_argument("invalid packed GPU image format or dimensions");
    }
    int minimumStride = width * channels;
    if (rowStride == 0) {
        rowStride = minimumStride;
    }
    if (rowStride < minimumStride) {
        throw std::invalid_argument("packed image row stride is too small");
    }

    auto image = std::shared_ptr<GpuImage>(new GpuImage());
    image->storage_ = std::make_shared<GpuBuffer>(deviceId);
    image->storage_->setStream(stream);
    auto *base = static_cast<uint8_t *>(image->storage_->deviceData(
        static_cast<size_t>(rowStride) * height, false));
    image->data_.format = format;
    image->data_.numPlanes = 1;
    image->data_.planes[0] = {width, height, rowStride, base};
    return image;
}

std::shared_ptr<GpuImage> GpuImage::wrap(
    const GpuImageData &data, std::shared_ptr<void> owner, Cleanup cleanup) {
    auto image = std::shared_ptr<GpuImage>(new GpuImage());
    image->data_ = data;
    image->externalOwner_ = std::move(owner);
    image->cleanup_ = std::move(cleanup);
    image->validate();
    return image;
}

GpuImage::~GpuImage() {
    if (cleanup_) {
        cleanup_(data_);
    }
}

void GpuImage::validate() const {
    if (data_.numPlanes <= 0 || data_.numPlanes > kGpuImageMaxPlanes) {
        throw std::invalid_argument("invalid GPU image plane count");
    }
    for (int i = 0; i < data_.numPlanes; ++i) {
        const auto &p = data_.planes[i];
        if (!p.basePtr || p.width <= 0 || p.height <= 0 || p.rowStride <= 0) {
            throw std::invalid_argument("invalid GPU image plane");
        }
    }
    if (data_.format == GpuPixelFormat::NV12) {
        const auto &y = data_.planes[0];
        const auto &uv = data_.planes[1];
        if (data_.numPlanes != 2 || (y.width & 1) || (y.height & 1) || y.rowStride < y.width ||
            uv.width != y.width / 2 || uv.height != y.height / 2 || uv.rowStride != y.rowStride) {
            throw std::invalid_argument("invalid NV12 GPU image layout");
        }
        return;
    }
    if (data_.format == GpuPixelFormat::YUV420P) {
        const auto &y = data_.planes[0];
        const auto &u = data_.planes[1];
        const auto &v = data_.planes[2];
        if (data_.numPlanes != 3 || (y.width & 1) || (y.height & 1) || y.rowStride < y.width ||
            u.width != y.width / 2 || u.height != y.height / 2 || v.width != u.width ||
            v.height != u.height || u.rowStride < u.width || v.rowStride < v.width) {
            throw std::invalid_argument("invalid YUV420P GPU image layout");
        }
        return;
    }
    int channels = packedChannels(data_.format);
    if (channels == 0 || data_.numPlanes != 1 ||
        data_.planes[0].rowStride < data_.planes[0].width * channels) {
        throw std::invalid_argument("invalid packed GPU image layout");
    }
}

const GpuImagePlane &GpuImage::plane(int index) const {
    if (index < 0 || index >= data_.numPlanes) {
        throw std::out_of_range("GPU image plane index");
    }
    return data_.planes[index];
}

int GpuImage::width() const {
    return data_.numPlanes ? data_.planes[0].width : 0;
}

int GpuImage::height() const {
    return data_.numPlanes ? data_.planes[0].height : 0;
}

}  // namespace video_pipeline::graph
