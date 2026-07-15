#include "graph/node/ImageDecodeNode.h"

#include "graph/cuda/core/CudaPrimaryContext.h"
#include "graph/cuda/tools/cuda_tools.h"
#include "graph/cuda/kernels/convert/Convert.cuh"
#include "utils/logger.h"

#include <jpeglib.h>
#ifdef ENABLE_NVJPEG
#include <nvjpeg.h>
#endif

#include <algorithm>
#include <array>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <utility>
#include <vector>

namespace video_pipeline::graph {
namespace {

struct JpegErrorManager {
    jpeg_error_mgr pub;
    jmp_buf        setjmp_buffer;
    char           message[JMSG_LENGTH_MAX] = {0};
};

void jpeg_error_exit(j_common_ptr cinfo) {
    auto *err = reinterpret_cast<JpegErrorManager *>(cinfo->err);
    (*cinfo->err->format_message)(cinfo, err->message);
    longjmp(err->setjmp_buffer, 1);
}

struct HostComponent {
    int                  width  = 0;
    int                  height = 0;
    int                  h_samp = 1;
    int                  v_samp = 1;
    std::vector<uint8_t> data;
};

struct HostYuv420 {
    int                  width  = 0;
    int                  height = 0;
    int                  cw     = 0;
    int                  ch     = 0;
    std::vector<uint8_t> y;
    std::vector<uint8_t> u;
    std::vector<uint8_t> v;
};

bool read_file(const std::string &path, std::vector<uint8_t> &bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        ErrorL << "open image failed: " << path;
        return false;
    }
    in.seekg(0, std::ios::end);
    std::streamoff size = in.tellg();
    if (size <= 0) {
        ErrorL << "empty image file: " << path;
        return false;
    }
    bytes.resize(static_cast<size_t>(size));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char *>(bytes.data()), size);
    return static_cast<bool>(in);
}

bool decode_jpeg_raw_yuv420(const std::vector<uint8_t> &encoded, HostYuv420 &out) {
    jpeg_decompress_struct cinfo{};
    JpegErrorManager       jerr{};
    cinfo.err           = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_error_exit;

    if (setjmp(jerr.setjmp_buffer)) {
        ErrorL << "libjpeg decode failed: " << jerr.message;
        jpeg_destroy_decompress(&cinfo);
        return false;
    }

    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, encoded.data(), encoded.size());
    jpeg_read_header(&cinfo, TRUE);
    cinfo.raw_data_out = TRUE;
    jpeg_start_decompress(&cinfo);

    if (cinfo.num_components != 3 || cinfo.max_h_samp_factor != 2 || cinfo.max_v_samp_factor != 2 ||
        cinfo.comp_info[0].h_samp_factor != 2 || cinfo.comp_info[0].v_samp_factor != 2 ||
        cinfo.comp_info[1].h_samp_factor != 1 || cinfo.comp_info[1].v_samp_factor != 1 ||
        cinfo.comp_info[2].h_samp_factor != 1 || cinfo.comp_info[2].v_samp_factor != 1) {
        ErrorL << "only YUV420 JPEG is supported by ImageDecodeNode software path";
        jpeg_finish_decompress(&cinfo);
        jpeg_destroy_decompress(&cinfo);
        return false;
    }

    std::array<HostComponent, 3> comp;
    for (int c = 0; c < 3; ++c) {
        auto *ci       = cinfo.comp_info + c;
        comp[c].h_samp = ci->h_samp_factor;
        comp[c].v_samp = ci->v_samp_factor;
        comp[c].width  = ci->width_in_blocks * DCTSIZE;
        comp[c].height = ci->height_in_blocks * DCTSIZE;
        comp[c].data.assign(static_cast<size_t>(comp[c].width) * comp[c].height, 0);
    }

    int mcu_rows = cinfo.max_v_samp_factor * DCTSIZE;
    std::array<std::vector<JSAMPROW>, 3> rows;
    JSAMPARRAY arrays[3] = {nullptr, nullptr, nullptr};
    for (int c = 0; c < 3; ++c) {
        int comp_rows = cinfo.comp_info[c].v_samp_factor * DCTSIZE;
        rows[c].resize(comp_rows);
        arrays[c] = rows[c].data();
    }

    while (cinfo.output_scanline < cinfo.output_height) {
        JDIMENSION y0 = cinfo.output_scanline;
        for (int c = 0; c < 3; ++c) {
            int comp_rows = cinfo.comp_info[c].v_samp_factor * DCTSIZE;
            int comp_y0   = static_cast<int>(y0) * comp[c].v_samp / cinfo.max_v_samp_factor;
            for (int r = 0; r < comp_rows; ++r) {
                int yy     = std::min(comp_y0 + r, comp[c].height - 1);
                rows[c][r] = comp[c].data.data() + static_cast<size_t>(yy) * comp[c].width;
            }
        }
        jpeg_read_raw_data(&cinfo, arrays, mcu_rows);
    }

    out.width  = static_cast<int>(cinfo.output_width);
    out.height = static_cast<int>(cinfo.output_height);
    out.cw     = (out.width + 1) >> 1;
    out.ch     = (out.height + 1) >> 1;
    out.y.resize(static_cast<size_t>(out.width) * out.height);
    out.u.resize(static_cast<size_t>(out.cw) * out.ch);
    out.v.resize(static_cast<size_t>(out.cw) * out.ch);

    for (int yy = 0; yy < out.height; ++yy) {
        std::memcpy(out.y.data() + static_cast<size_t>(yy) * out.width,
                    comp[0].data.data() + static_cast<size_t>(yy) * comp[0].width,
                    out.width);
    }
    for (int yy = 0; yy < out.ch; ++yy) {
        std::memcpy(out.u.data() + static_cast<size_t>(yy) * out.cw,
                    comp[1].data.data() + static_cast<size_t>(yy) * comp[1].width,
                    out.cw);
        std::memcpy(out.v.data() + static_cast<size_t>(yy) * out.cw,
                    comp[2].data.data() + static_cast<size_t>(yy) * comp[2].width,
                    out.cw);
    }

    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
}

bool upload_yuv420_to_gpu(const HostYuv420 &host, cudaStream_t stream,
                          std::shared_ptr<video_pipeline::graph::GpuImage> &gpu) {
    if (host.width <= 0 || host.height <= 0) {
        return false;
    }

    size_t y_bytes  = static_cast<size_t>(host.width) * host.height;
    size_t uv_bytes = static_cast<size_t>(host.cw) * host.ch;

    gpu = video_pipeline::graph::GpuImage::createYuv420p(
        host.width, host.height, host.width, host.cw, stream);
    checkCudaRuntime(cudaMemcpyAsync(
        gpu->plane(0).basePtr, host.y.data(), y_bytes, cudaMemcpyHostToDevice, stream));
    checkCudaRuntime(cudaMemcpyAsync(
        gpu->plane(1).basePtr, host.u.data(), uv_bytes, cudaMemcpyHostToDevice, stream));
    checkCudaRuntime(cudaMemcpyAsync(
        gpu->plane(2).basePtr, host.v.data(), uv_bytes, cudaMemcpyHostToDevice, stream));
    return true;
}

bool decode_jpeg_hardware_yuv420(const std::vector<uint8_t> &encoded, cudaStream_t stream,
                                 std::shared_ptr<video_pipeline::graph::GpuImage> &gpu) {
#ifdef ENABLE_NVJPEG
    nvjpegHandle_t    handle = nullptr;
    nvjpegJpegState_t state  = nullptr;

    auto cleanup = [&]() {
        if (state) {
            nvjpegJpegStateDestroy(state);
        }
        if (handle) {
            nvjpegDestroy(handle);
        }
    };

    if (nvjpegCreateSimple(&handle) != NVJPEG_STATUS_SUCCESS ||
        nvjpegJpegStateCreate(handle, &state) != NVJPEG_STATUS_SUCCESS) {
        ErrorL << "nvjpeg decoder create failed";
        cleanup();
        return false;
    }

    int                        components = 0;
    int                        widths[NVJPEG_MAX_COMPONENT]  = {0};
    int                        heights[NVJPEG_MAX_COMPONENT] = {0};
    nvjpegChromaSubsampling_t  subsampling = NVJPEG_CSS_UNKNOWN;
    nvjpegStatus_t info_status = nvjpegGetImageInfo(handle, encoded.data(), encoded.size(),
                                                    &components, &subsampling, widths, heights);
    if (info_status != NVJPEG_STATUS_SUCCESS) {
        ErrorL << "nvjpegGetImageInfo failed, status=" << static_cast<int>(info_status);
        cleanup();
        return false;
    }
    if (components != 3 || subsampling != NVJPEG_CSS_420 || widths[0] <= 0 || heights[0] <= 0) {
        ErrorL << "only YUV420 JPEG is supported by ImageDecodeNode hardware path";
        cleanup();
        return false;
    }

    int width  = widths[0];
    int height = heights[0];
    int cw     = (width + 1) >> 1;
    gpu = video_pipeline::graph::GpuImage::createYuv420p(width, height, width, cw, stream);

    nvjpegImage_t img{};
    img.channel[0] = gpu->plane(0).basePtr;
    img.pitch[0]   = static_cast<unsigned int>(gpu->plane(0).rowStride);
    img.channel[1] = gpu->plane(1).basePtr;
    img.pitch[1]   = static_cast<unsigned int>(gpu->plane(1).rowStride);
    img.channel[2] = gpu->plane(2).basePtr;
    img.pitch[2]   = static_cast<unsigned int>(gpu->plane(2).rowStride);

    nvjpegStatus_t decode_status = nvjpegDecode(handle, state, encoded.data(), encoded.size(),
                                                NVJPEG_OUTPUT_YUV, &img, stream);
    if (decode_status != NVJPEG_STATUS_SUCCESS) {
        ErrorL << "nvjpegDecode(YUV) failed, status=" << static_cast<int>(decode_status);
        cleanup();
        return false;
    }
    checkCudaRuntime(cudaStreamSynchronize(stream));
    cleanup();
    return true;
#else
    (void)encoded;
    (void)stream;
    (void)gpu;
    return false;
#endif
}

}  // namespace

ImageDecodeNode::ImageDecodeNode(std::string name, std::string image_path, bool use_hw)
    : ImageDecodeNode(std::move(name),
                      ImageDecodeConfig{std::move(image_path), use_hw, true,
                                        ImageDecodeOutputFormat::NV12}) {}

ImageDecodeNode::ImageDecodeNode(std::string name, ImageDecodeConfig config)
    : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::SRC_NODE),
      m_cuda_context(std::make_unique<CudaPrimaryContext>(0)),
      m_config(std::move(config)) {}

ImageDecodeNode::~ImageDecodeNode() {
    Stop();
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return;
    }
    if (m_stream) {
        cudaStreamSynchronize(m_stream);
        cudaStreamDestroy(m_stream);
    }
}

bool ImageDecodeNode::Init() {
    if (!video_pipeline::graph::Node::Init()) {
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }
    if (!m_stream) {
        checkCudaRuntime(cudaStreamCreate(&m_stream));
    }
    return true;
}

void ImageDecodeNode::worker() {
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        m_run = false;
        return;
    }
    auto data = std::make_shared<video_pipeline::graph::BaseData>(video_pipeline::graph::DataType::FRAME);
    if (decode_once(data)) {
        send_output_data(data);
    }
    m_run = false;
}

bool ImageDecodeNode::decode_once(video_pipeline::graph::BaseData::ptr &data) {
    std::vector<uint8_t> encoded;
    if (!read_file(m_config.image_path, encoded)) {
        return false;
    }

    std::shared_ptr<video_pipeline::graph::GpuImage> yuv;
    bool                                ok = false;
    if (m_config.use_hw) {
        ok = decode_jpeg_hardware_yuv420(encoded, m_stream, yuv);
        if (!ok && !m_config.fallback_sw) {
            return false;
        }
        if (!ok) {
            ErrorL << "hardware image decode failed, fallback to libjpeg software decode";
        }
    }

    if (!ok) {
        HostYuv420 host;
        if (!decode_jpeg_raw_yuv420(encoded, host)) {
            return false;
        }
        if (!upload_yuv420_to_gpu(host, m_stream, yuv)) {
            return false;
        }
        ok = true;
    }

    data->data_name = getName();
    data->FRAME_INDEX = 0;
    data->STREAM_ID = 0;
    data->FRAME_WIDTH = yuv->width();
    data->FRAME_HEIGHT = yuv->height();
    data->FRAME_PTS = 0;
    data->YUV_CONVERSION_PROFILE = video_pipeline::graph::YuvConversionProfile::FULL_LIBJPEG;

    if ((yuv->width() & 1) || (yuv->height() & 1)) {
        ErrorL << "ImageDecodeNode only supports even-size YUV420 image, got " << yuv->width()
               << "x" << yuv->height();
        return false;
    }

    data->GPU_IMAGE.reset();

    if (m_config.output_format == ImageDecodeOutputFormat::NV12) {
        // Output storage outlives this node's private stream. Allocate it with
        // the synchronous allocator so destruction never uses a stale stream.
        data->GPU_IMAGE = video_pipeline::graph::GpuImage::createNv12(
            yuv->width(), yuv->height(), yuv->width());
        video_pipeline::cuda::packYUV420PlanarToNV12Invoker(*yuv, *data->GPU_IMAGE, m_stream);
        checkCudaRuntime(cudaGetLastError());
    } else if (m_config.output_format == ImageDecodeOutputFormat::BGR) {
        data->GPU_IMAGE = video_pipeline::graph::GpuImage::createPacked(
            yuv->width(), yuv->height(), video_pipeline::graph::GpuPixelFormat::BGR8);
        video_pipeline::cuda::convertYUV420PlanarToBGRInvoker(*yuv, *data->GPU_IMAGE, m_stream);
        checkCudaRuntime(cudaGetLastError());
    }

    checkCudaRuntime(cudaStreamSynchronize(m_stream));

    return true;
}

}  // namespace video_pipeline::graph
