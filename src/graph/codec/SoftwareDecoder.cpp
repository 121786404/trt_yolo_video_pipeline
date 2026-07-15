#include "SoftwareDecoder.h"
#include "graph/cuda/core/CudaPrimaryContext.h"
#include "utils/logger.h"

#include "graph/cuda/tools/cuda_tools.h"

#include <cstring>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace video_pipeline::codec {

SoftwareDecoder::SoftwareDecoder()
    : m_cuda_context(std::make_unique<video_pipeline::graph::CudaPrimaryContext>(0)) {}

static bool frame_is_full_range(const AVFrame *frame, AVPixelFormat format) {
    return frame->color_range == AVCOL_RANGE_JPEG || format == AV_PIX_FMT_YUVJ420P;
}

static void copy_y_plane(const uint8_t *src,
                         int            src_stride,
                         uint8_t       *dst,
                         int            width,
                         int            height) {
    for (int y = 0; y < height; ++y) {
        const uint8_t *src_row = src + y * src_stride;
        uint8_t       *dst_row = dst + static_cast<size_t>(y) * width;
        std::memcpy(dst_row, src_row, width);
    }
}

static void copy_uv_nv12(const uint8_t *src,
                         int            src_stride,
                         uint8_t       *dst,
                         int            width,
                         int            height) {
    int chroma_height = height / 2;
    for (int y = 0; y < chroma_height; ++y) {
        const uint8_t *src_row = src + y * src_stride;
        uint8_t       *dst_row = dst + static_cast<size_t>(y) * width;
        std::memcpy(dst_row, src_row, width);
    }
}

static void interleave_yuv420_to_nv12(const uint8_t *u_src,
                                      const uint8_t *v_src,
                                      int            u_stride,
                                      int            v_stride,
                                      uint8_t       *uv_dst,
                                      int            width,
                                      int            height) {
    int chroma_width  = width / 2;
    int chroma_height = height / 2;
    for (int y = 0; y < chroma_height; ++y) {
        const uint8_t *u_row  = u_src + y * u_stride;
        const uint8_t *v_row  = v_src + y * v_stride;
        uint8_t       *uv_row = uv_dst + static_cast<size_t>(y) * width;
        for (int x = 0; x < chroma_width; ++x) {
            uint8_t u = u_row[x];
            uint8_t v = v_row[x];
            uv_row[2 * x]     = u;
            uv_row[2 * x + 1] = v;
        }
    }
}

SoftwareDecoder::~SoftwareDecoder() {
    close();
}

bool SoftwareDecoder::open(const Config &config) {
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }
    if (config.codec_id == AV_CODEC_ID_NONE || !config.codec_parameters) {
        ErrorL << "software decoder config is incomplete";
        return false;
    }

    AVCodecID codec_id = config.codec_id;
    const AVCodec *codec = avcodec_find_decoder(codec_id);
    if (!codec) {
        ErrorL << "avcodec_find_decoder failed, codec_id=" << codec_id;
        return false;
    }

    m_codec_ctx = makeAvCodecContext(codec);
    if (!m_codec_ctx) {
        ErrorL << "makeAvCodecContext failed";
        return false;
    }

    auto stream_info = config.codec_parameters;
    if (!ffmpegCallSucceeded(avcodec_parameters_to_context(m_codec_ctx.get(), stream_info),
                             "avcodec_parameters_to_context", __FILE__, __LINE__)) {
        return false;
    }

    m_codec_ctx->flags |= AV_CODEC_FLAG_LOW_DELAY;
    m_codec_ctx->flags2 |= AV_CODEC_FLAG2_FAST;
    m_codec_ctx->width = stream_info->width;
    m_codec_ctx->height = stream_info->height;

    AVDictionary *dict = nullptr;
    av_dict_set(&dict, "threads", "auto", 0);
    av_dict_set(&dict, "zerolatency", "1", 0);
    av_dict_set(&dict, "strict", "-2", 0);
#ifdef AV_CODEC_CAP_TRUNCATED
    if (m_codec_ctx->codec && (m_codec_ctx->codec->capabilities & AV_CODEC_CAP_TRUNCATED)) {
        m_codec_ctx->flags |= AV_CODEC_FLAG_TRUNCATED;
    }
#endif

    int ret = avcodec_open2(m_codec_ctx.get(), codec, &dict);
    av_dict_free(&dict);
    if (ret < 0) {
        char errbuf[256] = {0};
        av_strerror(ret, errbuf, sizeof(errbuf));
        ErrorL << "avcodec_open2 failed: " << errbuf;
        return false;
    }
    return true;
}

int SoftwareDecoder::receive_available(OutputFormat output_format,
                               const FrameHandler &handler,
                               int *frames_received) {
    if (!m_codec_ctx) {
        ErrorL << "m_codec_ctx is nullptr";
        return AVERROR(EINVAL);
    }
    int count = 0;
    while (true) {
        auto frame = makeAvFrame();
        int ret = avcodec_receive_frame(m_codec_ctx.get(), frame.get());
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
            if (frames_received) {
                *frames_received = count;
            }
            return ret;
        }
        if (ret < 0) {
            char errbuf[256] = {0};
            av_strerror(ret, errbuf, sizeof(errbuf));
            ErrorL << "avcodec_receive_frame failed: " << errbuf;
            if (frames_received) {
                *frames_received = count;
            }
            return ret;
        }

        Frame out;
        bool converted = output_format == OutputFormat::BGR
                             ? convert_frame_to_bgr(frame, out)
                             : convert_frame_to_nv12(frame, out);
        if (!converted) {
            if (frames_received) {
                *frames_received = count;
            }
            return AVERROR(EINVAL);
        }
        ++count;
        handler(std::move(out));
    }
}

bool SoftwareDecoder::decode(AvPacketPtr packet,
                     OutputFormat output_format,
                     const FrameHandler &handler) {
    if (!m_codec_ctx || !packet) {
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }

    while (true) {
        int ret = avcodec_send_packet(m_codec_ctx.get(), packet.get());
        if (ret == 0) {
            break;
        }
        if (ret != AVERROR(EAGAIN)) {
            char errbuf[256] = {0};
            av_strerror(ret, errbuf, sizeof(errbuf));
            ErrorL << "avcodec_send_packet failed: " << errbuf;
            return false;
        }

        // FFmpeg 要求 send 返回 EAGAIN 时先 receive，再重送同一个 packet；原实现直接
        // 丢弃该 packet，会导致文件快速到 EOF 而只输出少量帧。
        int received = 0;
        int receive_ret = receive_available(output_format, handler, &received);
        if (receive_ret != AVERROR(EAGAIN) || received == 0) {
            ErrorL << "decoder made no progress while retrying packet";
            return false;
        }
    }

    int receive_ret = receive_available(output_format, handler);
    return receive_ret == AVERROR(EAGAIN) || receive_ret == AVERROR_EOF;
}

bool SoftwareDecoder::drain(OutputFormat output_format, const FrameHandler &handler) {
    if (!m_codec_ctx) {
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }

    while (true) {
        int ret = avcodec_send_packet(m_codec_ctx.get(), nullptr);
        if (ret == 0) {
            break;
        }
        if (ret == AVERROR_EOF) {
            return true;
        }
        if (ret != AVERROR(EAGAIN)) {
            char errbuf[256] = {0};
            av_strerror(ret, errbuf, sizeof(errbuf));
            ErrorL << "avcodec_send_packet(EOS) failed: " << errbuf;
            return false;
        }

        int received = 0;
        int receive_ret = receive_available(output_format, handler, &received);
        if (receive_ret != AVERROR(EAGAIN) || received == 0) {
            ErrorL << "decoder made no progress while sending EOS";
            return false;
        }
    }

    int ret = receive_available(output_format, handler);
    if (ret != AVERROR_EOF) {
        ErrorL << "software decoder did not reach EOF while draining";
        return false;
    }
    return true;
}

bool SoftwareDecoder::convert_frame_to_bgr(AvFramePtr frame, Frame &out) {
    if (!frame || frame->width <= 0 || frame->height <= 0) {
        return false;
    }

    const int width = frame->width;
    const int height = frame->height;
    const auto src_format = static_cast<AVPixelFormat>(frame->format);

    if (!m_bgr_sws_ctx) {
        // Match OpenCV VideoCapture's FFmpeg backend (cap_ffmpeg_impl.hpp):
        // decoded AVFrame -> AV_PIX_FMT_BGR24 with SWS_BICUBIC at source size.
        m_bgr_sws_ctx = SwsContextPtr(
            sws_getContext(width, height, src_format,
                           width, height, AV_PIX_FMT_BGR24,
                           SWS_BICUBIC, nullptr, nullptr, nullptr),
            [](SwsContext *ctx) { sws_freeContext(ctx); });
        if (!m_bgr_sws_ctx) {
            ErrorL << "sws_getContext BGR24 failed, format=" << src_format;
            return false;
        }
    }

    auto bgr_frame = makeAvFrame();
    bgr_frame->width = width;
    bgr_frame->height = height;
    bgr_frame->format = AV_PIX_FMT_BGR24;
    if (av_frame_get_buffer(bgr_frame.get(), 32) < 0) {
        ErrorL << "av_frame_get_buffer BGR24 failed";
        return false;
    }

    int scaled = sws_scale(m_bgr_sws_ctx.get(), frame->data, frame->linesize, 0, height,
                           bgr_frame->data, bgr_frame->linesize);
    if (scaled != height) {
        ErrorL << "sws_scale BGR24 failed, rows=" << scaled;
        return false;
    }

    auto image = video_pipeline::graph::GpuImage::createPacked(
        width, height, video_pipeline::graph::GpuPixelFormat::BGR8);
    const auto &plane = image->plane(0);
    checkCudaRuntime(cudaMemcpy2D(plane.basePtr, plane.rowStride,
                                  bgr_frame->data[0], bgr_frame->linesize[0],
                                  static_cast<size_t>(width) * 3, height,
                                  cudaMemcpyHostToDevice));

    out.image = std::move(image);
    out.width = width;
    out.height = height;
    out.pts = frame->pts;
    out.full_range = frame_is_full_range(frame.get(), src_format);
    return true;
}

bool SoftwareDecoder::convert_frame_to_nv12(AvFramePtr frame, Frame &out) {
    if (!frame) {
        return false;
    }

    int width  = frame->width;
    int height = frame->height;
    if (width <= 0 || height <= 0) {
        return false;
    }

    if ((width & 1) || (height & 1)) {
        ErrorL << "software decode NV12 path expects even frame size: " << width << "x"
               << height;
        return false;
    }

    AVPixelFormat src_format = static_cast<AVPixelFormat>(frame->format);

    size_t bytes = static_cast<size_t>(width) * height * 3 / 2;
    std::vector<uint8_t> nv12_host(bytes);
    uint8_t             *y_dst  = nv12_host.data();
    uint8_t             *uv_dst = y_dst + static_cast<size_t>(width) * height;

    bool converted = true;
    if (src_format == AV_PIX_FMT_NV12) {
        copy_y_plane(frame->data[0], frame->linesize[0], y_dst, width, height);
        copy_uv_nv12(frame->data[1], frame->linesize[1], uv_dst, width, height);
    } else if (src_format == AV_PIX_FMT_YUV420P || src_format == AV_PIX_FMT_YUVJ420P) {
        copy_y_plane(frame->data[0], frame->linesize[0], y_dst, width, height);
        interleave_yuv420_to_nv12(frame->data[1], frame->data[2], frame->linesize[1],
                                  frame->linesize[2], uv_dst, width, height);
    } else {
        converted = false;
    }

    if (!converted) {
        ErrorL << "unsupported software decode pixel format: " << src_format
               << ", fallback to swscale";
        if (!m_sws_ctx) {
            m_sws_ctx = SwsContextPtr(sws_getContext(width,
                                                      height,
                                                      src_format,
                                                      width,
                                                      height,
                                                      AV_PIX_FMT_NV12,
                                                      SWS_FAST_BILINEAR,
                                                      nullptr,
                                                      nullptr,
                                                      nullptr),
                                       [](SwsContext *ctx) { sws_freeContext(ctx); });
            if (!m_sws_ctx) {
                ErrorL << "sws_getContext failed";
                return false;
            }
        }

        auto nv12 = makeAvFrame();
        nv12->width  = width;
        nv12->height = height;
        nv12->format = AV_PIX_FMT_NV12;
        if (av_frame_get_buffer(nv12.get(), 32) < 0) {
            ErrorL << "av_frame_get_buffer failed";
            return false;
        }

        int scaled = sws_scale(m_sws_ctx.get(),
                               frame->data,
                               frame->linesize,
                               0,
                               height,
                               nv12->data,
                               nv12->linesize);
        if (scaled <= 0) {
            ErrorL << "sws_scale failed";
            return false;
        }

        copy_y_plane(nv12->data[0], nv12->linesize[0], y_dst, width, height);
        copy_uv_nv12(nv12->data[1], nv12->linesize[1], uv_dst, width, height);
    }

    bool fullRange = frame_is_full_range(frame.get(), src_format);
    auto image = video_pipeline::graph::GpuImage::createNv12(width, height, width);
    checkCudaRuntime(cudaMemcpy(image->plane(0).basePtr, nv12_host.data(), bytes,
                                cudaMemcpyHostToDevice));

    out.image  = std::move(image);
    out.width  = width;
    out.height = height;
    out.pts    = frame->pts;
    out.full_range = fullRange;
    return true;
}

void SoftwareDecoder::close() {
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return;
    }
    m_bgr_sws_ctx.reset();
    m_sws_ctx.reset();
    m_codec_ctx.reset();
}

}  // namespace video_pipeline::codec
