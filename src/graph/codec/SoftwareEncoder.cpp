#include "SoftwareEncoder.h"

#include "graph/cuda/core/CudaPrimaryContext.h"
#include "graph/cuda/tools/cuda_tools.h"
#include "utils/logger.h"

namespace video_pipeline::codec {
namespace {

bool log_av_error(const char *operation, int code) {
    char error[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(code, error, sizeof(error));
    ErrorL << operation << " failed: " << error << " (" << code << ")";
    return false;
}

}  // namespace

SoftwareEncoder::SoftwareEncoder(AVCodecID codec_id, int width, int height, int fps, int bitrate)
    : Encoder(codec_id, width, height, fps, bitrate),
      m_cuda_context(std::make_unique<video_pipeline::graph::CudaPrimaryContext>(0)) {}

SoftwareEncoder::~SoftwareEncoder() {
    close();
}

bool SoftwareEncoder::open() {
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }
    const char *codec_name = nullptr;
    if (m_codec_id == AV_CODEC_ID_H264) {
        codec_name = "libx264";
    } else if (m_codec_id == AV_CODEC_ID_HEVC) {
        codec_name = "libx265";
    } else {
        ErrorL << "software encoder only supports H.264/H.265";
        return false;
    }

    const AVCodec *codec = avcodec_find_encoder_by_name(codec_name);
    if (!codec) {
        ErrorL << "FFmpeg encoder not found: " << codec_name;
        return false;
    }

    m_codec_ctx = makeAvCodecContext(codec);
    if (!m_codec_ctx) {
        return false;
    }
    m_codec_ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    m_codec_ctx->codec_id = codec->id;
    m_codec_ctx->width = m_width;
    m_codec_ctx->height = m_height;
    m_codec_ctx->bit_rate = m_bitrate;
    m_codec_ctx->time_base = AVRational{1, m_fps};
    m_codec_ctx->framerate = AVRational{m_fps, 1};
    m_codec_ctx->gop_size = 50;
    m_codec_ctx->max_b_frames = 0;
    m_codec_ctx->pix_fmt = AV_PIX_FMT_YUV420P;
    m_codec_ctx->thread_count = 1;

    AVDictionary *options = nullptr;
    av_dict_set(&options, "preset", "veryfast", 0);
    av_dict_set(&options, "tune", "zerolatency", 0);
    av_dict_set(&options, "threads", "1", 0);
    av_dict_set(&options, "profile", m_codec_id == AV_CODEC_ID_HEVC ? "main" : "baseline", 0);
    if (m_codec_id == AV_CODEC_ID_HEVC) {
        av_dict_set(&options, "x265-params", "log-level=error:pools=none:frame-threads=1", 0);
    }
    int ret = avcodec_open2(m_codec_ctx.get(), codec, &options);
    av_dict_free(&options);
    if (ret < 0) {
        return log_av_error("avcodec_open2", ret);
    }

    m_sws_ctx = SwsContextPtr(
        sws_getContext(m_width, m_height, AV_PIX_FMT_BGR24,
                       m_width, m_height, AV_PIX_FMT_YUV420P,
                       SWS_BICUBIC, nullptr, nullptr, nullptr),
        [](SwsContext *ctx) { sws_freeContext(ctx); });
    if (!m_sws_ctx) {
        ErrorL << "sws_getContext BGR24 to YUV420P failed";
        close();
        return false;
    }
    m_yuv_frame = makeAvFrame();
    m_yuv_frame->format = AV_PIX_FMT_YUV420P;
    m_yuv_frame->width = m_width;
    m_yuv_frame->height = m_height;
    if (av_frame_get_buffer(m_yuv_frame.get(), 32) < 0) {
        ErrorL << "allocate software encoder YUV420P frame failed";
        close();
        return false;
    }

    m_next_pts = 0;
    m_eos_sent = false;
    InfoL << "FFmpeg software encoder opened: " << codec_name << " "
          << m_width << "x" << m_height << "@" << m_fps;
    return true;
}

bool SoftwareEncoder::encode(const video_pipeline::graph::GpuImage &image, AvPacketPtr &packet, int64_t pts) {
    if (!m_codec_ctx || !m_sws_ctx || !m_yuv_frame || !packet) {
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }
    if (image.format() != video_pipeline::graph::GpuPixelFormat::BGR8 || image.width() != m_width ||
        image.height() != m_height) {
        ErrorL << "SoftwareEncoder expects matching BGR8 GpuImage, got "
               << image.width() << "x" << image.height();
        return false;
    }

    const auto &plane = image.plane(0);
    size_t row_bytes = static_cast<size_t>(m_width) * 3;
    m_bgr_host.resize(row_bytes * m_height);
    checkCudaRuntime(cudaMemcpy2D(m_bgr_host.data(), row_bytes,
                                  plane.basePtr, plane.rowStride,
                                  row_bytes, m_height, cudaMemcpyDeviceToHost));

    if (av_frame_make_writable(m_yuv_frame.get()) < 0) {
        ErrorL << "software encoder YUV frame is not writable";
        return false;
    }
    const uint8_t *src_data[4] = {m_bgr_host.data(), nullptr, nullptr, nullptr};
    int src_linesize[4] = {static_cast<int>(row_bytes), 0, 0, 0};
    int rows = sws_scale(m_sws_ctx.get(), src_data, src_linesize, 0, m_height,
                         m_yuv_frame->data, m_yuv_frame->linesize);
    if (rows != m_height) {
        ErrorL << "BGR24 to YUV420P sws_scale failed, rows=" << rows;
        return false;
    }

    m_yuv_frame->pts = pts != AV_NOPTS_VALUE
                           ? av_rescale_q(pts, AVRational{1, 1000}, get_time_base())
                           : m_next_pts;
    m_next_pts = m_yuv_frame->pts + 1;

    int ret = avcodec_send_frame(m_codec_ctx.get(), m_yuv_frame.get());
    if (ret < 0) {
        return log_av_error("avcodec_send_frame", ret);
    }

    ret = avcodec_receive_packet(m_codec_ctx.get(), packet.get());
    if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
        return false;
    }
    if (ret < 0) {
        return log_av_error("avcodec_receive_packet", ret);
    }
    return true;
}

bool SoftwareEncoder::flush(AvPacketPtr &packet) {
    if (!m_codec_ctx || !packet) {
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }
    if (!m_eos_sent) {
        int ret = avcodec_send_frame(m_codec_ctx.get(), nullptr);
        if (ret < 0 && ret != AVERROR_EOF) {
            return log_av_error("avcodec_send_frame(EOS)", ret);
        }
        m_eos_sent = true;
    }

    int ret = avcodec_receive_packet(m_codec_ctx.get(), packet.get());
    if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
        return false;
    }
    if (ret < 0) {
        return log_av_error("avcodec_receive_packet(flush)", ret);
    }
    return true;
}

void SoftwareEncoder::close() {
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return;
    }
    m_sws_ctx.reset();
    m_yuv_frame.reset();
    m_bgr_host.clear();
    m_codec_ctx.reset();
    m_next_pts = 0;
    m_eos_sent = false;
}

}  // namespace video_pipeline::codec
