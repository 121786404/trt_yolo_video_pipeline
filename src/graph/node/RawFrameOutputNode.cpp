#include "graph/node/RawFrameOutputNode.h"

#include "graph/cuda/core/CudaPrimaryContext.h"
#include "graph/cuda/tools/cuda_tools.h"
#include "utils/logger.h"

#include <cuda_runtime.h>
extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/error.h>
}
#include <cstring>
#include <utility>

namespace video_pipeline::graph {

RawFrameOutputNode::RawFrameOutputNode(std::string name,
                                       std::string output_path,
                                       int         width,
                                       int         height,
                                       int         fps,
                                       int         max_frames)
    : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::MID_NODE),
      m_cuda_context(std::make_unique<CudaPrimaryContext>(0)),
      m_output_path(std::move(output_path)),
      m_width(width),
      m_height(height),
      m_fps(fps > 0 ? fps : 25),
      m_max_frames(max_frames) {}

RawFrameOutputNode::~RawFrameOutputNode() {
    Stop();
    close();
}

bool RawFrameOutputNode::Init() {
    if (m_output_path.empty()) {
        ErrorL << "RawFrameOutputNode output path is empty";
        return false;
    }
    if (m_width > 0 && m_height > 0) {
        return open_if_needed(m_width, m_height);
    }
    return true;
}

bool RawFrameOutputNode::open_if_needed(int width, int height) {
    if (m_format_ctx) {
        return true;
    }
    if (width <= 0 || height <= 0 || (width & 1) || (height & 1)) {
        ErrorL << "invalid y4m frame size: " << width << "x" << height;
        return false;
    }

    m_width  = width;
    m_height = height;

    int ret = avformat_alloc_output_context2(&m_format_ctx, nullptr, "yuv4mpegpipe",
                                             m_output_path.c_str());
    if (ret < 0 || !m_format_ctx) {
        char errbuf[256] = {0};
        av_strerror(ret, errbuf, sizeof(errbuf));
        ErrorL << "avformat_alloc_output_context2 failed: " << errbuf;
        return false;
    }

    m_stream = avformat_new_stream(m_format_ctx, nullptr);
    if (!m_stream) {
        ErrorL << "avformat_new_stream failed";
        close();
        return false;
    }

    m_stream->time_base = AVRational{1, m_fps};
    auto *par           = m_stream->codecpar;
    par->codec_type     = AVMEDIA_TYPE_VIDEO;
    par->codec_id       = AV_CODEC_ID_RAWVIDEO;
    par->format         = AV_PIX_FMT_YUV420P;
    par->width          = m_width;
    par->height         = m_height;

    if (!(m_format_ctx->oformat->flags & AVFMT_NOFILE)) {
        ret = avio_open(&m_format_ctx->pb, m_output_path.c_str(), AVIO_FLAG_WRITE);
        if (ret < 0) {
            char errbuf[256] = {0};
            av_strerror(ret, errbuf, sizeof(errbuf));
            ErrorL << "avio_open failed: " << errbuf;
            close();
            return false;
        }
    }

    AVDictionary *opts = nullptr;
    ret = avformat_write_header(m_format_ctx, &opts);
    if (opts) {
        av_dict_free(&opts);
    }
    if (ret < 0) {
        char errbuf[256] = {0};
        av_strerror(ret, errbuf, sizeof(errbuf));
        ErrorL << "avformat_write_header failed: " << errbuf;
        close();
        return false;
    }
    m_header_written = true;
    return true;
}

void RawFrameOutputNode::nv12_to_i420(const uint8_t *nv12, uint8_t *i420) const {
    const int y_size  = m_width * m_height;
    const int uv_size = y_size / 4;

    const uint8_t *src_y  = nv12;
    const uint8_t *src_uv = nv12 + y_size;
    uint8_t       *dst_y  = i420;
    uint8_t       *dst_u  = i420 + y_size;
    uint8_t       *dst_v  = dst_u + uv_size;

    std::memcpy(dst_y, src_y, y_size);
    for (int y = 0; y < m_height / 2; ++y) {
        const uint8_t *row = src_uv + y * m_width;
        uint8_t       *u   = dst_u + y * (m_width / 2);
        uint8_t       *v   = dst_v + y * (m_width / 2);
        for (int x = 0; x < m_width / 2; ++x) {
            u[x] = row[2 * x];
            v[x] = row[2 * x + 1];
        }
    }
}

bool RawFrameOutputNode::write_y4m_packet(const uint8_t *i420, int64_t pts) {
    AVPacket pkt;
    av_init_packet(&pkt);
    pkt.data         = const_cast<uint8_t *>(i420);
    pkt.size         = m_width * m_height * 3 / 2;
    pkt.stream_index = m_stream->index;
    pkt.pts          = pts;
    pkt.dts          = pts;
    pkt.duration     = 1;
    pkt.pos          = -1;

    int ret = av_interleaved_write_frame(m_format_ctx, &pkt);
    if (ret < 0) {
        char errbuf[256] = {0};
        av_strerror(ret, errbuf, sizeof(errbuf));
        ErrorL << "av_interleaved_write_frame failed: " << errbuf;
        return false;
    }
    return true;
}

video_pipeline::graph::BaseData::ptr RawFrameOutputNode::handle_data(video_pipeline::graph::BaseData::ptr data) {
    if (!data || !data->GPU_IMAGE || !data->GPU_IMAGE->isNv12()) {
        ErrorL << "RawFrameOutputNode expects an NV12 GpuImage";
        return data;
    }
    if (m_max_frames > 0 && m_frame_count >= m_max_frames) {
        return data;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        ErrorL << "RawFrameOutputNode failed to activate CUDA context";
        return data;
    }

    std::lock_guard<std::mutex> lock(m_mutex);
    const int width  = data->GPU_IMAGE->width();
    const int height = data->GPU_IMAGE->height();
    if (!open_if_needed(width, height)) {
        return data;
    }

    const size_t frame_bytes = static_cast<size_t>(m_width) * m_height * 3 / 2;
    if (m_nv12_host.size() < frame_bytes) {
        m_nv12_host.resize(frame_bytes);
        m_i420_host.resize(frame_bytes);
    }

    const auto &yPlane = data->GPU_IMAGE->plane(0);
    const auto &uvPlane = data->GPU_IMAGE->plane(1);
    checkCudaRuntime(cudaMemcpy2D(m_nv12_host.data(), width, yPlane.basePtr,
                                  yPlane.rowStride, width, height,
                                  cudaMemcpyDeviceToHost));
    checkCudaRuntime(cudaMemcpy2D(m_nv12_host.data() + static_cast<size_t>(width) * height,
                                  width, uvPlane.basePtr, uvPlane.rowStride,
                                  width, height / 2, cudaMemcpyDeviceToHost));
    nv12_to_i420(m_nv12_host.data(), m_i420_host.data());

    int64_t pts = m_frame_count;
    if (!write_y4m_packet(m_i420_host.data(), pts)) {
        return data;
    }
    ++m_frame_count;
    return data;
}

void RawFrameOutputNode::close() {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_format_ctx) {
        return;
    }
    if (m_header_written) {
        av_write_trailer(m_format_ctx);
    }
    if (m_format_ctx->pb) {
        avio_close(m_format_ctx->pb);
    }
    avformat_free_context(m_format_ctx);
    m_format_ctx      = nullptr;
    m_stream          = nullptr;
    m_header_written  = false;
}

}  // namespace video_pipeline::graph
