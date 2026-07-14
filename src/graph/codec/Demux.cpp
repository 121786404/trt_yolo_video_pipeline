#include "Demuxer.h"

namespace video_pipeline::codec {

bool Demuxer::open(const std::string &url) {
    if (url.find("mp4") != std::string::npos) {
        m_suffix = "mp4";
    }
    av_dict_set(&opt, "preset", "ultrafast", 0);
    av_dict_set(&opt, "rtsp_transport", "tcp", 0);
    av_dict_set(&opt, "stimeout", "3000000", 0);
    av_dict_set(&opt, "buffer_size", "1024000", 0);
    if (url.find("rtmp") == std::string::npos) {
        av_dict_set(&opt, "timeout", "10000000", 0);
    }
    av_dict_set(&opt, "fflags", "nobuffer", 0);
    bool is_stream = url.find("rtsp://") != std::string::npos ||
                     url.find("rtmp://") != std::string::npos;
    if (!is_stream) {
        // nobuffer 适合直播低延迟，但会让 find_stream_info 探测期间读取的本地文件包
        // 无法从 av_read_frame 重新取出。文件输入保留 FFmpeg probe 缓存，无需 seek(0)。
        av_dict_set(&opt, "fflags", nullptr, 0);
    }
    // 打开上下文
    if (!ffmpegCallSucceeded(avformat_open_input(&m_format_ctx, url.c_str(), nullptr, &opt),
                             "avformat_open_input", __FILE__, __LINE__)) {
        return false;
    }

    const char *format_name = m_format_ctx->iformat ? m_format_ctx->iformat->name : nullptr;
    bool is_image = format_name && std::string(format_name).find("image2") != std::string::npos;
    if (!is_image) {
        if (!ffmpegCallSucceeded(avformat_find_stream_info(m_format_ctx, nullptr),
                                 "avformat_find_stream_info", __FILE__, __LINE__)) {
            return false;
        }
    }
    // 查找视频流
    for (int i = 0; i < m_format_ctx->nb_streams; i++) {
        if (m_format_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            m_video_stream_index = i;
            break;
        }
    }
    if (m_video_stream_index == -1) {
        m_format_ctx = nullptr;
        return false;
    }
    av_dump_format(m_format_ctx, 0, url.c_str(), 0);
    return true;
}

int Demuxer::read_packet(AvPacketPtr &packet) {
    if (!m_format_ctx) {
        return -1;
    }
    return av_read_frame(m_format_ctx, packet.get());
}

void Demuxer::close() {
    if (opt) {
        av_dict_free(&opt);
    }
    if (m_format_ctx) {
        avformat_close_input(&m_format_ctx);
        avformat_free_context(m_format_ctx);
    }
}

Demuxer::~Demuxer() {
    close();
}

void Demuxer::seek(int64_t timestamp) {
    if (!m_format_ctx) {
        return;
    }
    av_seek_frame(m_format_ctx, m_video_stream_index, timestamp, AVSEEK_FLAG_BACKWARD);
}
}  // namespace video_pipeline::codec
