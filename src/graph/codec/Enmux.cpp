#include "Enmuxer.h"
#include "utils/File.h"
namespace video_pipeline::codec {
Enmuxer::Enmuxer(std::shared_ptr<Encoder> encoder, std::string out_url) {
    m_encoder = encoder;
    m_out_url = out_url;
    if (out_url.find("rtsp://") != std::string::npos) {
        m_format_name = "rtsp";
    } else if (out_url.find("rtmp://") != std::string::npos) {
        m_format_name = "flv";
    } else if (out_url.find("mp4") != std::string::npos) {
        m_format_name = "mp4";
    } else if (out_url.find("flv") != std::string::npos) {
        m_format_name = "flv";
    } else if (out_url.find("jpg") != std::string::npos) {
        m_format_name = "image2";
    } else {
        m_format_name = "mp4";
    }
}

Enmuxer::~Enmuxer() {
    close();
}

bool Enmuxer::open() {
    if (!ffmpegCallSucceeded(
            avformat_alloc_output_context2(&m_format_ctx, nullptr, m_format_name.c_str(),
                                           m_out_url.c_str()),
            "avformat_alloc_output_context2", __FILE__, __LINE__)) {
        return false;
    }
    avformat_new_stream(m_format_ctx, m_encoder->get_codec_ctx()->codec);
    // RTSP 由 avformat_write_header 内部建连，不需要 avio_open
    if (m_format_name != "rtsp") {
        if (!ffmpegCallSucceeded(avio_open(&m_format_ctx->pb, m_out_url.c_str(), AVIO_FLAG_WRITE),
                                 "avio_open", __FILE__, __LINE__)) {
            return false;
        }
    }
    // 写头(avcodec_parameters_from_context + avformat_write_header)推迟到首包：
    // IxEncoder 的 SPS/PPS extradata 在首帧真实 IDR 时才填好，写头必须在那之后。
    return true;
}

bool Enmuxer::write_packet(AvPacketPtr &packet) {
    std::unique_lock<std::mutex> lock(m_mutex);
    if (!m_header_written) {
        AVCodecParameters *par = get_video_stream()->codecpar;
        if (!ffmpegCallSucceeded(
                avcodec_parameters_from_context(par, m_encoder->get_codec_ctx().get()),
                "avcodec_parameters_from_context", __FILE__, __LINE__)) {
            return false;
        }
        // extradata 保留编码器抠到的 Annex-B SPS+PPS(对齐 NVEnc AddHeaderToExtraDataH264：
        // 不清空、不手搓 avcC)。movenc/flvenc 内部会把 Annex-B extradata 转 avcC、包转 AVCC。
        AVDictionary *hdr_opt = nullptr;
        if (m_format_name == "flv") {
            // FLV/RTMP 不支持 avc1/avc3 tag，置 0 让 flvenc 自处理(对齐 NVEnc)
            par->codec_tag = 0;
        } else if (m_format_name == "mp4") {
            if (par->codec_id == AV_CODEC_ID_HEVC) {
                par->codec_tag = MKTAG('h', 'e', 'v', '1');
            } else {
                par->codec_tag = MKTAG('a', 'v', 'c', '1');
            }
            // mp4: SAR 未设(0:0)会让 tkhd width=0，修成 1:1(对齐 NVEnc)
            if (par->sample_aspect_ratio.num * par->sample_aspect_ratio.den <= 0) {
                par->sample_aspect_ratio = AVRational{1, 1};
            }
            av_dict_set(&hdr_opt, "brand", "mp42", 0);
            av_dict_set(&hdr_opt, "movflags", "faststart", 0);
        } else if (m_format_name == "rtsp") {
            av_dict_set(&hdr_opt, "rtsp_transport", "tcp", 0);
        }
        int wr = avformat_write_header(m_format_ctx, hdr_opt ? &hdr_opt : nullptr);
        if (hdr_opt) {
            av_dict_free(&hdr_opt);
        }
        if (!ffmpegCallSucceeded(wr, "avformat_write_header", __FILE__, __LINE__)) {
            return false;
        }
        m_header_written = true;
    }
    // 包原样写裸 Annex-B —— muxer 内部自会转 AVCC(对齐 NVEnc WriteNextFrameInternalOneFrame)。
    packet->stream_index = m_video_stream_index;
    packet->pts      = av_rescale_q(packet->pts, m_encoder->get_time_base(), get_time_base());
    packet->dts      = packet->pts;
    packet->duration = av_rescale_q(m_encoder->get_frame_duration(),
                                    m_encoder->get_time_base(), get_time_base());
    packet->pos      = -1;

    if (!ffmpegCallSucceeded(av_interleaved_write_frame(m_format_ctx, packet.get()),
                             "av_interleaved_write_frame", __FILE__, __LINE__)) {
        return false;
    }
    return true;
}

void Enmuxer::close() {
    std::unique_lock<std::mutex> lock(m_mutex);
    if (m_format_ctx) {
        write_trailer();
        if (m_format_ctx->pb) {
            avio_close(m_format_ctx->pb);
        }
        avformat_free_context(m_format_ctx);
        m_format_ctx = nullptr;
    }
}

void Enmuxer::write_trailer() {
    // 注意：is_write_trailer 必须是【每实例】成员，不能用 static 局部变量。
    // 否则多个 Enmuxer(多路输出/录制) 共享同一标志，第一个写完 trailer 后把标志
    // 置真，其余 muxer 都跳过 av_write_trailer，导致那些 mp4 缺少 moov(无法播放)。
    // 没写过头(从未收到包)就不能写 trailer，否则 av_write_trailer 报错
    if (m_header_written && !m_is_write_trailer &&
        (m_format_name == "mp4" || m_format_name == "jpg" || m_format_name == "rtsp")) {
        av_write_trailer(m_format_ctx);
        m_is_write_trailer = true;
    }
}

}  // namespace video_pipeline::codec
