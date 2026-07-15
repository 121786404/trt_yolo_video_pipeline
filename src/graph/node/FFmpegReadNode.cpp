//
// Created by lijin on 2023/12/20.
//

#include "graph/node/FFmpegReadNode.h"
#include "graph/codec/Demuxer.h"
#include "graph/codec/HardwareDecoder.h"
#include "graph/codec/SoftwareDecoder.h"
#include "graph/data/ControlData.h"

#include <algorithm>
#include <thread>
#include <utility>

#include "graph/codec/SafeAVFormat.h"
#include "utils/logger.h"

namespace video_pipeline::graph {

FFmpegReadNode::FFmpegReadNode(const std::string &name,
                               std::string        open_source,
                               bool               cycle,
                               int                device_id)
    : FFmpegReadNode(name, std::move(open_source), true, cycle,
                     FFmpegReadOutputFormat::NV12, device_id) {}

FFmpegReadNode::FFmpegReadNode(const std::string &name,
                               std::string        open_source,
                               bool               use_hardware_decoder,
                               bool               cycle,
                               FFmpegReadOutputFormat output_format,
                               int                device_id)
    : video_pipeline::graph::Node(name, video_pipeline::graph::NODE_TYPE::SRC_NODE),
      m_open_source(std::move(open_source)),
      m_cycle(cycle),
      m_use_hardware_decoder(use_hardware_decoder),
      m_output_format(output_format),
      m_device_id(device_id) {}

void FFmpegReadNode::worker() {
    int frame_index = 0;

    // corex 是无 parser 解码器：必须从 I 帧(带 SPS/PPS)开始喂，否则解码器无法初始化
    // (不触发分辨率回调、cuvidMapVideoFrame 永久阻塞、一帧不出)。而 mp4 的探测
    // (avformat_find_stream_info)会吃掉开头若干包，导致第一个可读包往往是 P 帧。
    // 故在拿到第一个关键帧之前丢弃所有包(av_read_frame 已在 AVPacket 上标好 AV_PKT_FLAG_KEY)。
    bool wait_key = true;

    auto emit_frame = [&](const std::shared_ptr<video_pipeline::graph::GpuImage> &image,
                          int width, int height, int64_t pts, bool full_range) {
        int current_index = frame_index++;
        auto data          = std::make_shared<video_pipeline::graph::BaseData>(video_pipeline::graph::DataType::FRAME);
        data->data_name    = getName();
        data->GPU_IMAGE    = image;
        data->FRAME_INDEX  = current_index;
        data->FRAME_WIDTH  = width;
        data->FRAME_HEIGHT = height;  // 解码器已裁到真实显示高(NV: display_area / corex: display 裁拷)
        data->YUV_CONVERSION_PROFILE = full_range
            ? video_pipeline::graph::YuvConversionProfile::FULL_LIBSWSCALE
            : video_pipeline::graph::YuvConversionProfile::LIMITED_LIBSWSCALE;

        // 源帧 PTS 转毫秒，单调化（视频循环时 PTS 归零，检测后补偏移保持连续）
        int64_t pts_ms = (pts >= 0)
            ? av_rescale_q(pts, m_stream_time_base, AVRational{1, 1000})
            : static_cast<int64_t>(current_index) * 1000 / std::max(m_fps, 1);
        if (m_last_pts_ms > 0 && pts_ms < m_last_pts_ms - 500) {
            // PTS 突然回退超过 0.5s → 视频循环，加一帧间距让时间轴连续
            int64_t step = m_fps > 0 ? 1000 / m_fps : 33;
            m_pts_offset_ms += m_last_pts_ms + step;
        }
        m_last_pts_ms   = pts_ms;
        data->FRAME_PTS = pts_ms + m_pts_offset_ms;

        send_output_data(data);
    };

    auto decoder_output_format = m_output_format == FFmpegReadOutputFormat::BGR
                                     ? video_pipeline::codec::Decoder::OutputFormat::BGR
                                     : video_pipeline::codec::Decoder::OutputFormat::NV12;
    auto emit_decoded_frame = [&](video_pipeline::codec::Decoder::Frame &&f) {
        emit_frame(f.image, f.width, f.height, f.pts, f.full_range);
    };

    auto drain_decoder = [&]() -> bool {
        return m_decoder->drain(decoder_output_format, emit_decoded_frame);
    };

    while (m_run) {
        auto pkt = video_pipeline::codec::makeAvPacket();
        int  re  = m_demux->read_packet(pkt);
        if (re == EXIT_SUCCESS) {
            if (pkt->stream_index != m_demux->get_video_stream_index()) {
                continue;  // 忽略非视频帧
            }

            if (wait_key) {
                if (!(pkt->flags & AV_PKT_FLAG_KEY)) {
                    continue;  // 首个关键帧之前的 P 帧一律丢弃
                }
                wait_key = false;
                InfoL << "首个关键帧到达，开始喂解码器";
            }

            if (!m_use_hardware_decoder) {
                if (!m_decoder->decode(pkt, decoder_output_format, emit_decoded_frame)) {
                    ErrorL << "software decode packet failed";
                }
                continue;
            }

            if (m_bsf) {
                if (av_bsf_send_packet(m_bsf, pkt.get()) == 0) {
                    auto fpkt = video_pipeline::codec::makeAvPacket();
                    while (av_bsf_receive_packet(m_bsf, fpkt.get()) == 0) {
                        if (!m_decoder->decode(fpkt, decoder_output_format, emit_decoded_frame)) {
                            ErrorL << "hardware decode packet failed";
                        }
                        av_packet_unref(fpkt.get());
                    }
                }
            } else {
                if (!m_decoder->decode(pkt, decoder_output_format, emit_decoded_frame)) {
                    ErrorL << "hardware decode packet failed";
                }
            }
        } else if (re == AVERROR_EOF) {
            InfoL << "read end of file";
            // 直播流(rtsp/rtmp) 的 EOF = 断流：当作断连重连。【不要先 flush/EOS 解码器】——
            // corex 解码器收到 EOS 会进入终止态、不再解新帧；保留解码器、只重建 demuxer、续喂新 IDR。
            bool is_stream = m_open_source.find("rtsp://") != std::string::npos ||
                             m_open_source.find("rtmp://") != std::string::npos;
            if (is_stream) {
                ErrorL << "直播流断开，重连中。。。";
                for (int i = 0; i < m_max_reconnect; i++) {
                    if (Reconnect()) {
                        ErrorL << "重连成功";
                        wait_key = true;  // 续喂须从 I 帧起步
                        timeout_cb(getName(), video_pipeline::graph::StatusCode::FFMpegReadError,
                                   "节点重连成功");
                        break;
                    } else {
                        ErrorL << "直播流重连中...[第" << i << "次]";
                        std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    }
                }
                continue;
            }
            // 文件循环时不要 flush/EOS：Corex 硬解收到 EOS 后进入终止态，seek(0) 后继续喂同一个
            // decoder 会触发 401。循环播放直接回到开头，并重新等关键帧起步。
            if (m_cycle) {
                m_demux->seek(0);
                wait_key = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(1000));
                continue;
            }
            // 文件结束且不循环：冲刷延迟帧后退出。
            if (!drain_decoder()) {
                ErrorL << "decoder drain failed";
            }
            auto eos = std::make_shared<video_pipeline::graph::ControlData>(video_pipeline::graph::ControlType::EOS);
            eos->data_name = getName();
            send_output_data(eos);
            m_run = false;  // 文件读完，通知 video_pipeline::graph::Wait() 可以停止下游
            break;
        } else {
            ErrorL << "read error";
            if (re == -5 || re == -1) {
                ErrorL << "读取节点错误，重连中。。。";
                for (int i = 0; i < m_max_reconnect; i++) {
                    if (Reconnect()) {
                        ErrorL << "重连成功";
                        wait_key = true;  // 新解码器需重新从 I 帧起步
                        timeout_cb(getName(), video_pipeline::graph::StatusCode::FFMpegReadError,
                                   "节点重连成功");
                        break;
                    } else {
                        ErrorL << "读取节点重连中...[第" << i << "次]";
                        std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    }
                }
            }
            continue;
        }
    }
}

FFmpegReadNode::ptr FFmpegReadNode::CreateShared(const std::string &name,
                                                 std::string        open_source,
                                                 bool               cycle,
                                                 int                device_id) {
    return std::make_shared<FFmpegReadNode>(name, std::move(open_source), cycle, device_id);
}

FFmpegReadNode::ptr FFmpegReadNode::CreateShared(const std::string &name,
                                                 std::string        open_source,
                                                 bool               use_hardware_decoder,
                                                 bool               cycle,
                                                 int                device_id) {
    return std::make_shared<FFmpegReadNode>(name, std::move(open_source),
                                            use_hardware_decoder, cycle,
                                            FFmpegReadOutputFormat::NV12, device_id);
}

std::tuple<int, int, int, int64_t> FFmpegReadNode::get_video_info() const {
    return std::make_tuple(m_width, m_height, m_fps, m_bitrate);
}

FFmpegReadNode::~FFmpegReadNode() {
    Stop();
    if (m_bsf) {
        av_bsf_free(&m_bsf);
        m_bsf = nullptr;
    }
}

bool FFmpegReadNode::Init() {
    if (m_use_hardware_decoder && m_output_format != FFmpegReadOutputFormat::NV12) {
        ErrorL << "hardware decode only supports GPU NV12 output";
        return false;
    }
    if (!m_demux) {
        m_demux = video_pipeline::codec::Demuxer::createShare();
    }
    if (!(m_demux->open(m_open_source))) {
        ErrorL << "open url " << m_open_source << "failed";
        return false;
    }

    AVCodecID cid = m_demux->get_video_codec_id();

    // mp4/mkv 等封装里 H264/HEVC 是 AVCC(长度前缀)，NVDEC parser 需要 Annex-B(起始码)。
    // 仅当 extradata 是 AVCC 配置(首字节=1)时挂 mp4toannexb BSF；裸流/RTSP(已 Annex-B)直送。
    if (m_bsf) {
        av_bsf_free(&m_bsf);
        m_bsf = nullptr;
    }
    auto par     = m_demux->get_video_stream()->codecpar;
    bool is_avcc = par->extradata && par->extradata_size > 3 && par->extradata[0] == 1;
    if (is_avcc) {
        const char *bsf_name = (cid == AV_CODEC_ID_HEVC) ? "hevc_mp4toannexb" : "h264_mp4toannexb";
        const AVBitStreamFilter *bsf = av_bsf_get_by_name(bsf_name);
        if (bsf && av_bsf_alloc(bsf, &m_bsf) == 0) {
            avcodec_parameters_copy(m_bsf->par_in, par);
            m_bsf->time_base_in = m_demux->get_video_stream()->time_base;
            if (av_bsf_init(m_bsf) < 0) {
                ErrorL << bsf_name << " init 失败";
                av_bsf_free(&m_bsf);
                m_bsf = nullptr;
            }
        }
    }

    if (!m_decoder) {
        if (m_use_hardware_decoder) {
            m_decoder = video_pipeline::codec::HardwareDecoder::createShared(m_device_id);
        } else {
            m_decoder = video_pipeline::codec::SoftwareDecoder::createShared();
        }
    }
    video_pipeline::codec::Decoder::Config decoder_config;
    decoder_config.codec_id         = cid;
    decoder_config.codec_parameters = par;
    decoder_config.target_width     = m_target_width;
    decoder_config.target_height    = m_target_height;
    decoder_config.low_latency      = m_low_latency;
    decoder_config.full_range       = par->color_range == AVCOL_RANGE_JPEG ||
                                      par->format == AV_PIX_FMT_YUVJ420P;
    if (!m_decoder->open(decoder_config)) {
        ErrorL << (m_use_hardware_decoder ? "硬件解码器打开失败" : "软件解码器打开失败");
        return false;
    }

    m_width            = par->width;
    m_height           = par->height;
    m_fps              = m_demux->get_video_stream()->avg_frame_rate.num /
        m_demux->get_video_stream()->avg_frame_rate.den;
    m_bitrate          = par->bit_rate;
    m_stream_time_base = m_demux->get_video_stream()->time_base;

    return true;
}

// read error add reconnect
bool FFmpegReadNode::Reconnect() {
    if (m_bsf) {
        av_bsf_free(&m_bsf);
        m_bsf = nullptr;
    }
    // 网络断连只坏 demuxer(socket)，解码器(VPU + 后台取帧线程)是好的：仅重建 demuxer，
    // 保留解码器对象(不 reset)——既不动 primary context、也不重建取帧线程/复用池，
    // 靠 wait_key 续喂新流 IDR 即可恢复。Init() 里硬件解码器已存在则 open() 直接返回。
    m_demux.reset();
    return Init();
}

}  // namespace video_pipeline::graph
