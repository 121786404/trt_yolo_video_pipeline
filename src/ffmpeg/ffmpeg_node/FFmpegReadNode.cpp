//
// Created by lijin on 2023/12/20.
//

#include "FFmpegReadNode.h"
#if defined(__ILUVATAR__)
#include "ffmpeg/core/IxDecoder.h"
#else
#include "ffmpeg/core/NvDecoder.h"
#endif
#include "graph/core/common/StatusCode.h"
#include <thread>
#include <utility>

#include "ffmpeg/core/SafeAVFormat.h"

namespace Node {
FFmpegReadNode::FFmpegReadNode(const std::string &name,
                               std::string        open_source,
                               bool               cycle)
    : GraphCore::Node(name, GraphCore::NODE_TYPE::SRC_NODE),
      m_open_source(std::move(open_source)),
      m_cycle(cycle) {}

void FFmpegReadNode::worker() {
    int frame_index = 0;

    // corex 是无 parser 解码器：必须从 I 帧(带 SPS/PPS)开始喂，否则解码器无法初始化
    // (不触发分辨率回调、cuvidMapVideoFrame 永久阻塞、一帧不出)。而 mp4 的探测
    // (avformat_find_stream_info)会吃掉开头若干包，导致第一个可读包往往是 P 帧。
    // 故在拿到第一个关键帧之前丢弃所有包(av_read_frame 已在 AVPacket 上标好 AV_PKT_FLAG_KEY)。
    bool wait_key = true;

    // 把 NvDecoder 解出的 GPU NV12 帧逐个发往下游（解码帧已在 GPU，零上传）
    auto emit_frames = [&]() {
        FFmpeg::HwDecoder::Frame f;
        while (m_decoder->get_frame(f)) {
            auto data          = std::make_shared<Data::BaseData>(Data::DataType::FRAME);
            data->data_name    = getName();
            data->GPU_NV12     = f.nv12;
            data->FRAME_INDEX  = frame_index++;
            data->FRAME_WIDTH  = f.width;
            data->FRAME_HEIGHT = f.height;  // 解码器已裁到真实显示高(NV: display_area / corex: display 裁拷)

            // 源帧 PTS 转毫秒，单调化（视频循环时 PTS 归零，检测后补偏移保持连续）
            int64_t pts_ms = (f.pts >= 0)
                ? av_rescale_q(f.pts, m_stream_time_base, AVRational{1, 1000})
                : (int64_t)frame_index * 1000 / std::max(m_fps, 1);
            if (m_last_pts_ms > 0 && pts_ms < m_last_pts_ms - 500) {
                // PTS 突然回退超过 0.5s → 视频循环，加一帧间距让时间轴连续
                int64_t step = m_fps > 0 ? 1000 / m_fps : 33;
                m_pts_offset_ms += m_last_pts_ms + step;
            }
            m_last_pts_ms   = pts_ms;
            data->FRAME_PTS = pts_ms + m_pts_offset_ms;

            send_output_data(data);
        }
    };

    // 送一个压缩包到解码器（必要时先过 BSF 转 Annex-B），随后冲刷已就绪帧
    auto feed = [&](const uint8_t *data, size_t size, int64_t pts) {
        m_decoder->decode(data, size, pts);
        emit_frames();
    };

    while (m_run) {
        auto pkt = alloc_av_packet();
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
            if (m_bsf) {
                if (av_bsf_send_packet(m_bsf, pkt.get()) == 0) {
                    auto fpkt = alloc_av_packet();
                    while (av_bsf_receive_packet(m_bsf, fpkt.get()) == 0) {
                        feed(fpkt->data, fpkt->size, fpkt->pts);
                        av_packet_unref(fpkt.get());
                    }
                }
            } else {
                feed(pkt->data, pkt->size, pkt->pts);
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
                        timeout_cb(getName(), GraphCore::StatusCode::FFMpegReadError,
                                   "节点重连成功");
                        break;
                    } else {
                        ErrorL << "直播流重连中...[第" << i << "次]";
                        std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    }
                }
                continue;
            }
            // 文件 EOF：冲刷延迟帧后按循环/结束处理
            m_decoder->flush();
            emit_frames();
            if (m_cycle) {
                m_demux->seek(0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1000));
                continue;
            }
            m_run = false;  // 文件读完，通知 Pipeline::Wait() 可以停止下游
            break;
        } else {
            ErrorL << "read error";
            if (re == -5 || re == -1) {
                ErrorL << "读取节点错误，重连中。。。";
                for (int i = 0; i < m_max_reconnect; i++) {
                    if (Reconnect()) {
                        ErrorL << "重连成功";
                        wait_key = true;  // 新解码器需重新从 I 帧起步
                        timeout_cb(getName(), GraphCore::StatusCode::FFMpegReadError,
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
                                                 bool               cycle) {
    return std::make_shared<FFmpegReadNode>(name, std::move(open_source), cycle);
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
    if (!m_demux) {
        m_demux = FFmpeg::Demuxer::createShare();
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
        m_decoder = FFmpeg::HwDecoder::createShared(0);
    }
    if (!(m_decoder->open(cid, m_target_width, m_target_height, m_low_latency))) {
        ErrorL << "硬件解码器打开失败";
        return false;
    }

    m_width             = par->width;
    m_height            = par->height;
    m_fps               = m_demux->get_video_stream()->avg_frame_rate.num /
            m_demux->get_video_stream()->avg_frame_rate.den;
    m_bitrate           = par->bit_rate;
    m_stream_time_base  = m_demux->get_video_stream()->time_base;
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
    // 靠 wait_key 续喂新流 IDR 即可恢复。Init() 里 m_decoder 已存在则 open() 直接返回(不重开)。
    m_demux.reset();
    return Init();
}

}  // namespace Node
