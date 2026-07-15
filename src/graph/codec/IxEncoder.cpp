//
// Iluvatar Corex NVENC 硬件 H.264 编码器实现（单线程直接符号模型）。
// 对齐独立冒烟测试 enc_standalone.cpp（已验证出有效 H264）：
//   喂一帧 NvEncEncodePicture(mapped, size) -> 紧接着 NvEncLockBitstream 取一个就绪输出 ->
//   cuMemcpyDtoH 读出(outputBitstream 是 device 共享显存地址) -> NvEncUnLockBitstream。
//   不起后台线程、不排队（旧的双线程 recv_loop 会 segfault）。
//   收尾发 size=0 的 EOS 让编码器 flush，再 drain 残留。
//
#include "IxEncoder.h"

#if defined(ENABLE_NVENC) && defined(__ILUVATAR__)
#include "utils/logger.h"
#include <algorithm>
#include <cstring>
#include <unistd.h>
#include "graph/codec/SafeAVFormat.h"

namespace video_pipeline::codec {

#define IXENC_CHECK(call, msg)                                                                     \
    do {                                                                                           \
        CUresult __r = (call);                                                                     \
        if (__r != CUDA_SUCCESS) {                                                                 \
            ErrorL << msg << " (CUresult=" << (int)__r << ")";                                     \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

IxEncoder::IxEncoder(AVCodecID codec_id, int width, int height, int fps, int bitrate, int device_id)
    : Encoder(codec_id, width, height, fps, bitrate), m_device_id(device_id) {}

IxEncoder::~IxEncoder() {
    close();
}

bool IxEncoder::init_cuda() {
    // 复用 primary context（与 IxDecoder 共享），GpuImage 的 device plane 可直接执行 D2D 拷贝。
    m_cuda_context = std::make_unique<video_pipeline::graph::CudaPrimaryContext>(m_device_id);
    if (!m_cuda_context->valid()) {
        m_cuda_context.reset();
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }
    if (cuStreamCreate(&m_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
        ErrorL << "cuStreamCreate failed";
        return false;
    }
    return true;
}

// 建会话 + 注册输入缓冲。corex 编码函数均为 nvEncodeAPI.h 直接导出符号，直接调用，不走函数表。
bool IxEncoder::open_session() {
    IX_ENC_CODEC_CONFIG codec_cfg{};
    int ix_codec = (m_codec_id == AV_CODEC_ID_HEVC) ? 12 : 0;  // 0=AVC 12=HEVC
    NvEncGetEncodePresetConfigure(ix_codec, &codec_cfg);
    codec_cfg.gopPresetIdx = IX_ENC_PRESET_IDX_IPP;  // IPPP 连续 P
    // CQP：关闭码率控制，固定 QP 保证每帧画质。
    // rcEnable=1+bitRate 在实际帧率远低于配置帧率时每帧码量 = bitRate/configuredFps，
    // 导致1080P 只有 10KB/帧，画面模糊；CQP 按内容分配，不受帧率影响。
    codec_cfg.rcEnable     = 0;
    codec_cfg.intraQP      = 26;  // QP 23~28 为常用质量范围，值越小越清晰
    codec_cfg.idrPeriod    = m_fps * 2;
    codec_cfg.intraPeriod  = m_fps * 2;
    int nominal_fps         = std::max(m_fps, 1);
    codec_cfg.frameRateInfo = nominal_fps;
    if (m_codec_id == AV_CODEC_ID_H264) {
        // Corex 直接把这组字段写入 SPS VUI。H.264 的 nominal frame rate 为
        // timeScale / (2 * numUnitsInTick)，未设置时会生成无效的 0/1 timing info。
        codec_cfg.numUnitsInTick = 1;
        codec_cfg.timeScale      = static_cast<uint32_t>(nominal_fps * 2);
    } else if (m_codec_id == AV_CODEC_ID_HEVC) {
        // HEVC 的 frame rate 为 timeScale / (numUnitsInTick * numTicksPocDiffOne)。
        // 该字段不设置时 Corex 会在 VPS 中声明 timing info，却写出无效的 timeScale=0。
        codec_cfg.numUnitsInTick     = 1;
        codec_cfg.timeScale          = static_cast<uint32_t>(nominal_fps);
        codec_cfg.numTicksPocDiffOne = 1;
    }

    IX_ENC_INITIALIZE_PARAMS init{};
    init.encodeWidth                    = (uint32_t)m_width;
    init.encodeHeight                   = (uint32_t)m_height;
    init.encodeConfig.srcFormat         = IX_ENC_FORMAT_420;  // NV12/I420 8bit
    init.encodeConfig.bitFormat         = (uint32_t)ix_codec; // 0=AVC 12=HEVC
    init.encodeConfig.outNum            = 3000;                // 预期总编码帧数（checkEncodedCnt=0 不强制终止）
    init.encodeConfig.cbcrInterleave    = 1;                  // NV12 交错 UV
    init.encodeConfig.nv21              = 0;
    init.encodeConfig.encodeCodecConfig = &codec_cfg;

    IXENC_CHECK(NvEncOpenEncodeSessionEx(m_cuda_context->handle(), &m_enc, &init),
                "NvEncOpenEncodeSessionEx failed");

    IXENC_CHECK(NvEncGetFrameSize(m_enc, &m_frame_size), "NvEncGetFrameSize failed");
    if (m_frame_size <= 0) {
        ErrorL << "NvEncGetFrameSize returned invalid size: " << m_frame_size;
        return false;
    }

    // SDK 发送 EOS 需要 host buffer，即使 size=0 也保留该缓冲。
    if (cuMemAllocHost((void **)&m_input_buf, m_frame_size) != CUDA_SUCCESS) {
        ErrorL << "cuMemAllocHost failed for input buffer, size=" << m_frame_size;
        return false;
    }

    // device 输入缓冲：注册/映射一次，encode 每帧从 GpuImage 的 plane D2D 拷入。
    IXENC_CHECK(cuMemAlloc(&m_dev_input, m_frame_size), "cuMemAlloc(dev input) failed");
    NV_ENC_REGISTER_RESOURCE reg{};
    reg.resourceToRegister = (void *)m_dev_input;
    IXENC_CHECK(NvEncRegisterResource(m_enc, &reg), "NvEncRegisterResource failed");
    m_reg_res = reg.registeredResource;
    NV_ENC_MAP_INPUT_RESOURCE map{};
    map.registeredResource = m_reg_res;
    IXENC_CHECK(NvEncMapInputResource(m_enc, &map), "NvEncMapInputResource failed");
    m_mapped_res = map.mappedResource;

    return true;
}

bool IxEncoder::open() {
    if (m_opened) {
        return true;
    }
    if (!init_cuda()) {
        return false;
    }
    bool session_opened = false;
    {
        auto context_guard = m_cuda_context->push();
        if (!context_guard) {
            return false;
        }
        session_opened = open_session();
    }
    // close() releases the retained context, so it must run after the push
    // guard above has restored the caller's context stack.
    if (!session_opened) {
        close();
        return false;
    }
    // extradata 先留空，首帧 IDR 到来后抠取填充；Enmuxer 写头也相应推迟到首包。
    if (!build_param_ctx(nullptr, 0)) {
        close();
        return false;
    }
    m_opened = true;
    InfoL << "IxEncoder(corex NVENC, 单线程) opened: " << m_width << "x" << m_height << "@" << m_fps
          << (m_codec_id == AV_CODEC_ID_HEVC ? " HEVC" : " H264")
          << " CQP=26 frame_size=" << m_frame_size;
    return true;
}

// 用 ffmpeg 的 extract_extradata BSF 从 Annex-B 码流抽 SPS+PPS（带起始码，与 MP4 muxer 用法一致）。
static bool parse_spspps(const uint8_t *data, int size, std::vector<uint8_t> &out,
                          AVCodecID codec_id = AV_CODEC_ID_H264) {
    const AVBitStreamFilter *flt = av_bsf_get_by_name("extract_extradata");
    if (!flt) {
        return false;
    }
    AVBSFContext *bsf = nullptr;
    if (av_bsf_alloc(flt, &bsf) < 0) {
        return false;
    }
    bsf->par_in->codec_id = codec_id;
    if (av_bsf_init(bsf) < 0) {
        av_bsf_free(&bsf);
        return false;
    }
    AVPacket *in = av_packet_alloc();
    if (!in || av_new_packet(in, size) < 0) {
        av_packet_free(&in);
        av_bsf_free(&bsf);
        return false;
    }
    memcpy(in->data, data, size);

    bool      ok   = false;
    AVPacket *outp = av_packet_alloc();
    if (outp && av_bsf_send_packet(bsf, in) == 0) {
        bool drained = false;
        while (!drained) {
            while (av_bsf_receive_packet(bsf, outp) == 0) {
                size_t   sd_size = 0;
                uint8_t *sd = av_packet_get_side_data(outp, AV_PKT_DATA_NEW_EXTRADATA, &sd_size);
                if (sd && sd_size > 0) {
                    out.assign(sd, sd + sd_size);
                    ok = true;
                }
                av_packet_unref(outp);
                if (ok) {
                    break;
                }
            }
            if (ok || drained) {
                break;
            }
            av_bsf_send_packet(bsf, nullptr);
            drained = true;
        }
    }
    av_packet_free(&outp);
    av_packet_free(&in);
    av_bsf_free(&bsf);
    return ok;
}

static bool contains_idr(const uint8_t *data, int size, AVCodecID codec_id) {
    for (int i = 0; i + 4 < size; ++i) {
        int nalu_offset = -1;
        if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0 && data[i + 3] == 1) {
            nalu_offset = i + 4;
        } else if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1) {
            nalu_offset = i + 3;
        }
        if (nalu_offset < 0 || nalu_offset >= size) {
            continue;
        }

        if (codec_id == AV_CODEC_ID_HEVC) {
            int type = (data[nalu_offset] >> 1) & 0x3f;
            if (type == 19 || type == 20) {
                return true;
            }
        } else if ((data[nalu_offset] & 0x1f) == 5) {
            return true;
        }
    }
    return false;
}

bool IxEncoder::build_param_ctx(const uint8_t *extradata, int size) {
    const AVCodec *codec = avcodec_find_encoder(m_codec_id);
    m_param_ctx          = makeAvCodecContext(codec);
    if (!m_param_ctx) {
        ErrorL << "alloc param codec context failed";
        return false;
    }
    m_param_ctx->codec_id   = m_codec_id;
    m_param_ctx->codec_type = AVMEDIA_TYPE_VIDEO;
    m_param_ctx->width      = m_width;
    m_param_ctx->height     = m_height;
    m_param_ctx->pix_fmt    = AV_PIX_FMT_YUV420P;
    m_param_ctx->time_base  = {1, 1000};   // PTS 单位：毫秒，与 get_time_base() 一致
    m_param_ctx->framerate  = {m_fps, 1};  // 仅用于 VUI header，不影响编码质量
    m_param_ctx->bit_rate   = m_bitrate;
    m_param_ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (extradata && size > 0) {
        m_param_ctx->extradata = (uint8_t *)av_mallocz(size + AV_INPUT_BUFFER_PADDING_SIZE);
        memcpy(m_param_ctx->extradata, extradata, size);
        m_param_ctx->extradata_size = size;
    }
    return true;
}

// 喂一帧。NOT_READY(600) 是输入队列暂满的背压，重试。返回 SUCCESS 即输入已被消费、缓冲可复用。
bool IxEncoder::feed_frame(IX_ENC_INPUT_PTR input_ptr) {
    for (int i = 0; i < 20000; ++i) {  // 最多等 ~2s 背压
        CUresult r = NvEncEncodePicture(m_enc, input_ptr, m_frame_size);
        if (r == CUDA_SUCCESS) {
            return true;
        }
        if (r != (CUresult)600 /*CUDA_ERROR_NOT_READY*/) {
            ErrorL << "NvEncEncodePicture failed (CUresult=" << (int)r << ")";
            return false;
        }
        usleep(100);
    }
    ErrorL << "NvEncEncodePicture 持续 NOT_READY，放弃本帧";
    return false;
}

void IxEncoder::push_input_pts(int64_t pts) {
    m_input_pts.push_back(pts);
    if (m_input_pts.size() == 4096) {
        WarnL << "IxEncoder PTS FIFO depth reached " << m_input_pts.size();
    }
}

int64_t IxEncoder::pop_output_pts(int64_t fallback_pts) {
    int64_t out_pts = AV_NOPTS_VALUE;
    if (!m_input_pts.empty()) {
        out_pts = m_input_pts.front();
        m_input_pts.pop_front();
    }
    if (out_pts == AV_NOPTS_VALUE) {
        out_pts = fallback_pts;
    }

    // OpenCV cudacodec 的 NVENC 路径会把 inputTimeStamp 交给编码器，再从
    // NV_ENC_LOCK_BITSTREAM::outputTimeStamp 取回当前 packet 的真实 PTS。
    // Corex nvEncodeAPI 只有 NvEncEncodePicture(input, size)，LOCK_BITSTREAM 也没有
    // outputTimeStamp 字段，因此这里用输入 PTS FIFO 在应用层复刻同一语义：
    // 每成功喂入一帧就入队，每取到一个输出 packet 就出队。
    int64_t step = m_fps > 0 ? 1000 / m_fps : 33;
    if (step <= 0) {
        step = 1;
    }
    if (out_pts == AV_NOPTS_VALUE) {
        out_pts = (m_last_pts == AV_NOPTS_VALUE) ? 0 : m_last_pts + step;
    } else if (m_last_pts != AV_NOPTS_VALUE && out_pts <= m_last_pts) {
        // 当前编码器按 IPP 配置输出，muxer 侧 dts=pts；最终写包时间戳必须严格单调。
        out_pts = m_last_pts + step;
    }
    return out_pts;
}

// lock 一个就绪输出 -> cuMemcpyDtoH -> unlock。无就绪输出返回 false。首个 AU 抠 SPS/PPS。
// 非阻塞：单次调用，无重试（重试逻辑由 flush 的紧轮询承担，对齐 SDK GetEncodedPacket 线程）。
bool IxEncoder::lock_one(AvPacketPtr &packet, int64_t pts) {
    NV_ENC_LOCK_BITSTREAM lb{};
    lb.outputBitstream = 0;
    NvEncLockBitstream(m_enc, &lb);
    if (!lb.outputBitstream) {
        return false;
    }

    int                  n = (int)lb.bitstreamSizeInBytes;
    std::vector<uint8_t> buf(n);
    // outputBitstream 是 device 共享显存映射地址，必须 cuMemcpyDtoH 读到 host
    CUresult cr = cuMemcpyDtoHAsync(buf.data(), (CUdeviceptr)lb.outputBitstream, (size_t)n, m_stream);
    cuStreamSynchronize(m_stream);
    NvEncUnLockBitstream(m_enc, lb.outputBitstream);
    if (cr != CUDA_SUCCESS) {
        ErrorL << "cuMemcpyDtoH bitstream 失败 (" << (int)cr << ")";
        return false;
    }

    // 首个 AU：corex 可能把 SPS+PPS 与 IDR slice 分成多个 slot，累积到能抠出 SPS/PPS 为止
    if (!m_extradata_ready) {
        m_first_au.insert(m_first_au.end(), buf.begin(), buf.end());
        std::vector<uint8_t> spspps;
        if (m_param_ctx && contains_idr(m_first_au.data(), (int)m_first_au.size(), m_codec_id) &&
            parse_spspps(m_first_au.data(), (int)m_first_au.size(), spspps, m_codec_id) &&
            !spspps.empty()) {
            m_param_ctx->extradata =
                (uint8_t *)av_mallocz(spspps.size() + AV_INPUT_BUFFER_PADDING_SIZE);
            memcpy(m_param_ctx->extradata, spspps.data(), spspps.size());
            m_param_ctx->extradata_size = (int)spspps.size();
            m_extradata_ready           = true;
            InfoL << "IxEncoder: SPS/PPS 从首帧 IDR 抠取成功, " << spspps.size() << " bytes";
            buf.swap(m_first_au);  // 把累积的完整首 AU 作为第一个包返回
            m_first_au.clear();
        } else {
            return false;  // 还没凑够 SPS/PPS，本包先攒着，下次再取
        }
    }

    int sz = (int)buf.size();
    if (av_new_packet(packet.get(), sz) < 0) {
        ErrorL << "av_new_packet failed";
        return false;
    }
    memcpy(packet->data, buf.data(), (size_t)sz);
    // 硬件编码器有输出延迟：当前 lock 到的包不一定对应当前刚 feed 的帧。
    // 因此 PTS 从输入 FIFO 中取，队列为空时才使用传入值或按上一帧步进兜底。
    int64_t out_pts = pop_output_pts(pts);
    packet->pts  = out_pts;
    packet->dts  = out_pts;
    m_last_pts   = out_pts;
    // keyframe 判定：找第一个起始码，按编码格式解析 NALU type
    // H.264: 1 字节头，type = byte & 0x1f，IDR=5 / SPS=7
    // H.265: 2 字节头，type = (byte >> 1) & 0x3f，IDR_W_RADL=19 / IDR_N_LP=20 / VPS=32
    const uint8_t *bs = packet->data;
    for (int i = 0; i + 4 < sz; ++i) {
        int nalu_off = -1;
        if (bs[i] == 0 && bs[i + 1] == 0 && bs[i + 2] == 0 && bs[i + 3] == 1) {
            nalu_off = i + 4;
        } else if (bs[i] == 0 && bs[i + 1] == 0 && bs[i + 2] == 1) {
            nalu_off = i + 3;
        }
        if (nalu_off >= 0 && nalu_off < sz) {
            if (m_codec_id == AV_CODEC_ID_HEVC) {
                int t = (bs[nalu_off] >> 1) & 0x3f;
                if (t == 19 || t == 20 || t == 32) {
                    packet->flags |= AV_PKT_FLAG_KEY;
                }
            } else {
                int t = bs[nalu_off] & 0x1f;
                if (t == 5 || t == 7) {
                    packet->flags |= AV_PKT_FLAG_KEY;
                }
            }
            break;
        }
    }
    return true;
}

bool IxEncoder::encode(const video_pipeline::graph::GpuImage &image, AvPacketPtr &packet, int64_t pts) {
    if (!m_opened) {
        ErrorL << "IxEncoder not opened";
        return false;
    }
    if (!image.isNv12() || image.width() != m_width || image.height() != m_height) {
        ErrorL << "IxEncoder expects matching NV12 GpuImage, got "
               << image.width() << "x" << image.height();
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }

    // 编码器注册缓冲是紧凑 NV12。常规紧凑输入保持单次 D2D 快路径；只有带 pitch 或
    // Y/UV 分离的输入才按 plane 做二维拷贝。
    const auto &y = image.plane(0);
    const auto &uv = image.plane(1);
    size_t y_bytes = static_cast<size_t>(m_width) * m_height;
    bool tightly_packed = y.rowStride == m_width && uv.rowStride == m_width &&
                          uv.basePtr == y.basePtr + y_bytes;
    if (tightly_packed) {
        size_t frame_bytes = y_bytes + static_cast<size_t>(m_width) * (m_height / 2);
        if (cuMemcpyDtoDAsync(m_dev_input, reinterpret_cast<CUdeviceptr>(y.basePtr), frame_bytes,
                              m_stream) != CUDA_SUCCESS) {
            ErrorL << "cuMemcpyDtoDAsync (NV12 input) failed";
            return false;
        }
    } else {
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.WidthInBytes = static_cast<size_t>(m_width);

        copy.srcDevice = reinterpret_cast<CUdeviceptr>(y.basePtr);
        copy.srcPitch = static_cast<size_t>(y.rowStride);
        copy.dstDevice = m_dev_input;
        copy.dstPitch = static_cast<size_t>(m_width);
        copy.Height = static_cast<size_t>(m_height);
        if (cuMemcpy2DAsync(&copy, m_stream) != CUDA_SUCCESS) {
            ErrorL << "cuMemcpy2DAsync (Y input) failed";
            return false;
        }

        copy.srcDevice = reinterpret_cast<CUdeviceptr>(uv.basePtr);
        copy.srcPitch = static_cast<size_t>(uv.rowStride);
        copy.dstDevice = m_dev_input + y_bytes;
        copy.dstPitch = static_cast<size_t>(m_width);
        copy.Height = static_cast<size_t>(m_height / 2);
        if (cuMemcpy2DAsync(&copy, m_stream) != CUDA_SUCCESS) {
            ErrorL << "cuMemcpy2DAsync (UV input) failed";
            return false;
        }
    }
    if (cuStreamSynchronize(m_stream) != CUDA_SUCCESS) {
        ErrorL << "NV12 input copy synchronization failed";
        return false;
    }
    // 对齐 enc_standalone 的单线程 feed+lock 模型：喂完立刻尝试一次非阻塞 lock。
    // 编码器有延迟时 lock_one 返回 false（本轮无就绪输出），flush 再统一 drain 尾帧。
    if (!feed_frame(m_mapped_res)) {
        return false;
    }
    push_input_pts(pts);
    return lock_one(packet, pts);
}

// 收尾：发 EOS 后紧轮询取出所有缓冲帧，对齐 SDK GetEncodedPacket 线程行为。
// 每次调用返回 1 帧(true) 或结束(false)。调用方循环直到 false。
bool IxEncoder::flush(AvPacketPtr &packet) {
    if (!m_opened || !m_enc) {
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }
    if (!m_eos_sent) {
        // SDK 用 host buffer 发 EOS：nvEncEncodePicture(enc, host_ptr, 0)
        NvEncEncodePicture(m_enc, m_input_buf, 0);
        m_eos_sent = true;
        InfoL << "IxEncoder: EOS sent";
    }
    // 最多等 ~1s drain（5000 × 200μs）：EOS 后编码器若在 1s 内不报 finish 说明状态异常，放弃等待
    for (int i = 0; i < 5000; ++i) {
        if (lock_one(packet, AV_NOPTS_VALUE)) { // flush 帧：从上一 pts 步进
            return true;
        }
        NV_ENC_STAT st{};
        NvEncGetEncodeStatus(m_enc, &st);
        if (st.encStatus == encStatus_finish) {
            InfoL << "IxEncoder: encStatus_finish after " << i << " polls";
            return false;
        }
        usleep(200);
    }
    WarnL << "IxEncoder: flush 超时，放弃等待 encStatus_finish";
    return false;
}

void IxEncoder::teardown_session() {
    if (m_enc && m_mapped_res) {
        NvEncUnmapInputResource(m_enc, m_mapped_res);
        m_mapped_res = nullptr;
    }
    if (m_enc && m_reg_res) {
        NvEncUnregisterResource(m_enc, m_reg_res);
        m_reg_res = nullptr;
    }
    if (m_dev_input) {
        cuMemFree(m_dev_input);
        m_dev_input = 0;
    }
    if (m_input_buf) {
        cuMemFreeHost(m_input_buf);
        m_input_buf = nullptr;
    }
    if (m_enc) {
        NvEncDestroyEncoder(m_enc);
        m_enc = nullptr;
    }
}

void IxEncoder::close() {
    if (m_cuda_context) {
        {
            auto context_guard = m_cuda_context->push();
            if (!context_guard) {
                return;
            }
            teardown_session();
            if (m_stream) {
                cuStreamDestroy(m_stream);
                m_stream = nullptr;
            }
        }
        m_cuda_context.reset();
    } else {
        teardown_session();
    }
    m_opened = false;
}

}  // namespace video_pipeline::codec

#endif  // ENABLE_NVENC && __ILUVATAR__
