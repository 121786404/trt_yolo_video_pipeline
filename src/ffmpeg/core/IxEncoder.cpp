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
#include <cstring>
#include <unistd.h>
#include "ffmpeg/core/SafeAVFormat.h"

namespace FFmpeg {

#define IXENC_CHECK(call, msg)                                  \
    do {                                                        \
        CUresult __r = (call);                                  \
        if (__r != CUDA_SUCCESS) {                              \
            ErrorL << msg << " (CUresult=" << (int)__r << ")";  \
            return false;                                       \
        }                                                       \
    } while (0)

IxEncoder::IxEncoder(AVCodecID codec_id, int width, int height, int fps, int bitrate, int device_id)
    : Encoder(codec_id, width, height, fps, bitrate), m_device_id(device_id) {}

IxEncoder::~IxEncoder() {
    close();
}

bool IxEncoder::init_cuda() {
    if (cuInit(0) != CUDA_SUCCESS) {
        ErrorL << "cuInit failed";
        return false;
    }
    CUdevice dev;
    if (cuDeviceGet(&dev, m_device_id) != CUDA_SUCCESS) {
        ErrorL << "cuDeviceGet failed, device_id=" << m_device_id;
        return false;
    }
    // 复用 primary context（与 IxDecoder 共享），这样 encode_gpu_nv12 可直接传 IxDecoder 的显存指针
    if (cuDevicePrimaryCtxRetain(&m_cu_ctx, dev) != CUDA_SUCCESS) {
        ErrorL << "cuDevicePrimaryCtxRetain failed";
        return false;
    }
    cuCtxSetCurrent(m_cu_ctx);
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

    IX_ENC_INITIALIZE_PARAMS init{};
    init.encodeWidth                    = (uint32_t)m_width;
    init.encodeHeight                   = (uint32_t)m_height;
    init.encodeConfig.srcFormat         = IX_ENC_FORMAT_420;  // NV12/I420 8bit
    init.encodeConfig.bitFormat         = (uint32_t)ix_codec; // 0=AVC 12=HEVC
    init.encodeConfig.outNum            = 3000;                // 预期总编码帧数（checkEncodedCnt=0 不强制终止）
    init.encodeConfig.cbcrInterleave    = 1;                  // NV12 交错 UV
    init.encodeConfig.nv21              = 0;
    init.encodeConfig.encodeCodecConfig = &codec_cfg;

    IXENC_CHECK(NvEncOpenEncodeSessionEx(m_cu_ctx, &m_enc, &init), "NvEncOpenEncodeSessionEx failed");

    IXENC_CHECK(NvEncGetFrameSize(m_enc, &m_frame_size), "NvEncGetFrameSize failed");
    if (m_frame_size <= 0) {
        ErrorL << "NvEncGetFrameSize returned invalid size: " << m_frame_size;
        return false;
    }

    // 锁页主机输入缓冲（CPU AVFrame 路径 encode() 用）
    if (cuMemAllocHost((void **)&m_input_buf, m_frame_size) != CUDA_SUCCESS) {
        ErrorL << "cuMemAllocHost failed for input buffer, size=" << m_frame_size;
        return false;
    }

    // device 输入缓冲（GPU 路径 encode_gpu_nv12 零拷贝直读显存）。注册/映射一次，之后每帧 DtoD 拷入。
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
    if (m_opened)
        return true;
    if (!init_cuda())
        return false;
    if (!open_session()) {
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
    if (!flt)
        return false;
    AVBSFContext *bsf = nullptr;
    if (av_bsf_alloc(flt, &bsf) < 0)
        return false;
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
                if (ok) break;
            }
            if (ok || drained) break;
            av_bsf_send_packet(bsf, nullptr);
            drained = true;
        }
    }
    av_packet_free(&outp);
    av_packet_free(&in);
    av_bsf_free(&bsf);
    return ok;
}

bool IxEncoder::build_param_ctx(const uint8_t *extradata, int size) {
    const AVCodec *codec = avcodec_find_encoder(m_codec_id);
    m_param_ctx          = alloc_av_codec_context(codec);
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
        if (r == CUDA_SUCCESS)
            return true;
        if (r != (CUresult)600 /*CUDA_ERROR_NOT_READY*/) {
            ErrorL << "NvEncEncodePicture failed (CUresult=" << (int)r << ")";
            return false;
        }
        usleep(100);
    }
    ErrorL << "NvEncEncodePicture 持续 NOT_READY，放弃本帧";
    return false;
}

// lock 一个就绪输出 -> cuMemcpyDtoH -> unlock。无就绪输出返回 false。首个 AU 抠 SPS/PPS。
// 非阻塞：单次调用，无重试（重试逻辑由 flush 的紧轮询承担，对齐 SDK GetEncodedPacket 线程）。
bool IxEncoder::lock_one(av_packet &packet, int64_t pts) {
    NV_ENC_LOCK_BITSTREAM lb{};
    lb.outputBitstream = 0;
    NvEncLockBitstream(m_enc, &lb);
    if (!lb.outputBitstream)
        return false;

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
        if (m_param_ctx && parse_spspps(m_first_au.data(), (int)m_first_au.size(), spspps, m_codec_id) &&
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
    // 使用传入的源帧 PTS（ms）；AV_NOPTS_VALUE 时（flush 阶段）从上一 pts 步进一帧间距
    int64_t out_pts = (pts != AV_NOPTS_VALUE)
                          ? pts
                          : m_last_pts + (m_fps > 0 ? 1000 / m_fps : 33);
    packet->pts  = out_pts;
    packet->dts  = out_pts;
    m_last_pts   = out_pts;
    // keyframe 判定：找第一个起始码，按编码格式解析 NALU type
    // H.264: 1 字节头，type = byte & 0x1f，IDR=5 / SPS=7
    // H.265: 2 字节头，type = (byte >> 1) & 0x3f，IDR_W_RADL=19 / IDR_N_LP=20 / VPS=32
    const uint8_t *bs = packet->data;
    for (int i = 0; i + 4 < sz; ++i) {
        int nalu_off = -1;
        if (bs[i] == 0 && bs[i + 1] == 0 && bs[i + 2] == 0 && bs[i + 3] == 1)
            nalu_off = i + 4;
        else if (bs[i] == 0 && bs[i + 1] == 0 && bs[i + 2] == 1)
            nalu_off = i + 3;
        if (nalu_off >= 0 && nalu_off < sz) {
            if (m_codec_id == AV_CODEC_ID_HEVC) {
                int t = (bs[nalu_off] >> 1) & 0x3f;
                if (t == 19 || t == 20 || t == 32) packet->flags |= AV_PKT_FLAG_KEY;
            } else {
                int t = bs[nalu_off] & 0x1f;
                if (t == 5 || t == 7) packet->flags |= AV_PKT_FLAG_KEY;
            }
            break;
        }
    }
    return true;
}

bool IxEncoder::encode(av_frame frame, av_packet &packet) {
    if (!m_opened || !frame) {
        ErrorL << "IxEncoder not opened or null frame";
        return false;
    }
    cuCtxSetCurrent(m_cu_ctx);
    // 拷贝 NV12 到锁页缓冲(处理 stride)，再 HtoD 进注册的 device 缓冲。
    // linesize==width 时（无 padding）整平面单次 memcpy，否则逐行拷贝处理 stride。
    uint8_t *dst    = m_input_buf;
    size_t   y_sz   = (size_t)m_width * m_height;
    size_t   uv_sz  = (size_t)m_width * (m_height / 2);
    if (frame->linesize[0] == m_width) {
        memcpy(dst, frame->data[0], y_sz);
    } else {
        for (int y = 0; y < m_height; ++y)
            memcpy(dst + y * m_width, frame->data[0] + y * frame->linesize[0], m_width);
    }
    uint8_t *dst_uv = dst + y_sz;
    if (frame->linesize[1] == m_width) {
        memcpy(dst_uv, frame->data[1], uv_sz);
    } else {
        for (int y = 0; y < m_height / 2; ++y)
            memcpy(dst_uv + y * m_width, frame->data[1] + y * frame->linesize[1], m_width);
    }
    if (cuMemcpyHtoD(m_dev_input, m_input_buf, m_frame_size) != CUDA_SUCCESS) {
        ErrorL << "cuMemcpyHtoD (input) failed";
        return false;
    }
    if (!feed_frame(m_mapped_res))
        return false;
    return lock_one(packet, AV_NOPTS_VALUE);
}

bool IxEncoder::encode_gpu_nv12(void *nv12_device, av_packet &packet, int64_t pts) {
    if (!m_opened || !nv12_device) {
        ErrorL << "IxEncoder not opened or null gpu frame";
        return false;
    }
    cuCtxSetCurrent(m_cu_ctx);

    // 解码器输出已是紧凑 NV12(按 display_area 裁好：Y[width*m_height] + UV 紧随，UV 偏移 = width*m_height)，
    // 与编码器要的紧凑布局一致，整块一次 DtoD 拷入即可。
    size_t y_sz  = (size_t)m_width * m_height;
    size_t uv_sz = (size_t)m_width * (m_height / 2);
    cuMemcpyDtoDAsync(m_dev_input, (CUdeviceptr)(uintptr_t)nv12_device, y_sz + uv_sz, m_stream);
    if (cuStreamSynchronize(m_stream) != CUDA_SUCCESS) {
        ErrorL << "cuMemcpyDtoDAsync (input) failed";
        return false;
    }
    // 对齐 enc_standalone 的单线程 feed+lock 模型：喂完立刻尝试一次非阻塞 lock。
    // 编码器有延迟时 lock_one 返回 false（本轮无就绪输出），flush 再统一 drain 尾帧。
    if (!feed_frame(m_mapped_res))
        return false;
    return lock_one(packet, pts);
}

// 收尾：发 EOS 后紧轮询取出所有缓冲帧，对齐 SDK GetEncodedPacket 线程行为。
// 每次调用返回 1 帧(true) 或结束(false)。调用方循环直到 false。
bool IxEncoder::flush(av_packet &packet) {
    if (!m_opened || !m_enc)
        return false;
    cuCtxSetCurrent(m_cu_ctx);
    if (!m_eos_sent) {
        // SDK 用 host buffer 发 EOS：nvEncEncodePicture(enc, host_ptr, 0)
        NvEncEncodePicture(m_enc, m_input_buf, 0);
        m_eos_sent = true;
        InfoL << "IxEncoder: EOS sent";
    }
    // 最多等 ~1s drain（5000 × 200μs）：EOS 后编码器若在 1s 内不报 finish 说明状态异常，放弃等待
    for (int i = 0; i < 5000; ++i) {
        if (lock_one(packet, AV_NOPTS_VALUE))  // flush 帧：从上一 pts 步进
            return true;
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
    teardown_session();
    if (m_stream) {
        cuStreamDestroy(m_stream);
        m_stream = nullptr;
    }
    if (m_cu_ctx) {
        CUdevice dev;
        if (cuDeviceGet(&dev, m_device_id) == CUDA_SUCCESS)
            cuDevicePrimaryCtxRelease(dev);
        m_cu_ctx = nullptr;
    }
    m_opened = false;
}

}  // namespace FFmpeg

#endif  // ENABLE_NVENC && __ILUVATAR__
