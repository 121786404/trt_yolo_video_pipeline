//
// 直接调用 NVIDIA Video Codec SDK (NvEncodeAPI) 的硬件 H.264 编码器实现。
//
#include "NvEncoder.h"

#if defined(ENABLE_NVENC) && !defined(__ILUVATAR__)
#include "utils/logger.h"
#include <cstring>

namespace FFmpeg {

#define NVENC_CHECK(call, msg)                                                                      \
    do {                                                                                           \
        NVENCSTATUS __s = (call);                                                                  \
        if (__s != NV_ENC_SUCCESS) {                                                               \
            ErrorL << msg << " (NVENCSTATUS=" << (int)__s << ")";                                  \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

NvEncoder::NvEncoder(AVCodecID codec_id, int width, int height, int fps, int bitrate, int device_id)
    : Encoder(codec_id, width, height, fps, bitrate),
      m_nv_width(width),
      m_nv_height(height),
      m_nv_fps(fps),
      m_nv_bitrate(bitrate),
      m_device_id(device_id) {}

NvEncoder::~NvEncoder() {
    close();
}

bool NvEncoder::init_cuda() {
    CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) {
        ErrorL << "cuInit failed: " << (int)r;
        return false;
    }
    CUdevice dev;
    if (cuDeviceGet(&dev, m_device_id) != CUDA_SUCCESS) {
        ErrorL << "cuDeviceGet failed, device_id=" << m_device_id;
        return false;
    }
    // 关键：复用该 device 的 primary context（与 CUDA runtime / TensorRT 推理共享同一 context），
    // 不要用 cuCtxCreate 新建独立 context —— 否则与同卡上的 TRT 推理产生 GPU 状态干扰，
    // 导致推理结果异常（出现空路面误检框）。
    if (cuDevicePrimaryCtxRetain(&m_cu_ctx, dev) != CUDA_SUCCESS) {
        ErrorL << "cuDevicePrimaryCtxRetain failed";
        return false;
    }
    cuCtxSetCurrent(m_cu_ctx);
    return true;
}

bool NvEncoder::build_param_ctx(const uint8_t *extradata, int size) {
    const AVCodec *codec = avcodec_find_encoder(AV_CODEC_ID_H264);
    m_param_ctx          = alloc_av_codec_context(codec);
    if (!m_param_ctx) {
        ErrorL << "alloc param codec context failed";
        return false;
    }
    m_param_ctx->codec_id   = AV_CODEC_ID_H264;
    m_param_ctx->codec_type = AVMEDIA_TYPE_VIDEO;
    m_param_ctx->width      = m_nv_width;
    m_param_ctx->height     = m_nv_height;
    m_param_ctx->pix_fmt    = AV_PIX_FMT_YUV420P;
    m_param_ctx->time_base  = {1, m_nv_fps};
    m_param_ctx->framerate  = {m_nv_fps, 1};
    m_param_ctx->bit_rate   = m_nv_bitrate;
    m_param_ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (extradata && size > 0) {
        m_param_ctx->extradata =
            (uint8_t *)av_mallocz(size + AV_INPUT_BUFFER_PADDING_SIZE);
        memcpy(m_param_ctx->extradata, extradata, size);
        m_param_ctx->extradata_size = size;
    }
    return true;
}

bool NvEncoder::open() {
    if (m_opened)
        return true;
    if (!init_cuda())
        return false;

    // 1. 创建 NVENC 实例函数表
    m_fn.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    NVENC_CHECK(NvEncodeAPICreateInstance(&m_fn), "NvEncodeAPICreateInstance failed");

    // 2. 打开编码会话（绑定 CUDA context）
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp{};
    sp.version    = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    sp.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    sp.device     = m_cu_ctx;
    sp.apiVersion = NVENCAPI_VERSION;
    NVENC_CHECK(m_fn.nvEncOpenEncodeSessionEx(&sp, &m_nv_enc), "nvEncOpenEncodeSessionEx failed");

    // 3. 取 preset 配置并改成 CBR + 无 B 帧（同步一进一出）
    GUID                codec_guid  = NV_ENC_CODEC_H264_GUID;
    GUID                preset_guid = NV_ENC_PRESET_P3_GUID;
    NV_ENC_TUNING_INFO  tuning      = NV_ENC_TUNING_INFO_LOW_LATENCY;

    NV_ENC_PRESET_CONFIG preset_cfg{};
    preset_cfg.version           = NV_ENC_PRESET_CONFIG_VER;
    preset_cfg.presetCfg.version = NV_ENC_CONFIG_VER;
    NVENC_CHECK(m_fn.nvEncGetEncodePresetConfigEx(m_nv_enc, codec_guid, preset_guid, tuning,
                                                  &preset_cfg),
                "nvEncGetEncodePresetConfigEx failed");

    NV_ENC_CONFIG enc_cfg     = preset_cfg.presetCfg;
    enc_cfg.version           = NV_ENC_CONFIG_VER;
    enc_cfg.gopLength         = m_nv_fps * 2;
    enc_cfg.frameIntervalP    = 1;  // IPPP，无 B 帧
    enc_cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CBR;
    enc_cfg.rcParams.averageBitRate  = m_nv_bitrate;
    enc_cfg.rcParams.maxBitRate      = m_nv_bitrate;
    enc_cfg.encodeCodecConfig.h264Config.idrPeriod    = enc_cfg.gopLength;
    enc_cfg.encodeCodecConfig.h264Config.repeatSPSPPS = 1;

    NV_ENC_INITIALIZE_PARAMS init{};
    init.version         = NV_ENC_INITIALIZE_PARAMS_VER;
    init.encodeGUID      = codec_guid;
    init.presetGUID      = preset_guid;
    init.encodeWidth     = m_nv_width;
    init.encodeHeight    = m_nv_height;
    init.darWidth        = m_nv_width;
    init.darHeight       = m_nv_height;
    init.maxEncodeWidth  = m_nv_width;
    init.maxEncodeHeight = m_nv_height;
    init.frameRateNum    = m_nv_fps;
    init.frameRateDen    = 1;
    init.enablePTD       = 1;
    init.tuningInfo      = tuning;
    init.encodeConfig    = &enc_cfg;
    NVENC_CHECK(m_fn.nvEncInitializeEncoder(m_nv_enc, &init), "nvEncInitializeEncoder failed");

    // 4. 输入 buffer（NV12）+ 输出码流 buffer
    NV_ENC_CREATE_INPUT_BUFFER cib{};
    cib.version   = NV_ENC_CREATE_INPUT_BUFFER_VER;
    cib.width     = m_nv_width;
    cib.height    = m_nv_height;
    cib.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
    NVENC_CHECK(m_fn.nvEncCreateInputBuffer(m_nv_enc, &cib), "nvEncCreateInputBuffer failed");
    m_input = cib.inputBuffer;

    NV_ENC_CREATE_BITSTREAM_BUFFER cbb{};
    cbb.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    NVENC_CHECK(m_fn.nvEncCreateBitstreamBuffer(m_nv_enc, &cbb),
                "nvEncCreateBitstreamBuffer failed");
    m_output = cbb.bitstreamBuffer;

    // 5. 取 SPS/PPS 作为 muxer 的 extradata
    uint8_t  spspps[1024];
    uint32_t spspps_size = 0;
    NV_ENC_SEQUENCE_PARAM_PAYLOAD seq{};
    seq.version              = NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER;
    seq.inBufferSize         = sizeof(spspps);
    seq.spsppsBuffer         = spspps;
    seq.outSPSPPSPayloadSize = &spspps_size;
    NVENC_CHECK(m_fn.nvEncGetSequenceParams(m_nv_enc, &seq), "nvEncGetSequenceParams failed");

    if (!build_param_ctx(spspps, (int)spspps_size))
        return false;

    m_opened = true;
    InfoL << "NvEncoder(NVENC direct) opened: " << m_nv_width << "x" << m_nv_height << "@"
          << m_nv_fps << " bitrate=" << m_nv_bitrate;
    return true;
}

bool NvEncoder::encode(av_frame frame, av_packet &packet) {
    if (!m_opened || !frame) {
        ErrorL << "NvEncoder not opened or null frame";
        return false;
    }

    // 1. 锁定输入 buffer，拷贝 NV12 数据（处理 stride 不一致）
    NV_ENC_LOCK_INPUT_BUFFER lib{};
    lib.version     = NV_ENC_LOCK_INPUT_BUFFER_VER;
    lib.inputBuffer = m_input;
    NVENC_CHECK(m_fn.nvEncLockInputBuffer(m_nv_enc, &lib), "nvEncLockInputBuffer failed");

    uint8_t *dst    = (uint8_t *)lib.bufferDataPtr;
    int      dpitch = (int)lib.pitch;
    // Y 平面
    for (int y = 0; y < m_nv_height; ++y) {
        memcpy(dst + y * dpitch, frame->data[0] + y * frame->linesize[0], m_nv_width);
    }
    // 交错 UV 平面（高度 height/2）
    uint8_t *dst_uv = dst + dpitch * m_nv_height;
    for (int y = 0; y < m_nv_height / 2; ++y) {
        memcpy(dst_uv + y * dpitch, frame->data[1] + y * frame->linesize[1], m_nv_width);
    }
    m_fn.nvEncUnlockInputBuffer(m_nv_enc, m_input);

    // 2. 编码（无 B 帧 + 低延迟，一进一出）
    NV_ENC_PIC_PARAMS pp{};
    pp.version         = NV_ENC_PIC_PARAMS_VER;
    pp.inputBuffer     = m_input;
    pp.outputBitstream = m_output;
    pp.bufferFmt       = NV_ENC_BUFFER_FORMAT_NV12;
    pp.inputWidth      = m_nv_width;
    pp.inputHeight     = m_nv_height;
    pp.pictureStruct   = NV_ENC_PIC_STRUCT_FRAME;
    pp.inputTimeStamp  = m_pts++;
    NVENC_CHECK(m_fn.nvEncEncodePicture(m_nv_enc, &pp), "nvEncEncodePicture failed");

    // 3. 取出码流写入 AVPacket
    NV_ENC_LOCK_BITSTREAM lb{};
    lb.version         = NV_ENC_LOCK_BITSTREAM_VER;
    lb.outputBitstream = m_output;
    NVENC_CHECK(m_fn.nvEncLockBitstream(m_nv_enc, &lb), "nvEncLockBitstream failed");

    int ret = av_new_packet(packet.get(), (int)lb.bitstreamSizeInBytes);
    if (ret < 0) {
        m_fn.nvEncUnlockBitstream(m_nv_enc, m_output);
        ErrorL << "av_new_packet failed";
        return false;
    }
    memcpy(packet->data, lb.bitstreamBufferPtr, lb.bitstreamSizeInBytes);
    packet->pts = lb.outputTimeStamp;
    packet->dts = lb.outputTimeStamp;
    if (lb.pictureType == NV_ENC_PIC_TYPE_IDR || lb.pictureType == NV_ENC_PIC_TYPE_I) {
        packet->flags |= AV_PKT_FLAG_KEY;
    }
    m_fn.nvEncUnlockBitstream(m_nv_enc, m_output);
    return true;
}

bool NvEncoder::encode_gpu_nv12(void *nv12_device, av_packet &packet, int64_t pts) {
    if (!m_opened || !nv12_device) {
        ErrorL << "NvEncoder not opened or null gpu frame";
        return false;
    }

    // 1. 把 GPU 上的 NV12 device 指针注册为 NVENC 输入资源(零拷贝)
    NV_ENC_REGISTER_RESOURCE reg{};
    reg.version            = NV_ENC_REGISTER_RESOURCE_VER;
    reg.resourceType       = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    reg.width              = m_nv_width;
    reg.height             = m_nv_height;
    reg.pitch              = m_nv_width;  // 紧凑 NV12，stride=width
    reg.resourceToRegister = nv12_device;
    reg.bufferFormat       = NV_ENC_BUFFER_FORMAT_NV12;
    NVENC_CHECK(m_fn.nvEncRegisterResource(m_nv_enc, &reg), "nvEncRegisterResource failed");

    NV_ENC_MAP_INPUT_RESOURCE map{};
    map.version            = NV_ENC_MAP_INPUT_RESOURCE_VER;
    map.registeredResource = reg.registeredResource;
    if (m_fn.nvEncMapInputResource(m_nv_enc, &map) != NV_ENC_SUCCESS) {
        ErrorL << "nvEncMapInputResource failed";
        m_fn.nvEncUnregisterResource(m_nv_enc, reg.registeredResource);
        return false;
    }

    // 2. 编码
    NV_ENC_PIC_PARAMS pp{};
    pp.version         = NV_ENC_PIC_PARAMS_VER;
    pp.inputBuffer     = map.mappedResource;
    pp.outputBitstream = m_output;
    pp.bufferFmt       = NV_ENC_BUFFER_FORMAT_NV12;
    pp.inputWidth      = m_nv_width;
    pp.inputHeight     = m_nv_height;
    pp.inputPitch      = m_nv_width;
    pp.pictureStruct   = NV_ENC_PIC_STRUCT_FRAME;
    pp.inputTimeStamp  = (pts != AV_NOPTS_VALUE) ? pts : m_pts++;
    NVENCSTATUS enc_st = m_fn.nvEncEncodePicture(m_nv_enc, &pp);

    // 输入资源已被消费，先解除映射/注册
    m_fn.nvEncUnmapInputResource(m_nv_enc, map.mappedResource);
    m_fn.nvEncUnregisterResource(m_nv_enc, reg.registeredResource);
    if (enc_st != NV_ENC_SUCCESS) {
        ErrorL << "nvEncEncodePicture failed (NVENCSTATUS=" << (int)enc_st << ")";
        return false;
    }

    // 3. 取出码流写入 AVPacket；lb.outputTimeStamp 即 inputTimeStamp 透传
    NV_ENC_LOCK_BITSTREAM lb{};
    lb.version         = NV_ENC_LOCK_BITSTREAM_VER;
    lb.outputBitstream = m_output;
    NVENC_CHECK(m_fn.nvEncLockBitstream(m_nv_enc, &lb), "nvEncLockBitstream failed");

    int ret = av_new_packet(packet.get(), (int)lb.bitstreamSizeInBytes);
    if (ret < 0) {
        m_fn.nvEncUnlockBitstream(m_nv_enc, m_output);
        ErrorL << "av_new_packet failed";
        return false;
    }
    memcpy(packet->data, lb.bitstreamBufferPtr, lb.bitstreamSizeInBytes);
    packet->pts = lb.outputTimeStamp;
    packet->dts = lb.outputTimeStamp;
    if (lb.pictureType == NV_ENC_PIC_TYPE_IDR || lb.pictureType == NV_ENC_PIC_TYPE_I) {
        packet->flags |= AV_PKT_FLAG_KEY;
    }
    m_fn.nvEncUnlockBitstream(m_nv_enc, m_output);
    return true;
}

void NvEncoder::close() {
    if (m_nv_enc) {
        if (m_input)
            m_fn.nvEncDestroyInputBuffer(m_nv_enc, m_input);
        if (m_output)
            m_fn.nvEncDestroyBitstreamBuffer(m_nv_enc, m_output);
        m_fn.nvEncDestroyEncoder(m_nv_enc);
        m_nv_enc = nullptr;
        m_input  = nullptr;
        m_output = nullptr;
    }
    if (m_cu_ctx) {
        // 注意：cuvid 解码器与本编码器共享同一 device primary context。
        // 若在此 cuDevicePrimaryCtxRelease，可能令引用计数提前归零、销毁该 context，
        // 导致解码器析构(avcodec_free_context→cuCtxDestroy)再次销毁同一 context 触发 double free。
        // 故不在此主动 Release，retain 由进程退出时统一回收。
        m_cu_ctx = nullptr;
    }
    m_opened = false;
}

}  // namespace FFmpeg

#endif  // ENABLE_NVENC && !__ILUVATAR__
