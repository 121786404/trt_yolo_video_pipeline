//
// 直接调用 NVIDIA Video Codec SDK (NvEncodeAPI) 的硬件 H.264/H.265 编码器实现。
//
#include "NvEncoder.h"

#if defined(ENABLE_NVENC) && !defined(__ILUVATAR__)
#include "utils/logger.h"
#include <cstring>

namespace video_pipeline::codec {

#define NVENC_CHECK(call, msg)                                                                     \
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
    // 关键：复用该 device 的 primary context（与 CUDA runtime / TensorRT 推理共享同一 context），
    // 不要用 cuCtxCreate 新建独立 context —— 否则与同卡上的 TRT 推理产生 GPU 状态干扰，
    // 导致推理结果异常（出现空路面误检框）。
    m_cuda_context = std::make_unique<video_pipeline::graph::CudaPrimaryContext>(m_device_id);
    if (!m_cuda_context->valid()) {
        m_cuda_context.reset();
        return false;
    }
    return true;
}

bool NvEncoder::build_param_ctx(const uint8_t *extradata, int size) {
    const AVCodec *codec = avcodec_find_encoder(m_codec_id);
    m_param_ctx          = makeAvCodecContext(codec);
    if (!m_param_ctx) {
        ErrorL << "alloc param codec context failed";
        return false;
    }
    m_param_ctx->codec_id   = m_codec_id;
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
    if (m_opened) {
        return true;
    }
    if (m_codec_id != AV_CODEC_ID_H264 && m_codec_id != AV_CODEC_ID_HEVC) {
        ErrorL << "NvEncoder only supports H.264 and HEVC";
        return false;
    }
    if (!init_cuda()) {
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }

    // 1. 创建 NVENC 实例函数表
    m_fn.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    NVENC_CHECK(NvEncodeAPICreateInstance(&m_fn), "NvEncodeAPICreateInstance failed");

    // 2. 打开编码会话（绑定 CUDA context）
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp{};
    sp.version    = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    sp.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    sp.device     = m_cuda_context->handle();
    sp.apiVersion = NVENCAPI_VERSION;
    NVENC_CHECK(m_fn.nvEncOpenEncodeSessionEx(&sp, &m_nv_enc), "nvEncOpenEncodeSessionEx failed");

    // 3. 取 preset 配置并改成 CBR + 无 B 帧（同步一进一出）
    GUID                codec_guid  = m_codec_id == AV_CODEC_ID_HEVC ? NV_ENC_CODEC_HEVC_GUID
                                                                  : NV_ENC_CODEC_H264_GUID;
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
    if (m_codec_id == AV_CODEC_ID_HEVC) {
        enc_cfg.encodeCodecConfig.hevcConfig.idrPeriod    = enc_cfg.gopLength;
        enc_cfg.encodeCodecConfig.hevcConfig.repeatSPSPPS = 1;
    } else {
        enc_cfg.encodeCodecConfig.h264Config.idrPeriod    = enc_cfg.gopLength;
        enc_cfg.encodeCodecConfig.h264Config.repeatSPSPPS = 1;
    }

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

    // 4. 取参数集 作为 muxer 的 extradata
    uint8_t  spspps[1024];
    uint32_t spspps_size = 0;
    NV_ENC_SEQUENCE_PARAM_PAYLOAD seq{};
    seq.version              = NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER;
    seq.inBufferSize         = sizeof(spspps);
    seq.spsppsBuffer         = spspps;
    seq.outSPSPPSPayloadSize = &spspps_size;
    NVENC_CHECK(m_fn.nvEncGetSequenceParams(m_nv_enc, &seq), "nvEncGetSequenceParams failed");

    if (!build_param_ctx(spspps, (int)spspps_size)) {
        return false;
    }

    m_eos_sent = false;
    m_opened   = true;
    InfoL << "NvEncoder(NVENC direct) opened: " << m_nv_width << "x" << m_nv_height << "@"
          << m_nv_fps << " " << (m_codec_id == AV_CODEC_ID_HEVC ? "HEVC" : "H264")
          << " bitrate=" << m_nv_bitrate;
    return true;
}

NV_ENC_OUTPUT_PTR NvEncoder::acquire_output_buffer() {
    if (!m_free_outputs.empty()) {
        auto output = m_free_outputs.back();
        m_free_outputs.pop_back();
        return output;
    }

    NV_ENC_CREATE_BITSTREAM_BUFFER create{};
    create.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    NVENCSTATUS status = m_fn.nvEncCreateBitstreamBuffer(m_nv_enc, &create);
    if (status != NV_ENC_SUCCESS) {
        ErrorL << "nvEncCreateBitstreamBuffer failed (NVENCSTATUS=" << (int)status << ")";
        return nullptr;
    }
    return create.bitstreamBuffer;
}

void NvEncoder::recycle_output_buffer(NV_ENC_OUTPUT_PTR output) {
    if (output) {
        m_free_outputs.push_back(output);
    }
}

void NvEncoder::release_task(EncodeTask &task, bool recycle_output) {
    if (m_nv_enc && task.mapped_resource) {
        m_fn.nvEncUnmapInputResource(m_nv_enc, task.mapped_resource);
        task.mapped_resource = nullptr;
    }
    if (m_nv_enc && task.registered_resource) {
        m_fn.nvEncUnregisterResource(m_nv_enc, task.registered_resource);
        task.registered_resource = nullptr;
    }
    task.image_owner.reset();

    if (task.output_buffer) {
        if (recycle_output) {
            recycle_output_buffer(task.output_buffer);
        } else if (m_nv_enc) {
            m_fn.nvEncDestroyBitstreamBuffer(m_nv_enc, task.output_buffer);
        }
        task.output_buffer = nullptr;
    }
}

void NvEncoder::make_pending_tasks_ready() {
    while (!m_pending_tasks.empty()) {
        m_ready_tasks.emplace_back(std::move(m_pending_tasks.front()));
        m_pending_tasks.pop_front();
    }
}

bool NvEncoder::receive_packet(AvPacketPtr &packet) {
    if (m_ready_tasks.empty()) {
        return false;
    }

    auto &task = m_ready_tasks.front();
    NV_ENC_LOCK_BITSTREAM lock{};
    lock.version         = NV_ENC_LOCK_BITSTREAM_VER;
    lock.outputBitstream = task.output_buffer;
    NVENCSTATUS status = m_fn.nvEncLockBitstream(m_nv_enc, &lock);
    if (status != NV_ENC_SUCCESS) {
        ErrorL << "nvEncLockBitstream failed (NVENCSTATUS=" << (int)status << ")";
        return false;
    }

    int ret = av_new_packet(packet.get(), (int)lock.bitstreamSizeInBytes);
    if (ret >= 0) {
        memcpy(packet->data, lock.bitstreamBufferPtr, lock.bitstreamSizeInBytes);
        packet->pts = lock.outputTimeStamp;
        packet->dts = lock.outputTimeStamp;
        if (lock.pictureType == NV_ENC_PIC_TYPE_IDR || lock.pictureType == NV_ENC_PIC_TYPE_I) {
            packet->flags |= AV_PKT_FLAG_KEY;
        }
    }

    NVENCSTATUS unlock_status = m_fn.nvEncUnlockBitstream(m_nv_enc, task.output_buffer);
    EncodeTask completed = std::move(task);
    m_ready_tasks.pop_front();
    release_task(completed, true);

    if (ret < 0) {
        ErrorL << "av_new_packet failed";
        return false;
    }
    if (unlock_status != NV_ENC_SUCCESS) {
        ErrorL << "nvEncUnlockBitstream failed (NVENCSTATUS=" << (int)unlock_status << ")";
        return false;
    }
    return true;
}

void NvEncoder::clear_tasks() {
    while (!m_ready_tasks.empty()) {
        auto task = std::move(m_ready_tasks.front());
        m_ready_tasks.pop_front();
        release_task(task, false);
    }
    while (!m_pending_tasks.empty()) {
        auto task = std::move(m_pending_tasks.front());
        m_pending_tasks.pop_front();
        release_task(task, false);
    }
}

bool NvEncoder::encode(const video_pipeline::graph::GpuImage &image, AvPacketPtr &packet, int64_t pts) {
    if (!m_opened || m_eos_sent) {
        ErrorL << "NvEncoder is not accepting frames";
        return false;
    }
    if (!image.isNv12() || image.width() != m_nv_width || image.height() != m_nv_height) {
        ErrorL << "NvEncoder expects matching NV12 GpuImage, got "
               << image.width() << "x" << image.height();
        return false;
    }

    const auto &y  = image.plane(0);
    const auto &uv = image.plane(1);
    if (uv.basePtr != y.basePtr + static_cast<size_t>(y.rowStride) * image.height()) {
        ErrorL << "NvEncoder requires pitch-linear contiguous NV12 planes";
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }

    EncodeTask task;
    task.image_owner   = image.shared_from_this();
    task.output_buffer = acquire_output_buffer();
    if (!task.output_buffer) {
        return false;
    }

    NV_ENC_REGISTER_RESOURCE reg{};
    reg.version            = NV_ENC_REGISTER_RESOURCE_VER;
    reg.resourceType       = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    reg.width              = m_nv_width;
    reg.height             = m_nv_height;
    reg.pitch              = y.rowStride;
    reg.resourceToRegister = y.basePtr;
    reg.bufferFormat       = NV_ENC_BUFFER_FORMAT_NV12;
    NVENCSTATUS status = m_fn.nvEncRegisterResource(m_nv_enc, &reg);
    if (status != NV_ENC_SUCCESS) {
        ErrorL << "nvEncRegisterResource failed (NVENCSTATUS=" << (int)status << ")";
        release_task(task, true);
        return false;
    }
    task.registered_resource = reg.registeredResource;

    NV_ENC_MAP_INPUT_RESOURCE map{};
    map.version            = NV_ENC_MAP_INPUT_RESOURCE_VER;
    map.registeredResource = task.registered_resource;
    status = m_fn.nvEncMapInputResource(m_nv_enc, &map);
    if (status != NV_ENC_SUCCESS) {
        ErrorL << "nvEncMapInputResource failed (NVENCSTATUS=" << (int)status << ")";
        release_task(task, true);
        return false;
    }
    task.mapped_resource = map.mappedResource;

    NV_ENC_PIC_PARAMS params{};
    params.version         = NV_ENC_PIC_PARAMS_VER;
    params.inputBuffer     = task.mapped_resource;
    params.outputBitstream = task.output_buffer;
    params.bufferFmt       = NV_ENC_BUFFER_FORMAT_NV12;
    params.inputWidth      = m_nv_width;
    params.inputHeight     = m_nv_height;
    params.inputPitch      = y.rowStride;
    params.pictureStruct   = NV_ENC_PIC_STRUCT_FRAME;
    params.inputTimeStamp  = pts != AV_NOPTS_VALUE ? pts : m_pts++;

    status = m_fn.nvEncEncodePicture(m_nv_enc, &params);
    if (status != NV_ENC_SUCCESS && status != NV_ENC_ERR_NEED_MORE_INPUT) {
        ErrorL << "nvEncEncodePicture failed (NVENCSTATUS=" << (int)status << ")";
        release_task(task, true);
        return false;
    }

    m_pending_tasks.emplace_back(std::move(task));
    if (status == NV_ENC_SUCCESS) {
        // Linux 同步模式且 lookahead=0：SUCCESS 表示此前提交的 pending task 均可取流。
        make_pending_tasks_ready();
    }
    return receive_packet(packet);
}

bool NvEncoder::flush(AvPacketPtr &packet) {
    if (!m_opened || !m_nv_enc) {
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }

    if (!m_eos_sent) {
        NV_ENC_PIC_PARAMS params{};
        params.version        = NV_ENC_PIC_PARAMS_VER;
        params.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
        NVENCSTATUS status = m_fn.nvEncEncodePicture(m_nv_enc, &params);
        if (status != NV_ENC_SUCCESS) {
            ErrorL << "NVENC EOS failed (NVENCSTATUS=" << (int)status << ")";
            return false;
        }
        m_eos_sent = true;
        make_pending_tasks_ready();
    }

    return receive_packet(packet);
}

void NvEncoder::close() {
    if (m_cuda_context) {
        {
            auto context_guard = m_cuda_context->push();
            if (!context_guard) {
                return;
            }

            clear_tasks();
            if (m_nv_enc) {
                for (auto output : m_free_outputs) {
                    if (output) {
                        m_fn.nvEncDestroyBitstreamBuffer(m_nv_enc, output);
                    }
                }
                m_free_outputs.clear();
                m_fn.nvEncDestroyEncoder(m_nv_enc);
                m_nv_enc = nullptr;
            }
        }
        m_cuda_context.reset();
    } else {
        clear_tasks();
    }

    m_param_ctx.reset();
    m_eos_sent = false;
    m_opened   = false;
}

}  // namespace video_pipeline::codec

#endif  // ENABLE_NVENC && !__ILUVATAR__
