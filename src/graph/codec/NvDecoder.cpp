//
// 原生 NVDEC（cuvid）硬件解码实现，输出 GPU NV12。
//
#include "NvDecoder.h"

// corex(__ILUVATAR__) 平台不编译 NV NVDEC 实现，改走 IxDecoder。
#if defined(ENABLE_NVDEC) && !defined(__ILUVATAR__)

#include "graph/cuda/core/GpuMemory.h"
#include "graph/cuda/tools/CudaCheck.h"
#include "graph/codec/SafeAVFormat.h"

#include <cstring>

namespace video_pipeline::codec {

NvDecoder::NvDecoder(int device_id) : m_device_id(device_id) {}

NvDecoder::~NvDecoder() {
    close();
}

bool NvDecoder::init_cuda() {
    // 复用该 device 的 primary context（与 CUDA runtime / TensorRT 推理、NVENC 编码共享），
    // 这样解码出的 GPU NV12 指针在推理/编码线程里可直接用，无需跨 context 拷贝。
    m_cuda_context = std::make_unique<video_pipeline::graph::CudaPrimaryContext>(m_device_id);
    if (!m_cuda_context->valid()) {
        m_cuda_context.reset();
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }
    CU_CHECK(cuvidCtxLockCreate(&m_ctxlock, m_cuda_context->handle()), "cuvidCtxLockCreate failed");
    // per-decoder 流(建在 primary context 上)。NV12 的 cuMemcpy2DAsync 走它 + 只同步本流，
    // 避免原来 cuMemcpy2D 用 null 流做设备级同步、把各解码器/推理实例串起来。
    cudaError_t cer = cudaStreamCreate(&m_stream);
    if (cer != cudaSuccess) {
        ErrorL << "cudaStreamCreate failed: " << cudaGetErrorString(cer);
        return false;
    }
    return true;
}

bool NvDecoder::open(const Config &config) {
    if (m_opened) {
        return true;
    }
    if (config.codec_id == AV_CODEC_ID_H264) {
        m_codec = cudaVideoCodec_H264;
    } else if (config.codec_id == AV_CODEC_ID_HEVC) {
        m_codec = cudaVideoCodec_HEVC;
    } else {
        ErrorL << "NvDecoder 仅支持 H264/HEVC，codec_id=" << config.codec_id;
        return false;
    }
    m_target_width  = config.target_width;
    m_target_height = config.target_height;
    m_low_latency   = config.low_latency;
    m_full_range    = config.full_range;
    if (!init_cuda()) {
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }

    CUVIDPARSERPARAMS pp{};
    pp.CodecType              = m_codec;
    pp.ulMaxNumDecodeSurfaces = 1;   // 由 sequence 回调返回真实值
    // 低延迟则不延迟显示(0)，否则用 2 提升解码/显示流水线
    pp.ulMaxDisplayDelay      = m_low_latency ? 0 : 2;
    pp.pUserData              = this;
    pp.pfnSequenceCallback    = handle_sequence;
    pp.pfnDecodePicture       = handle_decode;
    pp.pfnDisplayPicture      = handle_display;
    CU_CHECK(cuvidCreateVideoParser(&m_parser, &pp), "cuvidCreateVideoParser failed");

    m_opened = true;
    return true;
}

void NvDecoder::close() {
    if (m_cuda_context) {
        {
            auto context_guard = m_cuda_context->push();
            if (!context_guard) {
                return;
            }

            if (m_parser) {
                cuvidDestroyVideoParser(m_parser);
                m_parser = nullptr;
            }
            if (m_decoder) {
                cuvidDestroyDecoder(m_decoder);
                m_decoder = nullptr;
            }
            // 先清空残留 NV12 + 复用池（在 context 仍有效时释放）。
            std::queue<Frame> empty;
            std::swap(m_frames, empty);
            m_nv12_pool.clear();
            if (m_stream) {
                cudaStreamDestroy(m_stream);
                m_stream = nullptr;
            }
            if (m_ctxlock) {
                cuvidCtxLockDestroy(m_ctxlock);
                m_ctxlock = nullptr;
            }
        }
        m_cuda_context.reset();
    }
    m_opened = false;
}

// ============ parser 回调转发 ============
int NvDecoder::handle_sequence(void *user, CUVIDEOFORMAT *fmt) {
    return static_cast<NvDecoder *>(user)->on_sequence(fmt);
}
int NvDecoder::handle_decode(void *user, CUVIDPICPARAMS *pic) {
    return static_cast<NvDecoder *>(user)->on_decode(pic);
}
int NvDecoder::handle_display(void *user, CUVIDPARSERDISPINFO *disp) {
    return static_cast<NvDecoder *>(user)->on_display(disp);
}

// 返回值: 0=失败, >=1=decode surface 数（parser 据此循环 picture index）
int NvDecoder::on_sequence(CUVIDEOFORMAT *fmt) {
    int disp_w = fmt->display_area.right - fmt->display_area.left;
    int disp_h = fmt->display_area.bottom - fmt->display_area.top;
    if (disp_w <= 0 || disp_h <= 0) {
        disp_w = fmt->coded_width;
        disp_h = fmt->coded_height;
    }
    // 指定了缩放目标则覆盖显示宽高（NVDEC 由 ulTargetWidth/Height 做硬件缩放）
    if (m_target_width > 0) {
        disp_w = m_target_width;
    }
    if (m_target_height > 0) {
        disp_h = m_target_height;
    }
    disp_w &= ~1;  // 对齐到 2
    disp_h &= ~1;

    int num_surfaces = fmt->min_num_decode_surfaces;
    if (num_surfaces < 1) {
        num_surfaces = 1;
    }

    // 已建解码器且分辨率不变 -> 复用
    if (m_decoder && disp_w == m_width && disp_h == m_height) {
        return m_num_surfaces;
    }
    if (m_decoder) {
        cuvidDestroyDecoder(m_decoder);
        m_decoder = nullptr;
    }

    CUVIDDECODECREATEINFO ci{};
    ci.CodecType           = fmt->codec;
    ci.ChromaFormat        = fmt->chroma_format;
    ci.OutputFormat        = cudaVideoSurfaceFormat_NV12;
    ci.bitDepthMinus8      = fmt->bit_depth_luma_minus8;
    ci.DeinterlaceMode     = cudaVideoDeinterlaceMode_Weave;  // 逐行
    ci.ulNumOutputSurfaces = 2;
    ci.ulCreationFlags     = cudaVideoCreate_PreferCUVID;
    ci.ulNumDecodeSurfaces = num_surfaces;
    ci.ulWidth             = fmt->coded_width;
    ci.ulHeight            = fmt->coded_height;
    ci.ulMaxWidth          = fmt->coded_width;
    ci.ulMaxHeight         = fmt->coded_height;
    ci.ulTargetWidth       = disp_w;
    ci.ulTargetHeight      = disp_h;
    ci.display_area.left   = (short)fmt->display_area.left;
    ci.display_area.top    = (short)fmt->display_area.top;
    ci.display_area.right  = (short)fmt->display_area.right;
    ci.display_area.bottom = (short)fmt->display_area.bottom;
    ci.vidLock             = m_ctxlock;

    CUresult r = cuvidCreateDecoder(&m_decoder, &ci);
    if (r != CUDA_SUCCESS) {
        const char *es = nullptr;
        cuGetErrorString(r, &es);
        ErrorL << "cuvidCreateDecoder failed (" << (int)r << " " << (es ? es : "?") << ")";
        return 0;
    }

    m_width        = disp_w;
    m_height       = disp_h;
    m_surface_h    = disp_h;  // UV plane 偏移 = pitch * ulTargetHeight
    m_num_surfaces = num_surfaces;
    InfoL << "NVDEC 解码器就绪 " << m_width << "x" << m_height << " surfaces=" << num_surfaces;
    return num_surfaces;
}

int NvDecoder::on_decode(CUVIDPICPARAMS *pic) {
    if (!m_decoder) {
        return 0;
    }
    return cuvidDecodePicture(m_decoder, pic) == CUDA_SUCCESS ? 1 : 0;
}

int NvDecoder::on_display(CUVIDPARSERDISPINFO *disp) {
    if (!m_decoder) {
        return 0;
    }

    CUVIDPROCPARAMS vpp{};
    vpp.progressive_frame = disp->progressive_frame;
    vpp.second_field      = disp->repeat_first_field + 1;
    vpp.top_field_first   = disp->top_field_first;
    vpp.unpaired_field    = disp->repeat_first_field < 0 ? 1 : 0;
    vpp.output_stream     = 0;

    CUdeviceptr  src_ptr   = 0;
    unsigned int src_pitch = 0;
    CUresult     r = cuvidMapVideoFrame(m_decoder, disp->picture_index, &src_ptr, &src_pitch, &vpp);
    if (r != CUDA_SUCCESS) {
        ErrorL << "cuvidMapVideoFrame failed (" << (int)r << ")";
        return 0;
    }

    // 从复用池取一块【稳定指针】NV12 缓冲(空闲判据 use_count()==1)，没有空闲就扩一块。
    // 用普通 cudaMalloc(不绑 stream→非 async 池)，指针稳定，NVENC 才能注册；复用避免每帧
    // malloc/free 的设备级同步。zero_init=false：紧接着被两次拷贝整块覆盖，无需清零。
    std::shared_ptr<video_pipeline::graph::GpuBuffer> nv12;
    for (auto &buf : m_nv12_pool) {
        if (buf.use_count() == 1) { // 只剩池自身持有 = 下游已用完，可复用
            nv12 = buf;
            break;
        }
    }
    if (!nv12) {
        nv12 = std::make_shared<video_pipeline::graph::GpuBuffer>();
        m_nv12_pool.push_back(nv12);
    }
    auto *dst = (uint8_t *)nv12->deviceData((size_t)m_width * m_height * 3 / 2, /*zero_init=*/false);
    bool  ok  = true;

    CUDA_MEMCPY2D m{};
    m.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    m.srcDevice     = src_ptr;
    m.srcPitch      = src_pitch;
    m.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    m.dstDevice     = (CUdeviceptr)dst;
    m.dstPitch      = m_width;
    m.WidthInBytes  = m_width;
    m.Height        = m_height;  // Y plane
    // 异步拷贝走本解码器的流(不再像 cuMemcpy2D 那样用 null 流做设备级同步)。
    if (cuMemcpy2DAsync(&m, m_stream) != CUDA_SUCCESS) {
        ok = false;
    }

    // UV plane：源偏移 pitch * surface_h，高 = h/2
    m.srcDevice = src_ptr + (CUdeviceptr)src_pitch * m_surface_h;
    m.dstDevice = (CUdeviceptr)(dst + (size_t)m_width * m_height);
    m.Height    = m_height / 2;
    if (cuMemcpy2DAsync(&m, m_stream) != CUDA_SUCCESS) {
        ok = false;
    }

    // 同步本解码器的流：保证 NV12 写满后再入队交给下游(推理/编码在各自流上读)。
    // 这是 per-decoder 同步，不阻塞其他解码器/推理实例。unmap 须在拷贝完成后。
    cudaStreamSynchronize(m_stream);
    cuvidUnmapVideoFrame(m_decoder, src_ptr);

    if (!ok) {
        ErrorL << "cuMemcpy2D NV12 失败";
        return 0;
    }

    video_pipeline::graph::GpuImageData imageData;
    imageData.format = video_pipeline::graph::GpuPixelFormat::NV12;
    imageData.numPlanes = 2;
    imageData.planes[0] = {m_width, m_height, m_width, dst};
    imageData.planes[1] = {m_width / 2, m_height / 2, m_width,
                           dst + static_cast<size_t>(m_width) * m_height};

    Frame f;
    f.image   = video_pipeline::graph::GpuImage::wrap(imageData, nv12);
    f.width  = m_width;
    f.height = m_height;
    f.pts    = (int64_t)disp->timestamp;
    f.full_range = m_full_range;
    {
        std::lock_guard<std::mutex> lk(m_mtx);
        m_frames.push(std::move(f));
    }
    return 1;
}

bool NvDecoder::submit(const uint8_t *data, size_t size, int64_t pts) {
    if (!m_parser) {
        return false;
    }
    // Parser 回调在本调用线程同步执行，guard 同时覆盖 map/copy/unmap。
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }

    CUVIDSOURCEDATAPACKET pkt{};
    pkt.payload      = data;
    pkt.payload_size = (unsigned long)size;
    pkt.flags        = CUVID_PKT_TIMESTAMP;
    pkt.timestamp    = (CUvideotimestamp)pts;
    if (!data || size == 0) {
        pkt.flags |= CUVID_PKT_ENDOFSTREAM;
    }

    CUresult r = cuvidParseVideoData(m_parser, &pkt);

    if (r != CUDA_SUCCESS) {
        ErrorL << "cuvidParseVideoData failed (" << (int)r << ")";
        return false;
    }
    return true;
}

bool NvDecoder::send_eos() {
    return submit(nullptr, 0, 0);
}

bool NvDecoder::get_frame(Frame &out) {
    std::lock_guard<std::mutex> lk(m_mtx);
    if (m_frames.empty()) {
        return false;
    }
    out = std::move(m_frames.front());
    m_frames.pop();
    return true;
}

bool NvDecoder::decode(AvPacketPtr packet, OutputFormat output_format,
                       const FrameHandler &handler) {
    if (output_format != OutputFormat::NV12) {
        ErrorL << "NvDecoder only supports GPU NV12 output";
        return false;
    }
    if (!packet || !submit(packet->data, packet->size, packet->pts)) {
        return false;
    }

    Frame out;
    while (get_frame(out)) handler(std::move(out));
    return true;
}

bool NvDecoder::drain(OutputFormat output_format, const FrameHandler &handler) {
    if (output_format != OutputFormat::NV12) {
        ErrorL << "NvDecoder only supports GPU NV12 output";
        return false;
    }
    if (!send_eos()) {
        return false;
    }

    Frame out;
    while (get_frame(out)) handler(std::move(out));
    return true;
}

}  // namespace video_pipeline::codec

#endif  // ENABLE_NVDEC
