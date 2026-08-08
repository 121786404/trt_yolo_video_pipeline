//
// Iluvatar Corex 硬件解码实现(corex nvviddec)。parser 同步拆包并回调提交 picture，
// 后台 map 线程独立获取 GPU NV12 帧。
//
#include "IxDecoder.h"

#if defined(ENABLE_NVDEC) && defined(__ILUVATAR__)

#include "graph/cuda/core/GpuMemory.h"
#include "graph/cuda/tools/CudaCheck.h"
#include "graph/codec/SafeAVFormat.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>

namespace video_pipeline::codec {

// corex CUVIDDECODECREATEINFO.bitstreamMode（见 nvviddec 配套的 BitStreamMode 枚举）
enum { IX_BS_MODE_INTERRUPT = 0, IX_BS_MODE_RESERVED = 1, IX_BS_MODE_PIC_END = 2 };

// corex 解码器要求注册一个分辨率变更回调（不做重建——直播流分辨率通常稳定）。
// 关键：记录 display_area 的真实显示高(如 coded 1088 → display 1080)，供 map_loop 裁掉底部 padding。
static void OnStreamChangedCallback(void *userData, CUVIDFormat *fmt) {
    if (!fmt) {
        return;
    }
    int disp_h = fmt->display_area.bottom - fmt->display_area.top;
    if (auto *self = static_cast<IxDecoder *>(userData)) {
        self->note_disp_h(disp_h & ~1); // 取偶，保证 UV(2:1) 对齐
    }
}

IxDecoder::IxDecoder(int device_id) : m_device_id(device_id) {}

IxDecoder::~IxDecoder() {
    close();
}

bool IxDecoder::init_cuda() {
    // 复用该 device 的 primary context（与 CUDA runtime / IxRT 推理共享），解码出的 GPU NV12
    // 指针在推理线程里可直接用，无需跨 context 拷贝。
    m_cuda_context = std::make_unique<video_pipeline::graph::CudaPrimaryContext>(m_device_id);
    if (!m_cuda_context->valid()) {
        m_cuda_context.reset();
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }
    cudaError_t cer = cudaStreamCreate(&m_stream);
    if (cer != cudaSuccess) {
        ErrorL << "cudaStreamCreate failed: " << cudaGetErrorString(cer);
        return false;
    }
    return true;
}

bool IxDecoder::open(const Config &config) {
    if (m_opened) {
        return true;
    }
    m_full_range = config.full_range;
    if (config.codec_id == AV_CODEC_ID_H264) {
        m_codec = cudaVideoCodec_H264;
        m_bitformat = 0;  // STD_AVC
    } else if (config.codec_id == AV_CODEC_ID_HEVC) {
        m_codec = cudaVideoCodec_HEVC;
        m_bitformat = 12;  // STD_HEVC
    } else {
        ErrorL << "IxDecoder 仅支持 H264/HEVC，codec_id=" << config.codec_id;
        return false;
    }
    if (!init_cuda()) {
        return false;
    }

    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }
    CUVIDDECODECREATEINFO cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.bitFormat       = m_bitformat;
    cfg.bitstreamMode   = IX_BS_MODE_PIC_END;  // 整帧码流模式(每次喂一个完整 picture)
    cfg.wtlFormat       = 0;
    cfg.cbcrinterleave  = 1;  // 1=交错UV(NV12) / 0=平面(I420)。直接让 VPU 出 NV12，省去后续交错。
    cfg.nv21            = 0;  // 0=UV序(NV12) / 1=VU序(NV21)
    cfg.scaleDownWidth  = config.target_width;   // 0=不缩放
    cfg.scaleDownHeight = config.target_height;  // 0=不缩放
    cfg.disable_reorder = config.low_latency ? 1 : 0;

    CUresult r = cuvidCreateDecoder(m_cuda_context->handle(), &m_decoder, &cfg);
    if (r == CUDA_SUCCESS && m_decoder) {
        CUVIDCALLBACK cb;
        std::memset(&cb, 0, sizeof(cb));
        cb.pOnStreamChanged = OnStreamChangedCallback;
        r = cuvidRegisterCallback(&m_decoder, this, &cb);
    }
    if (r != CUDA_SUCCESS || !m_decoder) {
        const char *es = nullptr;
        cuGetErrorString(r, &es);
        ErrorL << "cuvidCreateDecoder failed (" << (int)r << " " << (es ? es : "?") << ")";
        return false;
    }

    CUVIDPARSERPARAMS pp{};
    pp.CodecType              = m_codec;
    pp.ulMaxNumDecodeSurfaces = 8;
    pp.ulMaxDisplayDelay      = config.low_latency ? 0 : 2;
    pp.pUserData              = this;
    pp.pfnSequenceCallback    = handle_sequence;
    pp.pfnDecodePicture       = handle_decode;
    pp.pfnDisplayPicture      = handle_display;
    r = cuvidCreateVideoParser(&m_parser, &pp);
    if (r != CUDA_SUCCESS || !m_parser) {
        ErrorL << "cuvidCreateVideoParser failed (" << static_cast<int>(r) << ")";
        cuvidDestroyDecoder(m_decoder);
        m_decoder = nullptr;
        return false;
    }

    m_opened = true;
    m_stop.store(false);
    m_decoder_eos_from_parser.store(false);
    m_width = 0;
    m_height = 0;
    m_disp_h.store(0);
    {
        std::lock_guard<std::mutex> lk(m_mtx);
        m_num_submitted_frames = 0;
        m_num_output_frames    = 0;
        m_parser_pts.clear();
        m_pending_pts.clear();
        m_eos_sent = false;
        m_drained  = false;
    }
    m_map_thread = std::thread([this]() { this->map_loop(); });  // 后台取帧
    InfoL << "corex NVDEC(IxDecoder) parser 就绪 bitFormat=" << m_bitformat;
    return true;
}

void IxDecoder::close() {
    // 先设 m_stop，再销毁 decoder 句柄，最后 join。
    // 顺序很重要：cuvidMapVideoFrame 在 EOS 后会持续阻塞，单靠 m_stop=true 无法打断它；
    // cuvidDestroyDecoder 会让正在阻塞的 cuvidMapVideoFrame 立即返回错误，
    // map_loop 感知到 r!=CUDA_SUCCESS 后 sleep 1ms 再检查 m_stop → 退出循环 → join 成功。
    m_stop.store(true);
    m_frame_ready_cv.notify_all();
    m_frame_space_cv.notify_all();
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
            if (m_map_thread.joinable()) {
                m_map_thread.join();
            }
            std::queue<Frame> empty;
            std::swap(m_frames, empty);
            m_parser_pts.clear();
            m_pending_pts.clear();
            m_nv12_pool.clear();
            if (m_stream) {
                cudaStreamDestroy(m_stream);
                m_stream = nullptr;
            }
        }
        m_cuda_context.reset();
    } else if (m_map_thread.joinable()) {
        m_map_thread.join();
    }
    m_opened = false;
}

int IxDecoder::handle_sequence(void *user, CUVIDEOFORMAT *fmt) {
    return static_cast<IxDecoder *>(user)->on_sequence(fmt);
}

int IxDecoder::handle_decode(void *user, CUVIDPICPARAMS *pic) {
    return static_cast<IxDecoder *>(user)->on_decode(pic);
}

int IxDecoder::handle_display(void *user, CUVIDPARSERDISPINFO *disp) {
    return static_cast<IxDecoder *>(user)->on_display(disp);
}

int IxDecoder::on_sequence(CUVIDEOFORMAT *) {
    // Corex 的 parser format 是占位结构；decoder 已按 open() 的 codec 配置创建。
    return 1;
}

int IxDecoder::on_decode(CUVIDPICPARAMS *pic) {
    if (!pic || !m_decoder) {
        return 0;
    }

    const bool eos = pic->eos != 0 || !pic->pBitstreamData || pic->nBitstreamDataLen == 0;
    if (eos) {
        pic->eos = 1;
    }
    int64_t pts = static_cast<int64_t>(pic->timestamp);
    if (!eos) {
        std::lock_guard<std::mutex> lk(m_mtx);
        if (!m_parser_pts.empty()) {
            pts = m_parser_pts.front();
            m_parser_pts.pop_front();
        }
        pic->timestamp = static_cast<CUvideotimestamp>(pts);
        m_pending_pts.insert(pts);
        ++m_num_submitted_frames;
    }

    if (!decode_picture(pic, "cuvidDecodePicture(parser callback)")) {
        if (!eos) {
            std::lock_guard<std::mutex> lk(m_mtx);
            auto it = m_pending_pts.find(pts);
            if (it != m_pending_pts.end()) {
                m_pending_pts.erase(it);
            }
            --m_num_submitted_frames;
        }
        return 0;
    }
    if (eos) {
        m_decoder_eos_from_parser.store(true);
    }
    return 1;
}

int IxDecoder::on_display(CUVIDPARSERDISPINFO *) {
    // Corex 输出仍由无 picture index 的 cuvidMapVideoFrame 后台线程获取。
    return 1;
}

void IxDecoder::map_loop() {
    // 后台线程：持续 cuvidMapVideoFrame 拉帧。corex 输出紧凑 NV12(pitch==width)，单次连续 DtoD。
    // cuvidMapVideoFrame 在无帧时阻塞/返回 pitch==0，故必须独立于喂码流线程(对应参考 GetFrame2Queue)。
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return;
    }
    while (!m_stop.load()) {
        unsigned long long devptr = 0;
        unsigned int       pitch  = 0;
        CUVIDPROCPARAMS    vpp;
        std::memset(&vpp, 0, sizeof(vpp));

        CUresult r = cuvidMapVideoFrame(m_decoder, &devptr, &pitch, &vpp);
        if (r != CUDA_SUCCESS || pitch == 0) {
            // 暂无就绪帧，让出 CPU 再试(map 多数实现会阻塞，这里是兜底防忙等)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }

        int w = (int)pitch;
        int h = (int)vpp.height;
        if (w <= 0 || h <= 0) {
            cuvidUnmapVideoFrame(m_decoder, devptr, 0);
            continue;
        }
        // 真实显示高(display_area)：corex 按 coded 高 h(如 1088)输出、无 crop 字段，故按显示高只拷有效行，
        // 丢弃底部 padding(如 1080~1088 那 8 行)。回调还没到(disp_h==0)时退化为不裁，首帧后即生效。
        int disp_h = m_disp_h.load();
        int out_h  = (disp_h > 0 && disp_h < h) ? disp_h : h;
        if (m_width == 0) {
            m_width  = w;
            m_height = out_h;
            InfoL << "corex 解码首帧 " << w << "x" << out_h;
        }

        // 从复用池取一块稳定指针缓冲(空闲判据 use_count()==1)，没有空闲就扩一块。
        std::shared_ptr<video_pipeline::graph::GpuBuffer> nv12;
        for (auto &buf : m_nv12_pool) {
            if (buf.use_count() == 1) {
                nv12 = buf;
                break;
            }
        }
        if (!nv12) {
            nv12 = std::make_shared<video_pipeline::graph::GpuBuffer>();
            m_nv12_pool.push_back(nv12);
        }
        // cbcrinterleave=1：VPU 输出 NV12(Y 平面 coded 高 h 行，其后紧跟交错 UV)。
        // 按显示高 out_h 裁拷：Y 取前 out_h 行；UV 从源偏移 w*h(coded 高)处取前 out_h/2 行。
        // 输出缓冲是紧凑的 w*out_h*3/2，下游 UV 偏移 = w*out_h，FRAME_HEIGHT 即真实显示高。
        size_t y_sz  = (size_t)w * out_h;
        size_t uv_sz = (size_t)w * (out_h / 2);
        auto  *dst   = (uint8_t *)nv12->deviceData(y_sz + uv_sz, /*zero_init=*/false);

        CUresult cr  = cuMemcpyDtoDAsync((CUdeviceptr)dst, (CUdeviceptr)devptr, y_sz, m_stream);
        CUresult cr2 = cuMemcpyDtoDAsync((CUdeviceptr)(dst + y_sz),
                                         (CUdeviceptr)(devptr + (size_t)w * h), uv_sz, m_stream);
        // 同步本解码器的流：保证 NV12 写满后再入队；unmap 须在拷贝完成后。
        cudaStreamSynchronize(m_stream);
        cuvidUnmapVideoFrame(m_decoder, devptr, 0);
        if (cr != CUDA_SUCCESS || cr2 != CUDA_SUCCESS) {
            ErrorL << "cuMemcpyDtoD NV12 失败 (" << (int)cr << "," << (int)cr2 << ")";
            continue;
        }

        video_pipeline::graph::GpuImageData imageData;
        imageData.format = video_pipeline::graph::GpuPixelFormat::NV12;
        imageData.numPlanes = 2;
        imageData.planes[0] = {w, out_h, w, dst};
        imageData.planes[1] = {w / 2, out_h / 2, w, dst + y_sz};

        Frame f;
        f.image   = video_pipeline::graph::GpuImage::wrap(imageData, nv12);
        f.width  = w;
        f.height = out_h;
        f.full_range = m_full_range;
        {
            std::unique_lock<std::mutex> lk(m_mtx);
            m_frame_space_cv.wait(lk, [this] {
                return m_stop.load() || m_frames.size() < kFrameQueueCapacity;
            });
            if (m_stop.load()) {
                break;
            }
            // Corex 的 vpp.timestamp 实测不是传入的 packet PTS。解码输出是显示顺序，
            // 对含 B 帧的流从已提交且尚未输出的 PTS 中取最小值，等价于 FFmpeg 的
            // best_effort_timestamp 顺序；不能按 packet 提交顺序简单 FIFO。
            if (!m_pending_pts.empty()) {
                auto pts_it = m_pending_pts.begin();
                f.pts = *pts_it;
                m_pending_pts.erase(pts_it);
            } else {
                f.pts = static_cast<int64_t>(vpp.timestamp);
            }
            m_frames.push(std::move(f));
            ++m_num_output_frames;
            if (m_eos_sent && m_num_output_frames >= m_num_submitted_frames) {
                m_drained = true;
            }
        }
        m_frame_ready_cv.notify_all();
    }
}

bool IxDecoder::decode_picture(CUVIDPICPARAMS *pic, const char *label) {
    int tries = 0;
    CUresult r;
    while ((r = cuvidDecodePicture(m_decoder, pic)) == CUDA_ERROR_NOT_READY) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (++tries > 1000) {
            break;
        }
    }
    if (r != CUDA_SUCCESS) {
        const char *es = nullptr;
        cuGetErrorString(r, &es);
        ErrorL << label << " failed (" << static_cast<int>(r) << " " << (es ? es : "?") << ")";
        return false;
    }
    return true;
}

bool IxDecoder::submit(const uint8_t *data, size_t size, int64_t pts) {
    if (!m_parser) {
        return false;
    }
    auto context_guard = m_cuda_context->push();
    if (!context_guard) {
        return false;
    }

    if (data && size > 0) {
        std::lock_guard<std::mutex> lk(m_mtx);
        m_parser_pts.push_back(pts);
    }

    CUVIDSOURCEDATAPACKET packet{};
    packet.payload = const_cast<uint8_t *>(data);
    packet.payload_size = static_cast<unsigned long>(size);
    CUresult r = cuvidParseVideoData(m_parser, &packet);
    if (r != CUDA_SUCCESS) {
        if (data && size > 0) {
            std::lock_guard<std::mutex> lk(m_mtx);
            auto it = std::find(m_parser_pts.begin(), m_parser_pts.end(), pts);
            if (it != m_parser_pts.end()) {
                m_parser_pts.erase(it);
            }
        }
        ErrorL << "cuvidParseVideoData failed (" << static_cast<int>(r) << ")";
        return false;
    }
    return true;
}

bool IxDecoder::send_eos() {
    if (!m_parser || !m_decoder) {
        return false;
    }
    if (!submit(nullptr, 0, 0)) {
        return false;
    }
    if (!m_decoder_eos_from_parser.load()) {
        auto context_guard = m_cuda_context->push();
        if (!context_guard) {
            return false;
        }
        CUVIDPICPARAMS pic{};
        pic.eos = 1;
        if (!decode_picture(&pic, "cuvidDecodePicture(EOS)")) {
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> lk(m_mtx);
        m_eos_sent = true;
        if (m_num_output_frames >= m_num_submitted_frames) {
            m_drained = true;
        }
    }
    m_frame_ready_cv.notify_all();
    // 剩余延迟帧由后台 map_loop 线程继续拉取，调用方通过 drain() 确定性排空。
    return true;
}

bool IxDecoder::get_frame(Frame &out) {
    std::lock_guard<std::mutex> lk(m_mtx);
    if (m_frames.empty()) {
        return false;
    }
    out = std::move(m_frames.front());
    m_frames.pop();
    m_frame_space_cv.notify_one();
    return true;
}

bool IxDecoder::decode(AvPacketPtr packet, OutputFormat output_format,
                       const FrameHandler &handler) {
    if (output_format != OutputFormat::NV12) {
        ErrorL << "IxDecoder only supports GPU NV12 output";
        return false;
    }
    if (!packet || !submit(packet->data, packet->size, packet->pts)) {
        return false;
    }

    Frame out;
    while (get_frame(out)) handler(std::move(out));
    return true;
}

bool IxDecoder::drain(OutputFormat output_format, const FrameHandler &handler) {
    if (output_format != OutputFormat::NV12) {
        ErrorL << "IxDecoder only supports GPU NV12 output";
        return false;
    }
    if (!send_eos()) {
        return false;
    }

    while (true) {
        Frame out;
        {
            std::unique_lock<std::mutex> lk(m_mtx);
            m_frame_ready_cv.wait(lk, [this] {
                return m_stop.load() || !m_frames.empty() || m_drained;
            });
            if (m_frames.empty()) {
                return m_drained;
            }
            out = std::move(m_frames.front());
            m_frames.pop();
        }
        m_frame_space_cv.notify_one();
        handler(std::move(out));
    }
}

}  // namespace video_pipeline::codec

#endif  // ENABLE_NVDEC && __ILUVATAR__
