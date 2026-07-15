//
// 直接调用 NVIDIA Video Codec SDK (NVDEC/cuvid) 的硬件解码器实现。
// ffmpeg 仅负责 demux（提供压缩 AVPacket），解码全程在 GPU，输出 GPU NV12，
// 无任何 GPU->CPU->GPU 往返。配合上层 cuOSD 画框 + NVENC 编码，构成全 GPU NV12 链路。
//
#pragma once

// corex(__ILUVATAR__) 平台无 cuviddec.h/nvcuvid.h，解码改用 IxDecoder(corex nvviddec)。
#if defined(ENABLE_NVDEC) && !defined(__ILUVATAR__)

#include "Decoder.h"
#include "graph/cuda/core/CudaPrimaryContext.h"

#include <cuda.h>
#include "cuviddec.h"
#include "nvcuvid.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <queue>
#include <vector>

namespace video_pipeline::codec {

class NvDecoder final : public Decoder {
public:
    explicit NvDecoder(int device_id = 0);
    ~NvDecoder() override;

    static std::shared_ptr<NvDecoder> createShared(int device_id = 0) {
        return std::make_shared<NvDecoder>(device_id);
    }

    bool open(const Config &config) override;
    bool decode(AvPacketPtr packet, OutputFormat output_format,
                const FrameHandler &handler) override;
    bool drain(OutputFormat output_format, const FrameHandler &handler) override;
    void close() override;

    int width() const {
        return m_width;
    }
    int height() const {
        return m_height;
    }

private:
    bool init_cuda();
    bool submit(const uint8_t *data, size_t size, int64_t pts);
    bool send_eos();
    bool get_frame(Frame &out);

    // parser 三个回调（static 转发到成员）
    static int CUDAAPI handle_sequence(void *user, CUVIDEOFORMAT *fmt);
    static int CUDAAPI handle_decode(void *user, CUVIDPICPARAMS *pic);
    static int CUDAAPI handle_display(void *user, CUVIDPARSERDISPINFO *disp);
    int                on_sequence(CUVIDEOFORMAT *fmt);
    int                on_decode(CUVIDPICPARAMS *pic);
    int                on_display(CUVIDPARSERDISPINFO *disp);

private:
    int            m_device_id = 0;
    std::unique_ptr<video_pipeline::graph::CudaPrimaryContext> m_cuda_context;
    cudaStream_t   m_stream    = nullptr;  // per-decoder 流：NV12 的 cuMemcpy2DAsync 走它(只同步本流，不阻塞别的解码器)
    CUvideoctxlock m_ctxlock   = nullptr;
    CUvideoparser  m_parser    = nullptr;
    CUvideodecoder m_decoder   = nullptr;

    cudaVideoCodec m_codec        = cudaVideoCodec_H264;
    int            m_width        = 0;  // 显示宽（display_area）
    int            m_height       = 0;  // 显示高
    int            m_surface_h    = 0;  // 解码 target 高（UV plane 偏移按此算）
    int            m_num_surfaces = 0;
    bool           m_opened       = false;

    int            m_target_width  = 0;      // 解码缩放目标宽，0=不缩放
    int            m_target_height = 0;      // 解码缩放目标高，0=不缩放
    bool           m_low_latency   = false;  // 关闭显示延迟（ulMaxDisplayDelay=0）
    bool           m_full_range    = false;

    std::mutex        m_mtx;
    std::queue<Frame> m_frames;

    // NV12 复用池：固定 cudaMalloc 出来的【稳定指针】缓冲，循环复用，避免每帧 malloc/free 的
    // 设备级同步。稳定指针是 NVENC 注册输入资源(nvEncRegisterResource)的硬性要求——
    // 故不能用 cudaMallocAsync 的池内存(物理后备会变，注册会失败 NVENCSTATUS=23)。
    // 仅解码线程访问；缓冲空闲判据：use_count()==1(只剩池自身持有)。
    std::vector<std::shared_ptr<video_pipeline::graph::GpuBuffer>> m_nv12_pool;
};

}  // namespace video_pipeline::codec

#endif  // ENABLE_NVDEC
