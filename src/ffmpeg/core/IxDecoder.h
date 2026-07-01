//
// Iluvatar Corex 硬件解码器(NVDEC/cuvid 对应物)。基于 corex 的 nvviddec.h:
// 与 NV 的 parser-回调模型不同，corex 是【无 parser】直喂 + 轮询模型——
//   cuvidCreateDecoder(ctx,&h,cfg) -> cuvidDecodePicture(h, 裸码流) -> 轮询 cuvidMapVideoFrame 取帧。
// 对外暴露与 FFmpeg::NvDecoder 完全相同的公有接口(Frame / open / decode / flush / get_frame /
// width / height)，使 FFmpegReadNode 通过 typedef 在两平台间无缝切换。
// ffmpeg 仅负责 demux，解码全程在 GPU，输出 GPU NV12(pitch==width 的紧凑布局)。
//
#pragma once

#if defined(ENABLE_NVDEC) && defined(__ILUVATAR__)

#include <cuda.h>
#include "nvviddec.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#include "cuda_kernels/cuda_tools/MixMemory.h"

namespace FFmpeg {

class IxDecoder {
public:
    // 一帧解码结果：GPU 上紧凑连续的 NV12（Y: w*h，UV: w*h/2，stride=w）
    struct Frame {
        std::shared_ptr<CUDA::MixMemory> nv12;
        int                              width  = 0;
        int                              height = 0;
        int64_t                          pts    = 0;
    };

    explicit IxDecoder(int device_id = 0);
    ~IxDecoder();

    static std::shared_ptr<IxDecoder> createShared(int device_id = 0) {
        return std::make_shared<IxDecoder>(device_id);
    }

    // codec_id: AV_CODEC_ID_H264 / AV_CODEC_ID_HEVC（用 int 避免在头里引 ffmpeg）
    // target_width/height: 解码缩放后输出宽高，0=不缩放（原分辨率）
    // low_latency: 关闭帧重排序（disable_reorder），降低延迟
    bool open(int av_codec_id, int target_width = 0, int target_height = 0,
              bool low_latency = false);
    void close();

    // 送入一个 Annex-B 压缩包（直接喂 cuvidDecodePicture），随后轮询把就绪帧搬入内部队列
    bool decode(const uint8_t *data, size_t size, int64_t pts);
    // 送 EOS，冲刷解码器内部缓存的延迟帧
    bool flush();

    // 取出一帧已解码 GPU NV12，无则返回 false
    bool get_frame(Frame &out);

    // 由分辨率回调写入 display_area 高度(disp_h)，map_loop 据此裁掉底部 padding。内部使用。
    void note_disp_h(int disp_h) {
        if (disp_h > 0)
            m_disp_h.store(disp_h);
    }

    int width() const {
        return m_width;
    }
    int height() const {
        return m_height;
    }

private:
    bool init_cuda();
    // 后台线程体：持续 cuvidMapVideoFrame 拉帧入队。corex 的 cuvidMapVideoFrame 会阻塞等待
    // 解码帧就绪，必须与喂码流(decode())在不同线程并行，否则死锁(map 等帧 / 帧等喂包)。
    void map_loop();

private:
    int          m_device_id = 0;
    CUcontext    m_ctx       = nullptr;
    cudaStream_t m_stream    = nullptr;  // per-decoder 流：NV12 的 DtoD 拷贝走它(只同步本流)
    CUvideodec   m_decoder   = nullptr;

    std::thread       m_map_thread;       // 后台取帧线程(对应参考 GetFrame2Queue)
    std::atomic<bool> m_stop{false};      // 通知 map_loop 退出

    int  m_bitformat = 0;  // corex codec id（H264=0 STD_AVC, HEVC=12 STD_HEVC）
    int  m_width     = 0;  // 首帧 cuvidMapVideoFrame 返回的 pitch(==width)
    int  m_height    = 0;  // 输出(显示)高，裁 padding 后，与 NvDecoder.m_height 对齐
    // display_area 高度(disp_h，如 1080)。corex 解码输出按 coded_height(1088)、无 crop 字段，
    // 故在分辨率回调里记录 disp_h，map_loop 据此只拷有效行、丢弃底部 padding。
    // 回调线程写 / map 线程读，用 atomic。0=未知(回调还没来)则不裁。
    std::atomic<int> m_disp_h{0};
    bool m_opened    = false;

    std::mutex        m_mtx;
    std::queue<Frame> m_frames;

    // NV12 复用池：固定 cudaMalloc 的稳定指针缓冲循环复用，避免每帧 malloc/free 的设备级同步。
    // 仅解码线程访问；空闲判据 use_count()==1(只剩池自身持有)。
    std::vector<std::shared_ptr<CUDA::MixMemory>> m_nv12_pool;
};

}  // namespace FFmpeg

#endif  // ENABLE_NVDEC && __ILUVATAR__
