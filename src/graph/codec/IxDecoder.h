//
// Iluvatar Corex 硬件解码器(NVDEC/cuvid 对应物)。parser 负责 Annex-B 拆包并通过
// decode callback 提交 picture，后台 map 线程独立获取已就绪的 GPU NV12 帧。
// 通过 Decoder 抽象接口向 FFmpegReadNode 输出帧，平台差异封装在本类内部。
// ffmpeg 仅负责 demux，解码全程在 GPU，输出 GPU NV12(pitch==width 的紧凑布局)。
//
#pragma once

#if defined(ENABLE_NVDEC) && defined(__ILUVATAR__)

#include "Decoder.h"
#include "graph/cuda/core/CudaPrimaryContext.h"

#include <cuda.h>
#include "nvviddec.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <queue>
#include <set>
#include <thread>
#include <vector>

namespace video_pipeline::codec {

class IxDecoder final : public Decoder {
public:
    explicit IxDecoder(int device_id = 0);
    ~IxDecoder() override;

    static std::shared_ptr<IxDecoder> createShared(int device_id = 0) {
        return std::make_shared<IxDecoder>(device_id);
    }

    bool open(const Config &config) override;
    bool decode(AvPacketPtr packet, OutputFormat output_format,
                const FrameHandler &handler) override;
    bool drain(OutputFormat output_format, const FrameHandler &handler) override;
    void close() override;

    // 由分辨率回调写入 display_area 高度(disp_h)，map_loop 据此裁掉底部 padding。内部使用。
    void note_disp_h(int disp_h) {
        if (disp_h > 0) {
            m_disp_h.store(disp_h);
        }
    }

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
    bool decode_picture(CUVIDPICPARAMS *pic, const char *label);
    bool get_frame(Frame &out);
    // 后台线程体：持续 cuvidMapVideoFrame 拉帧入队。corex 的 cuvidMapVideoFrame 会阻塞等待
    // 解码帧就绪，必须与喂码流(decode())在不同线程并行，否则死锁(map 等帧 / 帧等喂包)。
    void map_loop();

    static int CUDAAPI handle_sequence(void *user, CUVIDEOFORMAT *fmt);
    static int CUDAAPI handle_decode(void *user, CUVIDPICPARAMS *pic);
    static int CUDAAPI handle_display(void *user, CUVIDPARSERDISPINFO *disp);
    int on_sequence(CUVIDEOFORMAT *fmt);
    int on_decode(CUVIDPICPARAMS *pic);
    int on_display(CUVIDPARSERDISPINFO *disp);

private:
    int          m_device_id = 0;
    std::unique_ptr<video_pipeline::graph::CudaPrimaryContext> m_cuda_context;
    cudaStream_t m_stream    = nullptr;  // per-decoder 流：NV12 的 DtoD 拷贝走它(只同步本流)
    CUvideoparser m_parser   = nullptr;
    CUvideodec   m_decoder   = nullptr;

    std::thread       m_map_thread;       // 后台取帧线程(对应参考 GetFrame2Queue)
    std::atomic<bool> m_stop{false};      // 通知 map_loop 退出

    cudaVideoCodec m_codec = cudaVideoCodec_H264;
    int  m_bitformat = 0;  // decoder codec id（H264=0 STD_AVC, HEVC=12 STD_HEVC）
    int  m_width     = 0;  // 首帧 cuvidMapVideoFrame 返回的 pitch(==width)
    int  m_height    = 0;  // 输出(显示)高，裁 padding 后，与 NvDecoder.m_height 对齐
    bool m_full_range = false;
    // display_area 高度(disp_h，如 1080)。corex 解码输出按 coded_height(1088)、无 crop 字段，
    // 故在分辨率回调里记录 disp_h，map_loop 据此只拷有效行、丢弃底部 padding。
    // 回调线程写 / map 线程读，用 atomic。0=未知(回调还没来)则不裁。
    std::atomic<int> m_disp_h{0};
    bool m_opened    = false;

    std::mutex              m_mtx;
    std::condition_variable m_frame_ready_cv;
    std::condition_variable m_frame_space_cv;
    std::queue<Frame>       m_frames;
    static constexpr size_t kFrameQueueCapacity = 4;
    uint64_t m_num_submitted_frames = 0;
    uint64_t m_num_output_frames    = 0;
    // Corex parser packet 没有 timestamp 字段。按输入顺序保存 packet PTS，decode callback
    // 取出后写入待显示集合；map 线程再按显示顺序取最小 PTS。
    std::deque<int64_t> m_parser_pts;
    std::multiset<int64_t> m_pending_pts;
    std::atomic<bool> m_decoder_eos_from_parser{false};
    bool     m_eos_sent = false;
    bool     m_drained  = false;

    // NV12 复用池：固定 cudaMalloc 的稳定指针缓冲循环复用，避免每帧 malloc/free 的设备级同步。
    // 仅解码线程访问；空闲判据 use_count()==1(只剩池自身持有)。
    std::vector<std::shared_ptr<video_pipeline::graph::GpuBuffer>> m_nv12_pool;
};

}  // namespace video_pipeline::codec

#endif  // ENABLE_NVDEC && __ILUVATAR__
