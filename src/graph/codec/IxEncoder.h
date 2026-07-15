//
// Iluvatar Corex NVENC 硬件 H.264 编码器（corex libnvencode.so）。
// 对外接口与 NvEncoder 完全一致，供 FFmpegRecordNode/FFmpegOutputNode 透明切换。
// 仅在 ENABLE_NVENC && __ILUVATAR__ 时编译。
//
// 【单线程直接符号模型】对齐独立冒烟测试 enc_standalone.cpp（已验证出有效 H264）：
//   喂一帧 NvEncEncodePicture(mapped, size) 后，紧接着 NvEncLockBitstream 取一个就绪输出，
//   cuMemcpyDtoH 读出（outputBitstream 是 device 共享显存地址）、NvEncUnLockBitstream 释放。
//   不再起后台取流线程 / 不再用包队列——之前的双线程 recv_loop 是 segfault 根源。
//
#pragma once

#include "Encoder.h"
#include "graph/cuda/core/CudaPrimaryContext.h"

#if defined(ENABLE_NVENC) && defined(__ILUVATAR__)
#include <cuda.h>
#include <deque>
#include <memory>
#include <vector>
extern "C" {
#include "nvEncodeAPI.h"  // /usr/local/corex/include/nvEncodeAPI.h (IX_ENC_* types)
}

namespace video_pipeline::codec {

class IxEncoder : public Encoder {
public:
    IxEncoder(AVCodecID codec_id, int width, int height, int fps, int bitrate, int device_id = 0);
    ~IxEncoder() override;

    bool open() override;
    // 编码 GPU NV12。输入 plane 可以带 pitch 或分离存放，内部拷入已注册的紧凑编码缓冲。
    // pts：源帧 PTS（毫秒），直传进输出包，实现真实时间轴；AV_NOPTS_VALUE 时从上一 pts 步进。
    bool encode(const video_pipeline::graph::GpuImage &image, AvPacketPtr &packet,
                int64_t pts = AV_NOPTS_VALUE) override;
    // 收尾：发结束编码标志(size=0)让编码器 flush pipeline 内残留尾帧，逐个取出；无更多返回 false
    bool flush(AvPacketPtr &packet) override;
    void close() override;

    AvCodecContextPtr get_codec_ctx() override { return m_param_ctx; }
    // PTS 以毫秒为单位，时间基固定为 {1,1000}，与 FLV/MP4 容器直接匹配，无需额外 rescale
    AVRational get_time_base() const override { return {1, 1000}; }

    static std::shared_ptr<IxEncoder> createShared(
        AVCodecID codec_id, int width, int height, int fps, int bitrate, int device_id = 0) {
        return std::make_shared<IxEncoder>(codec_id, width, height, fps, bitrate, device_id);
    }

private:
    bool init_cuda();
    bool open_session();      // 建会话 + 注册输入缓冲
    void teardown_session();  // 释放会话级资源（保留 CUDA context），供 close 复用
    bool build_param_ctx(const uint8_t *extradata, int size);
    bool feed_frame(IX_ENC_INPUT_PTR input_ptr);  // 喂一帧（NOT_READY 背压重试）
    void push_input_pts(int64_t pts);
    int64_t pop_output_pts(int64_t fallback_pts);
    // lock 一个就绪输出 -> cuMemcpyDtoH 读出 -> unlock，填进 packet。无就绪输出返回 false。
    // 首个 AU 顺便抠 SPS/PPS 填 m_param_ctx->extradata。
    // pts：毫秒，AV_NOPTS_VALUE 时自动从 m_last_pts 步进（flush 用）。
    bool lock_one(AvPacketPtr &packet, int64_t pts);

private:
    int m_device_id;

    std::unique_ptr<video_pipeline::graph::CudaPrimaryContext> m_cuda_context;
    CUEncode  m_enc = nullptr;

    // 每实例独立非阻塞流：输入 DtoD/HtoD 与输出 DtoH 都走它（单线程，无并发，一条流足够）。
    CUstream m_stream = nullptr;

    // GPU 输入路径：注册一块 device 缓冲，每帧从 GpuImage 的 plane DtoD 拷入再编码。
    CUdeviceptr           m_dev_input  = 0;
    NV_ENC_REGISTERED_PTR m_reg_res    = nullptr;  // RegisterResource 句柄
    IX_ENC_INPUT_PTR      m_mapped_res = nullptr;  // MapInputResource 后传给 EncodePicture

    int      m_frame_size      = 0;        // NvEncGetFrameSize 返回的 YUV 帧字节数
    uint8_t *m_input_buf       = nullptr;  // SDK 发送 EOS 所需的锁页主机缓冲
    int64_t  m_last_pts        = AV_NOPTS_VALUE;  // 最后一个输出包的 PTS（ms），flush 步进用
    std::deque<int64_t> m_input_pts;  // 已喂入硬编、尚未吐出编码包的输入帧 PTS（ms）
    bool     m_opened          = false;
    bool     m_extradata_ready = false;  // 首帧真实 IDR 抠到 SPS/PPS 后置真
    bool     m_eos_sent        = false;  // flush() 只发一次结束编码标志

    std::vector<uint8_t> m_first_au;  // 首个 AU 累积缓冲（抠 SPS/PPS 用，单线程无需锁）

    AvCodecContextPtr m_param_ctx;
};

}  // namespace video_pipeline::codec

#endif  // ENABLE_NVENC && __ILUVATAR__
