//
// 流水线终点 sink：把(已经过 cuOSD 画框的) GPU NV12 帧用 NVJPEG 硬件编码成 jpg 落盘。
// 按【每路一个实例】部署 → 限频天然按路独立。默认每秒最多存 1 帧(interval_sec=1.0)。
//
// 依赖 ENABLE_NVJPEG(corex/NV 均有 NVJPEG)。不依赖 NVENC，故在 corex 平台同样可用。
//
#pragma once

#include "graph/core/common/BaseData.h"
#include "graph/core/node/ProcessNode.h"

#ifdef ENABLE_NVJPEG
#include "ffmpeg/core/NvJpegEncoder.h"
#include "utils/logger.h"
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
#endif

namespace Node {

// 每 interval_sec 秒最多保存 1 帧 jpg。文件名: <out_dir>/<node_name>_<序号>.jpg
class JpegSaveNode : public GraphCore::Node {
public:
    typedef std::shared_ptr<JpegSaveNode> ptr;

    explicit JpegSaveNode(std::string name, std::string out_dir, double interval_sec = 1.0)
        : GraphCore::Node(std::move(name), GraphCore::NODE_TYPE::DES_NODE)
#ifdef ENABLE_NVJPEG
          ,
          m_out_dir(std::move(out_dir)),
          m_interval(interval_sec)
#endif
    {
#ifdef ENABLE_NVJPEG
        // 让首帧立即满足限频(初始 last 设到一个 interval 之前)
        m_last = std::chrono::steady_clock::now() - std::chrono::seconds(3600);
#else
        (void)out_dir;
        (void)interval_sec;
#endif
    }

private:
    Data::BaseData::ptr handle_data(Data::BaseData::ptr data) override {
        if (!data)
            return nullptr;
#ifdef ENABLE_NVJPEG
        if (!data->GPU_NV12)
            return nullptr;
        // 限频：未到间隔的帧直接丢弃(OSD 上游已画好框，这里只挑 1 帧/秒落盘)
        auto   now     = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - m_last).count();
        if (elapsed < m_interval)
            return nullptr;
        m_last = now;

        int            w  = data->FRAME_WIDTH;
        int            h  = data->FRAME_HEIGHT;
        const uint8_t *y  = (const uint8_t *)data->GPU_NV12->gpu();
        const uint8_t *uv = y + (size_t)w * h;

        std::vector<uint8_t> jpg;
        if (m_jpeg.encode_nv12(y, uv, w, h, jpg)) {
            std::string path = m_out_dir + "/" + getName() + "_" + std::to_string(m_seq++) + ".jpg";
            FILE       *fp   = fopen(path.c_str(), "wb");
            if (fp) {
                fwrite(jpg.data(), 1, jpg.size(), fp);
                fclose(fp);
            } else {
                ErrorL << "JpegSaveNode 打开文件失败: " << path;
            }
        } else {
            ErrorL << "JpegSaveNode nvjpeg 编码失败 " << getName();
        }
#endif
        return nullptr;  // sink：不向下游转发
    }

#ifdef ENABLE_NVJPEG
private:
    FFmpeg::NvJpegEncoder                 m_jpeg;       // NVJPEG 硬件 jpg 编码
    std::string                           m_out_dir;    // 落盘目录
    double                                m_interval = 1.0;  // 保存间隔(秒)
    long                                  m_seq      = 0;    // 文件序号
    std::chrono::steady_clock::time_point m_last;           // 上次保存时间
#endif
};

}  // namespace Node
