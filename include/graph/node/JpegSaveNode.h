//
// 流水线终点 sink：把(已经过 cuOSD 画框的) GPU NV12 帧用 NVJPEG 硬件编码成 jpg 落盘。
// 按【每路一个实例】部署 → 限频天然按路独立。默认每秒最多存 1 帧(interval_sec=1.0)。
//
// 依赖 ENABLE_NVJPEG(corex/NV 均有 NVJPEG)。不依赖 NVENC，故在 corex 平台同样可用。
//
#pragma once

#include "graph/runtime/ProcessNode.h"

#include <chrono>
#include <memory>
#include <string>

namespace video_pipeline::codec {
class NvJpegEncoder;
}

namespace video_pipeline::graph {

// 每 interval_sec 秒最多保存 1 帧 jpg。文件名: <out_dir>/<node_name>_<序号>.jpg
class JpegSaveNode : public video_pipeline::graph::Node {
public:
    typedef std::shared_ptr<JpegSaveNode> ptr;

    explicit JpegSaveNode(std::string name, std::string out_dir,
                          double interval_sec = 1.0, int device_id = 0);
    ~JpegSaveNode() override;

private:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override;

private:
    std::unique_ptr<video_pipeline::codec::NvJpegEncoder> m_jpeg;
    std::string                           m_out_dir;            // 落盘目录
    double                                m_interval = 1.0;     // 保存间隔(秒)
    long                                  m_seq      = 0;       // 文件序号
    std::chrono::steady_clock::time_point m_last;              // 上次保存时间
};

}  // namespace video_pipeline::graph
