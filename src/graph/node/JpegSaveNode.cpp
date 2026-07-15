#include "graph/node/JpegSaveNode.h"
#include "graph/codec/NvJpegEncoder.h"

#ifdef ENABLE_NVJPEG
#include "utils/logger.h"

#include <cstdio>
#include <utility>
#include <vector>
#endif

namespace video_pipeline::graph {

JpegSaveNode::JpegSaveNode(std::string name, std::string out_dir,
                           double interval_sec, int device_id)
    : video_pipeline::graph::Node(std::move(name), video_pipeline::graph::NODE_TYPE::DES_NODE)
#ifdef ENABLE_NVJPEG
      ,
      m_jpeg(std::make_unique<video_pipeline::codec::NvJpegEncoder>(device_id)),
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
    (void)device_id;
#endif
}

JpegSaveNode::~JpegSaveNode() = default;

video_pipeline::graph::BaseData::ptr JpegSaveNode::handle_data(video_pipeline::graph::BaseData::ptr data) {
    if (!data) {
        return nullptr;
    }
#ifdef ENABLE_NVJPEG
    if (!data->GPU_IMAGE) {
        return nullptr;
    }

    auto   now     = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(now - m_last).count();
    if (elapsed < m_interval) {
        return nullptr;
    }
    m_last = now;

    std::vector<uint8_t> jpg;
    if (m_jpeg->encode_nv12(*data->GPU_IMAGE, jpg)) {
        std::string path = m_out_dir + "/" + getName() + "_" + std::to_string(m_seq++) + ".jpg";
        FILE       *fp   = std::fopen(path.c_str(), "wb");
        if (fp) {
            std::fwrite(jpg.data(), 1, jpg.size(), fp);
            std::fclose(fp);
        } else {
            ErrorL << "JpegSaveNode 打开文件失败: " << path;
        }
    } else {
        ErrorL << "JpegSaveNode nvjpeg 编码失败 " << getName();
    }
#endif
    return nullptr;
}

}  // namespace video_pipeline::graph
