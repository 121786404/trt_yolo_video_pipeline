//
// Dump raw decoded frames through FFmpeg muxers.
//

#ifndef VIDEOPIPELINE_RAWFRAMEOUTPUTNODE_H
#define VIDEOPIPELINE_RAWFRAMEOUTPUTNODE_H

#include "graph/runtime/ProcessNode.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct AVFormatContext;
struct AVStream;

namespace video_pipeline::graph {

class CudaPrimaryContext;

class RawFrameOutputNode : public video_pipeline::graph::Node {
public:
    using ptr = std::shared_ptr<RawFrameOutputNode>;

    // Writes yuv4mpegpipe(.y4m). Input frames are GPU NV12; FFmpeg's y4m muxer
    // does not accept NV12, so frames are stored as planar yuv420p.
    RawFrameOutputNode(std::string name,
                       std::string output_path,
                       int         width      = 0,
                       int         height     = 0,
                       int         fps        = 25,
                       int         max_frames = 0);
    ~RawFrameOutputNode() override;

    bool Init() override;

private:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override;

    bool open_if_needed(int width, int height);
    bool write_y4m_packet(const uint8_t *i420, int64_t pts);
    void close();
    void nv12_to_i420(const uint8_t *nv12, uint8_t *i420) const;

private:
    std::unique_ptr<CudaPrimaryContext> m_cuda_context;
    std::string m_output_path;
    int         m_width      = 0;
    int         m_height     = 0;
    int         m_fps        = 25;
    int         m_max_frames = 0;
    int         m_frame_count = 0;

    AVFormatContext *m_format_ctx = nullptr;
    AVStream        *m_stream     = nullptr;
    bool             m_header_written = false;

    std::vector<uint8_t> m_nv12_host;
    std::vector<uint8_t> m_i420_host;
    std::mutex           m_mutex;
};

}  // namespace video_pipeline::graph

#endif  // VIDEOPIPELINE_RAWFRAMEOUTPUTNODE_H
