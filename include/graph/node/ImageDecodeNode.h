#pragma once

#include "graph/runtime/ProcessNode.h"

#include <cuda_runtime.h>

#include <memory>
#include <string>

namespace video_pipeline::graph {

class CudaPrimaryContext;

enum class ImageDecodeOutputFormat {
    NV12 = 0,
    BGR  = 1,
};

struct ImageDecodeConfig {
    std::string image_path;
    bool                    use_hw      = false;
    bool                    fallback_sw = true;
    ImageDecodeOutputFormat output_format = ImageDecodeOutputFormat::NV12;
};

class ImageDecodeNode : public video_pipeline::graph::Node {
public:
    using ptr = std::shared_ptr<ImageDecodeNode>;

    ImageDecodeNode(std::string name, std::string image_path, bool use_hw = false);
    ImageDecodeNode(std::string name, ImageDecodeConfig config);
    ~ImageDecodeNode() override;

    bool Init() override;

private:
    void worker() override;
    bool decode_once(video_pipeline::graph::BaseData::ptr &data);

private:
    std::unique_ptr<CudaPrimaryContext> m_cuda_context;
    ImageDecodeConfig m_config;
    cudaStream_t      m_stream = nullptr;
};

}  // namespace video_pipeline::graph
