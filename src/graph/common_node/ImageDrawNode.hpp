
#pragma once

#include <utility>

#include "cuda_kernels/cuosd/cuosd.h"
#include "graph/core/common/DetectionBox.h"
#include "graph/core/node/ProcessNode.h"
#include <cuda_runtime.h>

namespace Node {

class ImageDrawNode : public GraphCore::Node {
public:
    explicit ImageDrawNode(std::string name)
        : Node(std::move(name), GraphCore::NODE_TYPE::MID_NODE) {}
    ~ImageDrawNode() override;

private:
    Data::BaseData::ptr handle_data(Data::BaseData::ptr data) override;

    // cuOSD 在 GPU NV12 上画框/文字/mask（取代 OpenCV）
    cuOSDContext_t m_cuosd  = nullptr;
    cudaStream_t   m_stream = nullptr;
    std::string    m_font   = "resource/fonts/simhei.ttf";  // stb 文字后端字体
};

class ImageDrawTrackNode : public GraphCore::Node {
public:
    explicit ImageDrawTrackNode(std::string name)
        : Node(std::move(name), GraphCore::NODE_TYPE::MID_NODE) {}

private:
    Data::BaseData::ptr handle_data(Data::BaseData::ptr data) override;
};

class ImageDrawSegNode : public GraphCore::Node {
public:
    explicit ImageDrawSegNode(std::string name)
        : Node(std::move(name), GraphCore::NODE_TYPE::MID_NODE) {}

private:
    Data::BaseData::ptr handle_data(Data::BaseData::ptr data) override;
};

// add post
class ImageKeyframeNode : public GraphCore::Node {
public:
    explicit ImageKeyframeNode(std::string name)
        : Node(std::move(name), GraphCore::NODE_TYPE::DES_NODE) {}

private:
    Data::BaseData::ptr handle_data(Data::BaseData::ptr data) override;
};


}  // namespace Node
