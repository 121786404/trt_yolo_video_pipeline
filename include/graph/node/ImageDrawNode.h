
#pragma once

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "graph/data/DetectionBox.h"
#include "graph/runtime/ProcessNode.h"

namespace video_pipeline::graph {

struct ImageDrawConfig {
    bool show_track_id      = false;
    bool show_attributes    = false;
    bool show_object_count  = false;
    bool show_class_count   = false;
    int  text_size          = 16;
    int  line_width         = 2;
    std::vector<int>              count_class_ids{};
    std::map<int, std::string>    class_names{};
};

class ImageDrawNode : public video_pipeline::graph::Node {
public:
    explicit ImageDrawNode(std::string name, int device_id = 0);
    ~ImageDrawNode() override;
    void set_config(ImageDrawConfig config) { m_config = std::move(config); }

private:
    video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data) override;

    struct Context;
    std::unique_ptr<Context> m_context;
    ImageDrawConfig m_config{};
};

}  // namespace video_pipeline::graph
