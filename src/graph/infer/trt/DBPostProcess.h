#pragma once

#include "utils/Geometry.h"

#include <vector>

namespace video_pipeline::infer {

struct DBBox {
    geometry::Quad quad;
    float confidence = 0.f;
};

struct DBPostProcessConfig {
    float threshold = 0.3f;
    float box_threshold = 0.7f;
    float unclip_ratio = 1.5f;
    int max_candidates = 1000;
};

std::vector<DBBox> decode_db_boxes(const float *map,
                                   int width,
                                   int height,
                                   const DBPostProcessConfig &config);

}  // namespace video_pipeline::infer
