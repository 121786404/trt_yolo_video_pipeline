//
// Created by lijin on 2023/12/19.
//

#ifndef VIDEOPIPELINE_DETECTIONBOX_H
#define VIDEOPIPELINE_DETECTIONBOX_H

#include <cstdint>
#include <string>
#include <vector>

struct DetectBox {
    float       left        = -1;
    float       top         = -1;
    float       right       = -1;
    float       bottom      = -1;
    float       confidence  = -1;
    int         class_label = -1;
    int         track_id    = -1;
    std::string class_name{};

    // 分割掩码（仅分割模型用；detect 恒空）。8bit 单通道、行优先，尺寸 mask_width×mask_height。
    std::vector<uint8_t> mask{};
    int                  mask_width  = 0;
    int                  mask_height = 0;

    DetectBox() = default;

    DetectBox(float left, float top, float right, float bottom, float confidence, int class_label)
        : left(left),
          top(top),
          right(right),
          bottom(bottom),
          confidence(confidence),
          class_label(class_label) {}
};

typedef std::vector<DetectBox> DetectBoxArray;

#endif  // VIDEOPIPELINE_DETECTIONBOX_H
