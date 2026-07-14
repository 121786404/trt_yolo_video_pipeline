//
// Created by lijin on 2023/12/19.
//

#ifndef VIDEOPIPELINE_DETECTIONBOX_H
#define VIDEOPIPELINE_DETECTIONBOX_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct DetectAttribute {
    std::string label{};
    float       confidence = 0.f;
};

struct DetectKeyPoint {
    float x          = 0.f;
    float y          = 0.f;
    float confidence = 1.f;
};

struct DetectBox {
    float       left        = -1;
    float       top         = -1;
    float       right       = -1;
    float       bottom      = -1;
    float       confidence  = -1;
    int         class_label = -1;
    int         track_id    = -1;
    std::string class_name{};
    std::map<std::string, DetectAttribute> attributes{};

    // FairMOT/JDE consumes one ReID embedding per detection. Normal detector paths leave it empty.
    std::vector<float> embedding{};

    // 分割掩码（仅分割模型用；detect 恒空）。8bit 单通道、行优先，尺寸 mask_width×mask_height。
    std::vector<uint8_t> mask{};
    int                  mask_width  = 0;
    int                  mask_height = 0;

    // 姿态点和旋转框信息。坐标均已映射回原图。
    std::vector<DetectKeyPoint> keypoints{};
    bool                        has_rotation = false;
    float                       rotation     = 0.f;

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
