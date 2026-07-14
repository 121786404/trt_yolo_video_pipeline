#pragma once

#include "graph/data/DetectionBox.h"

#include <cstddef>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>

namespace video_pipeline::utils {

inline void write_detect_boxes(std::ostream &out,
                               int frame_index,
                               int stream_id,
                               const DetectBoxArray &boxes) {
    out << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        const auto &box = boxes[i];
        out << frame_index << ',' << stream_id << ',' << i << ','
            << box.class_label << ',' << box.confidence << ','
            << box.left << ',' << box.top << ',' << box.right << ',' << box.bottom;
        for (const auto &kv : box.attributes) {
            out << ',' << kv.first << ':' << kv.second.label << ':' << kv.second.confidence;
        }
        out << '\n';
    }
}

inline std::string format_detect_boxes(int frame_index,
                                       int stream_id,
                                       const DetectBoxArray &boxes) {
    std::ostringstream oss;
    write_detect_boxes(oss, frame_index, stream_id, boxes);
    return oss.str();
}

}  // namespace video_pipeline::utils
