#include "graph/infer/trt/DBPostProcess.h"

#include <algorithm>
#include <cstdint>

namespace video_pipeline::infer {

std::vector<DBBox> decode_db_boxes(const float *map,
                                   int width,
                                   int height,
                                   const DBPostProcessConfig &config) {
    std::vector<DBBox> boxes;
    if (!map || width <= 0 || height <= 0) return boxes;
    std::vector<uint8_t> visited(static_cast<size_t>(width) * height, 0);
    std::vector<int> stack;
    std::vector<geometry::Point2f> component;
    stack.reserve(256);
    component.reserve(256);
    const int dx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int dy[8] = {0, 0, 1, -1, 1, -1, 1, -1};

    for (int y = 0; y < height && static_cast<int>(boxes.size()) < config.max_candidates; ++y) {
        for (int x = 0; x < width && static_cast<int>(boxes.size()) < config.max_candidates; ++x) {
            size_t seed = static_cast<size_t>(y) * width + x;
            if (visited[seed] || map[seed] <= config.threshold) continue;
            visited[seed] = 1;
            stack.clear();
            component.clear();
            stack.push_back(static_cast<int>(seed));
            while (!stack.empty()) {
                int index = stack.back();
                stack.pop_back();
                int cy = index / width;
                int cx = index - cy * width;
                component.push_back({static_cast<float>(cx), static_cast<float>(cy)});
                for (int k = 0; k < 8; ++k) {
                    int nx = cx + dx[k];
                    int ny = cy + dy[k];
                    if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
                    size_t next = static_cast<size_t>(ny) * width + nx;
                    if (visited[next] || map[next] <= config.threshold) continue;
                    visited[next] = 1;
                    stack.push_back(static_cast<int>(next));
                }
            }

            geometry::RotatedRect rect;
            if (!geometry::minimum_area_rect(component, rect) ||
                std::min(rect.width, rect.height) < 3.f) {
                continue;
            }
            float score = geometry::polygon_mean(map, width, height, rect.quad);
            if (score < config.box_threshold) continue;
            float area = rect.width * rect.height;
            float perimeter = 2.f * (rect.width + rect.height);
            if (area <= 0.f || perimeter <= 0.f) continue;
            float distance = area * config.unclip_ratio / perimeter;
            auto expanded_points = geometry::offset_polygon_round(rect.quad, distance);
            geometry::RotatedRect expanded_rect;
            if (!geometry::minimum_area_rect(expanded_points, expanded_rect) ||
                std::min(expanded_rect.width, expanded_rect.height) < 5.f) {
                continue;
            }
            boxes.push_back({expanded_rect.quad, score});
        }
    }
    return boxes;
}

}  // namespace video_pipeline::infer
