#pragma once

#include <array>
#include <vector>

namespace video_pipeline::infer::geometry {

struct Point2f {
    float x = 0.f;
    float y = 0.f;
};

struct Quad {
    Point2f points[4];  // top-left, top-right, bottom-right, bottom-left
};

struct RotatedRect {
    Quad quad;
    float width = 0.f;
    float height = 0.f;
};

float cross(const Point2f &origin, const Point2f &a, const Point2f &b);

std::vector<Point2f> convex_hull(std::vector<Point2f> points);

Quad order_quad(const std::array<Point2f, 4> &points);

bool minimum_area_rect(const std::vector<Point2f> &points, RotatedRect &rect);

float polygon_mean(const float *image, int width, int height, const Quad &quad);

std::vector<Point2f> offset_polygon_round(const Quad &quad, double distance);

}  // namespace video_pipeline::infer::geometry
