#include "utils/Geometry.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace video_pipeline::infer::geometry {

float cross(const Point2f &origin, const Point2f &a, const Point2f &b) {
    return (a.x - origin.x) * (b.y - origin.y) - (a.y - origin.y) * (b.x - origin.x);
}

std::vector<Point2f> convex_hull(std::vector<Point2f> points) {
    std::sort(points.begin(), points.end(), [](const Point2f &a, const Point2f &b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    points.erase(std::unique(points.begin(), points.end(), [](const Point2f &a, const Point2f &b) {
        return a.x == b.x && a.y == b.y;
    }), points.end());
    if (points.size() <= 2) return points;

    std::vector<Point2f> hull(points.size() * 2);
    size_t count = 0;
    for (const auto &point : points) {
        while (count >= 2 && cross(hull[count - 2], hull[count - 1], point) <= 0.f) --count;
        hull[count++] = point;
    }
    size_t lower_count = count;
    for (size_t i = points.size() - 1; i-- > 0;) {
        const auto &point = points[i];
        while (count > lower_count && cross(hull[count - 2], hull[count - 1], point) <= 0.f) --count;
        hull[count++] = point;
    }
    hull.resize(count > 1 ? count - 1 : count);
    return hull;
}

Quad order_quad(const std::array<Point2f, 4> &points) {
    Quad ordered;
    int top_left = 0, top_right = 0, bottom_right = 0, bottom_left = 0;
    float min_sum = std::numeric_limits<float>::max();
    float max_sum = std::numeric_limits<float>::lowest();
    float min_diff = std::numeric_limits<float>::max();
    float max_diff = std::numeric_limits<float>::lowest();
    for (int i = 0; i < 4; ++i) {
        float sum = points[i].x + points[i].y;
        float diff = points[i].y - points[i].x;
        if (sum < min_sum) min_sum = sum, top_left = i;
        if (sum > max_sum) max_sum = sum, bottom_right = i;
        if (diff < min_diff) min_diff = diff, top_right = i;
        if (diff > max_diff) max_diff = diff, bottom_left = i;
    }
    ordered.points[0] = points[top_left];
    ordered.points[1] = points[top_right];
    ordered.points[2] = points[bottom_right];
    ordered.points[3] = points[bottom_left];
    return ordered;
}

bool minimum_area_rect(const std::vector<Point2f> &points, RotatedRect &rect) {
    auto hull = convex_hull(points);
    if (hull.size() < 2) return false;
    double best_area = std::numeric_limits<double>::max();
    std::array<Point2f, 4> best_points{};
    for (size_t edge = 0; edge < hull.size(); ++edge) {
        const auto &p0 = hull[edge];
        const auto &p1 = hull[(edge + 1) % hull.size()];
        double length = std::hypot(static_cast<double>(p1.x - p0.x),
                                   static_cast<double>(p1.y - p0.y));
        if (length <= 0.0) continue;
        double ux = (p1.x - p0.x) / length;
        double uy = (p1.y - p0.y) / length;
        double vx = -uy;
        double vy = ux;
        double min_u = std::numeric_limits<double>::max();
        double max_u = std::numeric_limits<double>::lowest();
        double min_v = std::numeric_limits<double>::max();
        double max_v = std::numeric_limits<double>::lowest();
        for (const auto &point : hull) {
            double pu = point.x * ux + point.y * uy;
            double pv = point.x * vx + point.y * vy;
            min_u = std::min(min_u, pu);
            max_u = std::max(max_u, pu);
            min_v = std::min(min_v, pv);
            max_v = std::max(max_v, pv);
        }
        double width = max_u - min_u;
        double height = max_v - min_v;
        double area = width * height;
        if (area >= best_area) continue;
        best_area = area;
        rect.width = static_cast<float>(width);
        rect.height = static_cast<float>(height);
        best_points = {{{static_cast<float>(min_u * ux + min_v * vx),
                         static_cast<float>(min_u * uy + min_v * vy)},
                        {static_cast<float>(max_u * ux + min_v * vx),
                         static_cast<float>(max_u * uy + min_v * vy)},
                        {static_cast<float>(max_u * ux + max_v * vx),
                         static_cast<float>(max_u * uy + max_v * vy)},
                        {static_cast<float>(min_u * ux + max_v * vx),
                         static_cast<float>(min_u * uy + max_v * vy)}}};
    }
    if (!std::isfinite(best_area)) return false;
    rect.quad = order_quad(best_points);
    return true;
}

float polygon_mean(const float *image, int width, int height, const Quad &quad) {
    float min_x = quad.points[0].x, max_x = quad.points[0].x;
    float min_y = quad.points[0].y, max_y = quad.points[0].y;
    for (int i = 1; i < 4; ++i) {
        min_x = std::min(min_x, quad.points[i].x);
        max_x = std::max(max_x, quad.points[i].x);
        min_y = std::min(min_y, quad.points[i].y);
        max_y = std::max(max_y, quad.points[i].y);
    }
    int xmin = std::max(0, static_cast<int>(std::floor(min_x)));
    int xmax = std::min(width - 1, static_cast<int>(std::ceil(max_x)));
    int ymin = std::max(0, static_cast<int>(std::floor(min_y)));
    int ymax = std::min(height - 1, static_cast<int>(std::ceil(max_y)));
    std::vector<int> span_left(ymax - ymin + 1, std::numeric_limits<int>::max());
    std::vector<int> span_right(ymax - ymin + 1, std::numeric_limits<int>::min());
    auto record = [&](int x, int y) {
        if (y < ymin || y > ymax) return;
        auto index = static_cast<size_t>(y - ymin);
        span_left[index] = std::min(span_left[index], x);
        span_right[index] = std::max(span_right[index], x);
    };
    // cv2.fillPoly first rasterizes polygon edges with LINE_8 and then fills each
    // scanline between the outer edge pixels. These integer Bresenham spans match
    // drawing.cpp::CollectPolyEdges/FillEdgeCollection for a convex quadrilateral.
    for (int edge = 0; edge < 4; ++edge) {
        int x0 = static_cast<int>(quad.points[edge].x);
        int y0 = static_cast<int>(quad.points[edge].y);
        int x1 = static_cast<int>(quad.points[(edge + 1) % 4].x);
        int y1 = static_cast<int>(quad.points[(edge + 1) % 4].y);
        int delta_x = 1;
        int delta_y = 1;
        int dx = x1 - x0;
        int dy = y1 - y0;
        // OpenCV LineIterator is constructed with leftToRight=true.
        if (dx < 0) {
            dx = -dx;
            dy = -dy;
            x0 = x1;
            y0 = y1;
        }
        if (dy < 0) {
            dy = -dy;
            delta_y = -1;
        }
        bool vertical = dy > dx;
        if (vertical) {
            std::swap(dx, dy);
            std::swap(delta_x, delta_y);
        }
        int error = dx - 2 * dy;
        int plus_delta = 2 * dx;
        int minus_delta = -2 * dy;
        int minus_x = delta_x;
        int plus_x = 0;
        int minus_y = 0;
        int plus_y = delta_y;
        if (vertical) {
            std::swap(plus_y, plus_x);
            std::swap(minus_y, minus_x);
        }
        for (int i = 0; i <= dx; ++i) {
            record(x0, y0);
            int mask = error < 0 ? -1 : 0;
            error += minus_delta + (plus_delta & mask);
            x0 += minus_x + (plus_x & mask);
            y0 += minus_y + (plus_y & mask);
        }
    }

    // FillConvexPoly's fixed-point edge walker can cover one more pixel than the
    // rasterized outline on shallow edges. Union its spans with the LINE_8 spans.
    constexpr int xy_shift = 16;
    constexpr long long xy_one = 1LL << xy_shift;
    struct EdgeState {
        int index = 0;
        int direction = 0;
        long long x = -xy_one;
        long long dx = 0;
        int end_y = 0;
    };
    std::array<std::array<int, 2>, 4> vertices{};
    int top_index = 0;
    int top_y = static_cast<int>(quad.points[0].y);
    int bottom_y = top_y;
    for (int i = 0; i < 4; ++i) {
        vertices[i] = {static_cast<int>(quad.points[i].x),
                       static_cast<int>(quad.points[i].y)};
        if (vertices[i][1] < top_y) top_y = vertices[i][1], top_index = i;
        bottom_y = std::max(bottom_y, vertices[i][1]);
    }
    EdgeState edges[2];
    edges[0].index = edges[1].index = top_index;
    edges[0].end_y = edges[1].end_y = top_y;
    edges[0].direction = 1;
    edges[1].direction = 3;
    int edges_remaining = 4;
    for (int y = top_y; y <= bottom_y; ++y) {
        for (auto &edge : edges) {
            if (y < edge.end_y) continue;
            int index0 = edge.index;
            int index = (index0 + edge.direction) % 4;
            for (; edges_remaining-- > 0;) {
                int end_y = vertices[index][1];
                if (end_y > y) {
                    long long start_x = static_cast<long long>(vertices[index0][0]) << xy_shift;
                    long long end_x = static_cast<long long>(vertices[index][0]) << xy_shift;
                    long long rows = static_cast<long long>(end_y) - y;
                    edge.end_y = end_y;
                    edge.dx = ((end_x - start_x) * 2 + rows) / (2 * rows);
                    edge.x = start_x;
                    edge.index = index;
                    break;
                }
                index0 = index;
                index = (index + edge.direction) % 4;
            }
        }
        if (edges_remaining < 0) break;
        int left = edges[0].x <= edges[1].x ? 0 : 1;
        int right = left ^ 1;
        int x1 = static_cast<int>((edges[left].x + xy_one / 2) >> xy_shift);
        int x2 = static_cast<int>((edges[right].x + xy_one / 2) >> xy_shift);
        if (y >= ymin && y <= ymax) {
            auto index = static_cast<size_t>(y - ymin);
            span_left[index] = std::min(span_left[index], x1);
            span_right[index] = std::max(span_right[index], x2);
        }
        edges[0].x += edges[0].dx;
        edges[1].x += edges[1].dx;
    }

    double sum = 0.0;
    int count = 0;
    for (int y = ymin; y <= ymax; ++y) {
        size_t index = static_cast<size_t>(y - ymin);
        if (span_left[index] > span_right[index]) continue;
        int left = std::max(0, span_left[index]);
        int right = std::min(width - 1, span_right[index]);
        for (int x = left; x <= right; ++x) {
            sum += image[static_cast<size_t>(y) * width + x];
            ++count;
        }
    }
    return count > 0 ? static_cast<float>(sum / count) : 0.f;
}


std::vector<Point2f> offset_polygon_round(const Quad &quad, double distance) {
    struct IntPoint {
        long long x;
        long long y;
    };
    struct Normal {
        double x;
        double y;
    };
    auto round_clipper = [](double value) {
        return static_cast<long long>(value < 0.0 ? value - 0.5 : value + 0.5);
    };
    std::array<IntPoint, 4> points{};
    for (int i = 0; i < 4; ++i) {
        // pyclipper converts the NumPy float coordinates to Clipper cInt here.
        points[i] = {static_cast<long long>(quad.points[i].x),
                     static_cast<long long>(quad.points[i].y)};
    }
    std::array<Normal, 4> normals{};
    for (int i = 0; i < 4; ++i) {
        const auto &a = points[i];
        const auto &b = points[(i + 1) % 4];
        double dx = static_cast<double>(b.x - a.x);
        double dy = static_cast<double>(b.y - a.y);
        double inverse_length = 1.0 / std::hypot(dx, dy);
        normals[i] = {dy * inverse_length, -dx * inverse_length};
    }

    constexpr double pi = 3.1415926535897932384626433832795;
    constexpr double default_arc_tolerance = 0.25;
    double tolerance = std::min(default_arc_tolerance,
                                std::abs(distance) * default_arc_tolerance);
    double steps = pi / std::acos(1.0 - tolerance / std::abs(distance));
    steps = std::min(steps, std::abs(distance) * pi);
    double sin_step = std::sin(2.0 * pi / steps);
    double cos_step = std::cos(2.0 * pi / steps);
    double steps_per_radian = steps / (2.0 * pi);
    if (distance < 0.0) sin_step = -sin_step;

    std::vector<Point2f> output;
    output.reserve(32);
    int previous = 3;
    for (int current = 0; current < 4; ++current) {
        double sin_angle = normals[previous].x * normals[current].y -
                           normals[current].x * normals[previous].y;
        double dot = normals[previous].x * normals[current].x +
                     normals[previous].y * normals[current].y;
        if (std::abs(sin_angle * distance) < 1.0 && dot > 0.0) {
            output.push_back({
                static_cast<float>(round_clipper(points[current].x + normals[previous].x * distance)),
                static_cast<float>(round_clipper(points[current].y + normals[previous].y * distance))});
            previous = current;
            continue;
        }
        sin_angle = std::max(-1.0, std::min(1.0, sin_angle));
        if (sin_angle * distance < 0.0) {
            output.push_back({
                static_cast<float>(round_clipper(points[current].x + normals[previous].x * distance)),
                static_cast<float>(round_clipper(points[current].y + normals[previous].y * distance))});
            output.push_back({static_cast<float>(points[current].x), static_cast<float>(points[current].y)});
            output.push_back({
                static_cast<float>(round_clipper(points[current].x + normals[current].x * distance)),
                static_cast<float>(round_clipper(points[current].y + normals[current].y * distance))});
        } else {
            double angle = std::atan2(sin_angle, dot);
            int arc_steps = std::max(static_cast<int>(round_clipper(
                                         steps_per_radian * std::abs(angle))), 1);
            double nx = normals[previous].x;
            double ny = normals[previous].y;
            for (int step = 0; step < arc_steps; ++step) {
                output.push_back({
                    static_cast<float>(round_clipper(points[current].x + nx * distance)),
                    static_cast<float>(round_clipper(points[current].y + ny * distance))});
                double old_x = nx;
                nx = nx * cos_step - sin_step * ny;
                ny = old_x * sin_step + ny * cos_step;
            }
            output.push_back({
                static_cast<float>(round_clipper(points[current].x + normals[current].x * distance)),
                static_cast<float>(round_clipper(points[current].y + normals[current].y * distance))});
        }
        previous = current;
    }
    return output;
}

}  // namespace video_pipeline::infer::geometry
