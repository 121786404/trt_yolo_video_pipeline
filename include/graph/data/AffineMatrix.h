//
// Created by lijin on 2023/12/22.
//

#ifndef VIDEOPIPELINE_AFFINEMATRIX_H
#define VIDEOPIPELINE_AFFINEMATRIX_H

#include <algorithm>

namespace video_pipeline::cuda {

struct AffineMatrix {
    float i2d[6];  // image to dst(network), 2x3 matrix
    float d2i[6];  // dst to image, 2x3 matrix

    // 等比缩放(letterbox) + 居中：原图(from_w,from_h) → 网络输入(to_w,to_h)
    void compute(int from_w, int from_h, int to_w, int to_h) {
        float scale_x = to_w / (float)from_w;
        float scale_y = to_h / (float)from_h;
        // 取 min 保持长宽比、不裁剪（多余部分由 letterbox 填充）
        float scale = std::min(scale_x, scale_y);

        // + scale*0.5 - 0.5 使采样中心对齐
        i2d[0] = scale;
        i2d[1] = 0;
        i2d[2] = -scale * from_w * 0.5f + to_w * 0.5f + scale * 0.5f - 0.5f;
        i2d[3] = 0;
        i2d[4] = scale;
        i2d[5] = -scale * from_h * 0.5f + to_h * 0.5f + scale * 0.5f - 0.5f;

        // 求 2x3 仿射逆矩阵（等价 cv::invertAffineTransform）：
        // [A|b] 的逆为 [A^-1 | -A^-1 b]
        float a = i2d[0], b = i2d[1], c = i2d[2];
        float d = i2d[3], e = i2d[4], f = i2d[5];
        float det     = a * e - b * d;
        float inv_det = (det != 0.0f) ? 1.0f / det : 0.0f;
        d2i[0] = e * inv_det;
        d2i[1] = -b * inv_det;
        d2i[3] = -d * inv_det;
        d2i[4] = a * inv_det;
        d2i[2] = -(d2i[0] * c + d2i[1] * f);
        d2i[5] = -(d2i[3] * c + d2i[4] * f);
    }
};

}  // namespace video_pipeline::cuda

#endif  // VIDEOPIPELINE_AFFINEMATRIX_H
