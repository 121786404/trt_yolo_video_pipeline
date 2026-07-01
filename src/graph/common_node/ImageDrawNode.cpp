#include "ImageDrawNode.hpp"
#include "cuda_kernels/cuda_tools/MixMemory.h"
#include "utils/TimeTicker.h"
#include <algorithm>
#include <tuple>
#include <vector>
namespace Node {

std::tuple<uint8_t, uint8_t, uint8_t> hsv2bgr(float h, float s, float v) {
    const int   h_i = static_cast<int>(h * 6);
    const float f   = h * 6 - h_i;
    const float p   = v * (1 - s);
    const float q   = v * (1 - f * s);
    const float t   = v * (1 - (1 - f) * s);
    float       r, g, b;
    switch (h_i) {
        case 0:
            r = v;
            g = t;
            b = p;
            break;
        case 1:
            r = q;
            g = v;
            b = p;
            break;
        case 2:
            r = p;
            g = v;
            b = t;
            break;
        case 3:
            r = p;
            g = q;
            b = v;
            break;
        case 4:
            r = t;
            g = p;
            b = v;
            break;
        case 5:
            r = v;
            g = p;
            b = q;
            break;
        default:
            r = 1;
            g = 1;
            b = 1;
            break;
    }
    return std::make_tuple(static_cast<uint8_t>(b * 255), static_cast<uint8_t>(g * 255),
                           static_cast<uint8_t>(r * 255));
}

std::tuple<uint8_t, uint8_t, uint8_t> random_color(int id) {
    float h_plane = ((((unsigned int)id << 2) ^ 0x937151) % 100) / 100.0f;
    float s_plane = ((((unsigned int)id << 3) ^ 0x315793) % 100) / 100.0f;
    return hsv2bgr(h_plane, s_plane, 1);
}

ImageDrawNode::~ImageDrawNode() {
    if (m_cuosd)
        cuosd_context_destroy(m_cuosd);
    if (m_stream)
        cudaStreamDestroy(m_stream);
}

Data::BaseData::ptr ImageDrawNode::handle_data(Data::BaseData::ptr data) {
    TimeTicker();
    if (!data->GPU_NV12)
        return data;
    int      w      = data->FRAME_WIDTH;
    int      h      = data->FRAME_HEIGHT;
    uint8_t *y_gpu  = (uint8_t *)data->GPU_NV12->gpu();
    uint8_t *uv_gpu = y_gpu + (size_t)w * h;

    DetectBoxArray box_array;
    try {
        box_array = data->DETECTBOX_FUTURE.get();
    } catch (...) {
        // stop_accepting() 销毁 promise 时抛 broken_promise，跳过绘框
    }

    if (!m_cuosd) {
        m_cuosd = cuosd_context_create();
        cuosd_set_text_backend(m_cuosd, cuOSDTextBackend::StbTrueType);
    }
    if (!m_stream)
        cudaStreamCreate(&m_stream);

    // mask 的 GPU 缓冲需存活到 cuosd_apply 之后
    std::vector<std::shared_ptr<CUDA::MixMemory>> mask_keep;

    for (auto &obj : box_array) {
        uint8_t b, g, r;
        std::tie(b, g, r) = random_color(obj.class_label);
        cuOSDColor color{r, g, b, 255};  // NV12 下用 RGB 指定颜色，cuOSD 内部转 YUV
        int        l  = (int)obj.left;
        int        t  = (int)obj.top;
        int        rr = (int)obj.right;
        int        bb = (int)obj.bottom;
        cuosd_draw_rectangle(m_cuosd, l, t, rr, bb, 2, color);
        cuosd_draw_text(m_cuosd, obj.class_name.c_str(), 16, m_font.c_str(), l, std::max(0, t - 22),
                        color);

        // 分割 mask（YOLO detect 用不到；分割模型走此分支）
        if (!obj.mask.empty() && l >= 0 && t >= 0 && rr <= w && bb <= h && rr > l && bb > t) {
            int mw = obj.mask_width, mh = obj.mask_height;
            // 8bit mask → float，上传 GPU 给 cuOSD 的 segmentmask
            std::vector<float> maskf((size_t)mw * mh);
            for (size_t i = 0; i < maskf.size(); ++i)
                maskf[i] = (float)obj.mask[i];
            size_t msz   = maskf.size() * sizeof(float);
            auto   mmem  = std::make_shared<CUDA::MixMemory>();
            float *d_seg = (float *)mmem->gpu(msz);
            cudaMemcpy(d_seg, maskf.data(), msz, cudaMemcpyHostToDevice);
            cuOSDColor seg_color{r, g, b, 128};
            // 注意：decode_single_mask 输出二值掩码(0/1)，阈值用 0.5；若用 127 会把所有
            // 前景像素(=1)过滤掉，mask 一片都画不出来。
            cuosd_draw_segmentmask(m_cuosd, l, t, rr, bb, 1, d_seg, mw, mh, 0.5f, color, seg_color);
            mask_keep.push_back(mmem);
        }
    }

    // 一次性把所有元素绘制到 GPU 上的 NV12 帧
    cuosd_apply(m_cuosd, y_gpu, uv_gpu, w, w /*stride*/, h, cuOSDImageFormat::PitchLinearNV12,
                m_stream, true);
    cudaStreamSynchronize(m_stream);  // 绘制完成后再交给下游编码节点
    return data;
}

Data::BaseData::ptr ImageDrawSegNode::handle_data(Data::BaseData::ptr data) {
    // todo
    return data;
}
Data::BaseData::ptr ImageDrawTrackNode::handle_data(Data::BaseData::ptr data) {
    // todo
    return data;
}



}  // namespace Node
