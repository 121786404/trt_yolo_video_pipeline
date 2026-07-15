#include "graph/node/ImageDrawNode.h"
#include "graph/cuda/core/CudaPrimaryContext.h"
#include "graph/cuda/core/GpuMemory.h"
#include "graph/cuda/cuosd/cuosd.h"
#include "graph/data/DetectionResultFuture.h"
#include "utils/TimeTicker.h"
#include <algorithm>
#include <map>
#include <sstream>
#include <tuple>
#include <vector>
namespace video_pipeline::graph {

struct ImageDrawNode::Context {
    explicit Context(int device_id) : cuda_context(device_id) {}

    video_pipeline::graph::CudaPrimaryContext cuda_context;
    cuOSDContext_t cuosd = nullptr;
    cudaStream_t stream = nullptr;
    std::string font = "resource/fonts/simhei.ttf";
};

namespace {

int clamp_int(int value, int low, int high) {
    return std::max(low, std::min(value, high));
}

}  // namespace

ImageDrawNode::ImageDrawNode(std::string name, int device_id)
    : Node(std::move(name), video_pipeline::graph::NODE_TYPE::MID_NODE),
      m_context(std::make_unique<Context>(device_id)) {}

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
    // Like GstCudaContext users, destroy CUDA resources while their owning context is alive/current.
    auto context_guard = m_context->cuda_context.push();
    if (!context_guard) {
        return;
    }
    if (m_context->cuosd) {
        cuosd_context_destroy(m_context->cuosd);
        m_context->cuosd = nullptr;
    }
    if (m_context->stream) {
        cudaStreamDestroy(m_context->stream);
        m_context->stream = nullptr;
    }
}

video_pipeline::graph::BaseData::ptr ImageDrawNode::handle_data(video_pipeline::graph::BaseData::ptr data) {
    TimeTicker();
    void *image0 = nullptr;
    void *image1 = nullptr;
    if (!data->GPU_IMAGE) {
        return data;
    }
    int w = data->GPU_IMAGE->width();
    int h = data->GPU_IMAGE->height();
    int stride = data->GPU_IMAGE->plane(0).rowStride;
    cuOSDImageFormat image_format = cuOSDImageFormat::None;
    if (data->GPU_IMAGE->format() == video_pipeline::graph::GpuPixelFormat::NV12) {
        image0 = data->GPU_IMAGE->plane(0).basePtr;
        image1 = data->GPU_IMAGE->plane(1).basePtr;
        image_format = cuOSDImageFormat::PitchLinearNV12;
    } else if (data->GPU_IMAGE->format() == video_pipeline::graph::GpuPixelFormat::BGR8) {
        image0 = data->GPU_IMAGE->plane(0).basePtr;
        image_format = cuOSDImageFormat::BGR;
    } else {
        return data;
    }

    auto context_guard = m_context->cuda_context.push();
    if (!context_guard) {
        ErrorL << "ImageDrawNode failed to activate CUDA context";
        return data;
    }

    DetectBoxArray box_array;
    video_pipeline::graph::tryGetDetectionResult(data->DETECTBOX_FUTURE, box_array, "ImageDrawNode");

    if (!m_context->cuosd) {
        m_context->cuosd = cuosd_context_create();
        cuosd_set_text_backend(m_context->cuosd, cuOSDTextBackend::StbTrueType);
    }
    if (!m_context->stream) {
        cudaStreamCreate(&m_context->stream);
    }

    // mask 的 GPU 缓冲需存活到 cuosd_apply 之后
    std::vector<std::shared_ptr<video_pipeline::graph::GpuBuffer>> mask_keep;

    std::map<int, int> class_count;
    for (auto &obj : box_array) {
        class_count[obj.class_label]++;
    }

    if (m_config.show_object_count || m_config.show_class_count) {
        std::ostringstream oss;
        if (m_config.show_object_count) {
            oss << "Objects=" << box_array.size();
        }
        if (m_config.show_class_count) {
            for (int cls : m_config.count_class_ids) {
                if (oss.tellp() > 0) {
                    oss << " ";
                }
                auto name_it = m_config.class_names.find(cls);
                const std::string name =
                    name_it != m_config.class_names.end() ? name_it->second : std::to_string(cls);
                oss << name << "=" << class_count[cls];
            }
        }
        cuosd_draw_text(m_context->cuosd, oss.str().c_str(), m_config.text_size, m_context->font.c_str(), 8, 8,
                        cuOSDColor{255, 255, 255, 255});
    }

    for (auto &obj : box_array) {
        uint8_t b, g, r;
        std::tie(b, g, r) = random_color(obj.track_id >= 0 ? obj.track_id : obj.class_label);
        cuOSDColor color{r, g, b, 255};
        int        l  = (int)obj.left;
        int        t  = (int)obj.top;
        int        rr = (int)obj.right;
        int        bb = (int)obj.bottom;
        if (obj.has_rotation) {
            int cx = (l + rr) / 2;
            int cy = (t + bb) / 2;
            int bw = std::max(1, rr - l);
            int bh = std::max(1, bb - t);
            cuosd_draw_rotationbox(m_context->cuosd, cx, cy, bw, bh, obj.rotation, m_config.line_width, color);
        } else {
            cuosd_draw_rectangle(m_context->cuosd, l, t, rr, bb, m_config.line_width, color);
        }

        std::ostringstream label;
        label << obj.class_name;
        if (m_config.show_track_id && obj.track_id >= 0) {
            label << " #" << obj.track_id;
        }
        if (m_config.show_attributes) {
            for (const auto &kv : obj.attributes) {
                if (!kv.second.label.empty()) {
                    label << " " << kv.first << ":" << kv.second.label;
                }
            }
        }
        int label_x = clamp_int(l, 0, std::max(0, w - 1));
        int label_h = std::max(16, m_config.text_size + 6);
        int reserved_top = m_config.show_object_count || m_config.show_class_count ? label_h + 8 : 0;
        int label_y = t - label_h;
        if (label_y < reserved_top) {
            label_y = bb + 2;
        }
        label_y = clamp_int(label_y, 0, std::max(0, h - label_h));
        cuosd_draw_text(m_context->cuosd, label.str().c_str(), m_config.text_size, m_context->font.c_str(),
                        label_x, label_y, color);

        // 分割 mask（YOLO detect 用不到；分割模型走此分支）
        if (!obj.mask.empty() && l >= 0 && t >= 0 && rr <= w && bb <= h && rr > l && bb > t) {
            int mw = obj.mask_width, mh = obj.mask_height;
            // 8bit mask → float，上传 GPU 给 cuOSD 的 segmentmask
            std::vector<float> maskf((size_t)mw * mh);
            for (size_t i = 0; i < maskf.size(); ++i) {
                maskf[i] = (float)obj.mask[i];
            }
            size_t msz   = maskf.size() * sizeof(float);
            auto   mmem  = std::make_shared<video_pipeline::graph::GpuBuffer>();
            float *d_seg = (float *)mmem->deviceData(msz);
            cudaMemcpy(d_seg, maskf.data(), msz, cudaMemcpyHostToDevice);
            cuOSDColor seg_color{r, g, b, 128};
            // 注意：decode_single_mask 输出二值掩码(0/1)，阈值用 0.5；若用 127 会把所有
            // 前景像素(=1)过滤掉，mask 一片都画不出来。
            cuosd_draw_segmentmask(m_context->cuosd, l, t, rr, bb, 1, d_seg, mw, mh, 0.5f, color, seg_color);
            mask_keep.push_back(mmem);
        }
        for (const auto &keypoint : obj.keypoints) {
            if (keypoint.confidence < 0.25f) {
                continue;
            }
            int x = clamp_int((int)keypoint.x, 0, std::max(0, w - 1));
            int y = clamp_int((int)keypoint.y, 0, std::max(0, h - 1));
            cuosd_draw_point(m_context->cuosd, x, y, std::max(2, m_config.line_width + 1), color);
        }
    }

    cuosd_apply(m_context->cuosd, image0, image1, w, stride, h, image_format, m_context->stream, true);
    cudaStreamSynchronize(m_context->stream);  // 绘制完成后再交给下游编码节点
    return data;
}

}  // namespace video_pipeline::graph
