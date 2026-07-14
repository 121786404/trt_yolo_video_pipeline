//
// Created by lijin on 2023/8/3.
//

#ifndef TRT_YOLOV8_SERVER_BASEDATA_H
#define TRT_YOLOV8_SERVER_BASEDATA_H

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "graph/data/AffineMatrix.h"
#include "graph/data/GpuImage.h"
#include "graph/data/GpuTensor.h"
#include "graph/data/DetectionBox.h"

struct AVFrame;
struct AVPacket;

namespace video_pipeline::graph {
// 数据表存放定义
#define DataDefine(name, type) type name;

enum class YuvConversionProfile : int {
    FULL_LIBSWSCALE    = 0,  // FFmpeg yuvj420p -> BGR
    FULL_LIBJPEG       = 1,  // libjpeg fancy chroma upsampling -> BGR
    LIMITED_LIBSWSCALE = 2,  // FFmpeg video-range YUV420 -> BGR
    LIMITED_OPENCV      = 3,  // OpenCV cvtColor video-range YUV420 -> BGR
};

enum DataType {
    DATATYPE_UNKNOWN = 0,
    FRAME,    // 帧数据
    CONTROL,  // 控制数据
    DATATYPE_MAX
};

// 用于存储数据的基类
class BaseData {
public:
    using ptr = std::shared_ptr<BaseData>;

    BaseData() = delete;

    explicit BaseData(DataType data_type) {
        this->data_type = data_type;
        create_time     = std::chrono::system_clock::now();
    }

    virtual ~BaseData() = default;

    DataType get_data_type() const {
        return data_type;
    }

    DataType                              data_type;    // 数据类型
    std::chrono::system_clock::time_point create_time;  // 数据创建时间
    std::string                           data_name;    // 数据名称/数据来源

public:
    // 数据存储格式
    DataDefine(AV_PACKET, std::shared_ptr<AVPacket>);
    DataDefine(AV_FRAME, std::shared_ptr<AVFrame>);

    // 单一 GPU 图像载体。GpuImage 只描述格式和 plane 布局；YUV 转换语义统一由
    // YUV_CONVERSION_PROFILE 指定，避免在图像描述符中维护另一份 range/colorspace 状态。
    DataDefine(GPU_IMAGE, std::shared_ptr<video_pipeline::graph::GpuImage>);

    DataDefine(CUDA_AFFINMATRIX_TENSOR, std::shared_ptr<video_pipeline::graph::GpuTensor>);
    DataDefine(CUDA_AFFINMATRIX, video_pipeline::cuda::AffineMatrix);

    // 数据来源

    // 数据处理结果
    DataDefine(DETECTBOX_FUTURE, std::shared_future<DetectBoxArray>);
    DataDefine(DETECTBOX_PROMISE, std::shared_ptr<std::promise<DetectBoxArray>>);

    // 数据信息
    DataDefine(FRAME_INDEX, int);    // 帧序号，int
    DataDefine(STREAM_ID, int);      // 多路输入的逻辑流 ID，默认由 pipeline/read node 设置
    DataDefine(FRAME_WIDTH, int);    // 帧宽度（= NV12 stride），int
    DataDefine(FRAME_HEIGHT, int);   // 帧高度：解码器已按 display_area 裁到真实显示高（如 1080），int
    DataDefine(FRAME_PTS, int64_t);  // 源帧 PTS（毫秒，对应源视频时间轴；视频循环时单调递增）
    YuvConversionProfile YUV_CONVERSION_PROFILE = YuvConversionProfile::LIMITED_LIBSWSCALE;
};


class BatchData : public BaseData {
public:
    using ptr = std::shared_ptr<BatchData>;

    BatchData() = delete;

    explicit BatchData(DataType data_type) : BaseData(data_type) {}


    std::vector<BaseData::ptr> batch_data;

    DataDefine(BATCH_INPUT_TENSOR, GpuTensorLease::ptr);
    DataDefine(BATCH_OUTPUT_TENSOR, GpuTensorLease::ptr);
};


}  // namespace video_pipeline::graph

#endif  // TRT_YOLOV8_SERVER_BASEDATA_H
