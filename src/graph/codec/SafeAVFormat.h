#pragma once
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/imgutils.h>
#include <libavutil/mathematics.h>
#include <libswscale/swscale.h>
}

#include <memory>
#include <string>

#include "utils/logger.h"

/*
 * Safe libAVFormat
 * 使用智能指针管理 libAVFormat 的变量
 * 避免内存泄漏
 */

namespace video_pipeline::codec {

using AvPacketPtr = std::shared_ptr<AVPacket>;
using AvCodecContextPtr = std::shared_ptr<AVCodecContext>;
using AvFramePtr = std::shared_ptr<AVFrame>;
using AvCodecParametersPtr = std::shared_ptr<AVCodecParameters>;
using SwsContextPtr = std::shared_ptr<SwsContext>;

inline bool ffmpegCallSucceeded(int code, const char *operation, const char *file, int line) {
    if (code >= 0) {
        return true;
    }
    char error[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code, error, sizeof(error));
    ErrorL << operation << " failed at " << file << ":" << line << ": " << error
           << " (" << code << ")";
    return false;
}

inline AvFramePtr makeAvFrame() {
    return AvFramePtr(av_frame_alloc(), [](AVFrame *frame) { av_frame_free(&frame); });
}

inline AvCodecContextPtr makeAvCodecContext(const AVCodec *codec) {
    return AvCodecContextPtr(avcodec_alloc_context3(codec),
                             [](AVCodecContext *context) { avcodec_free_context(&context); });
}

inline AvPacketPtr makeAvPacket() {
    return AvPacketPtr(av_packet_alloc(), [](AVPacket *packet) { av_packet_free(&packet); });
}

inline AvPacketPtr cloneAvPacket(const AVPacket *source) {
    return AvPacketPtr(av_packet_clone(source), [](AVPacket *packet) { av_packet_free(&packet); });
}

}  // namespace video_pipeline::codec
