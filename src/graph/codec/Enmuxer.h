#pragma once

#include "Encoder.h"
#include "SafeAVFormat.h"
#include <memory>
#include <mutex>
#include <string>

namespace video_pipeline::codec {
class Enmuxer {
public:
    Enmuxer(std::shared_ptr<Encoder> encoder, std::string out_url);

    ~Enmuxer();

    bool open();

    bool write_packet(AvPacketPtr &packet);

    void write_trailer();

    void close();

    /*!
     * @brief 创建一个封装器
     * @param encoder 编码器
     * @param out_url 输出文件路径
     * @return
     */
    static std::shared_ptr<Enmuxer> createShared(std::shared_ptr<Encoder> encoder,
                                                 std::string              out_url) {
        return std::make_shared<Enmuxer>(encoder, out_url);
    }

    inline AVFormatContext *get_format_ctx() {
        return m_format_ctx;
    }

    inline AVStream *get_video_stream() const {
        return m_format_ctx->streams[m_video_stream_index];
    }

    inline AVRational get_time_base() const {
        return get_video_stream()->time_base;
    }

private:
    AVFormatContext         *m_format_ctx = nullptr;
    std::shared_ptr<Encoder> m_encoder;
    std::string              m_out_url;
    std::string              m_format_name;
    int                      m_video_stream_index = 0;
    bool                     m_is_write_trailer   = false;  // 每实例标志，避免多路 muxer 漏写 moov
    bool                     m_header_written     = false;  // 写头推迟到首包(extradata 就绪后)

    std::mutex m_mutex;
    // log
    //std::shared_ptr<spdlog::logger> logger = nullptr;
};

}  // namespace video_pipeline::codec
