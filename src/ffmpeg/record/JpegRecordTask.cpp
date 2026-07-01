//
// Created by lijin on 2023/12/21.
//

#include "JpegRecordTask.h"

#include <cstdio>
#include <utility>

namespace record {
JpegRecordTask::JpegRecordTask(RecordConfig config) : RecordTask(std::move(config)) {}

void JpegRecordTask::record_handler(Data::BaseData::ptr data) {
#ifdef ENABLE_NVJPEG
    if (!data->GPU_NV12) {
        if (record_complete_cb)
            record_complete_cb("无 GPU NV12 帧", 500, m_config);
        record_status = RecordStatus::COMPLETED;
        return;
    }
    int            w  = data->FRAME_WIDTH;
    int            h  = data->FRAME_HEIGHT;
    const uint8_t *y  = (const uint8_t *)data->GPU_NV12->gpu();
    const uint8_t *uv = y + (size_t)w * h;
    // NVJPEG 硬件编码 NV12 → jpg（编码原生分辨率）
    std::vector<uint8_t> jpg;
    if (m_jpeg.encode_nv12(y, uv, w, h, jpg)) {
        std::string path = m_config.save_path + "/" + m_config.file_name;
        FILE       *fp   = fopen(path.c_str(), "wb");
        if (fp) {
            fwrite(jpg.data(), 1, jpg.size(), fp);
            fclose(fp);
            if (record_complete_cb)
                record_complete_cb("图片保存完成", 200, m_config);
        } else if (record_complete_cb) {
            record_complete_cb("打开文件失败: " + path, 500, m_config);
        }
    } else if (record_complete_cb) {
        record_complete_cb("nvjpeg 编码失败", 500, m_config);
    }
#endif
    record_status = RecordStatus::COMPLETED;
}

JpegRecordTask::~JpegRecordTask() {
    Stop();
}
}  // namespace record