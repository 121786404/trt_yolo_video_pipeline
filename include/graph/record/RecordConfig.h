#pragma once

#include <string>

namespace video_pipeline::record {

enum RecordType {
    IMAGE_RECORD,
    VIDEO_RECORD,
};

enum RecordStatus {
    NO_START,
    STARTING,
    COMPLETED,
};

struct RecordConfig {
    std::string save_path;
    std::string file_name;
    RecordType  record_type;
    int         duration;
    int         src_width;
    int         src_height;
    int         dst_width;
    int         dst_height;
    int         fps = 25;
    int         bitrate = 2 * 1024 * 1024;
};

}  // namespace video_pipeline::record
