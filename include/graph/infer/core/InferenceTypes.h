#pragma once

namespace video_pipeline::infer {

enum class DType : int {
    FLOAT = 0,
    HALF = 1,
    INT8 = 2,
    INT32 = 3,
    BOOL = 4,
    UINT8 = 5,
};

}  // namespace video_pipeline::infer
