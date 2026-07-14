#pragma once

#include "utils/logger.h"

#include <cuda.h>

// 用于返回 bool 的 FFmpeg CUDA Driver API 初始化路径。
#define CU_CHECK(call, msg)                                                                         \
    do {                                                                                            \
        CUresult cu_check_result = (call);                                                          \
        if (cu_check_result != CUDA_SUCCESS) {                                                      \
            const char *cu_check_error = nullptr;                                                   \
            cuGetErrorString(cu_check_result, &cu_check_error);                                     \
            ErrorL << msg << " (CUresult=" << static_cast<int>(cu_check_result) << " "             \
                   << (cu_check_error ? cu_check_error : "?") << ")";                              \
            return false;                                                                           \
        }                                                                                           \
    } while (false)
