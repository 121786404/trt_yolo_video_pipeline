#pragma once

#include "utils/logger.h"

#define FAIL_IF_ERR(X, MSG)                                                                        \
    {                                                                                              \
        tc::Error err = (X);                                                                       \
        if (!err.IsOk()) {                                                                         \
            ErrorL << "error: " << (MSG) << ": " << err << std::endl;                              \
            exit(1);                                                                               \
        }                                                                                          \
    }

#define RETURN_NULL_CHECK(X, MSG)                                                                  \
    {                                                                                              \
        tc::Error err = (X);                                                                       \
        if (!err.IsOk()) {                                                                         \
            ErrorL << "error: " << (MSG) << ": " << err << std::endl;                              \
            return nullptr;                                                                        \
        }                                                                                          \
    }

#define RETURN_FALSE_CHECK(X, MSG)                                                                 \
    {                                                                                              \
        tc::Error err = (X);                                                                       \
        if (!err.IsOk()) {                                                                         \
            ErrorL << "error: " << (MSG) << ": " << err << std::endl;                              \
            return false;                                                                          \
        }                                                                                          \
    }

#define RETURN_NULLSTR_CHECK(X, MSG)                                                               \
    {                                                                                              \
        tc::Error err = (X);                                                                       \
        if (!err.IsOk()) {                                                                         \
            ErrorL << "error: " << (MSG) << ": " << err << std::endl;                              \
            return "";                                                                             \
        }                                                                                          \
    }
