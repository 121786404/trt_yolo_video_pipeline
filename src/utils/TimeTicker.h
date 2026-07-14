/*
 * Copyright (c) 2016 The ZLToolKit project authors. All Rights Reserved.
 *
 * This file is part of ZLToolKit(https://github.com/ZLMediaKit/ZLToolKit).
 *
 * Use of this source code is governed by MIT license that can be found in the
 * LICENSE file in the root of the source tree. All contributing project authors
 * may be found in the AUTHORS file in the root of the source tree.
 */

#ifndef UTIL_TIMETICKER_H_
#define UTIL_TIMETICKER_H_

#include "logger.h"
#include <cassert>

namespace video_pipeline::utils {

class Ticker {
public:
    /**
     * 此对象可以用于代码执行时间统计，以可以用于一般计时
     * @param min_ms 开启码执行时间统计时，如果代码执行耗时超过该参数，则打印警告日志
     * @param ctx 日志上下文捕获，用于捕获当前日志代码所在位置
     * @param print_log 是否打印代码执行时间
     */
    Ticker(uint64_t          min_ms = 0,
           LogContextCapture ctx =
               LogContextCapture(Logger::Instance(), LWarn, __FILE__, "", __LINE__),
           bool print_log = false)
        : _ctx(std::move(ctx)) {
        if (!print_log) {
            _ctx.clear();
        }
        _created = _begin = getCurrentMillisecond();
        _min_ms           = min_ms;
    }

    ~Ticker() {
        uint64_t tm = createdTime();
        if (tm > _min_ms) {
            _ctx << "take time: " << tm << "ms";
        } else {
            _ctx.clear();
        }
    }

    /**
     * 获取上次resetTime后至今的时间，单位毫秒
     */
    uint64_t elapsedTime() const {
        return getCurrentMillisecond() - _begin;
    }

    /**
     * 获取从创建至今的时间，单位毫秒
     */
    uint64_t createdTime() const {
        return getCurrentMillisecond() - _created;
    }

    /**
     * 重置计时器
     */
    void resetTime() {
        _begin = getCurrentMillisecond();
    }

private:
    uint64_t          _min_ms;
    uint64_t          _begin;
    uint64_t          _created;
    LogContextCapture _ctx;
};

#if !defined(NDEBUG)
#    define TimeTicker() video_pipeline::utils::Ticker __ticker(0, WarnL, true)
#    define TimeTicker1(tm) video_pipeline::utils::Ticker __ticker1(tm, WarnL, true)
#    define TimeTicker2(tm, log) video_pipeline::utils::Ticker __ticker2(tm, log, true)
#else
#    define TimeTicker()
#    define TimeTicker1(tm)
#    define TimeTicker2(tm, log)
#endif

} /* namespace video_pipeline::utils */
#endif /* UTIL_TIMETICKER_H_ */
