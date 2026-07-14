#pragma once

#include "graph/data/DetectionBox.h"
#include "utils/logger.h"

#include <exception>
#include <future>
#include <memory>

namespace video_pipeline::graph {

inline bool tryGetDetectionResult(const std::shared_future<DetectBoxArray> &future,
                                  DetectBoxArray                           &result,
                                  const char                               *context) {
    result.clear();
    if (!future.valid()) {
        WarnL << context << ": detection future is invalid";
        return false;
    }
    try {
        result = future.get();
        return true;
    } catch (const std::future_error &error) {
        DebugL << context << ": detection future unavailable: " << error.what();
    } catch (const std::exception &error) {
        ErrorL << context << ": detection producer failed: " << error.what();
    } catch (...) {
        ErrorL << context << ": detection producer failed with an unknown exception";
    }
    return false;
}

inline bool trySetDetectionResult(const std::shared_ptr<std::promise<DetectBoxArray>> &promise,
                                  const DetectBoxArray                                &result,
                                  const char                                          *context) {
    if (!promise) {
        WarnL << context << ": detection promise is null";
        return false;
    }
    try {
        promise->set_value(result);
        return true;
    } catch (const std::future_error &error) {
        DebugL << context << ": detection promise unavailable: " << error.what();
        return false;
    }
}

}  // namespace video_pipeline::graph
