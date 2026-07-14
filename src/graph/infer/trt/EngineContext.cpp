//
// Created by lijin on 2023/12/21.
//

#include "EngineContext.h"
#include <NvInferPlugin.h>
#include <algorithm>
#include <cstdio>
#include <stdarg.h>
#include <string>

namespace video_pipeline::infer {
NativeInferLogger gInferLogger;

void EngineContext::destroy() {
    m_context.reset();
    m_engine.reset();
    m_runtime.reset();
}

static std::string file_name(const std::string &path, bool include_suffix) {
    if (path.empty()) {
        return "";
    }

    int p = path.rfind('/');
    int e = path.rfind('\\');
    p     = std::max(p, e);
    p += 1;

    // include suffix
    if (include_suffix) {
        return path.substr(p);
    }

    int u = path.rfind('.');
    if (u == -1) {
        return path.substr(p);
    }

    if (u <= p) {
        u = path.size();
    }
    return path.substr(p, u - p);
}

void logMessage(const char *file, int line, const char *fmt, ...) {
    va_list vl;
    va_start(vl, fmt);
    char        buffer[2048];
    std::string filename = file_name(file, true);
    int         n        = snprintf(buffer, sizeof(buffer), "[%s:%d]: ", filename.c_str(), line);
    vsnprintf(buffer + n, sizeof(buffer) - n, fmt, vl);
    va_end(vl);
    fprintf(stdout, "%s\n", buffer);
}

bool EngineContext::construct(const void *pdata, size_t size) {
    destroy();

    if (pdata == nullptr || size == 0) {
        return false;
    }

    static bool plugins_initialized = [] {
        return initLibNvInferPlugins(&gInferLogger, "");
    }();
    if (!plugins_initialized) {
        return false;
    }

    m_runtime = std::shared_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(gInferLogger),
                                                    destroy_nvidia_pointer<nvinfer1::IRuntime>);
    if (m_runtime == nullptr) {
        return false;
    }

    // TensorRT 10: deserializeCudaEngine 去掉了第三个 IPluginFactory 参数
    m_engine = std::shared_ptr<nvinfer1::ICudaEngine>(
        m_runtime->deserializeCudaEngine(pdata, size),
        destroy_nvidia_pointer<nvinfer1::ICudaEngine>);
    if (m_engine == nullptr) {
        return false;
    }

    m_context = std::shared_ptr<nvinfer1::IExecutionContext>(
        m_engine->createExecutionContext(), destroy_nvidia_pointer<nvinfer1::IExecutionContext>);
    return m_context != nullptr;
}

EngineContext::~EngineContext() {
    destroy();
}
}  // namespace video_pipeline::infer
