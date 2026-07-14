//
// Created by lijin on 24-7-9.
//

#include "graph/infer/triton/client/TritonClient.h"
#include "utils/logger.h"

namespace video_pipeline::infer::triton {

void TritonClient::add_http_header(const std::string &key, const std::string &value) {
    std::unique_lock<std::mutex> lock(m_mutex);
    m_http_headers[key] = value;
}
bool TritonClient::Infer(TritonModelInfer::ptr model_infer) {
    InfoL << "TODO";
    return false;
}
bool TritonClient::InitSharedMemory(TritonModelInfer::ptr model_infer) {
    InfoL << "TODO";
    return false;
}
bool TritonClient::InitCudaSharedMemory(TritonModelInfer::ptr model_infer) {
    return false;
}
}  // namespace video_pipeline::infer::triton
