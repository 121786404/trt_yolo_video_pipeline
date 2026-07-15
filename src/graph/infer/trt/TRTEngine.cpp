//
// Created by lijin on 2023/12/21.
//
// 已迁移到 TensorRT 10 API：
//   getNbBindings/getBindingName/getBindingDimensions/setBindingDimensions/
//   bindingIsInput/getBindingDataType/enqueueV2  -> 基于 tensor 名字的新接口
//   getNbIOTensors/getIOTensorName/getTensorShape/setInputShape/
//   getTensorIOMode/getTensorDataType/setTensorAddress + enqueueV3
//

#include "TRTEngine.h"
#include "utils/logger.h"

#include <fstream>
#include <sstream>

namespace video_pipeline::infer {

static std::string format_shape(const nvinfer1::Dims &shape) {
    std::stringstream output;
    char              buf[64];
    const char       *fmts[] = {"%d", "x%d"};
    for (int i = 0; i < shape.nbDims; ++i) {
        snprintf(buf, sizeof(buf), fmts[i != 0], (int)shape.d[i]);
        output << buf;
    }
    return output.str();
}

static std::vector<uint8_t> load_file(const std::string &file) {
    std::ifstream in(file, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
        return {};
    }

    in.seekg(0, std::ios::end);
    size_t length = in.tellg();

    std::vector<uint8_t> data;
    if (length > 0) {
        in.seekg(0, std::ios::beg);
        data.resize(length);

        in.read((char *)&data[0], length);
    }
    in.close();
    return data;
}

TRTEngine::~TRTEngine() {
    if (m_cuda_context) {
        auto context_guard = push_cuda_context();
        if (!context_guard) {
            ErrorL << "Failed to activate CUDA context while destroying TensorRT engine";
        }
        m_context.reset();
    } else {
        m_context.reset();
    }
}

bool TRTEngine::ensure_cuda_context() {
    if (!m_cuda_context) {
        m_cuda_context =
            std::make_unique<video_pipeline::graph::CudaPrimaryContext>(m_device_id);
    }
    return m_cuda_context->valid();
}

video_pipeline::graph::CudaContextGuard TRTEngine::push_cuda_context() const {
    return m_cuda_context ? m_cuda_context->push()
                          : video_pipeline::graph::CudaContextGuard(nullptr);
}

bool TRTEngine::construct(const void *data, size_t size) {
    if (!ensure_cuda_context()) {
        return false;
    }
    auto context_guard = push_cuda_context();
    if (!context_guard) {
        return false;
    }
    m_context = std::make_shared<EngineContext>();
    if (!m_context->construct(data, size)) {
        return false;
    }
    setup();
    return true;
}
bool TRTEngine::load(const std::string &file, int device_id) {
    if (m_cuda_context && m_device_id != device_id) {
        {
            auto context_guard = push_cuda_context();
            if (!context_guard) {
                return false;
            }
            m_context.reset();
        }
        m_cuda_context.reset();
    }
    m_device_id = device_id;
    if (!ensure_cuda_context()) {
        return false;
    }
    auto context_guard = push_cuda_context();
    if (!context_guard) {
        return false;
    }
    auto data = load_file(file);
    if (data.empty()) {
        logMessage(__FILE__, __LINE__,
                   "An empty file has been loaded. Please confirm your file path: %s",
                   file.c_str());
        return false;
    }
    return this->construct(data.data(), data.size());
}
void TRTEngine::setup() {
    auto context_guard = push_cuda_context();
    if (!context_guard || !m_context) {
        return;
    }
    auto engine     = this->m_context->m_engine;
    int  nbBindings = engine->getNbIOTensors();

    binding_name_to_index_.clear();
    m_binding_names.clear();
    m_binding_names.resize(nbBindings);
    for (int i = 0; i < nbBindings; ++i) {
        const char *bindingName             = engine->getIOTensorName(i);
        binding_name_to_index_[bindingName] = i;
        m_binding_names[i]                  = bindingName;
    }
}

const char *TRTEngine::binding_name(int ibinding) {
    if (ibinding < 0 || ibinding >= static_cast<int>(m_binding_names.size())) {
        logMessage(__FILE__, __LINE__, "Invalid binding index: %d", ibinding);
        std::abort();
    }
    return m_binding_names[ibinding].c_str();
}

int TRTEngine::index(const std::string &name) {
    auto iter = binding_name_to_index_.find(name);
    if (iter == binding_name_to_index_.end()) {
        logMessage(__FILE__, __LINE__, "Cannot find binding name: %s", name.c_str());
        std::abort();
    }
    return iter->second;
}

bool TRTEngine::forward(const TensorBindings &named_bindings, cudaStream_t stream) {
    auto context_guard = push_cuda_context();
    if (!context_guard || !m_context) {
        return false;
    }
    // 按名字登记每个 IO tensor 的显存地址，与 IO 顺序无关
    auto context = this->m_context->m_context;
    for (const auto &kv : named_bindings) {
        if (!kv.second || !context->setTensorAddress(kv.first.c_str(), kv.second->deviceData())) {
            return false;
        }
    }
    return context->enqueueV3(stream);
}

std::vector<int> TRTEngine::run_dims(const std::string &name) {
    return run_dims(index(name));
}

std::vector<int> TRTEngine::run_dims(int ibinding) {
    auto context_guard = push_cuda_context();
    if (!context_guard || !m_context) {
        return {};
    }
    auto dim = this->m_context->m_context->getTensorShape(binding_name(ibinding));
    return std::vector<int>(dim.d, dim.d + dim.nbDims);
}

std::vector<int> TRTEngine::static_dims(const std::string &name) {
    return static_dims(index(name));
}

std::vector<int> TRTEngine::static_dims(int ibinding) {
    auto context_guard = push_cuda_context();
    if (!context_guard || !m_context) {
        return {};
    }
    auto dim = this->m_context->m_engine->getTensorShape(binding_name(ibinding));
    return std::vector<int>(dim.d, dim.d + dim.nbDims);
}

int TRTEngine::num_bindings() {
    auto context_guard = push_cuda_context();
    if (!context_guard || !m_context) {
        return 0;
    }
    return this->m_context->m_engine->getNbIOTensors();
}

bool TRTEngine::is_input(int ibinding) {
    auto context_guard = push_cuda_context();
    if (!context_guard || !m_context) {
        return false;
    }
    return this->m_context->m_engine->getTensorIOMode(binding_name(ibinding)) ==
           nvinfer1::TensorIOMode::kINPUT;
}

bool TRTEngine::set_run_dims(const std::string &name, const std::vector<int64_t> &dims) {
    return this->set_run_dims(index(name), dims);
}

bool TRTEngine::set_run_dims(int ibinding, const std::vector<int64_t> &dims) {
    auto context_guard = push_cuda_context();
    if (!context_guard || !m_context) {
        return false;
    }
    nvinfer1::Dims d;
    d.nbDims = (int)dims.size();
    for (size_t i = 0; i < dims.size(); ++i) {
        d.d[i] = dims[i];
    }
    return this->m_context->m_context->setInputShape(binding_name(ibinding), d);
}

int TRTEngine::numel(const std::string &name) {
    return numel(index(name));
}

int TRTEngine::numel(int ibinding) {
    auto context_guard = push_cuda_context();
    if (!context_guard || !m_context) {
        return 0;
    }
    auto dim = this->m_context->m_context->getTensorShape(binding_name(ibinding));
    return std::accumulate(dim.d, dim.d + dim.nbDims, 1, std::multiplies<int>());
}

DType TRTEngine::dtype(const std::string &name) {
    return dtype(index(name));
}

DType TRTEngine::dtype(int ibinding) {
    auto context_guard = push_cuda_context();
    if (!context_guard || !m_context) {
        return DType::FLOAT;
    }
    return (DType)this->m_context->m_engine->getTensorDataType(binding_name(ibinding));
}

bool TRTEngine::has_dynamic_dim() {
    auto context_guard = push_cuda_context();
    if (!context_guard || !m_context) {
        return false;
    }
    // check if any input or output bindings have dynamic shapes
    int numBindings = this->m_context->m_engine->getNbIOTensors();
    for (int i = 0; i < numBindings; ++i) {
        nvinfer1::Dims dims = this->m_context->m_engine->getTensorShape(binding_name(i));
        for (int j = 0; j < dims.nbDims; ++j) {
            if (dims.d[j] == -1) {
                return true;
            }
        }
    }
    return false;
}

void TRTEngine::print() {
    auto context_guard = push_cuda_context();
    if (!context_guard || !m_context) {
        return;
    }
    logMessage(__FILE__, __LINE__, "Infer %p [%s]", this,
               has_dynamic_dim() ? "DynamicShape" : "StaticShape");

    auto engine = this->m_context->m_engine;
    int  n      = engine->getNbIOTensors();

    std::vector<int> inputs, outputs;
    for (int i = 0; i < n; ++i) {
        if (engine->getTensorIOMode(binding_name(i)) == nvinfer1::TensorIOMode::kINPUT) {
            inputs.push_back(i);
        } else
            outputs.push_back(i);
    }

    logMessage(__FILE__, __LINE__, "Inputs: %d", static_cast<int>(inputs.size()));
    for (size_t k = 0; k < inputs.size(); ++k) {
        auto name = binding_name(inputs[k]);
        auto dim  = engine->getTensorShape(name);
        logMessage(__FILE__, __LINE__, "\t%d.%s : shape {%s}", static_cast<int>(k), name,
                   format_shape(dim).c_str());
    }

    logMessage(__FILE__, __LINE__, "Outputs: %d", static_cast<int>(outputs.size()));
    for (size_t k = 0; k < outputs.size(); ++k) {
        auto name = binding_name(outputs[k]);
        auto dim  = engine->getTensorShape(name);
        logMessage(__FILE__, __LINE__, "\t%d.%s : shape {%s}", static_cast<int>(k), name,
                   format_shape(dim).c_str());
    }
}
std::shared_ptr<TRTEngine> TRTEngine::CreateShared(const std::string &file, int device_id) {
    auto engine = std::make_shared<TRTEngine>();
    if (!engine->load(file, device_id)) {
        return nullptr;
    }
    return engine;
}
int TRTEngine::get_device_id() const {
    return m_device_id;
}
void TRTEngine::set_device_id(int device_id) {
    if (m_cuda_context && device_id != m_device_id) {
        ErrorL << "Cannot change TensorRT device after the CUDA context is initialized";
        return;
    }
    m_device_id = device_id;
}

}  // namespace video_pipeline::infer
