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
#include <fstream>
#include <sstream>

namespace TRT {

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
    if (!in.is_open())
        return {};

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

bool TRTEngine::construct(const void *data, size_t size) {
    m_context = std::make_shared<EngineContext>();
    if (!m_context->construct(data, size)) {
        return false;
    }
    setup();
    return true;
}
bool TRTEngine::load(const std::string &file, int device_id) {
    m_device_id = device_id;
    cudaSetDevice(device_id);
    auto data = load_file(file);
    if (data.empty()) {
        INFO("An empty file has been loaded. Please confirm your file path: %s", file.c_str());
        return false;
    }
    return this->construct(data.data(), data.size());
}
void TRTEngine::setup() {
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
    Assertf(ibinding >= 0 && ibinding < (int)m_binding_names.size(),
            "Invalid binding index: %d", ibinding);
    return m_binding_names[ibinding].c_str();
}

int TRTEngine::index(const std::string &name) {
    auto iter = binding_name_to_index_.find(name);
    Assertf(iter != binding_name_to_index_.end(), "Can not found the binding name: %s",
            name.c_str());
    return iter->second;
}

bool TRTEngine::forward(const std::vector<void *> &bindings,
                        void                      *stream,
                        void                      *input_consum_event) {
    // TensorRT 10: 先把每个 IO tensor 的显存地址登记，再 enqueueV3
    auto context = this->m_context->m_context;
    for (size_t i = 0; i < bindings.size(); ++i) {
        if (!context->setTensorAddress(binding_name((int)i), bindings[i])) {
            return false;
        }
    }
    return context->enqueueV3((cudaStream_t)stream);
}

bool TRTEngine::forward(const std::unordered_map<std::string, void *> &named_bindings,
                        void                                          *stream,
                        void                                          *input_consum_event) {
    // 按名字登记每个 IO tensor 的显存地址，与 IO 顺序无关
    auto context = this->m_context->m_context;
    for (auto &kv : named_bindings) {
        if (!context->setTensorAddress(kv.first.c_str(), kv.second)) {
            return false;
        }
    }
    return context->enqueueV3((cudaStream_t)stream);
}

std::vector<int> TRTEngine::run_dims(const std::string &name) {
    return run_dims(index(name));
}

std::vector<int> TRTEngine::run_dims(int ibinding) {
    auto dim = this->m_context->m_context->getTensorShape(binding_name(ibinding));
    return std::vector<int>(dim.d, dim.d + dim.nbDims);
}

std::vector<int> TRTEngine::static_dims(const std::string &name) {
    return static_dims(index(name));
}

std::vector<int> TRTEngine::static_dims(int ibinding) {
    auto dim = this->m_context->m_engine->getTensorShape(binding_name(ibinding));
    return std::vector<int>(dim.d, dim.d + dim.nbDims);
}

int TRTEngine::num_bindings() {
    return this->m_context->m_engine->getNbIOTensors();
}

bool TRTEngine::is_input(int ibinding) {
    return this->m_context->m_engine->getTensorIOMode(binding_name(ibinding)) ==
           nvinfer1::TensorIOMode::kINPUT;
}

bool TRTEngine::set_run_dims(const std::string &name, const std::vector<int64_t> &dims) {
    return this->set_run_dims(index(name), dims);
}

bool TRTEngine::set_run_dims(int ibinding, const std::vector<int64_t> &dims) {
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
    auto dim = this->m_context->m_context->getTensorShape(binding_name(ibinding));
    return std::accumulate(dim.d, dim.d + dim.nbDims, 1, std::multiplies<int>());
}

DType TRTEngine::dtype(const std::string &name) {
    return dtype(index(name));
}

DType TRTEngine::dtype(int ibinding) {
    return (DType)this->m_context->m_engine->getTensorDataType(binding_name(ibinding));
}

bool TRTEngine::has_dynamic_dim() {
    // check if any input or output bindings have dynamic shapes
    int numBindings = this->m_context->m_engine->getNbIOTensors();
    for (int i = 0; i < numBindings; ++i) {
        nvinfer1::Dims dims = this->m_context->m_engine->getTensorShape(binding_name(i));
        for (int j = 0; j < dims.nbDims; ++j) {
            if (dims.d[j] == -1)
                return true;
        }
    }
    return false;
}

void TRTEngine::print() {
    INFO("Infer %p [%s]", this, has_dynamic_dim() ? "DynamicShape" : "StaticShape");

    auto engine = this->m_context->m_engine;
    int  n      = engine->getNbIOTensors();

    std::vector<int> inputs, outputs;
    for (int i = 0; i < n; ++i) {
        if (engine->getTensorIOMode(binding_name(i)) == nvinfer1::TensorIOMode::kINPUT)
            inputs.push_back(i);
        else
            outputs.push_back(i);
    }

    INFO("Inputs: %d", (int)inputs.size());
    for (size_t k = 0; k < inputs.size(); ++k) {
        auto name = binding_name(inputs[k]);
        auto dim  = engine->getTensorShape(name);
        INFO("\t%d.%s : shape {%s}", (int)k, name, format_shape(dim).c_str());
    }

    INFO("Outputs: %d", (int)outputs.size());
    for (size_t k = 0; k < outputs.size(); ++k) {
        auto name = binding_name(outputs[k]);
        auto dim  = engine->getTensorShape(name);
        INFO("\t%d.%s : shape {%s}", (int)k, name, format_shape(dim).c_str());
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
    m_device_id = device_id;
}

}  // namespace TRT
