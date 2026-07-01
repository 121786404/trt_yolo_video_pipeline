//
// Created by lijin on 2023/12/21.
//

#ifndef VIDEOPIPELINE_TRTm_engineH
#define VIDEOPIPELINE_TRTm_engineH

#include "EngineContext.h"
#include "TRTEngine.h"
#include <cstring>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace TRT {

enum class DType : int { FLOAT = 0, HALF = 1, INT8 = 2, INT32 = 3, BOOL = 4, UINT8 = 5 };

#define Assert(op)                                                                                 \
    do {                                                                                           \
        bool cond = !(!(op));                                                                      \
        if (!cond) {                                                                               \
            INFO("Assert failed, " #op);                                                           \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

#define Assertf(op, ...)                                                                           \
    do {                                                                                           \
        bool cond = !(!(op));                                                                      \
        if (!cond) {                                                                               \
            INFO("Assert failed, " #op " : " __VA_ARGS__);                                         \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

class TRTEngine {
public:
    typedef std::shared_ptr<TRTEngine> ptr;

    TRTEngine() = default;

    static std::shared_ptr<TRTEngine> CreateShared(const std::string &file, int device_id = 0);

    virtual ~TRTEngine() = default;

public:
    bool construct(const void *data, size_t size);

    /**
     * @brief load trt engine from file
     * @param file    trt engine file path
     * @param device_id     gpu device id
     * @return
     */
    bool load(const std::string &file, int device_id = 0);

    void setup();

    /**
     * @brief get binding index by name
     * @param name
     * @return
     */
    virtual int index(const std::string &name);

    virtual bool forward(const std::vector<void *> &bindings,
                         void                      *stream,
                         void                      *input_consum_event);

    // 按名字绑定的 forward：{tensor_name -> device_ptr}，与引擎 IO 顺序无关。
    // 多输出(如分割 det+proto)且不同导出工具输出顺序不一致时，用名字绑定更稳。
    virtual bool forward(const std::unordered_map<std::string, void *> &named_bindings,
                         void                                          *stream,
                         void                                          *input_consum_event);

    // 把 binding 下标映射到 IO tensor 名字（public，供上层按名字绑定/取名）
    const char *binding_name(int ibinding);

    virtual std::vector<int> run_dims(const std::string &name);

    virtual std::vector<int> run_dims(int ibinding);

    virtual std::vector<int> static_dims(const std::string &name);

    virtual std::vector<int> static_dims(int ibinding);

    virtual int num_bindings();

    virtual bool is_input(int ibinding);

    virtual bool set_run_dims(const std::string &name, const std::vector<int64_t> &dims);

    virtual bool set_run_dims(int ibinding, const std::vector<int64_t> &dims);

    virtual int numel(const std::string &name);

    virtual int numel(int ibinding);

    virtual DType dtype(const std::string &name);

    virtual DType dtype(int ibinding);

    virtual bool has_dynamic_dim();

    virtual void print();

    int  get_device_id() const;
    void set_device_id(int device_id);

private:
    int                                  m_device_id = 0;
    std::shared_ptr<EngineContext>       m_context;
    std::unordered_map<std::string, int> binding_name_to_index_;
    std::vector<std::string>             m_binding_names;  // index -> tensor name
};

}  // namespace TRT

#endif  // VIDEOPIPELINE_TRTm_engineH
