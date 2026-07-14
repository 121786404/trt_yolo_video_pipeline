//
// Created by lijin on 2023/12/18.
//

#ifndef VIDEOPIPELINE_PROCESSNODE_H
#define VIDEOPIPELINE_PROCESSNODE_H

#include "graph/data/BaseData.h"
#include "graph/runtime/ThreadSaveQueue.h"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace video_pipeline::graph {

using DataHookerFunc = std::function<BaseData::ptr(BaseData::ptr)>;
using BatchDataHookerFunc = std::function<BatchData::ptr(BatchData::ptr &)>;
using CallBackFunction = std::function<int(std::string, int, std::string)>;

namespace detail {

inline int defaultEventCallback(const std::string &tag, int code, const std::string &message) {
#ifndef Debug
    std::cout << "[" << tag << "] code: " << code << " msg: " << message << std::endl;
#else
    (void)tag;
    (void)code;
    (void)message;
#endif
    return 0;
}

}  // namespace detail

enum StatusCode {
    OK = 0,  // 正常

    // 节点状态
    NodeBufferOver,  // 节点缓冲溢出
    NodeTimeout,     // 节点处理超时
    NodeError,       // 节点处理错误
    NodeExit,        // 节点退出
    NodeStop,        // 节点停止

    // FFmpeg 状态
    FFMpegReadError,   // FFmpeg 读取错误
    FFMpegWriteError,  // FFmpeg 写入错误
    FFmpegDecodeError, // FFmpeg 解码错误
    FFmpegEncodeError, // FFmpeg 编码错误

    // 管道状态
    PipeLineError,  // 管道错误
};

enum NODE_TYPE {
    SRC_NODE,  // 输入节点
    MID_NODE,  // 中间节点
    DES_NODE,  // 输出节点
};

class Node {
public:
    typedef std::shared_ptr<Node> ptr;
    typedef ThreadSaveQueue::ptr  QUEUE;
    // 工作流之外的额外输入回调
    typedef std::function<void(video_pipeline::graph::BaseData::ptr)> ExtraInputCallBack;

    Node() = delete;

    explicit Node(std::string name, NODE_TYPE type);

    virtual ~Node();

    /**
     * @brief 初始化节点
     */
    virtual bool Init();

    /**
     * @brief 启动工作线程
     */
    void Start();

    /**
     * @brief 停止线程
     */
    void Stop();

    /**
     * @brief 请求工作线程停止，但不等待线程退出，对应 gst_task_stop()
     */
    void StopTask();

    /**
     * @brief 等待已请求停止的工作线程退出，对应 gst_task_join()
     */
    void JoinTask();

    std::string getName();

    NODE_TYPE getType();

    bool is_running() const { return m_run; }

    void setName(const std::string &name);

    virtual void add_input(const std::string &tag, QUEUE queue);

    /**
     * @brief
     * 给当前节点添加输入缓冲队列，所有的输入缓冲都共享该同一个条件变量，因此N个输入节点的任意数据输入都会唤醒当前堵塞的worker线程
     * @param tag
     * @param queue
     */
    virtual void add_output(const std::string &tag, QUEUE queue);

    virtual void del_input(const std::string &tag);

    virtual void del_output(const std::string &tag);

    /**
     * @brief 向节点的输入队列中添加数据，主要是用来输入控制和配置信息
     * @param data
     */
    void add_data(const video_pipeline::graph::BaseData::ptr &data);

    bool add_data_back(const video_pipeline::graph::BaseData::ptr &data);

    void add_datas(const std::vector<video_pipeline::graph::BaseData::ptr> &datas);

    void set_get_data_max_num(int num);

    // 攒批：get_input_datas 会等到攒够 target 帧或超过 timeout_us(微秒) 再返回，用于把
    // 静态 batch 填满(否则贪心取批只攒到 到达速率×处理耗时 那么多)。target<=0 关闭(默认，
    // 行为不变：来多少取多少)。仅在持续高载荷的吞吐场景开启，会引入至多 timeout_us 的延迟。
    void set_batch_accumulate(int target, int timeout_us);

    void set_data_handler_hooker(DataHookerFunc data_hooker) {
        data_handler_hooker = std::move(data_hooker);
    }

    void set_batch_data_handler_hooker(BatchDataHookerFunc batch_data_hooker) {
        batch_data_handler_hooker = std::move(batch_data_hooker);
    }

    void set_error_cb(CallBackFunction event_cb) {
        error_cb = std::move(event_cb);
    }

    void set_timeout_cb(CallBackFunction event_cb) {
        timeout_cb = std::move(event_cb);
    }

    void set_buffer_over_cb(CallBackFunction event_cb) {
        buffer_over_cb = std::move(event_cb);
    }

    void set_exit_cb(CallBackFunction event_cb) {
        exit_cb = std::move(event_cb);
    }

    void set_after_start_cb(CallBackFunction event_cb) {
        after_start_cb = std::move(event_cb);
    }

    void set_before_start_cb(CallBackFunction event_cb) {
        before_start_cb = std::move(event_cb);
    }

    void set_extra_input_callback(ExtraInputCallBack callback);

    void add_extra_data(const video_pipeline::graph::BaseData::ptr &data);

protected:
    virtual void worker();

    /**
     * @brief 从输入队列中获取数据，如果队列为空则阻塞等待
     * @param datas
     */
    virtual video_pipeline::graph::BatchData::ptr get_input_datas();

    virtual void send_output_data(const video_pipeline::graph::BaseData::ptr &data);

    void send_output_datas(const video_pipeline::graph::BatchData::ptr &datas);

    /**
     * @brief 处理数据业务接口
     * @param data 所有数据的继承基类
     * @return
     */
    virtual video_pipeline::graph::BaseData::ptr handle_data(video_pipeline::graph::BaseData::ptr data);

    // 事件和帧共用同一条 FIFO 队列，默认原样向后传递。对应 GStreamer element
    // 的 sink_event vfunc；输出节点在 EOS 到达时完成 encoder/muxer 收尾。
    virtual video_pipeline::graph::BaseData::ptr sink_event(video_pipeline::graph::BaseData::ptr event);

    // 可替换单帧或批处理的默认处理函数。
    DataHookerFunc      data_handler_hooker       = nullptr;
    BatchDataHookerFunc batch_data_handler_hooker = nullptr;

    // 节点生命周期和错误事件回调。
    CallBackFunction    error_cb                  = detail::defaultEventCallback;
    CallBackFunction    timeout_cb                = detail::defaultEventCallback;
    CallBackFunction    buffer_over_cb            = detail::defaultEventCallback;
    CallBackFunction    before_start_cb           = detail::defaultEventCallback;
    CallBackFunction    after_start_cb            = detail::defaultEventCallback;
    CallBackFunction    exit_cb                   = detail::defaultEventCallback;

    ExtraInputCallBack m_extra_input_callback = nullptr;

    std::string                              m_name;
    std::thread                              m_worker;
    NODE_TYPE                                m_type;
    std::atomic<bool>                        m_run{false};
    int                                      m_get_data_max_num     = 1;
    int                                      m_accumulate_target    = 0;  // >0 启用攒批
    int                                      m_accumulate_timeout_us = 0;
    std::mutex                               m_base_mutex;
    std::mutex                               m_lifecycle_mutex;
    std::shared_ptr<std::condition_variable> m_base_cond =
        std::make_shared<std::condition_variable>();

    std::map<std::string, QUEUE> m_input_buffers;
    std::map<std::string, QUEUE> m_output_buffers;

private:
    void stop_task_unlocked();
    void join_task_unlocked();
};

/**
 * @brief 将两个节点连接起来
 * @param front  前一个节点
 * @param back   后一个节点
 * @param max_cache  缓冲队列最大缓存帧数，默认 4
 * @param strategy   缓冲队列满时的策略，默认阻塞等待
 */
static inline void LinkNode(const video_pipeline::graph::Node::ptr   &front,
                            const video_pipeline::graph::Node::ptr   &back,
                            int                max_cache = 4,
                            BufferOverStrategy strategy  = BufferOverStrategy::BLOCK) {
    auto queue = std::make_shared<ThreadSaveQueue>();
    queue->set_max_size(max_cache);
    queue->set_buffer_strategy(strategy);
    back->add_input(front->getName(), queue);
    front->add_output(back->getName(), queue);
}

static inline void UnLinkNode(const video_pipeline::graph::Node::ptr &front, const video_pipeline::graph::Node::ptr &back) {
    front->del_output(back->getName());
    back->del_input(front->getName());
}

}  // namespace video_pipeline::graph

#endif  // VIDEOPIPELINE_PROCESSNODE_H
