#pragma once
// tensorrt_e2e.h — TensorRT engine 共享加载 + 每路独立 execution context。
//
// 多源部署的关键约束：
//   · ICudaEngine 可以多线程共享 → 全局只加载一次（TrtEngine）；
//   · IExecutionContext 不是线程安全的 → 每个 pipeline 各建一份（TensorRTE2E）。
//
// 本模块只负责 I/O 绑定 + enqueueV3，不假设具体的预处理/后处理。

#include <memory>
#include <string>

#include <NvInfer.h>
#include <cuda_runtime.h>

// 共享的 engine：加载一次，多路复用。只读元数据 + 创建 context，本身不做推理。
class TrtEngine {
public:
    explicit TrtEngine(const std::string& engine_path);
    ~TrtEngine();

    bool ok() const { return engine_ != nullptr; }
    nvinfer1::ICudaEngine* engine() const { return engine_; }

    const std::string& input_name()  const { return input_name_; }
    const std::string& output_name() const { return output_name_; }
    nvinfer1::Dims input_dims() const { return input_dims_; }
    bool dim_dynamic() const { return dim_dynamic_; }
    bool fixed_batch() const { return fixed_batch_; }
    int  min_batch()   const { return min_batch_; }
    int  max_batch()   const { return max_batch_; }
    bool has_iou_score() const { return has_iou_score_; }

    // 为一路 pipeline 创建一个 execution context（kUSER_MANAGED，调用方负责 delete）。
    nvinfer1::IExecutionContext* create_context() const;

private:
    nvinfer1::IRuntime* runtime_ = nullptr;
    nvinfer1::ICudaEngine* engine_ = nullptr;
    std::string input_name_, output_name_;
    nvinfer1::Dims input_dims_{};
    bool dim_dynamic_ = false;
    bool fixed_batch_ = true;
    int  min_batch_ = 1, max_batch_ = 1;
    bool has_iou_score_ = false;
};

// 每路 pipeline 一个的推理上下文：execution context + scratch 显存 + iou/score + 自己的流。
class TensorRTE2E {
public:
    TensorRTE2E(std::shared_ptr<TrtEngine> engine, float conf, float iou, int max_dets = 300);
    ~TensorRTE2E();

    bool ok() const { return ctx_ != nullptr; }
    void set_stream(cudaStream_t stream) { stream_ = stream; }
    int max_dets() const { return max_dets_; }

    // 单图 / 批推理（d_img 为 n 张连续显存，d_out 为 n 份输出）。
    bool infer(const void* d_img, float* d_out);
    bool infer_batch(const void* d_img, float* d_out, int n);

    bool dynamic_batch() const { return engine_ ? engine_->dim_dynamic() && !engine_->fixed_batch() : false; }
    bool fixed_batch()   const { return engine_ ? engine_->fixed_batch() : true; }
    int  min_batch()     const { return engine_ ? engine_->min_batch() : 1; }
    int  max_batch()     const { return engine_ ? engine_->max_batch() : 1; }
    const std::string& input_name()  const { return engine_->input_name(); }
    const std::string& output_name() const { return engine_->output_name(); }

private:
    std::shared_ptr<TrtEngine> engine_;   // 共享，不拥有
    int max_dets_;
    cudaStream_t stream_ = nullptr;
    nvinfer1::IExecutionContext* ctx_ = nullptr;
    float *d_iou_ = nullptr, *d_score_ = nullptr;
    void* scratch_ = nullptr;              // TRT scratch 显存（每 context 一份，并发执行需独立）
};
