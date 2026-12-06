#include "tensorrt_e2e.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "common.h"

namespace {
class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::fprintf(stderr, "[TRT] %s\n", msg);
    }
};
TrtLogger g_trt_logger;
}  // namespace

// ---------------------------------------------------------------------------
// TrtEngine：加载 engine 文件 + 读取 I/O 元数据（共享，只做一次）
// ---------------------------------------------------------------------------
TrtEngine::TrtEngine(const std::string& engine_path) {
    std::ifstream f(engine_path, std::ios::binary);
    if (!f) { LOGE("无法打开 engine: %s", engine_path.c_str()); return; }
    std::vector<char> data((std::istreambuf_iterator<char>(f)),
                           std::istreambuf_iterator<char>());

    runtime_ = nvinfer1::createInferRuntime(g_trt_logger);
    if (!runtime_) { LOGE("createInferRuntime 失败"); return; }
    engine_ = runtime_->deserializeCudaEngine(data.data(), data.size());
    if (!engine_) { LOGE("deserializeCudaEngine 失败"); return; }

    // 从 engine 动态读取 I/O 名称和形状（只读元数据，与 context 无关）
    LOGI("TensorRT engine I/O (%d tensors):", engine_->getNbIOTensors());
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        auto mode = engine_->getTensorIOMode(name);
        auto dims = engine_->getTensorShape(name);
        LOGI("  [%s] %s dims=[%d,%d,%d,%d]",
             mode == nvinfer1::TensorIOMode::kINPUT ? "IN " : "OUT", name,
             dims.nbDims > 0 ? (int)dims.d[0] : 0,
             dims.nbDims > 1 ? (int)dims.d[1] : 0,
             dims.nbDims > 2 ? (int)dims.d[2] : 0,
             dims.nbDims > 3 ? (int)dims.d[3] : 0);

        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            if (input_name_.empty() && dims.nbDims == 4) { input_name_ = name; input_dims_ = dims; }
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            if (output_name_.empty()) output_name_ = name;
        }
    }
    if (input_name_.empty() || output_name_.empty()) {
        LOGE("找不到 4D 输入或输出张量（input='%s' output='%s'）",
             input_name_.c_str(), output_name_.c_str());
        return;
    }

    // 识别批形态：输入首维 -1 = 动态批。
    dim_dynamic_ = (input_dims_.d[0] == -1);
    if (dim_dynamic_) {
        auto mn = engine_->getProfileShape(input_name_.c_str(), 0, nvinfer1::OptProfileSelector::kMIN);
        auto mx = engine_->getProfileShape(input_name_.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
        min_batch_ = (mn.nbDims >= 1 && mn.d[0] > 0) ? (int)mn.d[0] : 1;
        max_batch_ = (mx.nbDims >= 1 && mx.d[0] > 0) ? (int)mx.d[0] : 1;
        if (min_batch_ > max_batch_) min_batch_ = max_batch_;
        fixed_batch_ = (min_batch_ == max_batch_);
    } else {
        min_batch_ = max_batch_ = input_dims_.d[0] > 0 ? (int)input_dims_.d[0] : 1;
        fixed_batch_ = true;
    }
    LOGI("engine input='%s' output='%s' batch: %s (min=%d max=%d)",
         input_name_.c_str(), output_name_.c_str(),
         !fixed_batch_ ? "dynamic" : (max_batch_ == 1 ? "static B=1" : "fixed multi-batch"),
         min_batch_, max_batch_);

    // 是否有旧 e2e engine 的 iou/score 标量输入
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* n = engine_->getIOTensorName(i);
        if (std::strcmp(n, "iou_thresh") == 0 || std::strcmp(n, "score_thresh") == 0) {
            has_iou_score_ = true;
        }
    }
}

TrtEngine::~TrtEngine() {
    if (engine_) delete engine_;
    if (runtime_) delete runtime_;
}

nvinfer1::IExecutionContext* TrtEngine::create_context() const {
    if (!engine_) return nullptr;
    // kUSER_MANAGED：scratch 显存由用户预分配（setDeviceMemoryV2），enqueueV3 不再动态分配。
    return engine_->createExecutionContext(
        nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED);
}

// ---------------------------------------------------------------------------
// TensorRTE2E：每路 pipeline 一个 context + scratch + iou/score + stream
// ---------------------------------------------------------------------------
TensorRTE2E::TensorRTE2E(std::shared_ptr<TrtEngine> engine, float conf, float iou, int max_dets)
    : engine_(std::move(engine)), max_dets_(max_dets) {
    if (!engine_ || !engine_->ok()) { LOGE("共享 engine 无效"); return; }

    ctx_ = engine_->create_context();
    if (!ctx_) { LOGE("createExecutionContext 失败"); return; }

    // 预分配 scratch：按最大批取所需尺寸，setDeviceMemoryV2 后 enqueueV3 不再动态分配。
    if (engine_->dim_dynamic()) {
        nvinfer1::Dims maxd = engine_->input_dims();
        maxd.d[0] = engine_->max_batch();
        ctx_->setInputShape(engine_->input_name().c_str(), maxd);
    }
    int64_t mem_size = engine_->engine()->getDeviceMemorySizeV2();
    if (mem_size > 0) {
        CUDA_CHECK(cudaMalloc(&scratch_, (size_t)mem_size));
        ctx_->setDeviceMemoryV2(scratch_, mem_size);
        LOGI("TRT scratch 显存已预分配: %.2f MB (batch=%d)", (double)mem_size / 1e6, engine_->max_batch());
    }

    // 旧 e2e engine 的 iou/score 标量输入绑定
    if (engine_->has_iou_score()) {
        CUDA_CHECK(cudaMalloc(&d_iou_, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_score_, sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_iou_, &iou, sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_score_, &conf, sizeof(float), cudaMemcpyHostToDevice));
        if (!ctx_->setTensorAddress("iou_thresh", d_iou_) ||
            !ctx_->setTensorAddress("score_thresh", d_score_)) {
            LOGE("setTensorAddress(iou/score) 失败");
            return;
        }
    } else {
        LOGI("engine 无 iou_thresh/score_thresh 输入（后处理在 GPU 上完成）");
    }
}

TensorRTE2E::~TensorRTE2E() {
    if (d_iou_) cudaFree(d_iou_);
    if (d_score_) cudaFree(d_score_);
    if (scratch_) cudaFree(scratch_);
    if (ctx_) delete ctx_;
}

bool TensorRTE2E::infer(const void* d_img, float* d_out) {
    if (!ctx_ || !engine_) return false;
    if (engine_->dim_dynamic()) {
        nvinfer1::Dims one = engine_->input_dims();
        one.d[0] = 1;
        if (!ctx_->setInputShape(engine_->input_name().c_str(), one)) {
            LOGE("setInputShape(1) 失败"); return false;
        }
    }
    if (!ctx_->setTensorAddress(engine_->input_name().c_str(), const_cast<void*>(d_img))) {
        LOGE("setTensorAddress(%s) 失败", engine_->input_name().c_str()); return false;
    }
    if (!ctx_->setTensorAddress(engine_->output_name().c_str(), (void*)d_out)) {
        LOGE("setTensorAddress(%s) 失败", engine_->output_name().c_str()); return false;
    }
    return ctx_->enqueueV3(stream_);
}

bool TensorRTE2E::infer_batch(const void* d_img, float* d_out, int n) {
    if (!ctx_ || !engine_) return false;
    if (engine_->fixed_batch()) {
        if (n != engine_->max_batch()) {
            LOGE("固定批 engine 需要 n=%d，实际 n=%d", engine_->max_batch(), n); return false;
        }
    } else if (n < engine_->min_batch() || n > engine_->max_batch()) {
        LOGE("批大小 %d 超出 profile 范围 [%d,%d]", n, engine_->min_batch(), engine_->max_batch());
        return false;
    }
    if (engine_->dim_dynamic()) {
        nvinfer1::Dims dims = engine_->input_dims();
        dims.d[0] = n;
        if (!ctx_->setInputShape(engine_->input_name().c_str(), dims)) {
            LOGE("setInputShape(%d) 失败", n); return false;
        }
    }
    if (!ctx_->setTensorAddress(engine_->input_name().c_str(), const_cast<void*>(d_img))) {
        LOGE("setTensorAddress(%s) 失败", engine_->input_name().c_str()); return false;
    }
    if (!ctx_->setTensorAddress(engine_->output_name().c_str(), (void*)d_out)) {
        LOGE("setTensorAddress(%s) 失败", engine_->output_name().c_str()); return false;
    }
    return ctx_->enqueueV3(stream_);
}
