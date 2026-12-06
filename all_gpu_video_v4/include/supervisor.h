#pragma once
// supervisor.h — 多源主管：加载共享 engine，管理 N 路 pipeline 生命周期，汇总吞吐/P99。
//
// 职责边界（工业部署）：
//   · 只做"加载共享资源 + 启动/等待各路 + 统计"，不参与任何一路的数据路径（不做瓶颈）；
//   · 每路 Pipeline 独立，一路失败（打开失败/流结束）不影响其它路；
//   · RTSP 无缝接入：url 是文件就是文件，是 rtsp:// 就是流（VideoCapture 统一 FFmpeg 处理）。

#include <memory>
#include <vector>

#include "config.h"
#include "tensorrt_e2e.h"

class Pipeline;

class Supervisor {
public:
    explicit Supervisor(const PipelineOptions& opt);
    ~Supervisor();

    // 启动所有源，等全部结束，打印每路 + 聚合吞吐/P99。返回总推理帧数（<0 表示启动失败）。
    int run();

private:
    PipelineOptions opt_;
    std::shared_ptr<TrtEngine> engine_;   // 全局共享 engine（加载一次）
    std::vector<SourceConfig> sources_;   // 解析出的源列表
};
