// main.cpp — 超大分辨率图像 GPU 切片推理入口。
//
// 参数优先级：命令行 > 配置文件(--config) > 代码默认值。
// 链路：nvJPEG 解码为显存 RGB → 640×640 带重叠切片 → 连续 batch →
//       raw YOLOv8 engine → 按 tile 偏移取输出 + NMS → 原图坐标去重 →
//       画框 → RGB JPEG。
#include <cstring>
#include <string>

#include "config.h"
#include "supervisor.h"


int main(int argc, char** argv) {
    PipelineOptions opt;   // 代码内默认值

    // ① 先扫出 --config，加载配置文件（覆盖默认值）
    std::string config_path;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--config") && i + 1 < argc) {
            config_path = argv[i + 1];
            break;
        }
    }
    if (!config_path.empty()) {
        auto kv = load_config_file(config_path);
        if (kv.empty()) {
            std::fprintf(stderr, "[warn] 配置文件不存在或为空: %s\n", config_path.c_str());
        } else {
            for (const auto& [k, v] : kv) apply_kv(opt, k, v);
            std::fprintf(stdout, "[info] 已加载配置: %s (%zu 项)\n", config_path.c_str(), kv.size());
        }
    }

    // ② 命令行覆盖（优先级最高）
    if (!apply_cli(opt, argc, argv)) {
        print_usage(argv[0]);
        return 1;
    }

    // 多源主管：加载共享 engine，管理 N 路 pipeline，汇总吞吐/P99。
    Supervisor supervisor(opt);
    int n = supervisor.run();
    return n < 0 ? 1 : 0;
}
