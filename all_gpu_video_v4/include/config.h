#pragma once
// config.h — 大图切片推理配置。
//
// 参数优先级：命令行 > 配置文件 > 代码默认值。

#include <map>
#include <string>
#include <vector>

// 一路源的配置：url 为本地文件或 rtsp://（FFmpeg 统一处理，RTSP 无缝接入）。
struct SourceConfig {
    int id = 0;                 // 源编号（日志/输出目录用）
    std::string url;            // 文件路径或 rtsp:// 等
    std::string output_dir;     // 该路的输出目录（由 Supervisor 派生）
};

struct PipelineOptions {
    // —— 模型 / 数据路径 ——
    std::string engine_path =
        "/root/self_project/models/dynamic/yolov8_dyn_int8.engine";
    std::string images_dir =
        "/root/autodl-tmp/yolo_PCBData_withoutgroup/images/test_scaled";
    std::string output_dir = "./images_results_large";

    // —— 推理阈值 ——
    float conf = 0.25f;
    float iou  = 0.65f;

    // —— 切片 / 批 ——
    int tile_size    = 640;   // 子图边长（与模型输入一致，不做缩放）
    int tile_overlap = 160;   // 相邻切片重叠像素；stride = tile_size - overlap
    int batch_size   = 16;    // 每批切片数（≤ engine profile max）
    int draw_thickness = 2;
    bool print_dets = false;  // 全 GPU 链路下仅保留配置位，不做 D2H 打印
    bool use_cuda_graph = true;  // 是否用 CUDA Graph 捕获 TRT 批推理（降低 CPU 下发开销）

    // —— 多级 Pipeline / 显存池 ——
    int ring_size       = 3;     // in-flight 原图槽位数（显存池）
    int max_tiles       = 16;    // 单图最大 tile 数（1920 图 = 16）
    int max_image_side  = 2048;  // 预分配解码/编码缓冲的最大边长
    int max_jpeg_bytes  = 16 * 1024 * 1024;  // 单张 JPEG 压缩数据锁页缓冲上限
    int encoder_quality = 90;    // nvJPEG 编码质量
    int max_final_dets  = 1000;  // 全局 NMS 后最多画/编码的框数

    // —— 视频采集（多源）——
    // 多路源列表（逗号分隔）。video_source 保留为单源兼容：sources 为空时回退用它。
    std::vector<std::string> sources;
    std::string video_source = "";      // 单源兼容：rtsp:// rtmp:// http(s):// 或本地文件
    int decode_threads = 4;             // 每路 FFmpeg H.264 软解码内部并行线程数（0=自动）
    int max_save_frames = 50;           // 每路最多落盘多少帧结果图（约 3 秒视频）
    int monitor_interval_sec = 0;       // 运行中周期性打印吞吐/P99 的间隔秒数（0=关闭）
    int  dump_latency_csv = 0;      // 是否逐帧落盘延迟 CSV（1=分析用，0=生产关，省内存）
};

std::map<std::string, std::string> load_config_file(const std::string& path);
void apply_kv(PipelineOptions& opt, const std::string& key, const std::string& value);
bool apply_cli(PipelineOptions& opt, int argc, char** argv);
void print_usage(const char* argv0);
