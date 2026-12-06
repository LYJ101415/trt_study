#include "config.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace {

std::string trim(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

bool parse_bool(const std::string& v) {
    std::string s = lower(trim(v));
    return s == "1" || s == "true" || s == "yes" || s == "on";
}

// 逗号分隔的多源列表，每项 trim 后丢弃空项。
std::vector<std::string> split_csv(const std::string& v) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : v) {
        if (c == ',') {
            std::string t = trim(cur);
            if (!t.empty()) out.push_back(t);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    std::string t = trim(cur);
    if (!t.empty()) out.push_back(t);
    return out;
}

}  // namespace

std::map<std::string, std::string> load_config_file(const std::string& path) {
    std::map<std::string, std::string> kv;
    std::ifstream f(path);
    if (!f) return kv;

    std::string line;
    while (std::getline(f, line)) {
        std::string t = trim(line);
        if (t.empty() || t[0] == '#' || t[0] == ';') continue;
        if (t[0] == '[') continue;

        size_t pos = t.find_first_of("=:");
        if (pos == std::string::npos) continue;
        std::string key = lower(trim(t.substr(0, pos)));
        std::string val = trim(t.substr(pos + 1));
        if (!key.empty()) kv[key] = val;
    }
    return kv;
}

void apply_kv(PipelineOptions& o, const std::string& key, const std::string& value) {
    if (key == "engine_path") o.engine_path = value;
    else if (key == "images_dir") o.images_dir = value;
    else if (key == "output_dir") o.output_dir = value;
    else if (key == "conf") o.conf = (float)std::atof(value.c_str());
    else if (key == "iou") o.iou = (float)std::atof(value.c_str());
    else if (key == "tile_size") o.tile_size = std::atoi(value.c_str());
    else if (key == "tile_overlap") o.tile_overlap = std::atoi(value.c_str());
    else if (key == "batch_size") o.batch_size = std::atoi(value.c_str());
    else if (key == "draw_thickness") o.draw_thickness = std::atoi(value.c_str());
    else if (key == "print_dets") o.print_dets = parse_bool(value);
    else if (key == "use_cuda_graph") o.use_cuda_graph = parse_bool(value);
    else if (key == "ring_size") o.ring_size = std::atoi(value.c_str());
    else if (key == "max_tiles") o.max_tiles = std::atoi(value.c_str());
    else if (key == "max_image_side") o.max_image_side = std::atoi(value.c_str());
    else if (key == "max_jpeg_bytes") o.max_jpeg_bytes = std::atoi(value.c_str());
    else if (key == "encoder_quality") o.encoder_quality = std::atoi(value.c_str());
    else if (key == "max_final_dets") o.max_final_dets = std::atoi(value.c_str());
    else if (key == "video_source") o.video_source = value;
    else if (key == "sources") o.sources = split_csv(value);
    else if (key == "decode_threads") o.decode_threads = std::atoi(value.c_str());
    else if (key == "max_save_frames") o.max_save_frames = std::atoi(value.c_str());
    else if (key == "monitor_interval_sec") o.monitor_interval_sec = std::atoi(value.c_str()); //P99
    else if (key == "dump_latency_csv") o.dump_latency_csv = std::atoi(value.c_str()); //P99定位长尾帧开关
}

bool apply_cli(PipelineOptions& opt, int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[error] 缺少 %s 的值\n", name);
                return "";
            }
            return argv[++i];
        };
        const char* a = argv[i];
        // 归一化：--xxx_yyy 自动转成 --xxx-yyy，兼容"下划线"写法。
        // 这样 --video-source 和 --video_source 都认，用户不用背"命令行短横线/配置下划线"的映射。
        std::string anorm;
        if (a[0] == '-' && a[1] == '-') {
            anorm = a;
            for (char& c : anorm) if (c == '_') c = '-';
            a = anorm.c_str();
        }
        if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) return false;
        else if (!std::strcmp(a, "--config")) {
            if (i + 1 < argc) ++i;
        } else if (!std::strcmp(a, "--engine")) {
            const char* v = next("--engine"); if (*v) apply_kv(opt, "engine_path", v);
        } else if (!std::strcmp(a, "--images")) {
            const char* v = next("--images"); if (*v) apply_kv(opt, "images_dir", v);
        } else if (!std::strcmp(a, "--output")) {
            const char* v = next("--output"); if (*v) apply_kv(opt, "output_dir", v);
        } else if (!std::strcmp(a, "--conf")) {
            const char* v = next("--conf"); if (*v) apply_kv(opt, "conf", v);
        } else if (!std::strcmp(a, "--iou")) {
            const char* v = next("--iou"); if (*v) apply_kv(opt, "iou", v);
        } else if (!std::strcmp(a, "--tile-size")) {
            const char* v = next("--tile-size"); if (*v) apply_kv(opt, "tile_size", v);
        } else if (!std::strcmp(a, "--tile-overlap")) {
            const char* v = next("--tile-overlap"); if (*v) apply_kv(opt, "tile_overlap", v);
        } else if (!std::strcmp(a, "--batch-size")) {
            const char* v = next("--batch-size"); if (*v) apply_kv(opt, "batch_size", v);
        } else if (!std::strcmp(a, "--ring-size")) {
            const char* v = next("--ring-size"); if (*v) apply_kv(opt, "ring_size", v);
        } else if (!std::strcmp(a, "--max-tiles")) {
            const char* v = next("--max-tiles"); if (*v) apply_kv(opt, "max_tiles", v);
        } else if (!std::strcmp(a, "--max-image-side")) {
            const char* v = next("--max-image-side"); if (*v) apply_kv(opt, "max_image_side", v);
        } else if (!std::strcmp(a, "--max-jpeg-bytes")) {
            const char* v = next("--max-jpeg-bytes"); if (*v) apply_kv(opt, "max_jpeg_bytes", v);
        } else if (!std::strcmp(a, "--encoder-quality")) {
            const char* v = next("--encoder-quality"); if (*v) apply_kv(opt, "encoder_quality", v);
        } else if (!std::strcmp(a, "--max-final-dets")) {
            const char* v = next("--max-final-dets"); if (*v) apply_kv(opt, "max_final_dets", v);
        } else if (!std::strcmp(a, "--thickness")) {
            const char* v = next("--thickness"); if (*v) apply_kv(opt, "draw_thickness", v);
        } else if (!std::strcmp(a, "--print-dets")) {
            apply_kv(opt, "print_dets", "true");
        } else if (!std::strcmp(a, "--no-cuda-graph")) {
            apply_kv(opt, "use_cuda_graph", "false");
        } else if (!std::strcmp(a, "--video-source")) {
            const char* v = next("--video-source"); if (*v) apply_kv(opt, "video_source", v);
        } else if (!std::strcmp(a, "--sources")) {
            const char* v = next("--sources"); if (*v) apply_kv(opt, "sources", v);
        } else if (!std::strcmp(a, "--decode-threads")) {
            const char* v = next("--decode-threads"); if (*v) apply_kv(opt, "decode_threads", v);
        } else if (!std::strcmp(a, "--max-save-frames")) {
            const char* v = next("--max-save-frames"); if (*v) apply_kv(opt, "max_save_frames", v);
        } else {
            std::fprintf(stderr, "[error] 未知参数: %s\n", a);
            return false;
        }
    }
    return true;
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "用法: %s [--config <file>] [选项]\n"
        "  --config <file>          配置文件 (INI 格式，命令行可覆盖)\n"
        "  --engine <path>          TensorRT engine 路径\n"
        "  --images <dir>           输入大图目录\n"
        "  --output <dir>           结果输出目录\n"
        "  --conf <float>           置信度阈值 (默认 0.25)\n"
        "  --iou <float>            NMS IoU 阈值 (默认 0.65)\n"
        "  --tile-size <n>          子图边长 (默认 640，与模型输入一致)\n"
        "  --tile-overlap <n>       切片重叠像素 (默认 160，stride=480)\n"
        "  --batch-size <n>         每批切片数 (默认 16，≤ engine profile max)\n"
        "  --ring-size <n>          显存池 in-flight 槽位数 (默认 3)\n"
        "  --max-tiles <n>          单图最大 tile 数 (默认 16)\n"
        "  --max-image-side <n>     预分配解码/编码最大边长 (默认 2048)\n"
        "  --max-jpeg-bytes <n>    单张 JPEG 压缩数据上限 (默认 16MB)\n"
        "  --encoder-quality <n>    nvJPEG 编码质量 (默认 90)\n"
        "  --max-final-dets <n>     全局 NMS 后最多框数 (默认 1000)\n"
        "  --thickness <n>          画框线宽 (默认 2)\n"
        "  --print-dets             逐图打印检测框\n"
        "  --video-source <url>     视频源 (rtsp/rtmp/http/本地文件)\n"
        "  --decode-threads <n>     FFmpeg 软解码内部并行线程数 (默认 4, 0=自动)\n"
        "  --max-save-frames <n>    最多落盘结果图帧数 (默认 50)\n",
        argv0);
}
