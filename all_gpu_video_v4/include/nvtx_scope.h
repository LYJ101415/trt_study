#pragma once
// nvtx_scope.h — NVTX 打点的 RAII 封装。
//
// =====================================================================
// 【生产部署标记 ①】NVTX 打点【不必去除】，可保留生产：
//   · NVTX 3 header-only，无 profiler 附着时 push/pop 是 ~纳秒级 no-op；
//   · 保留的价值：生产出问题时，能直接挂 Nsight 抓 profile，不用重新编译。
//   若追求极致干净的 release 构建，可整体用宏 gating：
//       #ifdef ENABLE_NVTX  → 真实打点
//       #else              → NvtxScopedRange 变成空类（构造/析构空转）
//       #endif
// =====================================================================
//
// 用途：给 CPU 代码段打"命名区间"，让 Nsight Systems（--trace=nvtx）能测量该段的精确耗时。
//       尤其用于"不产生任何 CUDA 活动"的纯 CPU 段（如 FFmpeg 软解码），这些段用 --trace=cuda 采不到，
//       只有靠 NVTX 标记才能在时间线上现形。
//
// 用法：
//   { NvtxScopedRange r("capture:decode", 0xFF00AA00); ... }   // 作用域结束自动 pop
//
// 说明：
//   - 这里用 NVTX 3 的 header-only 头（nvtx3/nvToolsExt.h），无需链接任何库；
//     （旧版 nvToolsExt.h + -lnvToolsExt 是 NVTX 2，已标记弃用，CUDA 12.9 会移除）
//   - 不 profiling 时开销接近零，可常驻代码，不影响线上性能。

#include <cstdint>
#include <nvtx3/nvToolsExt.h>

// RAII 作用域标记：构造时 push，析构时自动 pop（异常 / 提前 return 也不会漏 pop）。
class NvtxScopedRange {
public:
    // name: 标记名（会显示在 Nsight 时间线和 nvtx_sum 报表里）
    // argb: 0xAARRGGBB 颜色，0 表示用默认色
    explicit NvtxScopedRange(const char* name, uint32_t argb = 0) {
        nvtxEventAttributes_t a = {};
        a.version = NVTX_VERSION;
        a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
        a.messageType = NVTX_MESSAGE_TYPE_ASCII;
        a.message.ascii = name;
        if (argb != 0) {
            a.colorType = NVTX_COLOR_ARGB;
            a.color = argb;
        }
        nvtxRangePushEx(&a);
    }

    ~NvtxScopedRange() { nvtxRangePop(); }

    NvtxScopedRange(const NvtxScopedRange&) = delete;
    NvtxScopedRange& operator=(const NvtxScopedRange&) = delete;
};

// 本项目各阶段统一的颜色约定（ARGB），时间线上按颜色一眼区分阶段。
namespace nvtx_color {
constexpr uint32_t kCapture = 0xFF00AA00;  // 采集/解码    绿
constexpr uint32_t kStage1  = 0xFF0055FF;  // Stage1 预处理 蓝
constexpr uint32_t kStage3  = 0xFFFF0000;  // Stage3 推理   红
constexpr uint32_t kStage4  = 0xFFFF8800;  // Stage4 后处理 橙
constexpr uint32_t kStage5  = 0xFFAA00FF;  // Stage5 编码   紫
}
