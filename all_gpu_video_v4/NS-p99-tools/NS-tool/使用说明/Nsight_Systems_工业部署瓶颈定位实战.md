# Nsight Systems 工业部署前瓶颈定位实战（CPU + GPU 双端）

> 适用项目：`all_gpu_video_v2`（视频流 5 级流水线：CPU FFmpeg 软解码 → NPP YUV→RGB → TRT INT8 推理 → NMS → nvJPEG 编码）
> 目标：回答工业部署前最重要的一句话——**"这程序的瓶颈到底在 CPU 还是 GPU？具体卡在哪一段？"**

---

## 0. 方法论：先整机定位，再单侧深挖（最重要）

工业部署前分析最容易犯的错，是**只盯着 GPU**。GPU 利用率低不等于没事干，往往是 CPU 在拖后腿。

正确姿势是三步：

```
① 整机定位：同时采 CPU + GPU，先回答"瓶颈在 CPU 还是 GPU"
        ↓
② 单侧深挖：在瓶颈那一侧，用 NVTX 标记 + 采样，定位到"具体哪一段/哪个函数"
        ↓
③ 针对性优化：只优化真正的瓶颈，其它一概不动
```

以本项目为例：如果只采 GPU，你会看到"GPU 忙 55%、TRT 占 73%"，很容易**误判成 GPU/推理是瓶颈**，然后去调 batch、优化 kernel——全白费。实际上真正瓶颈是**单线程 CPU 的 H.264 软解码**（证据：GPU 每帧只要 4.2ms，端到端却要 7ms）。这个结论只有把 CPU 侧也采了才能一眼看到。

**所以：Nsight Systems 必须 CPU + GPU 一起采，缺一侧就会误诊。**

---

## 1. 代码打标记（NVTX）——让"看不见的 CPU 时间"现形

### 1.1 为什么必须打标记

CPU 上的 FFmpeg 解码有个致命特点：**它不产生任何 CUDA 活动**。所以：

- `--trace=cuda` 采不到它（没 kernel、没 memcpy）；
- `--trace=osrt` 只能看到采集线程"在运行"或"在等"，看不到解码具体花多久；
- 结果就是它在时间线里是个**黑盒**，只能以"GPU 空闲 44.6%"这种症状间接体现。

**NVTX（NVIDIA Tools Extension）就是给 CPU 代码段打"命名区间"，让 Nsight 能精确测量每一段的起止时间。** 打上标记后，`--trace=nvtx` 就会把它们画到时间线上。

### 1.2 三种打标记方式

**方式 A：C API（最简单，推荐）**

```cpp
#include <nvtx3/nvToolsExt.h>   // CUDA 自带，头文件在 $CUDA/include 下

nvtxRangePushA("capture:decode");   // 开始
// ... 要计时的代码 ...
nvtxRangePop();                      // 结束
```

**方式 B：带颜色的 C API（区分阶段，推荐工业用）**

```cpp
#include <nvtx3/nvToolsExt.h>

nvtxEventAttributes_t attr = {};
attr.version   = NVTX_VERSION;
attr.size      = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
attr.message.ascii = "capture:decode";
attr.colorType = NVTX_COLOR_ARGB;
attr.color     = 0xFF00AA00;   // ARGB 绿色
nvtxRangePushEx(&attr);
// ... work ...
nvtxRangePop();
```

**方式 C：RAII 封装（C++ 项目最优雅，异常/提前 return 也安全）**

```cpp
#include <nvtx3/nvToolsExt.h>

class NvtxRange {
public:
    explicit NvtxRange(const char* name, uint32_t color = 0) {
        nvtxEventAttributes_t a = {};
        a.version = NVTX_VERSION;
        a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
        a.messageType = NVTX_MESSAGE_TYPE_ASCII;
        a.message.ascii = name;
        if (color) { a.colorType = NVTX_COLOR_ARGB; a.color = color; }
        nvtxRangePushEx(&a);
    }
    ~NvtxRange() { nvtxRangePop(); }
};

// 用法：作用域结束自动 pop，不会漏
{
    NvtxRange r("capture:decode", 0xFF00AA00);
    bool ok = cap.read(s.h_yuv, &w, &h);
    // ...
}
```

> 说明：推荐用 **NVTX 3 header-only**（`#include <nvtx3/nvToolsExt.h>`），**无需链接任何库**，且不会被弃用。旧版 `#include <nvToolsExt.h>` + `-lnvToolsExt` 是 NVTX 2，CUDA 12.9 会移除。NVTX 不 profiling 时开销接近零，可常驻代码。

### 1.3 本项目该打哪些标记

按"两级"打，第一级必打，第二级按需深挖。

**第一级（必打）：给 6 个线程各一个主标记**

| 线程 | 标记名 | 建议颜色(ARGB) |
|---|---|---|
| 采集线程 | `capture:decode` | 绿色 `0xFF00AA00` |
| Stage1 预处理 | `stage1:tile` | 蓝色 `0xFF0055FF` |
| Stage3 推理 | `stage3:trt` | 红色 `0xFFFF0000` |
| Stage4 后处理 | `stage4:nms` | 橙色 `0xFFFF8800` |
| Stage5 编码 | `stage5:nvjpeg` | 紫色 `0xFFAA00FF` |

**采集线程打点（pipeline.cpp `capture_thread`）**：

```cpp
#include <nvtx3/nvToolsExt.h>

void Pipeline::capture_thread(int idx) {
    // ...
    while (true) {
        int slot = acquire_slot();
        RingSlot& s = slots_[slot];
        nvtxRangePushA("capture:decode");      // ← 采集 + H.264 软解码 + YUV 拷贝
        bool ok = cap.read(s.h_yuv, &w, &h);
        nvtxRangePop();
        if (!ok) { release_slot(slot); break; }
        { std::lock_guard<std::mutex> lk(cap_m_); cap_q_.push_back(slot); }
        cap_cv_.notify_one();
    }
    // ...
}
```

**第二级（深挖 CPU 解码内部，video_capture.cpp `read()`）**：把 `read()` 里几件事拆开标，就能看清解码到底慢在"解包"还是"解码"还是"拷贝"：

```cpp
bool VideoCapture::read(unsigned char* h_yuv, int* w, int* h) {
    // ...
    while (true) {
        nvtxRangePushA("decode:receive_frame");
        int ret = avcodec_receive_frame(dec_ctx_, frame_);   // 从缓冲取已解码帧（很快）
        nvtxRangePop();
        if (ret == 0) {
            nvtxRangePushA("decode:yuv_copy");
            // ... Y/U/V 三平面 memcpy 到锁页内存 ...
            nvtxRangePop();
            return true;
        }
        if (ret == AVERROR(EAGAIN)) {
            nvtxRangePushA("decode:av_read_frame");
            int r = av_read_frame(fmt_ctx_, pkt_);           // 解封装/读包
            nvtxRangePop();
            if (r < 0) { /* EOF 排空逻辑 */ }
            nvtxRangePushA("decode:send_packet");
            avcodec_send_packet(dec_ctx_, pkt_);             // 真正的 H.264 解码（CPU 最重）
            nvtxRangePop();
            // ...
        }
    }
}
```

> ⚠️ 关键经验：**真正的 H.264 解码发生在 `avcodec_send_packet` 里，不是 `avcodec_receive_frame`**（后者只是把解码器缓冲里已就绪的帧取出来，几乎不耗时）。打点一定要打在 `send_packet` 上，否则会漏掉真正的解码耗时。本项目的实测：`capture:decode` 总耗时 5.7ms/帧，其中 `decode:send_packet` 才是大头，`receive_frame` 只有 ~3μs。

这样时间线上就能看到每一帧：`capture:decode` 由 `decode:send_packet`（真解码）+ `decode:av_read_frame`（解包）+ `decode:yuv_copy`（拷贝）组成，**瓶颈在哪个函数一目了然**。

---

## 2. Nsight Systems 采集命令参数（CPU + GPU 双采）

### 2.1 推荐命令（本项目可直接用）

```bash
# 先编译带符号（--sample=cpu 采样需要符号才能显示函数名）
# build.sh 里给 CXXFLAGS 加 -g：-O3 -g -std=c++17 ...

nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=cpu \
  --output=prof_full --force-overwrite=true --export=sqlite \
  ./image_infer --config config.ini --video-source /root/autodl-tmp/Data_DeepPCB_YOLO/test.mp4
```

### 2.2 逐参数说明（按"采什么"分类）

| 参数 | 采的是哪一侧 | 作用 | 必选？ |
|---|---|---|---|
| `--trace=cuda` | **GPU** | kernel 执行、H2D/D2H 拷贝、memset、CUDA API | ✅ 必选 |
| `--trace=nvtx` | **CPU 自定义段** | 你在代码里打的 NVTX 标记（采集/解码耗时靠它）| ✅ 必选 |
| `--trace=osrt` | **CPU** | 线程状态、`cond_wait`/`mutex`、文件 IO | ✅ 必选 |
| `--sample=cpu` | **CPU 热点** | 周期采样所有线程调用栈，看哪个函数吃 CPU | ✅ 必选（需 `-g` 符号）|
| `--output=prof_full` | 输出 | 生成 `prof_full.nsys-rep` | ✅ |
| `--force-overwrite=true` | 输出 | 覆盖同名文件 | 方便 |
| `--export=sqlite` | 输出 | 额外导出 `prof_full.sqlite` 供脚本解析 | 建议 |

### 2.3 千万不要加的坑（本环境实测翻车过）

| 危险参数 | 后果 |
|---|---|
| `--cuda-memory-usage=true` | 让 CUPTI 只追到 TRT 一条流，**丢失 Stage1/4/5 和所有 H2D/memset**，报告误判成"只有 TRT、GPU 91% 空闲、H2D/D2H=0" |
| `--cpuctxsw=system-wide` | 记录全系统上下文切换，海量数据，同样会压垮 CUPTI |
| `--trace=...cudnn,cublas` | raw TRT engine 不用这俩，白加开销 |

**结论：CPU 侧用 `osrt + nvtx + sample=cpu` 三个就够了，别上 `cpuctxsw=system-wide` 和 `cuda-memory-usage`。**

---

## 3. 完整操作步骤（5 步走完一遍）

### Step 1：编译带符号的 profiling 版本

`build.sh` 的 `CXXFLAGS` 加 `-g`（保留符号，供 `--sample=cpu` 显示函数名），优化照旧：

```bash
# build.sh 里
CXXFLAGS="-O3 -g -std=c++17 -DNDEBUG -Wno-deprecated-declarations $INCS"
```

> 用 `-O3 -g` 即可：保留优化（性能真实）+ 带符号（采样能翻译成函数名）。不需要单独 `-O0`。

### Step 2：在代码里打 NVTX 标记（见第 1 节）

### Step 3：采集（用本地文件，别用 RTSP）

```bash
nsys profile \
  --trace=cuda,nvtx,osrt --sample=cpu \
  --output=prof_full --force-overwrite=true --export=sqlite \
  ./image_infer --config config.ini --video-source /path/test.mp4
```

> 用**本地视频文件**而不是 RTSP：本地文件跑得快（几秒）、确定性高、trace 小；RTSP 抖动会让时间线里全是等待网络，干扰定位。

### Step 4：出报告

```bash
# 本项目自带的脚本（GPU 侧为主）
python3 tools/nsys_report.py -r prof_full.nsys-rep --out-md report.md --out-csv report.csv

# CPU 侧 / NVTX 标记，直接用 nsys stats 查
nsys stats --report nvtx_sum prof_full.nsys-rep        # NVTX 区间耗时（采集/解码时间在这）
nsys stats --report osrt_sum prof_full.nsys-rep        # 线程状态汇总（谁在等、谁在跑）
nsys stats --report cuda_api_sum prof_full.nsys-rep    # CUDA API 调用
nsys stats --report help prof_full.nsys-rep            # 列出所有可用报表
```

> 注意：自带的 `nsys_report.py` 主要解析 GPU 侧（kernel/memcpy/API），**NVTX 标记和 CPU 采样它不一定覆盖**。要看"采集解码耗时"，用上面的 `nvtx_sum` 报表，或直接把 `.nsys-rep` 下到本地用 GUI 打开时间线最直观。

### Step 5：解读——按"三步法"下结论

1. **先看 CPU 还是 GPU**：报告【3】GPU busy 占比、`osrt_sum` 里各线程是"running 多"还是"wait 多"。
   - GPU busy < 60% 且 CPU 某线程长时间 running → **瓶颈在 CPU**。
   - GPU busy > 90% → 瓶颈在 GPU。
2. **CPU 瓶颈 → 看 `nvtx_sum` + `sample=cpu`**：哪个 NVTX 区间最耗时？哪个函数被采样命中最多？
3. **GPU 瓶颈 → 看 report【1】【2】**：TRT 占多少、哪个 kernel 最热、Tensor Core 覆盖多少。

---

## 4. 瓶颈定位决策表（信号 → 判断 → 优化方向）

| 报告信号 | 判断 | 正确优化方向 |
|---|---|---|
| GPU busy 低（<60%），某 CPU 线程长时间 running | **CPU 侧瓶颈** | 优化该 CPU 段（如软解码→NVDEC 硬解 / 多线程）|
| GPU busy 高（>90%），TRT 占比高 | GPU 推理瓶颈 | 换更小模型 / INT8 / 增大 batch 摊薄 launch |
| `nvtx_sum` 里 `capture:decode` 耗时最大 | 采集/解码瓶颈 | 硬解 / 降低分辨率 / 多路解码线程 |
| `decode:yuv_copy` 占大头 | 内存拷贝瓶颈 | 去掉 CPU 拷贝（0 拷贝 / 直接 H2D）|
| CPU/GPU 比 >100% | CPU 下发(launch)压过 GPU 执行 | CUDA Graph / 算子融合 / 减少细碎 kernel |
| 线程阻塞(cond_wait)占比高 | 流水线背压，下游慢 | 定位阻塞在哪个 stage，优化那个 stage |
| 重叠率低、单流串行 | 多流没利用好 | 检查 stream 事件依赖、增加并发 |

---

## 5. 本项目实战结论（可作为模板）

对 `all_gpu_video_v2` 走完上述流程后：

- **整机定位**：GPU busy 只有 ~55%，采集线程（CPU）长时间 running → **瓶颈在 CPU，不在 GPU**。
- **单侧深挖**：`capture:decode`（FFmpeg 软解码 + YUV 拷贝）是采集线程的主耗时；其中 `decode:receive_frame`（H.264 解码）最重。
- **优化方向**：把 CPU 软解码换成 **NVDEC 硬解**（本卡 open-kernel-module 暂不可用）或**多线程解码**；YUV→RGB 已经用 NPP 挪到 GPU 了，这一项已完成。

> 教训：**如果一开始只做 GPU 采集，会得到"GPU 空闲、TRT 占 73%"的错误导向，把精力浪费在优化推理上。CPU + GPU 双采才能一步定位到真正的瓶颈。**

---

## 附录：常用命令速查

```bash
# 列出所有报表类型
nsys stats --report help prof_full.nsys-rep

# GPU：kernel / 内存 / API
nsys stats --report cuda_gpu_kern_sum prof_full.nsys-rep
nsys stats --report cuda_gpu_mem_time_sum prof_full.nsys-rep
nsys stats --report cuda_api_sum prof_full.nsys-rep

# CPU：NVTX 标记 / 线程状态
nsys stats --report nvtx_sum prof_full.nsys-rep
nsys stats --report osrt_sum prof_full.nsys-rep

# GUI（最直观，推荐有时间线需求时用）
# 把 prof_full.nsys-rep 下载到本地，用 Nsight Systems GUI 打开
```


# nvtx_sum 报表，每一行就是一个 NVTX 标记的耗时统计汇总。我逐列讲清楚，再讲怎么用它分析问题，最后重点回答 Min/Max 差距大的含义。

一、各列含义
以 capture:decode 这一行为例：


Time(%)  Total Time(ns)  Instances  Avg(ns)   Med(ns)   Min(ns)   Max(ns)  StdDev(ns)  Style   Range
23.5     2986545006      501        5961167.7 5485425.0 2611      18751827  2335434.3   PushPop :capture:decode
列	      含义	   本例换算
Time (%)	该标记总耗时 ÷ 所有 NVTX 标记总耗时。占比最高 = 主要耗时阶段	23.5%（全场最大头）
Total Time (ns)	所有实例耗时累加（纳秒）	2986545006 ns ≈ 2.99 秒
Instances	该标记被执行（push/pop）的次数	501 次
Avg (ns)	平均值 = Total ÷ Instances	5961167.7 ns ≈ 5.96 ms
Med (ns)	中位数：50% 的实例比它快，50% 比它慢	5485425 ns ≈ 5.48 ms
Min (ns)	最小值（最快那一次）	2611 ns ≈ 2.6 μs
Max (ns)	最大值（最慢那一次）	18751827 ns ≈ 18.75 ms
StdDev (ns)	标准差：衡量耗时波动大小	2335434 ns ≈ 2.33 ms
Style	标记类型：PushPop=区间（有起止）；StartEnd=离散事件	PushPop
Range	标记名	capture:decode


纳秒换算：÷1e6 = 毫秒，÷1e9 = 秒，÷1000 = 微秒。

二、怎么用这些数据定位问题（分析框架）
对每一行，按这个顺序看：

① 看 Time(%) → 谁是大头
占比最高的标记就是主要耗时阶段。本例 capture:decode 23.5% 排第一，说明采集解码是瓶颈。

② 看 Instances → 执行次数对不对
应该等于帧数。本例 501 次 = 500 帧 + 1 次（最后那次是 EOF 空调用，read() 发现流结束立刻返回 false，没真正解码）。

③ 看 Med 而不是 Avg → 代表"正常一次"要多久
Avg 会被极端值拉偏，Med 才代表"典型耗时"。本例 Med = 5.48ms，才是真实的正常解码耗时。

④ 看 Avg 与 Med 的差 → 有没有"拖后腿的慢帧"

Avg ≈ Med → 耗时均匀，稳定。
Avg > Med（本例 5.96 > 5.48）→ 有少量特别慢的实例把平均值拉高了（右偏分布）。
⑤ 看 Min/Max/StdDev → 稳不稳定

Min≈Max≈Med、StdDev 小 → 非常稳定（理想状态）。
Max >> Med、StdDev 大 → 有突发慢，要深挖原因。
Min << Med → 有异常"空调用"（边界情况，可忽略）。
三、重点：Min(2.6μs) 和 Max(18.75ms) 相差 7000 倍说明什么
这行数据告诉你三件事：

1. Min = 2.6μs 不是真实解码，是"边界空调用"
2.6 微秒连一次 av_read_frame 都不够，不可能是一次解码。它对应的是第 501 次调用（500 帧之后的 EOF 那次）：read() 一进去就发现流结束、flush 无帧、立刻返回 false，几乎没干活。

→ 结论：Min 这个值分析时要忽略，它不代表性能。

2. Max = 18.75ms 是"突发慢帧"，是平均值/中位数的 3 倍多
说明有少量帧解码特别慢，通常是这两种原因之一：

可能原因	判断方法
H.264 I 帧（关键帧）	I 帧是完整帧内编码，解码量比 P/B 帧大数倍。看 Max 是否周期性出现（每个 GOP 一次，比如每 30/60 帧一次）
CPU 调度抖动	本沙箱 nproc=1，采集线程 + stage1/3/4/5 抢一个核。看 Max 出现是否随机、且伴随其它标记同时变慢
→ 结论：Max 高不代表"常态慢"，但如果你关心的是"最坏情况延迟"（工业实时性），这个 18.75ms 就是你的上界，必须查清是 I 帧还是调度。

3. StdDev = 2.33ms（≈平均值的 40%）说明波动大、不稳定
稳定的耗时应该 StdDev 很小。40% 的波动说明这个阶段有周期性/突发性的慢，不是恒定耗时。

四、这套数据落到本项目怎么下结论
结合整张表看：

标记	Med	判断
capture:decode	5.48ms	CPU 瓶颈（占比最高）
decode:send_packet	4.76ms	真解码，占 capture 的 ~87%
stage3:trt	3.84ms	GPU 推理，比 CPU 解码还快
stage5:nvjpeg	0.99ms	轻
stage4:nms	0.67ms	轻
最终结论：

瓶颈是 decode:send_packet（H.264 软解码），典型 4.76ms/帧；
CPU 解码（5.48ms）> GPU 推理（3.84ms），所以 GPU 空转等 CPU；
capture:decode 的 Max=18.75ms 是偶发慢帧（I 帧或单核调度），不影响吞吐结论，但影响最坏延迟。
一句话总结分析方法：用 Time(%) 找瓶颈、用 Med 看典型耗时、用 Avg vs Med 看有没有慢帧、用 Min/Max/StdDev 看稳不稳定——Min 太小是空调用要忽略，Max 太大是突发要单独查。