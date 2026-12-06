# Nsight Systems 使用指南（本项目：all_gpu_NPP_lonestream_large_image_raw_engine）

> 目标：用 NVIDIA Nsight Systems 对 `./image_infer` 做**真实运行时**的系统级性能分析，
> 定位 5-stage 流水线（4 线程 / 4 CUDA 流 / ring buffer）里**哪个阶段是瓶颈、
> 各阶段 GPU kernel 是否真正重叠、GPU 空闲 gap 在哪**。
>
> 适用环境（本文档按本机实况编写）：
> - OS：Ubuntu 22.04 x86_64
> - 驱动：595.71.05（open kernel module）
> - CUDA Toolkit：12.8.93（`/usr/local/cuda-12.8`，`/usr/local/cuda` 是其软链）
> - Nsight Compute（ncu）：**已安装** 2025.1.1（用于 kernel 级分析）
> - Nsight Systems（nsys）：**未安装**，需按本文档第 3 节安装

---

## 1. 先说清楚：Nsight Systems 解决什么、与 bench/Nsight Compute 的区别

| 工具 | 测量视角 | 回答的问题 | 本项目适用场景 |
|---|---|---|---|
| `bench_stages.cpp` | 每阶段**串行孤立** GPU 延迟 | 单阶段本身多贵 | 微优化单个 kernel/阶段 |
| 代码插桩（wall-clock） | 每线程**墙钟占用/阻塞** | 线程在哪等、CPU/IO 开销 | 快速定位瓶颈阶段 |
| **Nsight Systems（nsys）** | **整机时间线**：4 流 + 4 线程 + 同步 + 内存传输 + CPU 侧 | **阶段重叠好不好、GPU 空闲在哪、谁是真正瓶颈** | **本项目的核心诉求** |
| Nsight Compute（ncu，已装） | 单个 kernel 内部（occupancy/访存/寄存器） | 某个 kernel 为什么慢 | nsys 定位到慢 kernel 后，再用 ncu 深挖 |

**结论**：`bench_stages` 串行相加会高估每图耗时、且不含落盘 IO/队列阻塞/流间抢 GPU；
要看到真实流水线的并发与瓶颈，就要用 **Nsight Systems 的时间线**。这是当前最贴合需求的方式。

---

## 2. 需要下载安装的模块

- **Nsight Systems CLI（`nsys`）** —— 唯一必须项。它是采集 + 命令行文本分析的核心。
- **Nsight Systems GUI（图形界面，可选）** —— 本机是无显示器的云服务器（AutoDL），
  跑不了 GUI；但你可以把采集出的 `.nsys-rep` 文件下载到**自己的 Windows/Linux/macOS 电脑**，
  用 GUI 看时间线。所以 GUI 装在你本地电脑上，不用装服务器上。
- **Nsight Compute（`ncu`）** —— 本机已装，无需再装；作为定位到慢 kernel 后的第二步。

> 一句话：**服务器上只装 CLI；GUI 装本地电脑。**

---

## 3. 下载与安装（服务器端只装 CLI）

### 3.1 下载方法

Nsight Systems **不随 CUDA 12.8 toolkit 发行**，需要从 NVIDIA 官网单独下载（需免费注册/登录
NVIDIA Developer 账号）。

1. 打开下载页：<https://developer.nvidia.com/nsight-systems>
2. 选择 **Linux x86_64**，选择 **CLI（命令行）版**（无 GUI 依赖，适合无头服务器），
   下载 `.deb` 安装包（Ubuntu/Debian 用 .deb）。
   - 文件名形如：`NsightSystems-linux-cli-public-2025.4.1.138-3544585.deb`
   - （版本号会随发布更新，以你实际下载到的文件名为准）
3. 版本选择建议：**选当前最新稳定版**即可，Nsight Systems 2024.x 及以后都支持 CUDA 12.x /
   驱动 595。本机驱动很新（595），越新越稳。

> 版本说明与发行说明见：<https://docs.nvidia.com/nsight-systems/>

**为什么不用 `apt install nsight-systems`？**
Ubuntu 22.04 官方源里的 `nsight-systems` 只有 **2021.3.3（CUDA 11.5 时代）**，对驱动 595 /
CUDA 12.8 太旧，可能出现 CUPTI 不兼容、kernel 采不到等问题，**不要用它**。请走官网下载新版。

### 3.2 安装命令

假设下载好的 `.deb` 在 `/root/` 下（按实际文件名替换）：

```bash
# 安装 CLI 版
sudo dpkg -i /root/NsightSystems-linux-cli-public-2025.4.1.138-3544585.deb

# 自动补依赖（CLI 版几乎无额外依赖，通常这步很快）
sudo apt-get -f install -y
```

如果官网只给了 `.run` 安装包：

```bash
chmod +x /root/NsightSystems-linux-cli-public-2025.4.1.138-3544585.run
sudo /root/NsightSystems-linux-cli-public-2025.4.1.138-3544585.run --accept
```

### 3.3 验证安装

```bash
# 确认 nsys 可用
nsys --version

# 若提示 command not found，用完整路径：
ls /opt/nvidia/nsight-systems/
# 例：/opt/nvidia/nsight-systems/2025.4.1/bin/nsys --version

# 如果不在 PATH，临时加入（也可写进 ~/.bashrc）：
export PATH=/opt/nvidia/nsight-systems/2025.4.1/bin:$PATH
```

出现类似 `NVIDIA Nsight Systems version 2025.x.x` 即安装成功。

---

## 4. 如何使用：采集一份 profile

### 4.1 命令

```bash
cd /root/my_FILE/all_gpu_NPP_lonestream_large_image_raw_engine

# 基础用法（默认 trace=cuda，最小开销）
nsys profile -o prof_basic --force-overwrite true \
  ./image_infer --config config.ini

# 完整用法（本项目推荐：CUDA + OS 线程 + CUDA 运行时/内存 + CPU 采样）
nsys profile \
  --trace=cuda,nvtx,osrt,cudnn,cublas \
  --cuda-memory-usage=true \
  --backtrace=fp \
  --sample=cpu \
  --cpuctxsw=system-wide \
  --output=prof_full \
  --force-overwrite=true \
  ./image_infer --config config.ini
```

常用参数含义：

| 参数 | 含义 |
|---|---|
| `-o / --output <名字>` | 输出报告前缀，产出 `<名字>.nsys-rep` |
| `--force-overwrite true` | 已存在同名报告时覆盖，避免交互卡住 |
| `--trace=cuda,...` | 采集范围：`cuda`(kernel/API/拷贝) `nvtx`(用户标记) `osrt`(线程) `cudnn/cublas` |
| `--cuda-memory-usage=true` | 记录显存分配/释放（本项目用 ring 预分配，通常很少） |
| `--sample=cpu` | 周期性采样 CPU 调用栈，看线程在干什么 |
| `--cpuctxsw=system-wide` | 记录线程上下文切换（看线程是在跑还是在阻塞） |
| `--duration=N` | 只采前 N 秒（可截断长跑） |

### 4.2 本项目建议：先跑“小图集”再分析

`nsys` 会带来一定开销，且 500 张图跑完报告会很大。建议**先建一个小目录放 10~20 张图**，
把 `--images` 指过去，快速拿到一份小报告：

```bash
# 方式一：临时小目录（推荐）
mkdir -p /tmp/prof_imgs
# 从原目录拷 15 张图进去
cp $(ls /root/autodl-tmp/yolo_PCBData_withoutgroup/images/test_scaled/*.jpg | head -15) /tmp/prof_imgs/

nsys profile \
  --trace=cuda,nvtx,osrt,cudnn,cublas \
  --cuda-memory-usage=true \
  --sample=cpu \
  --cpuctxsw=system-wide \
  --output=prof_full \
  --force-overwrite=true \
  --export=sqlite \
  ./image_infer --config config.ini \
  --images /root/autodl-tmp/Data_DeepPCB_YOLO/images/test_scaled_1920 \
  --output /root/autodl-tmp/Data_DeepPCB_YOLO/images/prof_out
```

> 注意 1：`./image_infer` 参数优先级是“命令行 > config.ini > 代码默认”，所以
> `--images` / `--output` 命令行覆盖有效。
>
> 注意 2：**`--export=sqlite` 必须放在 `./image_infer` 之前**。nsys 把它后面的
> 第一个非选项（`./image_infer`）之后的所有参数都当作被监测程序的参数；放在末尾会
> 被当成 `image_infer` 的参数，导致 `[error] 未知参数: --export=sqlite` 而退出，
> 采到的是空 trace。

### 4.3 输出文件

采集结束后会生成：

- `prof_full.nsys-rep` —— 主报告（给 GUI 打开，或给 `nsys stats` 解析）
- `prof_full.sqlite` —— 可选（加了 `--export=sqlite` 才会生成；默认只出 `.nsys-rep`）

---

## 5. 如何分析输出

有两种方式：**服务器上用 `nsys stats` 出文本/CSV 表格**（推荐先做，不用下载文件），
或**把 `.nsys-rep` 下载到本地电脑用 GUI 看时间线**（最直观）。

### 5.1 命令行文本报告（`nsys stats`）

```bash
# 先看本版本支持哪些报告
nsys stats --report help prof_full.nsys-rep
```

#### 关键报告一：CUDA GPU kernel 汇总（找最慢的 kernel）

```bash
# 表格打印到终端
nsys stats --report cuda_gpu_kern_sum prof_full.nsys-rep

# 导出 CSV（方便用 Excel/Python 排序）
nsys stats --report cuda_gpu_kern_sum --format csv \
  -o kernels_sum.csv prof_full.nsys-rep
```

输出关键列：`Kernel Name`、`Instances`（次数）、`Total Time (ns)`、`Avg/Med/Min/Max`。
**把 kernel 名按第 5.3 节的映射归到阶段，各阶段 kernel 的 Total Time 加总，就是该阶段的 GPU 真实成本。**

#### 关键报告二：CUDA kernel 时间线（看重叠与 gap）

```bash
nsys stats --report cuda_gpu_trace --format csv \
  -o kernels_trace.csv prof_full.nsys-rep
```

每行是一个 kernel 的 `Stream`、`Start (ns)`、`End (ns)`。按 `Stream` 分组后，
能看到 4 条流在时间上是否重叠、各自有没有大段空白（gap）。

#### 关键报告三：CUDA API 汇总（看同步点 / 拷贝）

```bash
nsys stats --report cuda_api_sum prof_full.nsys-rep
```

重点看：`cudaStreamSynchronize`（本项目 stage5 编码里必有，会阻塞）、
`cudaStreamWaitEvent`、`cudaMemcpy*`（唯一 D2H 是最终 JPEG 码流）。

#### 关键报告四：OS 线程汇总（看 CPU 侧谁在忙/谁在等）

```bash
nsys stats --report osrt_sum prof_full.nsys-rep
```

对应 4 个 stage 线程（stage1/3/4/5）。哪个线程的墙钟占比高，说明该阶段 CPU 侧（读文件、
enqueue、IO、阻塞）开销大。

> 其他常用报告：`cuda_memcpy_sum`（内存拷贝汇总）、`nvtx_sum`（若加了 NVTX 标记）、
> `cuda_api_trace`（API 逐条时间线，用于精确定位某次同步）。

### 5.2 GUI 图形分析（最直观，在本地电脑做）

1. 把 `prof_full.nsys-rep` 下载到本地（scp / 拖拽均可）。
2. 本地安装 **Nsight Systems GUI**（Windows/macOS/Linux），打开该 `.nsys-rep`。
3. 左侧 **Timeline View（时间线）** 是核心，能看到：
   - **CUDA 流**：本项目 4 条流（默认显示为 `Stream N` 或你起的名字，见第 6 节）上的
     kernel 方块，是否上下堆叠 = 是否重叠。
   - **线程**：`stage1_decode_tiling` / `stage3_inference` / ... 线程的运行/阻塞状态。
   - **同步**：`cudaStreamWaitEvent` / `cudaStreamSynchronize` 在时间线上的竖线。

### 5.3 本项目：kernel → 阶段 映射表

这是分析的关键。把 `cuda_gpu_kern_sum` 里的 kernel 名对应到阶段：

| 阶段 | 线程 | CUDA 流 | 对应 kernel / API | 在报告里的样子 |
|---|---|---|---|---|
| Stage 1 解码+切片 | stage1 | `s_dec_` | `nvjpegDecode*`、`tile_to_nchw_kernel` | nvJPEG 解码 + tile 归一化 kernel |
| Stage 3 推理 | stage3 | `s_inf_` | TensorRT `enqueueV3` 派发的 engine 内 kernel | 一批名称各异的 TRT kernel（sm86 系列） |
| Stage 4 后处理 | stage4 | `s_post_` | `decode_kernel`、`nms_sort_kernel`、thrust 排序、`aggregate_tile_kernel` | NMS/聚合 kernel |
| Stage 5 画框+编码+落盘 | stage5 | `s_enc_` | `draw_boxes_rgb_kernel`、`nvjpegEncode*`、`cudaStreamSynchronize` | 画框 + 编码 kernel，末尾有同步 |

### 5.4 分析步骤（照做即可定位瓶颈）

1. **找 GPU 侧最贵阶段**：看 `cuda_gpu_kern_sum`，把 kernel 按上表归阶段、加总 Total Time。
2. **找 CPU/IO 侧最贵阶段**：看 `osrt_sum`，对比 4 个 stage 线程的墙钟占比。
3. **看重叠是否充分**：GUI 时间线里，4 条流的 kernel 方块**上下堆叠**说明重叠好；
   若某条流大量空白、只有它自己在跑，说明它被上游拖住（等 event）。
4. **找同步阻塞点**：`cuda_api_sum` 里 `cudaStreamSynchronize` 的 Total Time 高，
   说明 stage5 的编码同步在等 GPU 收尾，是串行点。
5. **综合判断瓶颈**：
   - 若某阶段的 GPU Total Time **明显最大** → 它就是 GPU 瓶颈（吞吐上限 = 1/该阶段时间）。
   - 若某阶段的 CPU 线程墙钟**明显最大** → CPU/IO 瓶颈（读文件、enqueue、落盘）。
   - 若 GPU 时间线有大段 idle → 可能是 ring 太小或队列空，流水线没喂饱。

---

## 6. 可选增强：让报告直接显示“阶段名”（强烈推荐）

默认 Nsight Systems 里流叫 `Stream 1/2/3/4`、线程叫 `std::thread`，很难对应阶段。
做两处小改动就能让报告自解释（**不影响正常逻辑，几乎零开销**）：

### 6.1 给 4 条 CUDA 流命名（CUDA 12.0+ 原生支持）

在 [src/pipeline.cpp](src/pipeline.cpp) 的 `Pipeline::Pipeline` 构造函数里，创建流之后加：

```cpp
    CUDA_CHECK(cudaStreamCreate(&s_dec_));
    CUDA_CHECK(cudaStreamCreate(&s_inf_));
    CUDA_CHECK(cudaStreamCreate(&s_post_));
    CUDA_CHECK(cudaStreamCreate(&s_enc_));
    // 让 Nsight Systems 时间线显示可读流名（CUDA 12.0+）
    cudaStreamSetName(s_dec_,  "s_dec_decode_tile");
    cudaStreamSetName(s_inf_,  "s_inf_tensorrt");
    cudaStreamSetName(s_post_, "s_post_nms_aggregate");
    cudaStreamSetName(s_enc_,  "s_enc_draw_encode");
```

> `cudaStreamSetName` 是 CUDA 12.0 起提供的 API，本机 12.8 可用，声明在 `<cuda_runtime.h>`。

### 6.2 给 4 个线程命名

在每个 stage 函数体开头加一行（以 stage1 为例）：

```cpp
void Pipeline::stage1_decode_tiling() {
    pthread_setname_np(pthread_self(), "stage1_decode");
    ...
}
```

stage3/4/5 同理（`"stage3_infer"` / `"stage4_post"` / `"stage5_encode"`）。
`pthread_setname_np` 需要 `<pthread.h>`（`<thread>` 通常已间接引入；稳妥起见可 `#include <pthread.h>`）。

这样 `osrt_sum` 和时间线的线程名就是 `stage1_decode` 等，一眼定位。

> 更细粒度的 NVTX 标记（`nvtxRangePush/Pop` 包住每个阶段）也支持，但需要链接 `-lnvToolsExt`
> 并改 build.sh，收益相比上面两项小，按需再说。

---

## 7. 常见问题（Troubleshooting）

1. **`nsys: command not found`** → 见 3.3 节，用 `/opt/nvidia/nsight-systems/<ver>/bin/nsys` 或加 PATH。
2. **报权限/采样失败（perf 相关）** → `--sample=cpu` / `--cpuctxsw` 需要内核 perf 权限。
   本机是 root 通常没问题；若报错可先去掉这两个参数，或检查：
   ```bash
   cat /proc/sys/kernel/perf_event_paranoid   # <=1 才允许采样；root 一般不受限
   ```
3. **kernel 采不到 / 提示 CUPTI 错误** → 大概率是 nsys 版本与驱动/CUDA 不匹配（比如用了 apt 的
   2021.3.3 旧版）。换成官网新版即可。
4. **报告太大 / 采集太慢** → 用小图集（第 4.2 节）、加 `--duration=N` 截断、或去掉
   `--sample=cpu`/`--cpuctxsw`。
5. **分析到的数字比实际吞吐低** → 正常，nsys 有注入开销，**看相对占比与时间线结构**，不要拿
   绝对值当生产吞吐。

---

## 8. 与本项目已有工具的关系（备忘）

- `bench_stages`：保留，用于**单阶段孤立 GPU 成本**的微优化。
- 上一轮讨论的 **pipeline.cpp 墙钟插桩**：保留，用于**快速定位瓶颈阶段**（不启动 nsys 时）。
- **Nsight Systems**：用于**最终确认真实时间线 / 重叠 / GPU 空闲**，是定位系统级瓶颈的权威手段。
- **Nsight Compute（ncu，已装）**：nsys 定位到某个慢 kernel 后，用
  `ncu --set full ./image_infer --config config.ini` 深挖该 kernel 的 occupancy/访存。


# 怎么用命令行去下载安装：
直接复制粘贴的命令（在服务器上执行）

# ① 重新加回 NVIDIA CUDA 官方源（密钥和 pin 已存在，无需重新下载）。这是一条往 apt 软件源目录里追加 NVIDIA CUDA 官方仓库的命令：
echo 'deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/ /' \
  > /etc/apt/sources.list.d/cuda-ubuntu2204-x86_64.list

# ② 更新软件列表
apt-get update

# ③ 安装 Nsight Systems（最新 2026.5.2，约 458MB）
apt-get install -y nsight-systems-2026.5.2

# ④ 验证
nsys --version
如果第 ④ 步提示 nsys: command not found，用完整路径（版本目录以实际为准）：


ls /opt/nvidia/nsight-systems/
/opt/nvidia/nsight-systems/2026.5.2/bin/nsys --version

# 怎么读 report.md 来定位部署问题？
这份报告本质是在回答部署前最该问的 7 个问题。你按下面这张表读就行：

报告里看哪一节	它在回答什么	你的数据	判断
【1】流水线拆解	时间都花在哪个环节了？	TRT 推理 72%、H2D 15%、后处理 8%	瓶颈 = TRT 推理
【3】GPU 占用	显卡有没有被喂饱？	busy 89.5%、空闲 10.5%	已经很好（≥85% 算健康）
【2】Tensor Core	INT8/FP16 加速真生效没？	78.2% 走张量核	生效了，部署精度选对了
【2】Launch 开销	CPU 下发 kernel 累不累？	120500 次、37% 是细碎小 kernel	有优化空间，但非主矛盾
【3】内存拷贝	拷贝是不是浪费？	H2D 15%、有效带宽仅 9.54GB/s	拷贝碎片化，将来会是隐患
【4】同步阻塞	有没有被强制同步卡住？	1504 次 sync，但只阻塞 63.75ms	不严重
【6】逐层 Top20	哪个卷积层最慢？	model.12.cv1.conv 最慢	可针对性优化这一层
一句话读法：先看【1】找瓶颈（TRT 72%），再看【3】确认 GPU 有没有吃饱（89.5%，吃饱了），最后看【6】定位到具体层。这三步下来，部署结论就出来了：这程序已经很健康，要提速就换更强的显卡 / 更快的 TRT 引擎 / 减 tile 数。