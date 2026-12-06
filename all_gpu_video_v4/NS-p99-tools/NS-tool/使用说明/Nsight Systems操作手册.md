# 一. 怎么用命令行去下载安装：

直接复制粘贴的命令（在服务器上执行）:

① 重新加回 NVIDIA CUDA 官方源（密钥和 pin 已存在，无需重新下载）。这是一条往 apt 软件源目录里追加 NVIDIA CUDA 官方仓库的命令：
echo 'deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/ /' \
  > /etc/apt/sources.list.d/cuda-ubuntu2204-x86_64.list

## 若是其它设备，如果 /usr/share/keyrings/cuda-archive-keyring.gpg 不存在，用以下方式：-------------------------------------------------------------------------------------------
curl -LO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb     <<----添加安装 NVIDIA CUDA keyring（补上缺失的密钥，同时添加 20.04 的 CUDA 源）

apt-get update

apt-get install -y nsight-systems-2026.5.2

nsys --version
-----------------------------------------------------------------------------------------

② 更新软件列表
apt-get update

③ 安装 Nsight Systems（最新 2026.5.2，约 458MB）
apt-get install -y nsight-systems-2026.5.2

④ 验证
nsys --version

如果第 ④ 步提示 nsys: command not found，用完整路径（版本目录以实际为准）,如下：
ls /opt/nvidia/nsight-systems/
/opt/nvidia/nsight-systems/2026.5.2/bin/nsys --version

# 二. 使用步骤：

## 1、报告怎么生成（3 步）：
```bash
# 第 1 步：采集（用本地视频文件最稳，得到 .nsys-rep）
# ⚠️ 千万不要加 --cuda-memory-usage=true / --cpuctxsw=system-wide / cudnn,cublas：
#    这些重载选项会让 CUPTI 只追踪到 TRT 一条流，丢失 Stage1/4/5 的 H2D/切片/NMS/nvJPEG，
#    报告会误判成"只有 TRT、GPU 91% 空闲、H2D/D2H 全为 0"。
nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=cpu \
  --output=prof_full --force-overwrite=true --export=sqlite \
  ./image_infer --config config.ini \
  --video-source /tmp/test_video.mp4

# 摄像头 RTSP（经 frp 隧道，不稳定，只用于功能验证，不用于 profiling）：
#   ./image_infer --config config.ini \
#     --video-source "rtsp://admin:密码@127.0.0.1:8554/h264/ch1/main/av_stream"

# 第 2 步：第 1 步会自动生成 prof_full.sqlite（无需手动导出）

# 第 3 步：生成报告
python3 tools/nsys_report.py -r prof_full.nsys-rep --out-md report.md --out-csv report.csv
```

## 2、九节速读（每节只看一个关键数）

| 节 | 回答的问题 | 看哪个数 | 好坏判断 |
|---|---|---|---|
| 【1】流水线拆解 | 时间花在哪个环节 | 各阶段「占GPU总%」 | 占比最大的那个 = 瓶颈 |
| 【2】Kernel 热点 | 哪个 kernel 最慢 + Tensor Core 用了没 | Tensor Core 覆盖率 | >60% = 混合精度生效 |
| 【3】内存拷贝 | 数据搬运效率 | H2D 有效带宽 | 接近 PCIe 理论值 = 好 |
| 【4】同步/多流 | CPU-GPU 交互健康度 | 同步 CPU 阻塞时间 | 占墙钟 <5% = 健康 |
| 【5】TRT 开销 | CPU 下发 vs GPU 执行 | CPU/GPU 比 | <50% = GPU 是瓶颈（健康） |
| 【6】逐层 Top20 | 哪个卷积层最慢 | 第一名的层名 | 定位到具体层 |
| 【7】线程阻塞 | 谁在等、谁是瓶颈 | cond_wait 列 | 等得最少的线程 = 瓶颈 |
| 【8】并发度直方图 | GPU 有没有被喂饱 | 1 流占比 | 越高说明重叠越少 |
| 【9】诊断建议 | 自动给出的优化方向 | 每条 [高] 建议 | 逐个对照改 |

---

## 3、三个最容易看错的坑（初学者必读）

### 坑 1：GPU 总活动时间 ≠ GPU 忙了多久

「GPU 总活动时间 3896ms」是**所有流的工作量相加**，并行流被重复计算了。真实的墙钟是【8】里各流时长相加（约 3511ms），其中 GPU 真正在忙只有 3143ms（89.5%），空闲 368ms（10.5%）。

### 坑 2：CPU/GPU 比 >100% 才是 CPU 瓶颈

「CPU/GPU 比 = CPU 下发时间 ÷ GPU 执行时间」。**<50% 表示 GPU 是瓶颈（健康）**，>100% 才表示 CPU 拖后腿。本项目 42.9% = GPU 是瓶颈，所以「细碎 kernel 37.4%」虽然多，但**当前不是主要矛盾**——GPU 算力才是。

### 坑 3：「Reformatting CopyNode」不是格式错误

它是 **INT8 引擎对 FP32 输入的正常量化+布局转换**，不是你的预处理格式错了。输入 `float NCHW /255` 和引擎声明完全匹配。别被名字吓到，这类节点 ~2% 收益，不值得改。

---

## 4、本项目的结论（直接可用）

1. **瓶颈 = TRT 推理（72%）**，来自「大图切 16 个 tile、每图 16 次推理」这个设计本身。
2. **GPU 已经很健康**：占用 89.5%，Tensor Core 覆盖率 78.2%（INT8 生效）。
3. **H2D 14.9%（581ms）是第二项**：这是 nvJPEG 软件解码（3080 Ti 无 JPEG 硬件）把压缩图展开成 11MB DCT 系数再拷入显存，属固有代价。
4. **同步（63.75ms）、细碎 kernel、多流重叠不足都不是主要矛盾**——因为 GPU（TRT）才是瓶颈。

**要提速只能动 TRT 本身**：减少 tile 数（精度换速度）、换更强卡 / 更快 engine、或换有 JPEG 硬件解码器的卡（T4/A100/Jetson）。

---

## 5、常见排查速查表

| 看到的现象 | 说明什么 | 怎么办 |
|---|---|---|
| 某阶段占 GPU 总 70%+ | 它就是瓶颈 | 优先优化它 |
| GPU 占用 <50% | GPU 饿肚子 | 查 CPU/IO/H2D 是否拖后腿 |
| CPU/GPU 比 >100% | CPU 下发跟不上 | CUDA Graph / 减少 kernel 数 |
| H2D 有效带宽远低于理论值 | 小碎包拷贝太多 | 合并拷贝、加大块传输 |
| 【7】某线程 cond_wait 最少 | 它是瓶颈（永远有活干） | 优化它的上游 |
| 【7】某线程 cond_wait 最多 | 它被饿死（等上游） | 它是下游，非瓶颈 |
| Tensor Core 覆盖率 0% | 精度没生效 | 检查 TRT 构建精度标志 |

---

## 6、术语小抄

| 术语 | 大白话 |
|---|---|
| SM | GPU 里真正算数的小单元 |
| Kernel | 在 GPU 上跑的一个函数 |
| H2D / D2H | 主机→显存 / 显存→主机 的数据拷贝 |
| Pinned（锁页）内存 | 不会被操作系统换出的内存，拷贝更快 |
| Tensor Core | GPU 里专门做矩阵乘法的硬件，INT8/FP16 靠它加速 |
| NVTX | 代码里打标签的机制，用来标记某段代码对应哪个阶段 |
| cond_wait | 线程睡在队列上等活（真·等待） |
| Bubble | GPU 没活干、空转的时间 |

---

## 7、数据字段详解（附录：看懂每个数字）

### 1. 三个"GPU 时间"的区别（【1】里最常混淆）

- **GPU 总活动时间**：所有流（计算+拷贝+清零）耗时的**累加**。并行流会被重复计，所以它**大于墙钟**，不代表"GPU 忙了这么久"。
- **SM 计算**：只算在 SM 上真正跑计算的 kernel 时间，**不含拷贝和清零**。代表纯算力消耗。
- **TRT enqueue (NVTX)**：代码里 NVTX 标签包裹的、关联到 GPU 执行的时间区间（含预热）。是"软件视角下 TRT 认为的一次推理耗时"。

三者关系：`SM 计算` 和 `表格里的 TRT 推理` 之间的差值，通常是 Reformat/Quantize 等**框架插入的隐式转换节点**（本项目的 430ms 差值主要就是这些，属 INT8 正常行为）。

### 2. 怎么从 Kernel 名字"看 X 光片"（【2】）

- **真实计算**：名字带 `gemm`（矩阵乘）、`fprop`（前向）、`conv`（卷积）→ 模型的真正算力消耗，例 `sm80_xmma_fprop_...`。
- **框架开销**：名字带 `To`（格式转换）、`permutation`（重排）、`Reformat` → TensorRT 插入的"搬运+重排"，不改变数学结果，只为满足硬件对齐。例 `cuInt8::ncqhw4ToNc32hw32`。
- 判断：Top10 里"框架开销"类 kernel 占几席，就是有多少"无业务价值的搬运"。

### 3. Launch 开销（【2】）

**通俗比喻**：GPU 是流水线工人（算力），CPU 是发指令的老板。Launch 开销就是老板把任务图纸递给工人的时间。

- 中位 ~10us：CPU 下发一条指令约 10 微秒。
- 细碎 kernel（<5us）：GPU 执行不到 5us，但 CPU 下发要 10us → GPU 干完就饿 5us 等下一张图纸。
- **注意**：只有当「CPU/GPU 比 >100%」时，细碎 kernel 才是真瓶颈；本项目 42.9%，说明 GPU 才是瓶颈，细碎 kernel 目前不是主矛盾。


# 上面采集命令的参数说明：
参数	         作用	                本项目是否必需	    危害
nsys profile	// nsys 的采集子命令：启动目标程序，边跑边采样，跑完出 .nsys-rep	// 必需	//  —
--trace=cuda	// 采 CUDA 活动：kernel 执行、H2D/D2H 拷贝、memset、cudaStreamCreate/cudaMallocHost 等 runtime API。锁页、拷贝、GPU 阶段全靠它	 //  必需	 //  —
--trace=nvtx	// 采 NVTX 标记（我们代码里 enqueue、decode 等范围），报告【5】【6】节的"TRT 逐层耗时"靠它	//  必需  —
--trace=osrt	// 采 OS 运行时：线程的 cond_wait/mutex/文件 IO。报告里"线程阻塞 19904ms、文件 IO 10ms"就来自这里	//
// 建议保留	—
--trace=cudnn	// 采 cuDNN 库调用。我们的 engine 是 raw TRT，根本不用 cuDNN	// 白加	// 徒增采集开销
--trace=cublas	// 采 cuBLAS 库调用，同理不用	// 白加	// 徒增采集开销
--cuda-memory-usage=true	// 额外开启 CUDA 内存分配/释放跟踪（每个 cudaMalloc/cudaFree/cudaMallocHost 都插桩）//	不需要	// 主犯：大量回调事件 + 与 activity trace 争缓冲区，导致丢事件
--sample=cpu	// 定时采样所有线程的 CPU 调用栈，用来找 CPU 侧热点（软解码耗在哪）	// 建议保留	// 有开销，但可控
--cpuctxsw=system-wide	// 记录全系统所有进程的上下文切换	// 不需要	// 从犯：海量数据，最重的一个选项
--output=prof_full	// 输出前缀，生成 prof_full.nsys-rep	// 必需	—
--force-overwrite=true	// 覆盖同名文件	// 方便	—
--export=sqlite	// 额外导出 prof_full.sqlite（脚本分析用）	// 建议保留	—
./image_infer ...	// 被采集的目标程序 + 业务参数	// 必需	—
--video-source "rtsp://..."	// 视频源。RTSP 经 frp 隧道，15fps 且抖动	功能验证可用	// 从犯：拉流慢 → 程序跑 13s+ → trace 时间跨度大、更容易丢事件

一句话：cuda+nvtx+osrt 是必要的；cudnn+cublas 是白加的；--cuda-memory-usage=true 和 --cpuctxsw=system-wide 是压垮采集的两个重载选项。

二、锁页内存（pinned memory）在本项目的 4 个场景
"锁页"= cudaMallocHost 分配的页锁定主机内存，GPU 能 DMA 直接读写、且可异步拷贝。它出现在 4 个地方：

场景	锁页缓冲	谁写	谁读	涉及拷贝
① 采集	h_frame（6.2MB RGB）	采集线程 FFmpeg 软解码写入	Stage1 H2D	H2D：h_frame → d_rgb
② 切片后	（无，直接显存）	—	—	—
③ 推理	（无，全显存）	—	—	—
④ 编码输出	h_bitstream（JPEG 码流）	Stage5 nvJPEG D2H 写入	CPU 落盘 fwrite	D2H：nvJPEG → h_bitstream
⑤ 检测回读	h_final/h_count（小张量）	Stage5 D2H	CPU 写 CSV	D2H
锁页是一次性预分配（Pipeline 构造函数里 5 个 slot × h_frame+h_bitstream），循环内不分配。

三、profiling 是怎么"匹配到锁页"的
报告里"Pinned Memory"那一项，其实只认两个信号：

分配信号：RUNTIME 表里出现 cudaMallocHost（CUDA 12 里它底层叫 cudaHostAlloc）——证明"你确实申请了锁页"。
拷贝信号：MEMCPY 表里出现 copyKind=H2D 或 D2H 的拷贝——证明"锁页真的参与了搬运"，并据此算带宽。
两个信号都命中，报告才会写"Pinned Memory 已使用，H2D 477MB"。

旧报告两个信号都是 0，所以它武断地下结论"Pinned Memory 未使用"——这是误判，不是代码没锁页。

四、为什么旧命令导致"锁页匹配失败"
核心机制是 CUPTI 事件丢失 / trace 不完整，分两步：

构造函数阶段的锁页分配全丢了

cudaMallocHost（11 次）在程序启动早期（Pipeline 构造函数）就执行了。
但 --cuda-memory-usage=true + --cpuctxsw=system-wide 让 CUPTI 初始化压力巨大、事件缓冲先被海量上下文切换塞满，等到 trace 真正稳定记录时，构造函数已经跑完了。
结果：RUNTIME 表里 cudaStreamCreate、cudaMalloc、cudaMallocHost 一个都没有（旧 SQLite 里已证实）。
推理循环里非 TRT 流的锁页拷贝也丢了

Stage1 的 cudaMemcpyAsync（h_frame → d_rgb，H2D）在 stream 13 上，Stage5 的 D2H 在 stream 16 上。
重载选项下 CUPTI 只追踪到了 stream 14（TRT），stream 13/15/16 的 kernel 和 memcpy 全丢了。
结果：MEMCPY 表直接不存在，H2D/D2H = 0。
验证：我用同一条命令去掉重载选项、换成本地文件重跑，锁页立刻被正确匹配出来——


cudaHostAlloc ×11   （= 5×h_frame + 5×h_bitstream + 1，锁页分配信号 ✅）
H2D : 477.30 MB      （73 帧 × 6.2MB 全 RGB，锁页拷贝信号 ✅）
D2H :   5.86 MB      （只回传 JPEG 码流，锁页拷贝信号 ✅）
五、各场景下锁页匹配的注意点
采集场景	锁页能否被正确匹配	关键点
本地视频文件 + 简化 trace	✅ 完整	程序 0.5s 跑完，trace 短，所有事件都装得下
RTSP + 简化 trace	✅ 能采到，但时间长	程序跑 13s，trace 大；但去掉了重载选项，CUPTI 还能扛住
RTSP + 重载选项（旧命令）	❌ 丢锁页	--cuda-memory-usage + --cpuctxsw=system-wide 压垮 CUPTI，只采到 TRT 流
所以结论不是"锁页代码有问题"，而是采集配置和场景不匹配：重载选项只适合"短时间、单流、想深挖 CPU 调度"的场景；我们这个"多流多线程 + 长时间拉流"的场景，必须用精简 trace，否则 CUPTI 装不下就会丢事件。

