# all_gpu_video v4 —— 多源视频流 5 级流水线（共享 engine + N 路 pipeline + P99）

在 v3（单源）基础上扩展为**多路源并发推理**：一个设备同时跑多个视频文件 / 多路 RTSP 摄像头，并统计每路 + 聚合的吞吐与 P99 延迟。

## 1. 架构

```
┌────────────────────────────────────────────────────────────┐
│                     Supervisor（主管）                      │
│  · 加载共享 engine（一次）                                   │
│  · 为每路源 new 一个 Pipeline，各跑一个线程                   │
│  · 等全部结束 → 汇总每路 + 聚合吞吐 / P50/P90/P99/P99.9       │
└───────────────┬────────────────────────────────────────────┘
                │
   ┌────────────┼─────────────┬─────────────┐
   ▼            ▼             ▼             ▼
┌──────┐  ┌──────┐      ┌──────┐      ┌──────┐
│源 #0 │  │源 #1 │  ... │源 #N │      │      │   每路 = 一个 Pipeline 实例
│capture│ │capture│     │capture│      │      │   独立线程 / 4 条 stream / ring / 队列
│stage1 │  │stage1│      │stage1│      │      │
│stage3 │  │stage3│      │stage3│      │      │   ← 共享 ICudaEngine
│stage4 │  │stage4│      │stage4│      │      │
│stage5 │  │stage5│      │stage5│      │      │
└──────┘  └──────┘      └──────┘      └──────┘
   └──────────┴──────▲──────┴──────────┘
                     │
        ┌────────────┴────────────┐
        │  全局共享：ICudaEngine    │  加载一次，每路各建 IExecutionContext
        └─────────────────────────┘
```

单路内部（沿用 v3）：

```
采集线程 ×1（FFmpeg 内部 decode_threads 线程并行解码）→ 锁页 YUV420
   ↓ Stage1 H2D + NPP YUV→RGB + 切片
   ↓ Stage3 TensorRT 推理（8 tile 一批）
   ↓ Stage4 每 tile NMS + 聚合 + 全局 NMS
   ↓ Stage5 画框 + nvJPEG 编码 + 落盘 + 记延迟
```

**关键设计**：

- **engine 共享、context 每路一份**：`ICudaEngine` 多线程安全 → 全局加载一次（`TrtEngine`）；`IExecutionContext` 非线程安全 → 每路 `TensorRTE2E` 各自创建（各自 285MB scratch）。
- **每路独立生命周期**：一路打开失败 / 流结束只影响该路，不拖垮其它路。
- **RTSP 无缝接入**：`sources` 里填 `rtsp://` 就是流、填路径就是文件，VideoCapture 用 FFmpeg 统一处理（重连逻辑留给接真实摄像头时加）。
- **P99 打点**：采集线程记 `capture_time`，stage5 结束时算端到端延迟，汇总到每路 + 聚合分位数。

## 2. 编译

```bash
bash build.sh   # 产物 ./image_infer
```

依赖：CUDA 12.8 + TensorRT + nvJPEG + NPP(libnppicc/libnppc) + FFmpeg。

## 3. 使用

```bash
./image_infer --config config.ini
```

关键配置（config.ini）：

| 键 | 默认 | 说明 |
|---|---|---|
| `sources` | 空 | **多路源列表（逗号分隔）**，文件或 rtsp:// |
| `video_source` | "" | 单源兼容（sources 为空时回退）|
| `decode_threads` | 4 | 每路 FFmpeg 软解码内部并行线程数（0=自动）|
| `max_save_frames` | 50 | 每路最多落盘帧数 |
| `batch_size` | 8 | 每批 tile 数（8 tile = 1 帧）|
| `ring_size` | 5 | 每路 in-flight 槽位数 |

示例（3 路同文件）：

```ini
sources = /path/a.mp4, /path/b.mp4, rtsp://admin:pwd@127.0.0.1:8554/ch1
```

## 4. 输出

- `results/src_<i>/frame_XXXX.jpg`：第 i 路画框后的 JPEG 帧
- `results/src_<i>/detections.csv`：第 i 路检测结果
- 终端汇总：每路 `帧数/落盘/P50/P90/P99/P99.9` + 全源聚合延迟

## 5. 多源实测（3 路同文件）

```
[src0] 帧=500 落盘=50 | P50=46.63ms P99=73.36ms P99.9=130.40ms
[src1] 帧=500 落盘=50 | P50=45.49ms P99=66.17ms P99.9=124.55ms
[src2] 帧=500 落盘=50 | P50=45.76ms P99=70.27ms P99.9=100.07ms
====== 汇总: 总帧=1500 总落盘=150 | 聚合 P50=46.02ms P99=73.36ms ======
```

单源 ~250 img/s；3 源共享 GPU 后每路 ~100 img/s、总 ~300 img/s（GPU 利用率更高）。

## 6. 与单源 v3 的关系

v3 的 `Pipeline`（五级流水线）保持不变，只做了三件事：① 参数化（传入 `SourceConfig`）；② 引擎拆成 `TrtEngine`（共享）+ `TensorRTE2E`（每路）；③ 加 `Supervisor` 管多路 + P99。
