# nvtx、P99埋点处

埋点类别	位置数量	是否必须去除	说明
① NVTX 打点 NvtxScopedRange	11 处（5 处 pipeline + 4 处 video_capture + 头文件）	不必去除	NVTX 3 header-only，无 profiler 时是 ~纳秒级 no-op，可留生产（还能在线抓 profile 不用重编译）
② P99 时间戳 capture_time / steady_clock::now()	4 处	不必去除	now() 约 20~50ns ×2/帧，可忽略，留着能做在线延迟监控
③ latencies_ms_ 无界 vector	1 处	⚠️ 必须改造	每帧 push 一个 double，长时间运行内存一直涨（100 万帧=8MB，1 亿帧=800MB）——这是唯一真正的生产隐患
④ 延迟 CSV 落盘	1 处	建议去除/gate	文件 I/O，只分析用，生产不该写
一句话：NVTX 和 P99 时间戳都能留；真正要动的是 ③（换固定大小直方图，防内存涨）和 ④（加开关/去掉）。

标记完成。已在代码里用 【生产部署标记 ①~④】 块注释标注了 4 处关键位置：

标记	位置	生产处理
① NVTX 打点	include/nvtx_scope.h	可留（~纳秒级 no-op，保留能在线抓 profile；要极致干净可 #ifdef ENABLE_NVTX gate）
② P99 时间戳	src/pipeline.cpp:434	可留（now() 每帧 20~50ns）
③ 无界延迟 vector	include/pipeline.h	⚠️ 必须改造（改成固定大小直方图，防内存涨）
④ 延迟 CSV 落盘	src/supervisor.cpp	建议去除/gate（分析专用 I/O）
部署前的最终动作清单
必须做：把 latencies_ms_ 无界 vector 改成固定大小流式直方图（例如 4096 桶），否则长时间运行内存持续增长——这是唯一的生产级 bug。
建议做：CSV 落盘加个 --dump-latency 开关，默认关闭。
可不做：NVTX 打点和时间戳留着，零风险且有用（除非你要一个"零埋点"的 release 构建，那用 #ifdef ENABLE_NVTX 包一下即可）。
一句话：分析埋点不是"生产前必须全部拆除"——NVTX 和延迟打点是工业上常驻生产的好东西；真正要处理的只有"无界 vector 内存涨"这一处，以及"分析用 CSV 落盘"这一处建议加开关。