# 运行以下命令查看./image_infer运行的实时GPU/CPU利用率：

# #⚠️ 先定义 SRC（多路源列表，逗号分隔）。之前漏了这行，导致 $SRC 为空。
# #   改成你自己的视频路径；单源版(v3)没有 --sources，要用 --video-source 单个URL。

SRC="/root/autodl-tmp/Data_DeepPCB_YOLO/test.mp4"

timeout 40 ./image_infer --config config.ini --video-source "$SRC" 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do
  TS=$(date +%H:%M:%S)
  GPU=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)
  CPU_TOTAL=$(top -bn1 | grep "^%Cpu" | grep -oE "[0-9.]+ us" | grep -oE "[0-9.]+")
  CPU_PROC=$(top -bn1 -p $PID | awk 'NR==8{print $9}')
  echo "$TS | GPU: $GPU | CPU总=${CPU_TOTAL}% | 本进程=${CPU_PROC}%" >> /root/my_FILE/all_gpu_video_v3/a.log
  sleep 0.2 
done 

# 各参数含义：
--SRC     定义输入源视频变量
--timeout 40	限制后续命令最多运行40秒。但“本进程的CPU核占比”会等于0,100%为一个核
--./image_infer	可执行文件路径。使用相对路径。
--config config.ini	指定模型/推理引擎配置文件。
--sources "$SRC"	指定输入视频源。双引号包裹 $SRC 是关键：防止路径中包含空格时被Shell拆分为多个参数。SRC是已经赋值的路径或路径列表，也可直接输入（不加""号），sources是配置列表理的输入源参数名。
--2>&1	将标准错误（stderr）合并到 stdout 一同写入日志文件。
--&	将整条命令放入后台执行，立即返回控制权给当前Shell，使后续的 while 循环得以并行运行。
--PID=$!	$! 是Shell特殊变量，保存最近一个后台进程的PID。将其赋值给 PID 供后续监控使用。
--TS   时间显示格式。
--GPU    统计GPU利用率 + 显存
--CPU_TOTAL    CPU 总占用（top 的 %Cpu 行）
--CPU_PROC     本进程 CPU 占用
--echo "$TS | GPU: $GPU | CPU总=${CPU_TOTAL}% | 本进程=${CPU_PROC}%" >> /root/my_FILE/all_gpu_video_v3/a.log    把终端的输出重定向添加到指定文件中，“>>"是添加，“>"是覆盖。
--sleep   间隔多长实际采集一次


