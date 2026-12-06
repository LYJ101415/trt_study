# 摄像头接入与 RTSP 拉流指南

> 适用设备：海康 / 萤石 CS-XP1-1G2WFR（2020 年产，固件 V5.3.0 build 231016）
> 适用环境：Windows 10 + Python 3.13 + OpenCV 4.12（FFmpeg 后端）
> 实测日期：2026-11-24
> 目标：先把摄像头画面稳定拉成本机 Python 可以读取的帧，后期再接 CV 模型推理。

[TOC]

---

## 0. 一页速查（本机实测结论）

| 项目 | 结果 |
|---|---|
| 本机 IP | `192.168.2.61`，网关 `192.168.2.1` |
| 摄像头 A | `192.168.2.30`，RTSP 未开启（554 关闭） |
| 摄像头 B | `192.168.2.68`，RTSP 已开启，**实测可用** |
| 主码流地址 | `rtsp://admin:<验证码>@192.168.2.68:554/h264/ch1/main/av_stream` |
| 主码流实测 | 1920×1080，稳定 15 fps |
| 子码流地址 | `rtsp://admin:<验证码>@192.168.2.68:554/h264/ch1/sub/av_stream` |
| 子码流实测 | 512×288，稳定 10 fps |
| 鉴权方式 | RTSP Digest / Basic，用户名固定 `admin` |
| 密码 | 机身标签上的 6 位设备验证码（或你改过的管理员密码） |
| 画面方向 | 本机画面整体旋转 90°，推理前需校正 |

**最简验证命令**（在 PowerShell 或 Git Bash 中）：

```bash
python D:\Desktop\rtsp_reader.py --ip 192.168.2.68 --code 你的验证码 --test
```

输出里同时看到 `分辨率`、`实测帧率`、`已保存帧`，才算真正拉流成功。

> 安全提醒：验证码等同于摄像头密码，不要发到公开群聊、不要提交到代码仓库、不要把 554/8000 端口映射到公网。

---

## 1. 第一步：检查摄像头是否存在、是否可用

判断顺序：**同网段 → 能找到设备 → 端口开放 → 能鉴权 → 能出帧**。
只查到 IP 不算可用，必须一路走到"能出帧"。

### 1.1 确认电脑和摄像头在同一网段

Windows 打开 PowerShell 或 CMD：

```bat
ipconfig
```

找到你正在使用的网卡（本机是"以太网"）：

```text
IPv4 地址 . . . . . . . . . . . . : 192.168.2.61
子网掩码  . . . . . . . . . . . . : 255.255.255.0
默认网关. . . . . . . . . . . . . : 192.168.2.1
```

结论：本机在 `192.168.2.0/24`。摄像头的 IP 也必须是 `192.168.2.x`。
如果摄像头在别的网段（比如 `192.168.1.x`），先把它改成同网段，或者把电脑接到同一个路由器下。

### 1.2 用 ARP 表快速找设备

```bat
arp -a
```

海康设备的 MAC 地址常见前缀（OUI）：`58-50-ED`、`44-19-B6`、`4C-BD-8F`、`BC-AD-28`、`C0-56-E3` 等。
本机实测：

```text
192.168.2.30   58-50-ed-81-03-84
192.168.2.68   58-50-ed-82-0b-ad
```

两台都是海康设备。ARP 表只能看到"最近通信过"的设备，没出现不代表设备不存在，所以还要做下一步。

### 1.3 用 SADP 组播发现（最可靠，推荐）

海康私有发现协议：向组播地址 `239.255.255.250` 的 UDP `37020` 端口发一段 XML 探测包，设备会单播回复自己的型号、序列号、IP、掩码、网关、端口、固件版本、是否激活。

运行附带脚本：

```bat
python D:\Desktop\camera_check.py --discover
```

正常输出示例（本机实测）：

```text
=== 发现设备 192.168.2.30 ===
  型号        : CS-XP1-1G2WFR
  序列号      : CS-XP1-1G2WFR0120200429CCCHE35781273
  IPv4        : 192.168.2.30 / 255.255.255.0
  网关        : 192.168.2.1
  命令端口    : 8000
  HTTP 端口   : 80
  固件        : V5.3.0build 231016
  已激活      : true
  DHCP        : true
  EZVIZ       : true
```

判断标准：

- 收到 `<ProbeMatch>`：设备在线且支持海康协议。
- `<Activated>true</Activated>`：设备已激活（正常使用状态）。
- 记下 `IPv4Address` 和 `CommandPort`，后面要用。

### 1.4 端口扫描：到底开了哪些服务

用脚本扫描常用端口：

```bat
python D:\Desktop\camera_check.py --scan 192.168.2.30 192.168.2.68
```

各端口含义：

| 端口 | 用途 | 说明 |
|---|---|---|
| 80 | HTTP 网页 / ISAPI | 很多消费级机型默认关闭 |
| 443 | HTTPS | 同上 |
| 554 | RTSP 拉流 | **做 CV 推理最需要的端口** |
| 8554 | 备用 RTSP | 少数固件使用 |
| 8000 | 海康私有 SDK | 能用 HCNetSDK 拉流，但代码复杂 |

本机实测（开启 RTSP 前 / 后）：

```text
开启前：192.168.2.30 仅 8000 开放
        192.168.2.68 仅 8000 开放
开启后：192.168.2.68 的 554 开放
        192.168.2.30 的 554 仍关闭（那台没开开关）
```

结论：
- 只有 8000 开放 → 设备在线，但 RTSP 没开，需要去萤石 App 打开。
- 554 开放 → 可以进入第 2 步拉流。
- 所有端口都不通 → 检查 WiFi、路由器是否开了"AP 隔离"、IP 是否正确。

### 1.5 ONVIF 探测（可选）

向 `239.255.255.250:3702` 发 WS-Discovery，可以判断是否支持 ONVIF。
本机两台设备都**没有**响应，但这不影响 RTSP 使用——ONVIF 和 RTSP 是两套独立服务。

---

## 2. 第二步：接入摄像头并验证拉流成功

### 2.1 在萤石 App 中打开 RTSP（关键一步）

萤石新固件默认**关闭** RTSP，固件升级后还可能被重置为关闭。操作步骤：

1. 手机连接**与摄像头相同的 WiFi**；
2. 打开「萤石云视频」App；
3. 进入：**我的 → 工具 → 局域网设备预览**；
4. 找到摄像头，点进去 → 右上角/更多 → **更多设置**；
5. 找到 **本地服务开关**，把 **RTSP** 打开（有 **HIK-SDK** 也一并打开）；
6. 保存后返回，重新进入确认开关仍为打开状态。

每台摄像头要**单独设置**一次。本机只开了 `192.168.2.68` 那台。

### 2.2 RTSP 地址格式

用户名固定 `admin`，密码是设备验证码：

```text
主码流  rtsp://admin:验证码@192.168.2.68:554/h264/ch1/main/av_stream
子码流  rtsp://admin:验证码@192.168.2.68:554/h264/ch1/sub/av_stream
```

如果上面的路径不通，按顺序尝试海康/萤石的其他常见路径：

```text
/h264/ch1/main/av_stream      ← 本机实测可用
/h264/ch1/sub/av_stream       ← 本机实测可用
/Streaming/Channels/101       ← 海康 NVR 常用
/Streaming/Channels/102
/ch1/main/av_stream           ← 部分萤石固件
/ch1/sub/av_stream
```

验证码在哪里找：

- 摄像头机身/包装标签上印的 **6 位验证码**；
- 或萤石 App：设备设置 → 设备信息 → 验证码；
- 如果你改过管理员密码，用改后的密码。

### 2.3 分层验证：什么叫"真的拉流成功"

不要只看 `cap.isOpened()`。按下面 6 层逐级确认：

| 层级 | 检查内容 | 成功标志 |
|---|---|---|
| 1 | TCP 554 端口 | 能 connect |
| 2 | RTSP OPTIONS | 返回 `RTSP/1.0 200 OK` |
| 3 | RTSP DESCRIBE | 无密码返回 `401`（正常，说明要鉴权）；带密码返回 `200 OK` + SDP |
| 4 | OpenCV 打开 | `cap.isOpened() == True` |
| 5 | 读取帧 | `ok, frame = cap.read()` 且 `ok == True`，`frame.shape` 符合预期 |
| 6 | 连续读取 + 存图 | 连续读 30 帧不报错，保存一帧 JPG 能正常打开 |

**只有第 5、6 层都通过，才算真正拉流成功。**

脚本已经把这些检查封装好了：

```bat
python D:\Desktop\rtsp_reader.py --ip 192.168.2.68 --code 你的验证码 --test
```

正常输出（本机实测）：

```text
[..] 尝试主码流路径: /h264/ch1/main/av_stream
[OK] 已出帧: 1920x1080
[OK] 实测帧率: 15.0 fps（4.0 秒内新帧 60 张）
[OK] 已保存: C:\Users\MyPC\rtsp_test_frame.jpg
```

### 2.4 常见问题对照表

| 现象 / 报错 | 可能原因 | 处理 |
|---|---|---|
| `WinError 10061 连接被拒绝` | 554 没开 / RTSP 开关没开 / IP 错 | 回 App 打开 RTSP，重新扫端口 |
| `401 Unauthorized` | 验证码或密码错误 | 核对机身标签；注意大小写 |
| 连接超时 | WiFi 信号差、路由器 AP 隔离、防火墙 | 换 5G WiFi、关闭 AP 隔离 |
| `isOpened()` 为 True 但 `read()` 失败 | RTSP 路径错 / 码流不存在 / 编码不支持 | 换路径；先用主码流 |
| 画面花屏、卡顿 | WiFi 丢包、UDP 传输 | 强制 TCP：脚本默认已用 `rtsp_transport;tcp` |
| 延迟越来越大 | 没有丢弃旧帧，缓冲堆积 | 用第 3 节的"后台线程 + 只取最新帧" |
| 画面方向不对 | 摄像头安装方向 | 用 `--rotate cw` / `--rotate ccw` 校正 |

### 2.5 手动验证（不依赖脚本，便于排错）

```python
import cv2

url = "rtsp://admin:验证码@192.168.2.68:554/h264/ch1/main/av_stream"
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
print("打开:", cap.isOpened())

ok, frame = cap.read()
print("读帧:", ok, None if frame is None else frame.shape)

if ok:
    cv2.imwrite("test.jpg", frame)
cap.release()
```

---

## 3. 第三步：拉流读取，为模型推理做准备

本阶段**只做到稳定拿帧**，不接模型。模型推理后期在标注的位置接入。

### 3.1 最简同步读取（只适合验证，不建议正式使用）

```python
import cv2

cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    # frame 是 BGR 格式的 numpy 数组，可直接给 OpenCV/模型
cap.release()
```

问题：模型推理一帧如果超过 66ms（15fps），OpenCV 内部缓冲会越积越多，你读到的是几秒前的画面，越跑越延迟。

### 3.2 正式方案：后台线程持续读，只保留最新一帧

思路：

- 一个线程只负责 `cap.read()`，读完就覆盖 `latest_frame`；
- 推理线程每次只取 `latest_frame`；
- 旧帧直接丢弃——**宁可丢帧，不要延迟**；
- 断流自动重连。

这种做法下，推理速度慢只会导致"跳帧"，不会导致"延迟累积"。

### 3.3 直接使用 `rtsp_reader.py`

脚本里已经实现好 `RtspCamera` 类，支持：

- 后台线程读取；
- 只取最新帧；
- 断线自动重连；
- 画面旋转校正（`cw` / `ccw` / `180`）；
- 帧率统计；
- 主/子码流切换。

**最小用法：**

```python
from rtsp_reader import RtspCamera, build_url

url = build_url("192.168.2.68", "你的验证码", sub=False)
cam = RtspCamera(url, rotate="cw")   # 本机画面旋转了 90°，先试 cw，不对再换 ccw
cam.start()

while True:
    frame = cam.read()
    if frame is None:
        continue                    # 还没出帧或正在重连
    # ===== 后期在这里接入模型 =====
    # results = model(frame)
    # ============================
    pass

# cam.stop()
```

**运行测试（验证读取环节）：**

```bat
python D:\Desktop\rtsp_reader.py --ip 192.168.2.68 --code 你的验证码 --test
python D:\Desktop\rtsp_reader.py --ip 192.168.2.68 --code 你的验证码 --test --sub
python D:\Desktop\rtsp_reader.py --ip 192.168.2.68 --code 你的验证码 --test --rotate cw
```

**读取环节的完成标准：**

- `cam.read()` 能持续返回非 `None` 的帧；
- 帧尺寸稳定（主码流 1920×1080，子码流 512×288）；
- `cam.fps` 稳定在 10～15；
- 画面内容正确、方向正确；
- 拔掉 WiFi 再恢复，能自动重连。

### 3.4 参数与选型建议

| 场景 | 建议 |
|---|---|
| 目标检测 / 识别 | 主码流 1080p，15fps，推理前 resize 到模型输入尺寸（如 640×640） |
| 只做运动检测 / 预览 | 子码流 512×288，带宽低 |
| 网络不稳 | 脚本默认 TCP（`rtsp_transport;tcp`），比 UDP 稳 |
| 画面旋转 | 先 `cv2.rotate` 再 resize，避免框坐标换算错误 |
| 多路摄像头 | 每路一个 `RtspCamera` 实例，不要多个线程读同一个 `VideoCapture` |

带宽参考：1080p@15fps 的 H.264 主码流大约 2～4 Mbps，普通 2.4G WiFi 可以承载 1～2 路；多路建议用 5G WiFi 或有线。

### 3.5 后期接入模型的位置

在 `rtsp_reader.py` 的使用示例里，`# ===== 后期在这里接入模型 =====` 处：

```python
frame = cam.read()
if frame is None:
    continue

# 1) OpenCV 是 BGR；多数模型要 RGB
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# 2) resize 到模型输入尺寸
inp = cv2.resize(rgb, (640, 640))

# 3) 推理
# results = model(inp)

# 4) 画框时注意：坐标要按原图尺寸缩放回去
```

---

## 4. 本机实测记录（2026-11-24）

### 4.1 SADP 发现结果

| 字段 | 设备 A | 设备 B |
|---|---|---|
| IP | 192.168.2.30 | 192.168.2.68 |
| 型号 | CS-XP1-1G2WFR | CS-XP1-1G2WFR |
| 序列号 | ...2020**0429**... | ...2020**0509**... |
| MAC | 58-50-ed-81-03-84 | 58-50-ed-82-0b-ad |
| 固件 | V5.3.0 build 231016 | V5.3.0 build 231016 |
| 命令端口 | 8000 | 8000 |
| 已激活 | true | true |

### 4.2 端口与拉流结果

| 检查项 | 192.168.2.30 | 192.168.2.68 |
|---|---|---|
| 554 RTSP | 关闭 | **开放** |
| RTSP OPTIONS | — | `200 OK` |
| DESCRIBE 无密码 | — | `401 Unauthorized`（正常） |
| 主码流 | — | `1920×1080`，稳定 15.0 fps |
| 子码流 | — | `512×288`，稳定 10.0 fps |
| 画面 | — | 正常，整体旋转 90° |

### 4.3 本机软件环境

```text
Python 3.13（D:\anaconda_1）
OpenCV 4.12.0，FFMPEG: YES（prebuilt）
numpy 2.1.3
```

---

## 5. 安全与维护

1. **验证码不要外传**，不要写进公开文档、Git 仓库、聊天记录。
2. 不要把路由器的 554 / 8000 端口映射到公网；只在内网使用。
3. 摄像头建议放在独立 WiFi / 访客网络，和办公电脑隔离。
4. 萤石固件升级后，RTSP 开关可能被重置——升级后重新检查 554 端口。
5. 摄像头 IP 变化（DHCP）时，重新运行 `camera_check.py --discover` 获取新 IP；建议在路由器里给摄像头绑定静态 IP。
6. 老设备固件安全性有限，不要在摄像头画面里出现敏感信息。

---

## 6. 文件清单

| 文件 | 用途 |
|---|---|
| `D:\Desktop\摄像头接入与RTSP拉流指南.md` | 本文档源文件 |
| `D:\Desktop\摄像头接入与RTSP拉流指南.html` | 双击即可阅读的网页版 |
| `D:\Desktop\camera_check.py` | 第 1 步：SADP 发现 + 端口扫描 |
| `D:\Desktop\rtsp_reader.py` | 第 2、3 步：RTSP 测试 + 后台线程读帧类 |

---

## 附录 A：SADP 协议最小说明

- 组播地址：`239.255.255.250`
- 端口：`UDP 37020`
- 探测包：

```xml
<?xml version="1.0" encoding="utf-8"?>
<Probe>
  <Uuid>任意 UUID</Uuid>
  <Types>inquiry</Types>
</Probe>
```

- 设备回复 `<ProbeMatch>`，包含 `DeviceDescription`（型号）、`DeviceSN`、`IPv4Address`、`CommandPort`、`SoftwareVersion`、`Activated` 等字段。
- 这也是海康 SADP 工具和 iVMS-4200 搜索设备的原理。

## 附录 B：常用命令速查

```bat
:: 看本机 IP
ipconfig

:: 看 ARP 表
arp -a

:: 发现海康设备
python D:\Desktop\camera_check.py --discover

:: 扫描端口
python D:\Desktop\camera_check.py --scan 192.168.2.68

:: 测试主码流
python D:\Desktop\rtsp_reader.py --ip 192.168.2.68 --code 你的验证码 --test

:: 测试子码流
python D:\Desktop\rtsp_reader.py --ip 192.168.2.68 --code 你的验证码 --test --sub

:: 测试并旋转画面
python D:\Desktop\rtsp_reader.py --ip 192.168.2.68 --code 你的验证码 --test --rotate cw
```

# 怎么推流入公网：
## 远程服务器上操作：
方法一：AutoDL 学术加速（最省事，本机已验证有效）
① 开启学术加速（只加速 github/huggingface，用完可开新终端取消）
source /etc/network_turbo

② 下载 frp 云端 Linux 版
wget https://github.com/fatedier/frp/releases/download/v0.72.0/frp_0.72.0_linux_amd64.tar.gz

③ 解压
tar -xzf frp_0.72.0_linux_amd64.tar.gz
cd frp_0.72.0_linux_amd64

④ 用之前写好的配置启动 frps
./frps -c /root/my_FILE/camana_file/frps.toml

方法二：GitHub 镜像（不用网络代理，直接加 ghproxy.com/ 前缀）

国内镜像加速，下载链接前面加这个前缀即可
wget https://ghproxy.com/https://github.com/fatedier/frp/releases/download/v0.72.0/frp_0.72.0_linux_amd64.tar.gz
如果 ghproxy.com 失效，可换这几个镜像前缀（原理一样）：

https://gh.ddlc.top/
https://mirror.ghproxy.com/
https://gh-proxy.com/

方法三：aria2 多线程下载（配合上面任一方法，更快）

apt install -y aria2

先开启学术加速，再用 aria2 16 线程下载
source /etc/network_turbo
aria2c -x16 -s16 -o frp.tar.gz \
  https://github.com/fatedier/frp/releases/download/v0.72.0/frp_0.72.0_linux_amd64.tar.gz

## 本地 Windows 机器（frpc.exe）怎么操作：
你办公室那台电脑如果也下 GitHub 慢，两个办法：

办法 A：Windows 浏览器直接访问镜像链接下载：
https://ghproxy.com/https://github.com/fatedier/frp/releases/download/v0.72.0/frp_0.72.0_windows_amd64.zip

办法 B：先在云端（有加速）下好 Windows 版，再用 AutoDL 网页/scp 传回本地：
source /etc/network_turbo
wget https://github.com/fatedier/frp/releases/download/v0.72.0/frp_0.72.0_windows_amd64.zip

然后 scp 或 AutoDL 网页下载到本地解压
Expand-Archive -Path "D:\CV_FILE\camma_file\frp_0.72.0_windows_amd64.zip" -DestinationPath "D:\CV_FILE\camma_file\" -Force

## 具体操作：
1. 远程服务器上进入解压缩后的文件夹： 
cd /root/my_FILE/camana_file/frp_0.72.0_linux_amd64
运行：./frps -c frps.toml   -->>开始监视

2. 本地用CMD新开一个服务器窗口，在Vscode终端运行： ./frpc -c frpc.toml  

新开终端加-CNG的这条命令的意思是：把云端的 7000 端口，映射到本地机器的 127.0.0.1:7000。于是 frpc 连 127.0.0.1:7000 就等于连到了云端 frps，服务器没有公网IP）：
ssh -CNg -L 7000:127.0.0.1:7000 root@connect.nmb2.seetacloud.com -p 11337
  （ssh -p 11337 root@connect.nmb2.seetacloud.com）

3. 在远程服务器上即可采集视频：
验证拉流成功（会出帧 + 帧率 + 存一帧图）
cd /root/my_FILE/camana_file
python3 rtsp_reader.py --ip 127.0.0.1 --port 8554 --code APQUKP --test

4. 另开一个终端就能跑其它命令了（AutoDL 网页的 JupyterLab 里可以开多个 Terminal）：

但更推荐的是：把 frps 放到后台常驻，这样它就不占终端了，而且关掉网页也不断。给你两种做法。

做法一（最简单）：nohup 后台运行
在当前被占用的终端里先 Ctrl + C 停掉 frps，然后这样启动：
cd /root/my_FILE/camana_file/frp_0.72.0_linux_amd64
nohup ./frps -c /root/my_FILE/camana_file/frps.toml > frps.log 2>&1 &

这样 frps 就在后台跑了，终端立刻空出来，你可以继续用它。查看是否在跑：
ps aux | grep frps | grep -v grep

看日志：
tail -f /root/my_FILE/camana_file/frp_0.72.0_linux_amd64/frps.log

做法二（更规范）：用 tmux 单独挂一个会话
装 tmux（如果没装）： apt install -y tmux

新建一个叫 frps 的会话并运行
tmux new -s frps
./frps -c /root/my_FILE/camana_file/frps.toml

然后按 Ctrl+B，再按 D 键 —— 脱离会话（frps 继续后台跑）

以后要回来看 frps： tmux attach -t frps

总结：只是临时跑其它命令 → 另开一个终端就行；
想让 frps 常驻不占终端 → 用 nohup ... &（简单）或 tmux（更规范）。
提醒：frpc（你本地办公室那台电脑上的）也是同理，如果它在 Windows 的 cmd 窗口里跑也会占着，别关那个窗口——或者同样用后台方式跑。

怎么关闭在后台跑的进程：
1. 查询：ps aux | grep frps | grep -v grep
2. 停止进程：kill 3787
3. 备选方式：强制终止（仅当 kill 无效时）： kill -9 3787  
