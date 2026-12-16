# -*- coding: utf-8 -*-
"""
RTSP 拉流读取、验证模块

功能:
    1. RtspCamera: 后台线程持续读流，只保留最新一帧，断线自动重连。
    2. 命令行 --test: 分层验证 RTSP 是否真正拉流成功（出帧 + 帧率 + 存图）。

用法:
    python D:\CV_FILE\camma_file\rtsp_reader.py --ip 192.168.2.68 --code APQUKP --test
    python rtsp_reader.py --ip 192.168.2.68 --code 验证码 --test --sub
    python rtsp_reader.py --ip 192.168.2.68 --code 验证码 --test --rotate cw

验证码也可以写入 C:\\Users\\<用户名>\\.hik_code 或设置环境变量 HIK_CODE，
这样就不用在命令行里明文输入。
"""
import argparse
import os
import sys
import threading
import time
from urllib.parse import quote

import cv2

# 强制 TCP 传输更稳；5 秒超时避免断网时永久卡死
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000"
)

MAIN_PATHS = [
    "/h264/ch1/main/av_stream",
    "/Streaming/Channels/101",
    "/ch1/main/av_stream",
]
SUB_PATHS = [
    "/h264/ch1/sub/av_stream",
    "/Streaming/Channels/102",
    "/ch1/sub/av_stream",
]


def build_url(ip, code, sub=False, path=None):
    """拼装 RTSP 地址。用户名固定 admin，密码为设备验证码。"""
    if path is None:
        path = SUB_PATHS[0] if sub else MAIN_PATHS[0]
    return "rtsp://admin:%s@%s:554%s" % (quote(code, safe=""), ip, path)


class RtspCamera:
    """
    后台线程读流，read() 永远只返回最新一帧。

    这样即使模型推理比视频帧慢，也只会跳帧，不会累积延迟。
    """

    def __init__(self, url, rotate=None, reconnect_delay=2.0):
        self.url = url
        self.rotate = rotate  # None / "cw" / "ccw" / "180"
        self.reconnect_delay = reconnect_delay
        self._cap = None
        self._latest = None
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._count = 0
        self._frames = 0
        self._fps_time = time.time()
        self._fps = 0.0

    # ---------- 生命周期 ----------
    def start(self):
        if self._running:
            return self
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._release()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()

    # ---------- 内部实现 ----------
    def _open(self):
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
        return None

    def _release(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._lock:
            self._latest = None

    def _apply_rotation(self, frame):
        if self.rotate == "cw":
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if self.rotate == "ccw":
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if self.rotate == "180":
            return cv2.rotate(frame, cv2.ROTATE_180)
        return frame

    def _loop(self):
        while self._running:
            if self._cap is None:
                self._cap = self._open()
                if self._cap is None:
                    time.sleep(self.reconnect_delay)
                    continue

            ok, frame = self._cap.read()
            if not ok:
                self._release()
                time.sleep(self.reconnect_delay)
                continue

            frame = self._apply_rotation(frame)
            with self._lock:
                self._latest = frame
                self._count += 1
            self._frames += 1

            now = time.time()
            if now - self._fps_time >= 2.0:
                self._fps = self._frames / (now - self._fps_time)
                self._frames = 0
                self._fps_time = now

    # ---------- 对外接口 ----------
    def read(self):
        """返回最新一帧（BGR ndarray），还没出帧或断线时返回 None。"""
        with self._lock:
            return self._latest

    @property
    def fps(self):
        return self._fps

    @property
    def frame_count(self):
        with self._lock:
            return self._count

    @property
    def opened(self):
        return self._cap is not None and self._cap.isOpened()


def get_code(cli_code):
    if cli_code:
        return cli_code.strip()
    path = os.path.join(os.path.expanduser("~"), ".hik_code")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read().strip()
    return os.environ.get("HIK_CODE", "").strip()


def test_stream(ip, code, sub, rotate, seconds, save_path):
    """依次尝试候选路径，第一个成功出帧的即视为可用。"""
    paths = SUB_PATHS if sub else MAIN_PATHS
    kind = "子码流" if sub else "主码流"

    for path in paths:
        url = build_url(ip, code, sub=sub, path=path)
        print("[..] 尝试%s路径: %s" % (kind, path))
        cam = RtspCamera(url, rotate=rotate).start()

        # 最多等 6 秒出第一帧
        first = None
        deadline = time.time() + 6.0
        while time.time() < deadline:
            first = cam.read()
            if first is not None:
                break
            time.sleep(0.05)

        if first is None:
            print("[FAIL] 6 秒内没有出帧（端口/路径/密码可能不对）")
            cam.stop()
            continue

        height, width = first.shape[:2]
        print("[OK] 已出帧: %dx%d" % (width, height))

        # 先等 2 秒让解码缓冲排空，避免把开头的突发帧算进帧率
        time.sleep(2.0)
        start_count = cam.frame_count
        t0 = time.time()
        last = first
        while time.time() - t0 < seconds:
            frame = cam.read()
            if frame is not None:
                last = frame
            time.sleep(0.01)
        elapsed = time.time() - t0
        new_frames = cam.frame_count - start_count
        real_fps = new_frames / elapsed if elapsed > 0 else 0.0

        print("[OK] 实测帧率: %.1f fps（%.1f 秒内新帧 %d 张）" % (real_fps, elapsed, new_frames))
        if save_path:
            cv2.imwrite(save_path, last)
            print("[OK] 已保存: %s" % save_path)
        cam.stop()
        return 0

    print("[FAIL] 所有候选路径均失败")
    return 1


def main():
    parser = argparse.ArgumentParser(description="RTSP 拉流测试与读取")
    parser.add_argument("--ip", help="摄像头 IP，例如 192.168.2.68")
    parser.add_argument("--code", help="设备验证码（也可写入 ~/.hik_code 或 HIK_CODE 环境变量）")
    parser.add_argument("--test", action="store_true", help="运行完整拉流验证")
    parser.add_argument("--sub", action="store_true", help="使用子码流（默认主码流）")
    parser.add_argument(
        "--rotate",
        choices=["none", "cw", "ccw", "180"],
        default="none",
        help="画面旋转：cw=顺时针90度，ccw=逆时针90度，180=翻转",
    )
    parser.add_argument("--seconds", type=float, default=5.0, help="测试采集时长（秒）")
    parser.add_argument(
        "--save",
        # default=os.path.join(os.path.expanduser("~"), "rtsp_test_frame.jpg"),
        default=r"D:\CV_FILE\camera_file\rtsp_test_frame.jpg",
        help="测试成功后保存一帧的路径",
    )
    args = parser.parse_args()

    if not args.test:
        parser.print_help()
        return 0
    if not args.ip:
        print("缺少 --ip，例如: --ip 192.168.2.68")
        return 2

    code = get_code(args.code)
    if not code:
        print("缺少验证码。请用 --code 传入，或写入 ~/.hik_code，或设置环境变量 HIK_CODE。")
        return 2

    rotate = None if args.rotate == "none" else args.rotate
    return test_stream(args.ip, code, args.sub, rotate, args.seconds, args.save)


if __name__ == "__main__":
    sys.exit(main())
