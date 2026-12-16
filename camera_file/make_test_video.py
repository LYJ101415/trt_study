# -*- coding: utf-8 -*-
"""把图片文件夹做成 H.264 测试视频（1920x1080 @ 60fps，每张图 = 1 帧）。

用法:
    python make_test_video.py <图片目录> <输出mp4>

原理:
    按文件名排序读取 *.jpg，通过 stdin 以 image2pipe 方式喂给 ffmpeg。
    等价于 make_test_video.sh 里的 -pattern_type glob
    （Windows 版 ffmpeg 不支持 glob，所以不用临时目录/文件列表）。
"""
import shutil
import subprocess
import sys
from pathlib import Path

WIDTH, HEIGHT, FPS = 1920, 1080, 60


def find_tool(name: str) -> str:
    """依次在 脚本目录 / 本地工具\\ffmpeg-*\\bin / PATH 里查找 ffmpeg、ffprobe。"""
    exe = name + (".exe" if sys.platform == "win32" else "")
    here = Path(__file__).resolve().parent
    candidates = [here / exe, *sorted((here / "本地工具").glob(f"ffmpeg-*/bin/{exe}"))]
    for path in candidates:
        if path.is_file():
            return str(path)
    found = shutil.which(name)
    if not found:
        sys.exit(f"[错误] 找不到 {exe}，请放到脚本同目录、本地工具\\ffmpeg-*\\bin 或加入 PATH")
    return found


def main() -> int:
    if len(sys.argv) != 3:
        print(f"用法: {Path(sys.argv[0]).name} <图片目录> <输出mp4>")
        return 2

    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    if not src.is_dir():
        print(f"[错误] 图片目录不存在: {src}")
        return 1
    images = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() == ".jpg")
    if not images:
        print(f"[错误] 目录中没有 *.jpg 图片: {src}")
        return 1

    ffmpeg, ffprobe = find_tool("ffmpeg"), find_tool("ffprobe")

    print(f"共 {len(images)} 张图片，开始编码 ...", flush=True)
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "image2pipe", "-framerate", str(FPS), "-i", "-",
        "-vf", f"scale={WIDTH}:{HEIGHT}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for image in images:
            proc.stdin.write(image.read_bytes())
    except BrokenPipeError:
        pass  # ffmpeg 提前退出时由下面的返回码报告
    finally:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass

    rc = proc.wait()
    if rc != 0:
        print(f"[错误] ffmpeg 编码失败（退出码 {rc}）")
        return rc

    print(f"[完成] {out}", flush=True)
    subprocess.run([
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,pix_fmt,codec_name",
        "-of", "default=noprint_wrappers=1", str(out),
    ])
    return 0


if __name__ == "__main__":
    sys.exit(main())
