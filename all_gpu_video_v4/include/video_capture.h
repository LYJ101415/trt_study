#pragma once
// video_capture.h — 独立视频采集模块（多协议 → CPU 软解码 → 锁页内存 YUV420）。
//
// 职责单一：从视频源拉流，在 CPU 上软解码成 YUV420P，写入调用者提供的【锁页内存】。
// YUV→RGB 色彩转换已剥离到 pipeline 的 GPU stage1，用 NPP 在显存里完成，本模块不再做 swscale。
// 本模块只保留"离不开 CPU"的 FFmpeg 软解码部分。
//
// 支持协议（FFmpeg 统一处理）：
//   rtsp://  rtmp://  http(s)://  本地视频文件(如 /path/video.mp4)
// 无视频流时，直接传本地视频文件路径即可兜底。

#include <string>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}

class VideoCapture {
public:
    VideoCapture() = default;
    ~VideoCapture();

    // 打开视频源，成功返回 true。
    // decode_threads: FFmpeg 软解码内部并行线程数（>0 指定，0=自动）。单路流用内部
    //                 多线程即可并行解码，无需把"解封装"拆成独立线程（那样会重复读源）。
    bool open(const std::string& url, int decode_threads = 0);

    // 解码一帧，把 YUV420P 三平面按连续布局写入调用者提供的锁页内存 h_yuv（需 w*h*3/2 字节）：
    //   Y 平面: h_yuv + 0                 （w*h     字节）
    //   U 平面: h_yuv + w*h               （w*h/4   字节）
    //   V 平面: h_yuv + w*h + w*h/4       （w*h/4   字节）
    // 返回 false 表示流结束或解码错误。
    bool read(unsigned char* h_yuv, int* w, int* h);

    bool isOpened() const { return fmt_ctx_ != nullptr; }
    int  width()  const { return width_; }
    int  height() const { return height_; }
    double fps()  const { return fps_; }

private:
    AVFormatContext* fmt_ctx_ = nullptr;
    AVCodecContext* dec_ctx_ = nullptr;
    AVFrame* frame_ = nullptr;   // 解码输出（YUV420P）
    AVPacket* pkt_ = nullptr;
    int video_stream_ = -1;
    int width_ = 0, height_ = 0;
    double fps_ = 0.0;
};
