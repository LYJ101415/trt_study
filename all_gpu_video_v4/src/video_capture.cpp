#include "video_capture.h" 

#include <cstdio>
#include <cstring>

#include "nvtx_scope.h" // 提供 NVTX（NVIDIA Tools Extension）的 RAII 风格 C++ 封装类 NvtxScopedRange，用于在 NVIDIA Nsight Systems 等 Profiler 中标记代码执行区间。

bool VideoCapture::open(const std::string& url, int decode_threads) {
    // ① 打开输入（RTSP 强制 TCP + 5 秒超时，避免断流卡死）
    // AVDictionary* opts = nullptr;：创建一个空的选项字典，用于向 demuxer 传递私有参数。
    // av_dict_set(&opts, "rtsp_transport", "tcp", 0);：设置 RTSP 传输方式为 TCP。检索资料确认这是 RTSP 拉流的“第一重要参数”，
    // 默认一般优先尝试 TCP 再回退 UDP；用 TCP（RTP over TCP interleaved）可避免 UDP 在弱网/WiFi 下丢包导致的花屏。
    // av_dict_set(&opts, "stimeout", "5000000", 0);：设置 socket I/O 超时。检索资料明确 stimeout 是 RTSP 专用选项，单位为微秒，
    // 因此 5000000 = 5 秒。注意它与 HTTP/UDP 用的 timeout（单位毫秒/秒）不同——这正是注释里“避免断流卡死”的机制来源。
    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "rtsp_transport", "tcp", 0);
    av_dict_set(&opts, "stimeout", "5000000", 0);

    // vformat_open_input(...)：按 URL 协议自动选择 demuxer 并打开输入。第三个参数传 nullptr 表示让 FFmpeg 自动探测格式；第四个参数传入 &opts，
    // FFmpeg 会消费其中被识别的选项。该调用本身是阻塞的（检索资料确认），靠前面的 stimeout 兜底防止永久挂起。
    // 失败时先 av_dict_free(&opts) 释放未被消费的残留选项，再打印错误、返回 false。
    // 成功后再次 av_dict_free(&opts)：无论成功与否都必须释放字典，否则内存泄漏。
    if (avformat_open_input(&fmt_ctx_, url.c_str(), nullptr, &opts) < 0) {
        av_dict_free(&opts);
        std::fprintf(stderr, "[capture] avformat_open_input 失败: %s\n", url.c_str());
        return false;
    }
    av_dict_free(&opts);

    // avformat_find_stream_info(...)：读取若干数据包以填充流信息（编码类型、宽高、帧率等）。检索资料指出，对于无头部信息的格式（如裸 H.264/FLV）或网络流，
    // 这一步是必需的；它会采样最多 max_analyze_duration（默认约 5 秒）的数据。对本地文件很快，对网络流可能耗时较长。失败则报错返回。
    if (avformat_find_stream_info(fmt_ctx_, nullptr) < 0) {
        std::fprintf(stderr, "[capture] avformat_find_stream_info 失败\n");
        return false;
    }

    // ② 找视频流: 遍历 fmt_ctx_->nb_streams 条流，检查每条流的 codecpar->codec_type 是否为 AVMEDIA_TYPE_VIDEO，找到第一个即记录索引到 video_stream_ 并跳出。
    // 若循环结束仍未赋值（即 video_stream_ < 0，依赖成员初始化为负值），说明源里没有视频轨，报错返回。
    for (unsigned i = 0; i < fmt_ctx_->nb_streams; ++i) {
        if (fmt_ctx_->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            video_stream_ = (int)i;
            break;
        }
    }
    if (video_stream_ < 0) { std::fprintf(stderr, "[capture] 无视频流\n"); return false; }

    // ③ 软件 H.264 解码器（纯 CPU，不依赖 NVDEC 硬件）
    // avcodec_find_decoder(AV_CODEC_ID_H264)：按 ID 查找 H.264 解码器实例。检索资料确认这是标准范式的第一步，且不指定硬件时拿到的是 libavcodec 内置的 CPU 软解码器。找不到则报错返回。
    const AVCodec* dec = avcodec_find_decoder(AV_CODEC_ID_H264);
    if (!dec) { std::fprintf(stderr, "[capture] 找不到 H.264 解码器\n"); return false; }

    // avcodec_alloc_context3(dec)：基于该解码器分配一个运行时上下文 AVCodecContext。
    // avcodec_parameters_to_context(...)：把第②步探测到的静态码流参数拷贝进上下文。
    // 检索资料的伪代码显示它复制 width/height/format/codec_id/profile/level 等关键字段，
    // 并重新分配一份 extradata（SPS/PPS）附加 AV_INPUT_BUFFER_PADDING_SIZE 填充字节——这是后续解码能正确初始化所必需的。
    dec_ctx_ = avcodec_alloc_context3(dec);
    avcodec_parameters_to_context(dec_ctx_, fmt_ctx_->streams[video_stream_]->codecpar);

    // 多线程软解码：FFmpeg 内部 frame 级并行（H.264 支持），加速 CPU 解码瓶颈。
    // 单路流用内部多线程即可，无需把"解封装"拆成独立线程（那会导致重复读源）。
    // 仅当传入线程数 > 0 时启用多线程软解。thread_count 设定并行任务数；thread_type 选 FF_THREAD_FRAME（帧级并行）。
    // 检索资料确认 FFmpeg 提供 Frame-level 与 Slice-level 两种并行模式，且对 H.264 而言：大多数视频一帧只有一个 slice，
    // 此时 slice 级并行实际只有单线程工作，故 frame 级更通用——这与注释一致。
    // ⚠️ 重要副作用（检索资料明确）：FF_THREAD_FRAME 会使每线程解码延迟增加一帧，输出顺序需正确处理帧间依赖。
    // 这意味着解码存在流水线缓冲，不适合要求“未来帧不可用”的场景；这也是前文 profiler 中 Max 抖动（I 帧计算量大）的根源之一。
    if (decode_threads > 0) {
        dec_ctx_->thread_count = decode_threads;
        dec_ctx_->thread_type = FF_THREAD_FRAME;   // H.264 用 frame 级并行（比 slice 更通用）
    }

    // avcodec_open2(...)：真正打开解码器并应用上面设置的线程参数。第三个参数为 nullptr 表示不传额外选项。失败则报错返回。
    if (avcodec_open2(dec_ctx_, dec, nullptr) < 0) {
        std::fprintf(stderr, "[capture] 打开软件解码器失败\n");
        return false;
    }

    // 提取元数据与分配缓冲区:
    // 从已打开的解码上下文取分辨率。av_q2d(...) 把有理数分数帧率转为 double。这里用的是 avg_frame_rate；
    // 检索资料提到 MPEG-2 repeat frame 等模式下真实帧率需由 find_stream_info 计算，而部分流可能未携带有效平均帧率。
    // 兜底逻辑：若解析出的 fps ≤ 0（常见于实时流缺省元数据），强制设为 25.0，避免下游除零或时间戳错乱
    width_ = dec_ctx_->width;
    height_ = dec_ctx_->height;
    fps_ = av_q2d(fmt_ctx_->streams[video_stream_]->avg_frame_rate);
    if (fps_ <= 0) fps_ = 25.0;

    // 分别分配输出帧容器 AVFrame 与输入包容器 AVPacket，供后续 send_packet/receive_frame 循环复用。检索资料的标准流程正是 send→receive 的新式 API。
    frame_ = av_frame_alloc();
    pkt_ = av_packet_alloc();

    std::fprintf(stdout, "[capture] 已打开 %dx%d (fps=%.1f, CPU 软解码→YUV420, 解码线程=%d)\n",
                 width_, height_, fps_, decode_threads > 0 ? decode_threads : 0);
    return true;
}

bool VideoCapture::read(unsigned char* h_yuv, int* w, int* h) {
    // 参数校验：首先检查解码上下文 dec_ctx_ 是否有效。若未初始化或已释放，直接返回 false，防止空指针崩溃。
    // EOF 标记：eof_flushed 用于记录是否已进入“排空模式”。这是处理 B 帧重排序缓冲（Reordering Buffer）的关键标志位，避免在流结束时丢失最后几帧缓存数据。
    if (!dec_ctx_) return false;
    bool eof_flushed = false;   // 是否已向解码器发送 flush 空包（排空 B 帧重排缓冲，避免丢最后几帧）

    while (true) {
        int ret;
        // NVTX 标记：使用 RAII 风格的 NvtxScopedRange 包裹 API 调用，确保即使异常退出也能正确闭合 Profiler 区间。标记名为 decode:receive_frame。
        // 优先取帧：FFmpeg 新式 API (send_packet/receive_frame) 要求先尝试接收。因为解码器内部可能有缓冲帧（尤其是开启 FF_THREAD_FRAME 或存在 B 帧时），必须先消费掉这些帧才能继续送入新包，否则会返回 AVERROR(EAGAIN)。
        // 性能含义：此调用通常极快（微秒级），因为它只是从内部队列拷贝指针或引用。真正的 CPU 密集解码发生在后续的 send_packet 中。这解释了为何 Profiler 中 receive_frame 耗时远小于 send_packet。
        {
            // NVTX(埋点1）。
            NvtxScopedRange r("decode:receive_frame");   // 从解码器缓冲取出已解码帧（很快，真解码在 send_packet）
            ret = avcodec_receive_frame(dec_ctx_, frame_);
        }
        if (ret == 0) {
            const int W = frame_->width, H = frame_->height;

            // 把 YUV420P 三平面拷到锁页内存的连续布局：
            // [ Y (W*H) | U (W/2*H/2) | V (W/2*H/2) ]
            // 逐行拷贝是因为 FFmpeg 的 linesize 可能带 SIMD 对齐 padding，大于实际有效宽度。
            // 因此不能整块 memcpy，必须逐行拷贝有效宽度 W。
            {
                // NVTX(埋点2）。
                NvtxScopedRange r("decode:yuv_copy");   // YUV 三平面拷到锁页内存
                for (int y = 0; y < H; ++y)
                    std::memcpy(h_yuv + (size_t)y * W,
                                frame_->data[0] + (size_t)y * frame_->linesize[0], W);

                unsigned char* u_dst = h_yuv + (size_t)W * H;
                for (int y = 0; y < H / 2; ++y)
                    std::memcpy(u_dst + (size_t)y * (W / 2),
                                frame_->data[1] + (size_t)y * frame_->linesize[1], W / 2);

                unsigned char* v_dst = u_dst + (size_t)(W / 2) * (H / 2);
                for (int y = 0; y < H / 2; ++y)
                    std::memcpy(v_dst + (size_t)y * (W / 2),
                                frame_->data[2] + (size_t)y * frame_->linesize[2], W / 2);
            }

            *w = W;
            *h = H;
            return true;
        }
        // EAGAIN 语义：表示解码器内部缓冲已空，需要喂入新数据包才能产出下一帧。
        // 解封装 Profiling：av_read_frame 包含网络 I/O（RTSP TCP 读取）+ 容器解析。
        // 其耗时波动大（Min 2μs vs Max 18ms）正反映了网络抖动或关键帧解析开销。
        if (ret == AVERROR(EAGAIN)) {
            // 需要更多输入
            int rdr;
            {
                // NVTX(埋点3）。
                NvtxScopedRange r("decode:av_read_frame");   // 解封装/读包
                rdr = av_read_frame(fmt_ctx_, pkt_);
            }
            // EOF 处理：Drain 模式排空缓冲:B 帧重排延迟：H.264 编码中 B 帧导致解码顺序 ≠ 显示顺序。
            // 解码器内部会缓存若干帧以重排序。当 av_read_frame 返回 EOF 时，这些缓存帧尚未输出。
            // Drain 机制：根据 FFmpeg 官方文档，必须向 avcodec_send_packet 传入 nullptr 来通知解码器进入排空模式。
            // 之后持续调用 receive_frame 直到返回 AVERROR_EOF，才能拿到所有剩余帧。
            // 防死循环：eof_flushed 标志确保 NULL 包只发一次。若不加此标志，每次 EAGAIN 都会重发 NULL 包，可能导致未定义行为或无限循环。
            if (rdr < 0) {
                // EOF：不能直接 return，解码器内部可能还缓存着 has_b_frames 帧（B 帧重排延迟）。
                // 先 send 空包进入 drain 模式，再继续 receive 排空缓存帧，否则丢最后几帧。
                if (!eof_flushed) {
                    avcodec_send_packet(dec_ctx_, nullptr);
                    eof_flushed = true;
                    continue;
                }
                return false;   // 已排空，真正流结束
            }
            // 6. 视频包过滤与解码提交:
            // 流索引过滤：RTSP 流常含音频、字幕等多路流。仅将视频流索引匹配的包送入解码器，其余丢弃。
            // send_packet 是真正瓶颈：此调用触发 CPU 软解码（包括熵解码、IDCT、运动补偿等）。Profiler 中 Max=18ms 即发生在此处，对应 I 帧解码或线程同步等待。
            // 及时 unref：av_packet_unref(pkt_) 释放包内数据引用计数。必须在 send_packet 后立即调用，否则内存泄漏。注意 send_packet 内部会拷贝/引用包数据，unref 不影响解码器已持有的副本。
            if (pkt_->stream_index == video_stream_) {
                // NVTX(埋点4）。
                NvtxScopedRange r("decode:send_packet");   // 真正的 H.264 解码在这里（CPU 侧最重）
                avcodec_send_packet(dec_ctx_, pkt_);
            }
            av_packet_unref(pkt_);
            continue;
        }
        // 除 0（成功）、EAGAIN（需输入）、AVERROR_EOF（结束）外，其他返回值均视为致命错误，直接返回 false。
        // 生产环境建议此处打印 av_err2str(ret) 以便排查。
        return false;   // 解码错误
    }
}

VideoCapture::~VideoCapture() {
    if (frame_) av_frame_free(&frame_);
    if (pkt_) av_packet_free(&pkt_);
    if (dec_ctx_) avcodec_free_context(&dec_ctx_);
    if (fmt_ctx_) avformat_close_input(&fmt_ctx_);
}

/*
潜在风险点
avcodec_send_packet 返回值未检查：当前代码忽略了 send_packet 的返回值。若解码器内部缓冲满（虽罕见但可能），应再次调用 receive_frame 而非继续 read_frame，否则可能丢包。
YUV 拷贝未向量化：逐行 memcpy 对高分辨率（如 4K）可能成为瓶颈。可考虑用 libswscale 或直接让解码器输出到预分配的连续缓冲区（通过自定义 get_buffer2 回调）。
非视频包未 unref？：代码中 av_packet_unref(pkt_) 在 if 块外，所有包（包括被过滤的音频包）都会被正确释放，此处逻辑正确。
这段代码是一个标准、健壮且经过 Profiling 优化的 FFmpeg 软解读取循环，尤其正确处理了 B 帧 Drain 和内存对齐问题，适合嵌入实时 AI 推理管线。
*/
