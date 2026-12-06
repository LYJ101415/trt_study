#pragma once
// nvjpeg_encoder.h — nvJPEG GPU 编码（RGB 交错 -> JPEG 码流）。
//
// 输入 d_rgb 是显存中的交错 RGB（W*H*3）。
// nvJPEG 在 GPU 上完成编码，码流通过 nvjpegEncodeRetrieveBitstream 取回
// 锁页主机缓冲；这是整条链路唯一一次图像相关 D2H（最终 JPEG 字节），
// 原图/画框图始终留在显存。

#include <cuda_runtime.h>
#include <nvjpeg.h>

class NvJpegEncoder {
public:
    explicit NvJpegEncoder(int quality = 90);
    ~NvJpegEncoder();

    NvJpegEncoder(const NvJpegEncoder&) = delete;
    NvJpegEncoder& operator=(const NvJpegEncoder&) = delete;

    bool ok() const { return handle_ && state_ && params_; }

    // 查询该尺寸的最大码流长度（host 侧，不涉及图像数据）。
    bool max_bitstream_size(int w, int h, size_t* out) const;

    // 在 stream 上编码；h_bitstream 必须是锁页主机缓冲，容量 >= max_bitstream_size。
    // 函数内部会同步 stream，返回实际码流长度。
    bool encode(const unsigned char* d_rgb, int w, int h,
                unsigned char* h_bitstream, size_t cap, size_t* out_len,
                cudaStream_t stream);

private:
    nvjpegHandle_t handle_ = nullptr;
    nvjpegEncoderState_t state_ = nullptr;
    nvjpegEncoderParams_t params_ = nullptr;
};
