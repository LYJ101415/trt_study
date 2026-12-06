#include "nvjpeg_encoder.h"

#include <cstdio>

#include "common.h"

NvJpegEncoder::NvJpegEncoder(int quality) {
    nvjpegStatus_t st = nvjpegCreateSimple(&handle_);
    if (st != NVJPEG_STATUS_SUCCESS) {
        LOGE("nvjpegCreateSimple(encode) 失败: %d", (int)st);
        handle_ = nullptr;
        return;
    }
    st = nvjpegEncoderStateCreate(handle_, &state_, 0);
    if (st != NVJPEG_STATUS_SUCCESS) {
        LOGE("nvjpegEncoderStateCreate 失败: %d", (int)st);
        nvjpegDestroy(handle_);
        handle_ = nullptr;
        state_ = nullptr;
        return;
    }
    st = nvjpegEncoderParamsCreate(handle_, &params_, 0);
    if (st != NVJPEG_STATUS_SUCCESS) {
        LOGE("nvjpegEncoderParamsCreate 失败: %d", (int)st);
        nvjpegEncoderStateDestroy(state_);
        nvjpegDestroy(handle_);
        handle_ = nullptr;
        state_ = nullptr;
        params_ = nullptr;
        return;
    }
    st = nvjpegEncoderParamsSetQuality(params_, quality, 0);
    if (st != NVJPEG_STATUS_SUCCESS) {
        LOGE("nvjpegEncoderParamsSetQuality 失败: %d", (int)st);
    }
    // nvjpeg 的编码器必须显式设置采样因子，否则 nvjpegEncodeImage 会返回
    // INVALID_PARAMETER。4:2:0 与普通 JPEG 一致。
    st = nvjpegEncoderParamsSetSamplingFactors(params_, NVJPEG_CSS_420, 0);
    if (st != NVJPEG_STATUS_SUCCESS) {
        LOGE("nvjpegEncoderParamsSetSamplingFactors 失败: %d", (int)st);
    }
}

NvJpegEncoder::~NvJpegEncoder() {
    if (params_) nvjpegEncoderParamsDestroy(params_);
    if (state_) nvjpegEncoderStateDestroy(state_);
    if (handle_) nvjpegDestroy(handle_);
}

bool NvJpegEncoder::max_bitstream_size(int w, int h, size_t* out) const {
    if (!ok() || !out) return false;
    size_t n = 0;
    nvjpegStatus_t st = nvjpegEncodeGetBufferSize(handle_, params_, w, h, &n);
    if (st != NVJPEG_STATUS_SUCCESS) {
        LOGE("nvjpegEncodeGetBufferSize(%dx%d) 失败: %d", w, h, (int)st);
        return false;
    }
    *out = n;
    return true;
}

bool NvJpegEncoder::encode(const unsigned char* d_rgb, int w, int h,
                           unsigned char* h_bitstream, size_t cap,
                           size_t* out_len, cudaStream_t stream) {
    if (!ok() || !d_rgb || !h_bitstream || !out_len) return false;

    size_t max_len = 0;
    if (!max_bitstream_size(w, h, &max_len)) {
        LOGE("nvjpegEncodeGetBufferSize 失败");
        return false;
    }
    if (cap < max_len) {
        LOGE("码流缓冲不足: cap=%zu, need=%zu", cap, max_len);
        return false;
    }

    nvjpegImage_t img{};
    img.channel[0] = const_cast<unsigned char*>(d_rgb);
    img.pitch[0] = (size_t)w * 3;

    nvjpegStatus_t st = nvjpegEncodeImage(
        handle_, state_, params_, &img, NVJPEG_INPUT_RGBI, w, h, stream);
    if (st != NVJPEG_STATUS_SUCCESS) {
        LOGE("nvjpegEncodeImage 失败: %d", (int)st);
        return false;
    }

    // 关键：nvjpeg 要求把 length 初始化为缓冲区容量，否则返回 INVALID_PARAMETER；
    // 实际长度在 stream 同步后才写回。
    size_t len = cap;
    st = nvjpegEncodeRetrieveBitstream(handle_, state_, h_bitstream, &len, stream);
    if (st != NVJPEG_STATUS_SUCCESS) {
        LOGE("nvjpegEncodeRetrieveBitstream 失败: %d", (int)st);
        return false;
    }

    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
        LOGE("cudaStreamSynchronize(encode) 失败: %s", cudaGetErrorString(ce));
        return false;
    }
    if (len > cap) {
        LOGE("码流长度异常: len=%zu cap=%zu", len, cap);
        return false;
    }

    *out_len = len;
    return true;
}
