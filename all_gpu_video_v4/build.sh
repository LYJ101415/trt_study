#!/usr/bin/env bash
# build.sh — 视频流 5 级流水线（CPU 软解码采集 + 全 GPU 推理 + nvJPEG 编码落盘）。
set -e
cd "$(dirname "$0")"

CUDA="${CUDA:-/usr/local/cuda-12.8}"
TRT_LIB="${TRT_LIB:-/root/miniconda3/lib/python3.12/site-packages/tensorrt_libs}"
TRT_INC="${TRT_INC:-/root/my_FILE/trt_include}"
BUILD=build

NVCC="$CUDA/bin/nvcc"
CXX=g++

INCS="-Iinclude -I$TRT_INC -I$CUDA/include"
CXXFLAGS="-O3 -g -std=c++17 -DNDEBUG -Wno-deprecated-declarations $INCS"
GENCODE="-gencode arch=compute_86,code=sm_86"
FFMPEG_CFLAGS=$(pkg-config --cflags libavformat libavcodec libavutil libswscale 2>/dev/null)
FFMPEG_LIBS="-lavformat -lavcodec -lavutil -lswscale"

mkdir -p "$BUILD"

echo "[1/5] 编译 GPU kernel ..."
"$NVCC" -O3 -std=c++17 $GENCODE -Xcompiler -fPIC -c kernels/nms.cu -o "$BUILD/nms.o" -Iinclude
"$NVCC" -O3 -std=c++17 $GENCODE -Xcompiler -fPIC -c kernels/tile.cu -o "$BUILD/tile.o" -Iinclude
"$NVCC" -O3 -std=c++17 $GENCODE -Xcompiler -fPIC -c kernels/post_large.cu -o "$BUILD/post_large.o" -Iinclude

echo "[2/5] 编译 C++ 源码 ..."
for src in src/config.cpp src/nvjpeg_encoder.cpp src/tensorrt_e2e.cpp \
           src/video_capture.cpp src/pipeline.cpp src/latency_histogram.cpp \
           src/supervisor.cpp src/main.cpp; do
    obj="$BUILD/$(basename "${src%.*}").o"
    $CXX $CXXFLAGS $FFMPEG_CFLAGS -c "$src" -o "$obj"
done

echo "[3/5] 链接 image_infer ..."
$CXX "$BUILD"/config.o "$BUILD"/nvjpeg_encoder.o "$BUILD"/tensorrt_e2e.o \
    "$BUILD"/video_capture.o "$BUILD"/pipeline.o "$BUILD"/latency_histogram.o \
    "$BUILD"/supervisor.o "$BUILD"/main.o \
    "$BUILD"/nms.o "$BUILD"/tile.o "$BUILD"/post_large.o \
    -o image_infer \
    -L"$TRT_LIB" -L"$CUDA/lib64" \
    -lnvinfer -lnvjpeg -lnppicc -lnppc -lcudart -lcuda $FFMPEG_LIBS -lpthread -ldl \
    -Wl,-rpath,"$TRT_LIB" -Wl,-rpath,"$CUDA/lib64"

echo "✅ 编译完成: ./image_infer"
