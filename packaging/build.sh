#!/usr/bin/env bash
# Project 0o build script
#
# Builds self-contained 0o-engine binaries into the output folder
# (default: 0o.cpp-built/ next to this checkout):
#   0o-engine-cpu       portable x86-64 CPU build; last-resort compatibility
#   0o-engine-cpu-avx2  AVX2/FMA/F16C/BMI2 CPU build (Haswell 2013+)
#   0o-engine-p100      CUDA 12 for Tesla P100 (sm_60); needs only the NVIDIA driver
#   0o-engine-vulkan    generic Vulkan for AMD and NVIDIA GPUs (any generation)
#   0o-engine-spark     native CUDA for DGX Spark (built on the Spark)
#
# usage: packaging/build.sh [cpu|avx2|p100|vulkan|spark|all|stage <version>]
#   ("all" = cpu, avx2, vulkan, p100; spark builds on the Spark)
#   ("gpu" and "p100-cuda" remain deprecated aliases for "vulkan" and "p100")
#
# CPU binaries are fully static. The Vulkan binary is a self-installing
# launcher containing the server and Vulkan loader. The P100 binary is a
# static launcher embedding the server (static CUDA runtime + cuBLAS) and
# glibc; it needs only the NVIDIA driver. The Spark binary statically links
# the CUDA runtime libraries and needs only the NVIDIA driver and system glibc.
#
# build requirements:
#   all targets   cmake, gcc/g++, binutils (ld, strip)
#   vulkan        Vulkan SDK 1.4.350.1 (glslc + loader) at OO_VULKAN_SDK
#   p100          CUDA 12.x nvcc + nvprune (OO_CUDA12_NVCC) and a host compiler
#                 it accepts (OO_CUDA12_HOST_CXX, default g++-12); CUDA 13
#                 cannot target Pascal
#   spark         ssh + rsync access to a DGX Spark with CUDA in /usr/local/cuda
#
# paths (environment overrides):
#   OO_PROJECT_DIR  folder holding the output folder and third_party/
#                   (default: the folder that contains this checkout)
#   OO_OUT          output folder (default: $OO_PROJECT_DIR/0o.cpp-built)
#   OO_VULKAN_SDK   default: $OO_PROJECT_DIR/third_party/1.4.350.1/x86_64
#   OO_SPARK_HOST   user@host of the Spark (required for the spark target)
#   OO_SPARK_DIR    build folder on the Spark, relative to its home (default 0o-build)
#   OO_SSH_ASKPASS  optional SSH_ASKPASS helper for password logins
#   OO_STAGE_DIR    default: $OO_PROJECT_DIR/stage

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$(cd "$HERE/.." && pwd)"
cd "${OO_PROJECT_DIR:-$(dirname "$SRC")}"

OUT="$(realpath -m "${OO_OUT:-0o.cpp-built}")"
VK_SDK="$(realpath -m "${OO_VULKAN_SDK:-third_party/1.4.350.1/x86_64}")"
SPARK_HOST="${OO_SPARK_HOST:-}"
STAGE_DIR="$(realpath -m "${OO_STAGE_DIR:-stage}")"
JOBS="$(nproc)"

build_cpu() {
    cmake -S "$SRC" -B "$SRC/build-cpu" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF \
        -DGGML_BACKEND_DL=OFF \
        -DGGML_SSE42=ON \
        -DGGML_AVX=ON \
        -DGGML_AVX2=OFF \
        -DGGML_FMA=OFF \
        -DGGML_F16C=OFF \
        -DGGML_BMI2=OFF \
        -DGGML_OPENMP=OFF \
        -DLLAMA_OPENSSL=OFF \
        -DLLAMA_BUILD_LIBRESSL=ON \
        -DCMAKE_EXE_LINKER_FLAGS="-static"
    cmake --build "$SRC/build-cpu" --target llama-server -j"$JOBS"
    mkdir -p "$OUT"
    cp "$SRC/build-cpu/bin/llama-server" "$OUT/0o-engine-cpu"
    strip "$OUT/0o-engine-cpu"
    echo "==> built $OUT/0o-engine-cpu"
}

build_cpu_avx2() {
    cmake -S "$SRC" -B "$SRC/build-avx2" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF \
        -DGGML_BACKEND_DL=OFF \
        -DGGML_SSE42=ON \
        -DGGML_AVX=ON \
        -DGGML_AVX2=ON \
        -DGGML_FMA=ON \
        -DGGML_F16C=ON \
        -DGGML_BMI2=ON \
        -DGGML_OPENMP=OFF \
        -DLLAMA_OPENSSL=OFF \
        -DLLAMA_BUILD_LIBRESSL=ON \
        -DCMAKE_EXE_LINKER_FLAGS="-static"
    cmake --build "$SRC/build-avx2" --target llama-server -j"$JOBS"
    mkdir -p "$OUT"
    cp "$SRC/build-avx2/bin/llama-server" "$OUT/0o-engine-cpu-avx2"
    strip "$OUT/0o-engine-cpu-avx2"
    echo "==> built $OUT/0o-engine-cpu-avx2"
}

configure_vulkan() {
    local sdk="$VK_SDK"
    if [ ! -x "$sdk/bin/glslc" ]; then
        echo "==> error: Vulkan SDK not found at $sdk" >&2
        return 1
    fi
    export VULKAN_SDK="$sdk"
    cmake -S "$SRC" -B "$SRC/build-vulkan" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF \
        -DGGML_BACKEND_DL=OFF \
        -DGGML_SSE42=ON \
        -DGGML_AVX=ON \
        -DGGML_AVX2=OFF \
        -DGGML_FMA=OFF \
        -DGGML_F16C=OFF \
        -DGGML_BMI2=OFF \
        -DGGML_OPENMP=OFF \
        -DGGML_VULKAN=ON \
        -DLLAMA_OPENSSL=OFF \
        -DLLAMA_BUILD_LIBRESSL=ON \
        -DVulkan_LIBRARY=/lib/x86_64-linux-gnu/libvulkan.so.1 \
        -DCMAKE_PREFIX_PATH="$sdk" \
        -DCMAKE_EXE_LINKER_FLAGS="-static-libgcc -static-libstdc++ -Wl,-rpath,\$ORIGIN"
    cmake --build "$SRC/build-vulkan" --target llama-server -j"$JOBS"
}

package_vulkan() {
    # One Vulkan package for every device. hardware-specific choices (e.g.
    # --pp-opt's pre-Turing dequant matmul) are made at runtime.
    local target="$1"
    local sdk="$VK_SDK"
    local payload="$SRC/build-vulkan/payload-$target"
    mkdir -p "$payload" "$OUT"
    cp "$SRC/build-vulkan/bin/llama-server" "$payload/server.bin"
    strip "$payload/server.bin"
    cp -L "$sdk/lib/VulkanLoader/lib/libvulkan.so.1" "$payload/loader.bin"
    ( cd "$payload" \
      && ld -r -b binary -o server.o server.bin \
      && ld -r -b binary -o loader.o loader.bin \
      && gcc -O2 -static -ffile-prefix-map="$HERE/=packaging/" -DOO_PAYLOAD_ID="\"$(date +%Y%m%d%H%M%S)-$target\"" \
             "$HERE/launcher/0o-launcher.c" server.o loader.o -o "$OUT/0o-engine-$target" )
    echo "==> built $OUT/0o-engine-$target (self-installing launcher)"
}

build_p100() {
    # CUDA 12 (Pascal support ended in CUDA 13) with sm_60 SASS. the CUDA
    # runtime and cuBLAS are linked statically; glibc and its loader are
    # embedded in a static launcher, so the only host requirement is the
    # NVIDIA driver (>= 525, <= 580 for Pascal).
    local nvcc="${OO_CUDA12_NVCC:-/usr/bin/nvcc}"
    local hostcxx="${OO_CUDA12_HOST_CXX:-/usr/bin/g++-12}"
    if ! "$nvcc" --version 2>/dev/null | grep -q "release 12\."; then
        echo "==> error: CUDA 12 nvcc not found at $nvcc (set OO_CUDA12_NVCC)" >&2
        return 1
    fi
    # cuBLAS ships SASS for every GPU generation; keep only sm_60 (-~40%)
    local culib
    culib="$(dirname "$(readlink -f "$nvcc")")/../lib/x86_64-linux-gnu"
    [ -f "$culib/libcublas_static.a" ] || culib=/usr/lib/x86_64-linux-gnu
    [ -f "$culib/libcublas_static.a" ] || culib="$(dirname "$(readlink -f "$nvcc")")/../lib64"
    local pruned="$SRC/build-p100-cuda/pruned"
    mkdir -p "$pruned"
    for l in cublas_static cublasLt_static; do
        if [ ! -f "$pruned/lib$l.a" ] || [ "$culib/lib$l.a" -nt "$pruned/lib$l.a" ]; then
            "$(dirname "$nvcc")/nvprune" -gencode arch=compute_60,code=sm_60 "$culib/lib$l.a" -o "$pruned/lib$l.a"
        fi
    done
    cmake -S "$SRC" -B "$SRC/build-p100-cuda" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_STATIC=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_BACKEND_DL=OFF \
        -DGGML_SSE42=ON \
        -DGGML_AVX=ON \
        -DGGML_AVX2=OFF \
        -DGGML_FMA=OFF \
        -DGGML_F16C=OFF \
        -DGGML_BMI2=OFF \
        -DGGML_OPENMP=OFF \
        -DGGML_CUDA=ON \
        -DGGML_CUDA_GRAPHS=ON \
        -DOO_P100_CUDA_BUILD=ON \
        -DCMAKE_CUDA_ARCHITECTURES=60-real \
        -DCUDA_cublas_static_LIBRARY="$pruned/libcublas_static.a" \
        -DCUDA_cublasLt_static_LIBRARY="$pruned/libcublasLt_static.a" \
        -DCMAKE_CUDA_COMPILER="$nvcc" \
        -DCMAKE_CUDA_HOST_COMPILER="$hostcxx" \
        -DLLAMA_OPENSSL=OFF \
        -DLLAMA_BUILD_LIBRESSL=ON \
        -DCMAKE_EXE_LINKER_FLAGS="-static-libgcc -static-libstdc++ -Wl,-rpath,\$ORIGIN"
    cmake --build "$SRC/build-p100-cuda" --target llama-server -j"$JOBS"

    local payload="$SRC/build-p100-cuda/payload"
    local libdir=/lib/x86_64-linux-gnu
    rm -rf "$payload" && mkdir -p "$payload" "$OUT"
    cp "$SRC/build-p100-cuda/bin/llama-server" "$payload/p_server"
    strip "$payload/p_server"
    cp -L "$libdir/ld-linux-x86-64.so.2" "$payload/p_ld"
    cp -L "$libdir/libc.so.6"            "$payload/p_libc"
    cp -L "$libdir/libm.so.6"            "$payload/p_libm"
    cp -L "$libdir/libdl.so.2"           "$payload/p_libdl"
    cp -L "$libdir/libpthread.so.0"      "$payload/p_libpthread"
    cp -L "$libdir/librt.so.1"           "$payload/p_librt"
    ( cd "$payload" \
      && for f in p_server p_ld p_libc p_libm p_libdl p_libpthread p_librt; do ld -r -b binary -o "$f.o" "$f"; done \
      && gcc -O2 -static -ffile-prefix-map="$HERE/=packaging/" -DOO_PAYLOAD_ID="\"$(date +%Y%m%d%H%M%S)-p100\"" -DOO_TARGET_NAME="\"0o-engine-p100\"" \
             "$HERE/launcher/0o-launcher-cuda.c" p_*.o -o "$OUT/0o-engine-p100" )
    echo "==> built $OUT/0o-engine-p100 (static launcher: CUDA 12 runtime + cuBLAS + glibc embedded)"
}

build_vulkan() {
    configure_vulkan
    package_vulkan vulkan
}

build_spark() {
    # DGX Spark (GB10 Grace-Blackwell, sm_121): native CUDA build on the Spark.
    local host="$SPARK_HOST"
    local rdir="${OO_SPARK_DIR:-0o-build}"
    local wrap=""
    if [ -z "$host" ]; then
        echo "==> error: set OO_SPARK_HOST=user@host for the spark target" >&2
        exit 1
    fi
    if [ -n "${OO_SSH_ASKPASS:-}" ] && [ -f "$OO_SSH_ASKPASS" ]; then
        export SSH_ASKPASS="$OO_SSH_ASKPASS" SSH_ASKPASS_REQUIRE=force
        wrap="setsid -w"
    fi
    echo "==> spark: rsync source to $host:$rdir"
    $wrap ssh "$host" "mkdir -p $rdir"
    $wrap rsync -a --delete --exclude 'build*/' --exclude '.git' --exclude '.pi' \
        -e ssh "$SRC/" "$host:$rdir/0o.cpp/"
    # Reuse already-provisioned UI assets so the Spark build does not depend
    # on downloading them again from Hugging Face.
    if [ -f "$SRC/build-cpu/tools/ui/dist/index.html" ]; then
        $wrap rsync -a -e ssh "$SRC/build-cpu/tools/ui/dist/" "$host:$rdir/0o.cpp/tools/ui/dist/"
    fi
    echo "==> spark: starting detached CUDA build (polling every 60s)"
    $wrap ssh "$host" "cd $rdir && rm -f build-cuda.done && (setsid nohup bash -c 'bash 0o.cpp/packaging/build-spark-cuda.sh > build-cuda.log 2>&1; echo \$? > build-cuda.done' > /dev/null 2>&1 < /dev/null &)"
    local done_rc=""
    while true; do
        sleep 60
        done_rc="$($wrap ssh "$host" "cat $rdir/build-cuda.done 2>/dev/null" || true)"
        $wrap ssh "$host" "tail -1 $rdir/build-cuda.log 2>/dev/null" || true
        if [ -n "$done_rc" ]; then
            [ "$done_rc" = "0" ] && break
            echo "==> spark build FAILED (rc=$done_rc), last log lines:" >&2
            $wrap ssh "$host" "tail -40 $rdir/build-cuda.log" >&2 || true
            exit 1
        fi
    done
    mkdir -p "$OUT"
    $wrap scp "$host:$rdir/0o-engine-spark" "$OUT/0o-engine-spark"
    echo "==> built $OUT/0o-engine-spark (native CUDA, sm_121)"
}

stage() {
    local version="$1"
    local label="${version//./}"
    local dest="$STAGE_DIR/$version"
    if [ ! -f "$OUT/0o-engine-cpu" ] || [ ! -f "$OUT/0o-engine-cpu-avx2" ] || \
       [ ! -f "$OUT/0o-engine-p100" ] || [ ! -f "$OUT/0o-engine-vulkan" ] || \
       [ ! -f "$OUT/0o-engine-spark" ]; then
        echo "==> error: main binaries missing in $OUT - build cpu, avx2, p100, vulkan, and spark first" >&2
        exit 1
    fi
    mkdir -p "$dest"
    cp "$OUT/0o-engine-cpu" "$dest/0o-engine-cpu-$label"
    cp "$OUT/0o-engine-cpu-avx2" "$dest/0o-engine-cpu-avx2-$label"
    cp "$OUT/0o-engine-p100" "$dest/0o-engine-p100-$label"
    cp "$OUT/0o-engine-vulkan" "$dest/0o-engine-vulkan-$label"
    cp "$OUT/0o-engine-spark" "$dest/0o-engine-spark-$label"
    [ -f "$OUT/README.md" ] && cp "$OUT/README.md" "$dest/README.md"
    [ -f "$OUT/whitepaper.md" ] && cp "$OUT/whitepaper.md" "$dest/whitepaper.md"
    (cd "$dest" && tar --owner=0 --group=0 --numeric-owner -czf "0o-engine-p100-$label.tar.gz" "0o-engine-p100-$label" README.md 2>/dev/null || true)
    (cd "$dest" && tar --owner=0 --group=0 --numeric-owner -czf "0o-engine-vulkan-$label.tar.gz" "0o-engine-vulkan-$label" README.md 2>/dev/null || true)
    [ -f "$OUT/0o-engine-spark" ] && (cd "$dest" && tar --owner=0 --group=0 --numeric-owner -czf "0o-engine-spark-$label.tar.gz" "0o-engine-spark-$label" README.md 2>/dev/null || true)
    echo "==> staged $dest:"
    ls -la "$dest"
}

case "${1:-all}" in
    cpu) build_cpu ;;
    avx2) build_cpu_avx2 ;;
    p100) build_p100 ;;
    p100-cuda) echo "==> note: 'p100-cuda' is deprecated; use 'p100'"; build_p100 ;;
    vulkan) build_vulkan ;;
    gpu) echo "==> note: 'gpu' is deprecated; use 'vulkan'"; build_vulkan ;;
    spark) build_spark ;;
    all)
        build_cpu
        build_cpu_avx2
        build_vulkan
        build_p100
        ;;
    stage) stage "${2:?usage: $0 stage <version>}" ;;
    *) echo "usage: $0 [cpu|avx2|p100|vulkan|spark|all|stage <version>]" >&2; exit 1 ;;
esac
