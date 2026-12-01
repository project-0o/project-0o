#!/usr/bin/env bash
# 0o: native CUDA build for DGX Spark (GB10, Blackwell sm_121).
# runs ON the spark (packaging/build.sh spark rsyncs the tree and invokes
# this). the binary is written next to the source tree: ../0o-engine-spark.
# static CUDA libs (GGML_STATIC=ON) -> the binary only
# needs libcuda.so (driver) + system glibc at runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/usr/local/cuda/bin:$PATH
# cuBLAS ships SASS for every GPU generation; GB10 (sm_121) runs the sm_120 and sm_121 kernels
culib=/usr/local/cuda/lib64
pruned=build-cuda/pruned
mkdir -p "$pruned"
for l in cublas_static cublasLt_static; do
    if [ ! -f "$pruned/lib$l.a" ] || [ "$culib/lib$l.a" -nt "$pruned/lib$l.a" ]; then
        nvprune -gencode arch=compute_120,code=sm_120 -gencode arch=compute_121,code=sm_121 "$culib/lib$l.a" -o "$pruned/lib$l.a"
    fi
done
cmake -S . -B build-cuda \
    -DCUDA_cublas_static_LIBRARY="$PWD/$pruned/libcublas_static.a" \
    -DCUDA_cublasLt_static_LIBRARY="$PWD/$pruned/libcublasLt_static.a" \
    -DOO_SPARK_BUILD=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_STATIC=ON \
    -DGGML_NATIVE=ON \
    -DGGML_BACKEND_DL=OFF \
    -DGGML_OPENMP=OFF \
    -DGGML_CUDA=ON \
    -DGGML_CUDA_GRAPHS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=121 \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_LIBRESSL=ON \
    -DCMAKE_EXE_LINKER_FLAGS="-static-libgcc -static-libstdc++"
cmake --build build-cuda --target llama-server -j 16
cp build-cuda/bin/llama-server ../0o-engine-spark
strip ../0o-engine-spark
echo "==> built $(cd .. && pwd)/0o-engine-spark"
ldd ../0o-engine-spark || true
