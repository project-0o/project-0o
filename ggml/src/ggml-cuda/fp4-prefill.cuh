#pragma once

#include "common.cuh"

// 0o: --pp-opt-4bit-ex. Prefill matmuls (dense, quantized weights, >= 64 tokens) on Blackwell run on the block-scaled
// FP4 tensor cores: activations are rounded to NVFP4 per call and the weights use a cached NVFP4 copy made on first
// use (FP4 values, an FP8 scale per 16 values, an FP32 scale per row/token). Lossy; enabled with OO_CUDA_FP4_PREFILL=1.
bool ggml_cuda_fp4_prefill_applies(const ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * dst);

// Returns false when the matmul is not handled; the caller then uses the default path.
bool ggml_cuda_mul_mat_fp4_prefill(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst);
