#pragma once

#include "common.cuh"

// 0o: single-token decode (mat-vec) for Tesla P100 (GP100, sm_60) with FP16 arithmetic.
// Returns false when the shape/type is not handled; the caller then uses the default path.
bool ggml_cuda_mul_mat_vec_gp100_fp16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst);
