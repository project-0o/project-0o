#pragma once

#include "common.cuh"

// 0o: --custom-Q4-kernels. Single-token Q4_K mat-vec, optionally with ids (MUL_MAT_ID: one
// expert per channel) and gate/bias fusion. Returns false when the shape is not handled.
bool ggml_cuda_mul_mat_vec_q4_k_custom(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, int64_t ncols_x, int64_t nrows_x, int64_t stride_row_x, int64_t nchannels_dst,
        int64_t nchannels_y, int64_t stride_channel_x, int64_t stride_channel_y, int64_t stride_channel_dst,
        cudaStream_t stream);
