#pragma once

#include "common.cuh"

// 0o: --custom-Q4-kernels. Single-token Q4_K mat-vec, optionally with ids (MUL_MAT_ID: one
// expert per channel) and gate/bias fusion. Returns false when the shape is not handled.
bool ggml_cuda_mul_mat_vec_q4_k_custom(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, int64_t ncols_x, int64_t nrows_x, int64_t stride_row_x, int64_t nchannels_dst,
        int64_t nchannels_y, int64_t stride_channel_x, int64_t stride_channel_y, int64_t stride_channel_dst,
        cudaStream_t stream);

// 0o: whether the custom decode kernel is used for `type` on a GPU of compute capability `cc`.
// GGML_CUDA_CUSTOM_Q4_KERNELS unset = per-GPU automatic choice (types measured faster on that GPU
// generation), "1" = every supported type, "0" = never.
bool ggml_cuda_custom_q4_use(ggml_type type, int cc);

// 0o: --custom-Q4-kernels for Q4_0, Q4_1, IQ4_NL, IQ4_XS, MXFP4 and NVFP4 (custom-q4x-kernels.cu), same
// shapes as the Q4_K kernel. Strides are in blocks of `type`. Returns false when the shape is not handled.
bool ggml_cuda_mul_mat_vec_q4x_custom(
        ggml_type type, const void * vx, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device & fusion, float * dst, int64_t ncols_x, int64_t nrows_x,
        int64_t stride_row_x, int64_t nchannels_dst, int64_t nchannels_y, int64_t stride_channel_x,
        int64_t stride_channel_y, int64_t stride_channel_dst, cudaStream_t stream);

// 0o: custom single-token decode kernels for Q5_K and Q6_K (custom-q56k-kernels.cu), same shapes as the
// Q4_K kernel. Strides are in blocks of `type`. Returns false when the shape is not handled.
bool ggml_cuda_mul_mat_vec_q56k_custom(
        ggml_type type, const void * vx, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device & fusion, float * dst, int64_t ncols_x, int64_t nrows_x,
        int64_t stride_row_x, int64_t nchannels_dst, int64_t nchannels_y, int64_t stride_channel_x,
        int64_t stride_channel_y, int64_t stride_channel_dst, cudaStream_t stream);

// 0o: custom mat-vec kernels for 2-8 tokens (speculative decoding verification) for Q4_K and IQ4_XS
// (custom-mmvq-nc-kernels.cu), plain 2-D MUL_MAT without fusion. Strides are in blocks (x: of `type`,
// y: q8_1) and floats (dst). Returns false when the shape is not handled.
bool ggml_cuda_mul_mat_vec_nc_custom(
        ggml_type type, const void * vx, const void * vy, float * dst, int64_t ncols_x, int64_t nrows_x,
        int64_t ncols_dst, int64_t stride_row_x, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream);

// 0o: whether the 2-8 token kernels are used for `type` on a GPU of compute capability `cc`
// (GGML_CUDA_CUSTOM_NC_KERNELS: unset = automatic, "1"/"0", or a list of type names).
bool ggml_cuda_custom_nc_use(ggml_type type, int cc);
