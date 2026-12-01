#include "custom-q4-kernels.cuh"
#include "unary.cuh"

#include <climits>
#include <cstdlib>

// 0o: --custom-Q4-kernels, Q4_K single-token decode (MUL_MAT and MUL_MAT_ID).
//
// Four lanes share one 256-weight superblock: lane `pair` reads its 32 bytes of
// qs with two 16-byte loads, i.e. sub-blocks 2*pair (low nibbles) and
// 2*pair + 1 (high nibbles). A row is covered by S superblock slots (4*S
// lanes), so a warp holds 8/S rows: S = 8, or 4 for rows under 8 superblocks.
// Activation sums are computed inline with exact integers, the same arithmetic
// as the default MMVQ path (no per-CTA prologue or shared memory). MUL_MAT_ID
// with one token runs one expert per grid row (blockIdx.y), like default MMVQ.

static __device__ __forceinline__ uint32_t custom_q4_k_byte(const uint32_t w, const int i) {
    return (w >> (8*i)) & 0xFF;
}

// scales/mins of sub-blocks 2*pair and 2*pair + 1 from the 12 packed scale bytes
static __device__ __forceinline__ void custom_q4_k_scales(
        const block_q4_K * bx, const int pair, int & sc0, int & sc1, int & m0, int & m1) {
    const uint32_t * s = (const uint32_t *) bx->scales;
    const uint32_t w0 = s[0];
    const uint32_t w1 = s[1];
    const uint32_t w2 = s[2];
    const int q = 2*(pair & 1);
    if (pair < 2) {
        sc0 = custom_q4_k_byte(w0, q + 0) & 63;
        sc1 = custom_q4_k_byte(w0, q + 1) & 63;
        m0  = custom_q4_k_byte(w1, q + 0) & 63;
        m1  = custom_q4_k_byte(w1, q + 1) & 63;
    } else {
        sc0 = (custom_q4_k_byte(w2, q + 0) & 0xF) | ((custom_q4_k_byte(w0, q + 0) >> 6) << 4);
        sc1 = (custom_q4_k_byte(w2, q + 1) & 0xF) | ((custom_q4_k_byte(w0, q + 1) >> 6) << 4);
        m0  = (custom_q4_k_byte(w2, q + 0) >>  4) | ((custom_q4_k_byte(w1, q + 0) >> 6) << 4);
        m1  = (custom_q4_k_byte(w2, q + 1) >>  4) | ((custom_q4_k_byte(w1, q + 1) >> 6) << 4);
    }
}

static __device__ __forceinline__ float custom_q4_k_dot(
        const block_q4_K * bx, const int pair, const int4 qa, const int4 qb,
        const int * u0, const int * u1, const float d0, const float d1, const int s0, const int s1) {
    const int q[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
    int dot0 = 0;
    int dot1 = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        dot0 = ggml_cuda_dp4a(q[k] & 0x0F0F0F0F, u0[k], dot0);
        dot1 = ggml_cuda_dp4a((q[k] >> 4) & 0x0F0F0F0F, u1[k], dot1);
    }
    int sc0, sc1, m0, m1;
    custom_q4_k_scales(bx, pair, sc0, sc1, m0, m1);
    const float2 dm = __half22float2(bx->dm);
    const float sd = d0*(dot0*sc0) + d1*(dot1*sc1);
    const float sm = d0*(s0*m0) + d1*(s1*m1);
    return dm.x*sd - dm.y*sm;
}

// 8 CTAs of 4 warps per SM: 64 registers per thread. Tighter limits spill and
// two rows per lane were slower on every Spark shape tried (more CTAs in flight win).
template <bool has_gate, int S>
__launch_bounds__(4*WARP_SIZE, 8)
static __global__ void mul_mat_vec_q4_k_custom(
        const block_q4_K * x_ptr, const block_q8_1 * y_ptr, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int nblk, const int nrows, const int64_t stride_row_x,
        const int nchannels_y, const int64_t stride_channel_x, const int64_t stride_channel_y,
        const int64_t stride_channel_dst) {
    constexpr int rows_per_warp = 8/S;
    constexpr int group         = 4*S; // lanes per row

    const int lane = threadIdx.x;
    const int pair = lane & 3;
    const int slot = (lane >> 2) & (S - 1);
    const int row  = (blockIdx.x*4 + threadIdx.y)*rows_per_warp + lane/group;

    ggml_cuda_pdl_sync();
    const int channel_dst = blockIdx.y;
    const int channel_x   = ids ? ids[channel_dst] : 0;
    const int channel_y   = ids ? channel_dst % nchannels_y : 0;

    const block_q8_1 * GGML_CUDA_RESTRICT y = y_ptr + channel_y*stride_channel_y;
    const int64_t x_off = channel_x*stride_channel_x + int64_t(row)*stride_row_x;
    const block_q4_K * GGML_CUDA_RESTRICT row_x    = x_ptr + x_off;
    const block_q4_K * GGML_CUDA_RESTRICT row_gate = has_gate ? (const block_q4_K *) fusion.gate + x_off : nullptr;

    float acc      = 0.0f;
    float acc_gate = 0.0f;
    // rows past the end skip the loop but still take part in the shuffles below
    const int kb_end = row < nrows ? nblk : 0;
    for (int kb = slot; kb < kb_end; kb += S) {
        const int4 * qx = (const int4 *) (row_x[kb].qs + 32*pair);
        const int4 qx0 = qx[0];
        const int4 qx1 = qx[1];
        int4 qg0 = {};
        int4 qg1 = {};
        if constexpr (has_gate) {
            const int4 * qg = (const int4 *) (row_gate[kb].qs + 32*pair);
            qg0 = qg[0];
            qg1 = qg[1];
        }

        const block_q8_1 * by = y + 8*kb + 2*pair;
        int u0[8];
        int u1[8];
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            u0[k] = ((const int *) by[0].qs)[k];
            u1[k] = ((const int *) by[1].qs)[k];
            s0 = ggml_cuda_dp4a(0x01010101, u0[k], s0);
            s1 = ggml_cuda_dp4a(0x01010101, u1[k], s1);
        }
        const float d0 = __low2float(by[0].ds);
        const float d1 = __low2float(by[1].ds);

        acc += custom_q4_k_dot(row_x + kb, pair, qx0, qx1, u0, u1, d0, d1, s0, s1);
        if constexpr (has_gate) {
            acc_gate += custom_q4_k_dot(row_gate + kb, pair, qg0, qg1, u0, u1, d0, d1, s0, s1);
        }
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int off = group/2; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, off, WARP_SIZE);
        if constexpr (has_gate) {
            acc_gate += __shfl_xor_sync(0xFFFFFFFF, acc_gate, off, WARP_SIZE);
        }
    }

    if (lane % group != 0 || row >= nrows) {
        return;
    }
    const int64_t bias_off = (ids ? channel_x : channel_dst)*stride_channel_dst + row;
    float result = acc;
    if (fusion.x_bias) {
        result += ((const float *) fusion.x_bias)[bias_off];
    }
    if constexpr (has_gate) {
        float gate_value = acc_gate;
        if (fusion.gate_bias) {
            gate_value += ((const float *) fusion.gate_bias)[bias_off];
        }
        switch (fusion.glu_op) {
            case GGML_GLU_OP_SWIGLU:
                result *= ggml_cuda_op_silu_single(gate_value);
                break;
            case GGML_GLU_OP_GEGLU:
                result *= ggml_cuda_op_gelu_single(gate_value);
                break;
            case GGML_GLU_OP_SWIGLU_OAI:
                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                break;
            default:
                result *= gate_value;
                break;
        }
    }
    dst_ptr[channel_dst*stride_channel_dst + row] = result;
}

template <bool has_gate, int S>
static void custom_q4_k_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, const int nblk, const int nrows, const int64_t stride_row_x, const int nchannels_dst,
        const int nchannels_y, const int64_t stride_channel_x, const int64_t stride_channel_y,
        const int64_t stride_channel_dst, cudaStream_t stream) {
    constexpr int rows_per_cta = 4*(8/S);
    const dim3 block_nums((nrows + rows_per_cta - 1)/rows_per_cta, nchannels_dst);
    const dim3 block_dims(WARP_SIZE, 4);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q4_k_custom<has_gate, S>, launch_params,
        (const block_q4_K *) vx, (const block_q8_1 *) vy, ids, fusion, dst, nblk, nrows, stride_row_x,
        nchannels_y, stride_channel_x, stride_channel_y, stride_channel_dst);
}

bool ggml_cuda_mul_mat_vec_q4_k_custom(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, int64_t ncols_x, int64_t nrows_x, int64_t stride_row_x, int64_t nchannels_dst,
        int64_t nchannels_y, int64_t stride_channel_x, int64_t stride_channel_y, int64_t stride_channel_dst,
        cudaStream_t stream) {
    static const bool enabled = []() {
        const char * env = getenv("GGML_CUDA_CUSTOM_Q4_KERNELS");
        return env != nullptr && atoi(env) != 0;
    }();
    if (!enabled || ncols_x % QK_K != 0 || nrows_x <= 0 || nchannels_dst <= 0 || nchannels_dst > 65535 ||
            nrows_x > INT_MAX/2 || (ids && nchannels_y <= 0)) {
        return false;
    }

    // superblock slots per row: 8 (one row per warp) unless the row is shorter than 8 superblocks
    // (e.g. 512-wide MoE expert down projections), then 4 slots and two rows per warp
    const int nblk = ncols_x/QK_K;
#define CUSTOM_Q4_K_LAUNCH(gate, S) custom_q4_k_launch<gate, S>(vx, vy, ids, fusion, dst, nblk, (int) nrows_x, \
        stride_row_x, (int) nchannels_dst, (int) nchannels_y, stride_channel_x, stride_channel_y, stride_channel_dst, stream)
    if (fusion.gate) {
        if (nblk >= 8) { CUSTOM_Q4_K_LAUNCH(true, 8); } else { CUSTOM_Q4_K_LAUNCH(true, 4); }
    } else {
        if (nblk >= 8) { CUSTOM_Q4_K_LAUNCH(false, 8); } else { CUSTOM_Q4_K_LAUNCH(false, 4); }
    }
#undef CUSTOM_Q4_K_LAUNCH
    return true;
}
