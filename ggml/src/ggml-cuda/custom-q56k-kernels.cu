#include "custom-q4-kernels.cuh"
#include "unary.cuh"

#include <climits>
#include <cstdlib>

// 0o: custom single-token decode kernels for Q5_K and Q6_K (MUL_MAT and MUL_MAT_ID), same design as the Q4_K
// one (custom-q4-kernels.cu): four lanes share one 256-weight superblock, and each lane computes the two
// 32-weight sub-blocks that share its low-bit bytes:
//   Q5_K: lane p reads qs[32p..32p+31] (sub-blocks 2p and 2p+1: low/high nibbles) and 8 of the 32 qh bytes;
//         the other qh bytes come from the 3 neighbour lanes by shuffles. Scales/mins as in Q4_K.
//   Q6_K: see mul_mat_vec_q6_k_custom (superblocks staged in shared memory).
// Integer dot products are exact (dp4a); only the float accumulation order differs from the default path.

static __device__ __forceinline__ uint32_t custom_qk_byte(const uint32_t w, const int i) {
    return (w >> (8*i)) & 0xFF;
}

// 32 bytes at a 16-byte aligned address
static __device__ __forceinline__ void custom_qk_load32_b16(const uint8_t * p, int (&v)[8]) {
    const int4 a = ((const int4 *) p)[0];
    const int4 b = ((const int4 *) p)[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

struct custom_qk_q5_k {
    typedef block_q5_K block;
    static constexpr bool need_sums = true;
    // q8_1 blocks of the two sub-blocks: first = 2p, second = first + 1
    static __device__ __forceinline__ int u_first(const int pair) { return 2*pair; }
    static constexpr int u_step = 1;

    // each lane loads 8 of the 32 qh bytes; the dot gets the others from the 3 neighbour lanes by shuffles
    struct xdata {
        int q[8];
        int2 h;
    };
    static __device__ __forceinline__ void load(const block * bx, const int pair, xdata & x) {
        custom_qk_load32_b16(bx->qs + 32*pair, x.q);
        x.h = ((const int2 *) bx->qh)[pair];
    }

    // scales/mins of sub-blocks 2*pair and 2*pair + 1 from the 12 packed scale bytes (as Q4_K)
    static __device__ __forceinline__ void scales(const block * bx, const int pair, int & sc0, int & sc1, int & m0, int & m1) {
        const uint32_t * s = (const uint32_t *) bx->scales;
        const uint32_t w0 = s[0];
        const uint32_t w1 = s[1];
        const uint32_t w2 = s[2];
        const int q = 2*(pair & 1);
        if (pair < 2) {
            sc0 = custom_qk_byte(w0, q + 0) & 63;
            sc1 = custom_qk_byte(w0, q + 1) & 63;
            m0  = custom_qk_byte(w1, q + 0) & 63;
            m1  = custom_qk_byte(w1, q + 1) & 63;
        } else {
            sc0 = (custom_qk_byte(w2, q + 0) & 0xF) | ((custom_qk_byte(w0, q + 0) >> 6) << 4);
            sc1 = (custom_qk_byte(w2, q + 1) & 0xF) | ((custom_qk_byte(w0, q + 1) >> 6) << 4);
            m0  = (custom_qk_byte(w2, q + 0) >>  4) | ((custom_qk_byte(w1, q + 0) >> 6) << 4);
            m1  = (custom_qk_byte(w2, q + 1) >>  4) | ((custom_qk_byte(w1, q + 1) >> 6) << 4);
        }
    }

    static __device__ __forceinline__ float dot(const block * bx, const int pair, const xdata & x,
            const int * u0, const int * u1, const float d0, const float d1, const int s0, const int s1) {
        int dot0 = 0;
        int dot1 = 0;
        // the 4 lanes of a superblock always run the same iterations: shuffle within that group only
        const int base = threadIdx.x & ~3;
        const unsigned mask = 0xFu << base;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int hk = __shfl_sync(mask, (k & 1) ? x.h.y : x.h.x, base + k/2, WARP_SIZE);
            const int h0 = ((hk >> (2*pair    )) & 0x01010101) << 4;
            const int h1 = ((hk >> (2*pair + 1)) & 0x01010101) << 4;
            dot0 = ggml_cuda_dp4a(( x.q[k]       & 0x0F0F0F0F) | h0, u0[k], dot0);
            dot1 = ggml_cuda_dp4a(((x.q[k] >> 4) & 0x0F0F0F0F) | h1, u1[k], dot1);
        }
        int sc0, sc1, m0, m1;
        scales(bx, pair, sc0, sc1, m0, m1);
        const float2 dm = __half22float2(bx->dm);
        const float sd = d0*(dot0*sc0) + d1*(dot1*sc1);
        const float sm = d0*(s0*m0) + d1*(s1*m1);
        return dm.x*sd - dm.y*sm;
    }
};

// bias, gate, GLU and store of one output row (as the default kernel)
static __device__ __forceinline__ void custom_qk_store(const ggml_cuda_mm_fusion_args_device & fusion, float * dst_ptr,
        const float acc, const float acc_gate, const bool has_gate, const int channel_bias, const int channel_dst,
        const int64_t stride_channel_dst, const int row) {
    const int64_t bias_off = channel_bias*stride_channel_dst + row;
    float result = acc;
    if (fusion.x_bias) {
        result += ((const float *) fusion.x_bias)[bias_off];
    }
    if (has_gate) {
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

// 8 CTAs of 4 warps per SM, as the Q4_K kernel
template <typename T, bool has_gate, int S>
__launch_bounds__(4*WARP_SIZE, 8)
static __global__ void mul_mat_vec_qk_custom(
        const char * x_ptr, const block_q8_1 * y_ptr, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int nblk, const int nrows, const int64_t stride_row_x,
        const int nchannels_y, const int64_t stride_channel_x, const int64_t stride_channel_y,
        const int64_t stride_channel_dst) {
    typedef typename T::block block;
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
    const block * GGML_CUDA_RESTRICT row_x    = (const block *) x_ptr + x_off;
    const block * GGML_CUDA_RESTRICT row_gate = has_gate ? (const block *) fusion.gate + x_off : nullptr;

    float acc      = 0.0f;
    float acc_gate = 0.0f;
    // rows past the end skip the loop but still take part in the shuffles below
    const int kb_end = row < nrows ? nblk : 0;
    for (int kb = slot; kb < kb_end; kb += S) {
        typename T::xdata xx;
        T::load(row_x + kb, pair, xx);
        typename T::xdata xg;
        if constexpr (has_gate) {
            T::load(row_gate + kb, pair, xg);
        }

        const block_q8_1 * by0 = y + 8*kb + T::u_first(pair);
        const block_q8_1 * by1 = by0 + T::u_step;
        int u0[8];
        int u1[8];
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            u0[k] = ((const int *) by0->qs)[k];
            u1[k] = ((const int *) by1->qs)[k];
            if constexpr (T::need_sums) {
                s0 = ggml_cuda_dp4a(0x01010101, u0[k], s0);
                s1 = ggml_cuda_dp4a(0x01010101, u1[k], s1);
            }
        }
        const float d0 = __low2float(by0->ds);
        const float d1 = __low2float(by1->ds);

        acc += T::dot(row_x + kb, pair, xx, u0, u1, d0, d1, s0, s1);
        if constexpr (has_gate) {
            acc_gate += T::dot(row_gate + kb, pair, xg, u0, u1, d0, d1, s0, s1);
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
    custom_qk_store(fusion, dst_ptr, acc, acc_gate, has_gate, ids ? channel_x : channel_dst, channel_dst,
        stride_channel_dst, row);
}

// Q6_K: the 210-byte blocks are only 2-byte aligned, and per-lane 4-byte loads of them touch 32 sectors per warp
// instruction (slower than the default kernel). Each warp handles one row and stages its next 8 consecutive
// superblocks (1680 contiguous bytes) in shared memory with aligned 16-byte loads; lane p = (half h, t) of a
// superblock then computes sub-blocks 4h+t (low nibbles, qh bits 2t) and 4h+t+2 (high nibbles, qh bits 2t+4),
// each with two 16-weight scales. Rows of at least 8 superblocks only (others keep the default kernel).
#define CUSTOM_Q6_K_STAGE_INT4 ((8*(int) sizeof(block_q6_K) + 15)/16 + 1)

static __device__ __forceinline__ void custom_q6_k_stage(const char * src, const int nb, int4 * stage, const int lane, int & off) {
    const uintptr_t start = (uintptr_t) src;
    const uintptr_t a     = start & ~uintptr_t(15);
    const int n16 = (int) ((start + nb*sizeof(block_q6_K) - a + 15)/16);
    for (int i = lane; i < n16; i += WARP_SIZE) {
        stage[i] = ((const int4 *) a)[i];
    }
    off = (int) (start - a);
}

static __device__ __forceinline__ float custom_q6_k_dot_smem(const uint8_t * bx, const int pair,
        const int * u0, const int * u1, const float d0, const float d1) {
    const int h = pair >> 1;
    const int t = pair & 1;
    // bx is 2-byte aligned in shared memory: aligned words + funnel shifts
    const uint32_t sh = 8*((uintptr_t) bx & 3);
    const uint32_t * wq = (const uint32_t *) (((uintptr_t) bx + 64*h + 32*t) & ~uintptr_t(3));
    const uint32_t * wh = (const uint32_t *) (((uintptr_t) bx + 128 + 32*h) & ~uintptr_t(3));
    int a0 = 0, a1 = 0, b0 = 0, b1 = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int q  = (int) __funnelshift_r(wq[k], wq[k + 1], sh);
        const int hk = (int) __funnelshift_r(wh[k], wh[k + 1], sh);
        const int va = ( q       & 0x0F0F0F0F) | (((hk >> (2*t    )) & 0x03030303) << 4);
        const int vb = ((q >> 4) & 0x0F0F0F0F) | (((hk >> (2*t + 4)) & 0x03030303) << 4);
        // q - 32 as dp4a(q, u) + dp4a(-32, u): exact
        if (k < 4) {
            a0 = ggml_cuda_dp4a(va, u0[k], ggml_cuda_dp4a(0xE0E0E0E0, u0[k], a0));
            b0 = ggml_cuda_dp4a(vb, u1[k], ggml_cuda_dp4a(0xE0E0E0E0, u1[k], b0));
        } else {
            a1 = ggml_cuda_dp4a(va, u0[k], ggml_cuda_dp4a(0xE0E0E0E0, u0[k], a1));
            b1 = ggml_cuda_dp4a(vb, u1[k], ggml_cuda_dp4a(0xE0E0E0E0, u1[k], b1));
        }
    }
    const int8_t * sc = (const int8_t *) bx + 192 + 8*h + 2*t;
    const float d = __half2float(*(const half *) (bx + 208));
    return d*(d0*(a0*sc[0] + a1*sc[1]) + d1*(b0*sc[4] + b1*sc[5]));
}

template <bool has_gate>
__launch_bounds__(4*WARP_SIZE, 8)
static __global__ void mul_mat_vec_q6_k_custom(
        const char * x_ptr, const block_q8_1 * y_ptr, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int nblk, const int nrows, const int64_t stride_row_x,
        const int nchannels_y, const int64_t stride_channel_x, const int64_t stride_channel_y,
        const int64_t stride_channel_dst) {
    __shared__ int4 stage_all[4][has_gate ? 2 : 1][CUSTOM_Q6_K_STAGE_INT4];
    int4 * stage_x = stage_all[threadIdx.y][0];
    int4 * stage_g = stage_all[threadIdx.y][has_gate ? 1 : 0];

    const int lane = threadIdx.x;
    const int pair = lane & 3;
    const int slot = lane >> 2;
    const int row  = blockIdx.x*4 + threadIdx.y; // one row per warp

    // the weights do not depend on the previous kernel: without ids, stage the first superblocks before waiting
    const bool pre = ids == nullptr && row < nrows;
    int off_x0 = 0;
    int off_g0 = 0;
    if (pre) {
        const int64_t r_off = int64_t(row)*stride_row_x;
        custom_q6_k_stage((const char *) ((const block_q6_K *) x_ptr + r_off), min(8, nblk), stage_x, lane, off_x0);
        if constexpr (has_gate) {
            custom_q6_k_stage((const char *) ((const block_q6_K *) fusion.gate + r_off), min(8, nblk), stage_g, lane, off_g0);
        }
    }

    ggml_cuda_pdl_sync();
    const int channel_dst = blockIdx.y;
    const int channel_x   = ids ? ids[channel_dst] : 0;
    const int channel_y   = ids ? channel_dst % nchannels_y : 0;

    const block_q8_1 * GGML_CUDA_RESTRICT y = y_ptr + channel_y*stride_channel_y;
    const int64_t x_off = channel_x*stride_channel_x + int64_t(row)*stride_row_x;
    const block_q6_K * row_x    = (const block_q6_K *) x_ptr + x_off;
    const block_q6_K * row_gate = has_gate ? (const block_q6_K *) fusion.gate + x_off : nullptr;
    const int ub = 4*(pair >> 1) + (pair & 1);

    float acc      = 0.0f;
    float acc_gate = 0.0f;
    // the whole warp has the same row: rows past the end skip the loop together
    const int kb_end = row < nrows ? nblk : 0;
    for (int kb0 = 0; kb0 < kb_end; kb0 += 8) {
        const int nb = min(8, kb_end - kb0);
        int off_x = off_x0;
        int off_g = off_g0;
        if (!pre || kb0 != 0) {
            custom_q6_k_stage((const char *) (row_x + kb0), nb, stage_x, lane, off_x);
            if constexpr (has_gate) {
                custom_q6_k_stage((const char *) (row_gate + kb0), nb, stage_g, lane, off_g);
            }
        }
        __syncwarp();
        if (slot < nb) {
            const int kb = kb0 + slot;
            const block_q8_1 * by0 = y + 8*kb + ub;
            const block_q8_1 * by1 = by0 + 2;
            int u0[8];
            int u1[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                u0[k] = ((const int *) by0->qs)[k];
                u1[k] = ((const int *) by1->qs)[k];
            }
            const float d0 = __low2float(by0->ds);
            const float d1 = __low2float(by1->ds);
            acc += custom_q6_k_dot_smem((const uint8_t *) stage_x + off_x + slot*sizeof(block_q6_K), pair, u0, u1, d0, d1);
            if constexpr (has_gate) {
                acc_gate += custom_q6_k_dot_smem((const uint8_t *) stage_g + off_g + slot*sizeof(block_q6_K), pair, u0, u1, d0, d1);
            }
        }
        __syncwarp();
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, off, WARP_SIZE);
        if constexpr (has_gate) {
            acc_gate += __shfl_xor_sync(0xFFFFFFFF, acc_gate, off, WARP_SIZE);
        }
    }
    if (lane != 0 || row >= nrows) {
        return;
    }
    custom_qk_store(fusion, dst_ptr, acc, acc_gate, has_gate, ids ? channel_x : channel_dst, channel_dst,
        stride_channel_dst, row);
}

template <typename T, bool has_gate, int S>
static void custom_qk_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, const int nblk, const int nrows, const int64_t stride_row_x, const int nchannels_dst,
        const int nchannels_y, const int64_t stride_channel_x, const int64_t stride_channel_y,
        const int64_t stride_channel_dst, cudaStream_t stream) {
    constexpr int rows_per_cta = 4*(8/S);
    const dim3 block_nums((nrows + rows_per_cta - 1)/rows_per_cta, nchannels_dst);
    const dim3 block_dims(WARP_SIZE, 4);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_qk_custom<T, has_gate, S>, launch_params,
        (const char *) vx, (const block_q8_1 *) vy, ids, fusion, dst, nblk, nrows, stride_row_x,
        nchannels_y, stride_channel_x, stride_channel_y, stride_channel_dst);
}

template <typename T>
static void custom_qk_dispatch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, const int nblk, const int nrows, const int64_t stride_row_x, const int nchannels_dst,
        const int nchannels_y, const int64_t stride_channel_x, const int64_t stride_channel_y,
        const int64_t stride_channel_dst, cudaStream_t stream) {
#define CUSTOM_QK_LAUNCH(gate, S) custom_qk_launch<T, gate, S>(vx, vy, ids, fusion, dst, nblk, nrows, \
        stride_row_x, nchannels_dst, nchannels_y, stride_channel_x, stride_channel_y, stride_channel_dst, stream)
    if (fusion.gate) {
        if (nblk >= 8) { CUSTOM_QK_LAUNCH(true, 8); } else { CUSTOM_QK_LAUNCH(true, 4); }
    } else {
        if (nblk >= 8) { CUSTOM_QK_LAUNCH(false, 8); } else { CUSTOM_QK_LAUNCH(false, 4); }
    }
#undef CUSTOM_QK_LAUNCH
}

bool ggml_cuda_mul_mat_vec_q56k_custom(
        ggml_type type, const void * vx, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device & fusion, float * dst, int64_t ncols_x, int64_t nrows_x,
        int64_t stride_row_x, int64_t nchannels_dst, int64_t nchannels_y, int64_t stride_channel_x,
        int64_t stride_channel_y, int64_t stride_channel_dst, cudaStream_t stream) {
    if (ncols_x % QK_K != 0 || nrows_x <= 0 || nchannels_dst <= 0 || nchannels_dst > 65535 ||
            nrows_x > INT_MAX/2 || (ids && nchannels_y <= 0)) {
        return false;
    }
    const int nblk = (int) (ncols_x/QK_K);
    switch (type) {
        case GGML_TYPE_Q5_K:
            // the Q5_K kernel uses 16-byte loads: blocks (176 bytes) and the data must be 16-byte aligned
            if (((uintptr_t) vx | (uintptr_t) fusion.gate) % 16 != 0) {
                return false;
            }
            custom_qk_dispatch<custom_qk_q5_k>(vx, vy, ids, fusion, dst, nblk, (int) nrows_x, stride_row_x,
                (int) nchannels_dst, (int) nchannels_y, stride_channel_x, stride_channel_y, stride_channel_dst, stream);
            return true;
        case GGML_TYPE_Q6_K: {
            if (nblk < 8) {
                return false;
            }
            const dim3 block_nums((nrows_x + 3)/4, nchannels_dst);
            const dim3 block_dims(WARP_SIZE, 4);
            const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
#define CUSTOM_Q6_K_LAUNCH(gate) ggml_cuda_kernel_launch(mul_mat_vec_q6_k_custom<gate>, launch_params, (const char *) vx, \
        (const block_q8_1 *) vy, ids, fusion, dst, nblk, (int) nrows_x, stride_row_x, (int) nchannels_y, stride_channel_x, \
        stride_channel_y, stride_channel_dst)
            if (fusion.gate) {
                CUSTOM_Q6_K_LAUNCH(true);
            } else {
                CUSTOM_Q6_K_LAUNCH(false);
            }
#undef CUSTOM_Q6_K_LAUNCH
            return true;
        }
        default:
            return false;
    }
}
