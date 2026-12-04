#include "custom-q4-kernels.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <strings.h>

// 0o: --custom-Q4-kernels for the other 4-bit types (Q4_0, Q4_1, IQ4_NL, IQ4_XS, MXFP4, NVFP4):
// single-token decode, plain 2-D MUL_MAT and MUL_MAT_ID with one token.
//
// One lane computes one whole 32-weight sub-block (= one q8_1 activation block) per step, with the widest
// loads the block layout allows, instead of the default MMVQ split of a block over several threads.
// G lanes cover one row (G = 32, or 16/8 for short rows, i.e. 2/4 rows per warp); U sub-blocks per lane
// per step give each lane independent loads in flight. Integer dot products are exact (dp4a); only the
// float accumulation order differs from the default path.

// ------------------------------------------------------------------------------------------------ loads

// 16 bytes at a 2-byte aligned address as 4 ints
static __device__ __forceinline__ void custom_q4x_load16_b2(const uint8_t * p, int (&v)[4]) {
    const uint16_t * p16 = (const uint16_t *) p;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = p16[2*k] | (p16[2*k + 1] << 16);
    }
}

// 16 bytes at a 4-byte aligned address
static __device__ __forceinline__ void custom_q4x_load16_b4(const uint8_t * p, int (&v)[4]) {
    const int * p32 = (const int *) p;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = p32[k];
    }
}

// 16 bytes at an 8-byte aligned address
static __device__ __forceinline__ void custom_q4x_load16_b8(const uint8_t * p, int (&v)[4]) {
    const int2 a = ((const int2 *) p)[0];
    const int2 b = ((const int2 *) p)[1];
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

// 16 bytes at any address: 5 aligned 32-bit loads and funnel shifts instead of 16 byte loads
static __device__ __forceinline__ void custom_q4x_load16_b1(const uint8_t * p, int (&v)[4]) {
    const uintptr_t addr = (uintptr_t) p;
    const uint32_t * w = (const uint32_t *) (addr & ~uintptr_t(3));
    const uint32_t sh = 8*(addr & 3);
    uint32_t x[5];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        x[k] = w[k];
    }
    // the fifth word only holds wanted bytes when the address is unaligned; never read past the block otherwise
    x[4] = sh ? w[4] : 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = (int) __funnelshift_r(x[k], x[k + 1], sh);
    }
}

// ------------------------------------------------------------------------------------------------ types
//
// dot(row, sub, u, ds): sub-block `sub` (32 weights) of a row against one q8_1 block (u = its 8 ints,
// ds = (d, d*sum)). Nibble layouts follow ggml-common.h; the arithmetic mirrors vecdotq.cuh.

struct custom_q4x_q4_0 {
    static constexpr ggml_type type = GGML_TYPE_Q4_0;
    static __device__ __forceinline__ float dot(const void * row, const int sub, const int (&u)[8], const float2 ds) {
        const block_q4_0 * b = (const block_q4_0 *) row + sub;
        int v[4];
        custom_q4x_load16_b1(b->qs, v); // 2-byte aligned: 5 aligned words beat 8 16-bit loads
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi = ggml_cuda_dp4a( v[k]       & 0x0F0F0F0F, u[k],     sumi);
            sumi = ggml_cuda_dp4a((v[k] >> 4) & 0x0F0F0F0F, u[k + 4], sumi);
        }
        return __half2float(b->d) * (sumi*ds.x - 8.0f*ds.y);
    }
};

struct custom_q4x_q4_1 {
    static constexpr ggml_type type = GGML_TYPE_Q4_1;
    static __device__ __forceinline__ float dot(const void * row, const int sub, const int (&u)[8], const float2 ds) {
        const block_q4_1 * b = (const block_q4_1 *) row + sub;
        int v[4];
        custom_q4x_load16_b4(b->qs, v);
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi = ggml_cuda_dp4a( v[k]       & 0x0F0F0F0F, u[k],     sumi);
            sumi = ggml_cuda_dp4a((v[k] >> 4) & 0x0F0F0F0F, u[k + 4], sumi);
        }
        const float2 dm = __half22float2(b->dm);
        return dm.x*ds.x*sumi + dm.y*ds.y;
    }
};

struct custom_q4x_iq4_nl {
    static constexpr ggml_type type = GGML_TYPE_IQ4_NL;
    static __device__ __forceinline__ float dot(const void * row, const int sub, const int (&u)[8], const float2 ds) {
        const block_iq4_nl * b = (const block_iq4_nl *) row + sub;
        int v[4];
        custom_q4x_load16_b1(b->qs, v); // 2-byte aligned: 5 aligned words beat 8 16-bit loads
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 t = get_int_from_table_16(v[k], kvalues_iq4nl);
            sumi = ggml_cuda_dp4a(t.x, u[k],     sumi);
            sumi = ggml_cuda_dp4a(t.y, u[k + 4], sumi);
        }
        return __half2float(b->d) * ds.x * sumi;
    }
};

struct custom_q4x_mxfp4 {
    static constexpr ggml_type type = GGML_TYPE_MXFP4;
    static __device__ __forceinline__ float dot(const void * row, const int sub, const int (&u)[8], const float2 ds) {
        const block_mxfp4 * b = (const block_mxfp4 *) row + sub;
        int v[4];
        custom_q4x_load16_b1(b->qs, v);
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 t = get_int_from_table_16(v[k], kvalues_mxfp4);
            sumi = ggml_cuda_dp4a(t.x, u[k],     sumi);
            sumi = ggml_cuda_dp4a(t.y, u[k + 4], sumi);
        }
        return ggml_cuda_e8m0_to_fp32(b->e) * 0.5f * ds.x * sumi;
    }
};

// 64-weight blocks: sub-block h = (block sub/2, half sub%2), two UE4M3 scales of 16 weights each.
// Within a 16-weight group g, qs[8g + j] holds weight j (low nibble) and j + 8 (high nibble).
struct custom_q4x_nvfp4 {
    static constexpr ggml_type type = GGML_TYPE_NVFP4;
    static __device__ __forceinline__ float dot(const void * row, const int sub, const int (&u)[8], const float2 ds) {
        const block_nvfp4 * b = (const block_nvfp4 *) row + sub/2;
        const int h = sub & 1;
        int v[4];
        custom_q4x_load16_b4(b->qs + 16*h, v);
        float sum = 0.0f;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int2 t0 = get_int_from_table_16(v[2*g + 0], kvalues_mxfp4);
            const int2 t1 = get_int_from_table_16(v[2*g + 1], kvalues_mxfp4);
            int sumi = ggml_cuda_dp4a(t0.x, u[4*g + 0], 0);
            sumi = ggml_cuda_dp4a(t0.y, u[4*g + 2], sumi);
            sumi = ggml_cuda_dp4a(t1.x, u[4*g + 1], sumi);
            sumi = ggml_cuda_dp4a(t1.y, u[4*g + 3], sumi);
            sum += ggml_cuda_ue4m3_to_fp32(b->d[2*h + g]) * float(sumi);
        }
        return sum * ds.x;
    }
};

// 256-weight superblocks with 6-bit sub-block scales; qs of sub-block j are bytes 16j..16j+15 (offset 8)
struct custom_q4x_iq4_xs {
    static constexpr ggml_type type = GGML_TYPE_IQ4_XS;
    static __device__ __forceinline__ float dot(const void * row, const int sub, const int (&u)[8], const float2 ds) {
        const block_iq4_xs * b = (const block_iq4_xs *) row + sub/8;
        const int j = sub & 7;
        int v[4];
        custom_q4x_load16_b8(b->qs + 16*j, v);
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 t = get_int_from_table_16(v[k], kvalues_iq4nl);
            sumi = ggml_cuda_dp4a(t.x, u[k],     sumi);
            sumi = ggml_cuda_dp4a(t.y, u[k + 4], sumi);
        }
        const int ls = ((b->scales_l[j/2] >> (4*(j & 1))) & 0x0F) | (((b->scales_h >> (2*j)) & 0x03) << 4);
        return __half2float(b->d) * ds.x * (sumi*(ls - 32));
    }
};

// ------------------------------------------------------------------------------------------------ kernel

template <typename T, bool has_gate, int G, int U>
__launch_bounds__(4*WARP_SIZE, 8)
static __global__ void mul_mat_vec_q4x_custom(
        const char * x_ptr, const block_q8_1 * y_ptr, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int nsub, const int nrows, const int64_t row_bytes,
        const int nchannels_y, const int64_t stride_channel_x_bytes, const int64_t stride_channel_y,
        const int64_t stride_channel_dst) {
    constexpr int rows_per_warp = WARP_SIZE/G;

    const int lane = threadIdx.x;
    const int j    = lane % G;
    const int row  = (blockIdx.x*4 + threadIdx.y)*rows_per_warp + lane/G;

    ggml_cuda_pdl_sync();
    const int channel_dst = blockIdx.y;
    const int channel_x   = ids ? ids[channel_dst] : 0;
    const int channel_y   = ids ? channel_dst % nchannels_y : 0;

    const block_q8_1 * GGML_CUDA_RESTRICT y = y_ptr + channel_y*stride_channel_y;
    const int64_t x_off = channel_x*stride_channel_x_bytes + int64_t(row)*row_bytes;
    const char * row_x    = x_ptr + x_off;
    const char * row_gate = has_gate ? (const char *) fusion.gate + x_off : nullptr;

    float acc      = 0.0f;
    float acc_gate = 0.0f;
    // rows past the end skip the loop but still take part in the shuffles below
    const int s_end = row < nrows ? nsub : 0;
    for (int s0 = j; s0 < s_end; s0 += G*U) {
#pragma unroll
        for (int k = 0; k < U; ++k) {
            const int s = s0 + k*G;
            if (U > 1 && s >= s_end) {
                break;
            }
            int u[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                u[i] = ((const int *) y[s].qs)[i];
            }
            const float2 ds = __half22float2(y[s].ds);
            acc += T::dot(row_x, s, u, ds);
            if constexpr (has_gate) {
                acc_gate += T::dot(row_gate, s, u, ds);
            }
        }
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int off = G/2; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, off, WARP_SIZE);
        if constexpr (has_gate) {
            acc_gate += __shfl_xor_sync(0xFFFFFFFF, acc_gate, off, WARP_SIZE);
        }
    }

    if (j != 0 || row >= nrows) {
        return;
    }
    const int64_t bias_off = (ids ? channel_x : channel_dst)*stride_channel_dst + row;
    float result = acc;
    // per-tensor/per-expert scale (NVFP4 lane scale), applied before the bias as in the default kernel
    if (fusion.x_scale) {
        result *= ((const float *) fusion.x_scale)[ids ? channel_x : 0];
    }
    if (fusion.x_bias) {
        result += ((const float *) fusion.x_bias)[bias_off];
    }
    if constexpr (has_gate) {
        float gate_value = acc_gate;
        if (fusion.gate_scale) {
            gate_value *= ((const float *) fusion.gate_scale)[ids ? channel_x : 0];
        }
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

template <typename T, bool has_gate, int G, int U>
static void custom_q4x_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, const int nsub, const int nrows, const int64_t row_bytes, const int nchannels_dst,
        const int nchannels_y, const int64_t stride_channel_x_bytes, const int64_t stride_channel_y,
        const int64_t stride_channel_dst, cudaStream_t stream) {
    constexpr int rows_per_cta = 4*(WARP_SIZE/G);
    const dim3 block_nums((nrows + rows_per_cta - 1)/rows_per_cta, nchannels_dst);
    const dim3 block_dims(WARP_SIZE, 4);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q4x_custom<T, has_gate, G, U>, launch_params,
        (const char *) vx, (const block_q8_1 *) vy, ids, fusion, dst, nsub, nrows, row_bytes,
        nchannels_y, stride_channel_x_bytes, stride_channel_y, stride_channel_dst);
}

// tuning (from GGML_CUDA_CUSTOM_Q4X_TUNE="G,U" for experiments; 0 = automatic)
static void custom_q4x_tuning(int & g_force, int & u) {
    static int tg = -1, tu = 1;
    if (tg < 0) {
        tg = 0;
        const char * env = getenv("GGML_CUDA_CUSTOM_Q4X_TUNE");
        if (env) {
            sscanf(env, "%d,%d", &tg, &tu);
            if (tu != 1 && tu != 2) {
                tu = 1;
            }
        }
    }
    g_force = tg;
    u = tu;
}

template <typename T>
static void custom_q4x_dispatch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, const int nsub, const int nrows, const int64_t row_bytes, const int nchannels_dst,
        const int nchannels_y, const int64_t stride_channel_x_bytes, const int64_t stride_channel_y,
        const int64_t stride_channel_dst, cudaStream_t stream) {
    int g_force, u;
    custom_q4x_tuning(g_force, u);
    // lanes per row: a full warp unless the row has too few sub-blocks to keep it busy
    const int g = g_force ? g_force : (nsub >= 64 ? 32 : nsub >= 16 ? 16 : 8);
#define CUSTOM_Q4X_LAUNCH(gate, G, U) custom_q4x_launch<T, gate, G, U>(vx, vy, ids, fusion, dst, nsub, nrows, \
        row_bytes, nchannels_dst, nchannels_y, stride_channel_x_bytes, stride_channel_y, stride_channel_dst, stream)
#define CUSTOM_Q4X_G(gate, U) \
    if (g == 32) { CUSTOM_Q4X_LAUNCH(gate, 32, U); } else if (g == 16) { CUSTOM_Q4X_LAUNCH(gate, 16, U); } else { CUSTOM_Q4X_LAUNCH(gate, 8, U); }
    if (fusion.gate) {
        if (u == 2) { CUSTOM_Q4X_G(true, 2) } else { CUSTOM_Q4X_G(true, 1) }
    } else {
        if (u == 2) { CUSTOM_Q4X_G(false, 2) } else { CUSTOM_Q4X_G(false, 1) }
    }
#undef CUSTOM_Q4X_G
#undef CUSTOM_Q4X_LAUNCH
}

bool ggml_cuda_mul_mat_vec_q4x_custom(
        ggml_type type, const void * vx, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device & fusion, float * dst, int64_t ncols_x, int64_t nrows_x,
        int64_t stride_row_x, int64_t nchannels_dst, int64_t nchannels_y, int64_t stride_channel_x,
        int64_t stride_channel_y, int64_t stride_channel_dst, cudaStream_t stream) {
    if (ncols_x % 32 != 0 || nrows_x <= 0 || nchannels_dst <= 0 || nchannels_dst > 65535 ||
            nrows_x > INT_MAX/2 || ncols_x/32 > INT_MAX || (ids && nchannels_y <= 0)) {
        return false;
    }
    // strides are in blocks; the kernel works in bytes
    const int64_t bsize = ggml_type_size(type);
    const int nsub = (int) (ncols_x/32);
    const int64_t row_bytes = stride_row_x*bsize;
    const int64_t chan_bytes = stride_channel_x*bsize;
#define CUSTOM_Q4X_TYPE(T) custom_q4x_dispatch<T>(vx, vy, ids, fusion, dst, nsub, (int) nrows_x, row_bytes, \
        (int) nchannels_dst, (int) nchannels_y, chan_bytes, stride_channel_y, stride_channel_dst, stream); return true
    switch (type) {
        case GGML_TYPE_Q4_0:   CUSTOM_Q4X_TYPE(custom_q4x_q4_0);
        case GGML_TYPE_Q4_1:   CUSTOM_Q4X_TYPE(custom_q4x_q4_1);
        case GGML_TYPE_IQ4_NL: CUSTOM_Q4X_TYPE(custom_q4x_iq4_nl);
        case GGML_TYPE_MXFP4:  CUSTOM_Q4X_TYPE(custom_q4x_mxfp4);
        case GGML_TYPE_NVFP4:
            if (ncols_x % 64 != 0) {
                return false;
            }
            CUSTOM_Q4X_TYPE(custom_q4x_nvfp4);
        case GGML_TYPE_IQ4_XS:
            if (ncols_x % QK_K != 0) {
                return false;
            }
            CUSTOM_Q4X_TYPE(custom_q4x_iq4_xs);
        default:
            return false;
    }
#undef CUSTOM_Q4X_TYPE
}

bool ggml_cuda_custom_q4_use(ggml_type type, int cc) {
    // "1"/"0" = all/none; a comma-separated list of type names (e.g. "q4_K,q5_K") = exactly those types
    static const char * env_list = nullptr;
    static const int mode = []() {
        const char * env = getenv("GGML_CUDA_CUSTOM_Q4_KERNELS");
        if (env == nullptr || *env == 0) {
            return -1;
        }
        if (env[0] == 'q' || env[0] == 'i' || env[0] == 'm' || env[0] == 'n') {
            env_list = env;
            return 2;
        }
        return atoi(env) != 0 ? 1 : 0;
    }();
    const bool supported = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 ||
        type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4 ||
        type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
    if (!supported || mode == 0) {
        return false;
    }
    if (mode == 1) {
        return true;
    }
    if (mode == 2) {
        const char * name = ggml_type_name(type);
        const size_t len = strlen(name);
        for (const char * p = env_list; *p; ) {
            const char * e = strchr(p, ',');
            const size_t n = e ? (size_t) (e - p) : strlen(p);
            if (n == len && strncasecmp(p, name, n) == 0) {
                return true;
            }
            if (!e) {
                break;
            }
            p = e + 1;
        }
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false;
    }
    // automatic: only where the custom kernel decoded faster than the default MMVQ on that GPU generation
    // (end-to-end decode). Generations without measurements keep the defaults.
    if (cc < GGML_CUDA_CC_VOLTA) {
        // Pascal (Tesla P100, sm_60), Qwen3.5-4B / Llama-3.1-8B: Q4_K +9/+23%, MXFP4 +14/+22%,
        // IQ4_XS +13/+17%, NVFP4 +5/+10%; Q4_0 -3/-6%, IQ4_NL +1/0%, Q4_1 -1/-8% (default kept)
        return type == GGML_TYPE_Q4_K || type == GGML_TYPE_MXFP4 || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_NVFP4;
    }
    if (cc >= GGML_CUDA_CC_BLACKWELL) {
        // Blackwell (DGX Spark GB10, sm_121): Q4_K +0.2..2.7% decode on four models; single-token 4096x14336
        // kernel time: Q4_0 +7.6%, Q4_K +6.6%, MXFP4 0%, IQ4_NL -1%, Q4_1 -5%, IQ4_XS -5%, NVFP4 -10%.
        // Q6_K: 27B shapes +11..14% kernel time, Qwen3.8-27B UD-Q4_K_M decode +0.9%. Q5_K: +6..15% kernel time
        // in isolation but no gain inside the model (default kept).
        return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q6_K;
    }
    return false;
}
