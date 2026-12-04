#include "custom-q4-kernels.cuh"
#include "vecdotq.cuh"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <strings.h>

// 0o: custom mat-vec kernels for small batches of 2-8 tokens (speculative decoding verification), plain
// 2-D MUL_MAT without fusion. Each lane loads and decodes its weights once and accumulates all NC tokens;
// the default MMVQ kernel for these batch sizes uses 2 warps of 64 threads per 2 rows and re-reads the
// weights per row group. Integer dot products are exact (dp4a); only the float accumulation order differs
// from the default path.
//
// A warp computes R rows (2 by default, so every activation load serves two rows) over all tokens.

static __device__ __forceinline__ uint32_t custom_nc_byte(const uint32_t w, const int i) {
    return (w >> (8*i)) & 0xFF;
}

// one output per (row, token): after the xor reduction over the warp every lane holds all sums;
// lane r*NC + c stores row row0 + r, token c
template <int NC, int R>
static __device__ __forceinline__ void custom_nc_store(
        float (&acc)[NC][R], float * dst, const int row0, const int nrows, const int lane, const int64_t stride_col_dst) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
                acc[c][r] += __shfl_xor_sync(0xFFFFFFFF, acc[c][r], off, WARP_SIZE);
            }
        }
    }
    const int c = lane % NC;
    const int r = lane / NC;
    if (r >= R || row0 + r >= nrows) {
        return;
    }
    float v = 0.0f;
#pragma unroll
    for (int cc = 0; cc < NC; ++cc) {
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            if (cc == c && rr == r) {
                v = acc[cc][rr];
            }
        }
    }
    dst[c*stride_col_dst + row0 + r] = v;
}

// ------------------------------------------------------------------------------------------------ Q4_K
//
// L lanes per superblock (4: 32 bytes of qs each, 8: 16 bytes), 32/L superblock slots, R rows per lane:
// each activation value loaded is used for R rows (the default kernel's 2 rows per thread for 5-8 tokens).

template <int NC, int L, int R>
__launch_bounds__(4*WARP_SIZE, 8)
static __global__ void mul_mat_vec_q4_k_nc(
        const block_q4_K * x, const block_q8_1 * y, float * dst, const int nblk, const int nrows,
        const int64_t stride_row_x, const int64_t stride_col_y, const int64_t stride_col_dst) {
    constexpr int S  = WARP_SIZE/L;    // superblock slots per row
    constexpr int NI = 32/L;           // ints of qs per lane
    constexpr int H  = L/4;            // lanes per 32-byte qs chunk

    const int lane = threadIdx.x;
    const int sbl  = lane % L;
    const int slot = lane / L;
    const int pair = sbl / H;
    const int h    = sbl % H;
    const int row0 = (blockIdx.x*4 + threadIdx.y)*R;

    ggml_cuda_pdl_sync();

    float acc[NC][R];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[c][r] = 0.0f;
        }
    }

    const int kb_end = row0 < nrows ? nblk : 0;
    for (int kb = slot; kb < kb_end; kb += S) {
        int   q[R][NI];
        int   sc0[R], sc1[R], m0[R], m1[R];
        float2 dm[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            // rows past the end re-read the last row; their results are not stored
            const int row = min(row0 + r, nrows - 1);
            const block_q4_K * bx = x + int64_t(row)*stride_row_x + kb;
            const int4 * qx = (const int4 *) (bx->qs + 32*pair + 4*NI*h);
#pragma unroll
            for (int i = 0; i < NI/4; ++i) {
                const int4 t = qx[i];
                q[r][4*i + 0] = t.x; q[r][4*i + 1] = t.y; q[r][4*i + 2] = t.z; q[r][4*i + 3] = t.w;
            }
            const uint32_t * s = (const uint32_t *) bx->scales;
            const uint32_t w0 = s[0];
            const uint32_t w1 = s[1];
            const uint32_t w2 = s[2];
            const int qs = 2*(pair & 1);
            if (pair < 2) {
                sc0[r] = custom_nc_byte(w0, qs + 0) & 63;
                sc1[r] = custom_nc_byte(w0, qs + 1) & 63;
                m0[r]  = custom_nc_byte(w1, qs + 0) & 63;
                m1[r]  = custom_nc_byte(w1, qs + 1) & 63;
            } else {
                sc0[r] = (custom_nc_byte(w2, qs + 0) & 0xF) | ((custom_nc_byte(w0, qs + 0) >> 6) << 4);
                sc1[r] = (custom_nc_byte(w2, qs + 1) & 0xF) | ((custom_nc_byte(w0, qs + 1) >> 6) << 4);
                m0[r]  = (custom_nc_byte(w2, qs + 0) >>  4) | ((custom_nc_byte(w1, qs + 0) >> 6) << 4);
                m1[r]  = (custom_nc_byte(w2, qs + 1) >>  4) | ((custom_nc_byte(w1, qs + 1) >> 6) << 4);
            }
            dm[r] = __half22float2(bx->dm);
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1 * by = y + c*stride_col_y + 8*kb + 2*pair;
            int dot0[R], dot1[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                dot0[r] = 0;
                dot1[r] = 0;
            }
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int k = 0; k < NI; ++k) {
                const int u0 = ((const int *) by[0].qs)[NI*h + k];
                const int u1 = ((const int *) by[1].qs)[NI*h + k];
                s0 = ggml_cuda_dp4a(0x01010101, u0, s0);
                s1 = ggml_cuda_dp4a(0x01010101, u1, s1);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    dot0[r] = ggml_cuda_dp4a( q[r][k]       & 0x0F0F0F0F, u0, dot0[r]);
                    dot1[r] = ggml_cuda_dp4a((q[r][k] >> 4) & 0x0F0F0F0F, u1, dot1[r]);
                }
            }
            const float d0 = __low2float(by[0].ds);
            const float d1 = __low2float(by[1].ds);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float sd = d0*(dot0[r]*sc0[r]) + d1*(dot1[r]*sc1[r]);
                const float sm = d0*(s0*m0[r]) + d1*(s1*m1[r]);
                acc[c][r] += dm[r].x*sd - dm[r].y*sm;
            }
        }
    }

    ggml_cuda_pdl_lc();
    custom_nc_store<NC, R>(acc, dst, row0, nrows, lane, stride_col_dst);
}

// ------------------------------------------------------------------------------------------------ IQ4_XS
//
// one lane per 32-weight sub-block (16 bytes of qs, 8-byte aligned), a warp per R rows

template <int NC, int R>
__launch_bounds__(4*WARP_SIZE, 6)
static __global__ void mul_mat_vec_iq4_xs_nc(
        const char * x, const block_q8_1 * y, float * dst, const int nsub, const int nrows,
        const int64_t row_bytes, const int64_t stride_col_y, const int64_t stride_col_dst) {
    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x*4 + threadIdx.y)*R;

    ggml_cuda_pdl_sync();

    float acc[NC][R];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[c][r] = 0.0f;
        }
    }

    const int s_end = row0 < nrows ? nsub : 0;
    for (int s = lane; s < s_end; s += WARP_SIZE) {
        const int jj = s & 7;
        int   t[R][8];
        float dl[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, nrows - 1);
            const block_iq4_xs * b = (const block_iq4_xs *) (x + int64_t(row)*row_bytes) + s/8;
            const int2 a0 = ((const int2 *) (b->qs + 16*jj))[0];
            const int2 a1 = ((const int2 *) (b->qs + 16*jj))[1];
            const int v[4] = { a0.x, a0.y, a1.x, a1.y };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int2 tk = get_int_from_table_16(v[k], kvalues_iq4nl);
                t[r][k]     = tk.x;
                t[r][k + 4] = tk.y;
            }
            const int ls = ((b->scales_l[jj/2] >> (4*(jj & 1))) & 0x0F) | (((b->scales_h >> (2*jj)) & 0x03) << 4);
            dl[r] = __half2float(b->d) * (ls - 32);
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1 * by = y + c*stride_col_y + s;
            int sumi[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                sumi[r] = 0;
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int u = ((const int *) by->qs)[k];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    sumi[r] = ggml_cuda_dp4a(t[r][k], u, sumi[r]);
                }
            }
            const float d8 = __low2float(by->ds);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[c][r] += dl[r] * d8 * sumi[r];
            }
        }
    }

    ggml_cuda_pdl_lc();
    custom_nc_store<NC, R>(acc, dst, row0, nrows, lane, stride_col_dst);
}

// ------------------------------------------------------------------------------------------------ launch

// tuning for experiments: GGML_CUDA_CUSTOM_NC_TUNE="L,R" (Q4_K lanes per superblock 4/8, rows per lane 1/2)
static void custom_nc_tuning(int & l, int & r) {
    static int tl = -1, tr = 2;
    if (tl < 0) {
        tl = 8;
        const char * env = getenv("GGML_CUDA_CUSTOM_NC_TUNE");
        if (env) {
            sscanf(env, "%d,%d", &tl, &tr);
        }
        if (tl != 4 && tl != 8) {
            tl = 8;
        }
        if (tr != 1 && tr != 2) {
            tr = 2;
        }
    }
    l = tl;
    r = tr;
}

template <int NC>
static bool custom_nc_launch(
        ggml_type type, const void * vx, const void * vy, float * dst, const int64_t ncols_x, const int nrows,
        const int64_t stride_row_x, const int64_t stride_col_y, const int64_t stride_col_dst, cudaStream_t stream) {
    int l, r;
    custom_nc_tuning(l, r);
    const dim3 block_dims(WARP_SIZE, 4);
    const dim3 block_nums((nrows + 4*r - 1)/(4*r));
    const ggml_cuda_kernel_launch_params params(block_nums, block_dims, 0, stream);
    if (type == GGML_TYPE_Q4_K) {
        const int nblk = (int) (ncols_x/QK_K);
        if (nblk < WARP_SIZE/l) {
            return false; // too short to fill the slots: default kernel
        }
#define CUSTOM_NC_Q4_K(L, R) ggml_cuda_kernel_launch(mul_mat_vec_q4_k_nc<NC, L, R>, params, \
            (const block_q4_K *) vx, (const block_q8_1 *) vy, dst, nblk, nrows, stride_row_x, stride_col_y, stride_col_dst)
        if (l == 8) {
            if (r == 2) { CUSTOM_NC_Q4_K(8, 2); } else { CUSTOM_NC_Q4_K(8, 1); }
        } else {
            if (r == 2) { CUSTOM_NC_Q4_K(4, 2); } else { CUSTOM_NC_Q4_K(4, 1); }
        }
#undef CUSTOM_NC_Q4_K
        return true;
    }
    // IQ4_XS
    const int nsub = (int) (ncols_x/32);
    if (nsub < WARP_SIZE) {
        return false;
    }
    const int64_t row_bytes = stride_row_x*(int64_t) sizeof(block_iq4_xs);
#define CUSTOM_NC_IQ4_XS(R) ggml_cuda_kernel_launch(mul_mat_vec_iq4_xs_nc<NC, R>, params, \
            (const char *) vx, (const block_q8_1 *) vy, dst, nsub, nrows, row_bytes, stride_col_y, stride_col_dst)
    if (r == 2) { CUSTOM_NC_IQ4_XS(2); } else { CUSTOM_NC_IQ4_XS(1); }
#undef CUSTOM_NC_IQ4_XS
    return true;
}

bool ggml_cuda_mul_mat_vec_nc_custom(
        ggml_type type, const void * vx, const void * vy, float * dst, int64_t ncols_x, int64_t nrows_x,
        int64_t ncols_dst, int64_t stride_row_x, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream) {
    if (ncols_dst < 2 || ncols_dst > 8 || ncols_x % QK_K != 0 || nrows_x <= 0 || nrows_x > INT_MAX/2) {
        return false;
    }
    if (type != GGML_TYPE_Q4_K && type != GGML_TYPE_IQ4_XS) {
        return false;
    }
    if (type == GGML_TYPE_Q4_K && ((uintptr_t) vx % 16 != 0 || (stride_row_x*sizeof(block_q4_K)) % 16 != 0)) {
        return false;
    }
    if (type == GGML_TYPE_IQ4_XS && ((uintptr_t) vx % 8 != 0 || (stride_row_x*sizeof(block_iq4_xs)) % 8 != 0)) {
        return false;
    }
#define CUSTOM_NC(N) return custom_nc_launch<N>(type, vx, vy, dst, ncols_x, (int) nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream)
    switch (ncols_dst) {
        case 2: CUSTOM_NC(2);
        case 3: CUSTOM_NC(3);
        case 4: CUSTOM_NC(4);
        case 5: CUSTOM_NC(5);
        case 6: CUSTOM_NC(6);
        case 7: CUSTOM_NC(7);
        default: CUSTOM_NC(8);
    }
#undef CUSTOM_NC
}

bool ggml_cuda_custom_nc_use(ggml_type type, int cc) {
    // GGML_CUDA_CUSTOM_NC_KERNELS: "1"/"0" = all/none, or a comma-separated list of type names;
    // unset = automatic, and off whenever the custom kernels are disabled (GGML_CUDA_CUSTOM_Q4_KERNELS=0)
    static const char * env_list = nullptr;
    static const int mode = []() {
        const char * env = getenv("GGML_CUDA_CUSTOM_NC_KERNELS");
        if (env == nullptr || *env == 0) {
            const char * q4 = getenv("GGML_CUDA_CUSTOM_Q4_KERNELS");
            return (q4 && *q4 == '0') ? 0 : -1;
        }
        if (env[0] == 'q' || env[0] == 'i' || env[0] == 'Q' || env[0] == 'I') {
            env_list = env;
            return 2;
        }
        return atoi(env) != 0 ? 1 : 0;
    }();
    const bool supported = type == GGML_TYPE_Q4_K || type == GGML_TYPE_IQ4_XS;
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
    // automatic: where the kernel was measured faster than the default MMVQ
    if (cc >= GGML_CUDA_CC_BLACKWELL) {
        // DGX Spark GB10, 27B shapes (17408x5120, 5120x17408, 248320x5120), 2-8 tokens: IQ4_XS +3..17% kernel
        // time (~200 us for 17408x5120 at every batch size). Q4_K -1..-13% in every layout tried (lanes per
        // superblock 4/8, rows per warp 1/2, 6 or 8 CTAs per SM): default kept.
        return type == GGML_TYPE_IQ4_XS;
    }
    return false;
}
