// 0o: single-token decode (mat-vec) for Tesla P100 (GP100, sm_60) with FP16 arithmetic.
//
// GP100 runs HFMA2 at twice the FP32 rate but has no DP4A, so the default q8_1 x int8 path spends most of its time on
// emulated integer dot products. Here the activation is converted once per matmul to FP16, normalized per 32 values
// (|x/s| <= 1, so FP16 sums cannot overflow), with the exact FP32 sum of every 32 values kept for the K-quant minimums.
// Weights are turned into FP16 with the magic-number trick (nibble | 0x6400 = 1024 + q, minus 1032 -> q - 8, exact)
// and multiplied with HFMA2. Measured nmse vs an exact reference ~1e-7 (the q8_1 path: ~1e-4).
//
// Layout (the activation access decides the speed): one warp streams one weight row contiguously, lane = (superblock
// kb%8, 64-value chunk jj), 8 superblocks per step. The CTA copies the whole activation vector into shared memory once,
// transposed so that the 32 lanes of a warp read 512 consecutive bytes per load. Rows are spread grid-stride over the
// warps. P100, Q4_K 12288x4096: 474 GB/s, 4096x12288: 455 GB/s (default kernel ~310 GB/s, streaming read 605 GB/s).

#include "gp100-fp16-mmv.cuh"

// activation reuse across matmuls on the same src1 within one graph (mmq.cu); layouts 100+ are this file's
const char * ggml_cuda_mmq_cache_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, int64_t ne10_padded, int64_t ne11, bool native_fp4, bool dedup_bcast, int layout);
const char * ggml_cuda_mmq_cache_store(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, int64_t ne10_padded, int64_t ne11, bool native_fp4, bool dedup_bcast, size_t nbytes, int layout);

// prepared activations: reuse them for the next matmul on the same src1 (Q/K/V, gate/up) when the cache is active
static char * gp100_act_buffer(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const int layout, const size_t nbytes, bool & hit, ggml_cuda_pool_alloc<char> & tmp) {
    if (ctx.mmq_reuse) {
        const char * p = ggml_cuda_mmq_cache_lookup(ctx, src0, src1, nullptr, src1->ne[0], 1, false, false, layout);
        if (p) {
            hit = true;
            return const_cast<char *>(p);
        }
        hit = false;
        return const_cast<char *>(ggml_cuda_mmq_cache_store(ctx, src0, src1, nullptr, src1->ne[0], 1, false, false, nbytes, layout));
    }
    hit = false;
    tmp.alloc(nbytes);
    return tmp.ptr;
}

namespace {

constexpr int GP100_NW = 16;    // warps per CTA

static __device__ __forceinline__ half2 gp100_u2h(const uint32_t v) {
    half2 h;
    memcpy(&h, &v, sizeof(h));
    return h;
}

// (a & m) | e in one LOP3 (constants kept in registers, Pascal LOP3 takes no immediates)
static __device__ __forceinline__ uint32_t gp100_and_or(const uint32_t a, const uint32_t m, const uint32_t e) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(m), "r"(e));
    return r;
}

// activation chunk c = kb*4 + jj (64 values of superblock kb, values 64jj..64jj+63) -> lane slot (kb%8)*4 + jj of
// group kb/8; FP16 values normalized per 32, permuted per 4 as [x0, x2, x1, x3] (pairs the nibbles of bytes 0/2 and
// 1/3 of a 32-bit weight word); xc = (scale lo, scale hi, sum lo, sum hi)
static __global__ void gp100_prep_k64(const float * __restrict__ x, uint4 * __restrict__ xt, float4 * __restrict__ xc, const int nsb) {
    // 8 threads per 64-value chunk, thread i writes uint4 i (values 8i..8i+7); 4 threads per 32-value sub-block
    const int gt = blockIdx.x*blockDim.x + threadIdx.x;
    const int c = gt >> 3, i = gt & 7;
    const int nsb_pad = (nsb + 7) & ~7;
    if (c >= nsb_pad*4) {
        return;
    }
    const int kb = c / 4, jj = c % 4;
    const int ln = (kb % 8)*4 + jj, g = kb / 8;
    float v[8];
    if (kb < nsb) {
        const float4 * p = (const float4 *) (x + (size_t) kb*QK_K + 64*jj + 8*i);
        const float4 a = p[0], b = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        for (int j = 0; j < 8; ++j) v[j] = 0.0f;
    }
    float m = 0.0f, sm = 0.0f;
    for (int j = 0; j < 8; ++j) {
        m = fmaxf(m, fabsf(v[j]));
        sm += v[j];
    }
    // reduce over the 4 threads of the sub-block (lanes i&~3 .. i|3 within the 8-thread chunk)
    m  = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, 1)); m  = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, 2));
    sm += __shfl_xor_sync(0xFFFFFFFF, sm, 1);         sm += __shfl_xor_sync(0xFFFFFFFF, sm, 2);
    const float sc = m > 0.0f ? m : 1.0f;
    const half2 h0 = __floats2half2_rn(v[0]/sc, v[2]/sc), h1 = __floats2half2_rn(v[1]/sc, v[3]/sc);
    const half2 h2 = __floats2half2_rn(v[4]/sc, v[6]/sc), h3 = __floats2half2_rn(v[5]/sc, v[7]/sc);
    uint4 o;
    memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4); memcpy(&o.z, &h2, 4); memcpy(&o.w, &h3, 4);
    xt[((size_t) g*8 + i)*32 + ln] = o;
    // sub-block scales and sums from threads 0 (values 0..31) and 4 (values 32..63)
    const float sc_hi = __shfl_down_sync(0xFFFFFFFF, sc, 4), sm_hi = __shfl_down_sync(0xFFFFFFFF, sm, 4);
    if (i == 0) {
        xc[(size_t) g*32 + ln] = kb < nsb ? make_float4(sc, sc_hi, sm, sm_hi) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// Q4_K: 64-value chunk jj of a superblock: low nibbles of qs[32jj..32jj+31] = sub-block 2jj, high nibbles = 2jj+1
// Q5_K (Q5 = true): the same with qh[32] (bit 2jj of byte l -> +16 for the low value, bit 2jj+1 -> +16 for the high);
// values are q - 16, the offset is folded into the sum term
template <bool Q5>
static __device__ __forceinline__ float gp100_q4k_chunk(const uint4 w0, const uint4 w1, const uint4 hd, const int jj,
        const uint4 * xv, const float4 sc4, const uint32_t M0, const uint32_t M1, const uint32_t E,
        const uint4 qh0 = make_uint4(0, 0, 0, 0), const uint4 qh1 = make_uint4(0, 0, 0, 0)) {
    constexpr float off = Q5 ? 16.0f : 8.0f;
    const half2 klo = __float2half2_rn(-1024.0f - off), k16 = __float2half2_rn(1.0f/16.0f), khi = __float2half2_rn(-64.0f - off);
    half2 alo0 = __float2half2_rn(0.0f), alo1 = alo0, ahi0 = alo0, ahi1 = alo0;
    const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    const uint32_t hq[8] = {qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t w = wv[i], v = w >> 8;
        uint32_t lw = gp100_and_or(w, M0, E), lv = gp100_and_or(v, M0, E);
        uint32_t hw = gp100_and_or(w, M1, E), hv = gp100_and_or(v, M1, E);
        if constexpr (Q5) {
            const uint32_t hl = hq[i] >> (2*jj), hl8 = hl >> 8;   // bit 0 of each byte: low value, bit 1: high value
            lw = gp100_and_or(hl  << 4, 0x00100010u, lw); lv = gp100_and_or(hl8 << 4, 0x00100010u, lv);
            hw = gp100_and_or(hl  << 7, 0x01000100u, hw); hv = gp100_and_or(hl8 << 7, 0x01000100u, hv);
        }
        const half2 l02 = __hadd2(gp100_u2h(lw), klo);           // q - off of bytes 0, 2 (low nibbles)
        const half2 l13 = __hadd2(gp100_u2h(lv), klo);           // bytes 1, 3
        const half2 h02 = __hfma2(gp100_u2h(hw), k16, khi);      // high nibbles: (1024 + 16q)/16 - 64 - off
        const half2 h13 = __hfma2(gp100_u2h(hv), k16, khi);
        const uint4 xa = xv[i >> 1], xb = xv[4 + (i >> 1)];
        alo0 = __hfma2(l02, gp100_u2h((i & 1) ? xa.z : xa.x), alo0);
        alo1 = __hfma2(l13, gp100_u2h((i & 1) ? xa.w : xa.y), alo1);
        ahi0 = __hfma2(h02, gp100_u2h((i & 1) ? xb.z : xb.x), ahi0);
        ahi1 = __hfma2(h13, gp100_u2h((i & 1) ? xb.w : xb.y), ahi1);
    }
    const float2 fl = __half22float2(__hadd2(alo0, alo1));
    const float2 fh = __half22float2(__hadd2(ahi0, ahi1));
    // scales/mins of sub-blocks 2jj, 2jj+1 from the 12 scale bytes (words y, z, w of the header)
    const uint32_t q0 = hd.y, q1 = hd.z, q2 = hd.w;
    int sc0, m0, sc1, m1;
    if (jj < 2) {
        sc0 = (q0 >> (16*jj))     & 63; m0 = (q1 >> (16*jj))     & 63;
        sc1 = (q0 >> (16*jj + 8)) & 63; m1 = (q1 >> (16*jj + 8)) & 63;
    } else {
        const int o = 16*(jj - 2);
        sc0 = ((q2 >> o)       & 0xF) | (((q0 >> (o + 6))  & 3) << 4);
        m0  = ((q2 >> (o + 4)) & 0xF) | (((q1 >> (o + 6))  & 3) << 4);
        sc1 = ((q2 >> (o + 8)) & 0xF) | (((q0 >> (o + 14)) & 3) << 4);
        m1  = ((q2 >> (o + 12))& 0xF) | (((q1 >> (o + 14)) & 3) << 4);
    }
    const float2 ddm = __half22float2(gp100_u2h(hd.x));
    const float dsc0 = ddm.x*sc0, dsc1 = ddm.x*sc1;
    // sum (d sc q - dmin m) x = d sc s sum((q-8) x/s) + (8 d sc - dmin m) sum(x)
    return dsc0*sc4.x*(fl.x + fl.y) + (off*dsc0 - ddm.y*m0)*sc4.z
         + dsc1*sc4.y*(fh.x + fh.y) + (off*dsc1 - ddm.y*m1)*sc4.w;
}

template <bool Q5>
static __global__ void __launch_bounds__(GP100_NW*WARP_SIZE) gp100_mmv_q4k(
        const uint8_t * __restrict__ W, const uint4 * __restrict__ XT, const float4 * __restrict__ XC,
        float * __restrict__ dst, const int nsb, const int nrows, const int64_t row_bytes) {
    // header (d, dmin, scales) = bytes 0..15 for both types; qs at 16 (Q4_K) / 48 (Q5_K, after qh[32] at 16)
    constexpr int bsize = Q5 ? sizeof(block_q5_K) : sizeof(block_q4_K);
    constexpr int qs_off = Q5 ? 48 : 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    extern __shared__ uint4 gp100_sx[];
    const int nsb_pad = (nsb + 7) & ~7;
    float4 * sc = (float4 *) (gp100_sx + nsb_pad*32);
    const int tid = threadIdx.x + WARP_SIZE*threadIdx.y;
    for (int i = tid; i < nsb_pad*32; i += GP100_NW*WARP_SIZE) {
        gp100_sx[i] = __ldg(XT + i);
    }
    for (int i = tid; i < nsb_pad*4; i += GP100_NW*WARP_SIZE) {
        sc[i] = __ldg(XC + i);
    }
    __syncthreads();

    uint32_t M0, M1, E;
    asm volatile("mov.b32 %0, 0x000F000F;" : "=r"(M0));
    asm volatile("mov.b32 %0, 0x00F000F0;" : "=r"(M1));
    asm volatile("mov.b32 %0, 0x64006400;" : "=r"(E));
    const int lane = threadIdx.x, jj = lane & 3, sbl = lane >> 2;
    const int nwt = gridDim.x*GP100_NW;
    for (int row = blockIdx.x*GP100_NW + threadIdx.y; row < nrows; row += nwt) {
        float acc = 0.0f;
        for (int kb = sbl; kb < nsb; kb += 8) {
            const uint8_t * b = W + row*row_bytes + (int64_t) kb*bsize;
            const uint4 w0 = __ldg((const uint4 *) (b + qs_off + 32*jj));
            const uint4 w1 = __ldg((const uint4 *) (b + qs_off + 32*jj + 16));
            const uint4 hd = __ldg((const uint4 *) b);
            uint4 qh0 = make_uint4(0, 0, 0, 0), qh1 = qh0;
            if constexpr (Q5) {
                qh0 = __ldg((const uint4 *) (b + 16));
                qh1 = __ldg((const uint4 *) (b + 32));
            }
            const uint4 * xa = gp100_sx + ((kb >> 3)*8)*32 + lane;
            uint4 xv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                xv[i] = xa[32*i];
            }
            acc += gp100_q4k_chunk<Q5>(w0, w1, hd, jj, xv, sc[(kb >> 3)*32 + lane], M0, M1, E, qh0, qh1);
        }
        acc = warp_reduce_sum<WARP_SIZE>(acc);
        if (lane == 0) {
            dst[row] = acc;
        }
    }
#else
    GGML_UNUSED_VARS(W, XT, XC, dst, nsb, nrows, row_bytes);
    NO_DEVICE_CODE;
#endif
}


// ---- Q6_K: ql[128], qh[64], int8 scales[16], half d (210 bytes: odd superblocks start 2 bytes off a 4-byte boundary)
// value groups of the half n (0/1): g0 = ql[64n+l] low | qh[32n+l] bits 0-1 -> 128n + l, g1 = ql[64n+32+l] low | bits 2-3
// -> 128n+32+l, g2 = ql[64n+l] high | bits 4-5 -> 128n+64+l, g3 = ql[64n+32+l] high | bits 6-7 -> 128n+96+l; scale
// index 8n + l/16 + 2g. Lane task t = (n, lq): l = 8lq..8lq+7, 32 values; 8 lanes per superblock, 4 superblocks per
// warp step (lane = (kb%4)*8 + t). Activation chunk (kb, t): uint4 g = the 8 values of group g, permuted per 4.

static __global__ void gp100_prep_q6k(const float * __restrict__ x, uint4 * __restrict__ xt, float * __restrict__ xc, const int nsb) {
    // 4 threads per 32-value chunk (kb, t), thread g writes group g (8 values)
    const int gt = blockIdx.x*blockDim.x + threadIdx.x;
    const int c = gt >> 2, gg = gt & 3;
    const int nsb_pad = (nsb + 3) & ~3;
    if (c >= nsb_pad*8) {
        return;
    }
    const int kb = c / 8, t = c % 8, n = t >> 2, lq = t & 3;
    const int ln = (kb % 4)*8 + t, grp = kb / 4;
    float v[8];
    if (kb < nsb) {
        const float4 * p = (const float4 *) (x + (size_t) kb*QK_K + 128*n + 32*gg + 8*lq);
        const float4 a = p[0], b = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        for (int j = 0; j < 8; ++j) v[j] = 0.0f;
    }
    float m = 0.0f;
    for (int j = 0; j < 8; ++j) {
        m = fmaxf(m, fabsf(v[j]));
    }
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, 1)); m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, 2));
    const float sc = m > 0.0f ? m : 1.0f;
    const half2 h0 = __floats2half2_rn(v[0]/sc, v[2]/sc), h1 = __floats2half2_rn(v[1]/sc, v[3]/sc);
    const half2 h2 = __floats2half2_rn(v[4]/sc, v[6]/sc), h3 = __floats2half2_rn(v[5]/sc, v[7]/sc);
    uint4 o;
    memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4); memcpy(&o.z, &h2, 4); memcpy(&o.w, &h3, 4);
    xt[((size_t) grp*4 + gg)*32 + ln] = o;
    if (gg == 0) {
        xc[(size_t) grp*32 + ln] = kb < nsb ? sc : 0.0f;
    }
}

// 8 bytes at a 2-byte aligned address as two words (aligned loads + funnel shift)
static __device__ __forceinline__ uint2 gp100_ld8(const uint8_t * p) {
    const uint32_t * a = (const uint32_t *) ((uintptr_t) p & ~(uintptr_t) 3);
    const uint32_t w0 = __ldg(a), w1 = __ldg(a + 1);
    if (((uintptr_t) p & 3) == 0) {
        return make_uint2(w0, w1);
    }
    const uint32_t w2 = __ldg(a + 2);
    return make_uint2(__funnelshift_r(w0, w1, 16), __funnelshift_r(w1, w2, 16));
}

static __global__ void __launch_bounds__(GP100_NW*WARP_SIZE) gp100_mmv_q6k(
        const uint8_t * __restrict__ W, const uint4 * __restrict__ XT, const float * __restrict__ XC,
        float * __restrict__ dst, const int nsb, const int nrows, const int64_t row_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    extern __shared__ uint4 gp100_sx[];
    const int nsb_pad = (nsb + 3) & ~3;
    float * sc = (float *) (gp100_sx + nsb_pad*32);
    const int tid = threadIdx.x + WARP_SIZE*threadIdx.y;
    for (int i = tid; i < nsb_pad*32; i += GP100_NW*WARP_SIZE) {
        gp100_sx[i] = __ldg(XT + i);
    }
    for (int i = tid; i < nsb_pad*8; i += GP100_NW*WARP_SIZE) {
        sc[i] = __ldg(XC + i);
    }
    __syncthreads();

    uint32_t M0, M1, MQL, MQH, E;
    asm volatile("mov.b32 %0, 0x000F000F;" : "=r"(M0));
    asm volatile("mov.b32 %0, 0x00F000F0;" : "=r"(M1));
    asm volatile("mov.b32 %0, 0x00300030;" : "=r"(MQL));
    asm volatile("mov.b32 %0, 0x03000300;" : "=r"(MQH));
    asm volatile("mov.b32 %0, 0x64006400;" : "=r"(E));
    const half2 k1056 = __float2half2_rn(-1056.0f), k16 = __float2half2_rn(1.0f/16.0f), k96 = __float2half2_rn(-96.0f);
    const int lane = threadIdx.x, t = lane & 7, n = t >> 2, lq = t & 3;
    const int nwt = gridDim.x*GP100_NW;
    for (int row = blockIdx.x*GP100_NW + threadIdx.y; row < nrows; row += nwt) {
        float acc = 0.0f;
        for (int kb = lane >> 3; kb < nsb; kb += 4) {
            const uint8_t * b = W + row*row_bytes + (int64_t) kb*sizeof(block_q6_K);
            const uint2 qa = gp100_ld8(b + 64*n + 8*lq);
            const uint2 qb = gp100_ld8(b + 64*n + 32 + 8*lq);
            const uint2 qh = gp100_ld8(b + 128 + 32*n + 8*lq);
            const uint2 s8 = gp100_ld8(b + 192 + 8*n);
            const float d  = __half2float(__ushort_as_half(__ldg((const unsigned short *) (b + 208))));
            const uint4 * xa = gp100_sx + ((kb >> 2)*4)*32 + lane;
            half2 a[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                a[g] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t w1 = u ? qa.y : qa.x, w2 = u ? qb.y : qb.x, h = u ? qh.y : qh.x;
                const uint32_t v1 = w1 >> 8, v2 = w2 >> 8, hv = h >> 8;
                const uint32_t h4 = h << 4, h2 = h << 2, hv4 = hv << 4, hv2 = hv << 2;
                // g0: low nibble of w1 + qh bits 0-1 (at 4-5); g1: low of w2 + bits 2-3; g2: high of w1 + bits 4-5 (at 8-9); g3
                const half2 q0a = __hadd2(gp100_u2h(gp100_and_or(h4,  MQL, gp100_and_or(w1, M0, E))), k1056);
                const half2 q0b = __hadd2(gp100_u2h(gp100_and_or(hv4, MQL, gp100_and_or(v1, M0, E))), k1056);
                const half2 q1a = __hadd2(gp100_u2h(gp100_and_or(h2,  MQL, gp100_and_or(w2, M0, E))), k1056);
                const half2 q1b = __hadd2(gp100_u2h(gp100_and_or(hv2, MQL, gp100_and_or(v2, M0, E))), k1056);
                const half2 q2a = __hfma2(gp100_u2h(gp100_and_or(h4,  MQH, gp100_and_or(w1, M1, E))), k16, k96);
                const half2 q2b = __hfma2(gp100_u2h(gp100_and_or(hv4, MQH, gp100_and_or(v1, M1, E))), k16, k96);
                const half2 q3a = __hfma2(gp100_u2h(gp100_and_or(h2,  MQH, gp100_and_or(w2, M1, E))), k16, k96);
                const half2 q3b = __hfma2(gp100_u2h(gp100_and_or(hv2, MQH, gp100_and_or(v2, M1, E))), k16, k96);
                const uint4 x0 = xa[0], x1 = xa[32], x2 = xa[64], x3 = xa[96];
                a[0] = __hfma2(q0a, gp100_u2h(u ? x0.z : x0.x), a[0]); a[0] = __hfma2(q0b, gp100_u2h(u ? x0.w : x0.y), a[0]);
                a[1] = __hfma2(q1a, gp100_u2h(u ? x1.z : x1.x), a[1]); a[1] = __hfma2(q1b, gp100_u2h(u ? x1.w : x1.y), a[1]);
                a[2] = __hfma2(q2a, gp100_u2h(u ? x2.z : x2.x), a[2]); a[2] = __hfma2(q2b, gp100_u2h(u ? x2.w : x2.y), a[2]);
                a[3] = __hfma2(q3a, gp100_u2h(u ? x3.z : x3.x), a[3]); a[3] = __hfma2(q3b, gp100_u2h(u ? x3.w : x3.y), a[3]);
            }
            float part = 0.0f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int si = lq/2 + 2*g;   // scale byte within the 8 of this half
                const int8_t scv = (int8_t) (((si < 4 ? s8.x : s8.y) >> (8*(si & 3))) & 0xFF);
                const float2 f = __half22float2(a[g]);
                part += (float) scv * (f.x + f.y);
            }
            acc += d * sc[(kb >> 2)*32 + lane] * part;
        }
        acc = warp_reduce_sum<WARP_SIZE>(acc);
        if (lane == 0) {
            dst[row] = acc;
        }
    }
#else
    GGML_UNUSED_VARS(W, XT, XC, dst, nsb, nrows, row_bytes);
    NO_DEVICE_CODE;
#endif
}

// ---- PTQ1_0 (PrismML Bonsai): 128 trits in qs[24] (5 per byte), qh[2] (4 per byte), half d; 28 bytes.
// element map: qs byte b < 16, trit t -> 16t + b; qs byte 16 + b' -> 80 + 8t + b'; qh byte h, trit t -> 120 + 2t + h.
// After w = 3*v in 16-bit lanes the digit sits in bits 8-9: (w & 0x03000300) | 0x3C00 = half(1 + digit/4) for two
// adjacent elements. EXACT: subtract 1.25 -> (digit - 1)/4 before the HFMA2; otherwise multiply the biased value and
// remove 1.25*sum(x) afterwards with the exact FP32 sum (one instruction less per pair).
// Lane = one 128-weight block (28 consecutive bytes, a warp reads 896 contiguous bytes); activations per block
// normalized by max|x|, natural order, stored transposed in 8-byte units ([kb/32][j][kb%32]).

static __global__ void gp100_prep_ptq1(const float * __restrict__ x, uint2 * __restrict__ xt, float2 * __restrict__ xc, const int nblk) {
    // 16 threads per 128-value block, thread i covers values 8i..8i+7 (2 uint2 units)
    const int gt = blockIdx.x*blockDim.x + threadIdx.x;
    const int kb = gt >> 4, i = gt & 15;
    const int nblk_pad = (nblk + 31) & ~31;
    if (kb >= nblk_pad) {
        return;
    }
    float v[8];
    if (kb < nblk) {
        const float4 * p = (const float4 *) (x + (size_t) kb*128 + 8*i);
        const float4 a = p[0], b = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        for (int j = 0; j < 8; ++j) v[j] = 0.0f;
    }
    float m = 0.0f, sm = 0.0f;
    for (int j = 0; j < 8; ++j) {
        m = fmaxf(m, fabsf(v[j]));
        sm += v[j];
    }
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        m   = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, o));
        sm += __shfl_xor_sync(0xFFFFFFFF, sm, o);
    }
    const float sc = m > 0.0f ? m : 1.0f;
    const int ln = kb % 32, grp = kb / 32;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const half2 h0 = __floats2half2_rn(v[4*u + 0]/sc, v[4*u + 1]/sc), h1 = __floats2half2_rn(v[4*u + 2]/sc, v[4*u + 3]/sc);
        uint2 o;
        memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4);
        xt[((size_t) grp*32 + 2*i + u)*32 + ln] = o;   // unit j = 2i+u holds values 4j..4j+3
    }
    if (i == 0) {
        xc[(size_t) grp*32 + ln] = kb < nblk ? make_float2(sc, sm) : make_float2(0.0f, 0.0f);
    }
}

static __device__ __forceinline__ uint32_t gp100_mul3(const uint32_t v) {
    uint32_t r;
    asm("{ .reg .u32 t; shl.b32 t, %1, 1; add.u32 %0, t, %1; }" : "=r"(r) : "r"(v));
    return r;
}

template <bool EXACT, int R>
static __global__ void __launch_bounds__(GP100_NW*WARP_SIZE) gp100_mmv_ptq1(
        const uint8_t * __restrict__ W, const uint2 * __restrict__ XT, const float2 * __restrict__ XC,
        float * __restrict__ dst, const int nblk, const int nrows, const int64_t row_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    extern __shared__ uint2 gp100_sx2[];
    const int nblk_pad = (nblk + 31) & ~31;
    float2 * sc = (float2 *) (gp100_sx2 + nblk_pad*32);
    const int tid = threadIdx.x + WARP_SIZE*threadIdx.y;
    for (int i = tid; i < nblk_pad*32; i += GP100_NW*WARP_SIZE) {
        gp100_sx2[i] = __ldg(XT + i);
    }
    for (int i = tid; i < nblk_pad; i += GP100_NW*WARP_SIZE) {
        sc[i] = __ldg(XC + i);
    }
    __syncthreads();

    uint32_t M3, E3, MF;
    asm volatile("mov.b32 %0, 0x03000300;" : "=r"(M3));
    asm volatile("mov.b32 %0, 0x3C003C00;" : "=r"(E3));
    asm volatile("mov.b32 %0, 0x00FF00FF;" : "=r"(MF));
    const half2 m125 = __float2half2_rn(-1.25f);
    const int lane = threadIdx.x;
    const int nwt = gridDim.x*GP100_NW;
    // each warp walks R adjacent rows as one flat run of blocks (contiguous in memory when rows are packed), so
    // 40-block rows keep every lane busy; per-row sums stay in registers (fixed-order reduction, deterministic)
    // (the host only uses this kernel for packed rows, row_bytes == nblk*28; R = 1 for long rows)
    for (int row0 = (blockIdx.x*GP100_NW + threadIdx.y)*R; row0 < nrows; row0 += nwt*R) {
        float accr[R] = {};
        const int nr = min(R, nrows - row0);
        int r = 0, kb = lane;
        while (kb >= nblk) { kb -= nblk; ++r; }
        while (r < nr) {
            const int row = row0 + r;
            float acc = 0.0f;
            const uint32_t * q32 = (const uint32_t *) (W + row*row_bytes + (int64_t) kb*28);
            uint32_t p[7];
#pragma unroll
            for (int i = 0; i < 7; ++i) {
                p[i] = __ldg(q32 + i);
            }
            const uint2 * xa = gp100_sx2 + ((kb >> 5)*32)*32 + (kb & 31);
            half2 a0 = __float2half2_rn(0.0f), a1 = a0, a2 = a0, a3 = a0;
#pragma unroll
            for (int g = 0; g < 6; ++g) {
                uint32_t vlo = __byte_perm(p[g], 0, 0x4140), vhi = __byte_perm(p[g], 0, 0x4342);
#pragma unroll
                for (int t = 0; t < 5; ++t) {
                    const uint32_t wlo = gp100_mul3(vlo), whi = gp100_mul3(vhi);
                    vlo = wlo & MF; vhi = whi & MF;
                    half2 hl = gp100_u2h(gp100_and_or(wlo, M3, E3)), hh = gp100_u2h(gp100_and_or(whi, M3, E3));
                    if constexpr (EXACT) {
                        hl = __hadd2(hl, m125); hh = __hadd2(hh, m125);
                    }
                    const int e = g < 4 ? 16*t + 4*g : 80 + 8*t + 4*(g - 4);   // elements e..e+3 = unit e/4
                    const uint2 xv = xa[(e >> 2)*32];
                    if (t & 1) {
                        a2 = __hfma2(hl, gp100_u2h(xv.x), a2); a3 = __hfma2(hh, gp100_u2h(xv.y), a3);
                    } else {
                        a0 = __hfma2(hl, gp100_u2h(xv.x), a0); a1 = __hfma2(hh, gp100_u2h(xv.y), a1);
                    }
                }
            }
            {   // qh0, qh1 (bytes 24, 25), elements 120 + 2t + h
                uint32_t v = __byte_perm(p[6], 0, 0x4140);
#pragma unroll
                for (int t = 0; t < 4; t += 2) {
                    const uint32_t w0 = gp100_mul3(v);  v = w0 & MF;
                    const uint32_t w1 = gp100_mul3(v);  v = w1 & MF;
                    half2 h0 = gp100_u2h(gp100_and_or(w0, M3, E3)), h1 = gp100_u2h(gp100_and_or(w1, M3, E3));
                    if constexpr (EXACT) {
                        h0 = __hadd2(h0, m125); h1 = __hadd2(h1, m125);
                    }
                    const uint2 xv = xa[(30 + t/2)*32];   // elements 120 + 2t .. 123 + 2t
                    a0 = __hfma2(h0, gp100_u2h(xv.x), a0); a1 = __hfma2(h1, gp100_u2h(xv.y), a1);
                }
            }
            const float2 f = __half22float2(__hadd2(__hadd2(a0, a1), __hadd2(a2, a3)));
            const float2 cs = sc[(kb >> 5)*32 + (kb & 31)];
            const float d = __half2float(__ushort_as_half((unsigned short) (p[6] >> 16)));
            // weight = 4*(h - 1.25): EXACT sums (digit-1)/4 * x/s, otherwise h * x/s with 1.25*sum(x) removed in FP32
            acc += EXACT ? 4.0f*d*cs.x*(f.x + f.y) : d*(4.0f*cs.x*(f.x + f.y) - 5.0f*cs.y);
#pragma unroll
            for (int q = 0; q < R; ++q) {
                accr[q] += q == r ? acc : 0.0f;
            }
            kb += WARP_SIZE;
            while (kb >= nblk) { kb -= nblk; ++r; }
        }
#pragma unroll
        for (int q = 0; q < R; ++q) {
            const float v = warp_reduce_sum<WARP_SIZE>(accr[q]);
            if (lane == 0 && q < nr) {
                dst[row0 + q] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, XT, XC, dst, nblk, nrows, row_bytes);
    NO_DEVICE_CODE;
#endif
}

} // namespace

bool ggml_cuda_mul_mat_vec_gp100_fp16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
    static const bool enabled = !getenv("OO_GP100_FP16") || atoi(getenv("OO_GP100_FP16")) != 0;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // HFMA2 is full rate only on GP100 (consumer Pascal runs FP16 at 1/64 rate)
    if (!enabled || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc != GGML_CUDA_CC_PASCAL) {
        return false;
    }
    const ggml_type type = src0->type;
    if ((type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K && type != GGML_TYPE_PTQ1_0) ||
            src1->type != GGML_TYPE_F32 ||
            dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || src0->ne[0] % (type == GGML_TYPE_PTQ1_0 ? QK_PTQ1_0 : QK_K) != 0 ||
            src0->nb[1] % (type == GGML_TYPE_Q6_K ? 2 : type == GGML_TYPE_PTQ1_0 ? 4 : 16) != 0) {
        return false;   // Q6_K realigns its loads, PTQ1_0 uses 4-byte loads, Q4_K/Q5_K 16-byte loads
    }
    if (type == GGML_TYPE_PTQ1_0) {
        // fused by default: Bonsai 2.5 27B decode 28.8 -> 31.6 t/s on a P100; KLD vs the batched (dequant + cuBLAS) path
        // 0.00134 fused, 0.00130 exact, 0.00142 for the default q8_1 kernel (OO_GP100_PTQ1_EXACT=1 for A/B)
        static const bool exact = getenv("OO_GP100_PTQ1_EXACT") && atoi(getenv("OO_GP100_PTQ1_EXACT")) != 0;
        const int nblk     = src0->ne[0] / QK_PTQ1_0;
        const int nblk_pad = (nblk + 31) & ~31;
        if (src0->nb[1] != (size_t) nblk*sizeof(block_ptq1_0)) {
            return false;
        }
        const size_t smem  = (size_t) nblk_pad*32*sizeof(uint2) + (size_t) nblk_pad*sizeof(float2);
        if (smem > 48*1024) {
            return false;
        }
        const int nrows = src0->ne[1];
        const int nsm   = ggml_cuda_info().devices[ctx.device].nsm;
        // short rows (5120 wide = 40 blocks) leave lanes idle: walk 4 rows per warp as one run of blocks
        const int R     = nblk < 96 ? 4 : 1;
        const int grid  = std::min(2*nsm, (nrows + R*GP100_NW - 1) / (R*GP100_NW));
        cudaStream_t stream = ctx.stream();
        const size_t nb_xt = (size_t) nblk_pad*32*sizeof(uint2);
        ggml_cuda_pool_alloc<char> tmp(ctx.pool());
        bool hit;
        char * buf = gp100_act_buffer(ctx, src0, src1, 103, nb_xt + (size_t) nblk_pad*sizeof(float2), hit, tmp);
        struct { uint2 * ptr; } xt = { (uint2 *) buf };
        struct { float2 * ptr; } xc = { (float2 *) (buf + nb_xt) };
        if (!hit) {
            gp100_prep_ptq1<<<(nblk_pad*16 + 127)/128, 128, 0, stream>>>((const float *) src1->data, xt.ptr, xc.ptr, nblk);
        }
        const dim3 blk(WARP_SIZE, GP100_NW);
        const uint8_t * w = (const uint8_t *) src0->data;
        float * d = (float *) dst->data;
        if (exact) {
            if (R == 4) { gp100_mmv_ptq1<true, 4><<<grid, blk, smem, stream>>>(w, xt.ptr, xc.ptr, d, nblk, nrows, src0->nb[1]); }
            else        { gp100_mmv_ptq1<true, 1><<<grid, blk, smem, stream>>>(w, xt.ptr, xc.ptr, d, nblk, nrows, src0->nb[1]); }
        } else {
            if (R == 4) { gp100_mmv_ptq1<false, 4><<<grid, blk, smem, stream>>>(w, xt.ptr, xc.ptr, d, nblk, nrows, src0->nb[1]); }
            else        { gp100_mmv_ptq1<false, 1><<<grid, blk, smem, stream>>>(w, xt.ptr, xc.ptr, d, nblk, nrows, src0->nb[1]); }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    const int nsb   = src0->ne[0] / QK_K;
    const int nrows = src0->ne[1];
    const int nsm   = ggml_cuda_info().devices[ctx.device].nsm;
    const int grid  = std::min(2*nsm, (nrows + GP100_NW - 1) / GP100_NW);
    cudaStream_t stream = ctx.stream();

    if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        const int nsb_pad = (nsb + 7) & ~7;
        const size_t smem = (size_t) nsb_pad*32*sizeof(uint4) + (size_t) nsb_pad*4*sizeof(float4);
        if (smem > 48*1024) {
            return false;
        }
        const size_t nb_xt = (size_t) nsb_pad*32*sizeof(uint4);
        ggml_cuda_pool_alloc<char> tmp(ctx.pool());
        bool hit;
        char * buf = gp100_act_buffer(ctx, src0, src1, 101, nb_xt + (size_t) nsb_pad*4*sizeof(float4), hit, tmp);
        struct { uint4 * ptr; } xt = { (uint4 *) buf };
        struct { float4 * ptr; } xc = { (float4 *) (buf + nb_xt) };
        if (!hit) {
            gp100_prep_k64<<<(nsb_pad*4*8 + 127)/128, 128, 0, stream>>>((const float *) src1->data, xt.ptr, xc.ptr, nsb);
        }
        if (type == GGML_TYPE_Q5_K) {
            gp100_mmv_q4k<true><<<grid, dim3(WARP_SIZE, GP100_NW), smem, stream>>>(
                (const uint8_t *) src0->data, xt.ptr, xc.ptr, (float *) dst->data, nsb, nrows, src0->nb[1]);
        } else {
            gp100_mmv_q4k<false><<<grid, dim3(WARP_SIZE, GP100_NW), smem, stream>>>(
                (const uint8_t *) src0->data, xt.ptr, xc.ptr, (float *) dst->data, nsb, nrows, src0->nb[1]);
        }
    } else {
        const int nsb_pad = (nsb + 3) & ~3;
        const size_t smem = (size_t) nsb_pad*32*sizeof(uint4) + (size_t) nsb_pad*8*sizeof(float);
        if (smem > 48*1024) {
            return false;
        }
        const size_t nb_xt = (size_t) nsb_pad*32*sizeof(uint4);
        ggml_cuda_pool_alloc<char> tmp(ctx.pool());
        bool hit;
        char * buf = gp100_act_buffer(ctx, src0, src1, 102, nb_xt + (size_t) nsb_pad*8*sizeof(float), hit, tmp);
        struct { uint4 * ptr; } xt = { (uint4 *) buf };
        struct { float * ptr; } xc = { (float *) (buf + nb_xt) };
        if (!hit) {
            gp100_prep_q6k<<<(nsb_pad*8*4 + 127)/128, 128, 0, stream>>>((const float *) src1->data, xt.ptr, xc.ptr, nsb);
        }
        gp100_mmv_q6k<<<grid, dim3(WARP_SIZE, GP100_NW), smem, stream>>>(
            (const uint8_t *) src0->data, xt.ptr, xc.ptr, (float *) dst->data, nsb, nrows, src0->nb[1]);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
