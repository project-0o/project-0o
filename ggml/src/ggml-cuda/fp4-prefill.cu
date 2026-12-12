// 0o: --pp-opt-4bit-ex: NVFP4 x NVFP4 prefill matmuls on Blackwell block-scaled FP4 tensor cores.
//
// Layout (weights per row, activations per token): K/2 bytes of e2m1 pairs (natural order, byte j = values 2j, 2j+1),
// K/64 uint32 of ue4m3 scales (one byte per 16 values) and one FP32 scale. (A Hadamard rotation along K before
// rounding, as used for MXFP4, measured worse here at every block size from 16 to 128: NVFP4's 16-value scales already
// isolate outliers.)
// dst = (sum over k of e2m1 * ue4m3 products) * row scale * token scale: the MMA accumulates in FP32 across the whole
// row, so there is no per-block epilogue.

#include "fp4-prefill.cuh"
#include "convert.cuh"

#include <cuda_fp8.h>

#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

#define FP4P_MIN_N   64
#define FP4P_BM      128
#define FP4P_BN      256
#define FP4P_WM      2
#define FP4P_WN      4
#define FP4P_NST     3
#define FP4P_SLAB    4
#define FP4P_KC      2                    // k64 chunks per pipeline stage
#define FP4P_NT      (FP4P_WM * FP4P_WN * 32)
#define FP4P_ROWB    (FP4P_KC * 32)       // bytes per row per stage
#define FP4P_CH      (FP4P_ROWB / 16)     // 16-byte chunks per row per stage
#define FP4P_E4M3_MAX 448.0f

static_assert(FP4P_CH == 4, "swizzle assumes 4 chunks per row");

static size_t fp4p_smem_bytes() {
    return (size_t) FP4P_NST * ((FP4P_BM + FP4P_BN) * FP4P_ROWB + (FP4P_BM + FP4P_BN) * FP4P_KC * sizeof(uint32_t));
}

// ------------------------------------------------------------------------------------------------------------------
// quantization to NVFP4 with an FP32 scale per row

static __device__ __forceinline__ float fp4p_e4m3_to_f32(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return float(v);
}

static __device__ __forceinline__ uint8_t fp4p_f32_to_e4m3(float x) {
    if (!(x > 0.0f)) {
        return 0;
    }
    const __nv_fp8_e4m3 v(fminf(x, FP4P_E4M3_MAX));
    return v.__x;
}

// nearest of {0, 0.5, 1, 1.5, 2, 3, 4, 6} (saturating), sign in bit 3
static __device__ __forceinline__ uint32_t fp4p_e2m1(float x) {
    const float a = fabsf(x);
    const uint32_t i = (a > 0.25f) + (a > 0.75f) + (a > 1.25f) + (a > 1.75f) + (a > 2.5f) + (a > 3.5f) + (a > 5.0f);
    return i | (x < 0.0f && i ? 8u : 0u);
}

static __device__ __forceinline__ float fp4p_e2m1_abs(uint32_t q) {
    const float v[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    return v[q & 7];
}

// two values -> one byte of e2m1 (lo in the low nibble); hardware conversion on Blackwell
static __device__ __forceinline__ uint32_t fp4p_pack2(const float lo, const float hi) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    uint32_t r;
    asm("{ .reg .b8 b0;\n cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n mov.b32 %0, {b0, b0, b0, b0}; }" : "=r"(r) : "f"(hi), "f"(lo));
    return r & 0xff;
#else
    return fp4p_e2m1(lo) | fp4p_e2m1(hi) << 4;
#endif
}

// squared error of representing (a, b) / S by e2m1 values times S (inv = 1/S)
static __device__ __forceinline__ float fp4p_err2(const float a, const float b, const float S, const float inv) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    uint32_t h2;
    asm("{ .reg .b8 b0;\n cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n cvt.rn.f16x2.e2m1x2 %0, b0; }" : "=r"(h2) : "f"(b * inv), "f"(a * inv));
    const float2 d = __half22float2(*(const half2 *) &h2);
    const float ea = a - d.x * S, eb = b - d.y * S;
#else
    const float ea = fabsf(a) - fp4p_e2m1_abs(fp4p_e2m1(a * inv)) * S;
    const float eb = fabsf(b) - fp4p_e2m1_abs(fp4p_e2m1(b * inv)) * S;
#endif
    return ea * ea + eb * eb;
}

template <typename T>
static __device__ __forceinline__ void fp4p_load4(const T * p, float v[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = (float) p[i];
    }
}

// one block of 4 warps per row of K values, one warp per 128 values; rows >= nvalid are written as zeros (padding).
// values are packed in natural order (byte j = values 2j, 2j+1): the MMA only needs A and B to agree, and each
// 16-value group (8 bytes) shares one ue4m3 scale. SEARCH: scale codes tried on each side of the codes that map the
// group maximum to 6 and to 4 ("four over six"), least squared error wins (weights: once, so a wider search).
template <typename T, int SEARCH>
static __global__ void __launch_bounds__(128) fp4p_quantize_rows(const T * __restrict__ x, const int64_t stride, const int K,
        const int nvalid, uint8_t * __restrict__ q, uint32_t * __restrict__ sc, float * __restrict__ g) {
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nb = K / 128;
    uint16_t * qr = (uint16_t *) (q + (int64_t) row * (K / 2));
    uint8_t  * sr = (uint8_t *) (sc + (int64_t) row * (K / 64));
    if (row >= nvalid) {
        for (int i = threadIdx.x; i < K / 4; i += blockDim.x) {
            qr[i] = 0;
        }
        for (int i = threadIdx.x; i < K / 16; i += blockDim.x) {
            sr[i] = 0;
        }
        if (threadIdx.x == 0) {
            g[row] = 0.0f;
        }
        return;
    }
    const T * xr = x + (int64_t) row * stride;

    // pass 1: amax of the row
    float amax = 0.0f;
    for (int kb = warp; kb < nb; kb += 4) {
        float v[4];
        fp4p_load4(xr + kb * 128 + 4 * lane, v);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    amax = warp_reduce_max(amax);
    __shared__ float s_red[4];
    if (lane == 0) {
        s_red[warp] = amax;
    }
    __syncthreads();
    amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));

    // the largest group scale maps to the top of the ue4m3 range
    const float G    = amax > 0.0f ? amax / (6.0f * FP4P_E4M3_MAX) : 1.0f;
    const float invG = 1.0f / G;

    // pass 2: 16-value groups = 4 lanes
    for (int kb = warp; kb < nb; kb += 4) {
        float v[4];
        fp4p_load4(xr + kb * 128 + 4 * lane, v);
        float a16 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        a16 = fmaxf(a16, __shfl_xor_sync(0xffffffff, a16, 1));
        a16 = fmaxf(a16, __shfl_xor_sync(0xffffffff, a16, 2));
        const int c6 = fp4p_f32_to_e4m3(a16 / 6.0f * invG);
        const int c4 = fp4p_f32_to_e4m3(a16 / 4.0f * invG);
        int   best_c = c6;
        float best_e = FLT_MAX;
#pragma unroll
        for (int t = 0; t < 2 * (2 * SEARCH + 1); ++t) {
            // no early exit: the shuffles below need every lane of the warp (duplicate codes never win)
            const int   d   = t % (2 * SEARCH + 1) - SEARCH;
            const int   c   = min(max((t <= 2 * SEARCH ? c6 : c4) + d, 0), 0x7e);
            const float S   = fp4p_e4m3_to_f32((uint8_t) c) * G;
            const float inv = S > 0.0f ? 1.0f / S : 0.0f;
            float err = fp4p_err2(v[0], v[1], S, inv) + fp4p_err2(v[2], v[3], S, inv);
            err += __shfl_xor_sync(0xffffffff, err, 1);
            err += __shfl_xor_sync(0xffffffff, err, 2);
            if (err < best_e) {
                best_e = err;
                best_c = c;
            }
        }
        const float S   = fp4p_e4m3_to_f32((uint8_t) best_c) * G;
        const float inv = S > 0.0f ? 1.0f / S : 0.0f;
        qr[kb * 32 + lane] = (uint16_t) (fp4p_pack2(v[0] * inv, v[1] * inv) | fp4p_pack2(v[2] * inv, v[3] * inv) << 8);
        if ((lane & 3) == 0) {
            sr[kb * 8 + (lane >> 2)] = (uint8_t) best_c;
        }
    }
    if (threadIdx.x == 0) {
        g[row] = G;
    }
}

// ------------------------------------------------------------------------------------------------------------------
// GEMM

static __device__ __forceinline__ uint32_t fp4p_smem(const void * p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

static __device__ __forceinline__ int fp4p_swz(const int row, const int c) {
    return row * FP4P_CH + (c ^ ((row >> 1) & (FP4P_CH - 1)));
}

static __global__ void __launch_bounds__(FP4P_NT, 1)
fp4p_gemm(const uint8_t * __restrict__ Aq, const uint32_t * __restrict__ As, const float * __restrict__ Ag,
          const uint8_t * __restrict__ Bq, const uint32_t * __restrict__ Bs, const float * __restrict__ Bg,
          float * __restrict__ dst, const int64_t ldd, const int M, const int N, const int Mpad, const int Npad, const int K) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    constexpr int WTM = FP4P_BM / FP4P_WM, WTN = FP4P_BN / FP4P_WN, MT = WTM / 16, NTL = WTN / 8;
    extern __shared__ uint4 fp4p_shm[];
    uint4    * sAq = fp4p_shm;
    uint4    * sBq = sAq + FP4P_NST * FP4P_BM * FP4P_CH;
    uint32_t * sAs = (uint32_t *) (sBq + FP4P_NST * FP4P_BN * FP4P_CH);
    uint32_t * sBs = sAs + FP4P_NST * FP4P_BM * FP4P_KC;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / FP4P_WN, wn = warp % FP4P_WN;
    // column slabs of FP4P_SLAB tiles: concurrent blocks share a slab of activations in L2 while the weights stream
    const int mtiles = Mpad / FP4P_BM, ntiles = Npad / FP4P_BN, bid = blockIdx.x;
    const int slab  = bid / (FP4P_SLAB * mtiles), rem = bid - slab * FP4P_SLAB * mtiles;
    const int width = min(FP4P_SLAB, ntiles - slab * FP4P_SLAB);
    const int row0  = (rem / width) * FP4P_BM, col0 = (slab * FP4P_SLAB + rem % width) * FP4P_BN;
    const int K64 = K / 64, KT = K64 / FP4P_KC;

    float acc[MT][NTL][4] = {};

    auto load = [&](const int kt, const int st) {
        for (int t = tid; t < FP4P_BM * FP4P_CH; t += FP4P_NT) {
            const int r = t / FP4P_CH, c = t % FP4P_CH;
            const uint8_t * src = Aq + (int64_t) (row0 + r) * (K / 2) + kt * FP4P_ROWB + c * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(fp4p_smem(&sAq[st * FP4P_BM * FP4P_CH + fp4p_swz(r, c)])), "l"(src));
        }
        for (int t = tid; t < FP4P_BN * FP4P_CH; t += FP4P_NT) {
            const int r = t / FP4P_CH, c = t % FP4P_CH;
            const uint8_t * src = Bq + (int64_t) (col0 + r) * (K / 2) + kt * FP4P_ROWB + c * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(fp4p_smem(&sBq[st * FP4P_BN * FP4P_CH + fp4p_swz(r, c)])), "l"(src));
        }
        for (int t = tid; t < FP4P_BM; t += FP4P_NT) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(fp4p_smem(&sAs[(st * FP4P_BM + t) * FP4P_KC])),
                "l"(As + (int64_t) (row0 + t) * K64 + kt * FP4P_KC));
        }
        for (int t = tid; t < FP4P_BN; t += FP4P_NT) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(fp4p_smem(&sBs[(st * FP4P_BN + t) * FP4P_KC])),
                "l"(Bs + (int64_t) (col0 + t) * K64 + kt * FP4P_KC));
        }
        asm volatile("cp.async.commit_group;");
    };

#pragma unroll
    for (int p = 0; p < FP4P_NST - 1; ++p) {
        if (p < KT) {
            load(p, p);
        } else {
            asm volatile("cp.async.commit_group;");
        }
    }

    // threads supplying the packed ue4m3 scale registers of the block-scaled MMA (as in mmq's fp4 path)
    const int tA = lane / 4 + (lane % 2) * 8, tB = lane / 4;
    for (int kt = 0; kt < KT; ++kt) {
        asm volatile("cp.async.wait_group %0;" :: "n"(FP4P_NST - 2));
        __syncthreads();
        if (kt + FP4P_NST - 1 < KT) {
            load(kt + FP4P_NST - 1, (kt + FP4P_NST - 1) % FP4P_NST);
        } else {
            asm volatile("cp.async.commit_group;");
        }
        const int st = kt % FP4P_NST;
        const uint4    * a_q = sAq + st * FP4P_BM * FP4P_CH;
        const uint4    * b_q = sBq + st * FP4P_BN * FP4P_CH;
        const uint32_t * a_s = sAs + st * FP4P_BM * FP4P_KC;
        const uint32_t * b_s = sBs + st * FP4P_BN * FP4P_KC;
#pragma unroll
        for (int c = 0; c < FP4P_KC; ++c) {
            uint32_t af[MT][4], sa[MT], bf[NTL][2], sb[NTL];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r = wm * WTM + mt * 16 + (lane & 15);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(af[mt][0]), "=r"(af[mt][1]), "=r"(af[mt][2]), "=r"(af[mt][3])
                    : "r"(fp4p_smem(&a_q[fp4p_swz(r, 2 * c + (lane >> 4))])));
                sa[mt] = a_s[(wm * WTM + mt * 16 + tA) * FP4P_KC + c];
            }
#pragma unroll
            for (int np = 0; np < NTL / 2; ++np) {
                const int col = wn * WTN + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(bf[2 * np][0]), "=r"(bf[2 * np][1]), "=r"(bf[2 * np + 1][0]), "=r"(bf[2 * np + 1][1])
                    : "r"(fp4p_smem(&b_q[fp4p_swz(col, 2 * c + ((lane >> 3) & 1))])));
            }
#pragma unroll
            for (int nt = 0; nt < NTL; ++nt) {
                sb[nt] = b_s[(wn * WTN + nt * 8 + tB) * FP4P_KC + c];
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int nt = 0; nt < NTL; ++nt) {
                    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
                        : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]), "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
                        : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(bf[nt][0]), "r"(bf[nt][1]),
                          "r"(sa[mt]), "r"(sb[nt]));
                }
            }
        }
    }
    asm volatile("cp.async.wait_all;");

    const int g = lane >> 2, tg = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r = row0 + wm * WTM + mt * 16 + g;
        const float ga = r < M ? Ag[r] : 0.0f, gb = r + 8 < M ? Ag[r + 8] : 0.0f;
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt) {
            const int c = col0 + wn * WTN + nt * 8 + 2 * tg;
            if (c < N) {
                const float gc = Bg[c];
                if (r < M)     dst[(int64_t) c * ldd + r]     = acc[mt][nt][0] * ga * gc;
                if (r + 8 < M) dst[(int64_t) c * ldd + r + 8] = acc[mt][nt][2] * gb * gc;
            }
            if (c + 1 < N) {
                const float gc = Bg[c + 1];
                if (r < M)     dst[(int64_t) (c + 1) * ldd + r]     = acc[mt][nt][1] * ga * gc;
                if (r + 8 < M) dst[(int64_t) (c + 1) * ldd + r + 8] = acc[mt][nt][3] * gb * gc;
            }
        }
    }
#else
    GGML_UNUSED_VARS(Aq, As, Ag, Bq, Bs, Bg, dst, ldd, M, N, Mpad, Npad, K);
    NO_DEVICE_CODE;
#endif // defined(BLACKWELL_MMA_AVAILABLE)
}

// ------------------------------------------------------------------------------------------------------------------
// cached NVFP4 weight copies (weights are constant; made once per tensor, outside CUDA graph capture)

struct fp4p_weight {
    uint8_t  * q = nullptr;
    uint32_t * s = nullptr;
    float    * g = nullptr;
};

// the copies are carved out of 1 GiB slabs: hundreds of separate cudaMalloc calls were slow on unified memory
struct fp4p_arena {
    struct slab { char * base; size_t used, cap; };
    std::vector<slab> slabs;
    static constexpr size_t SLAB = (size_t) 1 << 30;

    void * alloc(size_t size) {
        size = GGML_PAD(size, 256);
        if (slabs.empty() || slabs.back().used + size > slabs.back().cap) {
            const size_t cap = std::max(SLAB, size);
            char * p = nullptr;
            if (cudaMalloc(&p, cap) != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
            slabs.push_back({ p, 0, cap });
        }
        void * r = slabs.back().base + slabs.back().used;
        slabs.back().used += size;
        return r;
    }
};

static std::mutex fp4p_mutex;
static fp4p_arena fp4p_arenas[GGML_CUDA_MAX_DEVICES];
static half *     fp4p_tmp[GGML_CUDA_MAX_DEVICES]      = { nullptr };
static int64_t    fp4p_tmp_size[GGML_CUDA_MAX_DEVICES] = { 0 };
static std::map<std::tuple<int, const void *, int, int64_t, int64_t>, fp4p_weight> fp4p_weights;
static size_t fp4p_weight_bytes = 0;

static bool fp4p_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("OO_CUDA_FP4_PREFILL");
        return e != nullptr && atoi(e) != 0;
    }();
    return enabled;
}

bool ggml_cuda_fp4_prefill_applies(const ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * dst) {
    if (!fp4p_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!blackwell_mma_available(cc)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    // only weights that are already about 4-bit (<= 5 bits per weight: Q4_K, Q4_0/1, IQ4_XS/NL, MXFP4, NVFP4, PTQ1_0 and
    // lower): model files keep sensitive tensors at 5-8 bits on purpose, and rounding those to FP4 measured far worse
    // (Qwen4's Q8_0 attention and hyper-connection matrices). the output head is never rounded: in serving it only
    // runs for sampled tokens anyway, but evaluating all logits (perplexity) would otherwise use it
    const double bpw = 8.0 * ggml_type_size(src0->type) / ggml_blck_size(src0->type);
    if (bpw > 5.0 || strcmp(src0->name, "output.weight") == 0 || strcmp(src0->name, "token_embd.weight") == 0) {
        return false;
    }
    return ggml_is_quantized(src0->type) && ggml_get_to_fp16_cuda(src0->type) != nullptr &&
        src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(src0) && src1->nb[0] == sizeof(float) && ggml_is_contiguous(dst) &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        K % 128 == 0 && src1->ne[0] == K && src1->nb[1] % sizeof(float) == 0 &&
        src1->ne[1] >= FP4P_MIN_N && dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1];
}

static const fp4p_weight * fp4p_get_weight(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const bool capturing) {
    const int64_t K = src0->ne[0], M = src0->ne[1];
    const auto key = std::make_tuple(ctx.device, (const void *) src0->data, (int) src0->type, K, M);
    std::lock_guard<std::mutex> lock(fp4p_mutex);
    auto it = fp4p_weights.find(key);
    if (it != fp4p_weights.end()) {
        return &it->second;
    }
    if (capturing) {
        return nullptr; // cudaMalloc and the conversion cannot run inside a CUDA graph capture
    }
    const int64_t Mpad = GGML_PAD(M, FP4P_BM);
    fp4p_weight w;
    const size_t bq = Mpad * K / 2, bs = Mpad * (K / 64) * sizeof(uint32_t), bg = Mpad * sizeof(float);
    w.q = (uint8_t  *) fp4p_arenas[ctx.device].alloc(bq);
    w.s = (uint32_t *) (w.q ? fp4p_arenas[ctx.device].alloc(bs) : nullptr);
    w.g = (float    *) (w.s ? fp4p_arenas[ctx.device].alloc(bg) : nullptr);
    if (w.g == nullptr) {
        GGML_LOG_WARN("%s: out of memory for the NVFP4 copy of %s, using the default matmul\n", __func__, src0->name);
        fp4p_weights[key] = fp4p_weight{}; // do not retry
        return nullptr;
    }
    cudaStream_t stream = ctx.stream();
    const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(src0->type);
    const int64_t rows_per_chunk = std::max<int64_t>(1, ((int64_t) 64 << 20) / (K * (int64_t) sizeof(half)));
    const int64_t tmp_need = std::min(rows_per_chunk, M) * K;
    if (fp4p_tmp_size[ctx.device] < tmp_need) {
        if (fp4p_tmp[ctx.device]) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(fp4p_tmp[ctx.device]));
        }
        CUDA_CHECK(cudaMalloc(&fp4p_tmp[ctx.device], tmp_need * sizeof(half)));
        fp4p_tmp_size[ctx.device] = tmp_need;
    }
    half * tmp = fp4p_tmp[ctx.device];
    for (int64_t r0 = 0; r0 < Mpad; r0 += rows_per_chunk) {
        const int64_t nr = std::min(rows_per_chunk, Mpad - r0);
        const int64_t nv = std::max<int64_t>(0, std::min(nr, M - r0)); // valid rows in this chunk
        if (nv > 0) {
            to_fp16((const char *) src0->data + r0 * src0->nb[1], tmp, nv * K, stream);
        }
        fp4p_quantize_rows<half, 4><<<nr, 128, 0, stream>>>(tmp, K, (int) K, (int) nv,
            w.q + r0 * K / 2, w.s + r0 * (K / 64), w.g + r0);
        CUDA_CHECK(cudaGetLastError());
    }
    // the conversion buffer is shared by every context on this device (e.g. a draft model on another stream)
    CUDA_CHECK(cudaStreamSynchronize(stream));
    fp4p_weight_bytes += bq + bs + bg;
    GGML_LOG_DEBUG("%s: %s -> NVFP4 (%.1f MiB, %.1f MiB total)\n", __func__, src0->name, (bq + bs + bg) / 1048576.0,
        fp4p_weight_bytes / 1048576.0);
    return &(fp4p_weights[key] = w);
}

bool ggml_cuda_mul_mat_fp4_prefill(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!ggml_cuda_fp4_prefill_applies(ctx, src0, src1, dst)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
    const fp4p_weight * w = fp4p_get_weight(ctx, src0, cap != cudaStreamCaptureStatusNone);
    if (w == nullptr || w->q == nullptr) {
        return false;
    }

    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    const int64_t Mpad = GGML_PAD(M, FP4P_BM), Npad = GGML_PAD(N, FP4P_BN);

    ggml_cuda_pool_alloc<uint8_t>  xq(ctx.pool(), Npad * K / 2);
    ggml_cuda_pool_alloc<uint32_t> xs(ctx.pool(), Npad * (K / 64));
    ggml_cuda_pool_alloc<float>    xg(ctx.pool(), Npad);
    fp4p_quantize_rows<float, 1><<<Npad, 128, 0, stream>>>((const float *) src1->data, src1->nb[1] / sizeof(float),
        (int) K, (int) N, xq.get(), xs.get(), xg.get());
    CUDA_CHECK(cudaGetLastError());

    static bool smem_set[GGML_CUDA_MAX_DEVICES] = { false };
    if (!smem_set[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(fp4p_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) fp4p_smem_bytes()));
        smem_set[ctx.device] = true;
    }
    const int nblocks = (int) ((Mpad / FP4P_BM) * (Npad / FP4P_BN));
    fp4p_gemm<<<nblocks, FP4P_NT, fp4p_smem_bytes(), stream>>>(w->q, w->s, w->g, xq.get(), xs.get(), xg.get(),
        (float *) dst->data, dst->nb[1] / sizeof(float), (int) M, (int) N, (int) Mpad, (int) Npad, (int) K);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
