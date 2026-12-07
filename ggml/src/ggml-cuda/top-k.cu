#include "argsort.cuh"
#include "top-k.cuh"

#include <climits>

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
#    if (CCCL_MAJOR_VERSION >= 3 && CCCL_MINOR_VERSION >= 2)
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL_MAJOR_VERSION >= 3 && CCCL_MINOR_VERSION >= 2
#endif      // GGML_CUDA_USE_CUB

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

#endif                            // CUB_TOP_K_AVAILABLE

// 0o: small-k top-k over long rows (DFlash2 selector: k = 16 of a 248320-token vocabulary per drafted
// position). The fallback above sorts every full row. Here pass 1 splits each row into chunks of
// TOPK_SMALL_THREADS*TOPK_SMALL_ELEMS values held in registers and extracts each chunk's k largest by k
// block-wide argmax rounds; pass 2 does the same over the chunk winners of a row. Values are compared as
// (radix-sort key descending, index ascending), so the result equals the descending stable sort's first k.
#define TOPK_SMALL_THREADS 256
#define TOPK_SMALL_ELEMS   16
#define TOPK_SMALL_MAX_K   32

// 64-bit sort key: the float's radix order in the high word, the inverted index in the low word (0 = empty)
static __device__ __forceinline__ uint64_t topk_small_key(const float v, const uint32_t i) {
    uint32_t b = __float_as_uint(v);
    b ^= (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return (uint64_t(b) << 32) | uint64_t(0xFFFFFFFFu - i);
}

// k rounds of block-wide argmax over E values per thread; round j's winner goes to out[j], highest first
template <int E>
static __device__ __forceinline__ void topk_small_select(uint64_t (&v)[E], const int k, uint64_t * out) {
    __shared__ uint64_t warp_best[TOPK_SMALL_THREADS/WARP_SIZE];
    __shared__ uint64_t best_all;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    for (int j = 0; j < k; ++j) {
        uint64_t m = 0;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            m = v[e] > m ? v[e] : m;
        }
#pragma unroll
        for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xFFFFFFFF, m, off, WARP_SIZE);
            m = o > m ? o : m;
        }
        if (lane == 0) {
            warp_best[warp] = m;
        }
        __syncthreads();
        if (warp == 0) {
            m = lane < TOPK_SMALL_THREADS/WARP_SIZE ? warp_best[lane] : 0;
#pragma unroll
            for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
                const uint64_t o = __shfl_xor_sync(0xFFFFFFFF, m, off, WARP_SIZE);
                m = o > m ? o : m;
            }
            if (lane == 0) {
                best_all = m;
                out[j] = m;
            }
        }
        __syncthreads();
        const uint64_t b = best_all;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            if (v[e] == b) {
                v[e] = 0; // keys are unique (index in the low word), so exactly one value is removed
            }
        }
    }
}

// pass 1: grid (nchunks, nrows)
static __global__ void __launch_bounds__(TOPK_SMALL_THREADS)
topk_small_chunks(const float * src, uint64_t * cand, const int ncols, const int k) {
    const int chunk = blockIdx.x;
    const int row   = blockIdx.y;
    const float * x = src + int64_t(row)*ncols;
    uint64_t v[TOPK_SMALL_ELEMS];
#pragma unroll
    for (int e = 0; e < TOPK_SMALL_ELEMS; ++e) {
        const int i = (chunk*TOPK_SMALL_ELEMS + e)*TOPK_SMALL_THREADS + threadIdx.x;
        v[e] = i < ncols ? topk_small_key(x[i], i) : 0;
    }
    topk_small_select<TOPK_SMALL_ELEMS>(v, k, cand + (int64_t(row)*gridDim.x + chunk)*k);
}

// pass 2: one block per row over its nchunks*k candidates
static __global__ void __launch_bounds__(TOPK_SMALL_THREADS)
topk_small_final(const uint64_t * cand, int * dst, const int ncand, const int k) {
    __shared__ uint64_t res[TOPK_SMALL_MAX_K];
    const int row = blockIdx.x;
    const uint64_t * c = cand + int64_t(row)*ncand;
    uint64_t v[TOPK_SMALL_ELEMS];
#pragma unroll
    for (int e = 0; e < TOPK_SMALL_ELEMS; ++e) {
        const int i = e*TOPK_SMALL_THREADS + threadIdx.x;
        v[e] = i < ncand ? c[i] : 0;
    }
    topk_small_select<TOPK_SMALL_ELEMS>(v, k, res);
    __syncthreads();
    if (threadIdx.x < k) {
        dst[int64_t(row)*k + threadIdx.x] = (int) (0xFFFFFFFFu - uint32_t(res[threadIdx.x]));
    }
}

// 0o: medium-k top-k (qwen4exp QSA: 512 blocks of up to ~64k per token and layer). One block per row:
// a 4-pass 8-bit radix select finds the k-th largest key, a scan in index order keeps every larger value and the
// first ties, and a bitonic sort orders the k picks. Same keys as top_k_small, so the result equals the descending
// stable sort's first k.
#define TOPK_MED_THREADS 1024
#define TOPK_MED_MAX_K   2048
#define TOPK_MED_MAX_N   65536

static __device__ __forceinline__ uint32_t topk_med_key(const float v) {
    uint32_t b = __float_as_uint(v);
    return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

// block-wide exclusive prefix sum of one value per thread; also returns the total
static __device__ __forceinline__ uint32_t topk_med_scan(uint32_t v, uint32_t * warp_sums, uint32_t & total) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    uint32_t x = v;
#pragma unroll
    for (int o = 1; o < WARP_SIZE; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xFFFFFFFFu, x, o);
        if (lane >= o) {
            x += y;
        }
    }
    if (lane == WARP_SIZE - 1) {
        warp_sums[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t w = lane < (int) (blockDim.x / WARP_SIZE) ? warp_sums[lane] : 0;
#pragma unroll
        for (int o = 1; o < WARP_SIZE; o <<= 1) {
            const uint32_t y = __shfl_up_sync(0xFFFFFFFFu, w, o);
            if (lane >= o) {
                w += y;
            }
        }
        warp_sums[lane] = w; // inclusive
    }
    __syncthreads();
    total = warp_sums[blockDim.x / WARP_SIZE - 1];
    const uint32_t res = (warp > 0 ? warp_sums[warp - 1] : 0) + x - v;
    __syncthreads();
    return res;
}

static __global__ void __launch_bounds__(TOPK_MED_THREADS)
topk_med_kernel(const float * src, int * dst, const int ncols, const int k) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_sums[WARP_SIZE];
    __shared__ uint64_t sel[TOPK_MED_MAX_K];
    __shared__ uint32_t s_prefix, s_krem;

    const float * x = src + int64_t(blockIdx.x)*ncols;

    // radix select: the key of the k-th largest value, and how many of its ties to keep
    uint32_t prefix = 0;
    uint32_t pmask  = 0;
    uint32_t krem   = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            hist[i] = 0;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < ncols; i += blockDim.x) {
            const uint32_t key = topk_med_key(x[i]);
            if ((key & pmask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 0xFF], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t acc = 0;
            int d = 255;
            for (; d > 0; --d) {
                if (acc + hist[d] >= krem) {
                    break;
                }
                acc += hist[d];
            }
            s_prefix = prefix | (uint32_t(d) << shift);
            s_krem   = krem - acc;
        }
        __syncthreads();
        prefix = s_prefix;
        krem   = s_krem;
        pmask |= 0xFFu << shift;
    }
    const uint32_t thr = prefix; // keys above it are all kept, krem of its ties in index order

    // keep, in index order: every key above thr, and the first krem keys equal to thr
    uint32_t n_sel = 0;
    uint32_t n_eq  = 0;
    for (int base = 0; base < ncols; base += blockDim.x) {
        const int i = base + threadIdx.x;
        const uint32_t key = i < ncols ? topk_med_key(x[i]) : 0;
        const bool gt = i < ncols && key > thr;
        const bool eq = i < ncols && key == thr;

        uint32_t eq_total;
        const uint32_t eq_before = topk_med_scan(eq ? 1u : 0u, warp_sums, eq_total);
        const bool take = gt || (eq && n_eq + eq_before < krem);

        uint32_t take_total;
        const uint32_t pos = topk_med_scan(take ? 1u : 0u, warp_sums, take_total);
        if (take) {
            sel[n_sel + pos] = (uint64_t(key) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(i));
        }
        n_sel += take_total;
        n_eq  += eq_total;
    }
    __syncthreads();

    // bitonic sort of the k picks, descending; padded with zeros (below every real key)
    int n_pad = 1;
    while (n_pad < k) {
        n_pad <<= 1;
    }
    for (int i = k + threadIdx.x; i < n_pad; i += blockDim.x) {
        sel[i] = 0;
    }
    __syncthreads();
    for (int size = 2; size <= n_pad; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < n_pad; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const uint64_t a = sel[i];
                    const uint64_t b = sel[j];
                    if (desc ? (a < b) : (a > b)) {
                        sel[i] = b;
                        sel[j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        dst[int64_t(blockIdx.x)*k + i] = (int) (0xFFFFFFFFu - uint32_t(sel[i]));
    }
}

static bool top_k_med(const float * src, int * dst, const int64_t ncols, const int64_t nrows, const int64_t k, cudaStream_t stream) {
    if (k <= TOPK_SMALL_MAX_K || k > TOPK_MED_MAX_K || ncols > TOPK_MED_MAX_N || nrows > INT_MAX) {
        return false;
    }
    topk_med_kernel<<<(unsigned) nrows, TOPK_MED_THREADS, 0, stream>>>(src, dst, (int) ncols, (int) k);
    return true;
}

static bool top_k_small(ggml_cuda_pool & pool, const float * src, int * dst, const int64_t ncols, const int64_t nrows,
                        const int64_t k, cudaStream_t stream) {
    constexpr int64_t per_chunk = TOPK_SMALL_THREADS*TOPK_SMALL_ELEMS;
    const int64_t nchunks = (ncols + per_chunk - 1)/per_chunk;
    // worth it only for rows longer than one chunk; pass 2 holds all candidates of a row in one block
    if (k > TOPK_SMALL_MAX_K || ncols <= per_chunk || ncols > INT_MAX || nrows > 65535 || nchunks*k > per_chunk) {
        return false;
    }
    ggml_cuda_pool_alloc<uint64_t> cand(pool, nrows*nchunks*k);
    topk_small_chunks<<<dim3(nchunks, nrows), TOPK_SMALL_THREADS, 0, stream>>>(src, cand.get(), (int) ncols, (int) k);
    topk_small_final<<<nrows, TOPK_SMALL_THREADS, 0, stream>>>(cand.get(), dst, (int) (nchunks*k), (int) k);
    return true;
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();
    if (top_k_small(pool, src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
    if (top_k_med(src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Switch to `DeviceSegmentedTopK` for multi-row TopK once implemented
    // https://github.com/NVIDIA/cccl/issues/6391
    // TODO: investigate if there exists a point where parallelized argsort is faster than sequential top-k
    for (int i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    // Fall back to argsort + copy
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool   use_bitonic    = shared_mem <= max_shared_mem && ncols <= 1024;
    const int    chunk_nrows    = argsort_f32_i32_cuda_cub_chunk_nrows(src0->nb[1], nrows);

    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * chunk_nrows);
    int *                     tmp_dst = temp_dst_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        int iter_nrows = std::min((int64_t) chunk_nrows, nrows - i);

        if (use_bitonic) {
            argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        } else {
            argsort_f32_i32_cuda_cub(pool, src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src0_d += ncols * iter_nrows;
        dst_d  += k     * iter_nrows;
    }
#else                             // GGML_CUDA_USE_CUB
    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * nrows);
    int *                     tmp_dst = temp_dst_alloc.get();
    argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, nrows, GGML_SORT_ORDER_DESC, stream);
    CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), nrows,
                                 cudaMemcpyDeviceToDevice, stream));
#endif
}
