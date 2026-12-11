#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

#include <cstdint>

const char * ggml_cuda_mmq_cache_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, int64_t ne10_padded, int64_t ne11, bool native_fp4, bool dedup_bcast, int layout) {
    if (!ctx.mmq_reuse || ctx.mmq_cache_ptr == nullptr || ctx.mmq_cache_src1 != src1 || ctx.mmq_cache_ids != ids ||
            ctx.mmq_cache_type != src0->type || ctx.mmq_cache_ne10_padded != ne10_padded || ctx.mmq_cache_ne11 != ne11 ||
            ctx.mmq_cache_native_fp4 != native_fp4 || ctx.mmq_cache_dedup_bcast != dedup_bcast || ctx.mmq_cache_layout != layout) {
        return nullptr;
    }
    return (const char *) ctx.mmq_cache_ptr;
}

static char * mmq_cache_alloc(ggml_backend_cuda_context & ctx, size_t nbytes) {
    auto alloc = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), nbytes);
    char * ptr = alloc->ptr;
    ctx.mmq_cache_allocations.push_back(std::move(alloc));
    return ptr;
}

const char * ggml_cuda_mmq_cache_store(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, int64_t ne10_padded, int64_t ne11, bool native_fp4, bool dedup_bcast, size_t nbytes, int layout) {
    const char * ptr = mmq_cache_alloc(ctx, nbytes);
    ctx.mmq_cache_src1 = src1;
    ctx.mmq_cache_ids = ids;
    ctx.mmq_cache_ptr = ptr;
    ctx.mmq_cache_type = src0->type;
    ctx.mmq_cache_ne10_padded = ne10_padded;
    ctx.mmq_cache_ne11 = ne11;
    ctx.mmq_cache_native_fp4 = native_fp4;
    ctx.mmq_cache_dedup_bcast = dedup_bcast;
    ctx.mmq_cache_layout = layout;
    return ptr;
}

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0>(ctx, args, stream);
            break;
#if !defined(GGML_USE_HIP)
        case GGML_TYPE_PTQ1_0:
            mul_mat_q_case<GGML_TYPE_PTQ1_0>(ctx, args, stream);
            break;
#endif // !defined(GGML_USE_HIP)
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_q_case<GGML_TYPE_MXFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ne01 % 128 != 0;

    const bool use_native_fp4 = blackwell_mma_available(cc) && (src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4);
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    const bool reuse = ctx.mmq_reuse && src0->op != GGML_OP_VIEW && (ids ? ne12 : ne11) <= 8;

    if (!ids) {
        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block +
            ggml_cuda_mmq_get_J_max(src0->type, fallback, cc, ne11) * sizeof(block_q8_1_mmq);
        const char * src1_q8_1 = reuse ? ggml_cuda_mmq_cache_lookup(ctx, src0, src1, nullptr, ne10_padded, ne11, use_native_fp4, false, 0) : nullptr;
        bool cache_hit = src1_q8_1 != nullptr;

        // 0o: prefill batches: the q8_1 copy of src1 only depends on src1 and the scale layout of src0's type,
        // so consecutive matmuls on one src1 (also with different weight types sharing a layout) quantize it once
        static const bool oo_no_big_reuse = getenv("OO_MMQ_NO_BIG_REUSE") != nullptr; // A/B
        const bool big_reuse = ctx.mmq_reuse && !reuse && !use_native_fp4 && src0->op != GGML_OP_VIEW && !oo_no_big_reuse;
        bool big_store = false;
        if (big_reuse) {
            const int layout = (int) mmq_get_q8_1_ds_layout(src0->type);
            if (ctx.mmq_big_src1 == src1 && ctx.mmq_big_layout == layout && ctx.mmq_big_ne10_padded == ne10_padded) {
                src1_q8_1 = (const char *) ctx.mmq_big_ptr;
                cache_hit = true;
            } else {
                // room for the largest J tile so the kernels' out-of-bounds tile reads stay inside the buffer
                const size_t nbytes_big = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1_mmq)/QK8_1_MMQ + 128*sizeof(block_q8_1_mmq);
                cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
                CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
                if (nbytes_big > ctx.mmq_big_size && capture == cudaStreamCaptureStatusNone) {
                    if (ctx.mmq_big_ptr != nullptr) {
                        CUDA_CHECK(cudaFree(ctx.mmq_big_ptr)); // synchronizes: no queued kernel still reads it
                        ctx.mmq_big_ptr  = nullptr;
                        ctx.mmq_big_size = 0;
                    }
                    const size_t nbytes_alloc = std::max(nbytes_big, (size_t) 64 << 20);
                    if (cudaMalloc(&ctx.mmq_big_ptr, nbytes_alloc) == cudaSuccess) {
                        ctx.mmq_big_size = nbytes_alloc;
                    } else {
                        (void) cudaGetLastError();
                        ctx.mmq_big_ptr = nullptr;
                    }
                }
                if (ctx.mmq_big_ptr != nullptr && nbytes_big <= ctx.mmq_big_size) {
                    src1_q8_1                = (const char *) ctx.mmq_big_ptr;
                    ctx.mmq_big_src1         = src1;
                    ctx.mmq_big_layout       = layout;
                    ctx.mmq_big_ne10_padded  = ne10_padded;
                    big_store                = true;
                } else {
                    ctx.mmq_big_src1 = nullptr;
                }
            }
        }

        ggml_cuda_pool_alloc<char> src1_q8_1_alloc(ctx.pool());
        if (!cache_hit && !big_store) {
            if (reuse) {
                src1_q8_1 = ggml_cuda_mmq_cache_store(ctx, src0, src1, nullptr, ne10_padded, ne11, use_native_fp4, false, nbytes_src1_q8_1, 0);
            } else {
                src1_q8_1_alloc.alloc(nbytes_src1_q8_1);
                src1_q8_1 = src1_q8_1_alloc.ptr;
            }
        }

        if (!cache_hit) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1_d, nullptr, const_cast<char *>(src1_q8_1), src0->type, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else if (ctx.mmq_glu_src1 == src1) {
                const ggml_tensor * gate = src1->src[0];
                const ggml_tensor * up   = src1->src[1];
                const int64_t sg1 = gate->nb[1] / ts_src1, sg2 = gate->nb[2] / ts_src1, sg3 = gate->nb[3] / ts_src1;
                const int64_t su1 = up->nb[1]   / ts_src1, su2 = up->nb[2]   / ts_src1, su3 = up->nb[3]   / ts_src1;
                quantize_mmq_q8_1_swiglu_cuda((const float *) gate->data, (const float *) up->data, const_cast<char *>(src1_q8_1),
                                              src0->type, ne10, sg1, sg2, sg3, su1, su2, su3, ne10_padded, ne11, ne12, ne13, stream);
            } else {
                quantize_mmq_q8_1_cuda(src1_d, nullptr, const_cast<char *>(src1_q8_1), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1, nullptr, nullptr, dst_d,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ne1};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;
    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block +
        ggml_cuda_mmq_get_J_max(src0->type, fallback, cc, ne11) * sizeof(block_q8_1_mmq);
    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;
    const char * src1_q8_1 = reuse ? ggml_cuda_mmq_cache_lookup(ctx, src0, src1, ids, ne10_padded, ne11_flat, use_native_fp4, dedup_bcast, 0) : nullptr;
    const bool cache_hit = src1_q8_1 != nullptr;
    ggml_cuda_pool_alloc<char> src1_q8_1_alloc(ctx.pool());
    if (!cache_hit) {
        if (reuse) {
            src1_q8_1 = ggml_cuda_mmq_cache_store(ctx, src0, src1, ids, ne10_padded, ne11_flat, use_native_fp4, dedup_bcast, nbytes_src1_q8_1, 0);
        } else {
            src1_q8_1_alloc.alloc(nbytes_src1_q8_1);
            src1_q8_1 = src1_q8_1_alloc.ptr;
        }
    }

    const bool map_hit = reuse && ctx.mmq_map_ids == ids && ctx.mmq_map_ne02 == ne02 && ctx.mmq_map_ne12 == ne12 &&
        ctx.mmq_map_ne11 == ne11 && ctx.mmq_map_dedup_bcast == dedup_bcast;
    const int32_t * ids_src1 = nullptr;
    const int32_t * ids_dst = nullptr;
    const int32_t * expert_bounds = nullptr;
    ggml_cuda_pool_alloc<int32_t> ids_src1_alloc(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> ids_dst_alloc(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> expert_bounds_alloc(ctx.pool());
    if (map_hit) {
        ids_src1 = ctx.mmq_map_src1;
        ids_dst = ctx.mmq_map_dst;
        expert_bounds = ctx.mmq_map_bounds;
    } else if (reuse) {
        ids_src1 = (const int32_t *) mmq_cache_alloc(ctx, ne_get_rows*sizeof(int32_t));
        ids_dst = (const int32_t *) mmq_cache_alloc(ctx, ne_get_rows*sizeof(int32_t));
        expert_bounds = (const int32_t *) mmq_cache_alloc(ctx, (ne02 + 1)*sizeof(int32_t));
    } else {
        ids_src1_alloc.alloc(ne_get_rows);
        ids_dst_alloc.alloc(ne_get_rows);
        expert_bounds_alloc.alloc(ne02 + 1);
        ids_src1 = ids_src1_alloc.ptr;
        ids_dst = ids_dst_alloc.ptr;
        expert_bounds = expert_bounds_alloc.ptr;
    }

    if (!map_hit) {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, const_cast<int32_t *>(ids_src1),
            const_cast<int32_t *>(ids_dst), const_cast<int32_t *>(expert_bounds),
            ne02, ne12, n_expert_used, ne11, si1, sis1, /*write_inverse =*/ dedup_bcast, stream);
        CUDA_CHECK(cudaGetLastError());
        if (reuse) {
            ctx.mmq_map_ids = ids;
            ctx.mmq_map_ne02 = ne02;
            ctx.mmq_map_ne12 = ne12;
            ctx.mmq_map_ne11 = ne11;
            ctx.mmq_map_dedup_bcast = dedup_bcast;
            ctx.mmq_map_src1 = ids_src1;
            ctx.mmq_map_dst = ids_dst;
            ctx.mmq_map_bounds = expert_bounds;
        }
    }

    if (!cache_hit) {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (dedup_bcast) {
            // quantize each token once, scatter its block to all n_expert_used slots
            if (use_native_fp4) {
                quantize_scatter_mmq_fp4_cuda(src1_d, ids_src1, const_cast<char *>(src1_q8_1), src0->type, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_scatter_mmq_q8_1_cuda(src1_d, ids_src1, const_cast<char *>(src1_q8_1), src0->type, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            }
        } else if (use_native_fp4) {
            quantize_mmq_fp4_cuda(src1_d, ids_src1, const_cast<char *>(src1_q8_1), src0->type, ne10, s11, s12, s13,
                                    ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1_d, ids_src1, const_cast<char *>(src1_q8_1), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1, ids_dst, expert_bounds, dst_d,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02, ne02, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ne12};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
#if !defined(GGML_USE_HIP)
        case GGML_TYPE_PTQ1_0:
            mmq_supported = turing_mma_available(cc);
            break;
#endif // !defined(GGML_USE_HIP)
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        return false;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10) lacks native dp4a, loses to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA) {
        return n_experts > 0;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}
