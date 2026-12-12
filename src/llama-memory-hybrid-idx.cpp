#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iterator>
#include <stdexcept>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(
        model,
        type_k, type_v, v_trans, kv_size, n_pad, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, offload, unified,
        filter_attn, filter_recr),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // [raw key | pooled key]: the pooled key of a block of compress_ratio cells lives in its last member's row
        hparams_idx.n_embd_head_k_full = 2*model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_pad, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()) {}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
    }
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        mem_idx->seq_rm(seq_id, p0, p1);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
    }
}

void llama_memory_hybrid_idx::qsa_repool_set(llama_seq_id seq_id) {
    if (!mem_idx) {
        return;
    }
    if (qsa_repool_strm.size() != mem_idx->get_n_stream()) {
        qsa_repool_strm.assign(mem_idx->get_n_stream(), false);
    }
    if (seq_id < 0) {
        std::fill(qsa_repool_strm.begin(), qsa_repool_strm.end(), true);
    } else {
        qsa_repool_strm[mem_idx->seq_stream(seq_id)] = true;
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        mem_idx->seq_add(seq_id, p0, p1, shift);
        if (shift != 0) {
            qsa_repool_set(seq_id);
        }
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);
    if (d != 1) {
        qsa_repool_set(seq_id);
    }

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    // The indexer mirrors the attention cache, so it uses the same PARTIAL_ONLY gate.
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        if (mem_idx) {
            mem_idx->state_write(io, seq_id, flags);
        }
    }

}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);
        }

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            if (mem_idx) {
                mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->seq_rm(seq_id, -1, -1);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->seq_rm(seq_id, -1, -1);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {}

bool llama_memory_hybrid_idx_context::next() {
    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    return res;
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

void llama_memory_hybrid_idx_context::set_input_qsa_sel(
        ggml_tensor * blk_cells,
        ggml_tensor * blk_mask,
        ggml_tensor * tail_cells,
        ggml_tensor * tail_cells_g,
        ggml_tensor * tail_mask,
        ggml_tensor * blk_rep,
        ggml_tensor * new_cells,
        ggml_tensor * new_rep,
        ggml_tensor * new_pos,
        const llama_ubatch * ubatch,
        uint32_t ratio) const {
    GGML_ASSERT(ratio > 1);
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    const int64_t r        = ratio;
    const int64_t n_blocks = blk_cells->ne[1];
    const int64_t n_ns     = blk_cells->ne[2];       // streams in this ubatch
    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_kv     = get_idx()->get_n_kv();

    GGML_ASSERT(n_tokens % n_ns == 0);
    const int64_t n_tps = n_tokens/n_ns;             // tokens per stream

    GGML_ASSERT(blk_mask->type == GGML_TYPE_F16 && blk_mask->ne[0] == n_blocks && blk_mask->ne[1] == n_tps && blk_mask->ne[3] == n_ns);
    // r - 1 tail slots, then masked padding
    const int64_t n_tail = tail_cells->ne[0];
    GGML_ASSERT(n_tail >= r - 1 && tail_cells->ne[1] == n_tps && tail_cells->ne[2] == n_ns);

    // a graph uses only some of these inputs (unused ones have no buffer): fill host copies, then set the used ones
    std::vector<int32_t> h_blk_cells (ggml_nelements(blk_cells));
    std::vector<int32_t> h_tail_cells(ggml_nelements(tail_cells));
    std::vector<float>   h_tail_mask (ggml_nelements(tail_mask));
    std::vector<int32_t> h_blk_rep   (ggml_nelements(blk_rep));
    std::vector<int32_t> h_new_cells (ggml_nelements(new_cells));
    std::vector<int64_t> h_new_rep   (ggml_nelements(new_rep));
    std::vector<int32_t> h_new_pos   (ggml_nelements(new_pos));

    const int64_t kv_size = mem->get_mem_idx()->get_size();
    const int64_t n_new_g = new_rep->ne[0];
    int64_t       n_new   = 0;

    // a block is pooled into its last member's row; padding pools re-pool into rows nobody reads as a pooled key
    std::vector<int64_t> pad_rows;

    int32_t * dst_blk_cells  = h_blk_cells.data();
    // 0o: the block mask ([n_blocks, n_tokens] F16, ~82 MB for a 4096-token ubatch at 40k context) is written straight
    // into its host input buffer, row by row from one per-stream row of the visible blocks (it was built in a temporary
    // vector with a per-entry loop and then copied: 6.7 -> 55 ms per 4096-token ubatch from 0 to 40k tokens of
    // context on the Spark, the GPU idle meanwhile). Unused (no buffer): not built.
    if (blk_mask->buffer != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(blk_mask->buffer));
    }
    ggml_fp16_t * dst_blk_mask = blk_mask->buffer != nullptr ? (ggml_fp16_t *) blk_mask->data : nullptr;
    std::vector<ggml_fp16_t> blk_row(n_blocks);
    int32_t * dst_tail_cells = h_tail_cells.data();
    float   * dst_tail_mask  = h_tail_mask.data();

    std::vector<int32_t>      filled(n_blocks);
    std::vector<llama_seq_id> blk_seq(n_blocks);
    // 0o: tokens are placed by their rank in the sequence (its cells sorted by position, then cell), as mainline does
    // for qwen4exp (indexer_kpool_by_order): the cells of an M-RoPE image share one position. For text the rank is the
    // position, so text-only prompts are unchanged; positions alone crashed on the first image ("no row to pad").
    std::vector<int32_t>      ord_cell; // cell of each rank
    std::vector<int32_t>      cell_ord; // rank of each cell, -1 if empty
    std::vector<int32_t>      pos_start;
    const auto & sinfo = get_idx()->get_sinfo();
    GGML_ASSERT((int64_t) sinfo.n_stream() == n_ns && (int64_t) sinfo.size() == n_tps);
    // a token's rank, from the cell it was placed in
    auto tok_ord = [&](int64_t s, int64_t ii) {
        const int32_t q = cell_ord[sinfo.idxs[s][ii]];
        GGML_ASSERT(q >= 0 && "qsa: ubatch token without a cell");
        return (llama_pos) q;
    };

    for (int64_t s = 0; s < n_ns; ++s) {
        // one sequence per stream: positions name cells only within a sequence
        const llama_seq_id seq_of_stream = ubatch->seq_id[s*n_tps][0];
        const auto & cells = mem->get_mem_idx()->get_cells(seq_of_stream);

        const uint32_t strm   = mem->get_mem_idx()->seq_stream(seq_of_stream);
        const int64_t  row0   = (int64_t) strm*kv_size;
        const bool     repool = mem->qsa_repool(strm);

        int32_t * cur_blk_cells = dst_blk_cells + s*(r*n_blocks);

        std::fill(cur_blk_cells, cur_blk_cells + r*n_blocks, 0);
        std::fill(filled.begin(),  filled.end(),  0);
        std::fill(blk_seq.begin(), blk_seq.end(), -1);
        ord_cell.assign(n_blocks*r, -1);
        cell_ord.assign(n_kv, -1);

        // counting sort by position (stable in the cell index): rank = cells before it in (position, cell) order;
        // M-RoPE positions can run past the cell count (an image advances them by its extent), ranks cannot
        llama_pos p_max = -1;
        for (int64_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j)) {
                p_max = std::max(p_max, cells.pos_get(j));
            }
        }
        pos_start.assign((size_t) p_max + 2, 0);
        for (int64_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j)) {
                const llama_pos p = cells.pos_get(j);
                GGML_ASSERT(p >= 0);
                pos_start[p + 1]++;
            }
        }
        for (llama_pos p = 0; p <= p_max; ++p) {
            pos_start[p + 1] += pos_start[p];
        }

        for (int64_t j = 0; j < n_kv; ++j) {
            if (cells.is_empty(j)) {
                continue;
            }

            const llama_pos p = pos_start[cells.pos_get(j)]++; // the cell's rank
            const int64_t   b = p/r;
            GGML_ASSERT(b < n_blocks && "qsa: cell rank runs past the cell window");

            const llama_seq_id sj = cells.seq_get(j);
            if (blk_seq[b] < 0) {
                blk_seq[b] = sj;
            }
            GGML_ASSERT(blk_seq[b] == sj && "qsa: one sequence per stream");

            cur_blk_cells[b*r + (p%r)] = (int32_t) j;
            ord_cell[p] = (int32_t) j;
            cell_ord[j] = (int32_t) p;
            filled[b]++;
        }

        // the pooled key of each block, and the blocks to pool now
        for (int64_t b = 0; b < n_blocks; ++b) {
            const int32_t last = cur_blk_cells[b*r + r - 1];
            h_blk_rep[s*n_blocks + b] = (int32_t) (row0 + (filled[b] == r ? last : 0));
        }

        auto add_new = [&](int64_t b) {
            GGML_ASSERT(n_new < n_new_g);
            for (int64_t k = 0; k < r; ++k) {
                h_new_cells[n_new*r + k] = (int32_t) (row0 + cur_blk_cells[b*r + k]);
            }
            h_new_rep[n_new] = row0 + cur_blk_cells[b*r + r - 1];
            // the pooled key rotates to the M-RoPE position of its first member (text: b*r in every section)
            const int32_t   c0 = cur_blk_cells[b*r];
            const llama_pos p0 = cells.pos_get(c0);
            llama_pos py = p0;
            llama_pos px = p0;
            if (ubatch->is_pos_2d()) {
                const auto & e = cells.ext_get(c0);
                py = e.y;
                px = e.x;
            }
            h_new_pos[0*n_new_g + n_new] = (int32_t) p0;
            h_new_pos[1*n_new_g + n_new] = (int32_t) py;
            h_new_pos[2*n_new_g + n_new] = (int32_t) px;
            h_new_pos[3*n_new_g + n_new] = (int32_t) p0;
            n_new++;
        };

        if (repool) {
            for (int64_t b = 0; b < n_blocks; ++b) {
                if (filled[b] == r) {
                    add_new(b);
                }
            }
            mem->qsa_repool_done(strm);
        } else {
            // the ubatch's tokens that complete a block, the block's other members are already in the cache
            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const llama_pos q = tok_ord(s, ii);
                const int64_t   b = q/r;
                if ((q + 1) % r == 0 && filled[b] == r) {
                    add_new(b);
                }
            }
        }

        // rows of this ubatch's tokens that are not a block's last member
        for (int64_t ii = 0; ii < n_tps && (int64_t) pad_rows.size() < n_new_g; ++ii) {
            const llama_pos q = tok_ord(s, ii);
            if ((q + 1) % r != 0) {
                pad_rows.push_back(row0 + ord_cell[q]);
            }
        }

        static const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
        static const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);

        // visible blocks for the stream's sequence; a token sees the prefix of this row below its own block
        for (int64_t b = 0; b < n_blocks; ++b) {
            blk_row[b] = filled[b] == r && blk_seq[b] == seq_of_stream ? f16_zero : f16_ninf;
        }

        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const int64_t      i      = s*n_tps + ii;
            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const llama_pos    q      = tok_ord(s, ii);

            // complete blocks that end at or before the token, then the token's incomplete block
            const int64_t n_vis = (q + 1)/r;

            if (dst_blk_mask != nullptr) {
                ggml_fp16_t * cur_mask = dst_blk_mask + i*n_blocks;
                if (seq_id == seq_of_stream) {
                    const int64_t n_pre = std::min<int64_t>(std::max<int64_t>(n_vis, 0), n_blocks);
                    memcpy(cur_mask, blk_row.data(), n_pre*sizeof(ggml_fp16_t));
                    std::fill(cur_mask + n_pre, cur_mask + n_blocks, f16_ninf);
                } else {
                    for (int64_t b = 0; b < n_blocks; ++b) {
                        const bool vis = b < n_vis && filled[b] == r && blk_seq[b] == seq_id;
                        cur_mask[b] = vis ? f16_zero : f16_ninf;
                    }
                }
            }

            int32_t * cur_tail      = dst_tail_cells + i*n_tail;
            float   * cur_tail_mask = dst_tail_mask  + i*n_tail;
            for (int64_t k = 0; k < n_tail; ++k) {
                const llama_pos pt = (llama_pos) (n_vis*r + k);
                const int32_t   c  = k < r - 1 && pt <= q ? ord_cell[pt] : -1;
                cur_tail[k]      = c >= 0 ? c : (int32_t) n_kv;
                cur_tail_mask[k] = c >= 0 ? 0.0f : -INFINITY;
            }
        }
    }

    // padding: pool any cells into a row whose pooled half is never read
    if (n_new < n_new_g) {
        GGML_ASSERT(!pad_rows.empty() && "qsa: no row to pad the pooling into");
    }
    for (int64_t i = n_new; i < n_new_g; ++i) {
        const int64_t row = pad_rows[(i - n_new) % pad_rows.size()];
        for (int64_t k = 0; k < r; ++k) {
            h_new_cells[i*r + k] = (int32_t) row;
        }
        h_new_rep[i] = row;
    }

    auto put = [](ggml_tensor * t, const void * src) {
        if (t->buffer != nullptr) {
            GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer));
            memcpy(t->data, src, ggml_nbytes(t));
        }
    };
    put(blk_cells,  h_blk_cells.data());
    put(tail_cells, h_tail_cells.data());
    put(tail_mask,  h_tail_mask.data());
    put(blk_rep,    h_blk_rep.data());
    put(new_cells,  h_new_cells.data());
    put(new_rep,    h_new_rep.data());
    put(new_pos,    h_new_pos.data());

    for (auto & c : h_tail_cells) {
        c = c == (int32_t) n_kv ? 0 : c;
    }
    put(tail_cells_g, h_tail_cells.data());
}

uint32_t llama_memory_hybrid_idx_context::get_qsa_n_new(const llama_ubatch & ubatch, uint32_t ratio, uint32_t n_blocks) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    const uint32_t n_ns  = get_n_stream();
    const uint32_t n_tps = ubatch.n_tokens/n_ns;

    uint32_t n = 0;
    for (uint32_t s = 0; s < n_ns; ++s) {
        // a reserve ubatch (graph_reserve) carries no per-token sequence ids, only the unique ones
        const llama_seq_id * ids = ubatch.seq_id ? ubatch.seq_id[s*n_tps] : nullptr;
        const llama_seq_id   seq = ids ? ids[0] : (s < ubatch.n_seqs_unq ? ubatch.seq_id_unq[s] : 0);
        const uint32_t      strm = mem->get_mem_idx()->seq_stream(seq);
        // a run of n_tps positions completes at most ceil(n_tps/ratio) blocks
        n += mem->qsa_repool(strm) ? n_blocks : (n_tps + ratio - 1)/ratio;
    }

    return std::max(n, 1u);
}

ggml_tensor * llama_memory_hybrid_idx_context::get_idx_storage(int32_t il) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    return mem->get_mem_idx()->get_k_storage(il);
}
