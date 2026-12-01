#pragma once

// 0o: dense --lossy / --expert-opt - calibrated FFN channel pruning.
//
// MoE models take the n_expert_used_lossy routing reduction (llama-model.cpp);
// non-MoE models instead shrink every dense FFN (ffn_gate/ffn_up/ffn_down) to
// N% of its channels at load. which channels to keep is decided once per model
// by a short calibration run: a tracker accumulates mean |post-GLU activation|
// per channel (the input of the down projection, read back from the computed
// graph through the calibration tracker) and combines it with the L2 norm of
// the matching ffn_down input row (both normalized per
// layer):
//   score[c] = mean_abs_act[c] * down_row_norm[c]
// (mean |pre-GLU gate| was tried first and produced gibberish: a strongly
// negative gate has a large |value| but silu(gate) ~= 0, so pre-GLU magnitudes
// are anti-correlated with true channel importance)
// the keep-lists are stored in <model>.dopt so later loads skip calibration.
//
// File format (binary, little-endian host layout):
//   u32 magic = 0x31504443 ('CDP1'), u32 version = 1, u32 n_layer, u32 pct,
//   then per layer: u32 n_ff, u32 keep_count, keep_count sorted u32 keep
//   indices. n_ff == 0 marks a layer that was not pruned. a file whose pct
//   differs from the requested --lossy percentage is recalibrated.
//
// Weight repack: gate/up are [n_embd, n_ff] - a kept channel is a contiguous
// range of quantization blocks, so those are plain memcpys. down is
// [n_ff, n_embd] - kept channels sit INSIDE the blocks of every row, so each
// row is dequantized, gathered and requantized (same type when the type has a
// from_float_ref, q4_K otherwise - IQ types cannot be requantized). keep
// counts are rounded up to a multiple of 256 so any quant block size divides
// the new n_ff.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ggml-cpp.h"

struct ggml_cgraph;
struct ggml_tensor;
struct llama_model;

class llama_dense_prune {
public:
    // engage for a dense --lossy model after all tensors are loaded. with a
    // valid .dopt at dopt_path the keep-lists are loaded and ready() returns
    // true (call apply() right away). otherwise a tracker engages and the
    // caller must run a calibration generation (the llama-context compute
    // hook drives observe_graph) and then call apply(). returns nullptr when
    // the model has no prunable dense FFN.
    static std::unique_ptr<llama_dense_prune> create(llama_model & model, int32_t lossy_pct, const char * dopt_path);

    bool is_tracker() const;

    // keep-lists were loaded from a .dopt - no calibration needed
    bool ready() const;

    // tracker: accumulate per-channel |gate activation| stats from a computed graph
    void observe_graph(ggml_cgraph * gf);

    // tracker: finalize the keep-lists from the accumulated stats, write the
    // .dopt, then prune. ready(): prune immediately. returns false on any
    // failure - the model then keeps running at full size
    bool apply(llama_model & model);

private:
    llama_dense_prune() = default;

    bool load_dopt(llama_model & model);
    bool save_dopt() const;

    // tracker: compute keep indices from the accumulated stats + down norms
    bool finalize(llama_model & model);

    struct layer_info {
        int n_ff = 0;   // 0 = layer not pruned
        int keep = 0;   // target keep count (multiple of 256)

        // ready: sorted keep indices
        std::vector<uint32_t> idx;

        // tracker: accumulated |gate activation| sums and observation count
        std::vector<double> gate_sum;
        int64_t n_obs = 0;
        bool    bad   = false; // unexpected tensor in the graph - do not prune
    };

    bool tracker = false;

    int32_t pct = 70;

    std::string dopt_path;

    std::vector<layer_info> layers;

    // pruned weights live here (owned by the model through this object)
    ggml_context_ptr        prune_ctx;
    ggml_backend_buffer_ptr prune_buf;
};

// process-global active tracker, consulted by llm_graph_context::build_ffn
// (which has no model reference) to pin the pre-GLU gate activations as graph
// outputs so their compute buffers survive until observe_graph reads them.
// process-global single-model calibration tracker.
void llama_dense_prune_set_active(const llama_dense_prune * p);
const llama_dense_prune * llama_dense_prune_get_active();
