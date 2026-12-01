#include "llama-dense-prune.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <thread>

#define DENSE_PRUNE_MAGIC   0x31504443 // 'CDP1'
#define DENSE_PRUNE_VERSION 1

// keep counts are rounded up to this so every quantization block size
// (32 or 256) divides the pruned n_ff
#define DENSE_PRUNE_KEEP_ALIGN 256

// max ffn_gate tensor readback per layer per graph (decode singles are tiny,
// the calibration prompt is decoded in small chunks)
#define DENSE_PRUNE_MAX_READBACK (256 * 1024 * 1024)

// simple std::thread row partition (the distributable builds have no OpenMP)
static void dp_parallel_rows(int64_t n_rows, const std::function<void(int64_t r0, int64_t r1, int ith, int nth)> & fn) {
    int nth = (int) std::thread::hardware_concurrency();
    nth = (int) std::max<int64_t>(1, std::min<int64_t>({16, nth, n_rows}));
    if (nth == 1) {
        fn(0, n_rows, 0, 1);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(nth - 1);
    for (int ith = 1; ith < nth; ith++) {
        workers.emplace_back(fn, n_rows * ith / nth, n_rows * (ith + 1) / nth, ith, nth);
    }
    fn(0, n_rows / nth, 0, nth);
    for (auto & w : workers) {
        w.join();
    }
}

// 1D f32/f16 tensor of length n (ffn_gate_b / ffn_up_b / ffn_act)
static bool dp_is_channel_vector(const ggml_tensor * t, int64_t n) {
    return t->ne[0] == n && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1 &&
           (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16);
}

bool llama_dense_prune::is_tracker() const {
    return tracker;
}

bool llama_dense_prune::ready() const {
    return !tracker && !layers.empty();
}

std::unique_ptr<llama_dense_prune> llama_dense_prune::create(llama_model & model, int32_t lossy_pct, const char * dopt_path) {
    auto dp = std::unique_ptr<llama_dense_prune>(new llama_dense_prune());

    dp->pct = lossy_pct > 0 ? std::min(99, std::max(10, lossy_pct)) : 70;
    if (dopt_path != nullptr) {
        dp->dopt_path = dopt_path;
    }

    dp->layers.resize(model.layers.size());

    int n_prunable = 0;
    for (int il = 0; il < (int) model.layers.size(); il++) {
        const llama_layer & l = model.layers[il];

        ggml_tensor * gate = l.ffn_gate;
        ggml_tensor * up   = l.ffn_up;
        ggml_tensor * down = l.ffn_down;
        if (gate == nullptr || up == nullptr || down == nullptr) {
            continue;
        }

        auto skip = [&il](const char * reason) {
            LLAMA_LOG_WARN("lossy: layer %d FFN is not prunable (%s) - left at full size\n", il, reason);
        };

        // [n_embd, n_ff] for gate/up, [n_ff, n_embd] for down
        const int64_t n_ff   = gate->ne[1];
        const int64_t n_embd = gate->ne[0];
        if (gate->ne[2] != 1 || gate->ne[3] != 1 || up->ne[2] != 1 || up->ne[3] != 1 ||
            down->ne[2] != 1 || down->ne[3] != 1) {
            skip("weights are not 2D");
            continue;
        }
        if (up->ne[1] != n_ff || down->ne[0] != n_ff || up->ne[0] != n_embd || down->ne[1] != n_embd) {
            skip("ffn_gate/up/down dims do not agree");
            continue;
        }
        if (!ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || !ggml_is_contiguous(down)) {
            skip("weights are not contiguous");
            continue;
        }

        const auto * gt = ggml_get_type_traits(gate->type);
        const auto * ut = ggml_get_type_traits(up->type);
        const auto * dt = ggml_get_type_traits(down->type);
        if (n_embd % gt->blck_size != 0 || n_embd % ut->blck_size != 0) {
            skip("n_embd is not a multiple of the quantization block size");
            continue;
        }
        if (n_ff % DENSE_PRUNE_KEEP_ALIGN != 0 || n_ff % dt->blck_size != 0) {
            skip("n_ff is not a multiple of 256");
            continue;
        }
        // down rows are dequantized/gathered/requantized - needs a dequantizer
        if (dt->to_float == nullptr) {
            skip("ffn_down type cannot be dequantized");
            continue;
        }

        // GPU-offloaded layers are left alone (host buffers only)
        if (gate->buffer == nullptr || up->buffer == nullptr || down->buffer == nullptr ||
            !ggml_backend_buft_is_host(ggml_backend_buffer_get_type(gate->buffer)) ||
            !ggml_backend_buft_is_host(ggml_backend_buffer_get_type(up->buffer)) ||
            !ggml_backend_buft_is_host(ggml_backend_buffer_get_type(down->buffer))) {
            skip("weights are not in host memory");
            continue;
        }

        // per-channel tensors we would have to gather along
        if ((l.ffn_gate_b && !dp_is_channel_vector(l.ffn_gate_b, n_ff)) ||
            (l.ffn_up_b   && !dp_is_channel_vector(l.ffn_up_b,   n_ff)) ||
            (l.ffn_act    && !dp_is_channel_vector(l.ffn_act,    n_ff))) {
            skip("unexpected ffn bias/scale shape");
            continue;
        }
        // down bias is per output element - untouched, but check it is that
        if (l.ffn_down_b && !dp_is_channel_vector(l.ffn_down_b, n_embd)) {
            skip("unexpected ffn_down bias shape");
            continue;
        }
        // per-tensor scales (NVFP4) are kept as-is only when scalar
        if ((l.ffn_gate_s && ggml_nelements(l.ffn_gate_s) != 1) ||
            (l.ffn_up_s   && ggml_nelements(l.ffn_up_s)   != 1) ||
            (l.ffn_down_s && ggml_nelements(l.ffn_down_s) != 1)) {
            skip("unexpected per-tensor scale shape");
            continue;
        }

        // N% of the channels, ceil, rounded up to a multiple of 256 so the
        // pruned n_ff divides every quant block size
        int64_t keep = (n_ff * dp->pct + 99) / 100;
        keep = std::min<int64_t>(n_ff, ((keep + DENSE_PRUNE_KEEP_ALIGN - 1) / DENSE_PRUNE_KEEP_ALIGN) * DENSE_PRUNE_KEEP_ALIGN);
        if (keep >= n_ff) {
            continue; // nothing to gain
        }

        auto & li = dp->layers[il];
        li.n_ff = (int) n_ff;
        li.keep = (int) keep;
        n_prunable++;
    }

    if (n_prunable == 0) {
        LLAMA_LOG_WARN("lossy: no prunable dense FFN layers found - running the full model\n");
        return nullptr;
    }

    if (!dp->dopt_path.empty() && dp->load_dopt(model)) {
        LLAMA_LOG_WARN("lossy: loaded calibrated FFN keep-lists from %s\n", dp->dopt_path.c_str());
        return dp;
    }

    // no usable calibration data - engage the tracker, the first context runs
    // the calibration generation and then applies the prune
    dp->tracker = true;
    for (auto & li : dp->layers) {
        if (li.n_ff > 0) {
            li.gate_sum.assign(li.n_ff, 0.0);
        }
    }
    llama_dense_prune_set_active(dp.get());

    LLAMA_LOG_WARN("lossy: dense model, pruning every prunable FFN to %d%% of its channels\n", dp->pct);
    LLAMA_LOG_WARN("lossy: no calibration data%s%s - running a one-time calibration (~512 tokens) before serving\n",
                   dp->dopt_path.empty() ? "" : " at ", dp->dopt_path.empty() ? "" : dp->dopt_path.c_str());

    return dp;
}

bool llama_dense_prune::load_dopt(llama_model & model) {
    FILE * f = fopen(dopt_path.c_str(), "rb");
    if (f == nullptr) {
        return false; // silent - missing file means "calibrate", not an error
    }

    auto fail = [&f](const char * reason) {
        LLAMA_LOG_WARN("lossy: calibration file is invalid (%s) - recalibrating\n", reason);
        fclose(f);
        return false;
    };

    uint32_t header[4] = {0, 0, 0, 0};
    if (fread(header, sizeof(uint32_t), 4, f) != 4) {
        return fail("too short");
    }
    if (header[0] != DENSE_PRUNE_MAGIC || header[1] != DENSE_PRUNE_VERSION) {
        return fail("bad magic/version");
    }
    if (header[2] != (uint32_t) layers.size()) {
        return fail("layer count does not match this model");
    }
    if (header[3] != (uint32_t) pct) {
        return fail("keep ratio differs from the requested --lossy percentage");
    }

    // parse into temporaries, commit only when the whole file validated
    std::vector<int> keep_all(layers.size(), 0);
    std::vector<std::vector<uint32_t>> idx_all(layers.size());

    for (int il = 0; il < (int) layers.size(); il++) {
        const auto & li = layers[il];

        uint32_t lh[2] = {0, 0};
        if (fread(lh, sizeof(uint32_t), 2, f) != 2) {
            return fail("truncated");
        }
        if (lh[0] == 0) {
            if (lh[1] != 0) {
                return fail("bad unpruned layer record");
            }
            continue; // layer was not pruned
        }
        if (li.n_ff == 0 || (int) lh[0] != li.n_ff) {
            return fail("n_ff does not match this model");
        }
        if (lh[1] == 0 || lh[1] > lh[0] || lh[1] % DENSE_PRUNE_KEEP_ALIGN != 0) {
            return fail("bad keep count");
        }

        std::vector<uint32_t> idx(lh[1]);
        if (fread(idx.data(), sizeof(uint32_t), lh[1], f) != lh[1]) {
            return fail("truncated");
        }
        for (uint32_t i = 0; i < lh[1]; i++) {
            if (idx[i] >= lh[0] || (i > 0 && idx[i] <= idx[i - 1])) {
                return fail("keep indices are not sorted/in range");
            }
        }

        keep_all[il] = (int) lh[1]; // the file is authoritative (may differ from pct)
        idx_all[il]  = std::move(idx);
    }
    fclose(f);

    for (int il = 0; il < (int) layers.size(); il++) {
        if (keep_all[il] == 0) {
            layers[il].n_ff = 0; // recorded as unpruned
            continue;
        }
        layers[il].keep = keep_all[il];
        layers[il].idx  = std::move(idx_all[il]);
    }

    (void) model;
    return true;
}

bool llama_dense_prune::save_dopt() const {
    if (dopt_path.empty()) {
        return false;
    }

    // model dirs are often read-only - fall back to ./<basename>.dopt (the
    // load path checks the same two locations)
    std::string path = dopt_path;
    FILE * f = fopen(path.c_str(), "wb");
    if (f == nullptr) {
        path = dopt_path.substr(dopt_path.find_last_of("/\\") + 1);
        f = fopen(path.c_str(), "wb");
    }
    if (f == nullptr) {
        LLAMA_LOG_WARN("lossy: cannot write calibration data to %s: %s\n", dopt_path.c_str(), strerror(errno));
        return false;
    }

    const uint32_t header[4] = { DENSE_PRUNE_MAGIC, DENSE_PRUNE_VERSION, (uint32_t) layers.size(), (uint32_t) pct };
    bool ok = fwrite(header, sizeof(uint32_t), 4, f) == 4;
    for (const auto & li : layers) {
        const uint32_t lh[2] = { (uint32_t) li.n_ff, (uint32_t) li.idx.size() };
        ok = ok && fwrite(lh, sizeof(uint32_t), 2, f) == 2;
        ok = ok && (li.idx.empty() || fwrite(li.idx.data(), sizeof(uint32_t), li.idx.size(), f) == li.idx.size());
    }
    if (fclose(f) != 0) {
        ok = false;
    }
    if (!ok) {
        LLAMA_LOG_WARN("lossy: failed to write %s: %s\n", path.c_str(), strerror(errno));
        return false;
    }

    LLAMA_LOG_WARN("lossy: wrote calibration data to %s - later loads skip the calibration\n", path.c_str());
    return true;
}

void llama_dense_prune::observe_graph(ggml_cgraph * gf) {
    if (gf == nullptr) {
        return;
    }

    for (int il = 0; il < (int) layers.size(); il++) {
        auto & li = layers[il];
        if (li.n_ff == 0 || li.bad) {
            continue;
        }

        // build_ffn pins the post-GLU activations under this fixed name when
        // a tracker is active (the GLU output node name varies by variant)
        const std::string name = "oo_dense_prune_act-" + std::to_string(il);
        const ggml_tensor * t = ggml_graph_get_tensor(gf, name.c_str());
        if (t == nullptr) {
            continue; // layer not present in this graph
        }
        if (t->type != GGML_TYPE_F32 || t->ne[0] != li.n_ff || !ggml_is_contiguous(t) ||
            ggml_nelements(t) % li.n_ff != 0 || ggml_nbytes(t) > DENSE_PRUNE_MAX_READBACK) {
            LLAMA_LOG_WARN("lossy: unexpected GLU output tensor for layer %d - that layer will not be pruned\n", il);
            li.bad = true;
            continue;
        }

        const int64_t n_cols = ggml_nelements(t) / li.n_ff;

        // the graph has been computed - the activations are materialized in
        // the compute buffer and can be read back for free
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));

        if (getenv("OO_DENSE_PRUNE_DEBUG") != nullptr && il == 0 && li.n_obs == 0) {
            LLAMA_LOG_WARN("lossy debug: layer 0 act[0..7] = %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f (n_cols=%lld)\n",
                           buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7], (long long) n_cols);
        }

        for (int64_t j = 0; j < n_cols; j++) {
            const float * row = buf.data() + j * li.n_ff;
            for (int c = 0; c < li.n_ff; c++) {
                li.gate_sum[c] += fabsf(row[c]);
            }
        }
        li.n_obs += n_cols;
    }
}

bool llama_dense_prune::finalize(llama_model & model) {
    const char * env = getenv("OO_DENSE_PRUNE_METRIC");
    const bool gate_only = env != nullptr && strcmp(env, "gate") == 0;

    // debug: keep the first `keep` channels of every layer, no stats -
    // isolates the repack machinery from the channel selection
    const char * env_contig = getenv("OO_DENSE_PRUNE_CONTIG");
    if (env_contig != nullptr && env_contig[0] == '1') {
        for (auto & li : layers) {
            if (li.n_ff == 0) {
                continue;
            }
            li.idx.resize(li.keep);
            std::iota(li.idx.begin(), li.idx.end(), 0);
        }
        (void) model;
        return true;
    }

    const bool debug = getenv("OO_DENSE_PRUNE_DEBUG") != nullptr;

    int n_ready = 0;
    for (int il = 0; il < (int) layers.size(); il++) {
        auto & li = layers[il];
        if (li.n_ff == 0) {
            continue;
        }
        if (li.bad || li.n_obs == 0) {
            LLAMA_LOG_WARN("lossy: layer %d saw no calibration activations - left at full size\n", il);
            li.n_ff = 0;
            continue;
        }

        // mean |post-GLU activation| per channel, normalized to [0, 1]
        double amax = 0.0;
        for (int c = 0; c < li.n_ff; c++) {
            li.gate_sum[c] /= li.n_obs;
            amax = std::max(amax, li.gate_sum[c]);
        }
        if (amax <= 0.0) {
            LLAMA_LOG_WARN("lossy: layer %d has zero gate activations - left at full size\n", il);
            li.n_ff = 0;
            continue;
        }

        std::vector<double> score(li.n_ff);
        for (int c = 0; c < li.n_ff; c++) {
            score[c] = li.gate_sum[c] / amax;
        }

        if (!gate_only) {
            // L2 norm of each down-projection input row, normalized to [0, 1]
            const ggml_tensor * down = model.layers[il].ffn_down;
            const auto * dt = ggml_get_type_traits(down->type);
            const size_t row_bytes = ggml_row_size(down->type, li.n_ff);
            const char * data = (const char *) down->data;

            const int nth = (int) std::max(1u, std::min<unsigned>(16, std::thread::hardware_concurrency()));
            std::vector<std::vector<double>> partial(nth, std::vector<double>(li.n_ff, 0.0));
            dp_parallel_rows(down->ne[1], [&](int64_t r0, int64_t r1, int ith, int) {
                std::vector<float> fbuf(li.n_ff);
                auto & acc = partial[ith];
                for (int64_t r = r0; r < r1; r++) {
                    dt->to_float(data + r * row_bytes, fbuf.data(), li.n_ff);
                    for (int c = 0; c < li.n_ff; c++) {
                        acc[c] += (double) fbuf[c] * fbuf[c];
                    }
                }
            });

            std::vector<double> norm(li.n_ff, 0.0);
            for (const auto & acc : partial) {
                for (int c = 0; c < li.n_ff; c++) {
                    norm[c] += acc[c];
                }
            }
            double dmax = 0.0;
            for (int c = 0; c < li.n_ff; c++) {
                norm[c] = sqrt(norm[c]);
                dmax = std::max(dmax, norm[c]);
            }
            if (dmax <= 0.0) {
                LLAMA_LOG_WARN("lossy: layer %d has zero ffn_down weights - left at full size\n", il);
                li.n_ff = 0;
                continue;
            }
            for (int c = 0; c < li.n_ff; c++) {
                score[c] *= norm[c] / dmax;
            }
        }

        // keep the top `keep` channels by score, indices sorted ascending
        std::vector<uint32_t> order(li.n_ff);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + li.keep, order.end(),
                          [&score](uint32_t a, uint32_t b) { return score[a] > score[b]; });
        li.idx.assign(order.begin(), order.begin() + li.keep);
        std::sort(li.idx.begin(), li.idx.end());

        if (debug) {
            double smin = score[li.idx.front()], smax = score[li.idx.back()];
            LLAMA_LOG_WARN("lossy debug: layer %d n_obs=%lld kept score range [%.4f, %.4f], first kept: %u %u %u %u %u\n",
                           il, (long long) li.n_obs, smin, smax,
                           li.idx[0], li.idx[1], li.idx[2], li.idx[3], li.idx[4]);
        }
        n_ready++;
    }

    return n_ready > 0;
}

bool llama_dense_prune::apply(llama_model & model) {
    if (tracker) {
        if (!finalize(model)) {
            LLAMA_LOG_WARN("lossy: calibration produced no usable keep-lists - running the full model\n");
            llama_dense_prune_set_active(nullptr);
            tracker = false;
            return false;
        }
        save_dopt(); // not fatal when it fails
    }

    // a layer is pruned only when it has a complete keep-list
    auto prunable = [](const layer_info & li) {
        return li.n_ff > 0 && (int) li.idx.size() == li.keep;
    };

    int n_pruned = 0;
    size_t n_new_tensors = 0;
    for (const auto & li : layers) {
        if (prunable(li)) {
            n_pruned++;
            n_new_tensors += 3;
        }
    }
    if (n_pruned == 0) {
        return false;
    }
    for (int il = 0; il < (int) layers.size(); il++) {
        if (!prunable(layers[il])) {
            continue;
        }
        const llama_layer & l = model.layers[il];
        n_new_tensors += (l.ffn_gate_b != nullptr) + (l.ffn_up_b != nullptr) + (l.ffn_act != nullptr);
    }

    // two-phase: build and fill every pruned tensor first, swap the model
    // pointers only once everything succeeded (a failure leaves the model
    // completely untouched)
    ggml_init_params iparams = {
        /*.mem_size   =*/ (n_new_tensors + 16) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    prune_ctx.reset(ggml_init(iparams));
    if (prune_ctx == nullptr) {
        LLAMA_LOG_WARN("lossy: failed to allocate a tensor context - running the full model\n");
        return false;
    }

    struct prune_swap {
        ggml_tensor ** slot; // model layer member to retarget
        ggml_tensor *  old_t;
        ggml_tensor *  new_t;
        const uint32_t * idx = nullptr; // keep indices (nullptr: keep as-is)
        int n_idx = 0;
    };
    std::vector<prune_swap> swaps;
    std::vector<prune_swap> down_swaps; // dequant/gather/requant, parallelized below

    for (int il = 0; il < (int) layers.size(); il++) {
        const auto & li = layers[il];
        if (!prunable(li)) {
            continue;
        }
        llama_layer & l = model.layers[il];

        const int64_t n_embd = l.ffn_gate->ne[0];

        auto gather_2d = [&](ggml_tensor *& slot) {
            // [n_embd, n_ff] -> [n_embd, keep]: a channel is a contiguous
            // range of quantization blocks along ne[0]
            ggml_tensor * t = ggml_new_tensor_2d(prune_ctx.get(), slot->type, n_embd, li.keep);
            ggml_set_name(t, ggml_get_name(slot));
            swaps.push_back({&slot, slot, t, li.idx.data(), li.keep});
            return t;
        };
        auto gather_1d = [&](ggml_tensor *& slot) {
            ggml_tensor * t = ggml_new_tensor_1d(prune_ctx.get(), slot->type, li.keep);
            ggml_set_name(t, ggml_get_name(slot));
            swaps.push_back({&slot, slot, t, li.idx.data(), li.keep});
            return t;
        };

        gather_2d(l.ffn_gate);
        gather_2d(l.ffn_up);

        // [n_ff, n_embd] -> [keep, n_embd]: kept channels sit inside the
        // quantization blocks of every row - dequantize, gather, requantize.
        // IQ types have no requantizer, those fall back to q4_K
        const auto * dt = ggml_get_type_traits(l.ffn_down->type);
        const ggml_type down_type = dt->from_float_ref != nullptr ? l.ffn_down->type : GGML_TYPE_Q4_K;
        ggml_tensor * down_new = ggml_new_tensor_2d(prune_ctx.get(), down_type, li.keep, n_embd);
        ggml_set_name(down_new, ggml_get_name(l.ffn_down));
        down_swaps.push_back({&l.ffn_down, l.ffn_down, down_new, li.idx.data(), li.keep});

        if (l.ffn_gate_b) {
            gather_1d(l.ffn_gate_b);
        }
        if (l.ffn_up_b) {
            gather_1d(l.ffn_up_b);
        }
        if (l.ffn_act) {
            gather_1d(l.ffn_act);
        }
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        LLAMA_LOG_WARN("lossy: no CPU backend found - running the full model\n");
        prune_ctx.reset();
        return false;
    }
    prune_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(prune_ctx.get(), ggml_backend_dev_buffer_type(cpu_dev)));
    if (prune_buf == nullptr) {
        LLAMA_LOG_WARN("lossy: failed to allocate the pruned weight buffer - running the full model\n");
        prune_ctx.reset();
        return false;
    }
    ggml_backend_buffer_set_usage(prune_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    for (const auto & s : swaps) {
        if (ggml_n_dims(s.old_t) == 2) {
            // contiguous per-channel block ranges
            const size_t bpc_old = ggml_row_size(s.old_t->type, s.old_t->ne[0]);
            const size_t bpc_new = ggml_row_size(s.new_t->type, s.new_t->ne[0]);
            GGML_ASSERT(bpc_old == bpc_new);
            for (int i = 0; i < s.n_idx; i++) {
                memcpy((char *) s.new_t->data + (size_t) i * bpc_new,
                       (const char *) s.old_t->data + (size_t) s.idx[i] * bpc_old, bpc_old);
            }
        } else if (s.old_t->type == GGML_TYPE_F32) {
            float * dst = (float *) s.new_t->data;
            const float * src = (const float *) s.old_t->data;
            for (int i = 0; i < s.n_idx; i++) {
                dst[i] = src[s.idx[i]];
            }
        } else { // GGML_TYPE_F16
            uint16_t * dst = (uint16_t *) s.new_t->data;
            const uint16_t * src = (const uint16_t *) s.old_t->data;
            for (int i = 0; i < s.n_idx; i++) {
                dst[i] = src[s.idx[i]];
            }
        }
    }

    for (const auto & s : down_swaps) {
        const auto * st = ggml_get_type_traits(s.old_t->type);
        const auto * nt = ggml_get_type_traits(s.new_t->type);
        const size_t row_old = ggml_row_size(s.old_t->type, s.old_t->ne[0]);
        const size_t row_new = ggml_row_size(s.new_t->type, s.new_t->ne[0]);
        const int64_t n_rows = s.old_t->ne[1];
        const int64_t n_ff   = s.old_t->ne[0];
        dp_parallel_rows(n_rows, [&](int64_t r0, int64_t r1, int, int) {
            std::vector<float> fbuf(n_ff);
            std::vector<float> rbuf(s.n_idx);
            for (int64_t r = r0; r < r1; r++) {
                st->to_float((const char *) s.old_t->data + r * row_old, fbuf.data(), n_ff);
                for (int i = 0; i < s.n_idx; i++) {
                    rbuf[i] = fbuf[s.idx[i]];
                }
                nt->from_float_ref(rbuf.data(), (char *) s.new_t->data + r * row_new, s.n_idx);
            }
        });
    }

    // commit: retarget the model layer members and the name lookup table
    for (const auto * list : { &swaps, &down_swaps }) {
        for (const auto & s : *list) {
            *s.slot = s.new_t;
            for (auto & it : model.tensors_by_name) {
                if (it.second == s.old_t) {
                    it.second = s.new_t;
                }
            }
        }
    }

    int64_t n_ff_total = 0;
    int64_t keep_total = 0;
    for (int il = 0; il < (int) layers.size(); il++) {
        const auto & li = layers[il];
        if (!prunable(li)) {
            continue;
        }
        LLAMA_LOG_WARN("lossy: layer %2d: pruned FFN %5d -> %5d channels (%.1f%% kept)\n",
                       il, li.n_ff, li.keep, 100.0 * li.keep / li.n_ff);
        n_ff_total += li.n_ff;
        keep_total += li.keep;
    }
    LLAMA_LOG_WARN("lossy: dense FFN pruning active - %lld -> %lld channels (%.1f%% kept) across %d layers - output quality is reduced\n",
                   (long long) n_ff_total, (long long) keep_total, 100.0 * keep_total / n_ff_total, n_pruned);

    llama_dense_prune_set_active(nullptr);
    tracker = false;
    return true;
}

static const llama_dense_prune * g_dense_prune_active = nullptr;

void llama_dense_prune_set_active(const llama_dense_prune * p) {
    g_dense_prune_active = p;
}

const llama_dense_prune * llama_dense_prune_get_active() {
    return g_dense_prune_active;
}
