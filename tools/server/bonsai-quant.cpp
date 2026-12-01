#include "bonsai-quant.h"

#include "gguf.h"
#include "llama.h"
#include "log.h"

#include <filesystem>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <vector>

// 0o: --bonsai-quant FILE.gguf writes <name>-PTQ1_0.gguf in the current directory.
//
// Ternary-trained checkpoints (PrismML Bonsai) are converted exactly: their Q2_0
// release stores only the codes {-1, 0, 1} with one scale shared by both 64-weight
// halves of every 128-weight group, which is the PTQ1_0 group, and PTQ1_0 rescales
// each group by its largest magnitude. The prism.hadamard metadata is copied with
// the other keys. Tensors that are F32 in the source (norms, ssm_alpha/beta, conv)
// stay F32, and the token embeddings and output head are PTQ1_0, matching the
// publisher's PTQ1_0 files. Models that were not trained ternary also convert, but
// rounding every weight to {-1, 0, 1} loses most of their quality.
int server_run_bonsai_quant(const std::string & input, int n_threads) {
    namespace fs = std::filesystem;

    if (!fs::is_regular_file(input)) {
        LOG_ERR("--bonsai-quant: '%s' is not a GGUF file\n", input.c_str());
        return 1;
    }

    // Ternary-Bonsai-2.5-27B-Q2_0.gguf -> Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
    static const std::regex quant_tag(R"([-.](F32|F16|BF16|Q\d[A-Za-z0-9_]*|IQ\d[A-Za-z0-9_]*|TQ\d_\d|PTQ\d_\d|MXFP4|NVFP4)$)",
                                      std::regex::icase);
    const std::string stem = std::regex_replace(fs::path(input).stem().string(), quant_tag, "");
    const fs::path    out  = fs::current_path() / (stem + "-PTQ1_0.gguf");
    if (fs::exists(out)) {
        LOG_ERR("--bonsai-quant: '%s' already exists; remove it first\n", out.string().c_str());
        return 1;
    }

    gguf_init_params gparams = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context *   gctx    = gguf_init_from_file(input.c_str(), gparams);
    if (gctx == nullptr) {
        LOG_ERR("--bonsai-quant: failed to read '%s'\n", input.c_str());
        return 1;
    }
    const bool has_hadamard = gguf_find_key(gctx, "prism.hadamard.version") >= 0;

    // keep every F32 tensor F32: patterns are the tensor names without the blk.N. prefix
    static const std::regex blk_prefix(R"(^blk\.\d+\.)");
    std::set<std::string>   keep_f32;
    for (int64_t i = 0; i < gguf_get_n_tensors(gctx); ++i) {
        if (gguf_get_tensor_type(gctx, i) == GGML_TYPE_F32) {
            keep_f32.insert(std::regex_replace(gguf_get_tensor_name(gctx, i), blk_prefix, ""));
        }
    }
    gguf_free(gctx);

    std::string pattern;
    for (const auto & name : keep_f32) {
        pattern += (pattern.empty() ? "" : "|") + std::regex_replace(name, std::regex(R"(\.)"), R"(\.)");
    }
    pattern = "(^|\\.)(" + pattern + ")$";

    if (has_hadamard) {
        LOG_INF("--bonsai-quant: ternary checkpoint with prism.hadamard metadata, converting to PTQ1_0\n");
    } else {
        LOG_WRN("--bonsai-quant: '%s' has no prism.hadamard metadata, so it was most likely not trained as a\n"
                "ternary model. PTQ1_0 rounds every weight to {-1, 0, 1} and this model will lose most of its\n"
                "quality. Use a ternary-trained checkpoint (e.g. PrismML Bonsai) for usable results.\n", input.c_str());
    }

    std::vector<llama_model_tensor_override> overrides;
    if (!keep_f32.empty()) {
        overrides.push_back({ pattern.c_str(), GGML_TYPE_F32 });
    }
    overrides.push_back({ nullptr, GGML_TYPE_COUNT });

    llama_model_quantize_params params = llama_model_quantize_default_params();
    params.ftype                = LLAMA_FTYPE_MOSTLY_PTQ1_0;
    params.output_tensor_type   = GGML_TYPE_PTQ1_0;
    params.token_embedding_type = GGML_TYPE_PTQ1_0;
    params.allow_requantize     = true; // sources are usually Q2_0 or BF16
    params.nthread              = n_threads > 0 ? n_threads : (int) std::thread::hardware_concurrency();
    params.tt_overrides         = overrides.data();

    LOG_INF("--bonsai-quant: %s -> %s\n", input.c_str(), out.string().c_str());
    llama_backend_init();
    const uint32_t rc = llama_model_quantize(input.c_str(), out.string().c_str(), &params);
    llama_backend_free();
    if (rc != 0) {
        LOG_ERR("--bonsai-quant: quantization failed\n");
        std::error_code ec;
        fs::remove(out, ec);
        return 1;
    }
    LOG_INF("--bonsai-quant: wrote %s (%.2f GB)\n", out.string().c_str(), fs::file_size(out) / 1e9);
    return 0;
}
