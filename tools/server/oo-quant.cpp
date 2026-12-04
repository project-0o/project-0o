#include "oo-quant.h"

#include "gguf.h"
#include "llama.h"
#include "log.h"

#include <cstring>
#include <filesystem>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <vector>

// 0o: --0o-quant FILE.gguf writes two requantized copies in the current directory:
//
//   <name>-0o.gguf      careful: tensors of 8 bits or more keep that quality (Q8_0 stays Q8_0, F16/BF16/F32
//                       weights become Q8_0), 5-6 bit tensors (Q5_*, Q6_K) become Q4_K, and 4-bit and smaller
//                       tensors are copied unchanged. Qwen3.8-27B UD-Q4_K_M: decode +9%, perplexity
//                       unchanged (IQ4_XS for the 5-6 bit tensors measured faster but +1.5% perplexity).
//   <name>-0o-max.gguf  fastest: every large weight matrix becomes IQ4_XS, the 4-bit type with the fastest
//                       decode kernels on the DGX Spark and P100 (CUDA and Vulkan), whatever it was before.
//                       Tensors under OO_MAX_SMALL elements and the token embeddings (a row lookup, not a
//                       matmul) follow the careful rules: they cost almost nothing to read and are sensitive.
//
// Tensors that llama_model_quantize never quantizes (norms, routers, convolutions, loop controllers, ...)
// are copied as they are in both files. Rows that are not a multiple of 256 weights use IQ4_NL instead.

namespace {

enum class oo_mode { careful, max };

// 4-bit type for 5-6 bit tensors in the careful file, and its fallback for rows that are not a multiple of 256
constexpr ggml_type OO_CAREFUL_4BIT    = GGML_TYPE_Q4_K;
constexpr ggml_type OO_CAREFUL_4BIT_32 = GGML_TYPE_IQ4_NL;

// type of every large matrix in the max file, and its fallback for rows that are not a multiple of 256
constexpr ggml_type OO_MAX_4BIT    = GGML_TYPE_IQ4_XS;
constexpr ggml_type OO_MAX_4BIT_32 = GGML_TYPE_IQ4_NL;

// tensors with fewer elements than this follow the careful rules in the max file (e.g. Qwen3.5 ssm_alpha/
// ssm_beta 5120 x 48): together they are a fraction of a percent of the bytes read per token.
constexpr int64_t OO_MAX_SMALL = 1 << 20;

bool is_float(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_F64;
}

bool is_8bit(ggml_type t) {
    return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q8_1 || t == GGML_TYPE_Q8_K;
}

// more than 4 and less than 8 bits per weight
bool is_5to6bit(ggml_type t) {
    return t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

ggml_type pick(ggml_type t256, ggml_type t32, ggml_type keep, int64_t ncols) {
    if (ncols % ggml_blck_size(t256) == 0) {
        return t256;
    }
    if (ncols % ggml_blck_size(t32) == 0) {
        return t32;
    }
    return keep;
}

ggml_type careful_type(ggml_type src, int64_t ncols) {
    if (is_float(src)) {
        return pick(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, src, ncols);
    }
    if (is_5to6bit(src)) {
        return pick(OO_CAREFUL_4BIT, OO_CAREFUL_4BIT_32, src, ncols);
    }
    return src; // 8-bit, 4-bit and smaller, and anything unusual are copied
}

ggml_type max_type(ggml_type src, int64_t ncols) {
    return pick(OO_MAX_4BIT, OO_MAX_4BIT_32, careful_type(src, ncols), ncols);
}

std::string regex_escape(const std::string & s) {
    std::string out;
    for (char c : s) {
        if (std::strchr(".^$|()[]{}*+?\\", c)) {
            out += '\\';
        }
        out += c;
    }
    return out;
}

struct oo_tensor {
    std::string name;
    ggml_type   type;
    int64_t     ncols;
    int64_t     nelements;
    int         n_dims;
};

struct oo_plan {
    std::vector<std::string>                 patterns; // storage for the override pattern strings
    std::vector<llama_model_tensor_override> overrides;
    std::map<ggml_type, double>              bytes;    // planned bytes per output type (2-D+ tensors)
    int                                      n_changed = 0;
};

// one override pattern per (tensor kind, target type): ^blk\.(0|3|7)\.ffn_down\.weight$
oo_plan make_plan(const std::vector<oo_tensor> & tensors, oo_mode mode, bool tied_output) {
    static const std::regex blk(R"(^blk\.(\d+)\.(.*)$)");

    std::map<std::pair<std::string, ggml_type>, std::vector<std::string>> groups; // (kind, type) -> layers
    std::set<std::pair<std::string, ggml_type>>                           plain;  // non-layer names

    oo_plan plan;
    for (const auto & t : tensors) {
        if (t.n_dims < 2 || t.name.find(".loop_") != std::string::npos) {
            continue; // never quantized (loop controllers stay as converted unless named explicitly)
        }
        const bool embd_lookup = t.name == "token_embd.weight" && !tied_output;
        const bool careful     = mode == oo_mode::careful || embd_lookup || t.nelements < OO_MAX_SMALL;
        const ggml_type dst    = careful ? careful_type(t.type, t.ncols) : max_type(t.type, t.ncols);

        plan.bytes[dst] += (double) t.nelements * ggml_type_size(dst) / ggml_blck_size(dst);
        plan.n_changed  += dst != t.type;

        std::smatch m;
        if (std::regex_match(t.name, m, blk)) {
            groups[{ m[2].str(), dst }].push_back(m[1].str());
        } else {
            plain.insert({ t.name, dst });
        }
    }

    std::vector<std::pair<std::string, ggml_type>> pats;
    for (const auto & [key, layers] : groups) {
        std::string alt;
        for (const auto & l : layers) {
            alt += (alt.empty() ? "" : "|") + l;
        }
        pats.push_back({ "^blk\\.(" + alt + ")\\." + regex_escape(key.first) + "$", key.second });
    }
    for (const auto & [name, type] : plain) {
        pats.push_back({ "^" + regex_escape(name) + "$", type });
    }

    plan.patterns.reserve(pats.size());
    for (const auto & p : pats) {
        plan.patterns.push_back(p.first);
    }
    for (size_t i = 0; i < pats.size(); ++i) {
        plan.overrides.push_back({ plan.patterns[i].c_str(), pats[i].second });
    }
    plan.overrides.push_back({ nullptr, GGML_TYPE_COUNT });
    return plan;
}

llama_ftype ftype_for(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0:   return LLAMA_FTYPE_MOSTLY_Q8_0;
        case GGML_TYPE_Q4_0:   return LLAMA_FTYPE_MOSTLY_Q4_0;
        case GGML_TYPE_Q4_1:   return LLAMA_FTYPE_MOSTLY_Q4_1;
        case GGML_TYPE_IQ4_XS: return LLAMA_FTYPE_MOSTLY_IQ4_XS;
        case GGML_TYPE_IQ4_NL: return LLAMA_FTYPE_MOSTLY_IQ4_NL;
        case GGML_TYPE_Q5_K:   return LLAMA_FTYPE_MOSTLY_Q5_K_M;
        case GGML_TYPE_Q6_K:   return LLAMA_FTYPE_MOSTLY_Q6_K;
        default:               return LLAMA_FTYPE_MOSTLY_Q4_K_M;
    }
}

int run_one(const std::string & input, const std::filesystem::path & out, const std::vector<oo_tensor> & tensors,
            oo_mode mode, bool tied_output, int n_threads) {
    namespace fs = std::filesystem;
    const char * label = mode == oo_mode::careful ? "careful" : "max";

    oo_plan plan = make_plan(tensors, mode, tied_output);

    // the file type in the metadata names the type that holds most of the bytes
    ggml_type main_type = GGML_TYPE_Q8_0;
    double    main_bytes = -1.0;
    double    total      = 0.0;
    for (const auto & [t, b] : plan.bytes) {
        total += b;
        if (b > main_bytes) {
            main_type  = t;
            main_bytes = b;
        }
    }

    llama_model_quantize_params params = llama_model_quantize_default_params();
    params.ftype            = ftype_for(main_type);
    params.allow_requantize = true; // the whole point: GGUF in, GGUF out
    params.pure             = true; // every quantizable tensor is named by an override
    params.nthread          = n_threads > 0 ? n_threads : (int) std::thread::hardware_concurrency();
    params.tt_overrides     = plan.overrides.data();

    LOG_INF("--0o-quant: %s -> %s (%s, %d tensors change type, ~%.2f GB of weights, mostly %s)\n",
            input.c_str(), out.string().c_str(), label, plan.n_changed, total / 1e9, ggml_type_name(main_type));

    const uint32_t rc = llama_model_quantize(input.c_str(), out.string().c_str(), &params);
    if (rc != 0) {
        LOG_ERR("--0o-quant: %s quantization failed\n", label);
        std::error_code ec;
        fs::remove(out, ec);
        return 1;
    }
    LOG_INF("--0o-quant: wrote %s (%.2f GB)\n", out.string().c_str(), fs::file_size(out) / 1e9);
    return 0;
}

} // namespace

int server_run_oo_quant(const std::string & input, int n_threads) {
    namespace fs = std::filesystem;

    if (!fs::is_regular_file(input)) {
        LOG_ERR("--0o-quant: '%s' is not a GGUF file\n", input.c_str());
        return 1;
    }

    // Qwen3.8-27B-UD-Q4_K_M.gguf -> Qwen3.8-27B-UD-Q4_K_M-0o.gguf and Qwen3.8-27B-UD-Q4_K_M-0o-max.gguf
    std::string stem = fs::path(input).stem().string();
    static const std::regex shard(R"(-\d{5}-of-\d{5}$)");
    stem = std::regex_replace(stem, shard, "");
    const fs::path out_careful = fs::current_path() / (stem + "-0o.gguf");
    const fs::path out_max     = fs::current_path() / (stem + "-0o-max.gguf");
    for (const auto & out : { out_careful, out_max }) {
        if (fs::exists(out)) {
            LOG_ERR("--0o-quant: '%s' already exists; remove it first\n", out.string().c_str());
            return 1;
        }
    }

    gguf_init_params gparams = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    ggml_context *   meta    = nullptr;
    gparams.ctx              = &meta;
    gguf_context *   gctx    = gguf_init_from_file(input.c_str(), gparams);
    if (gctx == nullptr) {
        LOG_ERR("--0o-quant: failed to read '%s'\n", input.c_str());
        return 1;
    }
    std::vector<oo_tensor> tensors;
    bool has_output = false;
    for (int64_t i = 0; i < gguf_get_n_tensors(gctx); ++i) {
        const char *        name = gguf_get_tensor_name(gctx, i);
        const ggml_tensor * t    = ggml_get_tensor(meta, name);
        tensors.push_back({ name, t->type, t->ne[0], ggml_nelements(t), ggml_n_dims(t) });
        has_output |= std::strcmp(name, "output.weight") == 0;
    }
    gguf_free(gctx);
    ggml_free(meta);

    // without output.weight the token embeddings are also the output matmul
    const bool tied_output = !has_output;

    llama_backend_init();
    int rc = run_one(input, out_careful, tensors, oo_mode::careful, tied_output, n_threads);
    if (rc == 0) {
        rc = run_one(input, out_max, tensors, oo_mode::max, tied_output, n_threads);
    }
    llama_backend_free();
    return rc;
}
