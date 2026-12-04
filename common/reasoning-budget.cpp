#include "reasoning-budget.h"
#include "common.h"
#include "unicode.h"

#include "log.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct token_matcher {
    std::vector<llama_token> tokens;
    size_t pos = 0;

    bool advance(llama_token token) {
        if (tokens.empty()) {
            return false;
        }

        if (token == tokens[pos]) {
            pos++;
            if (pos >= tokens.size()) {
                pos = 0;
                return true;
            }
        } else {
            pos = 0;
            if (token == tokens[0]) {
                pos = 1;
            }
        }
        return false;
    }

    void reset() { pos = 0; }
};

struct common_reasoning_budget_ctx {
    const llama_vocab * vocab;

    token_matcher start_matcher;
    token_matcher end_matcher;
    std::vector<llama_token> forced_tokens;

    int32_t budget;           // maximum tokens in reasoning block
    int32_t remaining;        // tokens remaining in budget

    common_reasoning_budget_state state;

    // for forcing
    size_t force_pos;         // next position in forced_tokens to force

    // 0o: reasoning loop guard (--reasoning-loop-prevention). While counting, every reasoning token adds the
    // hash of the last `ngram` tokens to a sliding window of `window` tokens; when one hash occurs `repeats`
    // times in the window the model is looping. The first time a nudge is forced into the reasoning and
    // reasoning continues; the next time the reasoning is closed with break_tokens (message + end tag).
    bool loop_guard = false;
    int32_t loop_ngram   = 20;
    int32_t loop_window  = 2048;
    int32_t loop_repeats = 16;
    std::vector<llama_token> loop_nudge_tokens;
    std::vector<llama_token> loop_break_tokens;
    std::vector<llama_token> loop_tokens;          // reasoning tokens since the last reset
    std::vector<uint64_t> loop_hashes;             // ring buffer of n-gram hashes (size loop_window)
    std::unordered_map<uint64_t, int32_t> loop_counts;
    int32_t loop_detections = 0;
    int forcing = 0; // sequence being forced: 0 = forced_tokens, 1 = loop nudge, 2 = loop break
};

static void loop_guard_reset(common_reasoning_budget_ctx * ctx) {
    ctx->loop_tokens.clear();
    ctx->loop_counts.clear();
    std::fill(ctx->loop_hashes.begin(), ctx->loop_hashes.end(), 0);
}

// returns true when the newest n-gram completes a loop
static bool loop_guard_push(common_reasoning_budget_ctx * ctx, llama_token token) {
    ctx->loop_tokens.push_back(token);
    const int64_t n = (int64_t) ctx->loop_tokens.size();
    if (n < ctx->loop_ngram) {
        return false;
    }
    uint64_t h = 1469598103934665603ull;
    for (int64_t i = n - ctx->loop_ngram; i < n; i++) {
        h = (h ^ (uint64_t) (uint32_t) ctx->loop_tokens[i]) * 1099511628211ull;
    }
    h |= 1; // 0 marks an empty ring slot
    const int64_t idx = n - ctx->loop_ngram;  // index of this n-gram
    uint64_t & slot = ctx->loop_hashes[idx % ctx->loop_window];
    if (slot != 0) {
        auto it = ctx->loop_counts.find(slot);
        if (it != ctx->loop_counts.end() && --it->second == 0) {
            ctx->loop_counts.erase(it);
        }
    }
    slot = h;
    return ++ctx->loop_counts[h] >= ctx->loop_repeats;
}

static void force_sequence(common_reasoning_budget_ctx * ctx, int seq) {
    ctx->state = REASONING_BUDGET_FORCING;
    ctx->force_pos = 0;
    ctx->forcing = seq;
    ctx->end_matcher.reset();
}

static const std::vector<llama_token> & forcing_tokens(const common_reasoning_budget_ctx * ctx) {
    return ctx->forcing == 1 ? ctx->loop_nudge_tokens : ctx->forcing == 2 ? ctx->loop_break_tokens : ctx->forced_tokens;
}

static const char * common_reasoning_budget_name(const struct llama_sampler * /*smpl*/) {
    return "reasoning-budget";
}

static void common_reasoning_budget_accept(struct llama_sampler * smpl, llama_token token) {
    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;

    switch (ctx->state) {
        case REASONING_BUDGET_IDLE:
        {
            if (ctx->start_matcher.advance(token)) {
                ctx->state = REASONING_BUDGET_COUNTING;
                ctx->remaining = ctx->budget;
                COM_TRC("activated, budget=%d tokens\n", ctx->budget);

                if (ctx->remaining <= 0) {
                    ctx->state = REASONING_BUDGET_FORCING;
                    ctx->force_pos = 0;
                    COM_TRC("%s", "budget=0, forcing immediately\n");
                }
            }
            break;
        }
        case REASONING_BUDGET_COUNTING:
        case REASONING_BUDGET_WAITING_UTF8:
        {
            if (ctx->end_matcher.advance(token)) {
                ctx->state = REASONING_BUDGET_DONE;
                COM_TRC("%s", "deactivated (natural end)\n");
                break;
            }

            bool utf8_complete = true;
            if (ctx->vocab != nullptr) {
                const std::string piece = common_token_to_piece(ctx->vocab, token, false);
                utf8_complete = common_utf8_is_complete(piece);
            }

            if (ctx->state == REASONING_BUDGET_WAITING_UTF8) {
                if (utf8_complete) {
                    force_sequence(ctx, 0);
                    COM_TRC("%s", "UTF-8 complete, now forcing end sequence\n");
                }
            } else if (ctx->state == REASONING_BUDGET_COUNTING) {
                ctx->remaining--;
                if (ctx->remaining <= 0) {
                    if (utf8_complete) {
                        force_sequence(ctx, 0);
                        COM_TRC("%s", "budget exhausted, forcing end sequence\n");
                    } else {
                        ctx->state = REASONING_BUDGET_WAITING_UTF8;
                        ctx->end_matcher.reset();
                        COM_TRC("%s", "budget exhausted, waiting for UTF-8 completion\n");
                    }
                } else if (ctx->loop_guard && loop_guard_push(ctx, token) && utf8_complete) {
                    // 0o: a loop: nudge once, then end the reasoning
                    ctx->loop_detections++;
                    const bool nudge = ctx->loop_detections == 1 && !ctx->loop_nudge_tokens.empty();
                    LOG_WRN("reasoning loop detected (a %d-token sequence repeated %d times within %d tokens), %s\n",
                            ctx->loop_ngram, ctx->loop_repeats, ctx->loop_window,
                            nudge ? "injecting a nudge" : "ending the reasoning");
                    force_sequence(ctx, nudge ? 1 : 2);
                    loop_guard_reset(ctx);
                }
            }
            break;
        }
        case REASONING_BUDGET_FORCING:
            ctx->force_pos++;
            if (ctx->force_pos >= forcing_tokens(ctx).size()) {
                if (ctx->forcing == 1) {
                    // 0o: the nudge is part of the reasoning; keep reasoning (and watching)
                    ctx->state = REASONING_BUDGET_COUNTING;
                    ctx->forcing = 0;
                    ctx->end_matcher.reset();
                    COM_TRC("%s", "loop nudge complete, reasoning continues\n");
                } else {
                    ctx->state = REASONING_BUDGET_DONE;
                    COM_TRC("%s", "forced sequence complete, done\n");
                }
            }
            break;
        case REASONING_BUDGET_DONE:
            // Re-arm on a new start tag: some models emit multiple <think> blocks
            // per response, and each should get a fresh budget window.
            if (ctx->start_matcher.advance(token)) {
                ctx->state = REASONING_BUDGET_COUNTING;
                ctx->remaining = ctx->budget;
                ctx->end_matcher.reset();
                COM_TRC("re-activated on new start tag, budget=%d tokens\n", ctx->budget);

                if (ctx->remaining <= 0) {
                    ctx->state = REASONING_BUDGET_FORCING;
                    ctx->force_pos = 0;
                    COM_TRC("%s", "budget=0, forcing immediately\n");
                }
            }
            break;
    }
}

static void common_reasoning_budget_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;

    if (ctx->state != REASONING_BUDGET_FORCING) {
        // passthrough — don't modify logits
        return;
    }

    const auto & seq = forcing_tokens(ctx);
    if (ctx->force_pos >= seq.size()) {
        return;
    }

    const llama_token forced = seq[ctx->force_pos];

    // set all logits to -inf except the forced token
    for (size_t i = 0; i < cur_p->size; i++) {
        if (cur_p->data[i].id != forced) {
            cur_p->data[i].logit = -INFINITY;
        }
    }
}

static void common_reasoning_budget_reset(struct llama_sampler * smpl) {
    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;
    ctx->state = REASONING_BUDGET_IDLE;
    ctx->remaining = ctx->budget;
    ctx->start_matcher.reset();
    ctx->end_matcher.reset();
    ctx->force_pos = 0;
    ctx->forcing = 0;
    ctx->loop_detections = 0;
    loop_guard_reset(ctx);
}

static struct llama_sampler * common_reasoning_budget_init_state(
        const struct llama_vocab * vocab, const std::vector<llama_token> & start_tokens,
        const std::vector<llama_token> & end_tokens, const std::vector<llama_token> & forced_tokens,
        int32_t budget, common_reasoning_budget_state initial_state);

static struct llama_sampler * common_reasoning_budget_clone(const struct llama_sampler * smpl);

static void common_reasoning_budget_free(struct llama_sampler * smpl) {
    delete (common_reasoning_budget_ctx *) smpl->ctx;
}

static struct llama_sampler_i common_reasoning_budget_i = {
    /* .name              = */ common_reasoning_budget_name,
    /* .accept            = */ common_reasoning_budget_accept,
    /* .apply             = */ common_reasoning_budget_apply,
    /* .reset             = */ common_reasoning_budget_reset,
    /* .clone             = */ common_reasoning_budget_clone,
    /* .free              = */ common_reasoning_budget_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static struct llama_sampler * common_reasoning_budget_clone(const struct llama_sampler * smpl) {
    const auto * ctx = (const common_reasoning_budget_ctx *) smpl->ctx;

    return llama_sampler_init(
        /* .iface = */ &common_reasoning_budget_i,
        /* .ctx   = */ new common_reasoning_budget_ctx(*ctx)
    );
}

static struct llama_sampler * common_reasoning_budget_init_state(
        const struct llama_vocab             * vocab,
        const std::vector<llama_token>       & start_tokens,
        const std::vector<llama_token>       & end_tokens,
        const std::vector<llama_token>       & forced_tokens,
        int32_t                                budget,
        common_reasoning_budget_state          initial_state) {
    // promote COUNTING with budget <= 0 to FORCING
    if (initial_state == REASONING_BUDGET_COUNTING && budget <= 0) {
        initial_state = REASONING_BUDGET_FORCING;
    }

    return llama_sampler_init(
        /* .iface = */ &common_reasoning_budget_i,
        /* .ctx   = */ new common_reasoning_budget_ctx {
            /* .vocab         = */ vocab,
            /* .start_matcher = */ { start_tokens, 0 },
            /* .end_matcher   = */ { end_tokens, 0 },
            /* .forced_tokens = */ forced_tokens,
            /* .budget        = */ budget,
            /* .remaining     = */ budget,
            /* .state         = */ initial_state,
            /* .force_pos     = */ 0,
            /* .loop_guard    = */ false,
            /* .loop_ngram    = */ 20,
            /* .loop_window   = */ 2048,
            /* .loop_repeats  = */ 16,
            /* .loop_nudge_tokens = */ {},
            /* .loop_break_tokens = */ {},
            /* .loop_tokens   = */ {},
            /* .loop_hashes   = */ {},
            /* .loop_counts   = */ {},
            /* .loop_detections = */ 0,
            /* .forcing       = */ 0,
        }
    );
}

struct llama_sampler * common_reasoning_budget_init(
        const struct llama_vocab       * vocab,
        const std::vector<llama_token> & start_tokens,
        const std::vector<llama_token> & end_tokens,
        const std::vector<llama_token> & forced_tokens,
        int32_t                          budget,
        common_reasoning_budget_state    initial_state) {
    return common_reasoning_budget_init_state(vocab, start_tokens, end_tokens, forced_tokens, budget, initial_state);
}

common_reasoning_budget_state common_reasoning_budget_get_state(const struct llama_sampler * smpl) {
    if (!smpl) {
        return REASONING_BUDGET_IDLE;
    }
    return ((const common_reasoning_budget_ctx *)smpl->ctx)->state;
}

bool common_reasoning_budget_force(struct llama_sampler * smpl) {
    if (!smpl) {
        return false;
    }

    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;

    // only a sampler that is actively counting down the budget may be forced;
    // any other state (idle, already forcing/waiting, or done) is left untouched
    if (ctx->state != REASONING_BUDGET_COUNTING) {
        return false;
    }

    ctx->state = REASONING_BUDGET_FORCING;
    ctx->force_pos = 0;
    ctx->end_matcher.reset();
    COM_TRC("%s", "forced into forcing state (manual transition)\n");

    return true;
}

void common_reasoning_budget_set_loop_guard(
        struct llama_sampler           * smpl,
        const std::vector<llama_token> & nudge_tokens,
        const std::vector<llama_token> & break_tokens,
        int32_t                          ngram,
        int32_t                          window,
        int32_t                          repeats) {
    if (!smpl || ngram <= 0 || window <= 0 || repeats <= 1) {
        return;
    }
    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;
    ctx->loop_guard        = true;
    ctx->loop_ngram        = ngram;
    ctx->loop_window       = window;
    ctx->loop_repeats      = repeats;
    ctx->loop_nudge_tokens = nudge_tokens;
    ctx->loop_break_tokens = break_tokens;
    ctx->loop_hashes.assign(window, 0);
    ctx->loop_detections   = 0;
    loop_guard_reset(ctx);
}
