#pragma once

// 0o: RAM-tiered expert cache ("hot arena").
//
// colibri's two-tier idea, fully within RAM: the model is loaded normally,
// but routed-expert weights live in two stores - the mmap'd GGUF (cold) and
// a compact, mlocked, contiguous arena (hot). the MoE matmul resolves each
// expert per call: hot experts are read from the arena (no page faults, no
// eviction, few TLB entries, prefetch-friendly layout), cold experts from
// the mmap. experts that prove hot get promoted (copied) into the arena,
// evicting the coldest residents (LFRU with decay).
//
// everything here is ggml-level: mul_mat_id ops are the MoE path, so expert
// tensors register themselves and router ids drive the heat accounting.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// enable the arena with the given byte budget (0 = disabled, default)
void ggml_oo_tiered_enable(size_t budget_bytes);

bool ggml_oo_tiered_enabled(void);

// per-expert-weight-tensor state; created on first use.
// base = tensor data pointer, expert_bytes = stride between experts (nb02).
struct oo_tiered_tensor * oo_tiered_tensor_get(const void * base, int n_experts, size_t expert_bytes);

// record that an expert is about to be used (grouping phase, single-threaded)
void oo_tiered_note_use(struct oo_tiered_tensor * t, int expert_idx);

// queue promotions for experts that earned it - copies happen on a
// background worker, off the compute critical path (grouping phase,
// single-threaded)
void oo_tiered_promote_pass(struct oo_tiered_tensor * t);

// pointer to use for compute: arena slot if hot, original mmap slice if cold
const void * oo_tiered_resolve(const struct oo_tiered_tensor * t, int expert_idx);

// stats for logs
size_t ggml_oo_tiered_hot_bytes(void);
size_t ggml_oo_tiered_promotions(void);

#ifdef __cplusplus
}
#endif
