#pragma once

// colibri-style expert streaming for MoE models (0o engine).
//
// Treats RAM and disk as one managed memory hierarchy for routed-expert
// weights: expert tensors stay in the mmap'd GGUF on disk, are faulted in
// on demand (page = expert granularity), and a userspace policy layer keeps
// resident expert bytes within an auto-sized RAM budget by evicting cold
// experts (MADV_DONTNEED on their page ranges). Placement only ever decides
// speed - the router's decisions and the weights' precision are unchanged.
//
// Heat is learned per expert by reading the router's top-k ids after each
// graph compute (they persist in the compute buffer - zero overhead). Cold
// experts are evicted; hot ones stay resident. Usage stats persist to the
// on-disk workspace, which is hard-capped at 80% of the *available* disk.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_tensor;
struct ggml_cgraph;
struct llama_model;

// returns true if the tensor name is a routed-expert weight
// (blk.N.ffn_(up|down|gate|gate_up)_(ch)exps[.weight])
bool llama_colibri_is_expert_tensor(const char * name);

class llama_colibri {
public:
    // create the engine for a model whose tensors are already loaded.
    // returns nullptr when colibri cannot / should not engage (not MoE,
    // platform unsupported, no streamable expert ranges) - callers treat
    // nullptr as "colibri disabled".
    static std::unique_ptr<llama_colibri> create(const llama_model & model);

    ~llama_colibri();

    llama_colibri(const llama_colibri &) = delete;
    llama_colibri & operator=(const llama_colibri &) = delete;

    // call after all tensors are registered: applies the madvise policy,
    // computes budgets, prints the placement plan.
    void ready();

    // called after each successful graph compute: reads the router ids of
    // every expert matmul from the (already computed) graph, updates the
    // per-expert heat map, and evicts cold experts when over budget.
    void observe_graph(ggml_cgraph * gf);

    void print_info() const;

private:
    llama_colibri() = default;

    void add_expert_tensor(const ggml_tensor * t);
    void add_dense_tensor(const ggml_tensor * t);

    struct expert_slice {
        uintptr_t base = 0;     // page-aligned (inward) start
        size_t    len  = 0;     // page-aligned (inward) length
        uint64_t  n_used = 0;   // routing hits (decayed at each eviction)
        uint64_t  last_used = 0;
    };

    struct region {
        std::string name;
        uintptr_t   base = 0;   // whole-tensor page range (madvise policy)
        size_t      len  = 0;
        std::vector<expert_slice> experts;
    };

    void observe_node(const ggml_tensor * node);
    void maybe_evict();
    void evict_slice(const expert_slice & s) const;

    static size_t current_rss();
    static size_t mem_available();
    static size_t page_size();

    // disk workspace (80%-of-available cap)
    void workspace_init();
    void workspace_save() const;

    std::vector<region> regions;
    std::unordered_map<const ggml_tensor *, size_t> tensor_to_region;
    size_t total_expert_bytes = 0;
    size_t n_slices = 0;

    // page-aligned [base, len) of resident (non-expert) weights
    std::vector<std::pair<uintptr_t, size_t>> dense_ranges;

    bool     live = false;
    uint64_t tick = 0;          // graphs observed
    uint64_t n_evict_events = 0;
    uint64_t n_evict_bytes  = 0;

    size_t baseline_rss   = 0;  // RSS with all experts cold
    size_t expert_budget  = 0;  // max resident expert bytes
    size_t rss_cap        = 0;  // baseline_rss + expert_budget

    // workspace
    std::string workspace_dir;
    uint64_t    disk_budget = 0; // bytes we may create in workspace_dir
    uint64_t    stat_save_counter = 0;
};
