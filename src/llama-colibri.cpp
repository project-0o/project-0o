#include "llama-colibri.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>

#if defined(__unix__) || defined(__APPLE__)
#define LLAMA_COLIBRI_PLATFORM_SUPPORTED 1
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#else
#define LLAMA_COLIBRI_PLATFORM_SUPPORTED 0
#endif

#define COLIBRI_LOG(...)      LLAMA_LOG_WARN("colibri: " __VA_ARGS__)
#define COLIBRI_LOG_DBG(...)  LLAMA_LOG_INFO("colibri: " __VA_ARGS__)

// persist usage stats every N graphs
#define COLIBRI_SAVE_INTERVAL 256

// fraction of available RAM that resident expert pages may use
#define COLIBRI_RAM_FRACTION 0.8

// fraction of *available* disk our workspace files may use
#define COLIBRI_DISK_FRACTION 0.8

// max router-ids tensor size we will read back per node (ids are tiny)
#define COLIBRI_MAX_IDS_BYTES (256 * 1024)

bool llama_colibri_is_expert_tensor(const char * name) {
    // mirrors LLM_FFN_EXPS_REGEX in common (kept local to avoid a common->src dep)
    static const std::regex re("\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
    return std::regex_search(name, re);
}

std::unique_ptr<llama_colibri> llama_colibri::create(const llama_model & model) {
#if !LLAMA_COLIBRI_PLATFORM_SUPPORTED
    GGML_UNUSED(model);
    COLIBRI_LOG("colibri-opt is not supported on this platform, running without it\n");
    return nullptr;
#else
    if (model.hparams.n_expert == 0) {
        COLIBRI_LOG("--colibri-opt was given but the model is not a MoE model "
                    "(no routed experts) - flag ignored, running normally\n");
        return nullptr;
    }

    auto engine = std::unique_ptr<llama_colibri>(new llama_colibri());

    // register every weight tensor: experts for streaming, the rest for
    // fast resident loading
    for (const auto & it : model.tensors_by_name) {
        const ggml_tensor * t = it.second;
        if (t->data == nullptr) {
            continue; // not host-backed (offloaded) - nothing to manage
        }
        if (llama_colibri_is_expert_tensor(it.first.c_str())) {
            engine->add_expert_tensor(t);
        } else {
            engine->add_dense_tensor(t);
        }
    }

    if (engine->regions.empty()) {
        COLIBRI_LOG("no expert tensors found, running without colibri\n");
        return nullptr;
    }

    return engine;
#endif
}

void llama_colibri::add_expert_tensor(const ggml_tensor * t) {
#if LLAMA_COLIBRI_PLATFORM_SUPPORTED
    const size_t psize = page_size();

    const uintptr_t start = (uintptr_t) t->data;
    const uintptr_t end   = start + ggml_nbytes(t);

    region r;
    r.name = t->name;
    r.base = start & ~(uintptr_t) (psize - 1);
    r.len  = ((end + psize - 1) & ~(uintptr_t) (psize - 1)) - r.base;

    // expert e of a ne={.., .., n_expert} tensor is the contiguous block at
    // e * nb[2] - stream and evict at that granularity
    const int64_t n_expert = t->ne[2];
    const size_t  slice    = (size_t) t->nb[2];

    if (n_expert <= 0 || t->ne[3] != 1 || slice * (size_t) n_expert != ggml_nbytes(t)) {
        COLIBRI_LOG("unexpected expert tensor layout in %s, running without colibri\n", r.name.c_str());
        regions.clear();
        tensor_to_region.clear();
        total_expert_bytes = 0;
        return;
    }

    r.experts.resize(n_expert);
    for (int64_t e = 0; e < n_expert; e++) {
        const uintptr_t s_start = start + (size_t) e * slice;
        const uintptr_t s_end   = s_start + slice;
        // align inward so eviction never touches a neighbouring expert's pages
        const uintptr_t abase = (s_start + psize - 1) & ~(uintptr_t) (psize - 1);
        const uintptr_t aend  = s_end & ~(uintptr_t) (psize - 1);
        if (aend > abase) {
            r.experts[e].base = abase;
            r.experts[e].len  = aend - abase;
        } // else: slice smaller than a page - left as 0/0 (never evicted)
    }

    tensor_to_region[t] = regions.size();
    regions.push_back(std::move(r));
    total_expert_bytes += regions.back().len;
    n_slices += regions.back().experts.size();
#else
    GGML_UNUSED(t);
#endif
}

void llama_colibri::add_dense_tensor(const ggml_tensor * t) {
#if LLAMA_COLIBRI_PLATFORM_SUPPORTED
    const size_t psize = page_size();

    const uintptr_t start = (uintptr_t) t->data;
    const uintptr_t end   = start + ggml_nbytes(t);

    const uintptr_t base = start & ~(uintptr_t) (psize - 1);
    const uintptr_t stop = (end + psize - 1) & ~(uintptr_t) (psize - 1);
    dense_ranges.emplace_back(base, (size_t) (stop - base));
#else
    GGML_UNUSED(t);
#endif
}

void llama_colibri::ready() {
#if LLAMA_COLIBRI_PLATFORM_SUPPORTED
    if (regions.empty()) {
        return;
    }

    const size_t avail = mem_available();

    expert_budget = (size_t) (avail * COLIBRI_RAM_FRACTION);
    // never let the budget drop below a useful floor
    const size_t floor = 256ull * 1024 * 1024;
    if (expert_budget < floor) {
        expert_budget = floor;
    }
    // manual override (MiB), mainly for testing and tight boxes
    if (const char * env = getenv("OO_COLIBRI_RAM_MB")) {
        const long long mb = atoll(env);
        if (mb > 0) {
            expert_budget = (size_t) mb * 1024 * 1024;
        }
    }

    // demand-paging policy: keep the kernel's default sequential readahead on
    // expert regions (reads are sequential within an expert, so readahead
    // pays off) - residency is still bounded by the eviction policy below
    for (const auto & r : regions) {
        madvise((void *) r.base, r.len, MADV_NORMAL);
    }

    // the dense part of the model is always resident: let the kernel pull it
    // in with full readahead while experts stream on demand
    for (const auto & [base, len] : dense_ranges) {
        madvise((void *) base, len, MADV_WILLNEED);
    }

    workspace_init();

    if (total_expert_bytes <= expert_budget) {
        COLIBRI_LOG("expert weights (%.2f GiB in %zu slices) fit in the RAM budget (%.2f GiB) - "
                    "streaming policy armed but idle\n",
                    total_expert_bytes / 1024.0 / 1024 / 1024, n_slices,
                    expert_budget    / 1024.0 / 1024 / 1024);
    } else {
        COLIBRI_LOG("streaming %.2f GiB of expert weights (%zu slices) with a %.2f GiB RAM budget\n",
                    total_expert_bytes / 1024.0 / 1024 / 1024, n_slices,
                    expert_budget      / 1024.0 / 1024 / 1024);
    }

    live = true;
#endif
}

void llama_colibri::observe_graph(ggml_cgraph * gf) {
    if (!live || gf == nullptr || getenv("OO_COLIBRI_NO_OBSERVE")) {
        return;
    }

    tick++;

    if (baseline_rss == 0) {
        // first real compute: model + context are fully set up, experts cold
        baseline_rss = current_rss();
        rss_cap      = baseline_rss + expert_budget;
        COLIBRI_LOG("baseline RSS %.2f GiB, RSS cap %.2f GiB\n",
                    baseline_rss / 1024.0 / 1024 / 1024,
                    rss_cap      / 1024.0 / 1024 / 1024);
    }

    if (!getenv("OO_COLIBRI_NO_IDS")) {
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; i++) {
            const ggml_tensor * t = ggml_graph_node(gf, i);
            if (t->op == GGML_OP_MUL_MAT_ID) {
                observe_node(t);
            }
        }
    }

    maybe_evict();

    if (++stat_save_counter % COLIBRI_SAVE_INTERVAL == 0) {
        workspace_save();
    }
}

void llama_colibri::observe_node(const ggml_tensor * node) {
    // mul_mat_id(weight, cur, ids): src[0] = expert weights, src[2] = top-k ids
    const auto it = tensor_to_region.find(node->src[0]);
    if (it == tensor_to_region.end()) {
        return;
    }

    const ggml_tensor * ids = node->src[2];
    if (ids == nullptr || ids->type != GGML_TYPE_I32) {
        return;
    }

    const size_t ids_bytes = ggml_nbytes(ids);
    if (ids_bytes == 0 || ids_bytes > COLIBRI_MAX_IDS_BYTES) {
        return;
    }

    // the graph has been computed - ids are materialized in the compute
    // buffer and can be read back for free
    int32_t buf[COLIBRI_MAX_IDS_BYTES / sizeof(int32_t)];
    ggml_backend_tensor_get(ids, buf, 0, ids_bytes);

    region & r = regions[it->second];
    const size_t n_ids = ids_bytes / sizeof(int32_t);
    const int64_t n_expert = (int64_t) r.experts.size();

    for (size_t i = 0; i < n_ids; i++) {
        const int32_t e = buf[i];
        if (e >= 0 && e < n_expert) {
            r.experts[e].n_used++;
            r.experts[e].last_used = tick;
        }
    }
}

void llama_colibri::maybe_evict() {
#if LLAMA_COLIBRI_PLATFORM_SUPPORTED
    if (getenv("OO_COLIBRI_NO_EVICT")) {
        return;
    }

    const size_t rss = current_rss();
    if (rss <= rss_cap) {
        return;
    }

    // keep the hottest experts within the budget, evict the rest. placement
    // only decides speed: evicted pages are clean and re-fault from the GGUF
    // on next use. aging (n_used >>= 1 per event) lets heat adapt to workload
    // drift instead of freezing on the early session.
    std::vector<const expert_slice *> order;
    order.reserve(n_slices);
    for (const auto & r : regions) {
        for (const auto & s : r.experts) {
            if (s.len > 0) {
                order.push_back(&s);
            }
        }
    }
    std::sort(order.begin(), order.end(), [](const expert_slice * a, const expert_slice * b) {
        if (a->n_used != b->n_used) {
            return a->n_used > b->n_used;
        }
        return a->last_used > b->last_used;
    });

    size_t kept = 0;
    size_t evicted_bytes = 0;
    size_t evicted_count = 0;
    for (const expert_slice * s : order) {
        if (kept + s->len <= expert_budget) {
            kept += s->len;
            continue;
        }
        evict_slice(*s);
        evicted_bytes += s->len;
        evicted_count++;
    }

    for (auto & r : regions) {
        for (auto & s : r.experts) {
            s.n_used >>= 1;
        }
    }

    n_evict_events++;
    n_evict_bytes += evicted_bytes;

    if (evicted_count > 0) {
        COLIBRI_LOG_DBG("RSS %.2f GiB over cap %.2f GiB - evicted %zu cold expert slices (%.2f GiB)\n",
                        rss            / 1024.0 / 1024 / 1024,
                        rss_cap        / 1024.0 / 1024 / 1024,
                        evicted_count,
                        evicted_bytes  / 1024.0 / 1024 / 1024);
    }
#endif
}

void llama_colibri::evict_slice(const expert_slice & s) const {
#if LLAMA_COLIBRI_PLATFORM_SUPPORTED
    // MADV_DONTNEED on clean file-backed pages just drops them
    madvise((void *) s.base, s.len, MADV_DONTNEED);
#else
    GGML_UNUSED(s);
#endif
}

void llama_colibri::print_info() const {
    COLIBRI_LOG("%zu expert slices in %zu regions, %.2f GiB total, RAM budget %.2f GiB, "
                "evictions: %" PRIu64 " events / %.2f GiB reclaimed\n",
                n_slices, regions.size(),
                total_expert_bytes / 1024.0 / 1024 / 1024,
                expert_budget      / 1024.0 / 1024 / 1024,
                n_evict_events,
                n_evict_bytes      / 1024.0 / 1024 / 1024);
}

llama_colibri::~llama_colibri() {
    if (live) {
        workspace_save();
        print_info();
    }
}

size_t llama_colibri::current_rss() {
#if LLAMA_COLIBRI_PLATFORM_SUPPORTED
    // /proc/self/statm field 2: resident pages (Linux)
    FILE * f = fopen("/proc/self/statm", "r");
    if (f) {
        unsigned long total = 0, resident = 0;
        if (fscanf(f, "%lu %lu", &total, &resident) == 2) {
            fclose(f);
            return (size_t) resident * page_size();
        }
        fclose(f);
    }
#endif
    return 0;
}

size_t llama_colibri::mem_available() {
#if LLAMA_COLIBRI_PLATFORM_SUPPORTED
    FILE * f = fopen("/proc/meminfo", "r");
    if (f) {
        char key[64];
        unsigned long value = 0;
        char unit[16];
        while (fscanf(f, "%63s %lu %15s", key, &value, unit) == 3) {
            if (strcmp(key, "MemAvailable:") == 0) {
                fclose(f);
                return (size_t) value * 1024;
            }
        }
        fclose(f);
    }
    // fallback: half of total RAM
    const long pages = sysconf(_SC_PHYS_PAGES);
    if (pages > 0) {
        return (size_t) pages * page_size() / 2;
    }
#endif
    return 4ull * 1024 * 1024 * 1024;
}

size_t llama_colibri::page_size() {
#if LLAMA_COLIBRI_PLATFORM_SUPPORTED
    static const size_t psize = (size_t) sysconf(_SC_PAGESIZE);
    return psize;
#else
    return 4096;
#endif
}

//
// disk workspace - usage statistics for the learning cache.
// everything we create on disk is hard-capped at COLIBRI_DISK_FRACTION of the
// *available* space on the workspace filesystem.
//

void llama_colibri::workspace_init() {
#if LLAMA_COLIBRI_PLATFORM_SUPPORTED
    const char * dir = getenv("OO_WORKSPACE");
    if (dir == nullptr || dir[0] == '\0') {
        const char * xdg = getenv("XDG_CACHE_HOME");
        const char * home = getenv("HOME");
        if (xdg != nullptr && xdg[0] != '\0') {
            workspace_dir = std::string(xdg) + "/0o";
        } else if (home != nullptr && home[0] != '\0') {
            workspace_dir = std::string(home) + "/.cache/0o";
        } else {
            COLIBRI_LOG("no HOME/XDG_CACHE_HOME - workspace disabled\n");
            return;
        }
    } else {
        workspace_dir = dir;
    }

    // mkdir (single level deep from an existing cache dir)
    if (mkdir(workspace_dir.c_str(), 0755) != 0 && errno != EEXIST) {
        COLIBRI_LOG("cannot create workspace %s: %s - workspace disabled\n",
                    workspace_dir.c_str(), strerror(errno));
        workspace_dir.clear();
        return;
    }

    struct statvfs sv;
    if (statvfs(workspace_dir.c_str(), &sv) != 0) {
        COLIBRI_LOG("statvfs(%s) failed: %s - workspace disabled\n",
                    workspace_dir.c_str(), strerror(errno));
        workspace_dir.clear();
        return;
    }

    const uint64_t avail = (uint64_t) sv.f_bavail * sv.f_frsize;
    disk_budget = (uint64_t) (avail * COLIBRI_DISK_FRACTION);

    COLIBRI_LOG("workspace %s, disk budget %.2f GiB (80%% of %.2f GiB available)\n",
                workspace_dir.c_str(),
                disk_budget / 1024.0 / 1024 / 1024,
                avail       / 1024.0 / 1024 / 1024);
#endif
}

void llama_colibri::workspace_save() const {
#if LLAMA_COLIBRI_PLATFORM_SUPPORTED
    if (workspace_dir.empty()) {
        return;
    }

    // per-slice usage counters: [u64 n_used, u64 last_used]
    const uint64_t payload = n_slices * 2 * sizeof(uint64_t);
    if (payload > disk_budget) {
        COLIBRI_LOG("usage stats (%" PRIu64 " bytes) exceed the disk budget "
                    "(%" PRIu64 " bytes) - not saving\n", payload, disk_budget);
        return;
    }

    const std::string path = workspace_dir + "/colibri-usage.bin";
    const std::string tmp  = path + ".tmp";

    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) {
        return;
    }

    const char magic[8] = {'0', 'O', 'C', 'O', 'L', 'I', 'B', 'R'};
    fwrite(magic, 1, sizeof(magic), f);
    const uint64_t version = 2;
    fwrite(&version, sizeof(version), 1, f);
    const uint64_t n_regions = regions.size();
    fwrite(&n_regions, sizeof(n_regions), 1, f);
    for (const auto & r : regions) {
        const uint64_t name_len = r.name.size();
        fwrite(&name_len, sizeof(name_len), 1, f);
        fwrite(r.name.data(), 1, name_len, f);
        const uint64_t n_experts = r.experts.size();
        fwrite(&n_experts, sizeof(n_experts), 1, f);
        for (const auto & s : r.experts) {
            fwrite(&s.n_used,    sizeof(s.n_used),    1, f);
            fwrite(&s.last_used, sizeof(s.last_used), 1, f);
        }
    }
    fclose(f);
    rename(tmp.c_str(), path.c_str());
#endif
}
