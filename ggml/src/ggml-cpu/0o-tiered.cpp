#include "0o-tiered.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#define TIERED_LOG(...) fprintf(stderr, "0o-tiered: " __VA_ARGS__)

// promotion hysteresis: a candidate must be 25% hotter than the coldest resident
#define TIERED_PROMOTE_MARGIN_NUM 5
#define TIERED_PROMOTE_MARGIN_DEN 4
// decay all counts every N mul_mat_id ops so heat follows workload drift
#define TIERED_DECAY_INTERVAL 512

struct oo_tiered_tensor {
    const void * base;
    int          idx;        // index in g_tiered.tensors
    int          n_experts;
    size_t       expert_bytes;
    std::atomic<int64_t> * slot; // [n_experts] arena slot index, -1 = cold, -2 = promotion pending
    uint64_t   * use_count;  // [n_experts] decayed usage counter
};

struct oo_tiered_promo {
    struct oo_tiered_tensor * t;
    int expert;
    int slot;
};

struct oo_tiered_state {
    bool     enabled;
    char   * arena;
    size_t   arena_size;
    size_t   expert_bytes;      // uniform slot size (from first registered tensor)
    size_t   n_slots;

    struct oo_tiered_tensor ** tensors;
    int n_tensors;
    int cap_tensors;

    // slot -> owning tensor/expert (-1 = free)
    int * slot_tensor;
    int * slot_expert;

    uint64_t tick;
    uint64_t promotions;
    uint64_t evictions;

    // async promotion worker
    std::thread             worker;
    std::mutex              promo_mtx;
    std::condition_variable promo_cv;
    bool                    promo_stop = false;
    std::deque<oo_tiered_promo> promo_queue;
};

static struct oo_tiered_state g_tiered = {0};

static void tiered_promo_worker();

void ggml_oo_tiered_enable(size_t budget_bytes) {
    if (budget_bytes == 0) {
        return;
    }
    g_tiered.enabled = true;
    g_tiered.arena_size = budget_bytes;
}

bool ggml_oo_tiered_enabled(void) {
    return g_tiered.enabled;
}

size_t ggml_oo_tiered_hot_bytes(void) {
    size_t used = 0;
    for (int i = 0; i < g_tiered.n_slots; i++) {
        if (g_tiered.slot_tensor && g_tiered.slot_tensor[i] >= 0) {
            used += g_tiered.expert_bytes;
        }
    }
    return used;
}

size_t ggml_oo_tiered_promotions(void) {
    return g_tiered.promotions;
}

static bool tiered_arena_init(void) {
#if defined(__unix__) || defined(__APPLE__)
    g_tiered.arena = (char *) mmap(NULL, g_tiered.arena_size, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (g_tiered.arena == MAP_FAILED) {
        g_tiered.arena = NULL;
        TIERED_LOG("arena mmap failed - tiered cache disabled\n");
        g_tiered.enabled = false;
        return false;
    }
#if defined(__linux__)
    madvise(g_tiered.arena, g_tiered.arena_size, MADV_HUGEPAGE);
#endif
    if (mlock(g_tiered.arena, g_tiered.arena_size) != 0) {
        TIERED_LOG("mlock failed (%s) - arena not pinned, continuing anyway\n",
                   "see /etc/security/limits.conf");
    }
    g_tiered.slot_tensor = (int *) malloc(g_tiered.n_slots * sizeof(int));
    g_tiered.slot_expert = (int *) malloc(g_tiered.n_slots * sizeof(int));
    for (size_t i = 0; i < g_tiered.n_slots; i++) {
        g_tiered.slot_tensor[i] = -1;
        g_tiered.slot_expert[i] = -1;
    }
    g_tiered.worker = std::thread(tiered_promo_worker);
    g_tiered.worker.detach();

    TIERED_LOG("arena %.2f GiB, %zu expert slots of %.2f MiB\n",
               g_tiered.arena_size / 1024.0 / 1024 / 1024,
               g_tiered.n_slots,
               g_tiered.expert_bytes / 1024.0 / 1024);
    return true;
#else
    TIERED_LOG("not supported on this platform - disabled\n");
    g_tiered.enabled = false;
    return false;
#endif
}

struct oo_tiered_tensor * oo_tiered_tensor_get(const void * base, int n_experts, size_t expert_bytes) {
    if (!g_tiered.enabled) {
        return NULL;
    }

    // forward_mul_mat_id runs on all threads - registration must not race
    static std::mutex registry_mtx;
    std::lock_guard<std::mutex> lock(registry_mtx);

    // find existing
    for (int i = 0; i < g_tiered.n_tensors; i++) {
        if (g_tiered.tensors[i]->base == base) {
            return g_tiered.tensors[i];
        }
    }

    // first tensor sets the slot geometry
    if (g_tiered.n_tensors == 0) {
        g_tiered.expert_bytes = expert_bytes;
        g_tiered.n_slots = g_tiered.arena_size / expert_bytes;
        if (g_tiered.n_slots == 0) {
            TIERED_LOG("arena budget (%.2f GiB) smaller than one expert (%.2f MiB) - disabled\n",
                       g_tiered.arena_size / 1024.0 / 1024 / 1024,
                       expert_bytes / 1024.0 / 1024);
            g_tiered.enabled = false;
            return NULL;
        }
        if (!tiered_arena_init()) {
            return NULL;
        }
    } else if (expert_bytes != g_tiered.expert_bytes) {
        TIERED_LOG("mixed expert sizes (%zu vs %zu bytes) - tensor not tiered\n",
                   expert_bytes, g_tiered.expert_bytes);
        return NULL;
    }

    if (g_tiered.n_tensors == g_tiered.cap_tensors) {
        g_tiered.cap_tensors = g_tiered.cap_tensors ? g_tiered.cap_tensors * 2 : 256;
        g_tiered.tensors = (struct oo_tiered_tensor **) realloc(g_tiered.tensors, g_tiered.cap_tensors * sizeof(void *));
    }

    struct oo_tiered_tensor * t = (struct oo_tiered_tensor *) calloc(1, sizeof(*t));
    t->base        = base;
    t->idx         = g_tiered.n_tensors;
    t->n_experts   = n_experts;
    t->expert_bytes = expert_bytes;
    t->slot        = (std::atomic<int64_t> *) malloc(n_experts * sizeof(std::atomic<int64_t>));
    t->use_count   = (uint64_t *) calloc(n_experts, sizeof(uint64_t));
    for (int i = 0; i < n_experts; i++) {
        t->slot[i].store(-1, std::memory_order_relaxed);
    }

    g_tiered.tensors[g_tiered.n_tensors++] = t;
    return t;
}

void oo_tiered_note_use(struct oo_tiered_tensor * t, int expert_idx) {
    if (t && expert_idx >= 0 && expert_idx < t->n_experts) {
        t->use_count[expert_idx]++;
    }
}

static int find_free_slot(void) {
    for (size_t i = 0; i < g_tiered.n_slots; i++) {
        if (g_tiered.slot_tensor[i] < 0) {
            return (int) i;
        }
    }
    return -1;
}

// find the coldest resident (global, across tensors)
static void find_coldest(int * out_tensor, int * out_expert, uint64_t * out_count) {
    uint64_t best = UINT64_MAX;
    int bt = -1, be = -1;
    for (size_t s = 0; s < g_tiered.n_slots; s++) {
        const int ti = g_tiered.slot_tensor[s];
        if (ti < 0) {
            continue;
        }
        const int ei = g_tiered.slot_expert[s];
        const uint64_t c = g_tiered.tensors[ti]->use_count[ei];
        if (c < best) {
            best = c;
            bt = ti;
            be = ei;
        }
    }
    *out_tensor = bt;
    *out_expert = be;
    *out_count = best;
}

static void tiered_promo_worker() {
    for (;;) {
        oo_tiered_promo job;
        {
            std::unique_lock<std::mutex> lock(g_tiered.promo_mtx);
            g_tiered.promo_cv.wait(lock, [] {
                return g_tiered.promo_stop || !g_tiered.promo_queue.empty();
            });
            if (g_tiered.promo_stop) {
                return;
            }
            job = g_tiered.promo_queue.front();
            g_tiered.promo_queue.pop_front();
        }

        memcpy(g_tiered.arena + (size_t) job.slot * g_tiered.expert_bytes,
               (const char *) job.t->base + (size_t) job.expert * job.t->expert_bytes,
               job.t->expert_bytes);

        // publish only after the copy is complete - readers fall back to the
        // mmap until then
        job.t->slot[job.expert].store(job.slot, std::memory_order_release);
        g_tiered.promotions++;
    }
}

void oo_tiered_promote_pass(struct oo_tiered_tensor * t) {
    if (!t) {
        return;
    }

    // periodic global decay
    if (++g_tiered.tick % TIERED_DECAY_INTERVAL == 0) {
        for (int i = 0; i < g_tiered.n_tensors; i++) {
            for (int e = 0; e < g_tiered.tensors[i]->n_experts; e++) {
                g_tiered.tensors[i]->use_count[e] >>= 1;
            }
        }
    }

    for (int e = 0; e < t->n_experts; e++) {
        // promote lazily: only experts used more than once ever earn a slot,
        // and the copy happens on the promo worker, not the compute path.
        // (first-touch promotion causes a memcpy storm during warmup/prefill
        // and promotes one-off tourists that never get used again)
        const int64_t cur = t->slot[e].load(std::memory_order_relaxed);
        if (cur != -1 || t->use_count[e] < 2) {
            continue; // already hot/pending or not hot enough
        }

        int slot = find_free_slot();
        if (slot < 0) {
            int ct, ce;
            uint64_t cc;
            find_coldest(&ct, &ce, &cc);
            // promote only when meaningfully hotter than the coldest resident
            if (ct < 0 || t->use_count[e] * TIERED_PROMOTE_MARGIN_DEN < cc * TIERED_PROMOTE_MARGIN_NUM) {
                continue;
            }
            // evict the coldest resident
            const int evict_slot = (int) g_tiered.tensors[ct]->slot[ce].load(std::memory_order_relaxed);
            g_tiered.tensors[ct]->slot[ce].store(-1, std::memory_order_relaxed);
            g_tiered.tensors[ct]->use_count[ce] = 0;
            slot = evict_slot;
            g_tiered.evictions++;
        }

        g_tiered.slot_tensor[slot] = t->idx;
        g_tiered.slot_expert[slot] = e;
        t->slot[e].store(-2, std::memory_order_relaxed); // promotion pending

        {
            std::lock_guard<std::mutex> lock(g_tiered.promo_mtx);
            g_tiered.promo_queue.push_back({t, e, slot});
        }
        g_tiered.promo_cv.notify_one();
    }
}

const void * oo_tiered_resolve(const struct oo_tiered_tensor * t, int expert_idx) {
    const int64_t slot = t->slot[expert_idx].load(std::memory_order_acquire);
    if (slot >= 0) {
        return g_tiered.arena + (size_t) slot * g_tiered.expert_bytes;
    }
    // cold or promotion-pending: read from the mmap
    return (const char *) t->base + (size_t) expert_idx * t->expert_bytes;
}
