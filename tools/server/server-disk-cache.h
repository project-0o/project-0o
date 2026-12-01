#pragma once

#include "server-task.h"

#include <cstdint>
#include <cstdio>
#include <condition_variable>
#include <deque>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// 0o: disk tier for the server prompt cache.
//
// RAM prompt-cache evictions spill here instead of being dropped; RAM-cache
// misses fall through to a disk lookup. Entries are one file each, keyed by a
// hash of (model identity, full token prefix).
//
// By default the tier is scoped to one server run: entries live in
// <dir>/run-<pid> (flock-held while the server runs), which is deleted on
// shutdown. Stale run directories and older top-level entry files are removed
// at startup.
//
// With keep (--keep-cache) entries live in <dir>/keep instead, which survives
// shutdown. Its `meta` file records the model/cache identity; on start a kept
// cache for another identity is deleted, as are entries older than the TTL.
// A start without keep deletes an unowned <dir>/keep.
//
// Format ('CDC1', version 2):
//   u64 magic, u64 version
//   u64 created_unix, u64 last_used_unix, u32 hits, u32 reserved
//   u16 model_id_len, model_id
//   u32 n_tokens, i32 tokens[n_tokens]
//   u64 main_size, main blob
//   u64 drft_size, drft blob
//   v2: u32 n_ckpt, then per checkpoint:
//       i64 n_tokens, i32 pos_min, i32 pos_max,
//       u64 tgt_size, tgt blob, u64 dft_size, dft blob, u64 spec_size, spec blob
//   (context checkpoints are required to reuse a partial prefix on
//   SWA/hybrid/recurrent models; without them the server re-processes fully)
//
// The in-RAM index keys candidates by a hash of their first K tokens (a
// multimap: every entry sharing a system prompt stays reachable).

struct server_disk_cache_params {
    bool        enabled  = false;
    std::string dir;          // default: $OO_WORKSPACE/prompt-cache or ~/.cache/0o/prompt-cache (run-<pid> is created inside)
    uint64_t    size_gb  = 0; // 0 = auto (size_pct of available disk on the dir's fs)
    int32_t     size_pct = 80;
    int64_t     ttl_s    = -1; // -1 = dynamic (or OO_DISK_CACHE_TTL_S), 0 = never expire
    bool        keep     = false; // persist across server runs (<dir>/keep)
    std::string model_id;     // mixed into entry hashes (model path, size, mtime, cache types)
};

class server_disk_cache {
public:
    explicit server_disk_cache(const server_disk_cache_params & params);
    ~server_disk_cache();

    // spill one evicted RAM-cache entry to disk. returns immediately - the
    // blobs are moved to a write queue and a worker thread does the file I/O
    // (1.9.0: synchronous spills of large KV states stalled the server loop)
    void put(server_prompt && prompt, std::vector<uint8_t> && main, std::vector<uint8_t> && drft);

    // try to restore the best-matching entry for tokens_new into the given
    // contexts. returns true on a hit (prompt is replaced by the stored one).
    bool load(server_prompt & prompt, const server_tokens & tokens_new,
              llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    // true when an entry would beat the slot's current prompt for tokens_new
    // (same criteria as load(); reads only entry headers, counts nothing)
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new);

    // TTL janitor + LRU enforcement; call periodically (update() of the RAM cache)
    void update();

    bool keeping() const { return keep_active; }

    // dynamic TTL: 30 min at full load, 24 h when idle
    void note_request() { std::lock_guard<std::mutex> lock(mtx); req_window_count++; }

    size_t n_entries() const { std::lock_guard<std::mutex> lock(mtx); return index.size(); }
    uint64_t size_bytes() const { std::lock_guard<std::mutex> lock(mtx); return total_bytes; }

    // orchestrator stats (surfaced via /health)
    uint64_t budget_bytes() const { std::lock_guard<std::mutex> lock(mtx); return disk_budget_bytes(); }
    uint64_t ttl_current()  const { std::lock_guard<std::mutex> lock(mtx); return ttl_seconds(); }
    double   req_rate()     const { std::lock_guard<std::mutex> lock(mtx); return req_rate_ema; }
    uint64_t total_hits()   const { std::lock_guard<std::mutex> lock(mtx); return n_hits; }
    uint64_t total_misses()  const { std::lock_guard<std::mutex> lock(mtx); return n_misses; }
    uint64_t foreign_count() const { std::lock_guard<std::mutex> lock(mtx); return foreign.size(); }
    uint64_t oldest_age_s()  const; // now - min last_used over index + foreign, 0 if empty

private:
    struct entry {
        uint64_t hash       = 0;
        uint64_t prefix_h   = 0; // hash of the first K tokens (router affinity key)
        uint32_t n_tokens   = 0;
        uint64_t created    = 0;
        uint64_t last_used  = 0;
        uint32_t hits       = 0;
        uint64_t file_bytes = 0;
        std::string path;
    };

    static uint64_t fnv1a64(const void * data, size_t len, uint64_t seed);
    uint64_t hash_tokens(const llama_token * tokens, size_t n) const;

    std::string entry_path(uint64_t hash) const;
    // best candidate beating (f_keep_best, sim_best), which are updated; call with mtx held
    const entry * find_best(const server_tokens & tokens_new, float & f_keep_best, float & sim_best,
                            std::vector<llama_token> & best_tokens);
    bool read_header(FILE * f, entry & e, std::vector<llama_token> & tokens, bool * is_foreign = nullptr);
    void touch_entry(entry & e);            // bump last_used/hits, pwrite the header
    void erase_entry(uint64_t hash);        // unlink + drop from index, promote a by_prefix sibling; call with mtx held
    void evict_lru(uint64_t bytes_needed);  // call with mtx held
    void janitor();
    void janitor_loop();                    // timer-driven sweep so an idle server still expires/evicts
    uint64_t ttl_seconds() const;
    uint64_t disk_budget_bytes() const;

    // async spill machinery: put() queues, worker_loop() writes (tmp+rename)
    // and publishes to the index. a queued entry simply misses until written.
    struct pending_write {
        std::vector<llama_token> toks;
        std::vector<uint8_t>     main;
        std::vector<uint8_t>     drft;
        std::list<common_prompt_checkpoint> checkpoints;
    };
    void worker_loop();
    void put_sync(const pending_write & pw); // file write + index publish

    server_disk_cache_params params; // params.dir is this run's directory
    std::string root_dir;            // the configured cache dir (parent of run-<pid>)
    int         lock_fd = -1;
    bool        keep_active = false; // params.dir is <root>/keep and survives shutdown

    void adopt_kept(); // load a kept cache's entries into the index, dropping stale ones

    mutable std::mutex mtx;                  // guards index, by_prefix, foreign, total_bytes, req_*
    std::unordered_map<uint64_t, entry> index; // hash -> entry
    std::multimap<uint64_t, uint64_t> by_prefix; // prefix_h -> hash (every entry sharing the first K tokens is a candidate)
    std::unordered_map<std::string, entry> foreign; // path -> entry (other models' files: never loadable, still TTL/LRU managed)

    uint64_t total_bytes = 0;
    uint64_t n_hits      = 0; // load() calls that restored an entry (this run)
    uint64_t n_misses    = 0; // load() calls that found no usable entry (this run)

    std::condition_variable  cv;
    std::deque<pending_write> write_queue;
    std::thread              worker;
    bool                     stopping = false;

    std::condition_variable  cv_janitor;
    std::thread              janitor_thread;

    uint64_t ttl_fixed_s     = 0; // OO_DISK_CACHE_TTL_S override (0 = dynamic)
    uint64_t last_touch_warn = 0;

    // dynamic-TTL state: requests counted per janitor window
    uint64_t req_window_count = 0;
    double   req_rate_ema     = 0.0; // requests per second, exponential moving average
    uint64_t last_janitor     = 0;

    static constexpr uint32_t MAGIC   = 0x31434443; // 'CDC1' LE
    static constexpr uint32_t VERSION = 2;
    static constexpr size_t   PREFIX_K = 256;
    static constexpr uint64_t TTL_MIN_S = 30 * 60;
    static constexpr uint64_t TTL_MAX_S = 24 * 3600;
};
