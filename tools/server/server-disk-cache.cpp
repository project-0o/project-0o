#include "server-disk-cache.h"

#include "server-common.h"

#include "llama.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

#define DISKC_LOG_INF(...) SRV_INF(__VA_ARGS__)
#define DISKC_LOG_WRN(...) SRV_WRN(__VA_ARGS__)
#define DISKC_LOG_ERR(...) SRV_ERR(__VA_ARGS__)

static uint64_t now_unix() {
    return (uint64_t) time(nullptr);
}

static bool write_blob(FILE * f, const std::vector<uint8_t> & v) {
    const uint64_t n = v.size();
    return fwrite(&n, sizeof(n), 1, f) == 1 && (n == 0 || fwrite(v.data(), 1, n, f) == n);
}

static bool read_blob(FILE * f, std::vector<uint8_t> & v) {
    uint64_t n = 0;
    if (fread(&n, sizeof(n), 1, f) != 1 || n > (1ull << 40)) {
        return false;
    }
    v.resize(n);
    return n == 0 || fread(v.data(), 1, n, f) == n;
}

server_disk_cache::server_disk_cache(const server_disk_cache_params & p) : params(p) {
    if (params.dir.empty()) {
        const char * ws = getenv("OO_WORKSPACE");
        params.dir = (ws && *ws) ? std::string(ws) + "/prompt-cache"
                                 : std::string(getenv("HOME") ? getenv("HOME") : ".") + "/.cache/0o/prompt-cache";
    }
    std::filesystem::create_directories(params.dir);

    if (params.ttl_s >= 0) {
        SRV_INF("disk prompt cache: TTL %s by --cache-ttl\n",
                params.ttl_s == 0 ? "disabled (entries never expire)" : string_format("%" PRId64 " s", params.ttl_s).c_str());
    } else if (const char * s = getenv("OO_DISK_CACHE_TTL_S")) {
        const long v = atol(s);
        if (v > 0) {
            ttl_fixed_s = (uint64_t) v;
            SRV_INF("disk prompt cache: TTL pinned to %" PRIu64 " s by OO_DISK_CACHE_TTL_S\n", ttl_fixed_s);
        }
    }

    // the disk tier is scoped to one server run: each process owns
    // <dir>/run-<pid>, held by an flock for its lifetime and deleted on exit.
    // leftovers from earlier runs (crashes, older persistent-format files)
    // are removed here before the new run directory is created.
    size_t n_stale = 0;
    size_t n_live  = 0;
    {
        std::error_code ec;
        for (const auto & de : std::filesystem::directory_iterator(params.dir, ec)) {
            const std::string name = de.path().filename().string();
            const std::string path = de.path().string();
            if (de.is_directory(ec) && name == "keep") {
                if (params.keep) {
                    continue; // adopted below
                }
                // a kept cache is only reused by --keep-cache runs; delete it unless a live server owns it
                const int lfd = open((path + "/.lock").c_str(), O_RDWR | O_CLOEXEC);
                const bool unowned = lfd < 0 || flock(lfd, LOCK_EX | LOCK_NB) == 0;
                if (lfd >= 0) {
                    close(lfd);
                }
                if (unowned) {
                    const uintmax_t n = std::filesystem::remove_all(de.path(), ec);
                    SRV_INF("disk prompt cache: removed kept cache %s (%ju files, server started without --keep-cache)\n", path.c_str(), n);
                } else {
                    n_live++;
                }
                continue;
            }
            if (de.is_directory(ec) && name.rfind("run-", 0) == 0) {
                const int lfd = open((path + "/.lock").c_str(), O_RDWR | O_CLOEXEC);
                bool stale = false;
                if (lfd >= 0) {
                    stale = flock(lfd, LOCK_EX | LOCK_NB) == 0; // no live owner
                    close(lfd);
                } else {
                    // no lock file: stale unless another server is creating it right now
                    const auto age = std::filesystem::file_time_type::clock::now() - de.last_write_time(ec);
                    stale = !ec && age > std::chrono::seconds(60);
                }
                if (stale) {
                    std::filesystem::remove_all(de.path(), ec);
                    n_stale++;
                } else {
                    n_live++;
                }
                continue;
            }
            // pre-1.16.0 persistent entries lived directly in the cache dir
            const auto ext = de.path().extension();
            if (de.is_regular_file(ec) && (ext == ".bin" || ext == ".tmp") && name.size() >= 20 &&
                std::all_of(name.begin(), name.begin() + 16, [](char c) { return isxdigit((unsigned char) c); })) {
                unlink(path.c_str());
                n_stale++;
            }
        }
    }

    root_dir = params.dir;
    if (params.keep) {
        const std::string keep_dir = root_dir + "/keep";
        std::error_code ec;
        std::filesystem::create_directories(keep_dir, ec);
        const int fd = open((keep_dir + "/.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) == 0) {
            lock_fd     = fd;
            keep_active = true;
            params.dir  = keep_dir;
        } else {
            if (fd >= 0) {
                close(fd);
            }
            DISKC_LOG_WRN("disk cache: kept cache %s is in use by another server; this run uses a per-run directory that is deleted on exit\n",
                    keep_dir.c_str());
        }
    }
    if (!keep_active) {
        params.dir = root_dir + "/run-" + std::to_string((long) getpid());
        {
            std::error_code ec;
            std::filesystem::remove_all(params.dir, ec); // pid reuse
            std::filesystem::create_directories(params.dir, ec);
        }
        lock_fd = open((params.dir + "/.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (lock_fd < 0 || flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
            DISKC_LOG_WRN("disk cache: cannot lock %s (%s)\n", params.dir.c_str(), strerror(errno));
        }
    }
    if (keep_active) {
        adopt_kept();
    }

    const uint64_t budget = disk_budget_bytes();
    SRV_INF("disk prompt cache: dir = %s%s, budget = %.1f GiB (%s), removed %zu stale entries from previous runs, %zu other live servers\n",
            params.dir.c_str(), keep_active ? " (kept across restarts)" : "", budget / 1073741824.0,
            params.size_gb > 0 ? "--cache-disk-gb" : string_format("%d%% of available disk", params.size_pct).c_str(),
            n_stale, n_live);

    worker         = std::thread(&server_disk_cache::worker_loop, this);
    janitor_thread = std::thread(&server_disk_cache::janitor_loop, this);
}

server_disk_cache::~server_disk_cache() {
    size_t n_pending = 0;
    {
        std::lock_guard<std::mutex> lock(mtx);
        stopping = true;
        n_pending = write_queue.size();
        if (!keep_active) {
            write_queue.clear(); // the run directory is deleted below: skip pending spills
        }
    }
    if (keep_active && n_pending > 0) {
        SRV_INF("disk prompt cache: writing %zu pending entries before exit\n", n_pending);
    }
    cv.notify_one();
    cv_janitor.notify_one();
    if (janitor_thread.joinable()) {
        janitor_thread.join();
    }
    if (worker.joinable()) {
        worker.join();
    }

    if (keep_active) {
        SRV_INF("disk prompt cache: kept %s (%zu entries, %.2f GiB) for the next --keep-cache start\n",
                params.dir.c_str(), index.size(), total_bytes / 1073741824.0);
        if (lock_fd >= 0) {
            close(lock_fd);
        }
        return;
    }

    // the disk tier does not outlive the server run
    std::error_code ec;
    const uintmax_t n = std::filesystem::remove_all(params.dir, ec);
    if (ec) {
        DISKC_LOG_WRN("disk cache: failed to remove %s (%s)\n", params.dir.c_str(), ec.message().c_str());
    } else {
        SRV_INF("disk prompt cache: removed %s (%ju files)\n", params.dir.c_str(), n);
    }
    if (lock_fd >= 0) {
        close(lock_fd);
    }
}

void server_disk_cache::adopt_kept() {
    const std::string meta_path = params.dir + "/meta";
    std::string old_id;
    {
        FILE * f = fopen(meta_path.c_str(), "rb");
        if (f) {
            char buf[4096];
            const size_t n = fread(buf, 1, sizeof(buf), f);
            old_id.assign(buf, n);
            fclose(f);
        }
    }

    std::error_code ec;
    std::vector<std::filesystem::path> files;
    for (const auto & de : std::filesystem::directory_iterator(params.dir, ec)) {
        const std::string name = de.path().filename().string();
        if (name != ".lock" && name != "meta") {
            files.push_back(de.path());
        }
    }

    const bool have_old = !old_id.empty() || !files.empty();
    if (have_old && old_id != params.model_id) {
        // different model, model file or KV cache configuration: the stored states are unusable
        for (const auto & p : files) {
            std::filesystem::remove_all(p, ec);
        }
        SRV_INF("disk prompt cache: kept cache was made for a different model or cache configuration - deleted %zu files\n", files.size());
        SRV_INF("disk prompt cache:   kept:    %s\n", old_id.empty() ? "(unknown)" : old_id.c_str());
        SRV_INF("disk prompt cache:   current: %s\n", params.model_id.c_str());
        files.clear();
    }

    // entries older than the TTL now in effect are dropped (a dynamic TTL counts as its 24 h maximum)
    const uint64_t ttl = params.ttl_s >= 0 ? (uint64_t) params.ttl_s : (ttl_fixed_s > 0 ? ttl_fixed_s : TTL_MAX_S);
    const uint64_t now = now_unix();
    size_t n_kept = 0, n_expired = 0, n_bad = 0;
    for (const auto & p : files) {
        const std::string path = p.string();
        if (p.extension() != ".bin") {
            std::filesystem::remove_all(p, ec); // .tmp from an interrupted write, or anything unknown
            n_bad++;
            continue;
        }
        FILE * f = fopen(path.c_str(), "rb");
        entry e;
        std::vector<llama_token> toks;
        bool is_foreign = false;
        const bool ok = f && read_header(f, e, toks, &is_foreign);
        if (f) {
            fclose(f);
        }
        if (!ok) {
            unlink(path.c_str());
            n_bad++;
            continue;
        }
        if (ttl > 0 && now > e.last_used && now - e.last_used > ttl) {
            unlink(path.c_str());
            n_expired++;
            continue;
        }
        e.hash       = hash_tokens(toks.data(), toks.size());
        e.prefix_h   = hash_tokens(toks.data(), std::min<size_t>(toks.size(), PREFIX_K));
        e.file_bytes = (uint64_t) std::filesystem::file_size(p, ec);
        e.path       = path;
        if (ec || path != entry_path(e.hash) || index.count(e.hash)) {
            unlink(path.c_str());
            n_bad++;
            continue;
        }
        index[e.hash] = e;
        by_prefix.emplace(e.prefix_h, e.hash);
        total_bytes += e.file_bytes;
        n_kept++;
    }

    {
        FILE * f = fopen(meta_path.c_str(), "wb");
        if (f) {
            fwrite(params.model_id.data(), 1, params.model_id.size(), f);
            fclose(f);
        }
    }

    if (have_old) {
        SRV_INF("disk prompt cache: reusing kept cache - %zu entries (%.2f GiB), dropped %zu older than the TTL, %zu unreadable\n",
                n_kept, total_bytes / 1073741824.0, n_expired, n_bad);
    }
}

uint64_t server_disk_cache::fnv1a64(const void * data, size_t len, uint64_t seed) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 1469598103934665603ull ^ seed;
    for (size_t i = 0; i < len; ++i) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return h;
}

uint64_t server_disk_cache::hash_tokens(const llama_token * tokens, size_t n) const {
    // mix the model identity in so different models never share entries
    const uint64_t model_h = fnv1a64(params.model_id.data(), params.model_id.size(), 0);
    return fnv1a64(tokens, n * sizeof(llama_token), model_h);
}

std::string server_disk_cache::entry_path(uint64_t hash) const {
    char name[32];
    snprintf(name, sizeof(name), "%016" PRIx64 ".bin", hash);
    return params.dir + "/" + name;
}

uint64_t server_disk_cache::disk_budget_bytes() const {
    if (params.size_gb > 0) {
        return params.size_gb * 1073741824ull;
    }
    struct statvfs st;
    if (statvfs(params.dir.c_str(), &st) != 0) {
        return 8ull * 1073741824ull; // conservative fallback
    }
    // the cache's own bytes count as free: budget = 80% of what the fs would
    // have available with the cache emptied (e.g. 900 GB disk, 100 GB used by
    // others -> budget 640 GB; external pressure shrinks it back down)
    const uint64_t avail = (uint64_t) st.f_bavail * st.f_frsize + total_bytes;
    return (uint64_t) (avail * (params.size_pct / 100.0));
}

uint64_t server_disk_cache::ttl_seconds() const {
    if (params.ttl_s >= 0) {
        return (uint64_t) params.ttl_s; // --cache-ttl (0 = never expire)
    }
    if (ttl_fixed_s > 0) {
        return ttl_fixed_s;
    }
    // load factor from the request-rate EMA: 1 rps or more counts as full load
    const double load = std::min(1.0, req_rate_ema / 1.0);
    const double ttl  = TTL_MAX_S - (TTL_MAX_S - TTL_MIN_S) * load;
    return (uint64_t) ttl;
}

uint64_t server_disk_cache::oldest_age_s() const {
    std::lock_guard<std::mutex> lock(mtx);

    uint64_t oldest = 0;
    for (const auto & kv : index) {
        if (oldest == 0 || kv.second.last_used < oldest) {
            oldest = kv.second.last_used;
        }
    }
    for (const auto & kv : foreign) {
        if (oldest == 0 || kv.second.last_used < oldest) {
            oldest = kv.second.last_used;
        }
    }
    if (oldest == 0) {
        return 0;
    }
    const uint64_t now = now_unix();
    return now > oldest ? now - oldest : 0;
}

void server_disk_cache::put(server_prompt && prompt,
                            std::vector<uint8_t> && main,
                            std::vector<uint8_t> && drft) {
    const int n_tokens = prompt.n_tokens();
    if (n_tokens <= 0) {
        return;
    }

    pending_write pw;
    // element-wise: get_tokens() asserts on a multimodal server (--mmproj), even for a text-only prompt
    pw.toks.resize(prompt.tokens.size());
    for (size_t i = 0; i < pw.toks.size(); ++i) {
        pw.toks[i] = prompt.tokens[i];
    }
    // a prompt with images or audio is not stored: on disk a media chunk would be only its placeholder tokens, so
    // two different images would match each other (the RAM cache keeps such prompts, it compares the chunks)
    if (std::find(pw.toks.begin(), pw.toks.end(), LLAMA_TOKEN_NULL) != pw.toks.end()) {
        return;
    }
    pw.main = std::move(main);
    pw.drft = std::move(drft);
    pw.checkpoints = std::move(prompt.checkpoints);

    {
        std::lock_guard<std::mutex> lock(mtx);
        write_queue.push_back(std::move(pw));
    }
    cv.notify_one();
}

void server_disk_cache::worker_loop() {
    for (;;) {
        pending_write pw;
        {
            std::unique_lock<std::mutex> lock(mtx);
            cv.wait(lock, [&] { return stopping || !write_queue.empty(); });
            if (write_queue.empty()) {
                return; // stopping
            }
            pw = std::move(write_queue.front());
            write_queue.pop_front();
        }
        put_sync(pw);
    }
}

void server_disk_cache::put_sync(const pending_write & pw) {
    const std::vector<llama_token> & toks = pw.toks;
    const std::vector<uint8_t> & main = pw.main;
    const std::vector<uint8_t> & drft = pw.drft;
    const int n_tokens = (int) toks.size();

    const uint64_t hash = hash_tokens(toks.data(), toks.size());
    const uint64_t ph   = hash_tokens(toks.data(), std::min<size_t>(toks.size(), PREFIX_K));

    const std::string path = entry_path(hash);
    const std::string tmp  = path + ".tmp";

    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) {
        DISKC_LOG_WRN( "disk cache: cannot write %s\n", tmp.c_str());
        return;
    }

    const uint64_t now    = now_unix();
    const uint64_t hdr[4] = { MAGIC, VERSION, now, now };
    const uint32_t hits   = 0;
    const uint32_t rsv    = 0;
    const uint32_t nt     = (uint32_t) n_tokens;
    const uint16_t mlen   = (uint16_t) params.model_id.size();
    const uint64_t msz    = main.size();
    const uint64_t dsz    = drft.size();

    bool ok = true;
    ok = ok && fwrite(hdr,  sizeof(hdr),                 1, f) == 1;
    ok = ok && fwrite(&hits, sizeof(hits),               1, f) == 1;
    ok = ok && fwrite(&rsv,  sizeof(rsv),                1, f) == 1;
    ok = ok && fwrite(&mlen, sizeof(mlen),               1, f) == 1;
    ok = ok && fwrite(params.model_id.data(), 1,         mlen, f) == mlen;
    ok = ok && fwrite(&nt,   sizeof(nt),                 1, f) == 1;
    ok = ok && fwrite(toks.data(), sizeof(llama_token),  nt, f) == nt;
    ok = ok && fwrite(&msz,  sizeof(msz),                1, f) == 1;
    ok = ok && fwrite(main.data(), 1,                    msz, f) == msz;
    ok = ok && fwrite(&dsz,  sizeof(dsz),                1, f) == 1;
    ok = ok && fwrite(drft.data(), 1,                    dsz, f) == dsz;

    // v2: context checkpoints (needed to reuse a partial prefix on hybrid/SWA models)
    const uint32_t nck = (uint32_t) pw.checkpoints.size();
    ok = ok && fwrite(&nck, sizeof(nck), 1, f) == 1;
    for (const auto & ck : pw.checkpoints) {
        if (!ok) {
            break;
        }
        const int64_t   ck_n   = ck.n_tokens;
        const int32_t   ck_pos[2] = { ck.pos_min, ck.pos_max };
        ok = ok && fwrite(&ck_n,  sizeof(ck_n),   1, f) == 1;
        ok = ok && fwrite(ck_pos, sizeof(ck_pos), 1, f) == 1;
        ok = ok && write_blob(f, ck.data_tgt);
        ok = ok && write_blob(f, ck.data_dft);
        ok = ok && write_blob(f, ck.data_spec);
    }
    ok = ok && fclose(f) == 0;

    if (!ok) {
        DISKC_LOG_WRN( "disk cache: failed writing %s\n", tmp.c_str());
        unlink(tmp.c_str());
        return;
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        DISKC_LOG_WRN( "disk cache: failed renaming %s\n", tmp.c_str());
        unlink(tmp.c_str());
        return;
    }

    std::error_code ec;
    const uint64_t fbytes = (uint64_t) std::filesystem::file_size(path, ec);

    entry e;
    e.hash       = hash;
    e.prefix_h   = ph;
    e.n_tokens   = nt;
    e.created    = now;
    e.last_used  = now;
    e.hits       = 0;
    e.file_bytes = ec ? 0 : fbytes;
    e.path       = path;

    std::lock_guard<std::mutex> lock(mtx);

    auto it_old = index.find(hash);
    if (it_old != index.end()) {
        total_bytes -= it_old->second.file_bytes;
        e.hits = it_old->second.hits; // identical content re-spilled: keep the hit count
    } else {
        by_prefix.emplace(ph, hash);
    }
    index[hash] = e;
    total_bytes += fbytes;

    evict_lru(0);
}

bool server_disk_cache::read_header(FILE * f, entry & e, std::vector<llama_token> & tokens, bool * is_foreign) {
    if (is_foreign) {
        *is_foreign = false;
    }

    uint64_t hdr[4];
    uint32_t hits, rsv, nt;
    uint16_t mlen;

    if (fread(hdr, sizeof(hdr), 1, f) != 1 || hdr[0] != MAGIC || hdr[1] != VERSION) return false;

    e.created   = hdr[2];
    e.last_used = hdr[3];

    if (fread(&hits, sizeof(hits), 1, f) != 1) return false;
    if (fread(&rsv,  sizeof(rsv),  1, f) != 1) return false;
    if (fread(&mlen, sizeof(mlen), 1, f) != 1) return false;

    // skip entries written for another model - KV state is model-specific
    std::string model(mlen, '\0');
    if (fread(model.data(), 1, mlen, f) != mlen) return false;
    if (model != params.model_id) {
        if (is_foreign) {
            *is_foreign = true;
        }
        return false;
    }

    if (fread(&nt,   sizeof(nt),   1, f) != 1) return false;
    if (nt == 0 || nt > (1u << 24)) return false;

    tokens.resize(nt);
    if (fread(tokens.data(), sizeof(llama_token), nt, f) != nt) return false;

    e.hits     = hits;
    e.n_tokens = nt;
    return true;
}

void server_disk_cache::touch_entry(entry & e) {
    e.last_used = now_unix();
    e.hits++;

    FILE * f = fopen(e.path.c_str(), "r+b");
    if (!f) {
        const uint64_t now = now_unix();
        if (now - last_touch_warn >= 60) {
            last_touch_warn = now;
            DISKC_LOG_WRN( "disk cache: cannot update header of %s (%s)\n", e.path.c_str(), strerror(errno));
        }
        return;
    }
    // header layout: magic, version, created, last_used, hits
    const uint64_t vals[2] = { e.created, e.last_used };
    fseek(f, 2 * sizeof(uint64_t), SEEK_SET);
    fwrite(vals, sizeof(vals), 1, f);
    fwrite(&e.hits, sizeof(e.hits), 1, f);
    fclose(f);
}

const server_disk_cache::entry * server_disk_cache::find_best(const server_tokens & tokens_new,
        float & f_keep_best, float & sim_best, std::vector<llama_token> & best_tokens) {
    // candidate filter: entries sharing the request's first-K-token hash
    std::vector<llama_token> new_first(std::min<size_t>(tokens_new.size(), PREFIX_K));
    for (size_t i = 0; i < new_first.size(); ++i) {
        new_first[i] = tokens_new[i];
    }
    const uint64_t ph = hash_tokens(new_first.data(), new_first.size());
    const auto range  = by_prefix.equal_range(ph);
    if (range.first == range.second) {
        return nullptr;
    }

    const entry * best = nullptr;

    for (auto it = range.first; it != range.second; ++it) {
        const entry & e = index[it->second];

        FILE * f = fopen(e.path.c_str(), "rb");
        if (!f) {
            continue;
        }
        entry cur;
        std::vector<llama_token> toks;
        const bool ok = read_header(f, cur, toks);
        fclose(f);
        if (!ok) {
            continue;
        }

        // common prefix length with the request
        size_t lcp = 0;
        const size_t n = std::min(toks.size(), (size_t) tokens_new.size());
        // stops at the request's first media placeholder: stored entries never hold media
        while (lcp < n && toks[lcp] == tokens_new[lcp] && tokens_new[lcp] != LLAMA_TOKEN_NULL) {
            lcp++;
        }

        const float f_keep = float(lcp) / toks.size();
        const float sim    = float(lcp) / tokens_new.size();

        if (f_keep < 0.25f) {
            continue;
        }
        if (f_keep_best < f_keep && sim_best < sim) {
            f_keep_best = f_keep;
            sim_best    = sim;
            best        = &e;
            best_tokens = std::move(toks);
        }
    }

    return best;
}

bool server_disk_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new) {
    std::lock_guard<std::mutex> lock(mtx);

    if (tokens_new.size() == 0 || index.empty()) {
        return false;
    }
    const size_t lcp = prompt.tokens.get_common_prefix(tokens_new);
    float f_keep_best = prompt.tokens.size() > 0 ? float(lcp) / prompt.tokens.size() : -1.0f;
    float sim_best    = float(lcp) / tokens_new.size();
    if (f_keep_best >= 1.0f) {
        return false;
    }
    std::vector<llama_token> toks;
    return find_best(tokens_new, f_keep_best, sim_best, toks) != nullptr;
}

bool server_disk_cache::load(server_prompt & prompt, const server_tokens & tokens_new,
                             llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    std::lock_guard<std::mutex> lock(mtx);

    if (tokens_new.size() == 0) {
        return false;
    }

    const size_t lcp_cur = prompt.tokens.get_common_prefix(tokens_new);
    float f_keep_best = prompt.tokens.size() > 0 ? float(lcp_cur) / prompt.tokens.size() : -1.0f;
    float sim_best    = float(lcp_cur) / tokens_new.size();

    // the slot already holds a fully reusable prefix: no entry can beat it,
    // so this is not a disk lookup (and must not count as a miss)
    if (f_keep_best >= 1.0f) {
        return false;
    }

    if (index.empty()) {
        n_misses++;
        return false;
    }

    std::vector<llama_token> best_tokens;
    const entry * best = find_best(tokens_new, f_keep_best, sim_best, best_tokens);

    if (!best) {
        n_misses++;
        return false;
    }

    // restore the state blobs
    FILE * f = fopen(best->path.c_str(), "rb");
    if (!f) {
        n_misses++;
        return false;
    }
    const uint64_t skip = 4 * sizeof(uint64_t) + 2 * sizeof(uint32_t) + sizeof(uint16_t) +
                          params.model_id.size() + sizeof(uint32_t) +
                          best->n_tokens * sizeof(llama_token);
    fseek(f, skip, SEEK_SET);

    uint64_t msz, dsz;
    bool ok = fread(&msz, sizeof(msz), 1, f) == 1;
    std::vector<uint8_t> main(ok ? msz : 0);
    ok = ok && fread(main.data(), 1, msz, f) == msz;
    ok = ok && fread(&dsz, sizeof(dsz), 1, f) == 1;
    std::vector<uint8_t> drft(ok ? dsz : 0);
    ok = ok && fread(drft.data(), 1, dsz, f) == dsz;

    std::list<common_prompt_checkpoint> checkpoints;
    if (ok) {
        uint32_t nck = 0;
        ok = fread(&nck, sizeof(nck), 1, f) == 1 && nck <= 4096;
        for (uint32_t i = 0; ok && i < nck; ++i) {
            auto & ck = checkpoints.emplace_back();
            int64_t ck_n = 0;
            int32_t ck_pos[2] = { 0, 0 };
            ok = ok && fread(&ck_n,  sizeof(ck_n),   1, f) == 1;
            ok = ok && fread(ck_pos, sizeof(ck_pos), 1, f) == 1;
            ok = ok && read_blob(f, ck.data_tgt);
            ok = ok && read_blob(f, ck.data_dft);
            ok = ok && read_blob(f, ck.data_spec);
            ck.n_tokens = ck_n;
            ck.pos_min  = ck_pos[0];
            ck.pos_max  = ck_pos[1];
        }
    }
    fclose(f);
    if (!ok) {
        DISKC_LOG_WRN( "disk cache: truncated entry %s\n", best->path.c_str());
        n_misses++;
        return false;
    }

    const size_t n = llama_state_seq_set_data_ext(ctx_tgt, main.data(), main.size(), id_slot, 0);
    if (n != main.size()) {
        DISKC_LOG_ERR( "disk cache: failed to restore state (size = %zu)\n", main.size());
        n_misses++;
        return false;
    }
    if (!drft.empty()) {
        GGML_ASSERT(ctx_dft);
        const size_t nd = llama_state_seq_set_data_ext(ctx_dft, drft.data(), drft.size(), id_slot, 0);
        if (nd != drft.size()) {
            DISKC_LOG_WRN( "disk cache: failed to restore draft state (size = %zu)\n", drft.size());
            n_misses++;
            return false;
        }
    }

    // hand the stored prompt to the caller (same contract as the RAM cache)
    server_prompt restored;
    // keep the slot's multimodal mode: a request that adds an image to the restored prompt appends media chunks
    restored.tokens      = server_tokens(best_tokens, prompt.tokens.has_mtmd);
    restored.checkpoints = std::move(checkpoints);
    const size_t n_ckpt  = restored.checkpoints.size();
    prompt = std::move(restored);

    entry & e = index[best->hash];
    touch_entry(e);
    n_hits++;

    SRV_INF("disk cache: hit - restored %u tokens (f_keep = %.3f, sim = %.3f, %zu checkpoints), %u hits\n",
            e.n_tokens, f_keep_best, sim_best, n_ckpt, e.hits);

    return true;
}

void server_disk_cache::erase_entry(uint64_t hash) {
    auto it = index.find(hash);
    if (it == index.end()) {
        return;
    }

    unlink(it->second.path.c_str());
    total_bytes -= it->second.file_bytes;
    const uint64_t ph = it->second.prefix_h;
    index.erase(it);

    // by_prefix is a multimap: siblings sharing the prefix keep their own pairs
    for (auto jt = by_prefix.lower_bound(ph); jt != by_prefix.end() && jt->first == ph;) {
        if (jt->second == hash) {
            jt = by_prefix.erase(jt);
        } else {
            ++jt;
        }
    }
}

void server_disk_cache::evict_lru(uint64_t bytes_needed) {
    const uint64_t budget = disk_budget_bytes();

    while ((!index.empty() || !foreign.empty()) && total_bytes + bytes_needed > budget) {
        auto victim = index.end();
        if (!index.empty()) {
            victim = std::min_element(index.begin(), index.end(),
                    [](const auto & a, const auto & b) { return a.second.last_used < b.second.last_used; });
        }
        auto fvictim = foreign.end();
        if (!foreign.empty()) {
            fvictim = std::min_element(foreign.begin(), foreign.end(),
                    [](const auto & a, const auto & b) { return a.second.last_used < b.second.last_used; });
        }

        if (fvictim != foreign.end() && (victim == index.end() || fvictim->second.last_used < victim->second.last_used)) {
            DISKC_LOG_WRN( "disk cache: budget reached, evicting foreign entry %s\n", fvictim->first.c_str());
            unlink(fvictim->second.path.c_str());
            total_bytes -= fvictim->second.file_bytes;
            foreign.erase(fvictim);
            continue;
        }

        DISKC_LOG_WRN( "disk cache: budget reached, evicting entry %016" PRIx64 " (%u tokens)\n",
                victim->second.hash, victim->second.n_tokens);
        erase_entry(victim->first);
    }
}

void server_disk_cache::janitor() {
    std::lock_guard<std::mutex> lock(mtx);

    const uint64_t now = now_unix();
    if (now - last_janitor < 60) {
        return;
    }

    // refresh the request-rate EMA (window since the last janitor run)
    const double dt = double(now - last_janitor);
    if (last_janitor > 0 && dt > 0) {
        const double rate = req_window_count / dt;
        req_rate_ema = req_rate_ema == 0.0 ? rate : 0.9 * req_rate_ema + 0.1 * rate;
    }
    req_window_count = 0;
    last_janitor     = now;

    const uint64_t ttl = ttl_seconds();

    for (auto it = index.begin(); it != index.end();) {
        if (ttl > 0 && now - it->second.last_used > ttl) {
            DISKC_LOG_INF( "disk cache: TTL expired (%zu s), dropping entry %016" PRIx64 "\n",
                    (size_t) ttl, it->second.hash);
            const uint64_t hash = it->second.hash;
            ++it;
            erase_entry(hash);
        } else {
            ++it;
        }
    }

    for (auto it = foreign.begin(); it != foreign.end();) {
        if (ttl > 0 && now - it->second.last_used > ttl) {
            DISKC_LOG_INF( "disk cache: TTL expired (%zu s), dropping foreign entry %s\n",
                    (size_t) ttl, it->first.c_str());
            unlink(it->second.path.c_str());
            total_bytes -= it->second.file_bytes;
            it = foreign.erase(it);
        } else {
            ++it;
        }
    }

    // budget enforcement also runs here: put_sync() alone cannot shrink the
    // cache when external files eat into the disk budget
    evict_lru(0);
}

void server_disk_cache::janitor_loop() {
    std::unique_lock<std::mutex> lock(mtx);
    for (;;) {
        if (cv_janitor.wait_for(lock, std::chrono::seconds(60), [&] { return stopping; })) {
            return; // stopping
        }
        lock.unlock();
        janitor(); // rate-limited internally to one sweep per 60 s
        lock.lock();
    }
}

void server_disk_cache::update() {
    janitor();
}
