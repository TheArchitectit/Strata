// src/museglimmer/muse_engine.cu - the Muse Glimmer 30B / 1.5-30B serve engine (strata-muse): the load and the
// exactness-checked one-token forward of muse_impl.cuh, one request at a time on the server's line protocol
// (GEN in; PP / T / DONE / ERR out, READY at start).  The K / V caches are half width, the longest common prefix of
// the previous conversation is kept (no re-prefill for the turn that follows it).  See src/museglimmer/muse_ref.cu
// for how the forward was checked against llama.cpp.
#include "strata/museglimmer/engine.hpp"

#include "strata/qwen35/sampling.hpp"

#include "muse_impl.cuh"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>

namespace strata::museglimmer {
namespace {

using strata::qwen35::Sampling;

/// Read stdin on its own thread so STOP can interrupt a prefill or a decode.
class Lines {
public:
    static std::shared_ptr<Lines> start() {
        auto lines = std::make_shared<Lines>();
        std::thread([lines] { lines->read(); }).detach();
        return lines;
    }
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] { return !q_.empty() || eof_; });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    /// STOP / QUIT without consuming a queued request (the engine runs one request at a time).
    bool poll_control(std::string& out) {
        std::lock_guard<std::mutex> lk(m_);
        if (q_.empty()) return false;
        if (q_.front() != "STOP" && q_.front() != "QUIT") return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

private:
    void read() {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            {
                std::lock_guard<std::mutex> lk(m_);
                q_.push_back(line);
            }
            cv_.notify_one();
        }
        eof_ = true;
        cv_.notify_all();
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    std::atomic<bool> eof_{false};
};

double ms_since(const std::chrono::steady_clock::time_point& t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

/// The qwen35 engine's sampler (src/qwen35/q36_engine.cu, sample()): penalties, greedy at temperature 0, else
/// top-k / min-p / top-p over the first 64 candidates, drawn with the request's seed.
int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    strata::qwen35::apply_penalties(lg, s, hist);
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

struct Request {
    int max_new = 1;
    Sampling smp;
    bool ignore_eos = false, cache_prompt = true;
    std::vector<int32_t> ids;
};

/// `GEN <max_new> [key=value ...] <id,id,...>`: the ids are the last field; the keys in between are the server's
/// sampling settings.  A key this engine does not have is ignored, so a server with more knobs does not lose the request.
bool parse_gen(const std::string& line, Request& r, std::string& err) {
    std::vector<std::string> f;
    for (std::size_t i = 0; i < line.size();) {
        while (i < line.size() && line[i] == ' ') ++i;
        const std::size_t s = i;
        while (i < line.size() && line[i] != ' ') ++i;
        if (i > s) f.emplace_back(line.substr(s, i - s));
    }
    if (f.size() < 3) { err = "GEN needs a token count and ids"; return false; }
    r.max_new = std::atoi(f[1].c_str());
    if (r.max_new < 1) { err = "GEN max_new must be at least 1"; return false; }
    bool penalties = false;
    for (std::size_t i = 2; i + 1 < f.size(); ++i) {
        const std::size_t eq = f[i].find('=');
        if (eq == std::string::npos) continue;
        const std::string k = f[i].substr(0, eq), v = f[i].substr(eq + 1);
        if (k == "temperature") r.smp.temperature = (float) std::atof(v.c_str());
        else if (k == "top_p") r.smp.top_p = (float) std::atof(v.c_str());
        else if (k == "top_k") r.smp.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.smp.min_p = (float) std::atof(v.c_str());
        else if (k == "penalty_repeat" || k == "repeat_penalty") { r.smp.repeat = (float) std::atof(v.c_str()); penalties = true; }
        else if (k == "penalty_freq" || k == "frequency_penalty") { r.smp.freq = (float) std::atof(v.c_str()); penalties = true; }
        else if (k == "penalty_present" || k == "presence_penalty") { r.smp.present = (float) std::atof(v.c_str()); penalties = true; }
        else if (k == "penalty_last_n") r.smp.last_n = std::atoi(v.c_str());
        else if (k == "ignore_eos") r.ignore_eos = v == "1";
        else if (k == "cache_prompt") r.cache_prompt = v != "0";
        else if (k == "seed") r.smp.seed = std::strtoull(v.c_str(), nullptr, 10);
    }
    if (penalties && r.smp.last_n == 0) r.smp.last_n = 64;   // a penalty with no window counts over nothing
    r.ids.clear();
    const std::string& last = f.back();
    for (std::size_t i = 0; i < last.size();) {
        const std::size_t c = last.find(',', i);
        const std::string t = last.substr(i, c == std::string::npos ? std::string::npos : c - i);
        if (!t.empty()) r.ids.push_back((std::int32_t) std::strtol(t.c_str(), nullptr, 10));
        if (c == std::string::npos) break;
        i = c + 1;
    }
    if (r.ids.empty()) { err = "GEN had no ids"; return false; }
    if (r.smp.top_p <= 0.0f) r.smp.top_p = 1.0f;
    return true;
}

int serve(const Model& m, const State& state0, int chunk) {
    State s = state0;
    std::printf("READY %d stop\n", s.ctx);
    std::fflush(stdout);
    auto in = Lines::start();
    // The token sequence whose K / V the cache holds (fed positions 0 .. s.pos-1).  The next request continues from the
    // longest common prefix, so the turn after a reply does not prefill the whole conversation again.
    std::vector<int32_t> cached;
    std::string line;
    std::vector<float> lg((size_t) m.n_vocab);
    while (in->next(line)) {
        if (line.empty()) continue;
        if (line == "QUIT") return 0;
        if (line == "STOP") continue;
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR this engine serves GEN, STOP and QUIT only (got: %.64s)\n", line.c_str());
            std::fflush(stdout);
            continue;
        }
        Request r;
        std::string err;
        if (!parse_gen(line, r, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        bool bad = false;
        for (int32_t id : r.ids) bad = bad || id < 0 || id >= m.n_vocab;
        if (bad) {
            std::printf("ERR token outside vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        if ((int64_t) r.ids.size() + r.max_new > s.ctx) {
            std::printf("ERR the prompt and its %d new tokens need %d of %d context positions\n", r.max_new,
                        (int) r.ids.size() + r.max_new, s.ctx);
            std::fflush(stdout);
            continue;
        }

        std::size_t reuse = 0;
        if (r.cache_prompt)
            while (reuse < cached.size() && reuse < r.ids.size() && cached[reuse] == r.ids[reuse]) ++reuse;
        if (reuse >= r.ids.size()) reuse = r.ids.size() - 1;   // the last prompt token must be fed to give the logits
        s.pos = (int) reuse;
        cached.resize(reuse);

        const auto t_prompt = std::chrono::steady_clock::now();
        double prompt_ms = 0.0;
        const char* finish = "length";
        long long produced = 0;
        bool quit = false;
        auto control = [&] {
            std::string ctl;
            bool stop = false;
            while (in->poll_control(ctl)) {
                stop = true;
                if (ctl == "QUIT") quit = true;
            }
            return stop;
        };
        std::vector<int32_t> hist;
        hist.reserve(r.ids.size() + (size_t) r.max_new);
        hist.insert(hist.end(), r.ids.begin(), r.ids.end());
        std::mt19937_64 rng(r.smp.seed);

        // the prompt, in chunks; the last row of the last chunk is the only one that pays for the output projection
        std::size_t done = reuse;
        while (done < r.ids.size()) {
            if (control()) { finish = "cancel"; break; }
            const std::size_t end = std::min(r.ids.size(), done + (std::size_t) chunk);
            for (; done < end; ++done) {
                forward(m, s, r.ids[done], done + 1 == r.ids.size());
                cached.push_back(r.ids[done]);
            }
            const double elapsed_ms = ms_since(t_prompt);
            std::printf("PP %zu %zu %.0f %.1f\n", done, r.ids.size(), elapsed_ms,
                        1000.0 * (double) (done - reuse) / std::max(1.0, elapsed_ms));
            std::fflush(stdout);
        }
        if (std::strcmp(finish, "cancel") != 0 && !quit) {
            while (produced < r.max_new) {
                if (control()) { finish = "cancel"; break; }
                CK(cudaMemcpy(lg.data(), s.logits, lg.size() * 4, cudaMemcpyDeviceToHost));
                for (float v : lg)
                    if (!std::isfinite(v)) { finish = "nonfinite"; break; }
                if (std::strcmp(finish, "nonfinite") == 0) break;
                const int64_t id = sample(lg, r.smp, hist, rng);
                if (produced == 0) prompt_ms = ms_since(t_prompt);
                std::printf("T %d\n", (int) id);
                std::fflush(stdout);
                ++produced;
                hist.push_back((int32_t) id);
                if (id == m.eos && !r.ignore_eos) { finish = "stop"; break; }
                forward(m, s, (int) id);
                cached.push_back((int32_t) id);
            }
        }
        const double total_ms = ms_since(t_prompt);
        std::printf("DONE %lld %d %.1f %.1f %s 0 0 0\n", produced, (int) r.ids.size(), prompt_ms,
                    total_ms - prompt_ms, finish);
        std::fflush(stdout);
        // the cache holds what was fed; a non-finite row leaves nothing a later turn may trust
        if (std::strcmp(finish, "nonfinite") == 0 || quit) cached.clear();
        if (quit) return 0;
    }
    return 0;
}

}  // namespace

int run(int argc, char** argv) {
    std::string model_path, tokens_s;
    int n_gen = 64, ctx = 8192, chunk = 512, tier_hot = -1;
    bool serve_mode = false, kv16 = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-muse: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model" || a == "--native") model_path = next();
        else if (a == "--serve") serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--max-new") n_gen = std::atoi(next().c_str());
        else if (a == "--tokens") tokens_s = next();
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--chunk" || a == "--prefill") {
            const std::string v = next();
            chunk = v == "auto" ? 512 : std::atoi(v.c_str());
        } else if (a == "--gpu") (void) next();   // applied by strata before the switch (CUDA_VISIBLE_DEVICES)
        else if (a == "--tier-hot") tier_hot = std::atoi(next().c_str());
        else if (a == "--greedy") {}              // --tokens decodes greedily here anyway
        else if (a == "--kv" || a.rfind("--kv=", 0) == 0) {
            const std::string v = a == "--kv" ? next() : a.substr(5);
            if (v == "fp32" || v == "f32") kv16 = false;
            else if (v == "fp16" || v == "f16" || v == "half") kv16 = true;
            else {
                std::fprintf(stderr, "strata-muse: --kv takes fp32 or fp16 (not %s)\n", v.c_str());
                return 2;
            }
        } else if (serve_mode && a.rfind("--", 0) == 0) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said and skipped
            // (with its value), not fatal
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "strata-muse: ignoring %s%s%s (not an option of this engine)\n", a.c_str(),
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr, "usage: strata-muse --model GGUF [--max-context 8192] [--kv fp16|fp32] "
                                 "[--tier-hot N] [--chunk 512]\n       (--serve | --tokens IDS [--n 64])\n");
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "strata-muse: --model is required\n");
        return 2;
    }
    if (ctx < 256 || chunk < 1) {
        std::fprintf(stderr, "strata-muse: bad --max-context / --chunk\n");
        return 2;
    }
    Model m;
    std::string err;
    if (!load(model_path, m, err, tier_hot)) {
        std::fprintf(stderr, "strata-muse: %s\n", err.c_str());
        return 1;
    }
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    size_t kv_bytes = 0;
    for (int64_t l = 0; l < m.n_layers; ++l) {
        const bool full = m.swa_layer.empty() ? (l % 4) == 3 : !m.swa_layer[(size_t) l];
        const int ring = full || m.swa <= 0 ? 0 : (int) std::min<int64_t>(ctx, m.swa);
        kv_bytes += 2 * (size_t) m.n_head_kv * (size_t) (ring ? ring : ctx) * (size_t) m.head_dim * (kv16 ? 2 : 4);
    }
    if (kv_bytes + (size_t) (256 << 20) > free_b) {
        std::fprintf(stderr,
                     "strata-muse: the model leaves %.2f GiB free and the %s K / V caches at %d positions need "
                     "%.2f GiB: lower --max-context\n",
                     (double) free_b / (1 << 30), kv16 ? "fp16" : "fp32", ctx, (double) kv_bytes / (1 << 30));
        return 1;
    }
    State s;
    s.ctx = ctx;
    s.kv16 = kv16;
    init_state(m, s);
    CK(cudaMemGetInfo(&free_b, &total_b));
    std::fprintf(stderr, "strata-muse: ready: %s K / V at %d positions, %.2f GiB free of %.2f GiB\n",
                 kv16 ? "fp16" : "fp32", ctx, (double) free_b / (1 << 30), (double) total_b / (1 << 30));
    if (serve_mode) return serve(m, s, chunk);

    std::vector<int> ids = parse_ids(tokens_s);
    if (ids.empty()) ids = {200000};
    std::vector<float> lg((size_t) m.n_vocab);
    std::mt19937_64 rng(0);
    for (size_t i = 0; i < ids.size() && s.pos < s.ctx; ++i) forward(m, s, ids[i], i + 1 == ids.size());
    std::vector<int> gen;
    const auto t_dec = std::chrono::steady_clock::now();
    for (int g = 0; g < n_gen && s.pos < s.ctx; ++g) {
        CK(cudaMemcpy(lg.data(), s.logits, lg.size() * 4, cudaMemcpyDeviceToHost));
        const int best = (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
        gen.push_back(best);
        forward(m, s, best);
    }
    const double dec_ms = ms_since(t_dec);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\ndecoded %zu tokens, %.2f t/s\n", gen.size(), 1000.0 * (double) gen.size() / std::max(1.0, dec_ms));
    return 0;
}

}  // namespace strata::museglimmer
