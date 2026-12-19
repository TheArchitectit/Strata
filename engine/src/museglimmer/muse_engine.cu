// src/museglimmer/muse_engine.cu - the Muse Glimmer 30B / 1.5-30B serve engine (strata-muse): the load and the
// exactness-checked one-token forward of muse_impl.cuh, one request at a time on the server's line protocol
// (GEN in; PP / T / DONE / ERR out, READY at start).  The K / V caches are half width, the longest common prefix of
// the previous conversation is kept (no re-prefill for the turn that follows it).  See src/museglimmer/muse_ref.cu
// for how the forward was checked against llama.cpp.
#include "strata/museglimmer/engine.hpp"

#include "strata/qwen35/sampling.hpp"

#include "muse_impl.cuh"

#include <atomic>
#include <filesystem>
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

/// A JSON string literal, escaped (tokens carry quotes, backslashes and control bytes).
std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (const unsigned char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", c);
                o += b;
            } else {
                o += (char) c;
            }
        }
    }
    return o + "\"";
}

bool write_file(const std::string& path, const std::string& body, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "cannot write " + path;
        return false;
    }
    const bool ok = std::fwrite(body.data(), 1, body.size(), f) == body.size();
    std::fclose(f);
    if (!ok) err = "short write to " + path;
    return ok;
}

/// The tokenizer facts of the pack's metadata, read whole (the shared GGUF reader samples big string arrays).
struct TokMeta {
    std::string pre, tmpl;
    std::vector<std::string> tokens, merges;
    std::vector<int64_t> types;
    int64_t bos = -1, eos = -1;
};

/// A forward-only reader over a GGUF file's metadata header.
struct Cur {
    FILE* f;
    bool bad = false;
    template <class T> T rd() {
        T v{};
        if (std::fread(&v, 1, sizeof v, f) != sizeof v) bad = true;
        return v;
    }
    std::string str() {
        const uint64_t n = rd<uint64_t>();
        if (bad || n > (1u << 26)) {
            bad = true;
            return {};
        }
        std::string s((size_t) n, '\0');
        if (n && std::fread(&s[0], 1, (size_t) n, f) != n) bad = true;
        return s;
    }
    void skip(uint64_t n) {
        if (std::fseek(f, (long) n, SEEK_CUR) != 0) bad = true;
    }
};

bool read_tokenizer_meta(const std::string& path, TokMeta& t, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    Cur c{f};
    char magic[4];
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fclose(f);
        err = path + " is not a GGUF file";
        return false;
    }
    (void) c.rd<uint32_t>();
    (void) c.rd<uint64_t>();
    const uint64_t nkv = c.rd<uint64_t>();
    auto value_size = [](uint32_t ty) -> uint64_t {
        switch (ty) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;   // string / array: walked, not skipped
        }
    };
    for (uint64_t i = 0; i < nkv && !c.bad; ++i) {
        const std::string k = c.str();
        const uint32_t ty = c.rd<uint32_t>();
        if (ty == 9) {
            const uint32_t et = c.rd<uint32_t>();
            const uint64_t n = c.rd<uint64_t>();
            const bool want_tok = k == "tokenizer.ggml.tokens", want_mrg = k == "tokenizer.ggml.merges",
                       want_ty = k == "tokenizer.ggml.token_type";
            if (want_tok || want_mrg) {
                for (uint64_t j = 0; j < n && !c.bad; ++j) {
                    std::string s = c.str();
                    if (want_tok) t.tokens.push_back(std::move(s));
                    else t.merges.push_back(std::move(s));
                }
            } else if (want_ty) {
                for (uint64_t j = 0; j < n && !c.bad; ++j) t.types.push_back((int64_t) c.rd<uint32_t>());
            } else if (et == 8) {
                for (uint64_t j = 0; j < n && !c.bad; ++j) (void) c.str();
            } else {
                c.skip(n * value_size(et));
            }
        } else if (ty == 8) {
            std::string s = c.str();
            if (k == "tokenizer.ggml.pre") t.pre = std::move(s);
            else if (k == "tokenizer.chat_template") t.tmpl = std::move(s);
        } else if (ty == 4 || ty == 5 || ty == 10 || ty == 11) {
            const int64_t v = (ty == 4) ? (int64_t) c.rd<uint32_t>() : ty == 5 ? (int64_t) c.rd<int32_t>()
                               : ty == 10                       ? (int64_t) c.rd<uint64_t>()
                                                                : c.rd<int64_t>();
            if (k == "tokenizer.ggml.bos_token_id") t.bos = v;
            else if (k == "tokenizer.ggml.eos_token_id") t.eos = v;
        } else if (value_size(ty)) {
            c.skip(value_size(ty));
        } else {
            err = "unsupported metadata value type for " + k;
            std::fclose(f);
            return false;
        }
    }
    std::fclose(f);
    if (c.bad) {
        err = "truncated metadata in " + path;
        return false;
    }
    return true;
}

/// `--export-tokenizer MODEL.gguf DIR`: the pack's own tokenizer metadata as serve reads it (vocab.json, merges.txt,
/// token_type.json, tokenizer.json, chat_template.jinja).
int export_tokenizer(const std::string& path, const std::string& dir) {
    std::string err;
    TokMeta t;
    if (!read_tokenizer_meta(path, t, err) || t.tokens.empty()) {
        std::fprintf(stderr, "strata-muse: %s\n", (err.empty() ? "no tokenizer.ggml.tokens" : err).c_str());
        return 1;
    }
    std::string vocab = "{", types = "[";
    for (size_t i = 0; i < t.tokens.size(); ++i) {
        if (i) vocab += ',';
        vocab += json_str(t.tokens[i]) + ":" + std::to_string(i);
    }
    vocab += "}";
    for (size_t i = 0; i < t.types.size(); ++i) types += (i ? "," : "") + std::to_string(t.types[i]);
    types += "]";
    std::string merges;
    for (const std::string& m : t.merges) merges += m + "\n";
    const std::string cfg = "{\n \"model\": \"gpt2\",\n \"pre\": " + json_str(t.pre.empty() ? "gpt2" : t.pre) +
                            ",\n \"vocab_size\": " + std::to_string(t.tokens.size()) +
                            ",\n \"n_merges\": " + std::to_string(t.merges.size()) +
                            ",\n \"special_ids\": {" +
                            (t.bos >= 0 ? "\"bos\":" + std::to_string(t.bos) : "") +
                            (t.bos >= 0 && t.eos >= 0 ? "," : "") +
                            (t.eos >= 0 ? "\"eos\":" + std::to_string(t.eos) : "") +
                            "},\n \"add_bos_token\": false,\n \"source\": " +
                            json_str("Muse Glimmer GGUF metadata") + "\n}\n";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (!write_file(dir + "/vocab.json", vocab, err) || !write_file(dir + "/merges.txt", merges, err) ||
        !write_file(dir + "/token_type.json", types, err) || !write_file(dir + "/tokenizer.json", cfg, err) ||
        (!t.tmpl.empty() && !write_file(dir + "/chat_template.jinja", t.tmpl, err))) {
        std::fprintf(stderr, "strata-muse: %s\n", err.c_str());
        return 1;
    }
    std::printf("wrote %s: vocab %zu, merges %zu, token types %zu, template %zu bytes\n", dir.c_str(),
                t.tokens.size(), t.merges.size(), t.types.size(), t.tmpl.size());
    return 0;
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
            forward_batch(m, s, r.ids.data() + done, (int) (end - done), end == r.ids.size());
            for (; done < end; ++done) cached.push_back(r.ids[done]);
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
        if (a == "--export-tokenizer") {
            const std::string path = next();
            const std::string dir = next();
            return export_tokenizer(path, dir);
        }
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
    init_state(m, s, chunk);
    CK(cudaMemGetInfo(&free_b, &total_b));
    std::fprintf(stderr, "strata-muse: ready: %s K / V at %d positions, %.2f GiB free of %.2f GiB\n",
                 kv16 ? "fp16" : "fp32", ctx, (double) free_b / (1 << 30), (double) total_b / (1 << 30));
    if (serve_mode) return serve(m, s, chunk);
    if (std::getenv("MUSE_GBENCH")) {
        std::vector<int> nts = {1, 16, 64, 256};
        std::vector<float> zero((size_t) m.n_ff, 0.02f);
        CK(cudaMemcpy(s.hb, zero.data(), (size_t) m.n_ff * 4, cudaMemcpyHostToDevice));
        for (const char* tn : {"blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_q.weight",
                               "output.weight"}) {
            const Tensor& w = m.W(tn);
            float* ydst = std::string(tn) == "output.weight" ? s.logits : s.fg;
            for (int nt : nts) {
                if (std::string(tn) == "output.weight" && nt > 1) continue;   // n_vocab rows do not fit the bench buffer
                const int it = nt == 1 ? 40 : 12;
                gemm_rows(w, s.hb, nt == 1 ? ydst : s.fgb, nt);
                CK(cudaDeviceSynchronize());
                cudaEvent_t a, b;
                cudaEventCreate(&a);
                cudaEventCreate(&b);
                cudaEventRecord(a);
                for (int i = 0; i < it; ++i) gemm_rows(w, s.hb, nt == 1 ? ydst : s.fgb, nt);
                cudaEventRecord(b);
                cudaEventSynchronize(b);
                float ms = 0;
                cudaEventElapsedTime(&ms, a, b);
                ms /= (float) it;
                const double gb = (double) w.bytes() * ((nt + kGemvT - 1) / kGemvT) / (1 << 30);
                std::fprintf(stderr, "gbn %-22s nt=%3d %7.2f ms  %6.1f GB/s weight\n", tn, nt, ms, gb / (ms / 1e3));
            }
        }
        for (const char* tn : {"blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_output.weight",
                               "blk.0.attn_q.weight"}) {
            const Tensor& w = m.W(tn);
            float* ydst = std::string(tn) == "output.weight" ? s.logits : s.fg;
            gemv_rows(w, s.hb, ydst);
            CK(cudaDeviceSynchronize());
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            cudaEventRecord(a);
            for (int i = 0; i < 60; ++i) gemv_rows(w, s.hb, ydst);
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            ms /= 60.f;
            std::fprintf(stderr, "gbv %-22s %7.3f ms  %6.1f GB/s weight\n", tn, ms, (double) w.bytes() / (1 << 30) / (ms / 1e3));
        }
        return 0;
    }

    std::vector<int> ids = parse_ids(tokens_s);
    if (ids.empty()) ids = {200000};
    std::vector<float> lg((size_t) m.n_vocab);
    std::mt19937_64 rng(0);
    {
        std::size_t i = 0;
        while (i < ids.size() && s.pos < s.ctx) {
            const std::size_t n = std::min(ids.size() - i, std::min((std::size_t) chunk, (std::size_t) (s.ctx - s.pos)));
            forward_batch(m, s, ids.data() + i, (int) n, i + n == ids.size());
            i += n;
        }
    }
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
