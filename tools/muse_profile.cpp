#include "../src/net.h"
#include "../src/brain.h"
#include "../src/tokenizer.h"
#include <numeric>

int main(int argc, char** argv) try {
    if(argc != 2) return 2;
    auto owner = std::make_unique<GpuModel>();
    auto& g = *owner;
    g.contextLimit = 4096;
    if(!g.load(argv[1], 4) || !g.muse) {
        std::cerr << g.problem;
        return 1;
    }
    Tokenizer tok;
    std::string error;
    if(!tok.load(g.file, error)) {
        std::cerr << error;
        return 1;
    }
    auto prompt = tok.encode("<|start|>user<|message|>Crea un HTML completo en espanol para una cafeteria llamada Luna. Fondo oscuro, titulo, "
                             "dos cafes con precios y un boton para reservar por correo. CSS integrado. Menos de 100 palabras. Devuelve solo "
                             "HTML sin Markdown.<|eot|><|start|>assistant to=user<|message|>",
                             true);
    using Clock = std::chrono::steady_clock;
    auto run = [&](const std::vector<int>& ids, bool all = false) {
        std::vector<int> positions(ids.size());
        std::iota(positions.begin(), positions.end(), int(g.tokens.size()));
        auto result = all ? g.forwardAll(ids, positions) : g.forward(ids, positions);
        if(result.empty()) throw std::runtime_error(g.problem);
        return result;
    };
    auto best = [](auto a, auto b) { return int(std::max_element(a, b) - a); };
    auto warm = Clock::now();
    int steps = 0;
    do {
        g.reset();
        auto scores = run(prompt);
        for(int j = 0; j < 220; j++) {
            int id = best(scores.begin(), scores.end());
            if(tok.isStop(id)) break;
            scores = run({id});
            steps++;
        }
    } while(g.since(warm) < 31000);
    std::cout << "warm " << g.since(warm) << " ms " << steps << std::endl;
    g.reset();
    auto t = Clock::now();
    auto scores = run(prompt);
    double pre = g.since(t);
    int anchor = best(scores.begin(), scores.end());
    auto start = Clock::now();
    int generated = 0, rounds = 0;
    double draft = 0, verify = 0, commit = 0;
    auto suffixMatch = [&](int anchor, int count) {
        std::vector<int> out;
        int total = (int)g.tokens.size();
        int start = std::max(0, total - 4096);
        int bestLen = 0, bestPos = -1;
        for(int i = start; i < total - 1; i++) {
            if(g.tokens[i] != anchor) continue;
            int len = 1;
            while(len < 16 && i - len >= start && total - len >= 0 && g.tokens[i - len] == g.tokens[total - len]) len++;
            if(len >= 5 && len > bestLen) {
                bestLen = len;
                bestPos = i;
            }
        }
        if(bestPos >= 0) {
            for(int j = 1; j <= count && bestPos + j < total; j++) out.push_back(g.tokens[bestPos + j]);
        }
        return out;
    };
    while(generated < 320 && !tok.isStop(anchor)) {
        if(!g.museFlash) {
            scores = run({anchor});
            anchor = best(scores.begin(), scores.end());
            generated++;
            continue;
        }
        t = Clock::now();
        auto ids = suffixMatch(anchor, 15);
        if(ids.size() < 4) ids = g.musePropose(anchor, 15);
        if(ids.size() < 15) {
            auto pad = g.musePropose(anchor, 15);
            if(pad.size() != 15) return 3;
            ids.insert(ids.end(), pad.begin() + ids.size(), pad.end());
        }
        ids.insert(ids.begin(), anchor);
        draft += g.since(t);
        t = Clock::now();
        if(!g.markRows(16)) return 4;
        auto winners = museVerifyGreedy(g, ids);
        if(winners.size() != ids.size()) throw std::runtime_error(g.problem);
        verify += g.since(t);
        t = Clock::now();
        int kept = 0;
        do {
            anchor = winners[kept];
            kept++;
        } while(kept < 16 && ids[kept] == anchor && !tok.isStop(anchor));
        ids.resize(kept);
        if(!g.commitRows(ids)) return 5;
        commit += g.since(t);
        generated += kept;
        rounds++;
    }
    std::cout << "decode " << 1000 * generated / g.since(start) << " prefill " << 1000 * prompt.size() / pre << " out " << generated
              << " rounds " << rounds << " draft " << draft << " verify " << verify << " select+commit " << commit << std::endl;
    auto lib = GetModuleHandleA("nvcuda.dll");
    auto attr = (int (*)(int*, int, void*))GetProcAddress(lib, "cuFuncGetAttribute");
    auto occ = (int (*)(int*, void*, int, size_t))GetProcAddress(lib, "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    std::set<std::string> seen;
    for(int count : {1, 16, 59, 512, -1}) {
        if(count < 0 && !g.museFlash) continue;
        g.reset();
        run(prompt);
        std::vector<int> ids(count > 0 ? count : 1, 100);
        auto work = [&] {
            g.tokens.resize(prompt.size());
            if(count < 0)
                g.musePropose(100, 15);
            else
                run(ids, count == 16);
        };
        work();
        double wall = 0;
        int repeats = count >= 59 ? 2 : 5;
        for(int i = 0; i < repeats; i++) {
            t = Clock::now();
            work();
            wall += g.since(t);
        }
        std::cout << "fixed prefix " << prompt.size() << " tokens" << std::endl;
        g.profile = true;
        work();
        g.markUsed = 0;
        std::map<std::string, double> times;
        for(int i = 0; i < repeats; i++) {
            work();
            for(size_t j = 0; j < g.markUsed; j++) {
                auto& mark = g.marks[j];
                float ms = 0;
                if(cudaQueue().eventElapsed(&ms, mark.second.first, mark.second.second)) return 6;
                times[mark.first] += ms / repeats;
                auto name = mark.first.substr(mark.first.rfind(' ') + 1);
                if(attr && occ && seen.insert(name).second) {
                    void* fn = kernelFunction(g.module, name.c_str());
                    int regs = 0, local = 0, blocks = 0;
                    int threads = name == "musePrepare" ? 64 : name == "museChoose" ? 512 : 256;
                    if(!attr(&regs, 4, fn) && !attr(&local, 3, fn) && !occ(&blocks, fn, threads, 0))
                        std::cout << "resource " << name << " regs " << regs << " local " << local << " resident_threads " << blocks * threads
                                  << "\n";
                }
            }
            g.markUsed = 0;
        }
        g.profile = false;
        std::cout << "case " << count << " wall " << wall / repeats << std::endl;
        for(auto& item : times)
            std::cout << "kernel " << item.first << " " << item.second << "\n";
        std::cout << std::flush;
    }
} catch(const std::exception& e) {
    std::cerr << "EXCEPTION: " << e.what() << std::endl;
    return 9;
}
