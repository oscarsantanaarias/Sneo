// revisa el arbol de Muse: los puntajes de cada rama deben ser los mismos que leyendo la rama en linea recta
#include "../src/net.h"
#include "../src/brain.h"
#include "../src/tokenizer.h"
#include "../src/drafttree.h"
#include <numeric>

int main(int argc, char** argv) try {
    auto owner = std::make_unique<GpuModel>();
    auto& g = *owner;
    int extra = getenv("SNEO_LONG") ? atoi(getenv("SNEO_LONG")) : 0; // palabras de relleno para medir con contexto largo
    g.contextLimit = extra + 4096;
    if(argc != 2 || !g.load(argv[1], 32) || !g.museFlash) {
        std::cerr << "no carga: " << g.problem;
        return 1;
    }
    Tokenizer tok;
    std::string error;
    if(!tok.load(g.file, error)) return 1;
    auto prompt = tok.encode("<|start|>user<|message|>Tell me a short story about a lighthouse keeper.<|eot|><|start|>assistant to=user<|message|>", true);
    const size_t vocab = 202048;
    auto run = [&](const std::vector<int>& ids, bool all) {
        std::vector<int> positions(ids.size());
        std::iota(positions.begin(), positions.end(), int(g.tokens.size()));
        auto result = all ? g.forwardAll(ids, positions) : g.forward(ids, positions);
        if(result.empty()) throw std::runtime_error(g.problem);
        return result;
    };
    auto best = [&](const float* a) { return int(std::max_element(a, a + vocab) - a); };
    std::mt19937_64 random(7);
    DraftPlanner planner;
    double treeWorst = 0, chainWorst = 0, keepWorst = 0, treeSum = 0, chainSum = 0;
    int shortBad = 0, leanMiss = 0, leanAll = 0, leanTop = 0;
    double draftWorst = 0;
    int sameFirst = 0, firsts = 0;
    int flips = 0, chainFlips = 0, rows = 0, keeps = 0;
    auto compare = [&](const float* a, const float* b, double& worst, double& sum, int& flip) {
        double most = 0;
        int top = best(b);
        for(size_t i = 0; i < vocab; i++) if(b[i] > b[top] - 6) most = std::max(most, (double)std::fabs(a[i] - b[i]));
        worst = std::max(worst, most);
        sum += most;
        flip += best(a) != top;
    };
    for(int i = 0; i < extra; i += 128) {
        std::vector<int> fill(128);
        for(int& id : fill) id = 1000 + int(random() % 50000);
        run(fill, false);
    }
    auto scores = run(prompt, false);
    int anchor = best(scores.data());
    for(int round = 0; round < 12; round++) {
        size_t base = g.tokens.size();
        if(!g.museLattice(anchor)) throw std::runtime_error("sin borrador " + g.problem);
        std::array<float, 3> grow = {0, 0, round % 2 ? 0.f : 9.f};
        auto tree = planner.build(anchor, g.museIds.data(), g.museScores.data(), 1.0, round % 3 ? 32 : 16, grow, random);
        std::vector<int> ids, positions, depths, masks;
        for(size_t i = 0; i < tree.nodes.size(); i++) {
            auto& node = tree.nodes[i];
            ids.push_back(node.id);
            depths.push_back(node.depth);
            positions.push_back(int(base) + node.depth);
            masks.push_back(int((node.parent < 0 ? 0u : (unsigned)masks[node.parent]) | (1u << i)));
        }
        auto readTree = [&] {
            if(!g.markRows((int)ids.size())) throw std::runtime_error("markRows");
            g.museDepths = depths;
            g.museMasks = masks;
            auto out = g.forwardAll(ids, positions);
            g.museDepths.clear();
            if(out.empty()) throw std::runtime_error(g.problem);
            return out;
        };
        // la lista corta tiene que ser la misma que sale de ordenar la fila entera
        g.shortlist = 64;
        auto brief = readTree();
        g.shortlist = 0;
        g.tokens.resize(base);
        auto branched = readTree();
        for(size_t r = 0; r < ids.size(); r++) {
            std::vector<float> all(branched.begin() + r * vocab, branched.begin() + (r + 1) * vocab), sorted = all;
            std::partial_sort(sorted.begin(), sorted.begin() + 64, sorted.end(), std::greater<float>());
            for(int k = 0; k < 64; k++) {
                int id;
                memcpy(&id, &brief[r * 128 + 64 + k], 4);
                if(brief[r * 128 + k] != sorted[k] || id < 0 || id >= (int)vocab || all[id] != sorted[k]) shortBad++;
            }
        }
        // el camino mas largo, para probar tambien lo que queda guardado en el contexto
        int deep = (int)ids.size() - 1;
        std::vector<int> path, words;
        for(int i = deep; i >= 0; i = tree.nodes[i].parent) path.insert(path.begin(), i);
        for(int i : path) words.push_back(ids[i]);
        if(!g.museKeep(path)) throw std::runtime_error("museKeep");
        int probe = best(branched.data() + deep * vocab);
        // el borrador tambien tiene que adivinar lo mismo tras un arbol que tras leer palabra por palabra
        if(!g.museLattice(probe)) throw std::runtime_error("sin borrador " + g.problem);
        auto guesses = g.museIds;
        auto marks = g.museScores;
        // los mismos candidatos leyendo la salida entera
        if(g.museLean) {
            uint64_t table = g.museLean;
            bool graphs = g.useGraphs;
            g.museLean = 0;
            g.useGraphs = false;
            if(!g.museLattice(probe)) throw std::runtime_error("sin borrador " + g.problem);
            g.museLean = table;
            g.useGraphs = graphs;
            for(int r = 0; r < 15; r++) for(int k = 0; k < 16; k++) {
                bool there = std::find(guesses.begin() + r * 16, guesses.begin() + r * 16 + 16, g.museIds[r * 16 + k]) != guesses.begin() + r * 16 + 16;
                leanAll++;
                if(!there) leanMiss++;
                if(!there && k < 4) leanTop++;
            }
        }
        auto after = run({probe}, false);

        g.tokens.resize(base);
        auto line = run(words, true);
        g.tokens.resize(base);
        std::vector<float> single;
        for(size_t i = 0; i < words.size(); i++) {
            auto one = run({words[i]}, false);
            compare(branched.data() + path[i] * vocab, one.data(), treeWorst, treeSum, flips);
            compare(line.data() + i * vocab, one.data(), chainWorst, chainSum, chainFlips);
            rows++;
        }
        double ignored = 0;
        if(!g.museLattice(probe)) throw std::runtime_error("sin borrador " + g.problem);
        for(int r = 0; r < 15; r++) {
            sameFirst += guesses[r * 16] == g.museIds[r * 16];
            firsts++;
            if(r == 0) for(int k = 0; k < 16; k++) if(guesses[k] == g.museIds[k]) draftWorst = std::max(draftWorst, (double)std::fabs(marks[k] - g.museScores[k]));
        }
        auto clean = run({probe}, false);
        compare(after.data(), clean.data(), keepWorst, ignored, keeps);
        std::cout << "vuelta " << round << " nodos " << ids.size() << " camino " << path.size() << " ultimo " << path.back() << std::endl;
        // sigue por el texto del modelo
        g.tokens.resize(base);
        scores = run({anchor}, false);
        for(int j = 0; j < 9; j++) scores = run({best(scores.data())}, false);
        anchor = best(scores.data());
        if(round == 11) {
            base = g.tokens.size();
            for(size_t i = 0; i < ids.size(); i++) positions[i] = int(base) + depths[i];
            g.shortlist = 64;
            for(int j = 0; j < 20; j++) { readTree(); g.tokens.resize(base); }
            auto t = std::chrono::steady_clock::now();
            for(int j = 0; j < 20; j++) { readTree(); g.tokens.resize(base); }
            std::cout << "arbol de " << ids.size() << ": " << g.since(t) / 20 << " ms" << std::endl;
            for(int size : {8, 16}) {
                ids.resize(size); depths.resize(size); masks.resize(size); positions.resize(size);
                if(size == 16) break;
            }
        }
    }
    std::cout << "filas " << rows << "\narbol contra una a una: peor " << treeWorst << " media " << treeSum / rows << " cambia la primera " << flips
              << "\nlinea contra una a una: peor " << chainWorst << " media " << chainSum / rows << " cambia la primera " << chainFlips
              << "\ndespues de guardar el camino: peor " << keepWorst << " cambia " << keeps << "\nborrador tras el arbol: peor " << draftWorst << " misma primera " << sameFirst << " de " << firsts << std::endl;
    std::cout << "candidatos que faltan al leer una parte: " << leanMiss << " de " << leanAll << ", entre los 4 primeros " << leanTop << "\nlista corta distinta: " << shortBad << std::endl;
    // tiempos por kernel con 16 filas
    size_t base = g.tokens.size();
    std::vector<int> ids(16, 100), depths(16), masks(16), positions(16);
    for(int i = 0; i < 16; i++) { depths[i] = i; masks[i] = (1 << (i + 1)) - 1; positions[i] = int(base) + i; }
    auto work = [&](bool draft) {
        g.tokens.resize(base);
        if(draft) { g.museLattice(100); return; }
        g.markRows(16);
        g.museDepths = depths;
        g.museMasks = masks;
        g.forwardAll(ids, positions);
        g.museDepths.clear();
    };
    for(bool draft : {false, true}) {
        for(int i = 0; i < 20; i++) work(draft);
        auto t = std::chrono::steady_clock::now();
        for(int i = 0; i < 20; i++) work(draft);
        std::cout << (draft ? "borrador " : "revisar 16 ") << g.since(t) / 20 << " ms" << std::endl;
        g.profile = true;
        work(draft);
        std::map<std::string, double> times;
        for(int i = 0; i < 5; i++) {
            g.markUsed = 0;
            work(draft);
            for(size_t j = 0; j < g.markUsed; j++) {
                float ms = 0;
                if(cudaQueue().eventElapsed(&ms, g.marks[j].second.first, g.marks[j].second.second)) return 6;
                times[g.marks[j].first] += ms / 5;
            }
        }
        g.markUsed = 0;
        g.profile = false;
        double all = 0;
        for(auto& item : times) { std::cout << "  " << item.first << " " << item.second << "\n"; all += item.second; }
        std::cout << "  suma " << all << std::endl;
    }
} catch(const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << std::endl;
    return 9;
}
