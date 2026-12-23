#pragma once
#include <array>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include "draftodds.h"

// arbol de borradores: en vez de una sola linea se revisan varias continuaciones en la misma pasada
// en cada nodo un hijo se sortea con la probabilidad del borrador y se acepta con min(1, modelo / borrador)
// los demas hijos son fijos y solo siguen si el modelo los elige, asi el texto sale con la misma probabilidad que sin borrador
struct DraftNode {
    int id = 0;
    int parent = -1;
    int depth = 0;
    int drawn = -1;
    float chance = 1;
    std::vector<std::pair<int, double>> odds;
};

struct DraftTree {
    std::vector<DraftNode> nodes;

    int find(int from, int id) const {
        for(int i = from + 1; i < (int)nodes.size(); i++){
            if(nodes[i].parent == from && nodes[i].id == id) return i;
        }
        return -1;
    }
};

// donde aparecio antes cada pareja de palabras, para adivinar lo que se repite del texto
struct DraftEcho {
    static constexpr int REACH = 24;
    std::unordered_map<uint64_t, std::vector<int>> places;
    std::vector<int> text;

    static uint64_t pairOf(int a, int b) { return (uint64_t)(uint32_t)a << 32 | (uint32_t)b; }

    // agrega lo nuevo; si el texto cambio por detras se empieza de cero
    void follow(const std::vector<int>& past) {
        size_t same = 0;
        while(same < text.size() && same < past.size() && text[same] == past[same]) same++;
        if(same < text.size()){
            places.clear();
            same = 0;
        }
        text = past;
        for(size_t i = std::max<size_t>(same, 1); i < text.size(); i++) places[pairOf(text[i - 1], text[i])].push_back((int)i);
    }

    struct Vote {
        int word = -1;
        float share = 0, length = 0, count = 0;
    };

    // cada sitio donde aparecio lo mismo vota por la palabra que le siguio, y vale mas cuanto mas largo sea lo que coincide
    // branch son las palabras del arbol que van detras del texto
    Vote ask(const std::vector<int>& branch) const {
        Vote best;
        int size = int(text.size() + branch.size());
        auto word = [&](int i) { return i < (int)text.size() ? text[i] : branch[i - text.size()]; };
        if(size < 2) return best;
        auto found = places.find(pairOf(word(size - 2), word(size - 1)));
        if(found == places.end()) return best;
        std::vector<std::pair<int, float>> votes;
        float all = 0;
        for(int n = 0, i = (int)found->second.size() - 1; i >= 0 && n < 64; i--){
            int at = found->second[i], length = 2;
            if(at + 1 >= (int)text.size()) continue;
            while(length < REACH && at >= length && text[at - length] == word(size - 1 - length)) length++;
            auto vote = std::find_if(votes.begin(), votes.end(), [&](auto& v){ return v.first == text[at + 1]; });
            if(vote == votes.end()) vote = votes.insert(votes.end(), {text[at + 1], 0.f});
            vote->second += float(length * length);
            all += float(length * length);
            best.length = std::max(best.length, (float)length);
            best.count = float(++n);
        }
        for(auto& v : votes) if(v.second > best.share * all){
            best.word = v.first;
            best.share = v.second / all;
        }
        return best;
    }
};

struct DraftPlanner {
    static constexpr int WIDE = 16;
    static constexpr int ROWS = 15;
    // la red mira los candidatos de uno en uno: 8 datos del nodo y 7 del candidato
    static constexpr int INPUTS = 15;
    static constexpr int HIDDEN = 32;
    static constexpr int HEADS = 4;
    static_assert(std::size(draftOddsTable) == HIDDEN * (INPUTS + 1) + HEADS * (HIDDEN + 1), "la tabla no es de esta red");

    // que tan dudoso viene el modelo en sus ultimas palabras
    float doubt = 0.3f;
    DraftEcho echo;

    struct Child {
        int id = 0;
        double hope = 0;    // lo que se espera del modelo
        double draw = 0;    // con cuanto se sortea
        float kept = 0;     // si sale sorteado, que tan facil es que el modelo lo acepte
        double after = 0;   // si el sorteado falla, que tan facil es que siga este
        bool used = false;
    };

    struct Branch {
        std::vector<Child> children;
        std::vector<int> words;     // las palabras desde la raiz, sin ella
        std::vector<float> facts;   // lo que vio la red, para ajustarla con tools/draftfit.mjs
        int drawn = -1;
        bool draws = false;
        float reach = 1;
        // lo proximo que ofrece este nodo: un hijo, o -1 si toca sortear, y cuanto vale
        int next = -1;
        float worth = 0;
    };

    static std::array<float, HEADS> judge(const std::array<float, INPUTS>& x) {
        const float* w = draftOddsTable;
        const float* bias = w + HIDDEN * INPUTS;
        const float* head = bias + HIDDEN;
        std::array<float, HEADS> y;
        for(int k = 0; k < HEADS; k++) y[k] = head[k * (HIDDEN + 1) + HIDDEN];
        for(int j = 0; j < HIDDEN; j++, w += INPUTS){
            float sum = bias[j];
            for(int i = 0; i < INPUTS; i++) sum += w[i] * x[i];
            if(sum < 0) sum *= 0.1f;
            for(int k = 0; k < HEADS; k++) y[k] += head[k * (HIDDEN + 1) + j] * sum;
        }
        return y;
    }

    // pone precio a los candidatos de un nodo
    void weigh(Branch& b, int depth, const int* ids, const float* scores, int before, double heat) const {
        const float* block = scores + depth * WIDE * WIDE;
        std::array<double, WIDE> logs = {};
        // si la palabra anterior no era candidata no hay puntajes para ella, se usa el promedio
        for(int k = 0; k < WIDE; k++){
            if(before >= 0) logs[k] = block[before * WIDE + k];
            else for(int j = 0; j < WIDE; j++) logs[k] += block[j * WIDE + k] / WIDE;
        }
        double top = *std::max_element(logs.begin(), logs.end()), sum = 0, spread = 0;
        for(double x : logs) sum += std::exp((x - top) / heat);
        for(double& x : logs){
            x = (x - top) / heat - std::log(sum);
            spread -= x * std::exp(x);
        }
        top = -std::log(sum);
        DraftEcho::Vote vote = echo.ask(b.words);
        int said = int(std::find(ids + depth * WIDE, ids + (depth + 1) * WIDE, vote.word) - (ids + depth * WIDE));
        if(vote.word < 0) said = -1;
        b.facts = {(float)depth, before >= 0 ? 1.f : 0.f, vote.length, vote.count, vote.share, (float)spread, doubt, (float)said};
        for(double x : logs) b.facts.push_back((float)x);

        std::array<float, INPUTS> x = {depth / 15.f, depth ? 0.f : 1.f, before >= 0 ? 1.f : 0.f, vote.length / DraftEcho::REACH, vote.share, std::log1p(vote.count) / 4,
            (float)spread / 2, doubt / 2};
        // el repetido entra aunque el borrador no lo tenga, y al final va todo lo que no es candidato
        int count = said == WIDE ? WIDE + 1 : WIDE;
        double hopes = 0, draws = 0, afters = 0;
        for(int k = 0; k <= count; k++){
            bool rest = k == count, extra = !rest && k == WIDE;
            double log = rest ? -2 : extra ? -6 : std::max(logs[k], -12.0);
            x[8] = rest ? 0.f : float(log / 4);
            x[9] = rest ? 0.f : float((log - top) / 4);
            x[10] = rest || extra ? 0.f : (float)std::exp(log);
            x[11] = !rest && k == said;
            x[12] = rest || extra ? 0.f : k / 16.f;
            x[13] = extra;
            x[14] = rest;
            auto y = judge(x);
            Child c;
            c.id = extra ? vote.word : rest ? -1 : ids[depth * WIDE + k];
            c.hope = std::exp(log + y[0]);
            c.draw = rest ? 0 : std::exp(log + y[1]);
            c.kept = 1 / (1 + std::exp(-y[2]));
            c.after = std::exp(log + y[3]);
            hopes += c.hope;
            draws = std::max(draws, c.draw);
            afters += c.after;
            b.children.push_back(c);
        }
        // sortear lo que casi nunca sale es perder la fila
        double least = draws / 50;
        draws = 0;
        for(auto& c : b.children) if(c.draw >= least) draws += c.draw;
        for(auto& c : b.children){
            c.hope /= hopes;
            c.draw = c.draw >= least ? c.draw / draws : 0;
            c.after /= afters;
        }
        b.children.pop_back();
    }

    static void offer(Branch& b) {
        b.next = -1;
        b.worth = 0;
        if(b.draws && b.drawn < 0){
            for(auto& c : b.children) b.worth += float(c.draw * c.kept) * b.reach;
            return;
        }
        float lost = b.drawn < 0 ? 1 : 1 - b.children[b.drawn].kept;
        for(int k = 0; k < (int)b.children.size(); k++){
            const Child& c = b.children[k];
            float worth = b.reach * float(b.drawn < 0 ? c.hope : lost * c.after);
            if(!c.used && worth > b.worth){
                b.next = k;
                b.worth = worth;
            }
        }
    }

    std::vector<Branch> branches;

    // ids: 16 candidatos por fila, scores: por fila, por candidato anterior, los 16 puntajes
    // el tiempo sube de 8 en 8 filas, floors dice cuanto debe valer lo proximo para pasar de 8, de 16 y de 24
    DraftTree build(int token, const int* ids, const float* scores, double temperature, int most, const std::array<float, 3>& floors, std::mt19937_64& random, const std::vector<int>& past = {}) {
        DraftTree tree;
        branches.clear();
        echo.follow(past);
        auto plant = [&](int id, int parent, int before, float reach) {
            DraftNode node;
            Branch b;
            node.id = id;
            node.parent = parent;
            node.chance = b.reach = reach;
            if(parent >= 0){
                node.depth = tree.nodes[parent].depth + 1;
                b.words = branches[parent].words;
                b.words.push_back(id);
            }
            if(node.depth < ROWS){
                weigh(b, node.depth, ids, scores, before, temperature > 0 ? temperature : 1);
                b.draws = temperature > 0 && std::count_if(b.children.begin(), b.children.end(), [](const Child& c){ return c.draw > 0; }) > 1;
                offer(b);
            }
            tree.nodes.push_back(node);
            branches.push_back(b);
        };
        plant(token, -1, 0, 1);
        for(int count = 1; count < most; count++){
            // siempre crece el nodo que mas ofrece; se decide antes de sortear, si no el sorteo saldria torcido
            int at = int(std::max_element(branches.begin(), branches.end(), [](const Branch& a, const Branch& b){ return a.worth < b.worth; }) - branches.begin());
            float worth = branches[at].worth;
            if(worth <= 0 || (count % 8 == 0 && count / 8 <= 3 && worth <= floors[count / 8 - 1])) break;
            Branch& b = branches[at];
            int pick = b.next;
            if(pick < 0){
                double roll = std::uniform_real_distribution<double>(0, 1)(random);
                for(int k = 0; k < (int)b.children.size() && roll >= 0; k++) if(b.children[k].draw > 0){
                    pick = k;
                    roll -= b.children[k].draw;
                }
                b.drawn = pick;
                worth = b.reach * b.children[pick].kept;
                tree.nodes[at].drawn = count;
                for(auto& c : b.children) if(c.draw > 0) tree.nodes[at].odds.push_back({c.id, c.draw});
            }
            b.children[pick].used = true;
            offer(b);
            int id = b.children[pick].id;
            plant(id, at, pick < WIDE ? pick : -1, worth);
        }
        return tree;
    }

    // elige la palabra que sigue al nodo, choices es lo que quiere el modelo
    int choose(const DraftTree& tree, int at, const std::vector<std::pair<int, double>>& choices, std::mt19937_64& random) {
        const DraftNode& node = tree.nodes[at];
        auto roll = [&](double top) { return std::uniform_real_distribution<double>(0, top)(random); };
        std::vector<std::pair<int, double>> left = choices;
        float spread = 0;
        for(auto& c : choices) if(c.second > 0) spread -= (float)(c.second * std::log(c.second));
        doubt += (spread - doubt) / 8;
        if(node.drawn >= 0){
            int id = tree.nodes[node.drawn].id;
            double p = 0, q = 0;
            for(auto& c : choices) if(c.first == id) p = c.second;
            for(auto& c : node.odds) if(c.first == id) q = c.second;
            bool kept = q > 0 && (p >= q || roll(1) < p / q);
            if(kept) return id;
            for(auto& c : left) for(auto& o : node.odds) if(o.first == c.first) c.second = std::max(0.0, c.second - o.second);
        }
        double sum = 0;
        for(auto& c : left) sum += c.second;
        if(sum <= 0) return choices.front().first;
        double pick = roll(sum);
        int last = choices.front().first;
        for(auto& c : left){
            if(c.second <= 0) continue;
            last = c.first;
            pick -= c.second;
            if(pick <= 0) break;
        }
        return last;
    }
};
