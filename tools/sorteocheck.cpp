// el texto que sale del arbol debe tener la misma probabilidad que sin borrador, se comprueba con las dos primeras palabras
#include "../src/drafttree.h"
#include <iostream>
#include <map>

int main() {
    std::mt19937_64 random(5);
    std::normal_distribution<double> bell(0, 1.5);
    int ids[15 * 16];
    float scores[15 * 256];
    for(int i = 0; i < 240; i++) ids[i] = i % 16;
    for(float& s : scores) s = (float)bell(random);
    // el modelo quiere cosas distintas al borrador, y tambien palabras que el borrador no conoce (16 a 19)
    auto wants = [&](int before) {
        std::vector<std::pair<int, double>> p;
        double sum = 0;
        for(int k = 0; k < 20; k++) {
            double v = std::exp(1.2 * std::sin(3.1 * k + 1.7 * before) + (k < 16 ? 0.7 * scores[256 + (before & 15) * 16 + k] : 0.3));
            p.push_back({k, v});
            sum += v;
        }
        for(auto& c : p) c.second /= sum;
        return p;
    };
    std::vector<int> past;
    for(int i = 0; i < 40; i++) for(int id : {0, 5, 18, 0, 5, 7, 0, 17, 2}) past.push_back(id);
    past.push_back(0);
    const int runs = 400000;
    double worst = 0;
    for(int most : {8, 16, 32}) {
        DraftPlanner planner;
        std::map<std::pair<int, int>, int> seen;
        for(int r = 0; r < runs; r++) {
            auto tree = planner.build(0, ids, scores, 1.0, most, {0.01f, 0.5f, 0.8f}, random, past);
            int one = planner.choose(tree, 0, wants(3), random);
            int at = tree.find(0, one);
            if(at < 0) {
                tree.nodes = {DraftNode()};
                at = 0;
            }
            seen[{one, planner.choose(tree, at, wants(one), random)}]++;
        }
        double chi = 0;
        int cells = 0;
        for(auto& a : wants(3)) for(auto& b : wants(a.first)) {
            double hope = a.second * b.second * runs;
            if(hope < 10) continue;
            double off = seen[{a.first, b.first}] - hope;
            chi += off * off / hope;
            cells++;
        }
        double sigma = (chi - cells) / std::sqrt(2.0 * cells);
        std::cout << "arbol " << most << ": " << cells << " pares, desvio " << sigma << " (normal entre -4 y 4)" << std::endl;
        worst = std::max(worst, std::fabs(sigma));
    }
    return worst < 4 ? 0 : 1;
}
