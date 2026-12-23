// elige las 12 partes de la salida que lee el borrador: quita de una en una la que menos esconde a los mejores candidatos
// leanpick <modelo.gguf> <byte donde empieza output.weight> <filas...>, cada archivo trae filas de 6656 numeros de 15 en 15
#include <cmath>
#include <cstdio>
#include <vector>
#include <thread>
#include <algorithm>
#include <immintrin.h>

const int WIDTH = 6656, UNITS = 26, READ = 12, WORDS = 202048, NEAR_ROWS = 9;

inline float half(int v) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(v))); }

template<typename F>
void together(int count, F work) {
    std::vector<std::thread> crew;
    for(int t = 0; t < 16; t++) crew.emplace_back([=, &work]{ for(int i = t; i < count; i += 16) work(i); });
    for(auto& t : crew) t.join();
}

int main(int argc, char** argv) {
    if(argc < 4) return 1;
    const int LINES = 240;
    std::vector<float> rows, mean(WIDTH);
    std::vector<std::FILE*> files;
    for(int i = 3; i < argc; i++) files.push_back(std::fopen(argv[i], "rb"));
    // la media sale de muchas filas, las pruebas de unas pocas repartidas
    int seen = 0, each = LINES / (int)files.size();
    for(auto file : files) {
        if(!file) return 2;
        _fseeki64(file, 0, SEEK_END);
        long long groups = _ftelli64(file) / (15LL * WIDTH * 4);
        for(int i = 0; i < each * 6; i++) {
            std::vector<float> line(WIDTH);
            _fseeki64(file, (i * groups / (each * 6) * 15 + i % NEAR_ROWS) * WIDTH * 4LL, SEEK_SET);
            if(std::fread(line.data(), 4, WIDTH, file) != WIDTH) return 3;
            for(int c = 0; c < WIDTH; c++) mean[c] += line[c];
            seen++;
            if(i % 6 == 0) rows.insert(rows.end(), line.begin(), line.end());
        }
    }
    for(float& v : mean) v /= seen;
    int count = int(rows.size() / WIDTH);
    std::vector<unsigned char> book(size_t(WORDS) * UNITS * 144);
    std::FILE* model = std::fopen(argv[1], "rb");
    if(!model || _fseeki64(model, _atoi64(argv[2]), SEEK_SET) || std::fread(book.data(), 1, book.size(), model) != book.size()) return 4;
    // cuanto suma cada parte a cada palabra en cada fila, y cuanto cambia al poner la media en su lugar
    std::vector<float> full(size_t(count) * WORDS), change(size_t(count) * UNITS * WORDS);
    together(WORDS, [&](int word) {
        for(int u = 0; u < UNITS; u++) {
            const unsigned char* b = &book[(size_t(word) * UNITS + u) * 144];
            float weights[256], usual = 0;
            float scale = half(b[0] | b[1] << 8) * (b[4] & 63), floor = half(b[2] | b[3] << 8) * (b[8] & 63);
            for(int c = 0; c < 256; c++) {
                weights[c] = scale * (b[16 + (c >> 6) * 32 + c % 32] >> (c & 32 ? 4 : 0) & 15) - floor;
                usual += weights[c] * mean[u * 256 + c];
            }
            for(int r = 0; r < count; r++) {
                const float* x = &rows[size_t(r) * WIDTH + u * 256];
                __m256 sum = _mm256_setzero_ps();
                for(int c = 0; c < 256; c += 8) sum = _mm256_fmadd_ps(_mm256_loadu_ps(weights + c), _mm256_loadu_ps(x + c), sum);
                float part[8], all = 0;
                _mm256_storeu_ps(part, sum);
                for(float v : part) all += v;
                full[size_t(r) * WORDS + word] += all;
                change[(size_t(r) * UNITS + u) * WORDS + word] = usual - all;
            }
        }
    });
    std::vector<std::vector<int>> best(count);
    together(count, [&](int r) {
        const float* now = &full[size_t(r) * WORDS];
        std::vector<int> order(WORDS);
        for(int i = 0; i < WORDS; i++) order[i] = i;
        std::partial_sort(order.begin(), order.begin() + 16, order.end(), [&](int a, int b){ return now[a] > now[b]; });
        best[r].assign(order.begin(), order.begin() + 16);
    });
    // los primeros candidatos pesan mas, y cuenta en que puesto quedarian con esa parte estimada
    auto harm = [&](int r, int u) {
        const float *now = &full[size_t(r) * WORDS], *add = &change[(size_t(r) * UNITS + u) * WORDS];
        float floors[16];
        int ahead[16] = {};
        for(int k = 0; k < 16; k++) floors[k] = now[best[r][k]] + add[best[r][k]];
        float least = *std::min_element(floors, floors + 16);
        for(int i = 0; i < WORDS; i++) {
            float v = now[i] + add[i];
            if(v > least) for(int k = 0; k < 16; k++) ahead[k] += v > floors[k];
        }
        double sum = 0;
        for(int k = 0; k < 16; k++) sum += std::log(1.0 + std::max(0, ahead[k] - 100) / 100.0) / (1 + k);
        return sum + 1e-3 * std::log(1.0 + ahead[0]);
    };
    std::vector<int> left(UNITS);
    for(int u = 0; u < UNITS; u++) left[u] = u;
    while((int)left.size() > READ) {
        std::vector<double> costs(left.size() * count), total(left.size());
        together((int)costs.size(), [&](int i) { costs[i] = harm(i % count, left[i / count]); });
        for(size_t i = 0; i < costs.size(); i++) total[i / count] += costs[i] / count;
        size_t out = std::min_element(total.begin(), total.end()) - total.begin();
        std::fprintf(stderr, "quita %d, dano %.4f\n", left[out], total[out]);
        int u = left[out];
        together(count, [&](int r) { for(int i = 0; i < WORDS; i++) full[size_t(r) * WORDS + i] += change[(size_t(r) * UNITS + u) * WORDS + i]; });
        left.erase(left.begin() + out);
    }
    for(int u : left) std::printf("%d%s", u, u == left.back() ? "\n" : ",");
}
