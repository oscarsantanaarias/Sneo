#pragma once
#include "gguf.h"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// el modelo chico que convierte un texto en numeros, para buscar recuerdos y codigo por significado. Corre en el procesador
struct TextMeaning {
    static constexpr int WIDE = 768, HEADS = 12, PART = 64, INNER = 3072, LAYERS = 12, LONGEST = 2048;
    ModelFile file;
    HANDLE disk = INVALID_HANDLE_VALUE, mapping = nullptr;
    const uint8_t* base = nullptr;
    std::unordered_map<std::string, int> words;
    std::vector<float> turnCos, turnSin;
    std::string problem;
    std::mutex lock;

    static __m256 exp8(__m256 x) {
        x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0f)), _mm256_set1_ps(-87.0f));
        __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
        r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
        __m256 p = _mm256_set1_ps(1.0f / 720);
        for(float c : {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
        return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
    }

    static float sum8(__m256 v) {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
    }

    static float dot(const float* a, const float* b, int n) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        for(int i = 0; i < n; i += 32){
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
        }
        return sum8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    }

    static void widen(const uint16_t* from, float* to, int n) {
        for(int i = 0; i < n; i += 8) _mm256_storeu_ps(to + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(from + i))));
    }

    // reparte count trabajos, un texto corto no vale la pena repartirlo
    static void share(int count, int tokens, const std::function<void(int, int)>& work) {
        int hands = tokens < 24 ? 1 : std::max(1, std::min(8, (int)std::thread::hardware_concurrency() / 2));
        std::vector<std::thread> team;
        for(int h = 1; h < hands; h++) team.emplace_back(work, count * h / hands, count * (h + 1) / hands);
        work(0, count / hands);
        for(auto& t : team) t.join();
    }

    const uint8_t* at(const std::string& name) const {
        return base + file.tensors[file.lookup.at(name)].offset;
    }

    ~TextMeaning() {
        if(base) UnmapViewOfFile(base);
        if(mapping) CloseHandle(mapping);
        if(disk != INVALID_HANDLE_VALUE) CloseHandle(disk);
    }

    bool open(const std::string& path) {
        if(!openModel(path, file, problem)) return false;
        std::vector<std::pair<std::string, uint64_t>> needed = {{"token_embd.weight", 30522ULL * WIDE * 2}, {"token_types.weight", 2ULL * WIDE * 4}, {"token_embd_norm.weight", WIDE * 4}, {"token_embd_norm.bias", WIDE * 4}};
        for(int l = 0; l < LAYERS; l++){
            std::string blk = "blk." + std::to_string(l) + ".";
            needed.push_back({blk + "attn_qkv.weight", 3ULL * WIDE * WIDE * 2});
            needed.push_back({blk + "attn_output.weight", 1ULL * WIDE * WIDE * 2});
            for(const char* name : {"ffn_up.weight", "ffn_gate.weight", "ffn_down.weight"}) needed.push_back({blk + name, 1ULL * WIDE * INNER * 2});
            for(const char* name : {"attn_output_norm.weight", "attn_output_norm.bias", "layer_output_norm.weight", "layer_output_norm.bias"}) needed.push_back({blk + name, WIDE * 4});
        }
        bool good = file.arch == "nomic-bert" && file.meta["tokenizer.ggml.tokens"].texts.size() == 30522;
        for(auto& n : needed) good = good && file.lookup.count(n.first) && file.tensors[file.lookup[n.first]].bytes == n.second;
        if(!good){
            problem = "the search model file is not the expected one";
            return false;
        }
        disk = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if(disk != INVALID_HANDLE_VALUE) mapping = CreateFileMappingA(disk, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if(mapping) base = (const uint8_t*)MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        if(!base){
            problem = "cannot map the search model";
            return false;
        }
        auto& texts = file.meta["tokenizer.ggml.tokens"].texts;
        for(int i = 0; i < (int)texts.size(); i++) words.emplace(texts[i], i);
        turnCos.resize(LONGEST * PART / 2);
        turnSin.resize(LONGEST * PART / 2);
        for(int t = 0; t < LONGEST; t++) for(int i = 0; i < PART / 2; i++){
            double angle = t * std::pow(1000.0, -2.0 * i / PART);
            turnCos[t * PART / 2 + i] = (float)std::cos(angle);
            turnSin[t * PART / 2 + i] = (float)std::sin(angle);
        }
        return true;
    }

    // el texto llega en minusculas y sin acentos. Cada palabra se parte en los pedazos mas largos que conoce el modelo
    std::vector<int> split(const std::string& text) const {
        std::vector<int> ids = {101};
        std::string word;
        auto flush = [&]{
            if(word.empty()) return;
            std::string whole = "\xE2\x96\x81" + word;
            size_t had = ids.size(), from = 0;
            while(from < whole.size()){
                size_t span = std::min<size_t>(whole.size() - from, 64);
                auto hit = words.end();
                for(; span; span--) if((hit = words.find(whole.substr(from, span))) != words.end()) break;
                if(!span){
                    ids.resize(had);
                    ids.push_back(100);
                    break;
                }
                ids.push_back(hit->second);
                from += span;
            }
            word.clear();
        };
        for(size_t i = 0; i < text.size() && ids.size() < LONGEST;){
            unsigned char c = text[i];
            size_t size = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            std::string sign = text.substr(i, size);
            i += size;
            uint32_t code = size == 1 ? c : size == 2 ? c & 31 : size == 3 ? c & 15 : c & 7;
            for(size_t k = 1; k < sign.size(); k++) code = code << 6 | (sign[k] & 63);
            bool blank = code <= 32 || code == 127 || code == 0xA0 || code == 0x3000 || (code >= 0x2000 && code <= 0x200B) || code == 0x2028 || code == 0x2029;
            // signos sueltos: los de ascii, los latinos, la puntuacion general y los caracteres chinos y japoneses
            bool alone = (code < 128 && !blank && !isalnum((int)code)) || code == 0xA1 || code == 0xA7 || code == 0xAB || code == 0xB6 || code == 0xB7 || code == 0xBB || code == 0xBF ||
                (code >= 0x2010 && code <= 0x2027) || (code >= 0x2030 && code <= 0x205E) || (code >= 0x3001 && code <= 0x3011) || (code >= 0x3400 && code <= 0x9FFF) || (code >= 0xF900 && code <= 0xFAFF) || (code >= 0x20000 && code <= 0x2FA1F);
            if(blank || alone) flush();
            if(alone){
                word = sign;
                flush();
            }
            else if(!blank) word += sign;
        }
        flush();
        if(ids.size() > LONGEST - 1) ids.resize(LONGEST - 1);
        ids.push_back(102);
        return ids;
    }

    // out[t][r] = fila r de la matriz por el texto t
    void multiply(const std::string& name, const std::vector<float>& in, int cols, std::vector<float>& out, int rows, int tokens) const {
        const uint16_t* home = (const uint16_t*)at(name);
        out.resize((size_t)tokens * rows);
        share(rows, tokens, [&](int from, int to){
            std::vector<float> row(cols);
            // de a 32 palabras, asi lo que se repasa cabe en la cache del procesador
            for(int first = 0; first < tokens; first += 32) for(int r = from; r < to; r++){
                widen(home + (size_t)r * cols, row.data(), cols);
                for(int t = first; t < std::min(tokens, first + 32); t++) out[(size_t)t * rows + r] = dot(row.data(), &in[(size_t)t * cols], cols);
            }
        });
    }

    void level(const std::string& name, std::vector<float>& x, int tokens) const {
        const float* scale = (const float*)at(name + ".weight");
        const float* shift = (const float*)at(name + ".bias");
        for(int t = 0; t < tokens; t++){
            float* v = &x[(size_t)t * WIDE];
            double mean = 0, spread = 0;
            for(int i = 0; i < WIDE; i++) mean += v[i];
            mean /= WIDE;
            for(int i = 0; i < WIDE; i++) spread += (v[i] - mean) * (v[i] - mean);
            float down = (float)(1.0 / std::sqrt(spread / WIDE + 1e-12));
            for(int i = 0; i < WIDE; i++) v[i] = float(v[i] - mean) * down * scale[i] + shift[i];
        }
    }

    void look(const std::vector<float>& qkv, std::vector<float>& out, int n) const {
        out.assign((size_t)n * WIDE, 0);
        share(HEADS, n, [&](int from, int to){
            std::vector<float> q((size_t)n * PART), k((size_t)n * PART), odds((size_t)n + 8);
            for(int h = from; h < to; h++){
                for(int t = 0; t < n; t++) for(int side = 0; side < 2; side++){
                    const float* v = &qkv[(size_t)t * WIDE * 3 + side * WIDE + h * PART];
                    float* to = &(side ? k : q)[(size_t)t * PART];
                    for(int i = 0; i < PART / 2; i++){
                        float c = turnCos[t * PART / 2 + i], s = turnSin[t * PART / 2 + i];
                        to[i] = v[i] * c - v[i + PART / 2] * s;
                        to[i + PART / 2] = v[i] * s + v[i + PART / 2] * c;
                    }
                }
                for(int t = 0; t < n; t++){
                    float top = -1e30f;
                    for(int o = 0; o < n; o++) top = std::max(top, odds[o] = dot(&q[(size_t)t * PART], &k[(size_t)o * PART], PART) * 0.125f);
                    for(int o = 0; o < n; o += 8) _mm256_storeu_ps(&odds[o], exp8(_mm256_sub_ps(_mm256_loadu_ps(&odds[o]), _mm256_set1_ps(top))));
                    float total = 0;
                    for(int o = 0; o < n; o++) total += odds[o];
                    float* sum = &out[(size_t)t * WIDE + h * PART];
                    for(int o = 0; o < n; o++){
                        __m256 w = _mm256_set1_ps(odds[o] / total);
                        const float* v = &qkv[(size_t)o * WIDE * 3 + 2 * WIDE + h * PART];
                        for(int i = 0; i < PART; i += 8) _mm256_storeu_ps(sum + i, _mm256_fmadd_ps(w, _mm256_loadu_ps(v + i), _mm256_loadu_ps(sum + i)));
                    }
                }
            }
        });
    }

    std::vector<float> embed(const std::string& text) const {
        std::vector<int> ids = split(text);
        int n = (int)ids.size();
        std::vector<float> x((size_t)n * WIDE), qkv, seen, add, gate, up, kind(WIDE);
        const uint16_t* table = (const uint16_t*)at("token_embd.weight");
        memcpy(kind.data(), at("token_types.weight"), WIDE * 4);
        for(int t = 0; t < n; t++){
            widen(table + (size_t)ids[t] * WIDE, &x[(size_t)t * WIDE], WIDE);
            for(int i = 0; i < WIDE; i++) x[(size_t)t * WIDE + i] += kind[i];
        }
        level("token_embd_norm", x, n);
        for(int l = 0; l < LAYERS; l++){
            std::string blk = "blk." + std::to_string(l) + ".";
            multiply(blk + "attn_qkv.weight", x, WIDE, qkv, WIDE * 3, n);
            look(qkv, seen, n);
            multiply(blk + "attn_output.weight", seen, WIDE, add, WIDE, n);
            for(size_t i = 0; i < x.size(); i++) x[i] += add[i];
            level(blk + "attn_output_norm", x, n);
            multiply(blk + "ffn_gate.weight", x, WIDE, gate, INNER, n);
            multiply(blk + "ffn_up.weight", x, WIDE, up, INNER, n);
            for(size_t i = 0; i < up.size(); i += 8){
                __m256 g = _mm256_loadu_ps(&gate[i]), one = _mm256_set1_ps(1.0f);
                __m256 open = _mm256_div_ps(g, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), g))));
                _mm256_storeu_ps(&up[i], _mm256_mul_ps(_mm256_loadu_ps(&up[i]), open));
            }
            multiply(blk + "ffn_down.weight", up, INNER, add, WIDE, n);
            for(size_t i = 0; i < x.size(); i++) x[i] += add[i];
            level(blk + "layer_output_norm", x, n);
        }
        std::vector<float> all(WIDE, 0);
        for(int t = 0; t < n; t++) for(int i = 0; i < WIDE; i++) all[i] += x[(size_t)t * WIDE + i] / n;
        return all;
    }
};
