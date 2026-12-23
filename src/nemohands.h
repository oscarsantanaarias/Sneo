#pragma once
#include "hostdot.h"

// los expertos que faltan en la tarjeta los calcula la cpu mientras la tarjeta hace la atencion
struct NemoHands {
    struct Call {
        const uint8_t *up, *down;
        int upType, downType;
        uint64_t upStride, downStride;
        int word;       // de que palabra es la entrada
        float* out;     // 768 numeros
    };
    HostPacked entry;
    std::vector<HostPacked> packed = std::vector<HostPacked>(80);
    std::vector<float> middle = std::vector<float>(80 * 4096);

    static bool knows(int type) { return type == 10 || type == 11 || type == 118 || hostDotType(type); }

    // 16 * tanh(v / 16) al cuadrado, y cero si es negativo
    static void bend(float* v, int count) {
        const __m256 one = _mm256_set1_ps(1), log2e = _mm256_set1_ps(1.44269504f);
        for(int i = 0; i < count; i += 8){
            __m256 x = _mm256_max_ps(_mm256_loadu_ps(v + i), _mm256_setzero_ps());
            // e^(v/8) = 2^entero * 2^resto
            __m256 y = _mm256_min_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f / 8)), _mm256_set1_ps(100));
            __m256 whole = _mm256_round_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256 z = _mm256_div_ps(_mm256_sub_ps(y, whole), log2e);
            // e^z - 1 sin perder cifras cuando z es chico
            __m256 p = _mm256_set1_ps(1.f / 720);
            for(float k : {1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f}) p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(k));
            p = _mm256_mul_ps(p, z);
            __m256 power = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(whole), _mm256_set1_epi32(127)), 23));
            __m256 less = _mm256_fmadd_ps(p, power, _mm256_sub_ps(power, one));
            __m256 t = _mm256_mul_ps(_mm256_set1_ps(16), _mm256_div_ps(less, _mm256_add_ps(less, _mm256_set1_ps(2))));
            _mm256_storeu_ps(v + i, _mm256_mul_ps(t, t));
        }
    }

    void work(ThreadPool& pool, const std::vector<Call>& calls, const float* words, int n) {
        entry.fill(words, n * 768);
        std::vector<HostProduct> list(calls.size());
        for(size_t i = 0; i < calls.size(); i++){
            const Call& c = calls[i];
            HostProduct& p = list[i];
            p.weight.data = c.up;
            p.weight.type = c.upType;
            p.weight.rows = 4096;
            p.weight.cols = 768;
            p.weight.stride = c.upStride;
            p.input = &entry;
            p.first = c.word;
            p.output = middle.data() + i * 4096;
        }
        hostMultiply(pool, list, false);
        pool.run((int)calls.size(), [&](int i){
            bend(middle.data() + (size_t)i * 4096, 4096);
            packed[i].fill(middle.data() + (size_t)i * 4096, 4096);
        });
        for(size_t i = 0; i < calls.size(); i++){
            const Call& c = calls[i];
            HostProduct& p = list[i];
            p.weight.data = c.down;
            p.weight.type = c.downType;
            p.weight.rows = 768;
            p.weight.cols = 4096;
            p.weight.stride = c.downStride;
            p.input = &packed[i];
            p.first = 0;
            p.output = c.out;
        }
        hostMultiply(pool, list, false);
    }
};
