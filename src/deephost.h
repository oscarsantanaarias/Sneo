#pragma once
#include "hostdot.h"

// los expertos de deepseek en la cpu: casi todos sus pesos son de uno a dos bits
// la entrada se guarda como tamano y signo aparte, asi cada peso solo pone el signo
struct DeepInput {
    std::vector<uint8_t> size;
    std::vector<int8_t> level, up;   // up es -1 donde el numero no es negativo
    std::vector<float> unit, whole;  // whole es la suma de los tamanos de cada 128

    void fill(const float* x, int count) {
        size.resize(count);
        level.resize(count);
        up.resize(count);
        unit.resize(count / 32);
        whole.assign(count / 128, 0.0f);
        const __m256 sign = _mm256_set1_ps(-0.0f);
        const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for(int g = 0; g < count / 32; g++){
            __m256 a[4], top = _mm256_setzero_ps();
            for(int k = 0; k < 4; k++){
                a[k] = _mm256_loadu_ps(x + 32 * (size_t)g + 8 * k);
                top = _mm256_max_ps(top, _mm256_andnot_ps(sign, a[k]));
            }
            alignas(32) float tops[8];
            _mm256_store_ps(tops, top);
            float scale = *std::max_element(tops, tops + 8) / 127.0f;
            __m256 inv = _mm256_set1_ps(scale > 0 ? 1.0f / scale : 0.0f);
            __m256i c[4];
            for(int k = 0; k < 4; k++) c[k] = _mm256_cvtps_epi32(_mm256_mul_ps(a[k], inv));
            __m256i v = _mm256_packs_epi16(_mm256_packs_epi32(c[0], c[1]), _mm256_packs_epi32(c[2], c[3]));
            v = _mm256_permutevar8x32_epi32(v, order);
            __m256i all = _mm256_abs_epi8(v), sum = _mm256_sad_epu8(all, _mm256_setzero_si256());
            _mm256_storeu_si256((__m256i*)(size.data() + 32 * (size_t)g), all);
            _mm256_storeu_si256((__m256i*)(level.data() + 32 * (size_t)g), v);
            _mm256_storeu_si256((__m256i*)(up.data() + 32 * (size_t)g), _mm256_cmpgt_epi8(v, _mm256_set1_epi8(-1)));
            unit[g] = scale;
            whole[g / 4] += scale * (float)(_mm256_extract_epi64(sum, 0) + _mm256_extract_epi64(sum, 1) + _mm256_extract_epi64(sum, 2) + _mm256_extract_epi64(sum, 3));
        }
    }
};

inline float deepSum(__m256 v) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    return _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
}

// una fila contra una o dos palabras seguidas. las sumas van en variables sueltas: en listas pasan por la memoria y tardan el doble
template<bool TWO>
inline void deepOneBit(const uint8_t* row, int cols, const DeepInput& in, size_t at, float* out, size_t step) {
    // la suma de los tamanos menos dos veces los que quedan negativos
    const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i pick = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    const uint8_t *a = in.size.data() + at, *b = a + cols;
    const int8_t *au = in.up.data() + at, *bu = au + cols;
    const float *ak = in.unit.data() + at / 32, *bk = ak + cols / 32, *aw = in.whole.data() + at / 128, *bw = aw + cols / 128;
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, z0 = s0, z1 = s0;
    __m128 more = _mm_setzero_ps(), other = more;
    auto bits = [&](const uint8_t* from){
        return _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss((const float*)from)), spread), pick), pick);
    };
    auto dots = [&](const uint8_t* size, const int8_t* up, __m256i on){
        return _mm256_cvtepi32_ps(byteDots<true>(_mm256_loadu_si256((const __m256i*)size), _mm256_xor_si256(on, _mm256_loadu_si256((const __m256i*)up))));
    };
    for(int k = 0; k < cols / 128; k++, row += 18, a += 128, au += 128, ak += 4, b += 128, bu += 128, bk += 4){
        _mm_prefetch((const char*)row + 1024, _MM_HINT_T0);
        const __m128 base = _mm_set_ss(half(row));
        const __m256 twice = _mm256_broadcastss_ps(_mm_add_ss(base, base));
        const __m256i w0 = bits(row + 2), w1 = bits(row + 6), w2 = bits(row + 10), w3 = bits(row + 14);
        __m256 p0 = _mm256_mul_ps(dots(a, au, w0), _mm256_broadcast_ss(ak)), p1 = _mm256_mul_ps(dots(a + 32, au + 32, w1), _mm256_broadcast_ss(ak + 1));
        p0 = _mm256_fmadd_ps(dots(a + 64, au + 64, w2), _mm256_broadcast_ss(ak + 2), p0);
        p1 = _mm256_fmadd_ps(dots(a + 96, au + 96, w3), _mm256_broadcast_ss(ak + 3), p1);
        s0 = _mm256_fmadd_ps(p0, twice, s0);
        s1 = _mm256_fmadd_ps(p1, twice, s1);
        more = _mm_fmadd_ss(base, _mm_load_ss(aw + k), more);
        if constexpr(TWO){
            __m256 q0 = _mm256_mul_ps(dots(b, bu, w0), _mm256_broadcast_ss(bk)), q1 = _mm256_mul_ps(dots(b + 32, bu + 32, w1), _mm256_broadcast_ss(bk + 1));
            q0 = _mm256_fmadd_ps(dots(b + 64, bu + 64, w2), _mm256_broadcast_ss(bk + 2), q0);
            q1 = _mm256_fmadd_ps(dots(b + 96, bu + 96, w3), _mm256_broadcast_ss(bk + 3), q1);
            z0 = _mm256_fmadd_ps(q0, twice, z0);
            z1 = _mm256_fmadd_ps(q1, twice, z1);
            other = _mm_fmadd_ss(base, _mm_load_ss(bw + k), other);
        }
    }
    out[0] = deepSum(_mm256_add_ps(s0, s1)) + _mm_cvtss_f32(more);
    if constexpr(TWO) out[step] = deepSum(_mm256_add_ps(z0, z1)) + _mm_cvtss_f32(other);
}

template<bool TWO>
inline void deepBitAndHalf(const uint8_t* row, int cols, const DeepInput& in, size_t at, float* out, size_t step) {
    // cada ocho pesos son un dibujo de la tabla, corrido un poco arriba o abajo
    const __m256i ones = _mm256_set1_epi32(0x01010101), high = _mm256_set1_epi32(0x700), unit = _mm256_set1_epi32(1), fourteen = _mm256_set1_epi32(14);
    const __m256i lower = _mm256_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9), pair = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    const uint8_t *a = in.size.data() + at, *b = a + cols;
    const int8_t *al = in.level.data() + at, *bl = al + cols;
    const float *ak = in.unit.data() + at / 32, *bk = ak + cols / 32;
    alignas(32) uint32_t index[32];
    alignas(32) int shift[8];
    alignas(32) float as[8], bs[8];
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, z0 = s0, z1 = s0;
    auto open = [&](int g){
        const uint32_t* four = index + 4 * g;
        __m128d front = _mm_loadh_pd(_mm_load_sd((const double*)(grid1s + four[0])), (const double*)(grid1s + four[1]));
        __m128d back = _mm_loadh_pd(_mm_load_sd((const double*)(grid1s + four[2])), (const double*)(grid1s + four[3]));
        __m256i w = _mm256_castpd_si256(_mm256_insertf128_pd(_mm256_castpd128_pd256(front), back, 1));
        return _mm256_add_epi8(w, _mm256_castps_si256(_mm256_broadcast_ss((const float*)(shift + g))));
    };
    auto dots = [&](const uint8_t* size, const int8_t* level, __m256i w){
        return _mm256_cvtepi32_ps(byteDots<true>(_mm256_loadu_si256((const __m256i*)size), _mm256_sign_epi8(w, _mm256_loadu_si256((const __m256i*)level))));
    };
    for(int k = 0; k < cols / 256; k++, row += 50, a += 256, al += 256, ak += 8, b += 256, bl += 256, bk += 8){
        _mm_prefetch((const char*)row + 1024, _MM_HINT_T0);
        const __m256i marks = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(row + 34))), lift = _mm256_slli_epi32(marks, 8);
        auto find = [&](int j, __m256i who){
            __m256i codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(row + 2 + 8 * j)));
            _mm256_store_si256((__m256i*)(index + 8 * j), _mm256_or_si256(codes, _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(lift, who), lower), high)));
        };
        find(0, pair);
        find(1, _mm256_add_epi32(pair, _mm256_set1_epi32(2)));
        find(2, _mm256_add_epi32(pair, _mm256_set1_epi32(4)));
        find(3, _mm256_add_epi32(pair, _mm256_set1_epi32(6)));
        _mm256_store_si256((__m256i*)shift, _mm256_or_si256(_mm256_srai_epi32(_mm256_slli_epi32(marks, 16), 31), ones));
        const __m256 level = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(marks, 11), fourteen), unit)), _mm256_set1_ps(half(row) * 0.125f));
        _mm256_store_ps(as, _mm256_mul_ps(level, _mm256_loadu_ps(ak)));
        if constexpr(TWO) _mm256_store_ps(bs, _mm256_mul_ps(level, _mm256_loadu_ps(bk)));
        for(int g = 0; g < 8; g += 2){
            const __m256i w0 = open(g), w1 = open(g + 1);
            s0 = _mm256_fmadd_ps(dots(a + 32 * g, al + 32 * g, w0), _mm256_broadcast_ss(as + g), s0);
            s1 = _mm256_fmadd_ps(dots(a + 32 * g + 32, al + 32 * g + 32, w1), _mm256_broadcast_ss(as + g + 1), s1);
            if constexpr(TWO){
                z0 = _mm256_fmadd_ps(dots(b + 32 * g, bl + 32 * g, w0), _mm256_broadcast_ss(bs + g), z0);
                z1 = _mm256_fmadd_ps(dots(b + 32 * g + 32, bl + 32 * g + 32, w1), _mm256_broadcast_ss(bs + g + 1), z1);
            }
        }
    }
    out[0] = deepSum(_mm256_add_ps(s0, s1));
    if constexpr(TWO) out[step] = deepSum(_mm256_add_ps(z0, z1));
}

inline bool deepHostType(int type) { return hostVnni() && (type == 41 || type == 19); }

// un experto con las palabras que lo piden, de la entrada a la salida.
// cada hilo empieza por uno distinto y ayuda a los demas cuando acaba, asi nadie espera a que terminen todos
struct DeepJob {
    static constexpr int ROWS = 64;
    Matrix up, down;                 // la puerta y el valor van juntos en up
    std::vector<const float*> from;
    std::vector<float*> to;
    std::vector<float> words, both, gate, made;
    DeepInput quick[2];
    HostPacked slow[2];
    std::atomic<int> stage{0}, next[2], left[2];

    void enter(int side, const float* x, const Matrix& m) {
        const int count = (int)from.size() * m.cols;
        if(deepHostType(m.type)) quick[side].fill(x, count);
        else slow[side].fill(x, count);
        next[side] = 0;
        left[side] = (m.rows + ROWS - 1) / ROWS;
    }
    void rows(int side, const Matrix& m, int first, float* out) {
        const int end = std::min(m.rows, first + ROWS), many = (int)from.size();
        if(!deepHostType(m.type)){
            HostProduct p;
            p.weight = m;
            p.input = &slow[side];
            p.output = out;
            p.count = many;
            if(hostVnni()) productRowsOf<false, true>(p, first, end);
            else productRowsOf<false, false>(p, first, end);
            return;
        }
        for(int r = first; r < end; r++) for(int t = 0; t < many; t += 2){
            const uint8_t* row = m.data + (uint64_t)r * m.stride;
            const size_t at = (size_t)t * m.cols;
            float* here = out + (size_t)t * m.rows + r;
            const bool two = t + 1 < many;
            if(m.type == 41) two ? deepOneBit<true>(row, m.cols, quick[side], at, here, m.rows) : deepOneBit<false>(row, m.cols, quick[side], at, here, m.rows);
            else two ? deepBitAndHalf<true>(row, m.cols, quick[side], at, here, m.rows) : deepBitAndHalf<false>(row, m.cols, quick[side], at, here, m.rows);
        }
    }
    // hace un pedazo si queda alguno por tomar
    bool step() {
        int now = stage.load(std::memory_order_acquire);
        const size_t many = from.size(), wide = up.cols, half = up.rows / 2;
        if(now == 0){
            if(!stage.compare_exchange_strong(now, 1)) return false;
            words.resize(many * wide);
            both.resize(many * up.rows);
            gate.resize(many * half);
            made.resize(many * down.rows);
            for(size_t t = 0; t < many; t++) memcpy(&words[t * wide], from[t], wide * 4);
            enter(0, words.data(), up);
            stage.store(2, std::memory_order_release);
            return true;
        }
        if(now != 2 && now != 4) return false;
        const int side = now == 4;
        const Matrix& m = side ? down : up;
        // se mira antes de tomar: el que espera pregunta millones de veces y el contador daba la vuelta
        if(next[side].load(std::memory_order_relaxed) * ROWS >= m.rows) return false;
        const int first = next[side].fetch_add(1, std::memory_order_relaxed) * ROWS;
        if(first >= m.rows) return false;
        rows(side, m, first, side ? made.data() : both.data());
        if(left[side].fetch_sub(1, std::memory_order_acq_rel) > 1) return true;
        if(side) for(size_t t = 0; t < many; t++) memcpy(to[t], &made[t * down.rows], down.rows * 4);
        else{
            for(size_t t = 0; t < many; t++){
                float* v = &both[t * up.rows];
                for(size_t k = 0; k < half; k++){
                    v[k] = std::min(v[k], 10.f);
                    v[half + k] = std::min(std::max(v[half + k], -10.f), 10.f);
                }
                hostSwiglu(v, v + half, half);
                memcpy(&gate[t * half], v, half * 4);
            }
            enter(1, gate.data(), down);
        }
        stage.store(side ? 5 : 4, std::memory_order_release);
        return true;
    }
};

inline void deepTogether(ThreadPool& pool, std::vector<std::unique_ptr<DeepJob>>& jobs, int count) {
    pool.run((int)pool.threads.size() + 1, [&](int me){
        for(bool open = true; open;){
            open = false;
            bool did = false;
            for(int k = 0; k < count; k++){
                DeepJob& job = *jobs[(me + k) % count];
                while(job.step()) did = true;
                open = open || job.stage.load(std::memory_order_acquire) != 5;
                if(did && k) break;
            }
            if(open && !did) _mm_pause();
            open = open || did;
        }
    });
}
