#pragma once

// pocos tokens (2 a 8) en los tensor cores de 16 bits, desde las rtx 30: cada peso cuantizado se abre una sola vez a f16
// y esa lectura sirve para todos los tokens, en vez de dos pasadas int8 con sus escalas. verificar 8 tokens lee casi lo
// mismo que verificar uno y los kernels quedan cerca de lo que da la memoria
inline const std::string halfTileSource = std::string()
    + R"(
__device__ __forceinline__ u32 h2add(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ u32 h2fma(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ u32 h2(float x, float y) { u32 r; asm("{ .reg .b16 l, h; cvt.rn.f16.f32 l, %1; cvt.rn.f16.f32 h, %2; mov.b32 %0, {l, h}; }" : "=r"(r) : "f"(x), "f"(y)); return r; }
__device__ __forceinline__ u32 h1(float x) { u32 r; asm("{ .reg .b16 l; cvt.rn.f16.f32 l, %1; mov.b32 %0, {l, l}; }" : "=r"(r) : "f"(x)); return r; }
__device__ __forceinline__ void halfMma(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// un token puede traer algun valor que no cabe en f16: se recorta en vez de volverse infinito
__device__ __forceinline__ u32 clampPair(float x, float y) { return h2(fminf(fmaxf(x, -65504.0f), 65504.0f), fminf(fmaxf(y, -65504.0f), 65504.0f)); }
// cuatro enteros de 0 a 255 a dos pares f16: 1024 + v tiene los bits 0x6400 | v, asi restar 1024 da el entero exacto
__device__ __forceinline__ void openBytes(u32 v, u32 bias, u32 scale, u32 shift, u32& p, u32& q) {
    p = h2fma(h2add(__byte_perm(v, 0x64u, 0x4140u), bias), scale, shift);
    q = h2fma(h2add(__byte_perm(v, 0x64u, 0x4342u), bias), scale, shift);
}

template<int TYPE>
__device__ __forceinline__ void tileRows(const u8* weights, u64 rowBytes, const float* x, float* output, int rows, int cols, int count, const GridTables& t) {
    __shared__ float parts[8][32][4];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    int base = blockIdx.x * 16;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int bytes = blockBytes(TYPE);
    bool some = gid < count;
    const float* mine = x + (u64)gid * cols;
    bool has[2] = {base + gid < rows, base + gid + 8 < rows};
    for(int sb = warp; sb < cols / 256; sb += 8){
        const u8* block[2];
        u32 low[2][4][2], top[2][4], sm[2][4];
        float d[2], dm[2];
        #pragma unroll
        for(int s = 0; s < 2; s++){
            block[s] = weights + rowBytes * (u64)(has[s] ? base + gid + 8 * s : 0) + (u64)sb * bytes;
            const u8* b = block[s];
            if(TYPE == 13 || TYPE == 12){
                uint4 head = __ldg((const uint4*)b);
                d[s] = half((u16)head.x); dm[s] = half((u16)(head.x >> 16));
                sm[s][0] = head.y & 0x3f3f3f3fu;
                sm[s][1] = (head.w & 0x0f0f0f0fu) | ((head.y >> 2) & 0x30303030u);
                sm[s][2] = head.z & 0x3f3f3f3fu;
                sm[s][3] = ((head.w >> 4) & 0x0f0f0f0fu) | ((head.z >> 2) & 0x30303030u);
                if(TYPE == 13){ top[s][0] = __ldg((const u32*)(b + 16 + 4 * tig)); top[s][1] = __ldg((const u32*)(b + 32 + 4 * tig)); }
                #pragma unroll
                for(int k = 0; k < 4; k++){
                    const u8* qs = b + (TYPE == 13 ? 48 : 16) + 32 * k;
                    low[s][k][0] = __ldg((const u32*)(qs + 4 * tig));
                    low[s][k][1] = __ldg((const u32*)(qs + 16 + 4 * tig));
                }
            }
            if(TYPE == 14){
                d[s] = half(word(b + 208));
                #pragma unroll
                for(int z = 0; z < 2; z++){
                    const u8* ql = b + 64 * z;
                    low[s][2 * z][0] = pairLoad(ql + 4 * tig); low[s][2 * z][1] = pairLoad(ql + 16 + 4 * tig);
                    low[s][2 * z + 1][0] = pairLoad(ql + 32 + 4 * tig); low[s][2 * z + 1][1] = pairLoad(ql + 48 + 4 * tig);
                    top[s][2 * z] = pairLoad(b + 128 + 32 * z + 4 * tig); top[s][2 * z + 1] = pairLoad(b + 144 + 32 * z + 4 * tig);
                    sm[s][2 * z] = pairLoad(b + 192 + 8 * z); sm[s][2 * z + 1] = pairLoad(b + 196 + 8 * z);
                }
            }
        }
        #pragma unroll
        for(int g = 0; g < 8; g++){
            const float4* from = (const float4*)(mine + sb * 256 + g * 32);
            u32 p[2][2], q[2][2];
            #pragma unroll
            for(int s = 0; s < 2; s++){
                if(TYPE == 13 || TYPE == 12){
                    int sh = 8 * (g & 3);
                    u32 scale = h1(d[s] * (float)((sm[s][g >> 2] >> sh) & 255u)), off = h1(-dm[s] * (float)((sm[s][2 + (g >> 2)] >> sh) & 255u));
                    #pragma unroll
                    for(int h = 0; h < 2; h++){
                        u32 v = (low[s][g / 2][h] >> (4 * (g & 1))) & 0x0F0F0F0Fu;
                        if(TYPE == 13) v |= ((top[s][h] >> g) & 0x01010101u) << 4;
                        openBytes(v, 0xE400E400u, scale, off, p[s][h], q[s][h]);
                    }
                }
                if(TYPE == 14){
                    int z = g / 4, k = g & 3;
                    #pragma unroll
                    for(int h = 0; h < 2; h++){
                        u32 v = ((low[s][2 * z + (k & 1)][h] >> ((k >> 1) * 4)) & 0x0F0F0F0Fu) | (((top[s][2 * z + h] >> (2 * k)) & 0x03030303u) << 4);
                        u32 scale = h1(d[s] * (float)(i8)(sm[s][2 * z + (k >> 1)] >> (16 * (k & 1) + 8 * h)));
                        openBytes(v, 0xE420E420u, scale, 0, p[s][h], q[s][h]);
                    }
                }
            }
            #pragma unroll
            for(int h = 0; h < 2; h++){
                u32 b0 = 0, b1 = 0;
                if(some){ float4 v = __ldg(from + 4 * h + tig); b0 = clampPair(v.x, v.y); b1 = clampPair(v.z, v.w); }
                halfMma(acc, p[0][h], p[1][h], q[0][h], q[1][h], b0, b1);
            }
        }
    }
    #pragma unroll
    for(int e = 0; e < 4; e++) parts[warp][lane][e] = acc[e];
    __syncthreads();
    if(warp > 0) return;
    #pragma unroll
    for(int e = 0; e < 4; e++){
        int token = 2 * tig + (e & 1), side = e >> 1;
        float v = 0.0f;
        #pragma unroll
        for(int w = 0; w < 8; w++) v += parts[w][lane][e];
        if(token < count && has[side]) output[(u64)token * rows + base + gid + 8 * side] = v;
    }
}
#define TILE_ROWS(T) extern "C" __global__ void __launch_bounds__(256) tileRows##T(const u8* weights, u64 rowBytes, const float* x, float* output, int rows, int cols, int count, GridTables t) { tileRows<T>(weights, rowBytes, x, output, rows, cols, count, t); }
TILE_ROWS(12)
TILE_ROWS(13)
TILE_ROWS(14)

// Q8_0: 34 bytes por cada 32 pesos, asi que cada warp trae 16 filas de 272 bytes seguidas y las lee de la memoria compartida
extern "C" __global__ void __launch_bounds__(256) tileRows8(const u8* weights, u64 rowBytes, const float* x, float* output, int rows, int cols, int count, GridTables t) {
    __shared__ __align__(16) uint4 stage[8 * 272];
    __shared__ float parts[8][32][4];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    int base = blockIdx.x * 16;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool some = gid < count;
    const float* mine = x + (u64)gid * cols;
    bool has[2] = {base + gid < rows, base + gid + 8 < rows};
    uint4* room = stage + warp * 272;
    for(int sb = warp; sb < cols / 256; sb += 8){
        const u8* b[2];
        for(int i = lane; i < 272; i += 32){ int r = base + i / 17; if(r < rows) room[i] = __ldg((const uint4*)(weights + rowBytes * (u64)r + (u64)sb * 272) + i % 17); }
        __syncwarp();
        b[0] = (const u8*)(room + 17 * gid); b[1] = (const u8*)(room + 17 * (gid + 8));
        #pragma unroll
        for(int g = 0; g < 8; g++){
            const float4* from = (const float4*)(mine + sb * 256 + g * 32);
            u32 p[2][2], q[2][2];
            #pragma unroll
            for(int s = 0; s < 2; s++){
                const u8* at = b[s] + 34 * g;
                u32 raw = *(const u16*)at, scale = raw | raw << 16;
                #pragma unroll
                for(int h = 0; h < 2; h++){
                    const u8* w = at + 2 + 16 * h + 4 * tig;
                    u32 v;
                    if(g & 1) v = *(const u32*)w;
                    else {
                        u32 lo = *(const u32*)(w - 2), hi = *(const u32*)(w + 2);
                        v = __byte_perm(lo, hi, 0x5432u);
                    }
                    openBytes(v ^ 0x80808080u, 0xE480E480u, scale, 0, p[s][h], q[s][h]);
                }
            }
            #pragma unroll
            for(int h = 0; h < 2; h++){
                u32 b0 = 0, b1 = 0;
                if(some){ float4 v = __ldg(from + 4 * h + tig); b0 = clampPair(v.x, v.y); b1 = clampPair(v.z, v.w); }
                halfMma(acc, p[0][h], p[1][h], q[0][h], q[1][h], b0, b1);
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for(int e = 0; e < 4; e++) parts[warp][lane][e] = acc[e];
    __syncthreads();
    if(warp > 0) return;
    #pragma unroll
    for(int e = 0; e < 4; e++){
        int token = 2 * tig + (e & 1), side = e >> 1;
        float v = 0.0f;
        #pragma unroll
        for(int w = 0; w < 8; w++) v += parts[w][lane][e];
        if(token < count && has[side]) output[(u64)token * rows + base + gid + 8 * side] = v;
    }
}

__device__ __forceinline__ u32 brainPair(u32 raw) { return h2(__int_as_float(raw << 16), __int_as_float(raw & 0xFFFF0000u)); }

// bajada de las hiperconexiones partida por columnas: cada bloque suma solo su tramo y la subida junta los tramos
extern "C" __global__ void hyperDown(const u8* first, const u8* second, u64 rowBytes, int firstRows, int rows, const float* x, int cols, int count, float* partial) {
    __shared__ float parts[8][32][4];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    int base = blockIdx.x * 16, split = blockIdx.y;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool has[2] = {base + gid < rows, base + gid + 8 < rows};
    const u8* line[2];
    #pragma unroll
    for(int s = 0; s < 2; s++){ int r = has[s] ? base + gid + 8 * s : 0; line[s] = r >= firstRows ? second + rowBytes * (r - firstRows) : first + rowBytes * r; }
    int span = cols / 8 / 64;
    const float* mine = x + (u64)gid * cols;
    for(int c = warp; c < span; c += 8){
        int col = split * (cols / 8) + c * 64;
        uint2 w[2][4];
        #pragma unroll
        for(int k = 0; k < 4; k++){ w[0][k] = __ldg((const uint2*)(line[0] + 2 * (col + 16 * k + 4 * tig))); w[1][k] = __ldg((const uint2*)(line[1] + 2 * (col + 16 * k + 4 * tig))); }
        #pragma unroll
        for(int k = 0; k < 4; k++){
            u32 b0 = 0, b1 = 0;
            if(gid < count){ float4 v = __ldg((const float4*)(mine + col + 16 * k + 4 * tig)); b0 = clampPair(v.x, v.y); b1 = clampPair(v.z, v.w); }
            halfMma(acc, brainPair(w[0][k].x), brainPair(w[1][k].x), brainPair(w[0][k].y), brainPair(w[1][k].y), b0, b1);
        }
    }
    #pragma unroll
    for(int e = 0; e < 4; e++) parts[warp][lane][e] = acc[e];
    __syncthreads();
    if(warp > 0) return;
    #pragma unroll
    for(int e = 0; e < 4; e++){
        int token = 2 * tig + (e & 1), side = e >> 1;
        float v = 0.0f;
        #pragma unroll
        for(int w = 0; w < 8; w++) v += parts[w][lane][e];
        if(token < count && has[side]) partial[((u64)split * 8 + token) * 512 + base + gid + 8 * side] = v;
    }
}

// subida: junta los tramos, aplica la puerta y mezcla las HC corrientes; 4 warps por cada 16 filas de salida
extern "C" __global__ void hyperUp(const u8* weights, u64 rowBytes, const float* partial, const float* xn, float* x, float* injected, int injects, int count) {
    __shared__ __align__(16) u32 low[8][HCR / 2];
    __shared__ float parts[2][HC][32][4];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    for(int i = tid; i < count * HCR / 2; i += blockDim.x){
        int token = i / (HCR / 2), at = i % (HCR / 2) * 2;
        float a = 0.0f, b = 0.0f;
        #pragma unroll
        for(int s = 0; s < 8; s++){ float2 v = __ldg((const float2*)(partial + ((u64)s * 8 + token) * 512 + at)); a += v.x; b += v.y; }
        a *= 0.25f; b *= 0.25f;
        low[token][at / 2] = h2(a * gateOf(a), b * gateOf(b));
    }
    if(blockIdx.x == 0 && tid < count * injects){
        float v = 0.0f;
        #pragma unroll
        for(int s = 0; s < 8; s++) v += partial[((u64)s * 8 + tid / injects) * 512 + HCR + tid % injects];
        injected[tid] = v;
    }
    __syncthreads();
    int team = warp / HC, c = warp % HC, base = (blockIdx.x * 2 + team) * 16;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const u8* line = weights + rowBytes * (u64)(c * HIDDEN + base + gid);
    #pragma unroll 1
    for(int k = 0; k < HCR / 16; k += 4){
        uint2 w[2][4];
        #pragma unroll
        for(int j = 0; j < 4; j++){ w[0][j] = __ldg((const uint2*)(line + 2 * (16 * (k + j) + 4 * tig))); w[1][j] = __ldg((const uint2*)(line + 8 * rowBytes + 2 * (16 * (k + j) + 4 * tig))); }
        #pragma unroll
        for(int j = 0; j < 4; j++){
            const u32* b = low[gid] + 8 * (k + j) + 2 * tig;
            u32 b0 = gid < count ? b[0] : 0, b1 = gid < count ? b[1] : 0;
            halfMma(acc, brainPair(w[0][j].x), brainPair(w[1][j].x), brainPair(w[0][j].y), brainPair(w[1][j].y), b0, b1);
        }
    }
    #pragma unroll
    for(int e = 0; e < 4; e++){
        int token = 2 * tig + (e & 1), d = base + gid + 8 * (e >> 1);
        parts[team][c][lane][e] = token < count ? xn[(u64)token * HCW + c * HIDDEN + d] * gateOf(acc[e]) : 0.0f;
    }
    __syncthreads();
    if(c != 0) return;
    #pragma unroll
    for(int e = 0; e < 4; e++){
        int token = 2 * tig + (e & 1), d = base + gid + 8 * (e >> 1);
        float v = 0.0f;
        #pragma unroll
        for(int s = 0; s < HC; s++) v += parts[team][s][lane][e];
        if(token < count) x[(u64)token * HIDDEN + d] = (1.0f / HC) * v;
    }
}

// lee N palabras desde una direccion par con cargas alineadas
template<int N>
__device__ __forceinline__ void wordsAt(const u8* p, u32* out) {
    const u32* a = (const u32*)((u64)p & ~3ull);
    int shift = ((u64)p & 3) * 8;
    u32 before = a[0];
    #pragma unroll
    for(int i = 0; i < N; i++){ u32 next = a[i + 1]; out[i] = __funnelshift_r(before, next, shift); before = next; }
}
__device__ __forceinline__ void signPairs(u32& p, u32& q, u32 bits) {
    p ^= ((bits & 1u) << 15) | ((bits & 2u) << 30);
    q ^= ((bits & 4u) << 13) | ((bits & 8u) << 28);
}

// las filas de una pieza de 256 pesos que lee cada hilo del cuarteto: dos grupos de 32 seguidos, casi todo en bytes contiguos
template<int TYPE> struct Piece { u32 a[8], b[8], scale[2], shift[2]; };
template<> struct Piece<8> { u32 a[16], scale[2]; };
template<> struct Piece<14> { u32 a[16], b[8], scale[4]; };

template<int TYPE>
__device__ __forceinline__ void readPiece(const u8* b, int tig, Piece<TYPE>& o) {
    if(TYPE == 23){
        uint2 head = *(const uint2*)b;
        float d = half((u16)head.x);
        #pragma unroll
        for(int i = 0; i < 4; i++){ uint2 x = ((const uint2*)(b + 8 + 32 * tig))[i]; o.a[2 * i] = x.x; o.a[2 * i + 1] = x.y; }
        #pragma unroll
        for(int k = 0; k < 2; k++){
            int g = 2 * tig + k;
            int ls = ((head.y >> (4 * g)) & 15) | (((head.x >> (16 + 2 * g)) & 3) << 4);
            o.scale[k] = h1(d * (float)(ls - 32));
        }
    }
    if(TYPE == 21){
        float d = half(*(const u16*)b);
        wordsAt<4>(b + 2 + 16 * tig, o.a);
        wordsAt<2>(b + 74 + 8 * tig, o.b);
        o.b[2] = *(const u16*)(b + 66 + 2 * tig);
        u32 sc = b[106 + tig];
        o.scale[0] = h1(d * (float)(1 + 2 * (sc & 15)));
        o.scale[1] = h1(d * (float)(1 + 2 * (sc >> 4)));
    }
    if(TYPE == 18){
        float d = half(*(const u16*)b);
        wordsAt<4>(b + 2 + 16 * tig, o.a);
        wordsAt<2>(b + 66 + 8 * tig, o.b);
        o.scale[0] = h1(d * (0.5f + (float)(o.b[0] >> 28)) * 0.5f);
        o.scale[1] = h1(d * (0.5f + (float)(o.b[1] >> 28)) * 0.5f);
    }
    if(TYPE == 12){
        uint4 head = *(const uint4*)b, x = *(const uint4*)(b + 16 + 32 * tig), y = *(const uint4*)(b + 32 + 32 * tig);
        o.a[0] = x.x; o.a[1] = x.y; o.a[2] = x.z; o.a[3] = x.w; o.a[4] = y.x; o.a[5] = y.y; o.a[6] = y.z; o.a[7] = y.w;
        float d = half((u16)head.x), dm = half((u16)(head.x >> 16));
        u32 sc = tig < 2 ? head.y & 0x3f3f3f3fu : (head.w & 0x0f0f0f0fu) | ((head.y >> 2) & 0x30303030u);
        u32 mn = tig < 2 ? head.z & 0x3f3f3f3fu : ((head.w >> 4) & 0x0f0f0f0fu) | ((head.z >> 2) & 0x30303030u);
        #pragma unroll
        for(int k = 0; k < 2; k++){
            int at = 8 * ((2 * tig + k) & 3);
            o.scale[k] = h1(d * (float)((sc >> at) & 255u));
            o.shift[k] = h1(-dm * (float)((mn >> at) & 255u));
        }
    }
}
template<>
__device__ __forceinline__ void readPiece<8>(const u8* b, int tig, Piece<8>& o) {
    #pragma unroll
    for(int k = 0; k < 2; k++){
        const u8* at = b + 34 * (2 * tig + k);
        u32 d = *(const u16*)at;
        o.scale[k] = d | d << 16;
        wordsAt<8>(at + 2, o.a + 8 * k);
    }
}
template<>
__device__ __forceinline__ void readPiece<14>(const u8* b, int tig, Piece<14>& o) {
    float d = half(*(const u16*)(b + 208));
    wordsAt<16>(b + 64 * (tig >> 1), o.a);
    wordsAt<8>(b + 128 + 32 * (tig >> 1), o.b);
    #pragma unroll
    for(int k = 0; k < 4; k++) o.scale[k] = h1(d * (float)(i8)b[192 + 4 * tig + k]);
}

)"
    + R"(
// el trozo j (0 a 15) de 4 pesos del hilo, ya en f16
template<int TYPE>
__device__ __forceinline__ void openPiece(const Piece<TYPE>& o, int tig, int j, const u32* grid, const u32* nl, u32& p, u32& q) {
    int k = j >> 3, i = j & 7;
    if(TYPE == 23){
        u32 raw = (o.a[4 * k + (i & 3)] >> (i & 4)) & 0x0F0F0F0Fu;
        openBytes((u32)table16(nl[0], nl[1], nl[2], nl[3], raw) ^ 0x80808080u, 0xE480E480u, o.scale[k], 0, p, q);
    }
    if(TYPE == 21 || TYPE == 18){
        u32 at = (o.a[2 * k + (i >> 2)] >> (8 * (i & 3))) & 255u, bits;
        if(TYPE == 21){
            at |= ((o.b[2] >> (8 * k + i)) & 1u) << 8;
            bits = o.b[k] >> (4 * i);
        } else {
            u32 seven = (o.b[k] >> (7 * (i >> 1))) & 127u;
            bits = (seven | ((__popc(seven) & 1u) << 7)) >> (4 * (i & 1));
        }
        openBytes(grid[at], 0xE400E400u, o.scale[k], 0, p, q);
        signPairs(p, q, bits);
    }
    if(TYPE == 12){
        u32 v = (o.a[i] >> (4 * k)) & 0x0F0F0F0Fu;
        openBytes(v, 0xE400E400u, o.scale[k], o.shift[k], p, q);
    }
}

template<>
__device__ __forceinline__ void openPiece<8>(const Piece<8>& o, int tig, int j, const u32* grid, const u32* nl, u32& p, u32& q) {
    openBytes(o.a[j] ^ 0x80808080u, 0xE480E480u, o.scale[j >> 3], 0, p, q);
}
template<>
__device__ __forceinline__ void openPiece<14>(const Piece<14>& o, int tig, int j, const u32* grid, const u32* nl, u32& p, u32& q) {
    int half2 = tig & 1, k = 2 * half2 + (j >> 3);
    u32 v = ((o.a[j] >> (4 * half2)) & 0x0F0F0F0Fu) | (((o.b[j & 7] >> (2 * k)) & 0x03030303u) << 4);
    openBytes(v, 0xE420E420u, o.scale[j >> 2], 0, p, q);
}

// equipos de hasta 4 tokens por experto con tensor cores: 8 warps de 16 filas, la entrada se abre a f16 una vez por bloque
template<int TYPE>
__device__ __forceinline__ void tileTeam(const StagedSet& set, const float* source, int inputStride, int rows, int cols, const GridTables& t) {
    extern __shared__ __align__(16) u8 stage[];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int which = set.count - 1 - (int)(blockIdx.y / set.per), seat = blockIdx.y % set.per;
    if(which < 0) return;
    int pair[4] = {seat, -1, -1, -1};
    if(set.team[which]){
        int4 crew = __ldg((const int4*)set.team[which] + seat);
        pair[0] = crew.x;
        pair[1] = crew.y;
        pair[2] = crew.z;
        pair[3] = crew.w;
    } else if(((const int*)set.used[which])[seat] == 0) return;
    if(pair[0] < 0) return;
    int size = pair[1] < 0 ? 1 : pair[2] < 0 ? 2 : pair[3] < 0 ? 3 : 4;
    const int* inputs = (const int*)set.input[which];
    // cada paso son 32 palabras: hilo del cuarteto, mitad y token, asi nadie choca al leer
    const int entries = TYPE == 21 ? 512 : TYPE == 18 ? 256 : 0;
    u32* grid = (u32*)stage;
    u32* staged = grid + entries;
    // el trozo de 256 pesos de las 16 filas del warp, traido con lecturas seguidas
    const int wide = TYPE == 8 ? 18 : TYPE == 14 ? 14 : TYPE == 23 || TYPE == 12 ? 9 : 8, reads = (16 * wide + 31) / 32;
    u8* mine = (u8*)(staged + 2 * cols) + warp * 16 * wide * 16;
    for(int i = tid; i < entries; i += blockDim.x) grid[i] = __ldg((TYPE == 21 ? t.iq3s : t.iq3xxs) + i);
    int half4 = cols / 4;
    for(int i = tid; i < size * half4; i += blockDim.x){
        int m = i / half4, chunk = i - m * half4;
        int row = inputs ? inputs[pair[m]] : pair[m] + set.shift[which];
        const float* line = source + (u64)row * inputStride;
        int sb = chunk >> 6, in = chunk & 63, step = sb * 16 + (in & 15), who = in >> 4;
        float4 v = __ldg((const float4*)line + chunk);
        u32* into = staged + step * 32 + who * 8 + m;
        into[0] = clampPair(v.x, v.y);
        into[4] = clampPair(v.z, v.w);
    }
    __syncthreads();
    int slot = ((const int*)set.slot[which])[pair[0]];
    u64 rowBytes = set.rowBytes[which];
    int r0 = blockIdx.x * 128 + warp * 16 + gid, r1 = r0 + 8;
    const u8* base = (const u8*)set.weights[which] + set.expertBytes[which] * slot;
    bool has0 = r0 < rows, has1 = r1 < rows;
    const u8* first = base + rowBytes * (blockIdx.x * 128 + warp * 16);
    const int bytes = TYPE == 8 ? 272 : blockBytes(TYPE);
    u32 nl[4] = {0, 0, 0, 0};
    if(TYPE == 23){ uint4 v = __ldg((const uint4*)t.iq4nl); nl[0] = v.x; nl[1] = v.y; nl[2] = v.z; nl[3] = v.w; }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int blocks = cols / 256;
    uint4 ahead[reads];
    int off0 = (int)((u64)(first + rowBytes * gid) & 15), off1 = (int)((u64)(first + rowBytes * (gid + 8)) & 15), stepOff = bytes & 15;
    auto ask = [&](int sb){
        #pragma unroll
        for(int j = 0; j < reads; j++){
            int at = j * 32 + lane, r = at / wide, q = at % wide;
            if(r < 16 && first + rowBytes * r < base + rowBytes * rows) ahead[j] = __ldg((const uint4*)((u64)(first + rowBytes * r + sb * bytes) & ~15ull) + q);
        }
    };
    ask(0);
    for(int sb = 0; sb < blocks; sb++){
        __syncwarp();
        #pragma unroll
        for(int j = 0; j < reads; j++) if(j * 32 + lane < 16 * wide) ((uint4*)mine)[j * 32 + lane] = ahead[j];
        __syncwarp();
        if(sb + 1 < blocks) ask(sb + 1);
        Piece<TYPE> now0, now1;
        readPiece<TYPE>(mine + gid * wide * 16 + ((off0 + sb * stepOff) & 15), tig, now0);
        readPiece<TYPE>(mine + (gid + 8) * wide * 16 + ((off1 + sb * stepOff) & 15), tig, now1);
        const u32* b = staged + sb * 512 + tig * 8 + gid;
        #pragma unroll
        for(int j = 0; j < 16; j++){
            u32 p0, q0, p1, q1;
            openPiece<TYPE>(now0, tig, j, grid, nl, p0, q0);
            openPiece<TYPE>(now1, tig, j, grid, nl, p1, q1);
            u32 b0 = gid < size ? b[j * 32] : 0, b1 = gid < size ? b[j * 32 + 4] : 0;
            halfMma(acc, p0, p1, q0, q1, b0, b1);
        }
    }
    if(tig > 1) return;
    #pragma unroll
    for(int c = 0; c < 2; c++){
        int m = 2 * tig + c;
        if(m >= size) continue;
        float* output = (float*)set.output[which] + (u64)pair[m] * rows;
        if(has0) output[r0] = acc[c];
        if(has1) output[r1] = acc[2 + c];
    }
}
#define TILE_TEAM(T) extern "C" __global__ void __launch_bounds__(256) tileTeam##T(StagedSet set, const float* source, int inputStride, int rows, int cols, GridTables t) { tileTeam<T>(set, source, inputStride, rows, cols, t); }
TILE_TEAM(8)
TILE_TEAM(12)
TILE_TEAM(14)
TILE_TEAM(18)
TILE_TEAM(21)
TILE_TEAM(23)

// producto de matrices en media precision para leer: los tensor cores suman unas pocas veces en f16, donde la tarjeta
// va al doble que sumando en f32, y cada par de pasos se pasa a f32 para no perder precision
__device__ __forceinline__ void quickMma(u32* h, const u32* a, const u32* b) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};" : "+r"(h[0]), "+r"(h[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
__device__ __forceinline__ void openPair(float& x, float& y, u32 h) {
#if __CUDA_ARCH__ >= 800
    asm("{.reg .b16 l, m; mov.b32 {l, m}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, m;}" : "=f"(x), "=f"(y) : "r"(h));
#endif
}
__device__ __forceinline__ int quickCell(int row, int cell) { return row * 64 + (((cell ^ (row >> 1)) & 3) << 4); }

// un bloque hace 128 filas x 128 tokens: 8 warps de 64 filas x 32 tokens
extern "C" __global__ void __launch_bounds__(256, 2) quickMatrix(const u32* weights, const u32* input, float* output, int rows, int count, int cols) {
    const int ACROSS = 4, TALL = 128, WIDE = 128;
    __shared__ __align__(16) u8 room[2][(TALL + WIDE) * 64];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int tall = (rows + TALL - 1) / TALL, wide = (count + WIDE - 1) / WIDE;
    // los bloques vecinos comparten el lado mas largo, asi casi todo sale de la cache de la tarjeta
    int row0 = (tall <= wide ? blockIdx.x : blockIdx.y) * TALL, token0 = (tall <= wide ? blockIdx.y : blockIdx.x) * WIDE;
    int mineRow = (warp / ACROSS) * 64, mineToken = (warp % ACROSS) * 32;
    auto issue = [&](int k, int st) {
        #pragma unroll
        for(int i = tid; i < (TALL + WIDE) * 4; i += 256){
            int r = i >> 2, cell = i & 3;
            bool left = r < TALL;
            int at = left ? row0 + r : token0 + r - TALL;
            bool real = at < (left ? rows : count);
            copyAsync(room[st] + quickCell(r, cell), (const u8*)(left ? weights : input) + (real ? (u64)at * cols * 2 + k * 2 + cell * 16 : 0), real);
        }
        copyCommit();
    };
    float sum[4][4][4];
    #pragma unroll
    for(int i = 0; i < 64; i++) sum[i >> 4][(i >> 2) & 3][i & 3] = 0.0f;
    u32 part[4][4][2];
    #pragma unroll
    for(int i = 0; i < 32; i++) part[i >> 3][(i >> 1) & 3][i & 1] = 0;
    issue(0, 0);
    for(int k = 0; k < cols; k += 32){
        int st = (k >> 5) & 1;
        if(k + 32 < cols) issue(k + 32, st ^ 1);
        if(k + 32 < cols) copyWaitOne(); else copyWaitAll();
        __syncthreads();
        // una sola direccion por celda: las filas de cada cuadro quedan a distancias fijas
        const u8* left[4];
        const u8* right[4];
        #pragma unroll
        for(int c = 0; c < 4; c++){
            left[c] = room[st] + mineRow * 64 + quickCell(gid, c) + 4 * tig;
            right[c] = room[st] + (TALL + mineToken) * 64 + quickCell(gid, c) + 4 * tig;
        }
        #pragma unroll
        for(int kk = 0; kk < 2; kk++){
            u32 b[4][2];
            #pragma unroll
            for(int i = 0; i < 4; i++){ b[i][0] = *(const u32*)(right[2 * kk] + i * 512); b[i][1] = *(const u32*)(right[2 * kk + 1] + i * 512); }
            #pragma unroll
            for(int i = 0; i < 4; i++){
                u32 a[4] = {*(const u32*)(left[2 * kk] + i * 1024), *(const u32*)(left[2 * kk] + i * 1024 + 512), *(const u32*)(left[2 * kk + 1] + i * 1024), *(const u32*)(left[2 * kk + 1] + i * 1024 + 512)};
                #pragma unroll
                for(int j = 0; j < 4; j++) quickMma(part[i][j], a, b[j]);
            }
        }
        if(st == 1 || k + 32 >= cols){
            #pragma unroll
            for(int i = 0; i < 32; i++){
                float x = 0.0f, y = 0.0f;
                openPair(x, y, part[i >> 3][(i >> 1) & 3][i & 1]);
                sum[i >> 3][(i >> 1) & 3][2 * (i & 1)] += x;
                sum[i >> 3][(i >> 1) & 3][2 * (i & 1) + 1] += y;
                part[i >> 3][(i >> 1) & 3][i & 1] = 0;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i = 0; i < 32; i++){
        int r = row0 + mineRow + (i >> 3) * 16 + (i & 1) * 8 + gid, t = token0 + mineToken + ((i >> 1) & 3) * 8 + 2 * tig;
        if(r >= rows) continue;
        if(t < count) output[(u64)t * rows + r] = sum[i >> 3][(i >> 1) & 3][2 * (i & 1)];
        if(t + 1 < count) output[(u64)(t + 1) * rows + r] = sum[i >> 3][(i >> 1) & 3][2 * (i & 1) + 1];
    }
}
)";
