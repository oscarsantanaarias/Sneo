#pragma once

// expertos nvfp4 al escribir y al verificar borradores, en los tensor cores: pesos de 4 bits por activaciones de 16
// cada peso se abre una sola vez a f16 (el codigo por su escala entra exacto) y sirve para los 4 tokens del equipo,
// asi verificar 4 u 8 tokens cuesta casi lo mismo que uno. la mma m16n8k16 f16 existe desde las rtx 30
const char* nvTileSource = R"(
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

struct StagedSet {
    int count;
    int per;
    int type[4];
    int shift[4];
    u64 weights[4];
    u64 rowBytes[4];
    u64 expertBytes[4];
    u64 slot[4];
    u64 used[4];
    u64 input[4];
    u64 output[4];
    u64 team[4];
};

__device__ __forceinline__ u32 mulPair(u32 a, u32 b) {
    u32 r;
    asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ u32 halfPair(float x, float y) {
    u32 r;
    asm("{ .reg .b16 l, h; cvt.rn.f16.f32 l, %1; cvt.rn.f16.f32 h, %2; mov.b32 %0, {l, h}; }" : "=r"(r) : "f"(x), "f"(y));
    return r;
}

// escala ue4m3 en las dos mitades de un par f16
__device__ __forceinline__ u32 scalePair(u32 x) {
    u32 e = (x >> 3) & 15, m = x & 7;
    if(e == 0) return halfPair((float)m * 0.001953125f, (float)m * 0.001953125f);
    u32 h = ((e + 8) << 10) | (m << 7);
    return h | (h << 16);
}

// 4 codigos e2m1 seguidos a dos pares f16: el byte alto sale de una tabla de 8 y el bajo siempre es cero
__device__ __forceinline__ void openCodes(u32 codes, u32& p, u32& q) {
    u32 pick = (codes & 7) | ((codes & 0x70) << 0) | (codes & 0x700) | (codes & 0x7000);
    u32 high = __byte_perm(0x3E3C3800u, 0x46444240u, pick);
    high |= ((codes & 0x8u) << 4) | ((codes & 0x80u) << 8) | ((codes & 0x800u) << 12) | ((codes & 0x8000u) << 16);
    p = ((high & 0xFFu) << 8) | ((high & 0xFF00u) << 16);
    q = ((high >> 8) & 0xFF00u) | (high & 0xFF000000u);
}

__device__ __forceinline__ void tileMma(float* d, const u32* a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 warps de 16 filas por hasta 4 tokens; cada hilo del quad abre un tramo de 16 valores de cada bloque de 64
extern "C" __global__ void __launch_bounds__(256) nvTile(StagedSet set, const float* source, int inputStride, int rows, int cols) {
    extern __shared__ __align__(16) u32 stage[];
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

    // el valor j y el j + 8 de cada tramo de 16 quedan juntos, igual que los dos codigos de un byte nvfp4
    int half = cols / 2;
    for(int i = tid; i < size * half; i += blockDim.x){
        int m = i / half, at = i - m * half;
        int row = inputs ? inputs[pair[m]] : pair[m] + set.shift[which];
        const float* v = source + (u64)row * inputStride + (at >> 3) * 16 + (at & 7);
        stage[i] = halfPair(v[0], v[8]);
    }
    __syncthreads();

    int slot = ((const int*)set.slot[which])[pair[0]];
    u64 rowBytes = set.rowBytes[which];
    int r0 = blockIdx.x * 128 + warp * 16 + gid, r1 = r0 + 8;
    const u8* base = (const u8*)set.weights[which] + set.expertBytes[which] * slot;
    const u8* w0 = base + rowBytes * r0;
    const u8* w1 = base + rowBytes * r1;
    bool has0 = r0 < rows, has1 = r1 < rows;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // se piden 4 bloques juntos: asi la espera de la memoria se paga una vez cada 4
    u32 ahead[4][2][3];
    #pragma unroll 4
    for(int kc = 0; kc < cols / 64; kc++){
        if((kc & 3) == 0){
            #pragma unroll
            for(int f = 0; f < 4; f++){
                #pragma unroll
                for(int side = 0; side < 2; side++){
                    if(kc + f >= cols / 64 || !(side ? has1 : has0)) continue;
                    const u8* block = (side ? w1 : w0) + 36 * (kc + f);
                    ahead[f][side][0] = __ldg(block + tig);
                    ahead[f][side][1] = __ldg((const u32*)(block + 4 + 8 * tig));
                    ahead[f][side][2] = __ldg((const u32*)(block + 8 + 8 * tig));
                }
            }
        }
        u32 p0[8] = {0, 0, 0, 0, 0, 0, 0, 0}, p1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for(int side = 0; side < 2; side++){
            u32* p = side ? p1 : p0;
            if(!(side ? has1 : has0)) continue;
            u32 s = scalePair(ahead[kc & 3][side][0]);
            #pragma unroll
            for(int h = 0; h < 2; h++){
                u32 codes = ahead[kc & 3][side][1 + h];
                openCodes(codes & 0xFFFF, p[4 * h], p[4 * h + 1]);
                openCodes(codes >> 16, p[4 * h + 2], p[4 * h + 3]);
            }
            #pragma unroll
            for(int j = 0; j < 8; j++) p[j] = mulPair(p[j], s);
        }
        const u32* b = stage + gid * half + kc * 32 + tig * 8;
        #pragma unroll
        for(int m = 0; m < 4; m++){
            u32 a[4] = {p0[2 * m], p1[2 * m], p0[2 * m + 1], p1[2 * m + 1]};
            u32 b0 = gid < size ? b[2 * m] : 0, b1 = gid < size ? b[2 * m + 1] : 0;
            tileMma(acc, a, b0, b1);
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
)";
