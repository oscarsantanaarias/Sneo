#pragma once

// borrador por bloques para qwen4: lee el estado de 5 capas del modelo y propone 7 tokens de una sola pasada,
// el modelo los verifica juntos. cada capa del borrador guarda las claves de los ultimos 2048 tokens en un anillo
inline const std::string flashKernelSource = std::string()
    + R"(
__device__ __forceinline__ float laneSum(float v) {
    #pragma unroll
    for(int step = 16; step > 0; step >>= 1) v += __shfl_xor_sync(0xffffffff, v, step);
    return v;
}

extern "C" __global__ void flashTap(const float* x, float* taps, int rows, int slot, int slots) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if(i < rows * HIDDEN) taps[(u64)(i / HIDDEN * slots + slot) * HIDDEN + i % HIDDEN] = x[i];
}

extern "C" __global__ void flashNorm(const float* in, const float* weight, float* out, float eps) {
    __shared__ float parts[8];
    int t = threadIdx.x;
    u64 base = (u64)blockIdx.x * HIDDEN;
    float sum = 0.0f;
    for(int i = t; i < HIDDEN; i += 256) sum += in[base + i] * in[base + i];
    sum = laneSum(sum);
    if((t & 31) == 0) parts[t >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for(int i = 0; i < 8; i++) sum += parts[i];
    float scale = rsqrtf(sum / HIDDEN + eps);
    for(int i = t; i < HIDDEN; i += 256) out[base + i] = in[base + i] * scale * weight[i];
}

// convolucion de dos filas con pesos que cambian por token, en grupos de 16 columnas; post suma el resultado a la corriente
extern "C" __global__ void flashFilter(const float* x, const float* coeff, const float* delta, float* out, int post) {
    int col = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
    if(col >= HIDDEN) return;
    const int groups = HIDDEN / 16;
    u64 i = (u64)row * HIDDEN + col;
    const float* d = delta + (row * 4 + 2 * post) * groups + col / 16;
    const float* c = coeff + 2 * post * HIDDEN + col;
    float y = x[i] * (c[0] + d[0]);
    if(row > 0) y += x[i - HIDDEN] * (c[HIDDEN] + d[groups]);
    out[i] = post ? out[i] + y : y;
}

extern "C" __global__ void flashSwiglu(float* up, const float* gate, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if(i < count) up[i] *= gate[i] / (1.0f + expf(-gate[i]));
}

// norma y rotacion de una cabeza de 128; where trae la primera celda y despues la posicion de cada fila
__device__ __forceinline__ void turned(const float* in, const float* weight, float place, float theta, float eps, float* out) {
    __shared__ float parts[2];
    int t = threadIdx.x;
    float a = in[t], b = in[t + 64];
    float sum = laneSum(a * a + b * b);
    if((t & 31) == 0) parts[t >> 5] = sum;
    __syncthreads();
    float scale = rsqrtf((parts[0] + parts[1]) / 128.0f + eps);
    a *= scale * weight[t];
    b *= scale * weight[t + 64];
    float s, c;
    sincosf(place * powf(theta, -t / 64.0f), &s, &c);
    out[t] = a * c - b * s;
    out[t + 64] = a * s + b * c;
}

extern "C" __global__ void flashQuery(float* q, const float* weight, const int* where, int heads, float theta, float eps) {
    float* head = q + ((u64)blockIdx.y * heads + blockIdx.x) * 128;
    turned(head, weight, (float)where[1 + blockIdx.y], theta, eps, head);
}

extern "C" __global__ void flashKey(const float* k, const float* v, const float* weight, u32* ring, const int* where, int heads, int span, float theta, float eps) {
    u64 from = ((u64)blockIdx.y * heads + blockIdx.x) * 128;
    u32* cell = ring + ((u64)((where[0] + blockIdx.y) % span) * heads + blockIdx.x) * 128;
    __shared__ float key[128];
    turned(k + from, weight, (float)where[1 + blockIdx.y], theta, eps, key);
    __syncthreads();
    int i = threadIdx.x;
    cell[i] = clampPair(key[2 * i], key[2 * i + 1]);
    cell[64 + i] = clampPair(v[from + 2 * i], v[from + 2 * i + 1]);
}

// las 8 cabezas que comparten claves y las 8 filas del bloque son 64 consultas: cada bloque lee una vez 64 celdas del anillo
// y saca su parte con los tensor cores; flashGather junta las partes con el maximo de todas
extern "C" __global__ void __launch_bounds__(256) flashAttend(const float* q, const u32* ring, const int* where, const int* oldest, float* parts, int heads, int groups, int rows, int span, int window) {
    __shared__ u32 ask[64][64];
    __shared__ float score[64][64];
    __shared__ float peaks[64], mass[64];
    int t = threadIdx.x, warp = t >> 5, lane = t & 31, gid = lane >> 2, tig = lane & 3;
    int group = blockIdx.y, each = heads / groups;
    int first = max(oldest[0], where[0] + rows - window) + (int)blockIdx.x * 64, end = where[0] + rows;
    float* mine = parts + ((u64)group * gridDim.x + blockIdx.x) * 64 * 130;
    if(first >= end){
        for(int i = t; i < 64; i += 256){ mine[i * 130 + 128] = -1.e30f; mine[i * 130 + 129] = 0.0f; }
        return;
    }
    for(int i = t; i < 64 * 64; i += 256){
        int line = i >> 6, at = i & 63;
        const float2 v = __ldg((const float2*)(q + ((u64)(line / each) * heads + group * each + line % each) * 128) + at);
        ask[line][at] = clampPair(v.x, v.y);
    }
    __syncthreads();
    // cada warp: 8 celdas contra las 64 consultas
    int cell = first + warp * 8 + gid;
    const uint2* key = (const uint2*)(ring + ((u64)(cell % span) * groups + group) * 128);
    float dots[4][4] = {};
    #pragma unroll
    for(int k = 0; k < 8; k++){
        uint2 b = {0, 0};
        if(cell < end) b = __ldg(key + 4 * k + tig);
        #pragma unroll
        for(int m = 0; m < 4; m++){
            const u32* one = ask[m * 16 + gid] + 8 * k + 2 * tig;
            const u32* two = ask[m * 16 + 8 + gid] + 8 * k + 2 * tig;
            halfMma(dots[m], one[0], two[0], one[1], two[1], b.x, b.y);
        }
    }
    #pragma unroll
    for(int m = 0; m < 4; m++){
        #pragma unroll
        for(int e = 0; e < 4; e++){
            int line = m * 16 + gid + 8 * (e >> 1), at = warp * 8 + 2 * tig + (e & 1);
            score[line][at] = first + at <= where[0] + line / each ? dots[m][e] * 0.0883883476f : -1.e30f;
        }
    }
    __syncthreads();
    // cada warp lleva 8 consultas: su maximo y los pesos, que quedan en f16 en el mismo lugar
    for(int line = warp; line < 64; line += 8){
        float x = score[line][2 * lane], y = score[line][2 * lane + 1], peak = fmaxf(x, y);
        #pragma unroll
        for(int step = 16; step > 0; step >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, step));
        x = expf(x - peak); y = expf(y - peak);
        float sum = laneSum(x + y);
        ((u32*)score[line])[lane] = h2(x, y);
        if(lane == 0){ peaks[line] = peak; mass[line] = sum; }
    }
    __syncthreads();
    // valores: cada warp saca 16 de las 128 dimensiones para las 64 consultas
    #pragma unroll 1
    for(int part = 0; part < 2; part++){
        int dim = (warp * 2 + part) * 8 + gid;
        float acc[4][4] = {};
        #pragma unroll
        for(int k = 0; k < 4; k++){
            u32 b[2] = {0, 0};
            #pragma unroll
            for(int i = 0; i < 4; i++){
                int c = first + 16 * k + 4 * tig + i;
                if(c < end) b[i >> 1] |= (u32)__ldg((const u16*)(ring + ((u64)(c % span) * groups + group) * 128 + 64) + dim) << (16 * (i & 1));
            }
            #pragma unroll
            for(int m = 0; m < 4; m++){
                const u32* one = (const u32*)score[m * 16 + gid] + 8 * k + 2 * tig;
                const u32* two = (const u32*)score[m * 16 + 8 + gid] + 8 * k + 2 * tig;
                halfMma(acc[m], one[0], two[0], one[1], two[1], b[0], b[1]);
            }
        }
        #pragma unroll
        for(int m = 0; m < 4; m++){
            #pragma unroll
            for(int e = 0; e < 4; e++) mine[(m * 16 + gid + 8 * (e >> 1)) * 130 + (warp * 2 + part) * 8 + 2 * tig + (e & 1)] = acc[m][e];
        }
    }
    if(t < 64){ mine[t * 130 + 128] = peaks[t]; mine[t * 130 + 129] = mass[t]; }
}

extern "C" __global__ void flashGather(const float* parts, float* out, int heads, int groups, int pieces) {
    int d = threadIdx.x, h = blockIdx.x, each = heads / groups, line = blockIdx.y * each + h % each;
    const float* mine = parts + ((u64)(h / each) * pieces * 64 + line) * 130;
    float peak = -1.e30f, sum = 0.0f, total = 0.0f;
    for(int p = 0; p < pieces; p++) peak = fmaxf(peak, mine[(u64)p * 64 * 130 + 128]);
    for(int p = 0; p < pieces; p++){
        const float* one = mine + (u64)p * 64 * 130;
        if(one[129] == 0.0f) continue;
        float weight = expf(one[128] - peak);
        sum += weight * one[d];
        total += weight * one[129];
    }
    out[((u64)blockIdx.y * heads + h) * 128 + d] = sum / total;
}
)"
    + R"(
// los 16 mejores de cada fila: el 16o mejor entre hilos es un piso seguro, despues solo se ordenan los que lo pasan
extern "C" __global__ void flashTop(const float* logits, int vocab, const int* names, int* ids, float* scores) {
    __shared__ float best[256], value[512];
    __shared__ int place[512], found;
    __shared__ float least;
    int t = threadIdx.x;
    const float* row = logits + (u64)blockIdx.x * vocab;
    float top = -1.e30f;
    for(int i = t; i < vocab; i += 256) top = fmaxf(top, row[i]);
    best[t] = top;
    __syncthreads();
    int above = 0;
    for(int i = 0; i < 256; i++) above += best[i] > top || (best[i] == top && i < t);
    if(above == 15) least = top;
    if(t == 0) found = 0;
    __syncthreads();
    for(int i = t; i < vocab; i += 256){
        if(row[i] < least) continue;
        int at = atomicAdd(&found, 1);
        if(at < 512){ value[at] = row[i]; place[at] = i; }
    }
    __syncthreads();
    int count = min(found, 512);
    for(int i = t; i < count; i += 256){
        int order = 0;
        for(int j = 0; j < count; j++) order += value[j] > value[i] || (value[j] == value[i] && place[j] < place[i]);
        if(order < 16){
            ids[blockIdx.x * 16 + order] = names ? names[place[i]] : place[i];
            scores[blockIdx.x * 16 + order] = value[i];
        }
    }
}

__device__ __forceinline__ float bookValue(const u8* book, int token, int i) {
    const u8* block = book + (u64)token * 272 + (i >> 5) * 34;
    return half(*(const u16*)block) * (float)*(const i8*)(block + 2 + (i & 31));
}

// camino por los candidatos: cada token elegido cambia el puntaje de los 16 siguientes; deja el token y su probabilidad
extern "C" __global__ void flashWalk(const int* ids, const float* scores, const float* features, const u8* before, const u8* after, const int* anchor, int rows, int* tokens, float* chances) {
    __shared__ float total[16];
    __shared__ int chosen;
    int lane = threadIdx.x & 31, c = threadIdx.x >> 5;
    if(threadIdx.x == 0) chosen = anchor[0];
    __syncthreads();
    for(int r = 0; r < rows; r++){
        int mine = ids[r * 16 + c];
        float sum = 0.0f;
        for(int i = lane; i < 256; i += 32) sum += bookValue(before, chosen, i) * bookValue(after, mine, i) * features[r * 256 + i];
        sum = laneSum(sum) + scores[r * 16 + c];
        if(lane == 0) total[c] = sum;
        __syncthreads();
        if(threadIdx.x == 0){
            int best = 0;
            for(int i = 1; i < 16; i++) if(total[i] > total[best]) best = i;
            float mass = 0.0f;
            for(int i = 0; i < 16; i++) mass += expf(total[i] - total[best]);
            chosen = ids[r * 16 + best];
            tokens[r] = chosen;
            chances[r] = 1.0f / mass;
        }
        __syncthreads();
    }
}
)";

inline const std::string& flashKernels() { return flashKernelSource; }

inline bool GpuModel::loadFlash(const std::string& path) {
    ModelFile shape;
    if(!openModel(path, shape, problem)) return false;
    auto whole = [&](const char* key, uint64_t other) { return (int)metaWhole(shape, std::string("dflash.") + key, other); };
    FlashDraft& f = flash;
    f.block = whole("block_size", 0);
    f.window = whole("attention.sliding_window", 0);
    f.heads = whole("attention.head_count", 0);
    f.groups = whole("attention.head_count_kv", 0);
    f.theta = (float)shape.meta["dflash.rope.freq_base"].real;
    f.eps = (float)shape.meta["dflash.attention.layer_norm_rms_epsilon"].real;
    f.mask = (int)metaWhole(shape, "tokenizer.ggml.mask_token_id", 0);
    f.taps.clear();
    for(auto v : shape.meta["dflash.target_layers"].wholes) f.taps.push_back((int)v);
    const TensorInfo* gate = findTensor(shape, "blk.0.ffn_gate.weight");
    const TensorInfo* book = findTensor(shape, "selector_predecessor.weight");
    bool fits = shape.arch == "dflash" && shape.hidden == hidden && !f.taps.empty() && f.taps.back() < (int)layers.size() && f.block == 8 && f.window == 2048 &&
                f.heads == 8 * f.groups && f.mask > 0 && f.mask < embed.rows && gate && whole("attention.key_length", 0) == 128 &&
                whole("selector_rank", 0) == 256 && whole("selector_top_k", 0) == 16 && whole("conv_group_size", 0) == 16 && whole("conv_kernel_size", 0) == 2 &&
                whole("attention.causal", 0) == 1 && book && book->type == 8 && (int)book->dims[1] == head.rows && !remote && firstLayer == 0;
    if(!fits){
        problem = "the block draft does not match this model";
        return false;
    }
    f.wide = (int)gate->dims[1];
    std::ifstream in(path, std::ios::binary);
    auto room = [&](uint64_t bytes) {
        uint64_t ptr = 0;
        if(cudaLink().alloc(&ptr, (size_t)std::max<uint64_t>(bytes, 256)) != 0){
            problem = "no video memory for the block draft";
            return (uint64_t)0;
        }
        allocations.push_back(ptr);
        return ptr;
    };
    auto load = [&](const std::string& name, int cols, int rows, int type) {
        GpuMatrix m;
        const TensorInfo* t = findTensor(shape, name);
        if(!problem.empty()) return m;
        if(!t || (int)t->dims[0] != cols || t->elements != (uint64_t)cols * rows || (int)t->type != type){
            problem = "the block draft has an unexpected " + name;
            return m;
        }
        std::vector<char> bytes((size_t)t->bytes);
        if(!in.seekg((std::streamoff)t->offset).read(bytes.data(), bytes.size())) problem = "cannot read " + name;
        else if((m.data = room(t->bytes)) && cudaLink().copyUp(m.data, bytes.data(), bytes.size()) != 0) problem = "cannot upload " + name;
        m.type = (uint32_t)type;
        m.rows = rows;
        m.cols = cols;
        m.stride = t->bytes / rows;
        return m;
    };
    int slots = (int)f.taps.size(), q = f.heads * 128, kv = f.groups * 128;
    f.join = load("fc.weight", slots * hidden, hidden, 8);
    f.joinNorm = load("enc.output_norm.weight", hidden, 1, 0).data;
    f.outNorm = load("output_norm.weight", hidden, 1, 0).data;
    f.feature = load("selector_hidden.weight", hidden, 256, 8);
    f.before = load("selector_predecessor.weight", 256, head.rows, 8).data;
    f.after = load("selector_successor.weight", 256, head.rows, 8).data;
    f.layers.clear();
    for(int l = 0; l < (int)shape.layers && problem.empty(); l++){
        std::string p = "blk." + std::to_string(l) + ".";
        FlashLayer L;
        for(int side = 0; side < 2; side++){
            std::string s = p + (side ? "ffn" : "attn");
            L.norm[side] = load(s + "_norm.weight", hidden, 1, 0).data;
            L.base[side] = load(s + "_conv_base", hidden, 4, 0).data;
            L.conv[side] = load(s + "_conv_proj.weight", hidden, hidden / 4, 8);
        }
        L.qNorm = load(p + "attn_q_norm.weight", 128, 1, 0).data;
        L.kNorm = load(p + "attn_k_norm.weight", 128, 1, 0).data;
        L.q = load(p + "attn_q.weight", hidden, q, 8);
        L.k = load(p + "attn_k.weight", hidden, kv, 8);
        L.v = load(p + "attn_v.weight", hidden, kv, 8);
        L.o = load(p + "attn_output.weight", q, hidden, 8);
        L.gate = load(p + "ffn_gate.weight", hidden, f.wide, 8);
        L.up = load(p + "ffn_up.weight", hidden, f.wide, 8);
        L.down = load(p + "ffn_down.weight", f.wide, hidden, 8);
        L.ring = room((uint64_t)f.span * f.groups * 256 * 2);
        f.layers.push_back(L);
    }
    if(!problem.empty()) return false;
    f.tapRows = room((uint64_t)f.window * slots * hidden * 4);
    uint64_t most = (uint64_t)f.piece * std::max({hidden, q, kv, f.wide / 32}) * 4;
    for(uint64_t& w : f.work) w = room(std::max<uint64_t>(most, (uint64_t)f.block * f.wide * 4));
    f.rows = room((uint64_t)f.block * hidden * 4);
    f.where = room(4096 * 4);
    f.pieces = f.window / 64;
    f.parts = room((uint64_t)f.pieces * f.groups * 64 * 130 * 4);
    f.scores = room(1024 + 16 * f.block * 4);
    f.logits = room((uint64_t)f.block * head.rows * 4);
    void* host = nullptr;
    if(cudaLink().hostAlloc(&host, 4096 * 4 + (size_t)f.block * hidden * 4, 3) != 0 || cudaQueue().hostDevice(&f.mapped, host, 0) != 0){
        problem = "no pinned memory for the block draft";
        return false;
    }
    pinned.push_back(host);
    f.host = (int*)host;
    embedCell(f.mask, (float*)(f.host + 4096));
    for(int i = 1; i < f.block; i++) memcpy(f.host + 4096 + (size_t)i * hidden, f.host + 4096, (size_t)hidden * 4);

    f.head = head;
    f.names = 0;
    std::vector<int> picks;
    std::ifstream list(vocabPath, std::ios::binary | std::ios::ate);
    if(list){
        picks.resize((size_t)list.tellg() / 4);
        list.seekg(0);
        list.read((char*)picks.data(), picks.size() * 4);
    }
    bool usable = picks.size() >= 256 && picks.size() < (size_t)head.rows;
    for(int id : picks) usable = usable && id >= 0 && id < head.rows;
    if(usable){
        f.names = room(picks.size() * 4);
        f.head.data = room((uint64_t)picks.size() * head.stride);
        if(!problem.empty()) return false;
        cudaLink().copyUp(f.names, picks.data(), picks.size() * 4);
        for(size_t i = 0; i < picks.size(); i++) cudaQueue().copyAcross(f.head.data + i * head.stride, head.data + (uint64_t)picks[i] * head.stride, (size_t)head.stride, stream);
        f.head.rows = (int)picks.size();
    }
    f.cell.assign(f.span, -1);
    f.token.assign(f.span, 0);
    f.place.assign(f.span, 0);
    if(!problem.empty() || cudaLink().sync() != 0) return false;
    f.ready = true;
    return true;
}

inline void GpuModel::flashProject(const GpuMatrix& m, uint64_t input, uint64_t output, int n) {
    bool tiled = halfTiles && n <= 8 && n >= 3 && fine && !exact && (m.type == 8 || (m.type >= 12 && m.type <= 14)) && m.cols % 256 == 0;
    if(!tiled) pack(input, n * m.cols, 0);
    project(m, input, 0, output, n);
}

// los estados que dejo la ultima pasada pasan al anillo del borrador, solo los de tokens que quedaron aceptados
inline void GpuModel::flashFlush() {
    FlashDraft& f = flash;
    if(!f.ready || f.pending == 0) return;
    int count = std::min(f.pending, (int)tokens.size() - f.pendingAt), slots = (int)f.taps.size();
    f.pending = 0;
    for(int from = 0; from < count; from += f.piece){
        int n = std::min(f.piece, count - from), at = f.pendingAt + from;
        waitStream();
        f.host[0] = at;
        for(int i = 0; i < n; i++){
            int c = (at + i) % f.span;
            f.cell[c] = at + i;
            f.token[c] = tokens[at + i];
            f.place[c] = f.host[1 + i] = f.pendingPlace[from + i];
        }
        uint64_t taps = f.tapRows + 4ULL * from * slots * hidden;
        auto work = [&]{
            go("copyWords", (unsigned int)((n + 1 + 255) / 256), 1, 256, 1, f.mapped, f.where, n + 1);
            flashProject(f.join, taps, f.work[0], n);
            go("flashNorm", (unsigned int)n, 1, 256, 1, f.work[0], f.joinNorm, f.work[0], f.eps);
            for(FlashLayer& L : f.layers){
                flashProject(L.k, f.work[0], f.work[1], n);
                flashProject(L.v, f.work[0], f.work[2], n);
                go("flashKey", (unsigned int)f.groups, (unsigned int)n, 64, 1, f.work[1], f.work[2], L.kNorm, L.ring, f.where, f.groups, f.span, f.theta, f.eps);
            }
        };
        fixed = false;
        if(n > f.block || from > 0 || profile || !replay(tokenGraphs[-1000 - n], work)) work();
    }
}

inline void GpuModel::flashMark(int first, const int* places, int n) {
    FlashDraft& f = flash;
    if(!f.ready) return;
    f.skip = std::max(0, n - f.window);
    f.pending = n - f.skip;
    f.pendingAt = first + f.skip;
    f.pendingPlace.assign(places + f.skip, places + n);
}

// el estado que entra a la capa l, fila por fila; shift es la fila donde empieza este trozo del lote
inline void GpuModel::flashTap(int l, int n, int shift) {
    FlashDraft& f = flash;
    if(!f.ready) return;
    auto found = std::find(f.taps.begin(), f.taps.end(), l);
    int from = std::max(0, f.skip - shift), rows = n - from, slots = (int)f.taps.size();
    if(found == f.taps.end() || rows <= 0) return;
    go("flashTap", (unsigned int)(((uint64_t)rows * hidden + 255) / 256), 1, 256, 1, x + 4ULL * from * hidden, f.tapRows + 4ULL * (shift + from - f.skip) * slots * hidden, rows, (int)(found - f.taps.begin()), slots);
}

inline std::vector<int> GpuModel::flashPropose(int token, int most) {
    FlashDraft& f = flash;
    std::vector<int> drafts;
    int base = (int)tokens.size();
    if(!f.ready || token < 0 || token >= embed.rows || most <= 0 || base + f.block >= contextLimit) return drafts;
    flashFlush();
    int oldest = base;
    while(oldest > 0 && base - oldest < f.window && f.cell[(oldest - 1) % f.span] == oldest - 1 && f.token[(oldest - 1) % f.span] == tokens[oldest - 1]) oldest--;
    if(oldest == base) return drafts;
    int next = f.place[(base - 1) % f.span] + 1;
    const int rows = f.block, aside = 2048;
    int* host = f.host + aside;
    uint64_t where = f.where + 4ULL * aside, mapped = f.mapped + 4ULL * aside, embeds = f.mapped + 4ULL * 4096, answer = f.mapped + 4ULL * 3072;
    host[0] = base;
    for(int i = 0; i < rows; i++){
        host[1 + i] = next + i;
        f.cell[(base + i) % f.span] = -1;
    }
    host[16] = oldest;
    host[17] = token;
    embedCell(token, (float*)(f.host + 4096));
    auto work = [&]{
        uint64_t z = f.work[0], q = f.work[1], k = f.work[2], v = f.work[3], delta = f.work[4], in = f.work[5];
        go("copyWords", 1, 1, 256, 1, mapped, where, 18);
        go("copyWords", (unsigned int)((rows * hidden + 255) / 256), 1, 256, 1, embeds, f.rows, rows * hidden);
        unsigned int spread = (unsigned int)((hidden + 255) / 256);
        for(FlashLayer& L : f.layers){
            auto enter = [&](int side){
                go("flashNorm", (unsigned int)rows, 1, 256, 1, f.rows, L.norm[side], z, f.eps);
                flashProject(L.conv[side], z, delta, rows);
                go("flashFilter", spread, (unsigned int)rows, 256, 1, z, L.base[side], delta, in, 0);
            };
            enter(0);
            flashProject(L.q, in, q, rows);
            flashProject(L.k, in, k, rows);
            flashProject(L.v, in, v, rows);
            go("flashQuery", (unsigned int)f.heads, (unsigned int)rows, 64, 1, q, L.qNorm, where, f.heads, f.theta, f.eps);
            go("flashKey", (unsigned int)f.groups, (unsigned int)rows, 64, 1, k, v, L.kNorm, L.ring, where, f.groups, f.span, f.theta, f.eps);
            go("flashAttend", (unsigned int)f.pieces, (unsigned int)f.groups, 256, 1, q, L.ring, where, where + 64, f.parts, f.heads, f.groups, rows, f.span, f.window);
            go("flashGather", (unsigned int)f.heads, (unsigned int)rows, 128, 1, f.parts, k, f.heads, f.groups, f.pieces);
            flashProject(L.o, k, z, rows);
            go("flashFilter", spread, (unsigned int)rows, 256, 1, z, L.base[0], delta, f.rows, 1);
            enter(1);
            flashProject(L.up, in, q, rows);
            flashProject(L.gate, in, k, rows);
            go("flashSwiglu", (unsigned int)((rows * f.wide + 255) / 256), 1, 256, 1, q, k, rows * f.wide);
            flashProject(L.down, q, z, rows);
            go("flashFilter", spread, (unsigned int)rows, 256, 1, z, L.base[1], delta, f.rows, 1);
        }
        go("flashNorm", (unsigned int)rows, 1, 256, 1, f.rows, f.outNorm, z, f.eps);
        uint64_t asked = z + 4ULL * hidden;
        flashProject(f.head, asked, f.logits, rows - 1);
        flashProject(f.feature, asked, k, rows - 1);
        go("flashTop", (unsigned int)(rows - 1), 1, 256, 1, f.logits, f.head.rows, f.names, f.scores, f.scores + 1024);
        go("flashWalk", 1, 1, 512, 1, f.scores, f.scores + 1024, k, f.before, f.after, where + 68, rows - 1, answer, answer + 64);
    };
    fixed = false;
    if(profile || !replay(tokenGraphs[-1000], work)) work();
    if(waitStream() != 0 || failed){
        failed = false;
        return drafts;
    }
    // se corta donde el siguiente token ya no paga lo que alarga la pasada: cada fila de mas cuesta cerca de un 15% de una pasada sola
    const int* picked = f.host + 3072;
    const float* chance = (const float*)(picked + 16);
    float reach = 1.0f, gain = 1.0f, top = 1.0f / (1.0f + f.step);
    int keep = 0;
    for(int i = 0; i < std::min(most, rows - 1); i++){
        if(!(chance[i] > 0.0f)) break;
        // el borrador se cree mejor de lo que es: medido, cuando dice 0.75 acierta 0.59 y cuando dice 0.55 acierta 0.35
        reach *= powf(chance[i], f.trust);
        gain += reach;
        float speed = gain / (1.0f + f.step * (i + 2));
        if(speed > top){
            top = speed;
            keep = i + 1;
        }
    }
    drafts.assign(picked, picked + keep);
    return drafts;
}
