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

extern "C" __global__ void flashKey(const float* k, const float* v, const float* weight, float* ring, const int* where, int heads, int span, float theta, float eps) {
    u64 from = ((u64)blockIdx.y * heads + blockIdx.x) * 128;
    float* cell = ring + ((u64)((where[0] + blockIdx.y) % span) * heads + blockIdx.x) * 256;
    turned(k + from, weight, (float)where[1 + blockIdx.y], theta, eps, cell);
    cell[128 + threadIdx.x] = v[from + threadIdx.x];
    cell[192 + threadIdx.x] = v[from + 64 + threadIdx.x];
}

// dos filas del bloque por cabeza: 8 warps se reparten las celdas y cada hilo lleva 4 de las 128 dimensiones
extern "C" __global__ void flashAttend(const float* q, const float* ring, const int* where, const int* oldest, float* out, int heads, int groups, int span, int window) {
    __shared__ float score[2][2176];
    __shared__ float parts[2][8][128];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, h = blockIdx.x;
    int base = where[0], group = h / (heads / groups);
    int last[2] = {base + (int)blockIdx.y * 2, base + (int)blockIdx.y * 2 + 1};
    int first = max(oldest[0], last[0] + 1 - window);
    float ask[2][4], acc[2][4] = {};
    #pragma unroll
    for(int r = 0; r < 2; r++){
        #pragma unroll
        for(int j = 0; j < 4; j++) ask[r][j] = q[((u64)(blockIdx.y * 2 + r) * heads + h) * 128 + lane * 4 + j];
    }
    float peak[2] = {-1.e30f, -1.e30f};
    for(int i = first + warp; i <= last[1]; i += 8){
        float4 k = __ldg((const float4*)(ring + ((u64)(i % span) * groups + group) * 256) + lane);
        #pragma unroll
        for(int r = 0; r < 2; r++){
            float dot = laneSum(ask[r][0] * k.x + ask[r][1] * k.y + ask[r][2] * k.z + ask[r][3] * k.w) * 0.0883883476f;
            if(i > last[r]) dot = -1.e30f;
            peak[r] = fmaxf(peak[r], dot);
            if(lane == 0) score[r][i - first] = dot;
        }
    }
    #pragma unroll
    for(int r = 0; r < 2; r++) if(lane == 0) parts[r][warp][0] = peak[r];
    __syncthreads();
    #pragma unroll
    for(int r = 0; r < 2; r++) for(int w = 0; w < 8; w++) peak[r] = fmaxf(peak[r], parts[r][w][0]);
    __syncthreads();
    float mass[2] = {0.0f, 0.0f};
    for(int i = first + warp; i <= last[1]; i += 8){
        float4 v = __ldg((const float4*)(ring + ((u64)(i % span) * groups + group) * 256 + 128) + lane);
        #pragma unroll
        for(int r = 0; r < 2; r++){
            float weight = expf(score[r][i - first] - peak[r]);
            mass[r] += weight;
            acc[r][0] += weight * v.x; acc[r][1] += weight * v.y; acc[r][2] += weight * v.z; acc[r][3] += weight * v.w;
        }
    }
    __syncthreads();
    #pragma unroll
    for(int r = 0; r < 2; r++){
        #pragma unroll
        for(int j = 0; j < 4; j++) parts[r][warp][lane * 4 + j] = acc[r][j];
        if(lane == 0) score[r][warp] = mass[r];
    }
    __syncthreads();
    int d = threadIdx.x;
    if(d >= 256) return;
    int r = d >> 7;
    float sum = 0.0f, total = 0.0f;
    for(int w = 0; w < 8; w++){ sum += parts[r][w][d & 127]; total += score[r][w]; }
    out[((u64)(blockIdx.y * 2 + r) * heads + h) * 128 + (d & 127)] = sum / total;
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
                f.heads > 0 && f.groups > 0 && f.heads % f.groups == 0 && f.mask > 0 && f.mask < embed.rows && gate && whole("attention.key_length", 0) == 128 &&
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
        L.ring = room((uint64_t)f.span * f.groups * 256 * 4);
        f.layers.push_back(L);
    }
    if(!problem.empty()) return false;
    f.tapRows = room((uint64_t)f.window * slots * hidden * 4);
    uint64_t most = (uint64_t)f.piece * std::max({hidden, q, kv, f.wide / 32}) * 4;
    for(uint64_t& w : f.work) w = room(std::max<uint64_t>(most, (uint64_t)f.block * f.wide * 4));
    f.rows = room((uint64_t)f.block * hidden * 4);
    f.where = room(4096 * 4);
    f.scores = room(16 * f.block * 8);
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
            go("flashAttend", (unsigned int)f.heads, (unsigned int)(rows / 2), 256, 1, q, L.ring, where, where + 64, k, f.heads, f.groups, f.span, f.window);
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
