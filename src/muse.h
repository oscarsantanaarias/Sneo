#pragma once
const char* museSource = R"(
__device__ float museSum(float x){
    for(int k=16;k;k>>=1) x+=__shfl_xor_sync(0xffffffff,x,k);
    return x;
}
extern "C" __global__ void museRms(const float* in,const float* scale,float* out,int width,float eps,float* residual){
    __shared__ float sums[8];
    int t=threadIdx.x,base=blockIdx.x*width;
    float v=0;
    for(int j=t;j<width;j+=256) v+=in[base+j]*in[base+j];
    v=museSum(v);
    if(!(t&31)) sums[t>>5]=v;
    __syncthreads();
    float r=rsqrtf(museSum((t&31)<8?sums[t&31]:0.f)/width+eps);
    for(int j=t;j<width;j+=256){
        float y=in[base+j]*r*(scale?scale[j]:1.f);
        out[base+j]=residual?residual[base+j]+y:y;
    }
}
extern "C" __global__ void musePrepare(float* x,const float* w,float* cache,const float* value,const int* pos,int heads,int stride,int span,float theta,float eps){
    int t=threadIdx.x,h=blockIdx.x,row=blockIdx.y,p=*pos+row;
    int a=row*stride+h*128;
    int j=theta<0?t:2*t,other=theta<0?64:1;
    float u=x[a+j],v=x[a+j+other];
    __shared__ float pair[2];
    float sum=museSum(u*u+v*v);
    if(!(t&31)) pair[t>>5]=sum;
    __syncthreads();
    float r=rsqrtf((pair[0]+pair[1])/128.f+eps);
    u*=r*w[j]; v*=r*w[j+other];
    float s=0,c=1;
    if(theta!=0) sincosf(p*powf(fabsf(theta),-t/64.f),&s,&c);
    float* dst=cache?cache+(u64)(p%span)*heads*256+h*128:x+a;
    dst[j]=u*c-v*s;
    dst[j+other]=u*s+v*c;
    if(cache){
        dst[heads*128+j]=value[row*heads*128+h*128+j];
        dst[heads*128+j+other]=value[row*heads*128+h*128+j+other];
    }
}
extern "C" __global__ void museAttend(float* query,const float* gate,const float* cache,const int* pos,int heads,int groups,int stride,int span,int window){
    int lane=threadIdx.x,w=threadIdx.y,h=blockIdx.x,p=*pos+blockIdx.y;
    int a=blockIdx.y*stride+h*128+lane,g=h/(heads/groups);
    float q[4],acc[4]={};
    for(int j=0;j<4;j++) q[j]=query[a+j*32];
    float peak=-1.e30f,den=0;
    for(int i=max(0,p+1-window)+w;i<=(gate?p:*pos+15);i+=8){
        auto k=cache+(u64)(i%span)*groups*256+g*128+lane;
        float dot=0;
        for(int j=0;j<4;j++) dot+=q[j]*k[j*32];
        dot=museSum(dot)*0.08838834765f;
        float top=fmaxf(dot,peak),old=expf(peak-top),add=expf(dot-top);
        for(int j=0;j<4;j++) acc[j]=old*acc[j]+add*k[groups*128+j*32];
        den=den*old+add;
        peak=top;
    }
    __shared__ float peaks[8],mass[8],values[8][128];
    if(!lane){peaks[w]=peak;mass[w]=den;}
    for(int j=0;j<4;j++) values[w][lane+j*32]=acc[j];
    __syncthreads();
    if(w>=4) return;
    float top=peaks[0];
    for(int i=1;i<8;i++) top=fmaxf(top,peaks[i]);
    float sum=0,total=0;
    for(int i=0;i<8;i++){
        float weight=expf(peaks[i]-top);
        sum+=values[i][lane+w*32]*weight;
        total+=mass[i]*weight;
    }
    int b=blockIdx.y*heads*128+h*128+lane+w*32;
    query[a+w*32]=sum/(total*(gate?1.f+expf(-gate[b]):1.f));
}
extern "C" __global__ void museSwiglu(float* up,const float* gate,int count){
    int j=blockIdx.x*256+threadIdx.x;
    if(j<count) up[j]*=gate[j]/(1.f+expf(-gate[j]));
}
extern "C" __global__ void museTap(const float* src,float* out,int width,int slot){
    int j=blockIdx.x*256+threadIdx.x;
    if(j<width) out[(blockIdx.y*5+slot)*width+j]=src[blockIdx.y*width+j];
}
extern "C" __global__ void museFilter(const float* x,const float* coeff,const float* delta,float* out,int width,int post){
    int col=blockIdx.x*256+threadIdx.x,row=blockIdx.y;
    if(col>=width) return;
    int groups=width/16;
    int i=row*width+col;
    int d=(row*4+2*post)*groups+col/16;
    int c=post*2*width+col;
    float y=x[i]*(coeff[c]+delta[d]);
    if(row) y+=x[i-width]*(coeff[c+width]+delta[d+groups]);
    out[i]=post?out[i]+y:y;
}
extern "C" __global__ void museShortlist(const float* logits,int vocab,int* ids,float* scores,float scale,float cap){
    int r=blockIdx.x,t=threadIdx.x;
    __shared__ float rank[256];
    __shared__ int word[256],winner;
    int previous=-1;
    float bound=1.e30f;
    for(int k=0;k<16;k++){
        float best=-1.e30f;
        int index=0;
        for(int j=t;j<vocab;j+=256){
            float v=logits[(r+1)*vocab+j];
            if((v<bound || (v==bound && j>previous)) && v>best){best=v;index=j;}
        }
        rank[t]=best; word[t]=index;
        __syncthreads();
        for(int stride=128;stride;stride>>=1){
            if(t<stride && (rank[t+stride]>rank[t] || (rank[t+stride]==rank[t] && word[t+stride]<word[t]))){
                rank[t]=rank[t+stride]; word[t]=word[t+stride];
            }
            __syncthreads();
        }
        previous=word[0]; bound=rank[0];
        if(!t){
            ids[r*16+k]=previous;
            scores[r*16+k]=cap*tanhf(scale*bound/cap);
        }
        __syncthreads();
    }
}
extern "C" __global__ void museChoose(const int* ids,const float* scores,const float* features,const unsigned short* left,const unsigned short* right,int* selected){
    int t=threadIdx.x,candidate=threadIdx.y;
    __shared__ float values[16];
    for(int r=0;r<15;r++){
        int idx=r*16+candidate;
        int a=selected[r]*256,b=ids[idx]*256;
        float sum=0;
        for(int j=t;j<256;j+=32){
            float u=__uint_as_float((unsigned)left[a+j]<<16);
            float v=__uint_as_float((unsigned)right[b+j]<<16);
            sum+=u*v*features[256*(r+1)+j];
        }
        sum=museSum(sum);
        if(!t) values[candidate]=sum+scores[idx];
        __syncthreads();
        if(!t && !candidate){
            int best=0;
            for(int j=1;j<16;j++) if(values[j]>values[best]) best=j;
            selected[r+1]=ids[16*r+best];
        }
        __syncthreads();
    }
}
)";

#pragma once

inline bool GpuModel::loadMuse(int threads) {
    muse = dense = true;
    foresee = residual = streamPrefill = pinWarm = false;
    auto number = [&](std::string key) {
        auto it = file.meta.find(file.arch + "." + key);
        return it == file.meta.end() ? 0.f : (float)it->second.real;
    };
    int width = file.hidden;
    museHeads = metaWhole(file, file.arch + ".attention.head_count", 0);
    museGroups = metaWhole(file, file.arch + ".attention.head_count_kv", 0);
    museDim = metaWhole(file, file.arch + ".attention.key_length", 0);
    museWindow = metaWhole(file, file.arch + ".attention.sliding_window", 0);
    museTheta = number("rope.freq_base");
    museEps = number("attention.layer_norm_rms_epsilon");
    museScale = number("logit_scale");
    museCap = number("final_logit_softcapping");
    museLocal = file.meta[file.arch + ".attention.sliding_window_pattern"].wholes;
    contextLimit = std::min(contextLimit, (int)file.contextLength);
    if(width <= 0 || width > 65536 || width % 32 || !file.layers || file.layers > 512 || museLocal.size() != file.layers || museHeads <= 0 ||
       museHeads > 512 || museGroups <= 0 || museHeads % museGroups || museDim != 128 || contextLimit <= 0 || museWindow <= 0 ||
       !(museTheta > 0 && museEps > 0 && museScale > 0 && museCap > 0)) {
        problem = "Invalid Muse attention or output metadata";
        return false;
    }
    auto embed = findTensor(file, "token_embd.weight");
    if(!embed || !embed->dims[1] || embed->dims[1] > 2000000 || embed->dims[1] != file.meta["tokenizer.ggml.tokens"].texts.size()) {
        problem = "Invalid Muse vocabulary";
        return false;
    }

    std::vector<const TensorInfo*> weights;
    auto check = [&](std::string key, int cols, int rows = 1) {
        auto t = findTensor(file, key + ".weight");
        if(!t || !knownType(t->type) || t->dims[0] != cols || t->dims[1] != rows || t->dims[2] != 1 || t->dims[3] != 1 ||
           cols % typeInfo(t->type).blockElements || (rows > 1 && cols % 32)) {
            problem = "Missing or incompatible Muse tensor " + key;
            return false;
        }

        weights.push_back(t);
        return true;
    };
    if(!check("token_embd", width, (int)embed->dims[1]) || !check("output_norm", width) || !check("output", width, (int)embed->dims[1]))
        return false;
    int q = museHeads * museDim, kv = museGroups * museDim;
    for(unsigned i = 0; i < file.layers; ++i) {
        std::string b = "blk." + std::to_string(i) + ".";
        auto up = findTensor(file, b + "ffn_up.weight");
        if(!up || !up->dims[1] || up->dims[1] > 262144) {
            problem = "Invalid " + b + "ffn_up";
            return false;
        }
        int ff = (int)up->dims[1];
        for(auto name : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
            if(!check(b + name, width)) return false;
        if(findTensor(file, b + "attn_qkv.weight")) {
            problem = "Muse needs separate Q, K and V projections";
            return false;
        } else if(!check(b + "attn_q", width, q) || !check(b + "attn_k", width, kv) || !check(b + "attn_v", width, kv))
            return false;
        if(!check(b + "attn_q_norm", museDim) || !check(b + "attn_k_norm", museDim) || !check(b + "attn_gate", width, q) ||
           !check(b + "attn_output", q, width) || !check(b + "ffn_up", width, ff) || !check(b + "ffn_gate", width, ff) ||
           !check(b + "ffn_down", ff, width))
            return false;
    }
    std::string source = R"(
#define HIDDEN 6656
#define HC 1
#define HCW 6656
#define HCR 32
#define KUSED 1
#define EXPERTS 32
#define PLAN_EXPERTS 32
#define CONVW 4
#define INNER 19968
#define VHEADS 32
#define KHEADS 2
#define QHEADS 32
#define KVHEADS 2
#define KVW 256
#define IHEADS 0
#define EXACT_MIX 0
#define SILU_NORM 1
)";
    source += quantKernelSource;
    source += modelKernelSource;
    source += museSource;
    if(!useCuda() || !buildModule(source, module)) {
        problem = "Muse CUDA initialization failed " + module.log;
        return false;
    }
    for(const std::string& blockKey : file.paths) {
        MappedFile mapped;
        mapped.file = CreateFileA(blockKey.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if(mapped.file != INVALID_HANDLE_VALUE) mapped.mapping = CreateFileMappingA(mapped.file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if(mapped.mapping) mapped.base = (const uint8_t*)MapViewOfFile(mapped.mapping, FILE_MAP_READ, 0, 0, 0);
        maps.push_back(mapped);
        if(!mapped.base) {
            problem = "cannot map " + blockKey;
            return false;
        }
    }

    auto grab = [&](uint64_t bytes) {
        uint64_t ptr = 0;
        if(cudaLink().alloc(&ptr, bytes)) {
            problem = "Insufficient GPU memory for Muse weights";
            return uint64_t(0);
        }
        allocations.push_back(ptr);
        vramHeld += bytes;
        return ptr;
    };
    std::vector<uint8_t> blob(33936);
    memcpy(blob.data(), grid2xxs, 2048);
    memcpy(blob.data() + 2048, grid2xs, 4096);
    memcpy(blob.data() + 6144, grid2s, 8192);
    memcpy(blob.data() + 14336, grid3xxs, 1024);
    memcpy(blob.data() + 15360, grid3s, 2048);
    memcpy(blob.data() + 17408, signTable, 128);
    memcpy(blob.data() + 17536, nonLinear4, 16);
    memcpy(blob.data() + 17552, grid1s, 16384);
    uint64_t table = grab(blob.size());
    if(!table || cudaLink().copyUp(table, blob.data(), blob.size()) != 0) {
        problem = "Cannot upload quantization tables";
        return false;
    }
    tables = {table, table + 2048, table + 6144, table + 14336, table + 15360, table + 17408, table + 17536, table + 17552};

    legacy = legacy || cudaLink().major < 8;
    auto& queue = cudaQueue();
    if(!queue.ready || queue.streamCreate(&stream, 0)) {
        problem = "Muse stream unavailable";
        return false;
    }
    int ffMax = 0;
    for(auto t : weights) {
        if(t == embed) continue;
        auto data = maps[t->file].base + t->offset;
        if(t->dims[1] == 1) {
            std::vector<float> values(t->dims[0]);
            dequantRow(t->type, data, values.data(), values.size());
            auto ptr = grab(values.size() * 4);
            if(!ptr || cudaLink().copyUp(ptr, values.data(), values.size() * 4)) {
                problem = "Muse norm upload failed";
                return false;
            }
            museMatrix[t->name] = ptr;
        } else {
            auto ptr = grab(t->bytes);
            if(!ptr || cudaLink().copyUp(ptr, data, t->bytes)) {
                problem = "Muse upload failed for " + t->name;
                return false;
            }
            museMatrix[t->name] = ptr;
            if(t->name.find(".ffn_up.") != std::string::npos) ffMax = std::max(ffMax, (int)t->dims[1]);
        }
    }
    chunk = 512;
    if(const char* path = std::getenv("SNEO_MUSE_DFLASH")) {
        if(*path && !std::getenv("SNEO_NO_DRAFT")) {
            draftPath = path;
            museFlash = true;
        }
    }
    const int maxIn = std::max({museFlash ? 5 * width : width, ffMax, q});
    const int work = std::max({width, ffMax, q + 2 * kv, museFlash ? 19968 : 0});
    musePos = grab(4);
    museInput = grab(4ULL * width * chunk);
    museOutput = grab(4ULL * embed->dims[1] * verifyLimit);
    for(auto& ptr : museWork)
        ptr = grab(4ULL * work * chunk);
    musePacked = grab(2ULL * maxIn * chunk);
    museScalePtr = musePacked + maxIn * chunk;
    museSumPtr = museScalePtr + maxIn * chunk / 8;
    if(!musePos || !museInput || !museOutput || !musePacked || !museWork[0] || !museWork[1] || !museWork[2] || !museWork[3] || !museWork[4])
        return false;
    for(unsigned i = 0; i < file.layers; i++) {
        int span = museLocal[i] ? std::min<int64_t>(contextLimit, int64_t(museWindow) + chunk) : contextLimit;
        uint64_t ptr = grab(8ULL * kv * span);
        if(!ptr) return false;
        museCache.push_back(ptr);
    }
    if(museFlash) {
        if(!openModel(draftPath, museAssistant, problem)) return false;
        auto& draft = museAssistant;
        auto taps = draft.meta["dflash.target_layers"].wholes;
        museMask = metaWhole(draft, "tokenizer.ggml.mask_token_id", UINT32_MAX);
        if(embed->dims[1] != 202048 || draft.arch != "dflash" || draft.paths.size() != 1 || draft.hidden != 6656 || width != 6656 ||
           draft.layers != 5 || museMask < 0 || museMask >= embed->dims[1] || taps.size() != 5 || file.layers < 50 ||
           metaWhole(draft, "dflash.block_size", 0) != 16 || metaWhole(draft, "dflash.attention.sliding_window", 0) != 2048 ||
           draft.meta["tokenizer.ggml.tokens"].texts != file.meta["tokenizer.ggml.tokens"].texts) {
            problem = "Incompatible Muse DFlash 2 model";
            return false;
        }
        std::ifstream in(draftPath, std::ios::binary);
        auto read = [&](std::string key, int cols, int out, int kind) {
            auto t = findTensor(draft, key);
            if(!t || t->dims[0] != cols || t->elements != uint64_t(cols) * out || (int)t->type != kind ||
               (kind != 0 && (t->dims[1] != out || t->dims[2] != 1 || t->dims[3] != 1))) {
                problem = "Unsupported Muse draft weight " + key;
                return false;
            }
            std::vector<uint8_t> data(t->bytes);
            auto ptr = grab(t->bytes);
            if(!ptr || !in.seekg(t->offset).read((char*)data.data(), data.size()) || cudaLink().copyUp(ptr, data.data(), data.size())) {
                problem = "Cannot upload Muse draft weight " + key;
                return false;
            }
            museMatrix["draft." + key] = ptr;
            return true;
        };
        if(!read("fc.weight", 5 * width, width, 12) || !read("enc.output_norm.weight", width, 1, 0) ||
           !read("output_norm.weight", width, 1, 0) || !read("selector_hidden.weight", width, 256, 30) ||
           !read("selector_predecessor.weight", 256, (int)embed->dims[1], 30) ||
           !read("selector_successor.weight", 256, (int)embed->dims[1], 30))
            return false;
        for(int i = 0; i < 5; i++) {
            if(taps[i] < 1 || taps[i] > file.layers || (i && taps[i] <= taps[i - 1])) {
                problem = "Invalid Muse draft layer index";
                return false;
            }
            museTapIndex[taps[i] - 1] = i;
            std::string b = "blk." + std::to_string(i) + ".";
            for(auto side : {"attn", "ffn"}) {
                if(!read(b + side + "_conv_base", width, 4, 0) || !read(b + side + "_conv_proj.weight", width, 1664, 30) ||
                   !read(b + side + "_norm.weight", width, 1, 0))
                    return false;
            }
            if(!read(b + "attn_q_norm.weight", 128, 1, 0) || !read(b + "attn_k_norm.weight", 128, 1, 0) ||
               !read(b + "attn_q.weight", width, 4096, 12) || !read(b + "attn_k.weight", width, 1024, 12) ||
               !read(b + "attn_v.weight", width, 1024, 12) || !read(b + "attn_output.weight", 4096, width, 12) ||
               !read(b + "ffn_gate.weight", width, 19968, 12) || !read(b + "ffn_up.weight", width, 19968, 12) ||
               !read(b + "ffn_down.weight", 19968, width, 12))
                return false;
            auto ptr = grab(8ULL * 1024 * 2560);
            if(!ptr) return false;
            museDraftCache.push_back(ptr);
        }
        museTaps = grab(4ULL * width * 5 * chunk);
        museDelta = grab(4ULL * 1664 * 16);
        museChoices = grab(4096);
        if(!museTaps || !museDelta || !museChoices) return false;
        relayLimit = 16;
    }
    ready = true;
    return true;
}

inline std::vector<float> GpuModel::forwardMuse(const std::vector<int>& ids, const std::vector<int>& positions, std::vector<int>* proposal) {
    bool proposing = proposal != nullptr;
    if(proposing && (!museFlash || ids.size() != 16)) return {};
    if(!ready || ids.empty() || ids.size() != positions.size() || !useCuda()) return {};
    if(ids.size() > (size_t)contextLimit || tokens.size() > contextLimit-ids.size()){
        problem = "Muse request exceeds the allocated context";
        return {};
    }
    auto embed = findTensor(file, "token_embd.weight");
    for(size_t i = 0; i < ids.size(); i++) {
        if(ids[i] < 0 || ids[i] >= embed->dims[1] || positions[i] < 0 || positions[i] >= contextLimit || positions[i] != tokens.size() + i) {
            problem = "Invalid Muse token or non-contiguous context";
            return {};
        }
    }
    int width = file.hidden, q = museHeads * 128, kv = museGroups * 128;
    int outputs = everyRow ? (int)ids.size() : 1;
    if(outputs > verifyLimit) return {};
    std::vector<float> logits(proposing ? 0 : embed->dims[1] * outputs);
    failed = false;
    for(size_t at = 0; at < ids.size(); at += chunk) {
        int n = (int)std::min<size_t>(chunk, ids.size() - at);
        bool last = at + n == ids.size();
        std::vector<float> rows(n * width);
        for(int j = 0; j < n; j++) {
            auto data = maps[embed->file].base + embed->offset + ids[at + j] * (embed->bytes / embed->dims[1]);
            dequantRow(embed->type, data, rows.data() + j * width, width);
        }
        if(stopGenerating || cudaLink().copyUp(museInput, rows.data(), 4 * rows.size()) || cudaLink().copyUp(musePos, &positions[at], 4)) {
            problem = "Muse input interrupted";
            reset();
            return {};
        }
        auto matrix = [&](std::string name) { return museMatrix.at(name + ".weight"); };
        uint64_t none = 0;
        auto norm = [&](uint64_t src, uint64_t scale, uint64_t dst, bool add = false) {
            go("museRms", n, 1, 256, 1, src, scale, dst, width, add ? 1e-8f : museEps, add ? museInput : none);
        };
        auto pack = [&](uint64_t src, int cols, int count) {
            int total = cols * count;
            go("quantizeInput", (total + 255) / 256, 1, 32, 8, src, total, musePacked, museScalePtr, museSumPtr);
        };
        auto multiply = [&](std::string name, uint64_t src, uint64_t dst, int count) {
            auto t =
                name.compare(0, 6, "draft.") == 0 ? findTensor(museAssistant, name.substr(6) + ".weight") : findTensor(file, name + ".weight");
            int cols = t->dims[0], out = t->dims[1], type = t->type;
            struct RestorePhase {
                std::string& tag;
                bool active;
                ~RestorePhase(){ if(active) tag="other"; }
            } restore{phase,profile};
            if(profile){
                auto at=name.rfind('.');
                phase=name.substr(at==std::string::npos?0:at+1)+" "+typeInfo(type).name;
            }
            uint64_t weights = matrix(name), stride = t->bytes / out;
            if(smallProjection({weights, t->type, out, cols, stride}, {musePacked, museScalePtr, museSumPtr, cols * count}, dst, count)) return;
            if(count > 1 && cudaLink().major >= 8 && (type == 12 || type == 13 || type == 18 || type == 21)) {
                int tiles = (count + 127) / 128;
                go("mmaWide", (out + 63) / 64, tiles, 256, 1, type, weights, stride, none, none, none, none, none, musePacked, museScalePtr,
                   museSumPtr, none, none, none, dst, out, cols, count, tiles, none, none, none, tables);
                return;
            }
            for(int j = 0; j < count; j++) {
                uint64_t offset = uint64_t(j) * cols;
                go("quantRowsQ8", (out + 7) / 8, 1, 32, 8, type, weights, stride, src + 4 * offset, musePacked + offset,
                   museScalePtr + offset / 8, museSumPtr + offset / 8, dst + 4ULL * j * out, out, cols, tables);
            }
        };
        auto step = [&] {
            auto z = museWork[0], query = museWork[1], key = museWork[2], value = museWork[3], gate = museWork[4];
            if(proposing) {
                for(int i = 0; i < 5; i++) {
                    std::string b = "draft.blk." + std::to_string(i) + ".";
                    auto prepare = [&](std::string side) {
                        norm(museInput, matrix(b + side + "_norm"), z);
                        multiply(b + side + "_conv_proj", z, museDelta, n);
                        go("museFilter", (width + 255) / 256, n, 256, 1, z, museMatrix.at(b + side + "_conv_base"), museDelta, gate, width, 0);
                        pack(gate, width, n);
                    };
                    auto finish = [&](std::string side) {
                        go("museFilter", (width + 255) / 256, n, 256, 1, z, museMatrix.at(b + side + "_conv_base"), museDelta, museInput, width,
                           1);
                    };
                    prepare("attn");
                    multiply(b + "attn_q", gate, query, n);
                    multiply(b + "attn_k", gate, key, n);
                    multiply(b + "attn_v", gate, value, n);
                    go("musePrepare", 32, n, 64, 1, query, matrix(b + "attn_q_norm"), none, none, musePos, 32, 4096, 2560, -500000.f, 1e-5f);
                    go("musePrepare", 8, n, 64, 1, key, matrix(b + "attn_k_norm"), museDraftCache[i], value, musePos, 8, 1024, 2560, -500000.f,
                       1e-5f);
                    go("museAttend", 32, n, 32, 8, query, none, museDraftCache[i], musePos, 32, 8, 4096, 2560, 2048);
                    pack(query, 4096, n);
                    multiply(b + "attn_output", query, z, n);
                    finish("attn");
                    prepare("ffn");
                    multiply(b + "ffn_up", gate, query, n);
                    multiply(b + "ffn_gate", gate, key, n);
                    go("museSwiglu", n * 19968 / 256, 1, 256, 1, query, key, n * 19968);
                    pack(query, 19968, n);
                    multiply(b + "ffn_down", query, z, n);
                    finish("ffn");
                }
                norm(museInput, matrix("draft.output_norm"), z);
                pack(z, width, n);
                multiply("output", z, museOutput, n);
                multiply("draft.selector_hidden", z, key, n);
                go("museShortlist", 15, 1, 256, 1, museOutput, (int)embed->dims[1], museChoices + 256, museChoices + 1280, museScale, museCap);
                go("museChoose", 1, 1, 32, 16, museChoices + 256, museChoices + 1280, key, matrix("draft.selector_predecessor"),
                   matrix("draft.selector_successor"), museChoices);
                return;
            }
            norm(museInput, none, museInput);
            for(unsigned i = 0; i < file.layers; i++) {
                std::string b = "blk." + std::to_string(i) + ".";
                norm(museInput, matrix(b + "attn_norm"), z);
                pack(z, width, n);
                multiply(b + "attn_q", z, query, n);
                multiply(b + "attn_k", z, key, n);
                multiply(b + "attn_v", z, value, n);
                multiply(b + "attn_gate", z, gate, n);
                int window = museLocal[i] ? museWindow : contextLimit;
                int span = std::min<int64_t>(contextLimit, int64_t(window) + chunk);
                float theta = museLocal[i] ? museTheta : 0.f;
                go("musePrepare", museHeads, n, 64, 1, query, matrix(b + "attn_q_norm"), none, none, musePos, museHeads, q, span, theta,
                   museEps);
                go("musePrepare", museGroups, n, 64, 1, key, matrix(b + "attn_k_norm"), museCache[i], value, musePos, museGroups, kv, span,
                   theta, museEps);
                go("museAttend", museHeads, n, 32, 8, query, gate, museCache[i], musePos, museHeads, museGroups, q, span, window);
                pack(query, q, n);
                multiply(b + "attn_output", query, z, n);
                norm(z, matrix(b + "post_attention_norm"), museInput, true);
                norm(museInput, matrix(b + "ffn_norm"), z);
                pack(z, width, n);
                multiply(b + "ffn_up", z, query, n);
                multiply(b + "ffn_gate", z, gate, n);
                int ff = findTensor(file, b + "ffn_up.weight")->dims[1];
                go("museSwiglu", (n * ff + 255) / 256, 1, 256, 1, query, gate, n * ff);
                pack(query, ff, n);
                multiply(b + "ffn_down", query, z, n);
                norm(z, matrix(b + "post_ffw_norm"), museInput, true);
                if(museFlash && museTapIndex.count(i))
                    go("museTap", (width + 255) / 256, n, 256, 1, museInput, museTaps, width, museTapIndex.at(i));
            }
            if(museFlash) {
                pack(museTaps, width * 5, n);
                multiply("draft.fc", museTaps, z, n);
                norm(z, matrix("draft.enc.output_norm"), gate);
                pack(gate, width, n);
                for(int i = 0; i < 5; i++) {
                    std::string b = "draft.blk." + std::to_string(i) + ".";
                    multiply(b + "attn_k", gate, key, n);
                    multiply(b + "attn_v", gate, value, n);
                    go("musePrepare", 8, n, 64, 1, key, matrix(b + "attn_k_norm"), museDraftCache[i], value, musePos, 8, 1024, 2560, -500000.f,
                       1e-5f);
                }
            }
            if(last) {
                go("museRms", outputs, 1, 256, 1, museInput + 4ULL * width * (n - outputs), matrix("output_norm"), z, width, museEps, none);
                pack(z, width, outputs);
                multiply("output", z, museOutput, outputs);
            }
        };
        if(proposing && cudaLink().copyUp(museChoices, ids.data(), 4)) return {};
        int graphId = proposing ? 100 : n;
        bool capture = proposing || n == 1 || (everyRow && n <= verifyLimit);
        if(!capture || !useGraphs || profile || graphless.count(graphId))
            step();
        else if(!replay(tokenGraphs[graphId], step)) {
            graphless.insert(graphId);
            step();
        }
        if(waitStream() || failed || (last && !proposing && cudaLink().copyDown(logits.data(), museOutput, 4 * logits.size()))) {
            problem = "Muse CUDA forward failed " + launchProblem;
            reset();
            return {};
        }
        if(proposing) {
            proposal->resize(15);
            if(cudaLink().copyDown(proposal->data(), museChoices + 4, 60)) proposal->clear();
            return {};
        }
        tokens.insert(tokens.end(), ids.begin() + at, ids.begin() + at + n);
    }
    for(float& v : logits)
        v = museCap * tanhf(v * museScale / museCap);
    return logits;
}

inline std::vector<int> GpuModel::musePropose(int anchor, int count) {
    if(!museFlash || count <= 0 || tokens.size() + 16 > contextLimit) return {};
    std::vector<int> input(16, museMask), pos(16), out;
    input[0] = anchor;
    for(int i = 0; i < 16; i++)
        pos[i] = (int)tokens.size() + i;
    forwardMuse(input, pos, &out);
    if(out.size() > (size_t)count) out.resize(count);
    return out;
}
