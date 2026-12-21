#include "../src/gpukernels.h"
#include <random>

// Compare the short verification and grouped prefill scans to the regular scan.
int main() {
    auto& cu = cudaLink();
    if(!cu.ready) return 1;
    std::string src = modelKernelSource;
    auto gate = src.find("__device__ __forceinline__ float gateOf");
    auto scan = src.find("template<int Tile, bool Emit = true>\n__device__ __forceinline__ void scanRows");
    auto end = src.find("extern \"C\" __global__ void gdnNorm", scan);
    if(gate == src.npos || scan == src.npos || end == src.npos) return 2;
    std::string code = "typedef unsigned long long u64;\n#define VHEADS 48\n#define KHEADS 16\n"
                       "#define CONVW 10240\n#define INNER 6144\n";
    code += src.substr(gate, src.find("\n}", gate) + 3 - gate) + src.substr(scan, end - scan);
    code += "typedef signed char i8;\n#define SILU_NORM 0\n";
    for(auto at : {src.find("__device__ float blockSum("), src.rfind("__device__ __forceinline__ void fineGroup("),
                   src.find("extern \"C\" __global__ void quantizeFine("), end}){
        if(at == src.npos) return 2;
        code += src.substr(at, src.find("\n}", at) + 3 - at);
    }
    auto pick = src.find("template<bool Greedy>");
    auto route = src.find("extern \"C\" __global__ void routeTop(", pick);
    if(pick == src.npos || route == src.npos) return 2;
    code += src.substr(pick, route - pick);
    KernelModule module;
    if(!buildModule(code, module)){
        puts(module.log.c_str());
        return 3;
    }

    std::mt19937 gen(12);
    std::uniform_real_distribution<float> random(-0.05f, 0.05f);
    auto make = [&](int size){
        uint64_t p = 0;
        std::vector<float> data(size);
        for(float& x : data) x = random(gen);
        if(cu.alloc(&p, size * 4) || cu.copyUp(p, data.data(), size * 4)) exit(4);
        return p;
    };
    const int rows = 257, stateSize = 6144 * 128;
    auto u = make(10240 * rows), alpha = make(48 * rows), beta = make(48 * rows);
    auto bias = make(48), decay = make(48), state = make(stateSize), out = make(6144 * rows);
    std::vector<float> start(stateSize), blank(6144 * rows);
    if(cu.copyDown(start.data(), state, stateSize * 4)) return 5;
    for(int n : {1, 2, 3, 4, 17, 32, rows}){
        for(int keep : {0, 1}){
            void* args[] = {&u, &alpha, &beta, &bias, &decay, &state, &out, &n, &keep};
            std::vector<float> ref(6144 * n + stateSize), got(ref.size());
            for(int pass = 0; pass < 2 + keep; pass++){
                if(pass == 2){
                    void* commit[] = {&u, &alpha, &beta, &bias, &decay, &state, &n};
                    if(cu.copyUp(state, start.data(), stateSize * 4) ||
                       !launchKernel(kernelFunction(module, "gdnCommit"), 4, 48, 128, 1, 0, commit) ||
                       cu.sync() || cu.copyDown(got.data() + 6144 * n, state, stateSize * 4) || got != ref) return 8;
                    continue;
                }
                bool group = pass && n > 4;
                auto fn = kernelFunction(module, !pass ? "gdnScan" : group ? "gdnScanGroup" : "gdnScanShort");
                if(cu.copyUp(state, start.data(), stateSize * 4) ||
                   cu.copyUp(out, blank.data(), 6144 * n * 4) ||
                   !launchKernel(fn, group ? 8 : 4, group ? 16 : 48, group ? 64 : 128, 1, 0, args) ||
                   cu.sync() || cu.copyDown(got.data(), out, 6144 * n * 4) ||
                   cu.copyDown(got.data() + 6144 * n, state, stateSize * 4)) return 6;
                if(!pass) ref = got;
                else if(got != ref){
                    printf("Mismatch at n=%d keep=%d\n", n, keep);
                    return 7;
                }
            }
        }
    }
    int count = 3 * 6144;
    auto input = make(count), weight = make(128);
    int bytes = 2 * count + 4 * (count / 32) * 4;
    std::vector<unsigned char> ref(bytes), got(bytes);
    for(bool fuse : {false, true}){
        auto buffer = make(bytes / 4), scales = buffer + count, sums = scales + count / 8;
        auto fine = sums + count / 8, extra = fine + count, totals = extra + count / 8;
        uint64_t packed = fuse ? buffer : 0;
        void* norm[] = {&out, &u, &weight, &packed, &scales, &sums, &fine, &extra, &totals};
        void* pack[] = {&out, &count, &buffer, &scales, &sums, &fine, &extra, &totals};
        if(cu.copyDown(blank.data(), input, count * 4) || cu.copyUp(out, blank.data(), count * 4) ||
           !launchKernel(kernelFunction(module, "gdnNorm"), 48, 3, 128, 1, 0, norm) ||
           (!fuse && !launchKernel(kernelFunction(module, "quantizeFine"), count / 256, 1, 32, 8, 0, pack)) ||
           cu.sync() || cu.copyDown((fuse ? got : ref).data(), buffer, bytes)) return 9;
    }
    if(got != ref) return 10;
    int width = 4097;
    std::vector<float> logits(3 * width, -1.0f);
    logits[0] = logits[width - 1] = logits[width + 71] = logits[3 * width - 1] = 4.0f;
    unsigned int result[6] = {};
    void* args[] = {&input, &width, &out};
    if(cu.copyUp(input, logits.data(), logits.size() * 4) ||
       !launchKernel(kernelFunction(module, "greedyRows"), 3, 1, 1024, 1, 0, args) ||
       cu.sync() || cu.copyDown(result, out, sizeof(result)) ||
       result[1] != 0 || result[3] != 71 || result[5] != width - 1) return 11;
    puts("GDN output, state, quantized buffers and greedy selection match");
}
