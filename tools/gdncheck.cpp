#include "../src/gpukernels.h"
#include <random>

// Compare the short verification and grouped prefill scans to the regular scan.
int main() {
    auto& cu = cudaLink();
    if(!cu.ready) return 1;
    std::string src = modelKernelSource;
    auto gate = src.find("__device__ __forceinline__ float gateOf");
    auto scan = src.find("template<int Tile>\n__device__ __forceinline__ void scanRows");
    auto end = src.find("extern \"C\" __global__ void gdnNorm", scan);
    if(gate == src.npos || scan == src.npos || end == src.npos) return 2;
    std::string code = "typedef unsigned long long u64;\n#define VHEADS 48\n#define KHEADS 16\n"
                       "#define CONVW 10240\n#define INNER 6144\n";
    code += src.substr(gate, src.find("\n}", gate) + 3 - gate) + src.substr(scan, end - scan);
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
            for(int pass : {0, 1}){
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
    puts("GDN output and state match");
}
