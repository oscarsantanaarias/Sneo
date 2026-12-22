// compara el kernel nvfp4 de tensor cores con la cuenta exacta en cpu y con el kernel int8 de siempre
#define NOMINMAX
#include <winsock2.h>
#include "../src/gpumodel.h"
#include <random>

int main() {
    if(!useCuda()) return puts("no cuda"), 1;
    CudaLink& cu = cudaLink();
    const int experts = 64, teams = 32, rowsIn = 8;
    std::mt19937 dice(7);
    std::string log, sizes = "#define HIDDEN 2048\n#define HC 4\n#define QHEADS 16\n#define KVHEADS 2\n#define IHEADS 4\n#define KVW 512\n#define HCW 8192\n#define HCR 32\n#define KUSED 8\n#define EXPERTS 256\n#define PLAN_EXPERTS 256\n#define CONVW 12288\n#define INNER 4096\n#define VHEADS 32\n#define KHEADS 32\n#define EXACT_MIX 0\n#define SILU_NORM 0\n";
    KernelModule tile, old;
    std::string code = compileCode(nvTileSource, "sm_" + std::to_string(cu.major) + std::to_string(cu.minor), log);
    if(code.empty() || cu.moduleLoad(&tile.module, code.data()) != 0) return printf("nvTile did not build: %s\n", log.c_str()), 1;
    // sin una rtx 50 delante al menos se comprueba que los kernels compilan para ella
    for(auto [name, source, arch] : {std::tuple<const char*, const char*, const char*>{"nvTile", nvTileSource, "sm_120"}, {"fp4Rows", fp4KernelSource, "sm_120a"}}){
        std::string why;
        printf("%s for %s: %s\n", name, arch, compileCode(source, arch, why).empty() ? why.substr(0, 400).c_str() : "builds");
    }
    bool compare = buildModule(sizes + quantKernelSource + modelKernelSource, old);
    if(!compare) printf("old kernels did not build, only the check runs: %s\n", old.log.substr(0, 600).c_str());
    int bad = 0;
    for(auto [rows, cols] : {std::pair<int, int>{512, 2048}, {2048, 512}}){
        size_t stride = cols / 64 * 36, span = stride * rows;
        std::vector<uint8_t> weights(span * experts);
        for(size_t i = 0; i < weights.size(); i++) weights[i] = i % 36 < 4 ? (uint8_t)(20 + dice() % 60) : (uint8_t)dice();
        std::vector<float> input((size_t)teams * 4 * cols);
        std::normal_distribution<float> bell(0.0f, 1.5f);
        for(float& v : input) v = bell(dice);
        std::vector<int> crews(teams * 4), slots(teams * 4), rowOf(teams * 4), used(teams * 4, 1);
        for(int t = 0; t < teams; t++) for(int m = 0; m < 4; m++){
            crews[t * 4 + m] = m <= t % 4 ? t * 4 + m : -1;
            slots[t * 4 + m] = (t * 7) % experts;
            rowOf[t * 4 + m] = (int)(dice() % (teams * 4));
        }
        auto put = [&](const void* data, size_t size){ uint64_t p = 0; cu.alloc(&p, size); cu.copyUp(p, data, size); return p; };
        uint64_t out = 0, out2 = 0;
        cu.alloc(&out, teams * 4 * rows * 4);
        cu.alloc(&out2, teams * 4 * rows * 4);
        StagedSet set = {};
        set.count = 1;
        set.per = teams;
        set.type[0] = 40;
        set.weights[0] = put(weights.data(), weights.size());
        set.rowBytes[0] = stride;
        set.expertBytes[0] = span;
        set.slot[0] = put(slots.data(), slots.size() * 4);
        set.used[0] = put(used.data(), used.size() * 4);
        set.input[0] = put(rowOf.data(), rowOf.size() * 4);
        set.output[0] = out;
        set.team[0] = put(crews.data(), crews.size() * 4);
        uint64_t x = put(input.data(), input.size() * 4);
        void* args[] = {&set, &x, (void*)&cols, (void*)&rows, (void*)&cols};
        void* fn = kernelFunction(tile, "nvTile");
        auto time = [&](auto launch){
            for(auto warm = std::chrono::steady_clock::now(); std::chrono::steady_clock::now() - warm < std::chrono::milliseconds(1500);){
                for(int i = 0; i < 50; i++) launch();
                cu.sync();
            }
            cu.sync();
            auto from = std::chrono::steady_clock::now();
            for(int i = 0; i < 500; i++) launch();
            cu.sync();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count() / 500;
        };
        int code = 0;
        double mine = time([&]{ code |= launchKernel(fn, (rows + 127) / 128, teams, 256, 1, 4 * cols * 2, args) ? 0 : 1; });
        std::vector<float> got((size_t)teams * 4 * rows);
        code |= cu.copyDown(got.data(), out, got.size() * 4);
        auto real = [](int c){ static const float v[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; return c & 8 ? -v[c & 7] : v[c & 7]; };
        auto scale = [](int c){ int e = (c >> 3) & 15, m = c & 7; return e ? (1 + m / 8.0) * pow(2.0, e - 7) : m / 512.0; };
        double worst = 0, size = 0;
        for(int t = 0; t < teams; t++) for(int m = 0; m <= t % 4; m++) for(int r = 0; r < rows; r += 37){
            const uint8_t* w = weights.data() + span * slots[t * 4] + stride * r;
            const float* v = input.data() + (size_t)rowOf[t * 4 + m] * cols;
            double sum = 0, top = 0;
            for(int k = 0; k < cols; k++){
                const uint8_t* b = w + k / 64 * 36;
                int part = k % 64 / 16, j = k % 16;
                double term = real((b[4 + 8 * part + j % 8] >> (j / 8 * 4)) & 15) * scale(b[part]) * v[k];
                sum += term;
                top += term * term;
            }
            worst = std::max(worst, fabs(sum - got[(size_t)(t * 4 + m) * rows + r]) / sqrt(top));
        }
        if(code != 0 || worst > 2e-3) bad++;
        printf("%d x %d: code %d, worst error %.2e of the row, %.1f us", rows, cols, code, worst, mine);
        if(compare){
            PackedInput pack, fine;
            packInput(old, x, (int)input.size(), pack);
            set.output[0] = out2;
            int stage = 4 * (int)stride + 32, zero = 0;
            uint64_t none = 0;
            GridTables tables = {};
            void* old4[] = {&set, (void*)&cols, &pack.values, &pack.scales, &pack.sums, &none, &none, &none, (void*)&rows, (void*)&cols, &stage, &tables};
            void* fn4 = kernelFunction(old, "rowsTeam4");
            printf(", int8 kernel %.1f us", time([&]{ launchKernel(fn4, (rows + 31) / 32, teams, 256, 1, 8 * stage, old4); }));
            uint64_t v = 0, s = 0, q = 0;
            cu.alloc(&v, input.size()); cu.alloc(&s, input.size() / 8); cu.alloc(&q, input.size() / 8);
            void* old5[] = {&set, (void*)&cols, &pack.values, &pack.scales, &pack.sums, &v, &s, &q, (void*)&rows, (void*)&cols, &stage, &tables};
            printf(", int8 with residual %.1f us", time([&]{ launchKernel(fn4, (rows + 31) / 32, teams, 256, 1, 8 * stage, old5); }));
        }
        printf("\n");
    }
    printf(bad ? "FAIL\n" : "OK\n");
    return bad;
}
