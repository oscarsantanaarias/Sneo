#include "../src/net.h"
#include "../src/brain.h"
#include <chrono>
#include <cstdio>

int main(){
    if(!useCuda()) return 1;
    auto& cu=cudaLink();
    auto g=std::make_unique<GpuModel>();
    g->contextLimit=131072;
    constexpr uint64_t mb=1ULL<<20;
    if(!g->stretchBuffer(512*mb,{{0,4096}}) || !g->growContext(g->kvStart)) return 2;
    auto& nv=nvmlLink();
    auto original=nv.getMemory;
    nv.ready=true;
    nv.getMemory=[](void*,unsigned long long* p){p[0]=24ULL<<30;p[1]=280ULL<<20;return 0;};
    if(!g->reachContext(16385) || g->kvRoom!=20480) return 3;
    nv.getMemory=original;
    g->tokens.push_back(42);
    g->trimContext();
    if(g->kvRoom!=20480) return 4;
    g->tokens.clear();
    auto pages=g->stretchPages.size();
    g->trimContext();
    if(g->kvRoom!=16384 || g->stretchPages.size()>=pages || !g->contextAllocation(20480)) return 5;
    uint64_t bytes=g->contextAllocation(20480);
    g->freePages.push_back(0);
    uint64_t reused=g->contextAllocation(20480);
    g->freePages.clear();
    if(reused+g->pageGrain!=bytes) return 6;
    if(!g->growContext(32768)) return 7;
    auto t=std::chrono::steady_clock::now();
    g->trimContext();
    double trim=g->since(t);
    if(g->kvRoom!=16384 || g->contextAllocation(16384)) return 8;
    printf("KV growth, active guard, trim and reuse passed. Released %.1f MiB in %.3f ms\n",g->contextAllocation(32768)/double(mb),trim);
    void* host=nullptr;
    uint64_t gpu=0;
    if(cu.alloc(&gpu,512*mb) || cu.hostAlloc(&host,512*mb,0)) return 9;
    memset(host,0x5a,512*mb);
    for(int size:{1,16,64,256,512}){
        std::vector<double> up,down;
        for(int i=0;i<13;i++){
            t=std::chrono::steady_clock::now();
            if(cu.copyUp(gpu,host,size*mb) || cu.sync()) return 10;
            up.push_back(g->since(t));
            t=std::chrono::steady_clock::now();
            if(cu.copyDown(host,gpu,size*mb) || cu.sync()) return 11;
            down.push_back(g->since(t));
        }
        std::sort(up.begin(),up.end());
        std::sort(down.begin(),down.end());
        printf("%d MiB RAM->VRAM %.3f ms VRAM->RAM %.3f ms\n",size,up[6],down[6]);
    }
    cu.hostFree(host);
    cu.release(gpu);
}
