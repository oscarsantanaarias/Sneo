#pragma once
#include "deep.h"

// el borrador de deepseek: tres capas como las del modelo que proponen cinco palabras de una vez, y cada una mira la que va antes
const char* deepGuessSource = R"(
DEEP_RISE(39)

// lo que piensa el modelo en tres de sus capas, el promedio de los cuatro canales
extern "C" __global__ void deepTap(const float* h,float* out,int first){
    int row=first+(int)blockIdx.y,j=blockIdx.x*256+threadIdx.x;
    if(row<0) return;
    h+=(u64)blockIdx.y*4*WIDE+j;
    out[(u64)row*3*WIDE+j]=(h[0]+h[WIDE]+h[2*WIDE]+h[3*WIDE])*0.25f;
}

extern "C" __global__ void deepSlots(const int* ids,const u64* homes,u64 up,NemoJob* jobs){
    int at=threadIdx.x;
    if(at>=30) return;
    u64 home=homes[ids[at]];
    jobs[at].up=home;
    jobs[at].down=home+up;
    jobs[at].row=at/6;
    jobs[at].at=at;
}

// lo seguro que va cada fila, falta sumar lo que dice la palabra de antes
extern "C" __global__ void deepTrust(const float* h,const float* coef,const float* gain,float* out){
    __shared__ float share[8];
    int r=blockIdx.x;
    h+=(u64)r*4*WIDE;
    coef+=r*24;
    float sum=0;
    for(int j=threadIdx.x;j<WIDE;j+=256) sum+=gain[j]*(coef[0]*h[j]+coef[1]*h[WIDE+j]+coef[2]*h[2*WIDE+j]+coef[3]*h[3*WIDE+j]);
    sum=nemoSum(share,sum);
    if(!threadIdx.x) out[r]=sum;
}

__device__ __forceinline__ float deepWide(u16 v){return __uint_as_float((u32)v<<16);}

// la nota de cada palabra mas lo bien que va detras de la anterior
extern "C" __global__ void deepLean(const float* logits,const u16* left,const u16* right,const int* before,float* out){
    int lane=threadIdx.x&31,word=blockIdx.x*8+threadIdx.x/32;
    if(word>=129280) return;
    left+=(u64)*before*256+lane*8;
    right+=(u64)word*256+lane*8;
    uint4 a=*(const uint4*)left,b=*(const uint4*)right;
    u32 x[4]={a.x,a.y,a.z,a.w},y[4]={b.x,b.y,b.z,b.w};
    float sum=0;
    #pragma unroll
    for(int k=0;k<4;k++) sum+=deepWide((u16)x[k])*deepWide((u16)y[k])+deepWide((u16)(x[k]>>16))*deepWide((u16)(y[k]>>16));
    for(int n=16;n;n>>=1) sum+=__shfl_down_sync(0xffffffff,sum,n);
    if(!lane) out[word]=logits[word]+sum;
}

struct DeepPick{int ids[16];float notes[16];int pick;float sure;};
struct DeepDesk{int at,token;float heat,least,luck[5];};

// las 16 mejores, y de ellas sale la que sigue: la primera si no hay temperatura, si no se sortea
extern "C" __global__ void deepDraw(const float* notes,const DeepDesk* desk,int step,const int* before,const u16* left,const float* gain,const float* sure,DeepPick* out,int* next){
    __shared__ float top[32],part[8];
    __shared__ int who[32];
    int t=threadIdx.x,warp=t/32,mine=t;
    float best=-1e30f;
    for(int v=t;v<129280;v+=1024) if(notes[v]>best){best=notes[v];mine=v;}
    if(warp<8){
        float v=gain[t]*deepWide(left[(u64)*before*256+t]);
        for(int n=16;n;n>>=1) v+=__shfl_down_sync(0xffffffff,v,n);
        if(!(t&31)) part[warp]=v;
    }
    __syncthreads();
    if(!t){
        float all=*sure;
        for(int w=0;w<8;w++) all+=part[w];
        out->sure=1/(1+expf(-all));
    }
    for(int k=0;k<16;k++){
        float high=best;
        int id=mine;
        for(int n=16;n;n>>=1){
            float other=__shfl_xor_sync(0xffffffff,high,n);
            int name=__shfl_xor_sync(0xffffffff,id,n);
            if(other>high || (other==high && name<id)){high=other;id=name;}
        }
        if(!(t&31)){top[warp]=high;who[warp]=id;}
        __syncthreads();
        if(!warp){
            high=top[t];
            id=who[t];
            for(int n=16;n;n>>=1){
                float other=__shfl_xor_sync(0xffffffff,high,n);
                int name=__shfl_xor_sync(0xffffffff,id,n);
                if(other>high || (other==high && name<id)){high=other;id=name;}
            }
        }
        __syncthreads();
        if(!t){top[0]=high;who[0]=id;out->notes[k]=high;out->ids[k]=id;}
        __syncthreads();
        // el que gano busca la siguiente suya
        if(mine==who[0]){
            float last=best;
            int from=mine;
            best=-1e30f;
            for(int v=t;v<129280;v+=1024) if((notes[v]<last || (notes[v]==last && v>from)) && notes[v]>best){best=notes[v];mine=v;}
        }
        __syncthreads();
    }
    if(t) return;
    int pick=0;
    if(desk->heat>0){
        float odds[16],sum=0,kept=0;
        for(int k=0;k<16;k++) sum+=odds[k]=expf((out->notes[k]-out->notes[0])/desk->heat);
        for(int k=0;k<16;k++){
            odds[k]=odds[k]/sum<desk->least?0:odds[k]/sum;
            kept+=odds[k];
        }
        float roll=desk->luck[step]*kept;
        for(int k=0;k<16 && roll>=0;k++) if(odds[k]>0){pick=k;roll-=odds[k];}
    }
    out->pick=pick;
    *next=out->ids[pick];
}
)";

// los que mas usa cada capa, medido escribiendo codigo y texto en ingles y en espanol
const uint8_t deepUsual[3][64]={
    {32,34,123,117,74,29,70,14,19,109,119,30,88,76,38,6,54,85,97,124,36,11,63,27,72,8,28,37,79,84,126,4,55,43,15,108,89,78,33,90,92,17,106,5,13,100,35,64,3,31,107,86,23,46,48,68,59,47,96,83,110,24,98,61},
    {57,58,73,25,70,11,1,121,82,111,64,21,53,90,30,41,66,98,27,61,55,37,123,54,109,118,68,62,101,113,110,85,39,56,5,89,78,43,115,26,49,102,45,77,24,71,126,42,52,125,28,79,114,46,96,116,20,35,51,18,122,97,60,65},
    {93,78,19,103,127,6,9,17,58,69,27,84,51,83,98,67,13,88,110,53,120,97,96,38,14,81,59,101,112,16,48,1,12,122,74,116,52,80,85,119,35,47,82,87,66,118,10,44,45,77,109,111,114,5,15,21,24,40,79,90,0,2,3,4}};

// las matrices vienen en 16 bits, en 8 ocupan la mitad y el borrador acierta igual
inline void deepShrink(const uint16_t* from,int cols,uint8_t* to){
    for(int b=0;b<cols/32;b++){
        float v[32],top=0;
        for(int k=0;k<32;k++){
            uint32_t bits=(uint32_t)from[b*32+k]<<16;
            memcpy(&v[k],&bits,4);
            top=std::max(top,std::fabs(v[k]));
        }
        const float step=top/127;
        const uint16_t d=(uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(step),0),0);
        memcpy(to+34*b,&d,2);
        for(int k=0;k<32;k++) ((int8_t*)to)[34*b+2+k]=(int8_t)std::lround(step>0?std::clamp(v[k]/step,-127.f,127.f):0);
    }
}

inline bool GpuModel::loadDeepDraft(){
    DeepRun& run=*deepRun;
    DeepRun::Guess& d=run.guess;
    CudaLink& cu=cudaLink();
    const int H=DeepRun::WIDE,FF=DeepRun::FF;
    ModelFile own;
    std::string trouble,wrong;
    if(!openModel(draftBlock,own,trouble)){
        problem=trouble;
        return false;
    }
    MappedFile map;
    map.file=CreateFileA(own.paths[0].c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,0,nullptr);
    if(map.file!=INVALID_HANDLE_VALUE) map.mapping=CreateFileMappingA(map.file,nullptr,PAGE_READONLY,0,0,nullptr);
    if(map.mapping) map.base=(const uint8_t*)MapViewOfFile(map.mapping,FILE_MAP_READ,0,0,0);
    auto shut=[&]{
        if(map.base) UnmapViewOfFile(map.base);
        if(map.mapping) CloseHandle(map.mapping);
        if(map.file!=INVALID_HANDLE_VALUE) CloseHandle(map.file);
    };
    const uint64_t before=allocations.size(),heldBefore=vramHeld;
    auto grab=[&](uint64_t bytes){
        uint64_t ptr=0;
        if(cu.alloc(&ptr,bytes)){
            if(wrong.empty()) wrong="its memory";
            return uint64_t(0);
        }
        allocations.push_back(ptr);
        vramHeld+=bytes;
        return ptr;
    };
    auto put=[&](const void* from,uint64_t bytes){
        uint64_t ptr=grab(bytes);
        if(ptr && cu.copyUp(ptr,from,bytes) && wrong.empty()) wrong="the copy";
        return ptr;
    };
    // donde empieza un tensor, si es del tipo y tamano que toca
    auto look=[&](const std::string& name,int type,uint64_t size)->const uint8_t*{
        const TensorInfo* t=findTensor(own,name);
        if(map.base && t && (int)t->type==type && t->elements==size) return map.base+t->offset;
        if(wrong.empty()) wrong=name;
        return nullptr;
    };
    auto list=[&](const std::string& name,uint64_t size){
        const uint8_t* from=look(name+".weight",0,size);
        return from?put(from,size*4):0;
    };
    auto matrix=[&](const std::string& name,int cols,int rows){
        NemoRun::Matrix m;
        const uint16_t* from=(const uint16_t*)look(name+".weight",30,(uint64_t)cols*rows);
        if(!from) return m;
        m.rows=rows;
        m.cols=cols;
        m.type=108;
        m.stride=(cols/32*34+15)&~15;
        std::vector<uint8_t> tidy(m.stride*rows);
        std::vector<std::thread> hands;
        for(int h=0;h<8;h++) hands.emplace_back([&,h]{
            std::vector<uint8_t> line(cols/32*34);
            for(int r=h;r<rows;r+=8){
                deepShrink(from+(size_t)r*cols,cols,line.data());
                nemoReorder(8,line.data(),cols,tidy.data()+r*m.stride);
            }
        });
        for(auto& h : hands) h.join();
        m.at=put(tidy.data(),tidy.size());
        return m;
    };
    auto targets=own.meta["dflash.target_layers"].wholes;
    const int64_t mask=own.meta["tokenizer.ggml.mask_token_id"].whole;
    if(targets.size()!=3 || mask<0 || mask>=129280) wrong="dflash.target_layers";
    else for(int k=0;k<3;k++) d.targets[k]=(int)targets[k];
    d.mask=(int)mask;
    d.join=matrix("fc",3*H,H);
    d.joinNorm=list("enc.output_norm",H);
    d.norm=list("output_norm",H);
    d.trust=list("conf_proj",H+256);
    const uint8_t *left=look("markov_w1.weight",30,129280ULL*256),*right=look("markov_w2.weight",30,129280ULL*256);
    if(left && right){
        d.left=put(left,129280ULL*512);
        d.right=put(right,129280ULL*512);
    }
    // con los expertos que mas usa basta, los demas no los puede elegir
    int keep=32;
    if(const char* asked=std::getenv("SNEO_DEEP_DRAFT_KEEP")) keep=std::atoi(asked)>64?128:std::clamp(std::atoi(asked),6,64);
    const uint64_t part=(uint64_t)H*FF/32*17;
    for(int l=0;l<3 && wrong.empty();l++){
        DeepRun::Block& L=d.layers[l];
        const std::string b="blk."+std::to_string(l)+".";
        L.norm=list(b+"attn_norm",H);
        L.attnKv=matrix(b+"attn_kv",H,512);
        L.kvNorm=list(b+"attn_kv_a_norm",512);
        L.attnQa=matrix(b+"attn_q_a",H,1280);
        L.qNorm=list(b+"attn_q_a_norm",1280);
        L.attnQb=matrix(b+"attn_q_b",1280,32768);
        L.outA=matrix(b+"attn_output_a",4096,8192);
        L.outB=matrix(b+"attn_output_b",8192,H);
        L.sinks=list(b+"attn_sinks",64);
        L.ffNorm=list(b+"ffn_norm",H);
        L.gateShared=matrix(b+"ffn_gate_shexp",H,FF);
        L.upShared=matrix(b+"ffn_up_shexp",H,FF);
        L.downShared=matrix(b+"ffn_down_shexp",FF,H);
        int k=0;
        for(const char* name : {"fn","scale","base"}){
            const uint64_t size[]={4ULL*H*24,3,24};
            L.mixAttn[k]=list(b+"hc_attn_"+name,size[k]);
            L.mixFf[k]=list(b+"hc_ffn_"+name,size[k]);
            k++;
        }
        const uint8_t *router=look(b+"ffn_gate_inp.weight",0,128ULL*H),*bias=look(b+"exp_probs_b.bias",0,128);
        const uint8_t* from[3]={look(b+"ffn_gate_exps.weight",39,128ULL*H*FF),look(b+"ffn_up_exps.weight",39,128ULL*H*FF),look(b+"ffn_down_exps.weight",39,128ULL*H*FF)};
        if(!wrong.empty()) break;
        std::vector<float> rows(384ULL*H),lean(384,-1e9f);
        memcpy(rows.data(),router,128ULL*H*4);
        L.router.at=put(rows.data(),rows.size()*4);
        L.router.type=0;
        L.router.rows=384;
        L.router.cols=H;
        L.router.stride=H*4;
        L.upBytes=2*part;
        L.downBytes=part;
        L.slots=grab(3*part*keep);
        std::vector<uint64_t> homes(384);
        for(int s=0;s<keep && wrong.empty();s++){
            const int e=keep==128?s:deepUsual[l][s];
            memcpy(&lean[e],bias+e*4,4);
            homes[e]=L.slots+s*3*part;
            for(int k=0;k<3;k++) if(cu.copyUp(homes[e]+k*part,from[k]+e*part,part)) wrong="the copy";
        }
        L.bias=put(lean.data(),384*4);
        d.homes[l]=put(homes.data(),384*8);
    }
    d.taps=grab((uint64_t)NemoRun::PIECE_ROWS*3*H*4);
    d.place=grab(256);
    d.picks=grab(DeepRun::Guess::BACK);
    d.notes=grab(129280*4);
    void* p=nullptr;
    if(!cu.hostAlloc(&p,DeepRun::Guess::DESK,0)) pinned.push_back(p);
    d.desk=(char*)p;
    if(!d.desk && wrong.empty()) wrong="its memory";
    shut();
    d.ready=wrong.empty();
    if(!d.ready){
        problem="Invalid DeepSeek draft: "+wrong;
        while(allocations.size()>before){
            cu.release(allocations.back());
            allocations.pop_back();
        }
        vramHeld=heldBefore;
        return false;
    }
    const TensorInfo* emb=findTensor(file,"token_embd.weight");
    for(int r=1;r<5;r++) dequantRow(emb->type,maps[emb->file].base+emb->offset+mask*(emb->bytes/129280),(float*)(d.desk+64)+r*H,H);
    return true;
}

// deja en el escritorio las cinco palabras que siguen, cada una con sus 16 mejores
inline bool GpuModel::deepGuess(int token,double temperature,double least,std::mt19937_64& random){
    DeepRun& run=*deepRun;
    DeepRun::Guess& d=run.guess;
    if(!d.ready || tokens.size()+16>(size_t)contextLimit || token<0 || token>=129280 || !useCuda()) return false;
    CudaQueue& queue=cudaQueue();
    const int H=DeepRun::WIDE,FF=DeepRun::FF,n=5;
    const TensorInfo* emb=findTensor(file,"token_embd.weight");
    bool ok=queue.streamSync(stream)==0;
    struct Desk{int at,token;float heat,least,luck[5];};
    Desk& desk=*(Desk*)d.desk;
    desk.at=(int)tokens.size();
    desk.token=token;
    desk.heat=(float)std::max(0.,temperature);
    desk.least=(float)least;
    for(float& v : desk.luck) v=std::uniform_real_distribution<float>(0,1)(random);
    dequantRow(emb->type,maps[emb->file].base+emb->offset+token*(emb->bytes/129280),(float*)(d.desk+64),H);
    auto steps=[&]{
        auto go=[&](const std::string& name,int gridX,int gridY,int blockX,int blockY,auto... values){
            void* args[]={(void*)&values...};
            void* fn=kernelFunction(module,name.c_str());
            if(!fn || cudaLink().launch(fn,gridX,gridY,1,blockX,blockY,1,0,stream,args,nullptr)) ok=false;
        };
        auto pack=[&](uint64_t from,int count){go("quantizeInput",(count+255)/256,1,32,8,from,count,run.packed,run.scales,run.sums);};
        auto mul=[&](const NemoRun::Matrix& m,uint64_t from,uint64_t to){
            go("nemoMany"+std::to_string(m.type),(m.rows+7)/8,1,32,8,m.at,m.stride,from,run.packed,run.scales,run.sums,to,m.rows,m.cols,0,n,tables);
        };
        const uint64_t none=0,place=d.place,freq=run.freq[0],lanes=run.lanes;
        queue.copyUp(place,d.desk,64,stream);
        queue.copyUp(run.words,d.desk+64,n*H*4,stream);
        go("deepEnter",H/256,n,256,1,run.words,lanes,run.coefF);
        for(int l=0;l<3;l++){
            DeepRun::Block& L=d.layers[l];
            const uint64_t ring=run.ring+(40ULL+l)*DeepRun::RING*1024,ids=d.picks+DeepRun::Guess::PICKS+l*120;
            go("deepWeigh",20,n,256,1,lanes,L.mixAttn[0],run.q);
            go("deepMix",n,1,32,1,run.q,L.mixAttn[1],L.mixAttn[2],run.coefA);
            go("deepJoin",n,1,256,1,lanes,run.coefF,L.norm,run.x,run.packed,run.scales,run.sums);
            mul(L.attnKv,run.x,run.raw);
            go("deepKeep",n,1,256,1,run.raw,L.kvNorm,freq,place,ring);
            mul(L.attnQa,run.x,run.qr);
            go("deepNorm",n,1,256,1,run.qr,L.qNorm,1280,run.qr,run.packed,run.scales,run.sums);
            mul(L.attnQb,run.qr,run.q);
            go("deepSpin",n*8,1,32,8,run.q,512,n*64,64,place,freq);
            // las cinco se ven entre ellas, tambien las que van despues
            go("deepGlance",128,n,256,1,run.q,ring,none,none,L.sinks,place,-1,run.parts);
            go("deepAgree",8,n,256,1,run.parts,place,freq,run.answer,run.packed,run.scales,run.sums);
            go("deepGroups108",1024,n,32,8,L.outA.at,L.outA.stride,run.answer,run.packed,run.scales,run.sums,run.low,tables);
            pack(run.low,8192*n);
            mul(L.outB,run.low,run.y);
            go("deepSpread",H/256,n,256,1,lanes,run.y,run.coefA);

            go("deepWeigh",20,n,256,1,lanes,L.mixFf[0],run.q);
            go("deepMix",n,1,32,1,run.q,L.mixFf[1],L.mixFf[2],run.coefF);
            go("deepJoin",n,1,256,1,lanes,run.coefA,L.ffNorm,run.x,run.packed,run.scales,run.sums);
            mul(L.router,run.x,run.scores);
            go("deepRoute",n,1,384,1,run.scores,L.bias,ids,run.shares,run.x,none);
            go("deepSlots",1,1,32,1,ids,d.homes[l],L.upBytes,run.jobs);
            go("deepRise39",FF/8,n*6,32,8,run.jobs,L.upBytes/(2*FF),run.x,run.packed,run.scales,run.sums,run.middle,tables);
            mul(L.gateShared,run.x,run.wide1);
            mul(L.upShared,run.x,run.wide2);
            go("deepBend",n*FF/256,1,256,1,run.wide1,run.wide2,run.wide1,run.packed,run.scales,run.sums);
            mul(L.downShared,run.wide1,run.y);
            pack(run.middle,n*6*FF);
            go("nemoExpert39",H/8,n*6,32,8,run.jobs,1,L.downBytes/H,run.middle,run.packed,run.scales,run.sums,run.parts,H,FF,tables);
            go("deepGather",H/256,n,256,1,run.parts,run.shares,run.y,run.jobs,none,none);
            go("deepSpread",H/256,n,256,1,lanes,run.y,run.coefF);
        }
        go("deepTrust",n,1,256,1,lanes,run.coefF,d.trust,place+128);
        go("deepJoin",n,1,256,1,lanes,run.coefF,d.norm,run.x,run.packed,run.scales,run.sums);
        mul(run.head,run.x,run.logits);
        for(int r=0;r<n;r++){
            const uint64_t before=r?place+64+r*4:place+4;
            go("deepLean",129280/8,1,256,1,run.logits+r*129280ULL*4,d.left,d.right,before,d.notes);
            go("deepDraw",1,1,1024,1,d.notes,place,r,before,d.left,d.trust+H*4,place+128+r*4,d.picks+r*sizeof(DeepRun::Guess::Pick),place+64+(r+1)*4);
        }
        queue.copyDown(d.desk+DeepRun::Guess::DESK-DeepRun::Guess::BACK,d.picks,DeepRun::Guess::BACK,stream);
    };
    if(!d.graph && ok){
        void* taken=nullptr;
        if(queue.beginCapture(stream,0)) return false;
        steps();
        if(queue.endCapture(stream,&taken) || queue.instantiate(&d.graph,taken,0)) ok=false;
        if(taken) queue.graphDestroy(taken);
    }
    ok=ok && queue.graphLaunch(d.graph,stream)==0 && queue.streamSync(stream)==0;
    if(!ok) std::cout<<"deep: the draft stopped, writing goes on without it"<<std::endl;
    d.ready=ok;
    if(ok && std::getenv("SNEO_DEEP_DRAFT_KEEP")){
        const int* ids=(const int*)(d.desk+DeepRun::Guess::DESK-DeepRun::Guess::BACK+DeepRun::Guess::PICKS);
        for(int k=0;k<90;k++) if(ids[k]>=0 && ids[k]<128) d.seen[k/30][ids[k]]++;
        if(++d.turns%200==0) for(int l=0;l<3;l++){
            std::vector<int> order(128);
            std::iota(order.begin(),order.end(),0);
            std::stable_sort(order.begin(),order.end(),[&](int a,int b){return d.seen[l][a]>d.seen[l][b];});
            uint64_t all=0,some=0;
            for(int k=0;k<128;k++){all+=d.seen[l][order[k]];if(k<32) some+=d.seen[l][order[k]];}
            std::cout<<"draft experts "<<l<<" ("<<some*100/all<<"% in 32):";
            for(int k=0;k<64;k++) std::cout<<" "<<order[k];
            std::cout<<std::endl;
        }
    }
    return ok;
}

// la cadena que se va a comprobar, hasta donde vale la pena
inline DraftTree GpuModel::deepChain(int token,double temperature,double least){
    DeepRun::Guess& d=deepRun->guess;
    NemoRun::Draft& s=deepRun->draft;
    const DeepRun::Guess::Pick* picks=(const DeepRun::Guess::Pick*)(d.desk+DeepRun::Guess::DESK-DeepRun::Guess::BACK);
    DraftTree tree;
    tree.nodes.push_back({token});
    s.sure.clear();
    float reach=1;
    for(int r=0;r<5;r++){
        const DeepRun::Guess::Pick& p=picks[r];
        const int sure=std::clamp(int(p.sure*16),0,15);
        reach*=s.kept[sure];
        if(reach<s.floor) break;
        DraftNode& last=tree.nodes.back();
        last.drawn=r+1;
        if(temperature>0){
            double odds[16],sum=0,kept=0;
            for(int k=0;k<16;k++) sum+=odds[k]=std::exp((p.notes[k]-p.notes[0])/temperature);
            for(int k=0;k<16;k++) kept+=odds[k]=odds[k]/sum<least && k!=p.pick?0:odds[k]/sum;
            for(int k=0;k<16;k++) if(odds[k]>0) last.odds.push_back({p.ids[k],odds[k]/kept});
        }else last.odds={{p.ids[0],1.0}};
        DraftNode node;
        node.id=p.ids[p.pick];
        node.parent=r;
        node.depth=r+1;
        tree.nodes.push_back(node);
        s.sure.push_back(sure);
    }
    return tree;
}

// de las palabras comprobadas se quedan las primeras: lo de las otras se pisa al seguir
inline bool GpuModel::deepAccept(int count){
    if(count<1 || savedTokens[1]+count>tokens.size()) return false;
    tokens.resize(savedTokens[1]+count);
    return true;
}

inline bool GpuModel::deepSettle(int count){
    NemoRun::Draft& s=deepRun->draft;
    for(int i=0;i<(int)s.sure.size() && i<count;i++) s.kept[s.sure[i]]+=((i+1<count)-s.kept[s.sure[i]])/64;
    return deepAccept(count);
}
