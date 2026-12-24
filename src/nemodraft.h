#pragma once
// el borrador de NemoChonk: cinco capas que miran lo que el modelo penso y proponen las palabras que siguen
static const char* nemoDraftSource = R"(
// 16 palabras por una matriz de 4 bits. Los pesos van en ladrillos de 16 filas por 32, asi cada grupo de hilos lee el suyo
// de corrido, y detras de todos van las escalas
__device__ __forceinline__ u32 nemoDuo(float a,float b){return (__float_as_uint(a)>>16)|(__float_as_uint(b)&0xffff0000u);}
extern "C" __global__ void __launch_bounds__(256) nemoThin(const u8* weights,const float* input,float* output,int rows,int cols){
    __shared__ float parts[8][256];
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3,bricks=cols/32;
    const uint2* codes=(const uint2*)(weights+(u64)blockIdx.x*bricks*256)+lane;
    const float* steps=(const float*)(weights+(u64)rows*cols/2)+(u64)blockIdx.x*bricks*16+g;
    float all[8]={};
    for(int b=warp;b<bricks;b+=8){
        uint2 raw=codes[b*32];
        float up=steps[b*16],down=steps[b*16+8],sum[8]={};
        #pragma unroll
        for(int half=0;half<2;half++){
            u32 w[4],x[4];
            #pragma unroll
            for(int i=0;i<4;i++){
                u32 c=(i&1?raw.y:raw.x)>>(16*half+8*(i>>1));
                w[i]=nemoDuo((int)(c&15)-8,(int)((c>>4)&15)-8);
                const float* from=input+(u64)(g+(i&1)*8)*cols+b*32+half*16+(i>>1)*8+2*t;
                // redondea a media precision
                x[i]=nemoDuo(__uint_as_float(__float_as_uint(from[0])+0x8000u),__uint_as_float(__float_as_uint(from[1])+0x8000u));
            }
#if __CUDA_ARCH__ >= 800
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                :"+f"(sum[0]),"+f"(sum[1]),"+f"(sum[2]),"+f"(sum[3]):"r"(w[0]),"r"(w[1]),"r"(w[2]),"r"(w[3]),"r"(x[0]),"r"(x[2]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                :"+f"(sum[4]),"+f"(sum[5]),"+f"(sum[6]),"+f"(sum[7]):"r"(w[0]),"r"(w[1]),"r"(w[2]),"r"(w[3]),"r"(x[1]),"r"(x[3]));
#endif
        }
        #pragma unroll
        for(int i=0;i<8;i++) all[i]+=sum[i]*(i&2?down:up);
    }
    #pragma unroll
    for(int i=0;i<8;i++) parts[warp][lane*8+i]=all[i];
    __syncthreads();
    if(warp) return;
    #pragma unroll
    for(int i=0;i<8;i++){
        float v=0;
        for(int k=0;k<8;k++) v+=parts[k][lane*8+i];
        output[(u64)((i>>2)*8+2*t+(i&1))*rows+blockIdx.x*16+g+(i&2)*4]=v;
    }
}
extern "C" __global__ void nemoSift(const float* x,const float* coeff,const float* delta,float* out,int post){
    int col=blockIdx.x*256+threadIdx.x,row=blockIdx.y;
    float y=0;
    for(int k=0;k<4&&k<=row;k++) y+=x[(row-k)*3072+col]*(coeff[(post*4+k)*3072+col]+delta[(row*8+post*4+k)*192+col/16]);
    out+=row*3072+col;
    *out=post?*out+y:y;
}
// las 24 cabezas van de 3 en 3, se dejan de 4 en 4 con una vacia para usar la misma atencion que muse
extern "C" __global__ void nemoSpread(const float* in,float* query,float* key,float* value){
    int j=blockIdx.x*256+threadIdx.x,h=j>>7;
    in+=blockIdx.y*5120;
    if(j<4096) query[blockIdx.y*4096+j]=h%4==3?0.f:in[(h/4*3+h%4)*128+(j&127)];
    else if(j<5120) key[blockIdx.y*1024+j-4096]=in[j-1024];
    else value[blockIdx.y*1024+j-5120]=in[j-1024];
}
extern "C" __global__ void nemoRise(const float* in,float* out){
    int j=blockIdx.x*256+threadIdx.x;
    in+=blockIdx.y*24576+j;
    out[blockIdx.y*12288+j]=in[0]*in[12288]/(1+expf(-in[12288]));
}
extern "C" __global__ void nemoReap(const float* sums,const float2* tops,float* out){
    int row=blockIdx.y,h=blockIdx.x*2+(threadIdx.x>>7),t=threadIdx.x&127,from=row*32+h/3*4+h%3;
    float top=-1.e30f,mass=0,v=0;
    for(int p=0;p<16;p++){
        float2 a=tops[p*512+from];
        if(a.y>0) top=fmaxf(top,a.x);
    }
    for(int p=0;p<16;p++){
        float2 a=tops[p*512+from];
        if(a.y<=0) continue;
        float fade=exp2f(a.x-top);
        mass+=a.y*fade;
        v+=sums[(p*512+from)*128+t]*fade;
    }
    out[row*3072+h*128+t]=mass>0?v/mass:0.f;
}
)";

// las piezas que comparte con muse: elegir las mejores palabras en la tarjeta, la atencion y las matrices de media precision
inline bool GpuModel::nemoKit(){
    std::string source=R"(
#define HIDDEN 3072
#define HC 1
#define HCW 3072
#define HCR 32
#define KUSED 1
#define EXPERTS 32
#define PLAN_EXPERTS 32
#define CONVW 4
#define INNER 12288
#define VHEADS 32
#define KHEADS 8
#define QHEADS 32
#define KVHEADS 8
#define KVW 1024
#define IHEADS 0
#define EXACT_MIX 0
#define SILU_NORM 1
)";
    return buildModule(source+quantKernelSource+modelKernelSource+slabSource+museSource+nemoDraftSource,nemoRun->kit) && kernelFunction(nemoRun->kit,"museTop");
}

// de media precision a 4 bits: cada 32 pesos prueban varias escalas y se quedan con la que menos se equivoca
inline std::vector<uint8_t> nemoBricks(const uint16_t* from,int rows,int cols){
    std::vector<uint8_t> all((size_t)rows*cols/2+(size_t)rows*cols/8);
    float* steps=(float*)(all.data()+(size_t)rows*cols/2);
    std::vector<std::thread> hands;
    std::atomic<int> next{0};
    for(int h=0;h<12;h++) hands.emplace_back([&]{
        for(int block;(block=next++)<rows/16;) for(int b=0;b<cols/32;b++) for(int r=0;r<16;r++){
            const uint16_t* w=from+(size_t)(block*16+r)*cols+b*32;
            float v[32],peak=0,best=0,step=0;
            for(int i=0;i<32;i++){
                uint32_t bits=(uint32_t)w[i]<<16;
                memcpy(&v[i],&bits,4);
                if(std::fabs(v[i])>std::fabs(peak)) peak=v[i];
            }
            for(int n=0;n<8 && peak!=0;n++){
                float turn=-(6.6f+0.2f*n)/peak,cross=0,square=0;
                for(int i=0;i<32;i++){
                    float q=std::min(7.f,std::max(-8.f,std::nearbyintf(v[i]*turn)));
                    cross+=q*v[i];
                    square+=q*q;
                }
                if(square>0 && cross*cross/square>best){
                    best=cross*cross/square;
                    step=cross/square;
                }
            }
            size_t brick=(size_t)block*(cols/32)+b;
            steps[brick*16+r]=step;
            uint8_t* to=all.data()+brick*256;
            for(int i=0;i<32;i++){
                int q=step!=0?(int)std::min(7.f,std::max(-8.f,std::nearbyintf(v[i]/step)))+8:8;
                int lane=r%8*4+i%8/2,at=lane*8+r/8*4+i/16*2+i%16/8;
                to[at]|=q<<(4*(i%2));
            }
        }
    });
    for(auto& h : hands) h.join();
    return all;
}

inline bool GpuModel::loadNemoDraft(){
    NemoRun& run=*nemoRun;
    NemoRun::Draft& d=run.draft;
    CudaLink& cu=cudaLink();
    SafeFile in;
    if(!in.open(draftBlock,problem)) return false;
    auto grab=[&](uint64_t bytes){
        uint64_t ptr=0;
        if(cu.alloc(&ptr,bytes)) return uint64_t(0);
        allocations.push_back(ptr);
        vramHeld+=bytes;
        return ptr;
    };
    std::string wrong;
    // varias matrices que leen lo mismo quedan una debajo de otra y se calculan de una vez
    auto stack=[&](const std::string& at,std::initializer_list<const char*> names,int rows){
        std::vector<uint16_t> all;
        for(const char* name : names){
            const SafeTensor* t=in.find(at+name+".weight");
            if(t && t->dtype=="BF16" && t->shape.size()==2 && t->shape[1]==3072 && t->end-t->begin==t->shape[0]*6144) all.insert(all.end(),(const uint16_t*)t->data,(const uint16_t*)t->data+t->shape[0]*3072);
        }
        uint64_t ptr=0;
        if(all.size()!=(size_t)rows*3072){
            if(wrong.empty()) wrong=at+*names.begin();
            return ptr;
        }
        std::vector<uint8_t> bricks=nemoBricks(all.data(),rows,3072);
        if((!(ptr=grab(bricks.size())) || cu.copyUp(ptr,bricks.data(),bricks.size())) && wrong.empty()) wrong=at;
        return ptr;
    };
    auto lay=[&](const std::string& name,std::vector<uint64_t> shape){
        auto t=in.tensors.find(name);
        uint64_t size=1,ptr=0;
        for(uint64_t s : shape) size*=s;
        if(t==in.tensors.end() || t->second.dtype!="BF16" || t->second.shape!=shape || t->second.end-t->second.begin!=size*2){
            if(wrong.empty()) wrong=name;
            return ptr;
        }
        // las normas y los filtros se usan en 32 bits, las matrices se quedan como vienen
        bool thin=shape.size()!=2;
        std::vector<uint32_t> full(thin?size:0);
        for(size_t i=0;i<full.size();i++) full[i]=(uint32_t)((const uint16_t*)t->second.data)[i]<<16;
        uint64_t bytes=thin?size*4:size*2;
        // los dos diccionarios se leen por filas sueltas, esos no se comprimen
        if(!thin && shape[0]!=262144){
            std::vector<uint8_t> bricks=nemoBricks((const uint16_t*)t->second.data,(int)shape[0],(int)shape[1]);
            if((!(ptr=grab(bricks.size())) || cu.copyUp(ptr,bricks.data(),bricks.size())) && wrong.empty()) wrong=name;
            return ptr;
        }
        if((!(ptr=grab(bytes)) || cu.copyUp(ptr,thin?(const void*)full.data():t->second.data,bytes)) && wrong.empty()) wrong=name;
        return ptr;
    };
    d.join=lay("fc.weight",{3072,15360});
    d.joinNorm=lay("hidden_norm.weight",{3072});
    d.norm=lay("norm.weight",{3072});
    d.sense=lay("candidate_selector.hidden_projection.weight",{256,3072});
    d.left=lay("candidate_selector.predecessor_codebook",{262144,256});
    d.right=lay("candidate_selector.successor_codebook",{262144,256});
    for(int i=0;i<5;i++){
        std::string b="layers."+std::to_string(i)+".";
        NemoRun::Draft::Layer& L=d.layers[i];
        L.norm=lay(b+"input_layernorm.weight",{3072});
        L.after=lay(b+"post_attention_layernorm.weight",{3072});
        L.base=lay(b+"attention_conv.base_kernel",{2,4,3072});
        L.shift=lay(b+"attention_conv.kernel_projection.weight",{1536,3072});
        L.baseUp=lay(b+"mlp_conv.base_kernel",{2,4,3072});
        L.shiftUp=lay(b+"mlp_conv.kernel_projection.weight",{1536,3072});
        L.ask=stack(b+"self_attn.",{"q_proj","k_proj","v_proj"},5120);
        L.k=lay(b+"self_attn.k_proj.weight",{1024,3072});
        L.v=lay(b+"self_attn.v_proj.weight",{1024,3072});
        L.out=lay(b+"self_attn.o_proj.weight",{3072,3072});
        L.qNorm=lay(b+"self_attn.q_norm.weight",{128});
        L.kNorm=lay(b+"self_attn.k_norm.weight",{128});
        L.rise=stack(b+"mlp.",{"up_proj","gate_proj"},24576);
        L.down=lay(b+"mlp.down_proj.weight",{3072,12288});
        // las cuatro primeras miran 4096 palabras atras y la ultima todas, aqui hasta 14 mil
        L.span=i<4?6272:16384;
        L.window=i<4?4096:14272;
        if(!(L.cells=grab((uint64_t)L.span*4096)) && wrong.empty()) wrong="the draft context";
    }
    d.taps=grab((uint64_t)run.batch*15360*4);
    d.picks=grab(NemoRun::Draft::PICKS);
    d.place=grab(64);
    void* p=nullptr;
    if(!cu.hostAlloc(&p,NemoRun::Draft::DESK,0)) pinned.push_back(p);
    d.desk=(char*)p;
    if(wrong.empty() && (!d.taps || !d.picks || !d.place || !d.desk)) wrong="its memory";
    in.close();
    if(!wrong.empty()) problem="Invalid NemoChonk draft: "+wrong;
    d.ready=wrong.empty();
    return d.ready;
}

// guarda en el borrador lo que el modelo penso de las n palabras que acaba de leer
inline void GpuModel::nemoLearn(int n,uint64_t taps,uint64_t place,const std::function<void(const char*,int,int,void**)>& go){
    NemoRun& run=*nemoRun;
    NemoRun::Draft& d=run.draft;
    auto call=[&](const char* name,int x,int y,auto... values){
        void* args[]={(void*)&values...};
        go(name,x,y,args);
    };
    auto mul=[&](uint64_t w,uint64_t from,uint64_t to,int rows,int cols){
        for(uint64_t r=0;r<(uint64_t)n;r+=16) call("nemoThin",rows/16,1,w,from+r*cols*4,to+r*rows*4,rows,cols);
    };
    uint64_t none=0;
    mul(d.join,taps,run.q,3072,15360);
    call("museRms",n,1,run.q,d.joinNorm,run.z,3072,1e-6f,none);
    for(int i=0;i<5;i++){
        NemoRun::Draft::Layer& L=d.layers[i];
        mul(L.k,run.z,run.k,1024,3072);
        mul(L.v,run.z,run.v,1024,3072);
        call("museReady",8,n,none,none,run.k,L.kNorm,run.v,L.cells,place,none,0,8,L.span,i<4?-10000.f:0.f,1e-6f);
    }
}

// deja en ids las 16 mejores palabras de cada una de las que siguen, y en links cuanto vale cada una detras de cada otra
inline bool GpuModel::nemoGuess(int token){
    NemoRun& run=*nemoRun;
    NemoRun::Draft& d=run.draft;
    if(!d.ready || tokens.size()+16>(size_t)contextLimit || token<0 || token>=262144 || !useCuda()) return false;
    CudaQueue& queue=cudaQueue();
    const TensorInfo* emb=findTensor(file,"token_embd.weight");
    bool ok=queue.streamSync(stream)==0;
    float* words=(float*)(d.desk+64);
    for(int r=0;r<16;r++) if(r==0 || !d.masked) dequantRow(emb->type,maps[emb->file].base+emb->offset+(r?999:token)*(emb->bytes/262144),words+r*3072,3072);
    d.masked=true;
    ((int*)d.desk)[0]=(int)tokens.size();
    ((int*)d.desk)[1]=token;
    auto steps=[&]{
        auto launch=[&](KernelModule& where,const char* name,int x,int y,int bx,int by,auto... values){
            void* args[]={(void*)&values...};
            void* fn=kernelFunction(where,name);
            if(!fn || cudaLink().launch(fn,x,y,1,bx,by,1,0,stream,args,nullptr)) ok=false;
        };
        auto go=[&](const char* name,int x,int y,auto... values){launch(run.kit,name,x,y,256,1,values...);};
        auto mul=[&](uint64_t w,uint64_t from,uint64_t to,int rows,int cols){go("nemoThin",rows/16,1,w,from,to,rows,cols);};
        uint64_t none=0,x=run.x,z=run.z,gate=run.y,delta=run.extra,anchor=d.place+4,ids=d.picks,scores=ids+NemoRun::Draft::REACH*64,links=scores+NemoRun::Draft::REACH*64;
        queue.copyUp(d.place,d.desk,8,stream);
        queue.copyUp(x,words,16*3072*4,stream);
        for(int i=0;i<5;i++){
            NemoRun::Draft::Layer& L=d.layers[i];
            float theta=i<4?-10000.f:0.f;
            go("museRms",16,1,x,L.norm,z,3072,1e-6f,none);
            mul(L.shift,z,delta,1536,3072);
            go("nemoSift",12,16,z,L.base,delta,gate,0);
            mul(L.ask,gate,run.answer,5120,3072);
            go("nemoSpread",24,16,run.answer,run.q,run.k,run.v);
            launch(run.kit,"museReady",40,16,64,1,run.q,L.qNorm,run.k,L.kNorm,run.v,L.cells,d.place,none,32,8,L.span,theta,1e-6f);
            go("museGlance",8,8,run.q,L.cells,d.place,run.gate,run.scores,L.span,L.window);
            go("nemoReap",12,16,run.gate,run.scores,run.answer);
            mul(L.out,run.answer,z,3072,3072);
            go("nemoSift",12,16,z,L.base,delta,x,1);
            go("museRms",16,1,x,L.after,z,3072,1e-6f,none);
            mul(L.shiftUp,z,delta,1536,3072);
            go("nemoSift",12,16,z,L.baseUp,delta,gate,0);
            mul(L.rise,gate,run.middle,24576,3072);
            go("nemoRise",48,16,run.middle,run.mixed);
            mul(L.down,run.mixed,z,3072,12288);
            go("nemoSift",12,16,z,L.baseUp,delta,x,1);
        }
        go("museRms",16,1,x,d.norm,z,3072,1e-6f,none);
        mul(d.sense,z,run.latent,256,3072);
        // de la primera ya se sabe cual es, se miran las que siguen
        const int many=NemoRun::Draft::REACH;
        const uint64_t rows=z+3072*4,before=run.logits-262144*4;
        launch(module,"quantizeInput",3072*many/256,1,32,8,rows,3072*many,run.packed,run.scales,run.sums);
        launch(module,((run.head.type>100?"nemoFour":"nemoMany")+std::to_string(run.head.type)).c_str(),(run.head.rows+7)/8,1,32,8,run.head.at,run.head.stride,rows,run.packed,run.scales,run.sums,run.logits,run.head.rows,3072,0,many,tables);
        go("museShortlist",many,1,before,262144,ids,scores,1.f,1.e6f);
        launch(run.kit,"museLinks",many,1,32,16,anchor,ids,scores,run.latent,d.left,d.right,links);
        queue.copyDown(d.desk+NemoRun::Draft::DESK-NemoRun::Draft::PICKS,d.picks,NemoRun::Draft::PICKS,stream);
    };
    if(!d.graph && ok){
        void* taken=nullptr;
        if(queue.beginCapture(stream,0)) return false;
        steps();
        if(queue.endCapture(stream,&taken) || queue.instantiate(&d.graph,taken,0)) ok=false;
        if(taken) queue.graphDestroy(taken);
    }
    ok=ok && queue.graphLaunch(d.graph,stream)==0 && queue.streamSync(stream)==0;
    d.ready=ok;
    return ok;
}

// la cadena que se va a comprobar: cada palabra se sortea con lo que dice el borrador. Se decide si vale la pena
// seguir antes de sortear, si no el texto no saldria con la misma probabilidad
inline DraftTree GpuModel::nemoChain(int token,double temperature,double least,std::mt19937_64& random){
    NemoRun::Draft& d=nemoRun->draft;
    const char* picks=d.desk+NemoRun::Draft::DESK-NemoRun::Draft::PICKS;
    const int* ids=(const int*)picks;
    const float* links=(const float*)(picks+NemoRun::Draft::REACH*128);
    DraftTree tree;
    tree.nodes.push_back({token});
    d.sure.clear();
    float reach=1;
    for(int r=0,before=0;r<NemoRun::Draft::REACH;r++){
        const float* row=links+r*256+before*16;
        int best=int(std::max_element(row,row+16)-row),pick=best;
        double odds[16],sum=0,heat=temperature>0?temperature:1;
        for(int k=0;k<16;k++) sum+=odds[k]=std::exp((row[k]-row[best])/heat);
        int sure=std::min(15,int(16/sum));
        reach*=d.kept[sure];
        if(reach<d.floor) break;
        DraftNode& last=tree.nodes.back();
        last.drawn=r+1;
        if(temperature>0){
            sum=0;
            for(double& o : odds) sum+=o=o<least?0:o;
            double roll=std::uniform_real_distribution<double>(0,sum)(random);
            for(int k=0;k<16 && roll>=0;k++) if(odds[k]>0){
                pick=k;
                roll-=odds[k];
            }
            for(int k=0;k<16;k++) if(odds[k]>0) last.odds.push_back({ids[r*16+k],odds[k]/sum});
        }else last.odds={{ids[r*16+pick],1.0}};
        DraftNode node;
        node.id=ids[r*16+pick];
        node.parent=r;
        node.depth=r+1;
        tree.nodes.push_back(node);
        d.sure.push_back(sure);
        before=pick;
    }
    return tree;
}

// se quedan las primeras palabras, y se aprende cuanto acierta el borrador segun lo seguro que iba
inline bool GpuModel::nemoSettle(int count){
    NemoRun::Draft& d=nemoRun->draft;
    for(int i=0;i<(int)d.sure.size() && i<count;i++) d.kept[d.sure[i]]+=((i+1<count)-d.kept[d.sure[i]])/64;
    return nemoAccept(count);
}
