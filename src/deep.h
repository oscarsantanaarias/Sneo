#pragma once
#include "nemo.h"

// deepseek 4.1: 40 capas con cuatro canales. Cada palabra mira las 128 anteriores y las 512 mejores de una memoria resumida
// los expertos se reparten entre la tarjeta, la ram y el disco igual que en nemo
const char* deepSource = R"(
NEMO_TYPE(19) NEMO_TYPE(29) NEMO_TYPE(41)
#define WIDE 5120
#define RING 640
#define TINY 1e-20f

// cuanto lee cada canal, cuanto recibe y como se mezclan entre ellos: 4 + 4 + 16 numeros por palabra
extern "C" __global__ void deepMix(const float* h,const float* fn,const float* scale,const float* base,float* coef){
    __shared__ float share[8],part[8][24];
    int t=threadIdx.x,lane=t&31,warp=t/32;
    h+=(u64)blockIdx.x*4*WIDE;
    coef+=blockIdx.x*24;
    float sum[24],power=0;
    #pragma unroll
    for(int m=0;m<24;m++) sum[m]=0;
    for(int i=t;i<4*WIDE;i+=256){
        float v=h[i];
        power+=v*v;
        #pragma unroll
        for(int m=0;m<24;m++) sum[m]+=v*fn[m*4*WIDE+i];
    }
    #pragma unroll
    for(int m=0;m<24;m++){
        for(int n=16;n;n>>=1) sum[m]+=__shfl_down_sync(0xffffffff,sum[m],n);
        if(!lane) part[warp][m]=sum[m];
    }
    float r=1/sqrtf(nemoSum(share,power)/(4*WIDE)+TINY);
    if(warp) return;
    float mix=0,v=0;
    if(lane<8) for(int w=0;w<8;w++) mix+=part[w][lane]*r;
    int e=lane&15;
    for(int w=0;w<8;w++) v+=part[w][8+e]*r;
    if(lane<4) coef[lane]=1/(1+expf(-(mix*scale[0]+base[lane])))+1e-6f;
    else if(lane<8) coef[lane]=2/(1+expf(-(mix*scale[1]+base[lane])));
    v=v*scale[2]+base[8+e];
    float top=fmaxf(v,__shfl_xor_sync(0xffffffff,v,1));
    top=fmaxf(top,__shfl_xor_sync(0xffffffff,top,2));
    v=expf(v-top);
    // 20 vueltas para que cada fila y cada columna sumen uno
    for(int k=0;k<20;k++){
        float row=v+__shfl_xor_sync(0xffffffff,v,1);
        row+=__shfl_xor_sync(0xffffffff,row,2);
        v=k?v/(row+1e-6f):v/row+1e-6f;
        float col=v+__shfl_xor_sync(0xffffffff,v,4);
        col+=__shfl_xor_sync(0xffffffff,col,8);
        v/=col+1e-6f;
    }
    if(lane<16) coef[8+e]=v;
}

// junta los cuatro canales, normaliza y deja la entrada tambien en 8 bits
extern "C" __global__ void deepJoin(const float* h,const float* coef,const float* gain,float* out,i8* packed,float* scales,int* sums){
    __shared__ float share[8];
    u64 r=blockIdx.x;
    int t=threadIdx.x;
    h+=r*4*WIDE;
    coef+=r*24;
    float v[WIDE/256],sum=0;
    #pragma unroll
    for(int i=0;i<WIDE/256;i++){
        const float* x=h+i*256+t;
        v[i]=coef[0]*x[0]+coef[1]*x[WIDE]+coef[2]*x[2*WIDE]+coef[3]*x[3*WIDE];
        sum+=v[i]*v[i];
    }
    float n=1/sqrtf(nemoSum(share,sum)/WIDE+TINY);
    #pragma unroll
    for(int i=0;i<WIDE/256;i++){
        float y=v[i]*n*gain[i*256+t];
        out[r*WIDE+i*256+t]=y;
        nemoTight(y,r*WIDE+i*256+(t&~31),packed,scales,sums);
    }
}

// lo que salio de una parte vuelve a los cuatro canales
extern "C" __global__ void deepSpread(float* h,const float* y,const float* coef){
    u64 r=blockIdx.y;
    int j=blockIdx.x*256+threadIdx.x;
    h+=r*4*WIDE+j;
    coef+=r*24;
    float x[4],v=y[r*WIDE+j];
    for(int k=0;k<4;k++) x[k]=h[k*WIDE];
    for(int k=0;k<4;k++) h[k*WIDE]=coef[4+k]*v+coef[8+k]*x[0]+coef[12+k]*x[1]+coef[16+k]*x[2]+coef[20+k]*x[3];
}

extern "C" __global__ void deepEnter(const float* words,float* h,float* coef){
    int j=blockIdx.x*256+threadIdx.x;
    u64 r=blockIdx.y;
    for(int k=0;k<4;k++) h[(r*4+k)*WIDE+j]=words[r*WIDE+j];
    // la primera capa lee la palabra tal cual
    if(j<4) coef[r*24+j]=j?0:1;
}

// lo que la tabla de grupos de palabras sabe de esta, cada canal toma la parte que le sirve
extern "C" __global__ void deepRecall(const float* told,const float* gate,float* h){
    __shared__ float share[8];
    u64 r=blockIdx.y;
    int k=blockIdx.x,t=threadIdx.x;
    const float* key=told+(r*5+k)*WIDE,*value=told+(r*5+4)*WIDE;
    float* x=h+(r*4+k)*WIDE;
    gate+=k*WIDE;
    float a=0,b=0,dot=0;
    for(int i=t;i<WIDE;i+=256){
        a+=x[i]*x[i];
        b+=key[i]*key[i];
        dot+=x[i]*key[i]*gate[i];
    }
    a=nemoSum(share,a)/WIDE+TINY;
    b=nemoSum(share,b)/WIDE+TINY;
    dot=nemoSum(share,dot)/sqrtf(a)/sqrtf(b)/sqrtf((float)WIDE);
    float s=sqrtf(fmaxf(fabsf(dot),1e-6f)),open=1/(1+expf(dot<0?s:-s));
    for(int i=t;i<WIDE;i+=256) x[i]+=open*value[i];
}

extern "C" __global__ void deepNorm(const float* x,const float* gain,int width,float* out,i8* packed,float* scales,int* sums){
    __shared__ float share[8];
    u64 at=(u64)blockIdx.x*width;
    int t=threadIdx.x;
    float sum=0;
    for(int i=t;i<width;i+=256) sum+=x[at+i]*x[at+i];
    float n=1/sqrtf(nemoSum(share,sum)/width+TINY);
    for(int i=t;i<width;i+=256){
        float v=x[at+i]*n*gain[i];
        out[at+i]=v;
        nemoTight(v,at+i-(t&31),packed,scales,sums);
    }
}

__device__ __forceinline__ float deepTurn(float me,float other,bool odd,float angle){
    float s,c;
    sincosf(angle,&s,&c);
    return odd?other*s+me*c:me*c-other*s;
}

// marca la posicion en los ultimos 64 numeros de cada fila
extern "C" __global__ void deepSpin(float* x,int width,int rows,int per,int first,const float* freq){
    int row=blockIdx.x*8+threadIdx.y,p=threadIdx.x;
    if(row>=rows) return;
    float* v=x+(u64)row*width+width-64+2*p;
    float a=v[0],b=v[1],angle=(first+row/per)*freq[p];
    v[0]=deepTurn(a,b,false,angle);
    v[1]=deepTurn(b,a,true,angle);
}

// la palabra para las que vienen: 512 numeros en un anillo
extern "C" __global__ void deepKeep(const float* raw,const float* gain,const float* freq,int first,u16* ring){
    __shared__ float share[8],y[512];
    int r=blockIdx.x,t=threadIdx.x,p=first+r;
    raw+=(u64)r*512;
    float a=raw[t],b=raw[256+t],n=1/sqrtf(nemoSum(share,a*a+b*b)/512+TINY);
    y[t]=a*n*gain[t];
    y[256+t]=b*n*gain[256+t];
    __syncthreads();
    u16* to=ring+(u64)(p%RING)*512;
    to[t]=nemoHalf(y[t]);
    to[256+t]=nemoHalf(t<192?y[256+t]:deepTurn(y[256+t],y[(256+t)^1],t&1,p*freq[(t-192)/2]));
}

// una o dos palabras seguidas quedan en un solo resumen, que se guarda para siempre
extern "C" __global__ void deepSqueeze(const float* raw,const float* notes,float* past,int first,int ratio,const float* gain,const float* freq,float* plain,u16* cells){
    __shared__ float share[8],y[512];
    int r=blockIdx.x,t=threadIdx.x,p=first+r;
    float v[2],sum=0;
    bool closes=(p+1)%ratio==0;
    for(int i=0;i<2;i++){
        int c=i*256+t;
        v[i]=raw[(u64)r*512+c];
        if(ratio<2) {sum+=v[i]*v[i];continue;}
        float note=notes[(u64)r*512+c],*own=past+(u64)(p%RING)*1024+c;
        own[0]=v[i];
        own[512]=note;
        if(closes){
            const float* back=past+(u64)((p-1)%RING)*1024+c;
            float old=r?raw[(u64)(r-1)*512+c]:back[0],oldNote=r?notes[(u64)(r-1)*512+c]:back[512];
            float w=1/(1+expf(oldNote-note));
            v[i]=old*(1-w)+v[i]*w;
        }
        sum+=v[i]*v[i];
    }
    float n=1/sqrtf(nemoSum(share,sum)/512+TINY);
    for(int i=0;i<2;i++) plain[(u64)r*512+i*256+t]=y[i*256+t]=closes?v[i]*n*gain[i*256+t]:0;
    __syncthreads();
    if(!closes) return;
    u16* to=cells+(u64)(p/ratio)*512;
    to[t]=nemoHalf(y[t]);
    to[256+t]=nemoHalf(t<192?y[256+t]:deepTurn(y[256+t],y[(256+t)^1],t&1,(p+1-ratio)*freq[(t-192)/2]));
}

// la marca con la que se busca ese resumen
extern "C" __global__ void deepMark(const float* raw,const float* gain,const float* freq,int first,int ratio,u16* marks){
    __shared__ float y[128];
    int r=blockIdx.x,t=threadIdx.x,p=first+r;
    if((p+1)%ratio) return;
    raw+=(u64)r*128;
    __shared__ float share[4];
    float v=raw[t],sum=v*v;
    for(int n=16;n;n>>=1) sum+=__shfl_down_sync(0xffffffff,sum,n);
    if(!(t&31)) share[t/32]=sum;
    __syncthreads();
    float n=1/sqrtf((share[0]+share[1]+share[2]+share[3])/128+TINY);
    y[t]=v*n*gain[t];
    __syncthreads();
    marks[(u64)(p/ratio)*128+t]=nemoHalf(t<64?y[t]:deepTurn(y[t],y[t^1],t&1,(p+1-ratio)*freq[(t-64)/2]));
}

// nota de cada resumen para cada palabra
extern "C" __global__ void deepScan(const float* ask,const float* lift,const u16* marks,int first,int ratio,const u8* open,int blocks,float* scores,int room){
    int c=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
    if(c>=(first+r+1)/ratio) return;
    if(open && !open[(u64)r*blocks+c/8]){
        scores[(u64)r*room+c]=-1e30f;
        return;
    }
    const u16* m=marks+(u64)c*128;
    ask+=(u64)r*4096;
    float dot[32],sum=0;
    #pragma unroll
    for(int h=0;h<32;h++) dot[h]=0;
    for(int i=0;i<128;i++){
        float v=half(m[i]);
        #pragma unroll
        for(int h=0;h<32;h++) dot[h]+=v*ask[h*128+i];
    }
    for(int h=0;h<32;h++) sum+=fmaxf(dot[h],0.f)*lift[r*32+h];
    scores[(u64)r*room+c]=sum/64;
}

extern "C" __global__ void deepPick(const float* scores,int first,int ratio,int room,int* list){
    int r=blockIdx.x;
    nemoBest(scores+(u64)r*room,(first+r+1)/ratio,512,list+r*512);
}

// en textos muy largos la capa 20 elige 2048 grupos de ocho resumenes y las siguientes solo buscan ahi
extern "C" __global__ void deepPeak(const float* scores,int first,int room,float* tops,int blocks){
    int b=blockIdx.x*256+threadIdx.x,r=blockIdx.y,count=first+r+1;
    if(b*8>=count) return;
    float top=-1e30f;
    for(int c=b*8;c<min(count,b*8+8);c++) top=fmaxf(top,scores[(u64)r*room+c]);
    tops[(u64)r*blocks+b]=b==(count-1)/8?1e30f:top;
}

extern "C" __global__ void deepOpen(const float* tops,int first,int blocks,int* list,u8* open){
    int r=blockIdx.x,count=(first+r+8)/8;
    list+=r*2048;
    open+=(u64)r*blocks;
    nemoBest(tops+(u64)r*blocks,count,2048,list);
    for(int b=threadIdx.x;b<blocks;b+=1024) open[b]=0;
    __syncthreads();
    for(int k=threadIdx.x;k<min(count,2048);k+=1024) open[list[k]]=1;
}

// cada grupo de 32 hilos hace una cabeza: mira la ventana y los resumenes elegidos, y suma segun se va leyendo
extern "C" __global__ void deepLook(const float* ask,const u16* ring,const u16* cells,const int* list,const float* sinks,int first,int ratio,const float* freq,float* out,i8* packed,float* scales,int* sums){
    int r=blockIdx.y,h=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x&31,p=first+r;
    int near=min(p+1,128),far=ratio?min((p+1)/ratio,512):0;
    u64 at=((u64)r*64+h)*512;
    ask+=at;
    float q[16],v[16],k[16],top=sinks[h],all=1;
    #pragma unroll
    for(int j=0;j<16;j++){q[j]=ask[j*32+lane];v[j]=0;}
    for(int n=0;n<near+far;n++){
        const u16* row=(n<near?ring+(u64)((p-n)%RING)*512:cells+(u64)list[r*512+n-near]*512)+lane;
        float dot=0;
        #pragma unroll
        for(int j=0;j<16;j++){k[j]=half(row[j*32]);dot+=q[j]*k[j];}
        for(int w=16;w;w>>=1) dot+=__shfl_xor_sync(0xffffffff,dot,w);
        dot/=sqrtf(512.f);
        if(dot>top){
            float less=expf(top-dot);
            top=dot;
            all*=less;
            #pragma unroll
            for(int j=0;j<16;j++) v[j]*=less;
        }
        float w=expf(dot-top);
        all+=w;
        #pragma unroll
        for(int j=0;j<16;j++) v[j]+=w*k[j];
    }
    #pragma unroll
    for(int j=0;j<16;j++){
        float y=v[j]/all;
        if(j>13) y=deepTurn(y,__shfl_xor_sync(0xffffffff,y,1),lane&1,-p*freq[(j-14)*16+lane/2]);
        out[at+j*32+lane]=y;
        nemoTight(y,at+j*32,packed,scales,sums);
    }
}

// ocho grupos de cabezas, cada uno con su matriz
template<int T> __device__ __forceinline__ void deepGroups(const u8* w,u64 stride,const float* x,const i8* packed,const float* scales,const int* sums,float* out,GridTables t){
    int row=blockIdx.x*8+threadIdx.y,n=blockIdx.y;
    u64 at=(u64)n*32768+row/1024*4096;
    float sum[1];
    nemoLine<T,1>(w+stride*row,4096,x+at,packed+at,scales+at/32,sums+at/32,t,1,sum);
    if(!threadIdx.x) out[(u64)n*8192+row]=sum[0];
}
#define DEEP_GROUPS(T) extern "C" __global__ void deepGroups##T(const u8* w,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,GridTables t){deepGroups<T>(w,s,x,p,c,m,o,t);}
DEEP_GROUPS(108) DEEP_GROUPS(113) DEEP_GROUPS(114) DEEP_GROUPS(12)

__device__ __forceinline__ float deepBent(float gate,float up){
    gate=fminf(gate,10.f);
    return gate/(1+expf(-gate))*fminf(fmaxf(up,-10.f),10.f);
}

extern "C" __global__ void deepBend(const float* gate,const float* up,float* out,i8* packed,float* scales,int* sums){
    int at=blockIdx.x*256+threadIdx.x;
    float v=deepBent(gate[at],up[at]);
    out[at]=v;
    nemoTight(v,at&~31,packed,scales,sums);
}

// la subida de cada experto son dos matrices seguidas: la puerta y el valor
template<int T> __device__ __forceinline__ void deepRise(const NemoJob* jobs,u64 stride,const float* x,const i8* packed,const float* scales,const int* sums,float* out,GridTables t){
    int row=blockIdx.x*8+threadIdx.y,n=blockIdx.y;
    NemoJob job=jobs[n];
    u64 at=(u64)WIDE*job.row;
    const u8* line=(const u8*)job.up+stride*row;
    float gate[1],up[1];
    nemoLine<T,1>(line,WIDE,x+at,packed+at,scales+at/32,sums+at/32,t,1,gate);
    nemoLine<T,1>(line+stride*2304,WIDE,x+at,packed+at,scales+at/32,sums+at/32,t,1,up);
    if(!threadIdx.x) out[(u64)n*2304+row]=deepBent(gate[0],up[0]);
}
#define DEEP_RISE(T) extern "C" __global__ void deepRise##T(const NemoJob* j,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,GridTables t){deepRise<T>(j,s,x,p,c,m,o,t);}
DEEP_RISE(10) DEEP_RISE(11) DEEP_RISE(12) DEEP_RISE(16) DEEP_RISE(17) DEEP_RISE(18) DEEP_RISE(19) DEEP_RISE(21) DEEP_RISE(22) DEEP_RISE(29) DEEP_RISE(41)

// los seis expertos de cada palabra, ordenados por nota mas preferencia, y su peso ya repartido
extern "C" __global__ void deepRoute(const float* scores,const float* bias,int* ids,float* shares){
    __shared__ float rank[12];
    __shared__ int who[12];
    int t=threadIdx.x,r=blockIdx.x;
    float x=scores[r*384+t],score=sqrtf(x>20?x:log1pf(expf(x))),key=score+bias[t];
    int wanted[6];
    float got[6],sum=0;
    for(int k=0;k<6;k++){
        float top=key;
        int best=t;
        for(int n=16;n;n>>=1){
            float other=__shfl_xor_sync(0xffffffff,top,n);
            int id=__shfl_xor_sync(0xffffffff,best,n);
            if(other>top || (other==top && id<best)){top=other;best=id;}
        }
        if(!(t&31)){rank[t/32]=top;who[t/32]=best;}
        __syncthreads();
        top=rank[0];
        best=who[0];
        for(int w=1;w<12;w++) if(rank[w]>top){top=rank[w];best=who[w];}
        __syncthreads();
        if(t==best){rank[0]=score;key=-1e30f;}
        __syncthreads();
        wanted[k]=best;
        got[k]=rank[0];
        sum+=got[k];
        __syncthreads();
    }
    if(!t) for(int k=0;k<6;k++){
        shares[r*6+k]=got[k]/(sum+TINY)*1.5f;
        ids[r*6+k]=wanted[k];
    }
}

extern "C" __global__ void deepGather(const float* parts,const float* shares,float* y){
    u64 r=blockIdx.y;
    int j=blockIdx.x*256+threadIdx.x;
    float v=0;
    for(int k=0;k<6;k++) v+=shares[r*6+k]*parts[(r*6+k)*WIDE+j];
    y[r*WIDE+j]+=v;
}
)";

struct DeepRun : NemoRun {
    static constexpr int WIDE = 5120, FF = 2304, MANY = 384, USED = 6, RING = 640, COLS = 24;
    struct Block : Layer {
        Matrix attnKv, attnQa, attnQb, outA, outB, gate, gateShared, upShared, downShared, squeeze, note, markIn, markAsk, lift, recall;
        uint64_t norm, kvNorm, qNorm, sinks, ffNorm, bias, squeezeNorm = 0, markNorm = 0, recallGate = 0;
        uint64_t mixAttn[3], mixFf[3];
        uint64_t cells = 0, marks = 0, past = 0;   // solo en las capas que resumen
        int ratio = 0, source = -1;
        const TensorInfo *gateHome = nullptr;
    };
    std::vector<Block> blocks;
    uint64_t ring = 0, ringBytes = 0;
    uint64_t coefA, coefF, told, qr, raw, rawNote, plain, look, low, wide1, wide2, scoresAll, tops, cand, open, freq[2];
    // la tabla de grupos de palabras: 768 millones de filas en el disco
    ModelFile book;
    MappedFile bookMap;
    const TensorInfo* bookRows = nullptr;
    float* bookHost = nullptr;
    std::vector<int64_t> stir, sizes, starts, clean;
    int empty = 0;
    // las filas que le tocan a la ultima palabra de words segun ella y las tres anteriores
    void lines(int which, const int* words, int have, int64_t* out) const {
        uint64_t mixed = 0;
        bool cut = false;
        for(int k = 0; k < 4; k++){
            cut = cut || k >= have || clean[words[-k]] < 0;
            mixed ^= (uint64_t)(cut ? empty : clean[words[-k]]) * (uint64_t)stir[which * 4 + k];
            for(int h = 0; k && h < 8; h++){
                int col = which * COLS + (k - 1) * 8 + h;
                out[(k - 1) * 8 + h] = starts[col] + int64_t(mixed % (uint64_t)sizes[col]);
            }
        }
    }
};

// saca un experto del archivo: puerta, valor y bajada seguidos
inline void deepFetch(const std::vector<MappedFile>& maps,const DeepRun::Block& L,int e,char* to){
    for(const TensorInfo* t : {L.gateHome,L.upHome,L.downHome}){
        const uint64_t each=t->bytes/DeepRun::MANY;
        const uint8_t* from=maps[t->file].base+t->offset+e*each;
        memcpy(to,from,each);
        VirtualUnlock((LPVOID)from,(SIZE_T)each);
        to+=each;
    }
}

// la tabla de grupos de palabras viene en el propio modelo o en otra version del mismo que este al lado
inline bool GpuModel::deepBook(){
    DeepRun& run=*deepRun;
    const char* name="per_layer_token_embd.weight";
    auto good=[&](const ModelFile& f){
        const TensorInfo* t=findTensor(f,name);
        return t && t->type==11 && t->dims[0]==256 && t->dims[1]>=(uint64_t)(run.starts.back()+run.sizes.back());
    };
    if(good(file)) run.book=file;
    else{
        std::error_code e;
        std::filesystem::path home=std::filesystem::path(file.paths[0]).parent_path();
        std::vector<std::filesystem::path> places={home};
        for(auto& d : std::filesystem::directory_iterator(home.parent_path(),e)) if(d.is_directory(e) && d.path()!=home) places.push_back(d.path());
        for(auto& place : places){
            for(auto& f : std::filesystem::directory_iterator(place,e)){
                std::string own=f.path().filename().string(),trouble;
                if(own.rfind("DeepSeek-V4.1-Flash",0) || own.find("-00001-of-")==std::string::npos || f.path().string()==file.paths[0]) continue;
                ModelFile other;
                if(openModel(f.path().string(),other,trouble) && good(other)) run.book=other;
            }
            if(!run.book.paths.empty()) break;
        }
    }
    if(run.book.paths.empty()){
        problem="DeepSeek needs its n-gram table (per_layer_token_embd.weight). It comes in the IQ2_XXS files: keep that folder beside this one";
        return false;
    }
    run.bookRows=findTensor(run.book,name);
    MappedFile& m=run.bookMap;
    m.file=CreateFileA(run.book.paths[run.bookRows->file].c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_RANDOM_ACCESS,nullptr);
    if(m.file!=INVALID_HANDLE_VALUE) m.mapping=CreateFileMappingA(m.file,nullptr,PAGE_READONLY,0,0,nullptr);
    if(m.mapping) m.base=(const uint8_t*)MapViewOfFile(m.mapping,FILE_MAP_READ,0,0,0);
    if(!m.base) problem="cannot map the DeepSeek n-gram table";
    else std::cout<<"deep: n-gram table read from "<<run.book.paths[run.bookRows->file]<<std::endl;
    return m.base!=nullptr;
}

inline bool GpuModel::loadDeep(int threads){
    deep=true;
    if(const char* gb=std::getenv("SNEO_TEST_CARD_GB")){
        size_t left=0,all=0;
        uint64_t ptr=0,want=uint64_t(std::atof(gb)*1073741824.0);
        cudaLink().info(&left,&all);
        if(left>want && !cudaLink().alloc(&ptr,left-want)) allocations.push_back(ptr);
    }
    foresee=streamPrefill=residual=false;
    const int H=DeepRun::WIDE,FF=DeepRun::FF,MANY=DeepRun::MANY;
    deepRun=std::make_shared<DeepRun>();
    DeepRun& run=*deepRun;
    auto wholes=[&](const char* key){return file.meta[std::string("deepseek41.")+key].wholes;};
    run.stir=wholes("ple.layer_multipliers");
    run.sizes=wholes("ple.head_vocab_sizes");
    run.starts=wholes("ple.head_offsets");
    run.clean=wholes("engram.token_map");
    const std::vector<int64_t> ratios=wholes("attention.compress_ratios"),recalls=wholes("ple.layers");
    const size_t pad=metaWhole(file,"deepseek41.engram.pad_token_id",0);
    if(file.hidden!=5120 || file.layers!=40 || file.experts!=384 || file.expertsUsed!=6 || file.vocabRows!=129280 || ratios.size()<40 || recalls.size()!=2 ||
       run.stir.size()!=8 || run.sizes.size()!=48 || run.starts.size()!=48 || run.clean.size()!=129280 || pad>=run.clean.size() ||
       *std::min_element(run.sizes.begin(),run.sizes.end())<1){
        problem="Unsupported DeepSeek layout";
        return false;
    }
    run.empty=(int)run.clean[pad];
    if(!deepBook()) return false;
    contextLimit=std::min(contextLimit,131072);
    CudaLink& cu=cudaLink();
    CudaQueue& queue=cudaQueue();
    char luid[8]={};
    unsigned int nodes=0;
    if(cu.luid && !cu.luid(luid,&nodes,cu.device)) vramBudget.open(luid);
    size_t freeNow=0,total=0;
    cu.info(&freeNow,&total);
    if(!useCuda() || !queue.ready || !buildModule(std::string(quantKernelSource)+nemoSource+deepSource,module)){
        problem="DeepSeek CUDA failed "+module.log;
        return false;
    }
    for(const std::string& path : file.paths){
        MappedFile mapped;
        mapped.file=CreateFileA(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,0,nullptr);
        if(mapped.file!=INVALID_HANDLE_VALUE) mapped.mapping=CreateFileMappingA(mapped.file,nullptr,PAGE_READONLY,0,0,nullptr);
        if(mapped.mapping) mapped.base=(const uint8_t*)MapViewOfFile(mapped.mapping,FILE_MAP_READ,0,0,0);
        maps.push_back(mapped);
        if(!mapped.base){
            problem="cannot map "+path;
            return false;
        }
    }
    auto grab=[&](uint64_t bytes){
        uint64_t ptr=0;
        if(cu.alloc(&ptr,bytes)){
            problem="Insufficient GPU memory for DeepSeek";
            return uint64_t(0);
        }
        allocations.push_back(ptr);
        vramHeld+=bytes;
        return ptr;
    };
    auto pin=[&](uint64_t bytes){
        void* p=nullptr;
        if(cu.hostAlloc(&p,bytes,0)) return (char*)nullptr;
        pinned.push_back(p);
        return (char*)p;
    };
    std::vector<uint8_t> blob(33936);
    memcpy(blob.data(),grid2xxs,2048);
    memcpy(blob.data()+2048,grid2xs,4096);
    memcpy(blob.data()+6144,grid2s,8192);
    memcpy(blob.data()+14336,grid3xxs,1024);
    memcpy(blob.data()+15360,grid3s,2048);
    memcpy(blob.data()+17408,signTable,128);
    memcpy(blob.data()+17536,nonLinear4,16);
    memcpy(blob.data()+17552,grid1s,16384);
    uint64_t table=grab(blob.size());
    if(!table || cu.copyUp(table,blob.data(),blob.size())) return false;
    tables={table,table+2048,table+6144,table+14336,table+15360,table+17408,table+17536,table+17552};

    std::string wrong;
    auto tensor=[&](const std::string& name,uint64_t cols,uint64_t rows,uint64_t many=1){
        const TensorInfo* t=findTensor(file,name);
        bool fits=t && t->dims[0]==cols && t->dims[1]==rows && t->dims[2]==many && t->dims[3]==1 && kernelFunction(module,("nemoMul"+std::to_string(t->type)).c_str());
        if(!fits && wrong.empty()) wrong=name;
        return fits?t:nullptr;
    };
    auto matrix=[&](const std::string& name,int cols,int rows,int many=1){
        NemoRun::Matrix m;
        const TensorInfo* t=tensor(name+".weight",cols,rows,many);
        if(!t) return m;
        rows*=many;
        const uint64_t from=t->bytes/rows;
        const bool even=t->type==8 || (cols%256==0 && (t->type==13 || (t->type==14 && cols%1024==0)));
        m.rows=rows;
        m.cols=cols;
        m.type=even?100+t->type:t->type;
        m.stride=!even?from:t->type==13?(cols/2+cols/8+cols/16+cols/64+15)&~15:(from+15)&~15ULL;
        const uint8_t* home=maps[t->file].base+t->offset;
        std::vector<uint8_t> tidy(even?m.stride*rows:0);
        std::vector<std::thread> hands;
        for(int h=0;even && h<8;h++) hands.emplace_back([&,h]{
            for(int r=h;r<rows;r+=8) nemoReorder(t->type,home+r*from,cols,tidy.data()+r*m.stride);
        });
        for(auto& h : hands) h.join();
        m.at=grab(m.stride*rows);
        if((!m.at || cu.copyUp(m.at,even?tidy.data():home,m.stride*rows)) && wrong.empty()) wrong=name;
        VirtualUnlock((LPVOID)home,(SIZE_T)t->bytes);
        return m;
    };
    auto list=[&](const std::string& name,uint64_t size){
        const TensorInfo* t=findTensor(file,name);
        uint64_t ptr=t && t->type==0 && t->elements==size?grab(size*4):0;
        if((!ptr || cu.copyUp(ptr,maps[t->file].base+t->offset,size*4)) && wrong.empty()) wrong=name;
        return ptr;
    };
    uint64_t each=0;
    int source=-1;
    run.blocks.resize(40);
    for(int i=0;i<40 && wrong.empty();i++){
        DeepRun::Block& L=run.blocks[i];
        std::string b="blk."+std::to_string(i)+".";
        L.ratio=(int)ratios[i];
        if(L.ratio<0 || L.ratio>2 || (L.ratio && i<2)) wrong=b+"compress ratio";
        L.norm=list(b+"attn_norm.weight",H);
        L.attnKv=matrix(b+"attn_kv",H,512);
        L.kvNorm=list(b+"attn_kv_a_norm.weight",512);
        L.attnQa=matrix(b+"attn_q_a",H,1280);
        L.qNorm=list(b+"attn_q_a_norm.weight",1280);
        L.attnQb=matrix(b+"attn_q_b",1280,32768);
        L.outA=matrix(b+"attn_output_a",4096,1024,8);
        L.outB=matrix(b+"attn_output_b",8192,H);
        L.sinks=list(b+"attn_sinks.weight",64);
        L.ffNorm=list(b+"ffn_norm.weight",H);
        L.router=matrix(b+"ffn_gate_inp",H,MANY);
        L.bias=list(b+"exp_probs_b.bias",MANY);
        L.gateShared=matrix(b+"ffn_gate_shexp",H,FF);
        L.upShared=matrix(b+"ffn_up_shexp",H,FF);
        L.downShared=matrix(b+"ffn_down_shexp",FF,H);
        int k=0;
        for(const char* part : {"fn","scale","base"}){
            const uint64_t size[]={4ULL*H*24,3,24};
            L.mixAttn[k]=list(b+"hc_attn_"+part+".weight",size[k]);
            L.mixFf[k]=list(b+"hc_ffn_"+part+".weight",size[k]);
            k++;
        }
        if(findTensor(file,b+"attn_compressor_kv.weight")){
            source=i;
            L.squeeze=matrix(b+"attn_compressor_kv",H,512);
            if(L.ratio==2) L.note=matrix(b+"attn_compressor_gate",H,512);
            L.squeezeNorm=list(b+"attn_compressor_norm.weight",512);
            L.markIn=matrix(b+"indexer.attn_k",512,128);
            L.markNorm=list(b+"indexer.k_norm.weight",128);
            const uint64_t rows=contextLimit/std::max(1,L.ratio)+1;
            L.cells=grab(rows*1024);
            L.marks=grab(rows*256);
        }
        if(L.ratio){
            L.source=source;
            if(source<0 || run.blocks[source].ratio!=L.ratio) wrong=b+"attn_compressor_kv.weight";
        }
        if(findTensor(file,b+"indexer.attn_q_b.weight")){
            L.markAsk=matrix(b+"indexer.attn_q_b",1280,4096);
            L.lift=matrix(b+"indexer.proj",H,32);
        }
        if(std::find(recalls.begin(),recalls.end(),i)!=recalls.end()){
            L.recall=matrix(b+"engram_kv",6144,5*H);
            L.recallGate=list(b+"engram_gate.weight",4*H);
        }
        L.gateHome=tensor(b+"ffn_gate_exps.weight",H,FF,MANY);
        L.upHome=tensor(b+"ffn_up_exps.weight",H,FF,MANY);
        L.downHome=tensor(b+"ffn_down_exps.weight",FF,H,MANY);
        if(!wrong.empty()) break;
        L.upType=L.upHome->type;
        L.downType=L.downHome->type;
        if(L.gateHome->type!=L.upHome->type || !kernelFunction(module,("deepRise"+std::to_string(L.upType)).c_str())) wrong=b+"ffn_gate_exps.weight";
        // la puerta y el valor van juntos, luego la bajada
        L.upBytes=(L.gateHome->bytes+L.upHome->bytes)/MANY;
        L.downBytes=L.downHome->bytes/MANY;
        each+=L.upBytes+L.downBytes;
        if(!kernelFunction(module,("deepGroups"+std::to_string(L.outA.type)).c_str())) wrong=b+"attn_output_a.weight";
    }
    if(wrong.empty()){
        run.head=matrix("output",H,129280);
        run.headNorm=list("output_norm.weight",H);
    }
    const TensorInfo* emb=findTensor(file,"token_embd.weight");
    if(wrong.empty() && (!emb || !knownType(emb->type) || emb->dims[0]!=(uint64_t)H)) wrong="token_embd.weight";
    if(!wrong.empty()){
        problem="Invalid DeepSeek tensor "+wrong+(problem.empty()?"":", "+problem);
        return false;
    }

    // las palabras recientes de las 40 capas y lo que falta por resumir van seguidos, asi se guardan de una vez
    const uint64_t RING=DeepRun::RING;
    int squeezers=0;
    for(auto& L : run.blocks) squeezers+=L.cells && L.ratio==2;
    run.ringBytes=40*RING*1024+squeezers*RING*4096;
    if(!(run.ring=grab(run.ringBytes))) return false;
    uint64_t rest=run.ring+40*RING*1024;
    for(auto& L : run.blocks) if(L.cells && L.ratio==2){L.past=rest;rest+=RING*4096;}

    // angulos de la posicion: los normales y los estirados para textos largos
    for(int kind=0;kind<2;kind++){
        float turns[32];
        const double base=kind?160000:10000,start=65536,pi=3.14159265358979323846;
        auto edge=[&](double turn){return 64*std::log(start/(turn*2*pi))/(2*std::log(base));};
        const double low=std::max(0.,std::floor(edge(32))),high=std::min(63.,std::ceil(edge(1)));
        for(int i=0;i<32;i++){
            double plain=std::pow(base,-2.*i/64),keep=1-std::clamp((i-low)/std::max(.001,high-low),0.,1.);
            turns[i]=(float)(kind?plain*(keep+(1-keep)/16):plain);
        }
        run.freq[kind]=grab(128);
        if(!run.freq[kind] || cu.copyUp(run.freq[kind],turns,128)) return false;
    }

    const uint64_t N=NemoRun::SMALL,rows=contextLimit+1,U=N*DeepRun::USED;
    auto room=[&](std::initializer_list<std::pair<uint64_t*,uint64_t>> all){
        for(auto& a : all) if(!(*a.first=grab(a.second*4))) return false;
        return true;
    };
    if(!room({{&run.words,N*H},{&run.lanes,N*4*H},{&run.coefA,N*24},{&run.coefF,N*24},{&run.x,N*H},{&run.y,N*H},{&run.told,N*5*H},{&run.qr,N*1280},{&run.q,N*32768},
              {&run.raw,N*512},{&run.rawNote,N*512},{&run.plain,N*512},{&run.marks,N*128},{&run.ask,N*4096},{&run.lift,N*32},{&run.notes,N*rows},{&run.list,N*512},
              {&run.tops,N*(rows/8+1)},{&run.cand,N*2048},{&run.open,N*(rows/8+4)/4},{&run.answer,N*32768},{&run.low,N*8192},{&run.wide1,N*FF},{&run.wide2,N*FF},
              {&run.scores,N*MANY},{&run.shares,U},{&run.parts,U*H},{&run.middle,U*FF},{&run.jobs,U*6},
              {&run.packed,N*8192},{&run.scales,N*1024},{&run.sums,N*1024},{&run.logits,(uint64_t)std::max(1,verifyLimit)*129280}})) return false;
    run.idsHost=(int*)pin(40*U*4);
    run.jobsHost=pin(40*U*24);
    run.wordsHost=(float*)pin(N*H*4);
    run.bookHost=(float*)pin(2*N*6144*4);
    pool.start(std::max(0,std::min(threads,std::clamp((int)std::thread::hardware_concurrency()*2/3,8,16))-1));
    if(!run.idsHost || !run.jobsHost || !run.wordsHost || !run.bookHost || queue.hostDevice(&run.idsSeen,run.idsHost,0) || queue.streamCreate(&stream,0) || queue.streamCreate(&copyStream,0) || queue.eventCreate(&moved[0],0)){
        problem="DeepSeek could not prepare the card";
        return false;
    }

    // el resto de la tarjeta es para los expertos, el mismo numero de puestos en cada capa
    cu.info(&freeNow,&total);
    uint64_t allowed=0,mine=0,spare=700ULL<<20;
    if(vramBudget.read(allowed,mine) && allowed) freeNow=(size_t)std::min<uint64_t>(freeNow,allowed>mine?allowed-mine:0);
    run.slotCount=(int)std::min<uint64_t>(MANY,freeNow>spare?(freeNow-spare)/each:0);
    if(run.slotCount<8){
        problem="Insufficient GPU memory for the DeepSeek experts: "+std::to_string(freeNow>>20)+" MB are free and "+std::to_string((spare+8*each)>>20)+" MB are needed. Close programs that use the card or choose a smaller context";
        return false;
    }
    MEMORYSTATUSEX memory={};
    memory.dwLength=sizeof(memory);
    GlobalMemoryStatusEx(&memory);
    uint64_t ramRoom=memory.ullAvailPhys>(6ULL<<30)?memory.ullAvailPhys-(6ULL<<30):0;
    if(hostBudget) ramRoom=std::min<uint64_t>(ramRoom,hostBudget>(3ULL<<30)?hostBudget-(3ULL<<30):0);
    if(const char* gb=std::getenv("SNEO_TEST_RAM_GB")) ramRoom=std::min<uint64_t>(ramRoom,(uint64_t)(std::atof(gb)*1073741824));
    const int keep=(int)std::min<uint64_t>(MANY,ramRoom/each);
    if(keep<48){
        problem="DeepSeek needs more free memory: "+std::to_string(ramRoom>>30)+" GB can be used and at least "+std::to_string((48*each>>30)+1)+" GB are needed. Close other programs";
        return false;
    }

    // la tarjeta y la ram empiezan con los expertos mas pedidos otras veces
    if(!heatSave.empty()){
        run.heatFile=std::filesystem::path(heatSave).replace_extension(".deepheat").string();
        std::error_code e;
        std::filesystem::create_directories(std::filesystem::path(run.heatFile).parent_path(),e);
        std::vector<uint32_t> saved(NemoRun::EXPERTS);
        std::ifstream in(run.heatFile,std::ios::binary);
        if(in.read((char*)saved.data(),NemoRun::EXPERTS*4)){
            uint32_t top=*std::max_element(saved.begin(),saved.end());
            for(size_t i=0;i<saved.size();i++) run.heat[i]=top>65536?(uint32_t)((uint64_t)saved[i]*65536/top):saved[i];
        }
        run.keeper=std::thread([&run]{run.keepHeat();});
    }
    uint64_t shared=0,sharedUsed=0,pinRoom=~0ULL,held=0;
    if(vramBudget.readShared(shared,sharedUsed) && shared) pinRoom=shared>sharedUsed+(3ULL<<29)?shared-sharedUsed-(3ULL<<29):0;
    std::vector<std::pair<int,int>> wanted;
    for(int i=0;i<40;i++){
        DeepRun::Block& L=run.blocks[i];
        const uint64_t one=L.upBytes+L.downBytes;
        if(!(L.slots=grab(one*run.slotCount))) return false;
        std::fill(L.slotOf,L.slotOf+512,-1);
        L.owner.assign(run.slotCount,-1);
        L.used.assign(run.slotCount,0);
        std::vector<int> order(MANY);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return run.heat[i*512+a]>run.heat[i*512+b];});
        if(held+one*keep<=pinRoom) L.ram=pin(one*keep);
        if(!L.ram){
            run.loose.emplace_back(new(std::nothrow) char[one*keep]);
            L.ram=run.loose.back().get();
        }
        if(!L.ram){
            problem="Insufficient memory for the DeepSeek experts";
            return false;
        }
        held+=one*keep;
        L.lives.assign(order.begin(),order.begin()+keep);
        double sum=1;
        for(int e=0;e<MANY;e++) sum+=run.heat[i*512+e];
        for(int e=0;e<MANY;e++) L.score[e]=float(run.heat[i*512+e]/sum*6*NemoRun::LIFE);
        for(int h=0;h<keep;h++){
            L.homeOf[L.lives[h]]=h;
            wanted.push_back({i,h});
        }
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> readers;
    for(int n=0;n<6;n++) readers.emplace_back([&]{
        for(size_t at;(at=next++)<wanted.size() && !stopLoading;){
            DeepRun::Block& L=run.blocks[wanted[at].first];
            int e=L.lives[wanted[at].second];
            deepFetch(maps,L,e,L.find(e));
        }
    });
    for(auto& r : readers) r.join();
    if(stopLoading) return false;
    for(auto& L : run.blocks) for(int s=0;s<std::min(run.slotCount,keep);s++){
        const uint64_t one=L.upBytes+L.downBytes;
        if(cu.copyUp(L.slots+s*one,L.find(L.lives[s]),one)) break;
        L.slotOf[L.lives[s]]=s;
        L.owner[s]=L.lives[s];
    }
    warmPinnedBytes=held;
    std::cout<<"deep: "<<run.slotCount<<" of 384 experts per layer on the card, "<<(held>>20)<<" MB of experts in ram";
    if(keep<MANY) std::cout<<", "<<MANY-keep<<" per layer stay on the disk";
    std::cout<<std::endl;
    ready=true;
    return true;
}

inline void GpuModel::deepClose(){
    if(!deepRun) return;
    MappedFile& m=deepRun->bookMap;
    if(m.base) UnmapViewOfFile(m.base);
    if(m.mapping) CloseHandle(m.mapping);
    if(m.file!=INVALID_HANDLE_VALUE) CloseHandle(m.file);
    deepRun.reset();
}

inline bool GpuModel::deepKeep(int slot,bool keep){
    if(!ready || !deepRun || !useCuda() || slot<0 || slot>=4) return false;
    void*& room=hostSnapshots[slot];
    if(!room && (!keep || cudaLink().hostAlloc(&room,(size_t)deepRun->ringBytes,0))) return false;
    CudaQueue& queue=cudaQueue();
    bool ok=waitStream()==0 && (keep?queue.copyDown(room,deepRun->ring,(size_t)deepRun->ringBytes,stream):queue.copyUp(deepRun->ring,room,(size_t)deepRun->ringBytes,stream))==0;
    ok=ok && waitStream()==0;
    if(keep) savedTokens[slot]=tokens.size();
    else tokens.resize(std::min(tokens.size(),savedTokens[slot]));
    return ok;
}

inline void GpuModel::deepParts(const Shelf& s,const ShelfEach& each){
    each(deepRun->ring,deepRun->ringBytes,nullptr);
    for(auto& L : deepRun->blocks) if(L.cells){
        uint64_t rows=s.tokens.size()/L.ratio+1;
        each(L.cells,rows*1024,nullptr);
        each(L.marks,rows*256,nullptr);
    }
    for(int slot : {0,2}) if(s.marks[slot]) each(0,deepRun->ringBytes,hostSnapshots[slot]);
}

inline std::vector<float> GpuModel::forwardDeep(const std::vector<int>& ids,const std::vector<int>& positions){
    cutKept[0]=cutKept[1]=false;
    if(!ready || ids.empty() || ids.size()!=positions.size() || !useCuda()) return {};
    for(size_t i=0;i<ids.size();i++) if(ids[i]<0 || ids[i]>=129280 || positions[i]!=(int)(tokens.size()+i) || positions[i]>=contextLimit){
        problem="DeepSeek requires consecutive positions within "+std::to_string(contextLimit)+" tokens";
        return {};
    }
    DeepRun& run=*deepRun;
    CudaQueue& queue=cudaQueue();
    const int H=DeepRun::WIDE,FF=DeepRun::FF,MANY=DeepRun::MANY,USED=DeepRun::USED;
    const TensorInfo* emb=findTensor(file,"token_embd.weight");
    std::string broken;
    std::vector<float> result;
    int n=0;
    auto go=[&](const std::string& name,int gridX,int gridY,int blockX,int blockY,auto... values){
        void* args[]={(void*)&values...};
        void* fn=kernelFunction(module,name.c_str());
        if((!fn || cudaLink().launch(fn,gridX,gridY,1,blockX,blockY,1,0,stream,args,nullptr)) && broken.empty()) broken=name;
    };
    auto pack=[&](uint64_t from,int width){go("quantizeInput",(width*n+255)/256,1,32,8,from,width*n,run.packed,run.scales,run.sums);};
    auto mul=[&](const NemoRun::Matrix& m,uint64_t from,uint64_t to){
        go((n==1?"nemoMul":"nemoMany")+std::to_string(m.type),(m.rows+7)/8,n>1?(n+7)/8:1,32,8,m.at,m.stride,from,run.packed,run.scales,run.sums,to,m.rows,m.cols,0,n,tables);
    };
    for(size_t from=0;from<ids.size() && broken.empty();from+=n){
        n=(int)std::min<size_t>(NemoRun::SMALL,ids.size()-from);
        for(int cut : cutRows) if(cut>(int)from && cut<(int)from+n) n=cut-(int)from;
        if(stopGenerating) {broken="generation cancelled";break;}
        const int at=(int)tokens.size();
        queue.streamSync(stream);
        tokens.insert(tokens.end(),ids.begin()+from,ids.begin()+from+n);
        for(int r=0;r<n;r++) dequantRow(emb->type,maps[emb->file].base+emb->offset+ids[from+r]*(emb->bytes/129280),run.wordsHost+r*H,H);
        // las filas de la tabla se le piden todas juntas al disco
        std::vector<int64_t> lines(2*n*DeepRun::COLS);
        std::vector<WIN32_MEMORY_RANGE_ENTRY> pages;
        for(int w=0;w<2;w++) for(int r=0;r<n;r++) run.lines(w,&tokens[at+r],at+r+1,&lines[(w*n+r)*DeepRun::COLS]);
        const uint8_t* book=run.bookMap.base+run.bookRows->offset;
        for(int64_t line : lines) pages.push_back({(PVOID)(book+line*110),110});
        PrefetchVirtualMemory(GetCurrentProcess(),pages.size(),pages.data(),0);
        pool.run((int)lines.size(),[&](int k){dequantRow(11,book+lines[k]*110,run.bookHost+(size_t)k*256,256);});
        queue.copyUp(run.words,run.wordsHost,(size_t)n*H*4,stream);
        go("deepEnter",H/256,n,256,1,run.words,run.lanes,run.coefF);
        const bool last=from+n==ids.size(),speak=everyRow || last;
        std::fill(run.idsHost,run.idsHost+40*n*USED,-1);
        for(int i=0,recalled=0,searched=-1;i<40 && broken.empty();i++){
            DeepRun::Block& L=run.blocks[i];
            if(L.recallGate){
                queue.copyUp(run.answer,run.bookHost+(size_t)recalled++*n*6144,(size_t)n*6144*4,stream);
                pack(run.answer,6144);
                mul(L.recall,run.answer,run.told);
                go("deepRecall",4,n,256,1,run.told,L.recallGate,run.lanes);
            }
            const uint64_t ring=run.ring+(uint64_t)i*DeepRun::RING*1024,freq=run.freq[L.ratio>0],none=0;
            go("deepMix",n,1,256,1,run.lanes,L.mixAttn[0],L.mixAttn[1],L.mixAttn[2],run.coefA);
            go("deepJoin",n,1,256,1,run.lanes,run.coefF,L.norm,run.x,run.packed,run.scales,run.sums);
            mul(L.attnKv,run.x,run.raw);
            go("deepKeep",n,1,256,1,run.raw,L.kvNorm,freq,at,ring);
            if(L.cells){
                mul(L.squeeze,run.x,run.raw);
                if(L.ratio==2) mul(L.note,run.x,run.rawNote);
                go("deepSqueeze",n,1,256,1,run.raw,run.rawNote,L.past,at,L.ratio,L.squeezeNorm,freq,run.plain,L.cells);
            }
            if(L.markAsk.at) mul(L.lift,run.x,run.lift);
            mul(L.attnQa,run.x,run.qr);
            if(L.cells){
                pack(run.plain,512);
                mul(L.markIn,run.plain,run.marks);
                go("deepMark",n,1,128,1,run.marks,L.markNorm,freq,at,L.ratio,L.marks);
            }
            go("deepNorm",n,1,256,1,run.qr,L.qNorm,1280,run.qr,run.packed,run.scales,run.sums);
            mul(L.attnQb,run.qr,run.q);
            if(L.markAsk.at){
                mul(L.markAsk,run.qr,run.ask);
                go("deepSpin",n*4,1,32,8,run.ask,128,n*32,32,at,freq);
                const int rows=(at+n)/L.ratio,groups=(rows+7)/8;
                const bool narrow=searched>=0 && run.blocks[searched].source==20 && groups>2048;
                if(rows){
                    go("deepScan",(rows+255)/256,n,256,1,run.ask,run.lift,run.blocks[L.source].marks,at,L.ratio,narrow?run.open:none,groups,run.notes,rows);
                    go("deepPick",n,1,1024,1,run.notes,at,L.ratio,rows,run.list);
                    if(i==20 && groups>2048){
                        go("deepPeak",(groups+255)/256,n,256,1,run.notes,at,rows,run.tops,groups);
                        go("deepOpen",n,1,1024,1,run.tops,at,groups,run.cand,run.open);
                    }
                }
                searched=i;
            }
            go("deepSpin",n*8,1,32,8,run.q,512,n*64,64,at,freq);
            go("deepLook",8,n,256,1,run.q,ring,L.source<0?none:run.blocks[L.source].cells,run.list,L.sinks,at,L.ratio,freq,run.answer,run.packed,run.scales,run.sums);
            go("deepGroups"+std::to_string(L.outA.type),1024,n,32,8,L.outA.at,L.outA.stride,run.answer,run.packed,run.scales,run.sums,run.low,tables);
            pack(run.low,8192);
            mul(L.outB,run.low,run.y);
            go("deepSpread",H/256,n,256,1,run.lanes,run.y,run.coefA);

            go("deepMix",n,1,256,1,run.lanes,L.mixFf[0],L.mixFf[1],L.mixFf[2],run.coefF);
            go("deepJoin",n,1,256,1,run.lanes,run.coefA,L.ffNorm,run.x,run.packed,run.scales,run.sums);
            mul(L.router,run.x,run.scores);
            go("deepRoute",n,1,384,1,run.scores,L.bias,run.idsSeen+(uint64_t)i*n*USED*4,run.shares);
            mul(L.gateShared,run.x,run.wide1);
            mul(L.upShared,run.x,run.wide2);
            go("deepBend",n*FF/256,1,256,1,run.wide1,run.wide2,run.wide1,run.packed,run.scales,run.sums);
            mul(L.downShared,run.wide1,run.y);

            if(queue.streamSync(stream)) broken="the card stopped";
            const int* wanted=run.idsHost+i*n*USED;
            for(int k=0;k<n*USED;k++) if(wanted[k]<0 || wanted[k]>=MANY) broken="routing";
            if(!broken.empty()) break;
            L.age(n);
            for(int k=0;k<n*USED;k++){
                L.score[wanted[k]]++;
                run.count(i,wanted[k],1);
            }
            struct Job{uint64_t up,down;int row,at;};
            Job* jobs=(Job*)run.jobsHost+i*n*USED;
            const uint64_t one=L.upBytes+L.downBytes;
            // si no caben todos los que piden estas palabras se hace en varias tandas
            for(int done=0;done<n*USED && broken.empty();){
                run.clock++;
                if(done) queue.streamSync(stream);
                const int first=done;
                for(;done<n*USED;done++){
                    int e=wanted[done],slot=L.slotOf[e];
                    if(slot<0){
                        if((slot=L.weakest(run.clock))<0) break;
                        if(L.owner[slot]>=0) L.slotOf[L.owner[slot]]=-1;
                        L.owner[slot]=e;
                        L.slotOf[e]=slot;
                        std::vector<char> made;
                        const char* home=L.find(e);
                        if(!home){
                            made.resize(one);
                            deepFetch(maps,L,e,made.data());
                            home=made.data();
                        }
                        cudaLink().copyUp(L.slots+slot*one,home,one);
                        run.misses++;
                    }else run.hits++;
                    L.used[slot]=run.clock;
                    jobs[done]={L.slots+slot*one,L.slots+slot*one+L.upBytes,done/USED,done};
                }
                const int count=done-first;
                queue.copyUp(run.jobs,jobs+first,count*sizeof(Job),stream);
                pack(run.x,H);
                go("deepRise"+std::to_string(L.upType),FF/8,count,32,8,run.jobs,L.upBytes/(2*FF),run.x,run.packed,run.scales,run.sums,run.middle,tables);
                go("quantizeInput",count*FF/256,1,32,8,run.middle,count*FF,run.packed,run.scales,run.sums);
                go("nemoExpert"+std::to_string(L.downType),H/8,count,32,8,run.jobs,1,L.downBytes/H,run.middle,run.packed,run.scales,run.sums,run.parts,H,FF,tables);
            }
            go("deepGather",H/256,n,256,1,run.parts,run.shares,run.y);
            go("deepSpread",H/256,n,256,1,run.lanes,run.y,run.coefF);
        }
        if(broken.empty() && speak){
            const int skip=everyRow?0:n-1,many=n-skip,all=n;
            go("deepJoin",n,1,256,1,run.lanes,run.coefF,run.headNorm,run.x,run.packed,run.scales,run.sums);
            const uint64_t x=run.x+(uint64_t)skip*H*4;
            n=many;
            if(skip) pack(x,H);
            mul(run.head,x,run.logits);
            n=all;
            size_t old=result.size(),size=(size_t)many*129280;
            result.resize(old+size);
            if(queue.streamSync(stream) || cudaLink().copyDown(result.data()+old,run.logits,size*4)) broken="the card stopped";
        }
        for(int k=0;k<2;k++) if(broken.empty() && cutRows[k]==(int)from+n && deepKeep(cutSlots[k],true)) cutKept[k]=true;
    }
    if(!broken.empty()){
        reset();
        problem="DeepSeek failed: "+broken;
        return {};
    }
    return result;
}
