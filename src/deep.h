#pragma once
#include "nemo.h"
#include "deephost.h"

// deepseek 4.1: 40 capas con cuatro canales. Cada palabra mira las 128 anteriores y las 512 mejores de una memoria resumida
// los expertos se reparten entre la tarjeta, la ram y el disco igual que en nemo
const char* deepSource = R"(
NEMO_TYPE(19) NEMO_TYPE(29) NEMO_TYPE(41)
#define WIDE 5120
#define RING 640
#define TINY 1e-20f

// un rato corto de trabajo entre pedidos: si ve la segunda tarjeta parada, el driver le baja el reloj
extern "C" __global__ void deepAwake(int ticks){
    const u32 from=(u32)clock();
    while((u32)clock()-from<(u32)ticks);
}

// cuanto lee cada canal, cuanto recibe y como se mezclan entre ellos: 4 + 4 + 16 numeros por palabra
extern "C" __global__ void deepWeigh(const float* h,const float* fn,float* out){
    __shared__ float part[8][25];
    int t=threadIdx.x,lane=t&31,from=blockIdx.x*1024+t;
    h+=(u64)blockIdx.y*4*WIDE+from;
    float sum[25];
    #pragma unroll
    for(int m=0;m<25;m++) sum[m]=0;
    #pragma unroll
    for(int i=0;i<1024;i+=256){
        float v=h[i];
        sum[24]+=v*v;
        #pragma unroll
        for(int m=0;m<24;m++) sum[m]+=v*fn[m*4*WIDE+from+i];
    }
    #pragma unroll
    for(int m=0;m<25;m++){
        for(int n=16;n;n>>=1) sum[m]+=__shfl_down_sync(0xffffffff,sum[m],n);
        if(!lane) part[t/32][m]=sum[m];
    }
    __syncthreads();
    if(t>=25) return;
    float all=0;
    for(int w=0;w<8;w++) all+=part[w][t];
    out[(blockIdx.y*20+blockIdx.x)*32+t]=all;
}

extern "C" __global__ void deepMix(const float* sums,const float* scale,const float* base,float* coef){
    int lane=threadIdx.x,e=lane&15;
    sums+=blockIdx.x*640;
    coef+=blockIdx.x*24;
    float mix=0,v=0,power=0;
    for(int k=0;k<20;k++){
        mix+=sums[k*32+(lane&7)];
        v+=sums[k*32+8+e];
        power+=sums[k*32+24];
    }
    float r=1/sqrtf(power/(4*WIDE)+TINY);
    mix*=r;
    v*=r;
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

// las filas de la tabla llegan como estan en el disco: 256 numeros de 3 bits en 110 bytes
extern "C" __global__ void deepBook(const u8* rows,float* out,GridTables t){
    int g=threadIdx.y,w[8];
    float d[3];
    unpackGroup(11,rows+(u64)blockIdx.x*110,g,w,d[0],d[1],d[2],t);
    int i=threadIdx.x;
    out[(u64)blockIdx.x*256+g*32+i]=(i8)(w[i/4]>>(8*(i%4)))*d[i/16];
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
extern "C" __global__ void deepSpin(float* x,int width,int rows,int per,const int* place,const float* freq){
    int row=blockIdx.x*8+threadIdx.y,p=threadIdx.x;
    if(row>=rows) return;
    float* v=x+(u64)row*width+width-64+2*p;
    float a=v[0],b=v[1],angle=(*place+row/per)*freq[p];
    v[0]=deepTurn(a,b,false,angle);
    v[1]=deepTurn(b,a,true,angle);
}

// la palabra para las que vienen: 512 numeros en un anillo
extern "C" __global__ void deepKeep(const float* raw,const float* gain,const float* freq,const int* place,u16* ring){
    __shared__ float share[8],y[512];
    int r=blockIdx.x,t=threadIdx.x,p=*place+r;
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
extern "C" __global__ void deepSqueeze(const float* raw,const float* notes,float* past,const int* place,int ratio,const float* gain,const float* freq,float* plain,u16* cells){
    __shared__ float share[8],y[512];
    int r=blockIdx.x,t=threadIdx.x,p=*place+r;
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
extern "C" __global__ void deepMark(const float* raw,const float* gain,const float* freq,const int* place,int ratio,u16* marks){
    __shared__ float y[128];
    int r=blockIdx.x,t=threadIdx.x,p=*place+r;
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
extern "C" __global__ void deepScan(const float* ask,const float* lift,const u16* marks,const int* place,int ratio,const u8* open,int blocks,float* scores,int room){
    int c=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
    if(c>=(*place+r+1)/ratio) return;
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

extern "C" __global__ void deepPick(const float* scores,const int* place,int ratio,int room,int* list){
    int r=blockIdx.x;
    nemoBest(scores+(u64)r*room,(*place+r+1)/ratio,512,list+r*512);
}

// en textos muy largos la capa 20 elige 2048 grupos de ocho resumenes y las siguientes solo buscan ahi
extern "C" __global__ void deepPeak(const float* scores,const int* place,int room,float* tops,int blocks){
    int b=blockIdx.x*256+threadIdx.x,r=blockIdx.y,count=*place+r+1;
    if(b*8>=count) return;
    float top=-1e30f;
    for(int c=b*8;c<min(count,b*8+8);c++) top=fmaxf(top,scores[(u64)r*room+c]);
    tops[(u64)r*blocks+b]=b==(count-1)/8?1e30f:top;
}

extern "C" __global__ void deepOpen(const float* tops,const int* place,int blocks,int* list,u8* open){
    int r=blockIdx.x,count=(*place+r+8)/8;
    list+=r*2048;
    open+=(u64)r*blocks;
    nemoBest(tops+(u64)r*blocks,count,2048,list);
    for(int b=threadIdx.x;b<blocks;b+=1024) open[b]=0;
    __syncthreads();
    for(int k=threadIdx.x;k<min(count,2048);k+=1024) open[list[k]]=1;
}

// cada grupo de 32 hilos hace una cabeza: mira la ventana y los resumenes elegidos, y suma segun se va leyendo
// con pocas palabras sobran nucleos: cada cabeza reparte sus filas en 16 partes y luego se juntan
extern "C" __global__ void deepGlance(const float* ask,const u16* ring,const u16* cells,const int* list,const float* sinks,const int* place,int ratio,float* out){
    int r=blockIdx.y,h=(blockIdx.x&7)*8+threadIdx.x/32,part=blockIdx.x/8,lane=threadIdx.x&31,p=*place+r;
    // en el borrador todas miran las 128 de antes y las cinco del grupo
    if(ratio<0) p=*place+4;
    int near=ratio<0?min(*place,128)+5:min(p+1,128),far=ratio>0?min((p+1)/ratio,512):0;
    ask+=((u64)r*64+h)*512;
    out+=(((u64)r*64+h)*16+part)*514;
    float q[16],v[16],k[16],top=part?-1e30f:sinks[h],all=part?0:1;
    #pragma unroll
    for(int j=0;j<16;j++){q[j]=ask[j*32+lane];v[j]=0;}
    for(int n=part;n<near+far;n+=16){
        const u16* row=(n<near?ring+(u64)((p-n)%RING)*512:cells+(u64)list[r*512+n-near]*512)+lane;
        float dot=0;
        #pragma unroll
        for(int j=0;j<16;j++){k[j]=half(row[j*32]);dot+=q[j]*k[j];}
        for(int w=16;w;w>>=1) dot+=__shfl_xor_sync(0xffffffff,dot,w);
        dot/=sqrtf(512.f);
        float less=dot>top?expf(top-dot):1;
        top=fmaxf(top,dot);
        float w=expf(dot-top);
        all=all*less+w;
        #pragma unroll
        for(int j=0;j<16;j++) v[j]=v[j]*less+w*k[j];
    }
    #pragma unroll
    for(int j=0;j<16;j++) out[j*32+lane]=v[j];
    if(!lane){out[512]=top;out[513]=all;}
}

extern "C" __global__ void deepAgree(const float* parts,const int* place,const float* freq,float* out,i8* packed,float* scales,int* sums){
    int r=blockIdx.y,h=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x&31;
    u64 at=((u64)r*64+h)*512;
    parts+=((u64)r*64+h)*16*514;
    float top=-1e30f,all=0,v[16];
    #pragma unroll
    for(int j=0;j<16;j++) v[j]=0;
    for(int k=0;k<16;k++) top=fmaxf(top,parts[k*514+512]);
    for(int k=0;k<16;k++){
        float w=expf(parts[k*514+512]-top);
        all+=w*parts[k*514+513];
        #pragma unroll
        for(int j=0;j<16;j++) v[j]+=w*parts[k*514+j*32+lane];
    }
    #pragma unroll
    for(int j=0;j<16;j++){
        float y=v[j]/all;
        if(j>13) y=deepTurn(y,__shfl_xor_sync(0xffffffff,y,1),lane&1,-(*place+r)*freq[(j-14)*16+lane/2]);
        out[at+j*32+lane]=y;
        nemoTight(y,at+j*32,packed,scales,sums);
    }
}

extern "C" __global__ void deepLook(const float* ask,const u16* ring,const u16* cells,const int* list,const float* sinks,const int* place,int ratio,const float* freq,float* out,i8* packed,float* scales,int* sums){
    int r=blockIdx.y,h=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x&31,p=*place+r;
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
    if(!job.up) return;   // este lo calcula la cpu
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
extern "C" __global__ void deepRoute(const float* scores,const float* bias,int* ids,float* shares,const float* x,float* told){
    __shared__ float rank[12];
    __shared__ int who[12];
    int t=threadIdx.x,r=blockIdx.x;
    float s=scores[r*384+t],score=sqrtf(s>20?s:log1pf(expf(s))),key=score+bias[t];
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
    // la cpu recibe la entrada antes que los nombres, asi al ver los nombres ya puede trabajar
    if(told){
        for(int i=t;i<WIDE;i+=384) told[r*WIDE+i]=x[r*WIDE+i];
        __threadfence_system();
        __syncthreads();
    }
    if(!t) for(int k=0;k<6;k++){
        shares[r*6+k]=got[k]/(sum+TINY)*1.5f;
        ids[r*6+k]=wanted[k];
    }
}

// un solo hilo pregunta si la cpu ya termino: si preguntan todos llenan la ram y la frenan
extern "C" __global__ void deepAwait(const volatile int* ready){
    while(!*ready);
}

extern "C" __global__ void deepGather(const float* parts,const float* shares,float* y,const NemoJob* jobs,const volatile float* hands,const volatile int* ready){
    u64 r=blockIdx.y;
    int j=blockIdx.x*256+threadIdx.x;
    float v=0;
    // lo que hizo la cpu se lee de la ram cuando avisa que esta
    __threadfence_system();
    for(int k=0;k<6;k++) v+=shares[r*6+k]*(ready && !jobs[r*6+k].up?hands[(r*6+k)*WIDE+j]:parts[(r*6+k)*WIDE+j]);
    y[r*WIDE+j]+=v;
}
)";

// lectura de textos largos: cada experto trabaja una vez para todas las palabras que lo pidieron
const char* deepWideSource = R"(
NEMO_WIDE(19) NEMO_WIDE(29) NEMO_WIDE(41)

// pasa a media precision y cambia el orden entre palabra y grupo de cabezas
// las 64 cabezas miran las mismas filas: los productos se hacen juntos, 128 filas por 64 cabezas en cada bloque
__device__ __forceinline__ void deepCross(const u8* room,float (&sum)[2][4][4]){
    int warp=threadIdx.x/32,gid=(threadIdx.x&31)/4,tig=threadIdx.x&3;
    const u8 *left=room+warp/2*4096,*right=room+(128+warp%2*32)*128;
    u32 part[2][4][2];
    #pragma unroll
    for(int i=0;i<16;i++) part[i/8][i/2%4][i%2]=0;
    #pragma unroll
    for(int step=0;step<4;step++){
        int x=nemoSpot(gid,2*step)+4*tig,y=nemoSpot(gid,2*step+1)+4*tig;
        #pragma unroll
        for(int k=0;k<8;k++){
            const u8 *a=left+k/4*2048,*b=right+k%4*1024;
            u32 a0=*(const u32*)(a+x),a1=*(const u32*)(a+x+1024),a2=*(const u32*)(a+y),a3=*(const u32*)(a+y+1024),b0=*(const u32*)(b+x),b1=*(const u32*)(b+y);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};":"+r"(part[k/4][k%4][0]),"+r"(part[k/4][k%4][1]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
    }
    #pragma unroll
    for(int i=0;i<32;i++) sum[i/16][i/4%4][i%4]+=half((u16)(part[i/16][i/4%4][i%4/2]>>(16*(i%2))));
}

// la fila que le toca a cada puesto: primero las 128 ultimas palabras, luego los resumenes elegidos
__device__ __forceinline__ const u16* deepRow(const u16* ring,const u16* cells,const int* list,int p,int ratio,int n){
    int near=min(p+1,128),far=ratio?min((p+1)/ratio,512):0;
    if(n>=near+far) return nullptr;
    return n<near?ring+(u64)((p-n)%RING)*512:cells+(u64)list[n-near]*512;
}

extern "C" __global__ void deepStare(const u16* ask,const u16* ring,const u16* cells,const int* list,const int* place,int ratio,float* out){
    __shared__ __align__(16) u8 room[192*128];
    int r=blockIdx.y,tid=threadIdx.x,own=tid/2,base=blockIdx.x*128,p=*place+r;
    list+=r*512;
    const uint4 *row=(const uint4*)deepRow(ring,cells,list,p,ratio,base+own),*head=(const uint4*)(ask+((u64)r*64+own)*512);
    float sum[2][4][4]={};
    for(int k=0;k<8;k++){
        #pragma unroll
        for(int c=0;c<4;c++){
            int cell=4*(tid&1)+c;
            *(uint4*)(room+nemoSpot(own,cell))=row?row[8*k+cell]:make_uint4(0,0,0,0);
            if(own<64) *(uint4*)(room+nemoSpot(128+own,cell))=head[8*k+cell];
        }
        __syncthreads();
        deepCross(room,sum);
        __syncthreads();
    }
    int near=min(p+1,128),many=near+(ratio?min((p+1)/ratio,512):0);
    #pragma unroll
    for(int i=0;i<32;i++){
        int n=base+tid/64*32+i/16*16+i%4/2*8+(tid&31)/4,h=tid/32%2*32+i/4%4*8+2*(tid&3)+i%2;
        out[((u64)r*64+h)*640+n]=n<many?sum[i/16][i/4%4][i%4]/sqrtf(512.f):-1e30f;
    }
}

extern "C" __global__ void deepShare(const float* notes,const float* sinks,int rows,u16* out){
    int h=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x&31;
    u64 at=((u64)blockIdx.y*64+h)*640;
    float top=sinks[h],all=0;
    for(int n=lane;n<rows;n+=32) top=fmaxf(top,notes[at+n]);
    for(int w=16;w;w>>=1) top=fmaxf(top,__shfl_xor_sync(0xffffffff,top,w));
    for(int n=lane;n<rows;n+=32) all+=expf(notes[at+n]-top);
    for(int w=16;w;w>>=1) all+=__shfl_xor_sync(0xffffffff,all,w);
    all+=expf(sinks[h]-top);
    for(int n=lane;n<rows;n+=32) out[at+n]=nemoHalf(expf(notes[at+n]-top)/all);
}

extern "C" __global__ void deepSee(const u16* shares,const u16* ring,const u16* cells,const int* list,const int* place,int ratio,int rows,const float* freq,float* out){
    __shared__ __align__(16) u8 room[192*128];
    int r=blockIdx.y,tid=threadIdx.x,base=blockIdx.x*128,p=*place+r,duo=tid/8,piece=tid&7;
    list+=r*512;
    shares+=(u64)r*64*640;
    float sum[2][4][4]={};
    for(int from=0;from<rows;from+=64){
        // dos filas seguidas entran en parejas, volteadas
        const u16 *one=deepRow(ring,cells,list,p,ratio,from+2*duo),*two=deepRow(ring,cells,list,p,ratio,from+2*duo+1);
        #pragma unroll
        for(int c=0;c<4;c++){
            uint2 a=make_uint2(0,0),b=a;
            if(one) a=((const uint2*)(one+base))[4*piece+c];
            if(two) b=((const uint2*)(two+base))[4*piece+c];
            #pragma unroll
            for(int k=0;k<4;k++){
                u32 x=k<2?a.x:a.y,y=k<2?b.x:b.y;
                *(u32*)(room+nemoSpot(16*piece+4*c+k,duo/4)+4*(duo&3))=k%2?(x>>16)|(y&0xFFFF0000u):(x&0xFFFFu)|(y<<16);
            }
        }
        #pragma unroll
        for(int c=0;c<2;c++) *(uint4*)(room+nemoSpot(128+tid/4,2*(tid&3)+c))=((const uint4*)(shares+(tid/4)*640+from))[2*(tid&3)+c];
        __syncthreads();
        deepCross(room,sum);
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<32;i++){
        int d=base+tid/64*32+i/16*16+i%4/2*8+(tid&31)/4,h=tid/32%2*32+i/4%4*8+2*(tid&3)+i%2;
        float y=sum[i/16][i/4%4][i%4],other=__shfl_xor_sync(0xffffffff,y,4);
        if(d>=448) y=deepTurn(y,other,d&1,-p*freq[(d-448)/2]);
        out[((u64)r*64+h)*512+d]=y;
    }
}

extern "C" __global__ void deepDeal(const float* from,u32* to,int width,int lines,int parts){
    u64 pair=(u64)blockIdx.x*256+threadIdx.x,half=width/2;
    if(pair>=half*lines*parts) return;
    int line=pair/half,i=pair%half;
    const float* x=from+((u64)(line%lines)*parts+line/lines)*width+2*i;
    to[pair]=nemoPair(x[0],x[1]);
}
extern "C" __global__ void deepBack(const float* from,u32* to,int width,int lines,int parts){
    u64 pair=(u64)blockIdx.x*256+threadIdx.x,half=width/2;
    if(pair>=half*lines*parts) return;
    int line=pair/half,i=pair%half;
    const float* x=from+((u64)(line%parts)*lines+line/parts)*width+2*i;
    to[pair]=nemoPair(x[0],x[1]);
}

// la puerta y el valor de cada pedido se juntan antes de la bajada
extern "C" __global__ void deepFuse(const u16* both,u32* out){
    int pair=blockIdx.x*256+threadIdx.x;
    u64 r=blockIdx.y;
    if(pair>=1152) return;
    both+=r*4608+2*pair;
    out[r*1152+pair]=nemoPair(deepBent(half(both[0]),half(both[2304])),deepBent(half(both[1]),half(both[2305])));
}

extern "C" __global__ void deepBlend(const u16* parts,const float* shares,float* y){
    u64 r=blockIdx.y;
    int j=blockIdx.x*256+threadIdx.x;
    float v=0;
    for(int k=0;k<6;k++) v+=shares[r*6+k]*half(parts[(r*6+k)*WIDE+j]);
    y[r*WIDE+j]+=v;
}
)";

extern const char* deepGuessSource;

struct DeepRun : NemoRun {
    static constexpr int LONG = 8192;   // las palabras que entran juntas en un texto largo
    static uint64_t desk(uint64_t words) { return (words * USED / 64 + 512) * 16 + words * USED * 8; }
    static constexpr int WIDE = 5120, FF = 2304, MANY = 384, USED = 6, RING = 640, COLS = 24;
    struct Block : Layer {
        Matrix attnKv, attnQa, attnQb, outA, outB, gate, gateShared, upShared, downShared, squeeze, note, markIn, markAsk, lift, recall;
        uint64_t norm, kvNorm, qNorm, sinks, ffNorm, bias, squeezeNorm = 0, markNorm = 0, recallGate = 0;
        uint64_t mixAttn[3], mixFf[3];
        uint64_t cells = 0, marks = 0, past = 0;   // solo en las capas que resumen
        int ratio = 0, source = -1;
        const TensorInfo *gateHome = nullptr;
        bool loose = false;    // su ram no es de la que la tarjeta lee sola
        std::vector<char*> later;   // lugares que se sumaron despues de cargar
        char* find(int e) const {
            const int h = homeOf[e], first = (int)(lives.size() - later.size());
            return h < 0 ? nullptr : h < first ? ram + h * (upBytes + downBytes) : later[h - first];
        }
        void forget(int e) {
            if(homeOf[e] >= 0) lives[homeOf[e]] = -1;
            homeOf[e] = -1;
        }
    };
    // un experto esta en la tarjeta o en la ram, no en los dos. Quedan unos lugares libres para los que bajan
    static constexpr int LAPS = 4;
    int gaps = 0;
    int lacking = 0;   // los de cada capa que no cupieron en la ram
    // la segunda tarjeta tiene su copia de los que mas piden despues de los de la primera
    struct Aid {
        struct Job { uint64_t up, down; int row, at; };
        std::vector<uint64_t> where = std::vector<uint64_t>(40 * MANY);
        uint64_t words = 0, jobs = 0, packed = 0, scales = 0, sums = 0, middle = 0, out = 0;
        float *wordsHost = nullptr, *outHost = nullptr;
        Job* jobsHost = nullptr;
        double waited = 0;
        std::chrono::steady_clock::time_point looked, sleepy;   // cuando se miro el reloj y cuando estaba bajo
        unsigned best = 0;
    } aid;
    // los que van bajando: la tarjeta los deja en porch y de ahi pasan a su lugar
    struct Fall { char* to; const char* from; uint64_t bytes; };
    static constexpr int PORCH = 32;
    std::vector<Fall> falling;
    char* porch = nullptr;
    uint64_t porchStep = 0;
    // puestos de paso: parte de los que faltan sube y los hace la tarjeta mientras la cpu hace el resto
    static constexpr int GUESTS = 4;
    uint64_t guests = 0, visits = 0;
    float portion = std::getenv("SNEO_DEEP_GUESTS") ? (float)std::atof(std::getenv("SNEO_DEEP_GUESTS")) : 0.f;   // subir uno para usarlo una vez tarda mas que hacerlo en la cpu
    char* guestHost = nullptr;
    bool helps = false;   // la cpu puede con todos los expertos que falten
    uint64_t gaze = 0, gazed = 0;
    // con muchas palabras se piden casi todos: los del disco de la capa siguiente se leen mientras trabaja esta
    static constexpr int EARLY = 24;
    char* early = nullptr;
    void* half[2] = {};
    std::vector<Block> blocks;
    // el borrador, sus tres capas usan los mismos pasos
    struct Guess {
        struct Pick { int ids[16]; float notes[16]; int pick; float sure; };
        static constexpr int PICKS = 5 * sizeof(Pick), BACK = PICKS + 360, DESK = 64 + 5 * WIDE * 4 + BACK;
        Block layers[3];
        Matrix join;
        uint64_t joinNorm = 0, norm = 0, trust = 0, left = 0, right = 0, taps = 0, place = 0, picks = 0, notes = 0, homes[3] = {};
        int targets[3] = {-1, -1, -1}, mask = 0, turns = 0;
        uint32_t seen[3][128] = {};
        char* desk = nullptr;
        void* graph = nullptr;
        bool ready = false;
    } guess;
    uint64_t ring = 0, ringBytes = 0;
    uint64_t coefA, coefF, told, qr, raw, rawNote, plain, look, low, fused, wide1, wide2, scoresAll, tops, cand, open, freq[2];
    // la tabla de grupos de palabras: 768 millones de filas en el disco
    ModelFile book;
    MappedFile bookMap;
    const TensorInfo* bookRows = nullptr;
    uint8_t* bookHost = nullptr;
    uint64_t bookSeen = 0;
    std::vector<int64_t> stir, sizes, starts, clean;
    int empty = 0;
    // los expertos que faltan en la tarjeta, calculados por la cpu
    struct Call { const uint8_t* at; const Block* block; int word; float* out; };
    std::vector<Call> away;
    struct Ask { int expert, word; float* out; };
    std::vector<Ask> aided;
    std::vector<std::unique_ptr<DeepJob>> hosted;
    void work(ThreadPool& pool, const float* words) {
        int count = 0;
        std::sort(away.begin(), away.end(), [](const Call& a, const Call& b){ return a.at < b.at; });
        for(size_t i = 0; i < away.size(); i++){
            const Block& L = *away[i].block;
            if(!i || away[i].at != away[i - 1].at){
                if(count == (int)hosted.size()) hosted.emplace_back(new DeepJob);
                DeepJob& job = *hosted[count++];
                job.up.data = away[i].at;
                job.up.type = L.upType;
                job.up.rows = 2 * FF;
                job.up.cols = WIDE;
                job.up.stride = L.upBytes / (2 * FF);
                job.down.data = away[i].at + L.upBytes;
                job.down.type = L.downType;
                job.down.rows = WIDE;
                job.down.cols = FF;
                job.down.stride = L.downBytes / WIDE;
                job.from.clear();
                job.to.clear();
                job.stage = 0;
            }
            hosted[count - 1]->from.push_back(words + (size_t)away[i].word * WIDE);
            hosted[count - 1]->to.push_back(away[i].out);
        }
        deepTogether(pool, hosted, count);
        away.clear();
    }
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
    struct Bell{HANDLE h=CreateEventA(nullptr,TRUE,FALSE,nullptr);~Bell(){CloseHandle(h);}};
    thread_local Bell bell;
    for(const TensorInfo* t : {L.gateHome,L.upHome,L.downHome}){
        const uint64_t each=t->bytes/DeepRun::MANY,from=t->offset+e*each;
        OVERLAPPED at={};
        at.Offset=(DWORD)from;
        at.OffsetHigh=(DWORD)(from>>32);
        at.hEvent=bell.h;
        DWORD got=0;
        bool ok=ReadFile(maps[t->file].file,to,(DWORD)each,nullptr,&at) || GetLastError()==ERROR_IO_PENDING;
        if(!ok || !GetOverlappedResult(maps[t->file].file,&at,&got,TRUE) || got!=each) memcpy(to,maps[t->file].base+from,each);
        to+=each;
    }
}

// la ram que se deja a windows y a los demas programas. Con otra tarjeta sobra mas: ella ya tiene copia de los que mas piden
inline uint64_t GpuModel::deepSpare() const {return (useHelper && cudaLink().count>1?10ULL:6ULL)<<30;}

// los que se quedaron en el disco pasan a la ram cuando otro programa la suelta
inline void GpuModel::deepRefill(){
    DeepRun& run=*deepRun;
    if(run.lacking<=0) return;
    uint64_t each=0,room=0;
    for(auto& L : run.blocks) each+=L.upBytes+L.downBytes;
    MEMORYSTATUSEX memory={};
    memory.dwLength=sizeof(memory);
    GlobalMemoryStatusEx(&memory);
    if(memory.ullAvailPhys>deepSpare()) room=memory.ullAvailPhys-deepSpare();
    if(hostBudget) room=std::min<uint64_t>(room,hostBudget>warmPinnedBytes+(3ULL<<30)?hostBudget-warmPinnedBytes-(3ULL<<30):0);
    const int more=(int)std::min<uint64_t>(std::min(run.lacking,16),room/each);   // pocos por mensaje, cada uno espera un par de segundos como mucho
    if(more<=0) return;
    auto began=std::chrono::steady_clock::now();
    std::unique_ptr<char[]> place(new(std::nothrow) char[more*each]);
    if(!place) return;
    std::vector<std::pair<DeepRun::Block*,int>> wanted;
    char* to=place.get();
    for(auto& L : run.blocks){
        std::vector<int> cold;
        for(int e=0;e<DeepRun::MANY;e++) if(L.slotOf[e]<0 && !L.find(e)) cold.push_back(e);
        std::stable_sort(cold.begin(),cold.end(),[&](int a,int b){return L.score[a]>L.score[b];});
        for(int k=0;k<more;k++,to+=L.upBytes+L.downBytes){
            const int e=k<(int)cold.size()?cold[k]:-1;
            L.later.push_back(to);
            L.lives.push_back(e);
            if(e<0) continue;
            L.homeOf[e]=(int)L.lives.size()-1;
            wanted.push_back({&L,e});
        }
    }
    run.loose.push_back(std::move(place));
    std::atomic<size_t> next{0};
    std::vector<std::thread> readers;
    for(int n=0;n<8;n++) readers.emplace_back([&]{
        for(size_t at;(at=next++)<wanted.size();) deepFetch(maps,*wanted[at].first,wanted[at].second,wanted[at].first->find(wanted[at].second));
    });
    for(auto& r : readers) r.join();
    run.lacking-=more;
    warmPinnedBytes+=more*each;
    std::cout<<"deep: there is free ram again, "<<more<<" more experts per layer moved from the disk in "<<(int)since(began)<<" ms, "<<run.lacking<<" per layer stay there"<<std::endl;
}

// la segunda tarjeta: sus kernels, sus mesas y a quien le toca un lugar en ella
inline void GpuModel::deepAidOpen(const std::vector<uint8_t>& blob){
    CudaLink& cu=cudaLink();
    CudaQueue& queue=cudaQueue();
    DeepRun& run=*deepRun;
    DeepRun::Aid& aid=run.aid;
    const uint64_t most=NemoRun::FEW*DeepRun::USED,H=DeepRun::WIDE,FF=DeepRun::FF;
    if(!useHelper || cu.count<2 || !cu.deviceGet || !cu.retain || !cu.attribute) return;
    for(auto& L : run.blocks) if(!hostDotType(L.upType) || !hostDotType(L.downType)) return;
    for(int d=0;d<cu.count && helper.device<0;d++){
        int dev=-1,major=0,minor=0;
        if((helperOrdinal>=0 && d!=helperOrdinal) || cu.deviceGet(&dev,d) || dev==cu.device) continue;
        cu.attribute(&major,75,dev);
        cu.attribute(&minor,76,dev);
        if(major*10+minor<61) continue;
        helper.device=dev;
        helper.major=major;
        helper.minor=minor;
    }
    if(helper.device<0) return;
    if(cu.retain(&helper.context,helper.device)){
        helper.context=nullptr;
        helper.device=-1;
        return;
    }
    char bus[32]={},name[96]={};
    NvmlLink& nv=nvmlLink();
    void* card=nullptr;
    if(cu.busId && !cu.busId(bus,(int)sizeof(bus),helper.device) && nv.ready && nv.byBus && !nv.byBus(bus,&card) && card){
        if(!nv.getName(card,name,sizeof(name))) helper.name=name;
        helper.card=card;
    }
    if(helper.name.empty()) helper.name="gpu "+std::to_string(helper.device);
    bool ok=buildModule(std::string(quantKernelSource)+nemoSource+deepSource,helper.module,helper.context,helper.major,helper.minor,true);
    if(!ok) helper.problem="the kernels did not build for "+helper.name+": "+helper.module.log;
    auto take=[&](uint64_t bytes){
        uint64_t at=0;
        if(!ok || cu.alloc(&at,bytes)) {ok=false;return uint64_t(0);}
        helper.allocations.push_back(at);
        return at;
    };
    auto pin=[&](uint64_t bytes){
        void* at=nullptr;
        if(!ok || cu.hostAlloc(&at,bytes,0)) {ok=false;return (void*)nullptr;}
        helper.pinned.push_back(at);
        return at;
    };
    const uint64_t table=take(blob.size());
    ok=ok && !cu.copyUp(table,blob.data(),blob.size());
    helper.tables={table,table+2048,table+6144,table+14336,table+15360,table+17408,table+17536,table+17552};
    aid.jobs=take(most*sizeof(DeepRun::Aid::Job));
    aid.packed=take(most*H);
    aid.scales=take(most*H/8);
    aid.sums=take(most*H/8);
    aid.middle=take(most*FF*4);
    aid.wordsHost=(float*)pin(NemoRun::FEW*H*4);
    aid.outHost=(float*)pin(most*H*4);
    aid.jobsHost=(DeepRun::Aid::Job*)pin(most*sizeof(DeepRun::Aid::Job));
    // ella misma lee las palabras y deja lo suyo en la ram, sin copias aparte
    ok=ok && !queue.hostDevice(&aid.words,aid.wordsHost,0) && !queue.hostDevice(&aid.out,aid.outHost,0) && !queue.eventCreate(&helper.done,2);
    // los que mas piden de los que no caben en la primera
    size_t freeNow=0,total=0;
    cu.info(&freeNow,&total);
    uint64_t room=freeNow>(600ULL<<20)?freeNow-(600ULL<<20):0;
    if(helperCap) room=std::min<uint64_t>(room,helperCap);
    std::vector<std::pair<float,int>> order;
    for(int i=0;i<40;i++) for(int s=run.slotCount;s<DeepRun::MANY;s++){
        const int e=run.blocks[i].lives[s];
        order.push_back({run.blocks[i].score[e],i*DeepRun::MANY+e});
    }
    std::stable_sort(order.begin(),order.end(),[](auto& a,auto& b){return a.first>b.first;});
    // en trozos de 256 MB: una sola reserva grande puede fallar aunque quede sitio
    uint64_t block=0,left=0;
    int count=0;
    for(auto& o : order){
        const auto& L=run.blocks[o.second/DeepRun::MANY];
        const uint64_t one=(L.upBytes+L.downBytes+255)/256*256;
        if(!ok) break;
        if(left<one){
            if(room<(256ULL<<20) || cu.alloc(&block,256ULL<<20)) break;
            helper.allocations.push_back(block);
            room-=left=256ULL<<20;
        }
        aid.where[o.second]=block;
        block+=one;
        left-=one;
        helper.bytes+=one;
        count++;
    }
    cu.setCurrent(cu.context);
    if(ok && count>=40) {helper.perLayer=count/40;return;}
    if(helper.problem.empty()) helper.problem=helper.name+" has no room for experts";
    std::fill(aid.where.begin(),aid.where.end(),0);
    closeHelper();
}

inline void GpuModel::deepAidFill(){
    if(!helper.perLayer) return;
    CudaLink& cu=cudaLink();
    DeepRun& run=*deepRun;
    std::vector<int> all;
    for(int k=0;k<40*DeepRun::MANY;k++) if(run.aid.where[k]) all.push_back(k);
    bool ok=!cu.setCurrent(helper.context);
    std::vector<char> made[32];
    for(size_t from=0;ok && from<all.size() && !stopLoading;from+=32){
        const int many=(int)std::min<size_t>(32,all.size()-from);
        const char* homes[32];
        std::vector<std::thread> readers;
        for(int k=0;k<many;k++){
            DeepRun::Block& L=run.blocks[all[from+k]/DeepRun::MANY];
            const int e=all[from+k]%DeepRun::MANY;
            if((homes[k]=L.find(e))) continue;
            made[k].resize(L.upBytes+L.downBytes);
            homes[k]=made[k].data();
            readers.emplace_back([&,k,e]{deepFetch(maps,L,e,made[k].data());});
        }
        for(auto& r : readers) r.join();
        for(int k=0;k<many;k++){
            const DeepRun::Block& L=run.blocks[all[from+k]/DeepRun::MANY];
            ok=ok && !cu.copyUp(run.aid.where[all[from+k]],homes[k],L.upBytes+L.downBytes);
        }
    }
    cu.setCurrent(cu.context);
    helper.ready=ok;
    if(ok) return;
    helper.problem="could not copy experts to "+helper.name;
    std::fill(run.aid.where.begin(),run.aid.where.end(),0);
    closeHelper();
}

// lanza en la segunda tarjeta los pedidos que tiene ella
inline bool GpuModel::deepAidLaunch(int layer,int words){
    CudaLink& cu=cudaLink();
    CudaQueue& queue=cudaQueue();
    DeepRun& run=*deepRun;
    DeepRun::Aid& a=run.aid;
    const DeepRun::Block& L=run.blocks[layer];
    const int count=(int)run.aided.size(),H=DeepRun::WIDE,FF=DeepRun::FF;
    memcpy(a.wordsHost,run.latentHost,(size_t)words*H*4);
    for(int k=0;k<count;k++){
        const uint64_t at=a.where[layer*DeepRun::MANY+run.aided[k].expert];
        a.jobsHost[k]={at,at+L.upBytes,run.aided[k].word,k};
    }
    bool ok=!cu.setCurrent(helper.context);
    auto go=[&](const std::string& name,int gridX,int gridY,int blockX,int blockY,auto... values){
        void* args[]={(void*)&values...};
        void* fn=kernelFunction(helper.module,name.c_str());
        ok=ok && fn && !cu.launch(fn,gridX,gridY,1,blockX,blockY,1,0,nullptr,args,nullptr);
    };
    ok=ok && !queue.copyUp(a.jobs,a.jobsHost,count*sizeof(DeepRun::Aid::Job),nullptr);
    go("quantizeInput",words*H/256,1,32,8,a.words,words*H,a.packed,a.scales,a.sums);
    go("deepRise"+std::to_string(L.upType),FF/8,count,32,8,a.jobs,L.upBytes/(2*FF),a.words,a.packed,a.scales,a.sums,a.middle,helper.tables);
    go("quantizeInput",count*FF/256,1,32,8,a.middle,count*FF,a.packed,a.scales,a.sums);
    go("nemoExpert"+std::to_string(L.downType),H/8,count,32,8,a.jobs,1,L.downBytes/H,a.middle,a.packed,a.scales,a.sums,a.out,H,FF,helper.tables);
    ok=ok && !queue.eventRecord(helper.done,nullptr);
    if(ok) queue.query(nullptr);
    cu.setCurrent(cu.context);
    return ok;
}

// espera a la segunda tarjeta. Si falla no vuelve a usarse y lo suyo lo hace la cpu
inline void GpuModel::deepAidLand(int layer,bool launched){
    CudaLink& cu=cudaLink();
    DeepRun& run=*deepRun;
    const size_t H=DeepRun::WIDE;
    auto began=std::chrono::steady_clock::now();
    int state=-1;
    if(launched){
        cu.setCurrent(helper.context);
        while((state=cudaQueue().eventQuery(helper.done))==600 && since(began)<3000) _mm_pause();
        // solo hace falta cuando el reloj ya bajo: se mira cada segundo y dura diez
        DeepRun::Aid& a=run.aid;
        NvmlLink& nv=nvmlLink();
        if(since(a.looked)>1000 && nv.getClock && helper.card){
            unsigned clock=0;
            a.looked=std::chrono::steady_clock::now();
            if(!nv.getClock(helper.card,0,&clock)){
                if(!a.best){
                    helperPeak();
                    a.best=helper.best;
                }
                a.best=std::max(a.best,clock);
                if(clock*10<a.best*9) a.sleepy=a.looked;
            }
        }
        void* fn=state || since(a.sleepy)>10000?nullptr:kernelFunction(helper.module,"deepAwake");
        int ticks=1500000;   // menos de 1 ms
        void* args[]={&ticks};
        if(fn && !cu.launch(fn,1,1,1,1,1,1,0,nullptr,args,nullptr)) cudaQueue().query(nullptr);
        cu.setCurrent(cu.context);
    }
    run.aid.waited+=since(began);
    if(!state){
        for(size_t k=0;k<run.aided.size();k++) memcpy(run.aided[k].out,run.aid.outHost+k*H,H*4);
        helper.rows+=run.aided.size();
        run.aided.clear();
        return;
    }
    helper.ready=false;
    helper.problem=helper.name+" stopped helping, the cpu computes its experts now";
    std::cout<<"deep: "<<helper.problem<<std::endl;
    std::fill(run.aid.where.begin(),run.aid.where.end(),0);
    const DeepRun::Block& L=run.blocks[layer];
    std::vector<std::vector<char>> made(run.aided.size());
    for(size_t k=0;k<run.aided.size();k++){
        const DeepRun::Ask& c=run.aided[k];
        const char* home=L.find(c.expert);
        if(!home){
            made[k].resize(L.upBytes+L.downBytes);
            deepFetch(maps,L,c.expert,made[k].data());
            home=made[k].data();
        }
        run.away.push_back({(const uint8_t*)home,&L,c.word,c.out});
    }
    run.aided.clear();
    run.work(pool,run.latentHost);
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
    const bool wide=!amdCards && !legacy && cu.major>=8;
    if(!useCuda() || !queue.ready || !buildModule(std::string(quantKernelSource)+nemoSource+(wide?nemoWideSource:"")+deepSource+(wide?deepWideSource:"")+(draftBlock.empty()?"":deepGuessSource),module)){
        problem="DeepSeek CUDA failed "+module.log;
        return false;
    }
    for(const std::string& path : file.paths){
        MappedFile mapped;
        mapped.file=CreateFileA(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OVERLAPPED,nullptr);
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
        // los grupos pueden venir aparte o seguidos en las filas, los datos son los mismos
        const bool shape=t && t->dims[0]==cols && t->dims[3]==1 && ((t->dims[1]==rows && t->dims[2]==many) || (t->dims[1]==rows*many && t->dims[2]==1));
        bool fits=shape && kernelFunction(module,("nemoMul"+std::to_string(t->type)).c_str());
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
    // las tres ultimas son del borrador
    run.ringBytes=43*RING*1024+squeezers*RING*4096;
    if(!(run.ring=grab(run.ringBytes))) return false;
    uint64_t rest=run.ring+43*RING*1024;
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

    const uint64_t S=NemoRun::SMALL,N=wide?NemoRun::PIECE_ROWS:S,rows=contextLimit+8;
    // cuantas mas palabras entran juntas menos veces hay que traer cada experto, pero cada una pide 170 KB
    cu.info(&freeNow,&total);
    run.batch=std::min(DeepRun::LONG,std::max(contextLimit,(int)N));
    while(run.batch>(int)N && (freeNow<(2ULL<<30)+48*each || (freeNow-(2ULL<<30)-run.batch*(170ULL<<10))/each<48)) run.batch/=2;
    const uint64_t M=wide?run.batch:S,U=S*DeepRun::USED,crowd=NemoRun::CROWD;
    auto room=[&](std::initializer_list<std::pair<uint64_t*,uint64_t>> all){
        for(auto& a : all) if(!(*a.first=grab(a.second*4))) return false;
        return true;
    };
    if(!room({{&run.words,N*H},{&run.lanes,M*4*H},{&run.coefA,N*24},{&run.coefF,M*24},{&run.x,N*H},{&run.y,M*H},{&run.narrow,wide?N*16384:1},{&run.thin,wide?M*H/2:1},{&run.qr,N*1280},{&run.q,N*32768},
              {&run.raw,N*512},{&run.rawNote,N*512},{&run.plain,N*512},{&run.marks,N*128},{&run.ask,N*4096},{&run.lift,N*32},{&run.notes,S*rows},{&run.list,M*512},
              {&run.tops,S*(rows/8+1)},{&run.cand,S*2048},{&run.open,contextLimit>16384?M*(rows/8+4)/4:1},{&run.answer,N*32768},{&run.gaze,wide?S*64*640:1},{&run.gazed,wide?S*32*640:1},{&run.low,N*8192},{&run.wide1,N*FF},{&run.wide2,N*FF},
              {&run.scores,N*MANY},{&run.shares,M*DeepRun::USED},{&run.parts,std::max(std::max<uint64_t>(U*H,8*64*16*514),M*DeepRun::USED*H/2)},{&run.middle,wide?crowd*FF:U*FF},{&run.fused,wide?crowd*FF/2:1},{&run.jobs,std::max(U*6,DeepRun::desk(M)/4)},{&run.place,(M/N+3)*(N/S)},
              {&run.packed,N*8192},{&run.scales,N*1024},{&run.sums,N*1024},{&run.told,N*5*H},{&run.logits,(uint64_t)std::max(1,verifyLimit)*129280}})) return false;
    run.idsHost=(int*)pin(40*M*DeepRun::USED*4);
    run.jobsHost=pin(40*std::max(U*24,DeepRun::desk(M)));
    run.wordsHost=(float*)pin(N*H*4);
    run.bookHost=(uint8_t*)pin(2*M*DeepRun::COLS*110);
    const uint64_t few=NemoRun::FEW*H*4;
    run.placeHost=(int*)pin((M/N+3)*(N/S)*4);
    run.latentHost=(float*)pin(few);
    run.handsHost=(float*)pin(few*DeepRun::USED+64);
    pool.start(std::max(0,std::min(threads,std::clamp((int)std::thread::hardware_concurrency()*2/3,8,16))-1));
    if(!run.idsHost || !run.jobsHost || !run.wordsHost || !run.bookHost || !run.placeHost || !run.latentHost || !run.handsHost || queue.hostDevice(&run.idsSeen,run.idsHost,0) || queue.hostDevice(&run.bookSeen,run.bookHost,0) || queue.hostDevice(&run.jobsSeen,run.jobsHost,0) ||
       queue.hostDevice(&run.latentSeen,run.latentHost,0) || queue.hostDevice(&run.handsSeen,run.handsHost,0) || queue.streamCreate(&stream,0) || queue.streamCreate(&copyStream,0) || queue.eventCreate(&moved[0],0)){
        problem="DeepSeek could not prepare the card";
        return false;
    }

    run.ready=(std::atomic<int>*)((char*)run.handsHost+few*DeepRun::USED);
    run.readySeen=run.handsSeen+few*DeepRun::USED;

    if(!draftBlock.empty()){
        if(loadDeepDraft()){
            run.draft.most=6;
            std::cout<<"deep: draft "<<std::filesystem::path(draftBlock).filename().string()<<", up to 5 tokens at a time"<<std::endl;
        }else{
            std::cout<<problem<<", writing without it"<<std::endl;
            problem.clear();
        }
    }

    uint64_t largest=0;
    for(auto& L : run.blocks) largest=std::max(largest,L.upBytes+L.downBytes);
    run.guests=grab(largest*DeepRun::GUESTS);
    run.guestHost=pin(largest*DeepRun::GUESTS);
    if(!run.guests || !run.guestHost) return false;

    // el resto de la tarjeta es para los expertos, el mismo numero de puestos en cada capa
    cu.info(&freeNow,&total);
    uint64_t allowed=0,mine=0,spare=350ULL<<20;
    if(vramBudget.read(allowed,mine) && allowed) freeNow=(size_t)std::min<uint64_t>(freeNow,allowed>mine?allowed-mine:0);
    run.slotCount=(int)std::min<uint64_t>(MANY,freeNow>spare?(freeNow-spare)/each:0);
    if(run.slotCount<8){
        problem="Insufficient GPU memory for the DeepSeek experts: "+std::to_string(freeNow>>20)+" MB are free and "+std::to_string((spare+8*each)>>20)+" MB are needed. Close programs that use the card or choose a smaller context";
        return false;
    }
    MEMORYSTATUSEX memory={};
    memory.dwLength=sizeof(memory);
    GlobalMemoryStatusEx(&memory);
    uint64_t ramRoom=memory.ullAvailPhys>deepSpare()?memory.ullAvailPhys-deepSpare():0;
    if(hostBudget) ramRoom=std::min<uint64_t>(ramRoom,hostBudget>(3ULL<<30)?hostBudget-(3ULL<<30):0);
    if(const char* gb=std::getenv("SNEO_TEST_RAM_GB")) ramRoom=std::min<uint64_t>(ramRoom,(uint64_t)(std::atof(gb)*1073741824));
    run.gaps=std::clamp(run.slotCount/16,1,8)*DeepRun::LAPS;
    const int keep=(int)std::min<uint64_t>(MANY-std::min(MANY,run.slotCount)+run.gaps,ramRoom/each),disk=run.lacking=std::max(0,MANY-run.slotCount-(keep-run.gaps));
    if(keep<std::min(48,MANY-run.slotCount+run.gaps)){
        problem="DeepSeek needs more free memory: "+std::to_string(ramRoom>>30)+" GB can be used and at least "+std::to_string((48*each>>30)+1)+" GB are needed. Close other programs";
        return false;
    }

    // los puentes se piden antes que los expertos: con la ram llena ya no los dan
    uint64_t most=0;
    for(auto& L : run.blocks) most=std::max(most,L.upBytes+L.downBytes);
    run.landing=pin(most*NemoRun::LAND*2);
    if(!(run.porch=pin((run.porchStep=most)*DeepRun::PORCH))){
        problem="Insufficient memory for the DeepSeek experts";
        return false;
    }
    if(disk>0) run.early=pin(most*DeepRun::EARLY*2);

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
            if(top) heatSource=run.heatFile;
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
        L.loose=!L.ram;
        if(!L.ram){
            run.loose.emplace_back(new(std::nothrow) char[one*keep]);
            L.ram=run.loose.back().get();
        }
        if(!L.ram){
            problem="Insufficient memory for the DeepSeek experts";
            return false;
        }
        held+=one*keep;
        // primero los de la tarjeta, que se leen por tandas en los mismos lugares
        L.lives=order;
        double sum=1;
        for(int e=0;e<MANY;e++) sum+=run.heat[i*512+e];
        for(int e=0;e<MANY;e++) L.score[e]=float(run.heat[i*512+e]/sum*6*NemoRun::LIFE);
    }
    deepAidOpen(blob);
    auto readAll=[&]{
        std::atomic<size_t> next{0};
        std::vector<std::thread> readers;
        for(int n=0;n<12;n++) readers.emplace_back([&]{
            for(size_t at;(at=next++)<wanted.size() && !stopLoading;){
                DeepRun::Block& L=run.blocks[wanted[at].first];
                int e=wanted[at].second;
                deepFetch(maps,L,e,L.find(e));
            }
        });
        for(auto& r : readers) r.join();
        wanted.clear();
    };
    for(int from=0;from<run.slotCount && !stopLoading;from+=keep){
        const int to=std::min(run.slotCount,from+keep);
        for(int i=0;i<40;i++) for(int s=from;s<to;s++){
            DeepRun::Block& L=run.blocks[i];
            L.homeOf[L.lives[s]]=s-from;
            wanted.push_back({i,L.lives[s]});
        }
        readAll();
        for(auto& L : run.blocks) for(int s=from;s<to;s++){
            const uint64_t one=L.upBytes+L.downBytes;
            const int e=L.lives[s];
            if(cu.copyUp(L.slots+s*one,L.find(e),one)) {problem="expert copy";return false;}
            L.homeOf[e]=-1;
            L.slotOf[e]=s;
            L.owner[s]=e;
        }
    }
    for(int i=0;i<40;i++){
        DeepRun::Block& L=run.blocks[i];
        std::vector<int> order=L.lives;
        // si alguno se queda en el disco, que sea uno que la segunda tarjeta ya tiene
        std::stable_partition(order.begin()+run.slotCount,order.end(),[&](int e){return !run.aid.where[i*MANY+e];});
        L.lives.assign(keep,-1);
        for(int h=0;h<keep-run.gaps && run.slotCount+h<MANY;h++){
            int e=order[run.slotCount+h];
            L.lives[h]=e;
            L.homeOf[e]=h;
            wanted.push_back({i,e});
        }
    }
    readAll();
    if(stopLoading) return false;
    deepAidFill();
    run.helps=keep>=128;
    for(auto& L : run.blocks) run.helps=run.helps && hostDotType(L.upType) && hostDotType(L.downType);
    warmPinnedBytes=held;
    run.wide=wide && run.landing;
    for(void*& e : run.half) if(queue.eventCreate(&e,0)) run.wide=false;
    for(int i=0;i<NemoRun::SETS;i++) if(queue.eventCreate(&run.moved[i],0) || queue.eventCreate(&run.freed[i],0)) run.wide=false;
    if(queue.eventCreate(&run.cleared,0)) run.wide=false;
    std::cout<<"deep: "<<run.slotCount<<" of 384 experts per layer on the card, "<<(held>>20)<<" MB of experts in ram, reads "<<(run.wide?run.batch:NemoRun::SMALL)<<" tokens at a time";
    if(disk>0) std::cout<<", "<<disk<<" per layer stay on the disk";
    std::cout<<std::endl;
    ready=true;
    return true;
}

inline void GpuModel::deepClose(){
    if(!deepRun) return;
    for(auto& g : deepRun->graphs) if(g.second) cudaQueue().execDestroy(g.second);
    for(auto& c : deepRun->clocks) for(void* e : {c.first,c.second}) cudaQueue().eventDestroy(e);
    for(int i=0;i<NemoRun::SETS;i++) for(void* e : {deepRun->moved[i],deepRun->freed[i]}) if(e) cudaQueue().eventDestroy(e);
    if(deepRun->guess.graph) cudaQueue().execDestroy(deepRun->guess.graph);
    for(void* e : deepRun->half) if(e) cudaQueue().eventDestroy(e);
    if(deepRun->cleared) cudaQueue().eventDestroy(deepRun->cleared);
    MappedFile& m=deepRun->bookMap;
    if(m.base) UnmapViewOfFile(m.base);
    if(m.mapping) CloseHandle(m.mapping);
    if(m.file!=INVALID_HANDLE_VALUE) CloseHandle(m.file);
    deepRun.reset();
}

inline bool GpuModel::deepRoom(int slot){
    if(slot<0 || slot>=4) return false;
    void*& room=hostSnapshots[slot];
    if(!room && cudaLink().hostAlloc(&room,(size_t)deepRun->ringBytes,0)) room=nullptr;
    return room!=nullptr;
}

inline bool GpuModel::deepKeep(int slot,bool keep){
    if(!ready || !deepRun || !useCuda() || slot<0 || slot>=4) return false;
    if(keep?!deepRoom(slot):!hostSnapshots[slot]) return false;
    void* room=hostSnapshots[slot];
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
    if((int)ids.size()>NemoRun::FEW) deepRefill();
    const TensorInfo* emb=findTensor(file,"token_embd.weight");
    std::string broken;
    std::vector<float> result;
    static const char* profile=std::getenv("SNEO_DEEP_PROFILE");
    static const bool measure=profile!=nullptr,pieceByPiece=measure && *profile=='2';
    int n=0,start=0;       // las palabras de este trozo y donde empieza dentro de la tanda
    bool ample=false;      // texto largo, por el camino ancho
    uint64_t slim=0;       // la entrada en media precision que leen las matrices
    struct Task{uint64_t weights,stride,x,tiles,rowOf,homeOf,out;int rows,cols,mode,count,from;};
    auto at4=[&](uint64_t p,uint64_t width){return p+start*width*4;};
    auto go=[&](const std::string& name,int gridX,int gridY,int blockX,int blockY,auto... values){
        void* args[]={(void*)&values...};
        void* fn=kernelFunction(module,name.c_str());
        if(pieceByPiece){
            if(run.timed.size()==run.clocks.size()){
                run.clocks.push_back({});
                queue.eventCreate(&run.clocks.back().first,0);
                queue.eventCreate(&run.clocks.back().second,0);
            }
            queue.eventRecord(run.clocks[run.timed.size()].first,stream);
        }
        if((!fn || cudaLink().launch(fn,gridX,gridY,1,blockX,blockY,1,0,stream,args,nullptr)) && broken.empty()) broken=name;
        if(pieceByPiece){
            queue.eventRecord(run.clocks[run.timed.size()].second,stream);
            run.timed.push_back(name+" "+std::to_string(gridX));
        }
    };
    auto narrow=[&](uint64_t from,int width,uint64_t to){
        go("nemoNarrow",(n*(width/2)+255)/256,1,256,1,from,to,n*(width/2));
        slim=to;
    };
    auto tile=[&](const NemoRun::Matrix& m,uint64_t to){
        go("nemoWide"+std::to_string(m.type),(m.rows+127)/128,(n+63)/64,256,1,Task{m.at,m.stride,slim,0,0,0,to,m.rows,m.cols,0,n,0},tables);
    };
    auto pack=[&](uint64_t from,int width){
        if(ample) narrow(from,width,run.narrow);
        else go("quantizeInput",(width*n+255)/256,1,32,8,from,width*n,run.packed,run.scales,run.sums);
    };
    auto mul=[&](const NemoRun::Matrix& m,uint64_t from,uint64_t to){
        if(ample) tile(m,to);
        else go((n==1?"nemoMul":"nemoMany")+std::to_string(m.type),(m.rows+7)/8,n>1?(n+7)/8:1,32,8,m.at,m.stride,from,run.packed,run.scales,run.sums,to,m.rows,m.cols,0,n,tables);
    };
    struct Job{uint64_t up,down;int row,at;};
    for(size_t from=0;from<ids.size() && broken.empty();from+=n){
        n=(int)std::min<size_t>(run.wide && !everyRow?run.batch:NemoRun::SMALL,ids.size()-from);
        ample=run.wide && n>NemoRun::FEW;
        if(!ample) for(int cut : cutRows) if(cut>(int)from && cut<(int)from+n) n=cut-(int)from;
        if(!keepReading(from)) {broken="generation cancelled";break;}
        const int at=(int)tokens.size();
        queue.streamSync(stream);
        tokens.insert(tokens.end(),ids.begin()+from,ids.begin()+from+n);
        const int whole=n;
        start=0;
        auto open=[&]{for(int r=0;r<n;r++) dequantRow(emb->type,maps[emb->file].base+emb->offset+ids[from+start+r]*(emb->bytes/129280),run.wordsHost+r*H,H);};
        if(!ample) open();
        // los trozos terminan tambien donde haya que guardar el chat
        std::vector<int> ends;
        for(int e=0;e<whole;){
            int next=ample?std::min(whole,e+NemoRun::PIECE_ROWS):whole;
            for(int cut : cutRows) if(ample && cut>(int)from+e && cut<(int)from+next) next=cut-(int)from;
            ends.push_back(e=next);
        }
        const int EACH=NemoRun::PIECE_ROWS/NemoRun::SMALL;
        uint64_t place=run.place;
        for(int p=0;p<(int)ends.size();p++) for(int s=0;s<EACH && (ample || !s);s++) run.placeHost[p*EACH+s]=at+(p?ends[p-1]:0)+s*NemoRun::SMALL;
        auto pieces=[&](auto step){
            for(int p=0;p<(int)ends.size() && broken.empty();p++){
                start=p?ends[p-1]:0;
                n=ends[p]-start;
                place=run.place+(uint64_t)p*EACH*4;
                step();
            }
            start=0;
            n=whole;
            place=run.place;
        };
        // las filas de la tabla se le piden todas juntas al disco
        std::vector<int64_t> lines(2*n*DeepRun::COLS);
        std::vector<WIN32_MEMORY_RANGE_ENTRY> pages;
        for(int w=0;w<2;w++) for(int r=0;r<n;r++) run.lines(w,&tokens[at+r],at+r+1,&lines[(w*n+r)*DeepRun::COLS]);
        const uint8_t* book=run.bookMap.base+run.bookRows->offset;
        for(int64_t line : lines) pages.push_back({(PVOID)(book+line*110),110});
        PrefetchVirtualMemory(GetCurrentProcess(),pages.size(),pages.data(),0);
        pool.run((int)(lines.size()+255)/256,[&](int part){
            for(size_t k=part*256;k<std::min<size_t>(lines.size(),part*256+256);k++) memcpy(run.bookHost+k*110,book+lines[k]*110,110);
        });
        const bool last=from+n==ids.size(),speak=everyRow || last;
        const int skip=everyRow?0:n-1,many=n-skip;
        // con pocas palabras los pasos son siempre los mismos: se graban una vez y se repiten
        const bool replay=!ample && n<=NemoRun::FEW && speak && (run.slotCount>=n*USED || run.helps);
        const int span=std::min(contextLimit,((at+n-1)/4096+1)*4096),mode=((span/4096)*2+everyRow)*8+n-1;
        int part=0;
        std::fill(run.idsHost,run.idsHost+40*n*USED,-1);
        auto play=[&](auto steps){
            if(!replay || pieceByPiece){
                steps();
                return;
            }
            void*& graph=run.graphs[mode*64+part++];
            if(!graph){
                void* taken=nullptr;
                if(queue.beginCapture(stream,0)) broken="graph";
                else{
                    steps();
                    if((queue.endCapture(stream,&taken) || queue.instantiate(&graph,taken,0)) && broken.empty()) broken="graph";
                    if(taken) queue.graphDestroy(taken);
                }
            }
            if(broken.empty() && queue.graphLaunch(graph,stream)) broken="graph launch";
        };
        const uint64_t none=0;
        auto attend=[&](int i){
            DeepRun::Block& L=run.blocks[i];
            const uint64_t lanes=at4(run.lanes,4*H),coefF=at4(run.coefF,24),y=at4(run.y,H),list=at4(run.list,512);
            if(L.recallGate){
                go("deepBook",n*DeepRun::COLS,1,32,8,run.bookSeen+(uint64_t)(i>1?whole+start:start)*DeepRun::COLS*110,run.answer,tables);
                pack(run.answer,6144);
                mul(L.recall,run.answer,run.told);
                go("deepRecall",4,n,256,1,run.told,L.recallGate,lanes);
            }
            for(int k=0;run.guess.ready && k<3;k++) if(run.guess.targets[k]==i) go("deepTap",H/256,n,256,1,lanes,run.guess.taps+(uint64_t)k*H*4,ample?start+NemoRun::PIECE_ROWS-whole:0);
            const uint64_t ring=run.ring+(uint64_t)i*DeepRun::RING*1024,freq=run.freq[L.ratio>0];
            go("deepWeigh",20,n,256,1,lanes,L.mixAttn[0],run.q);
            go("deepMix",n,1,32,1,run.q,L.mixAttn[1],L.mixAttn[2],run.coefA);
            go("deepJoin",n,1,256,1,lanes,coefF,L.norm,run.x,run.packed,run.scales,run.sums);
            if(ample) narrow(run.x,H,run.narrow);
            mul(L.attnKv,run.x,run.raw);
            go("deepKeep",n,1,256,1,run.raw,L.kvNorm,freq,place,ring);
            if(L.cells){
                mul(L.squeeze,run.x,run.raw);
                if(L.ratio==2) mul(L.note,run.x,run.rawNote);
                go("deepSqueeze",n,1,256,1,run.raw,run.rawNote,L.past,place,L.ratio,L.squeezeNorm,freq,run.plain,L.cells);
            }
            if(L.markAsk.at) mul(L.lift,run.x,run.lift);
            mul(L.attnQa,run.x,run.qr);
            if(L.cells){
                pack(run.plain,512);
                mul(L.markIn,run.plain,run.marks);
                go("deepMark",n,1,128,1,run.marks,L.markNorm,freq,place,L.ratio,L.marks);
            }
            go("deepNorm",n,1,256,1,run.qr,L.qNorm,1280,run.qr,run.packed,run.scales,run.sums);
            if(ample) narrow(run.qr,1280,run.narrow);
            mul(L.attnQb,run.qr,run.q);
            if(L.markAsk.at){
                mul(L.markAsk,run.qr,run.ask);
                go("deepSpin",n*4,1,32,8,run.ask,128,n*32,32,place,freq);
                const int rows=span/L.ratio,groups=(rows+7)/8;
                for(int s=0;s<n;s+=NemoRun::SMALL){
                    const int some=std::min(NemoRun::SMALL,n-s);
                    const uint64_t here=place+s/NemoRun::SMALL*4,open=run.open+(uint64_t)(start+s)*groups;
                    go("deepScan",(rows+255)/256,some,256,1,run.ask+s*4096ULL*4,run.lift+s*32*4,run.blocks[L.source].marks,here,L.ratio,i>20 && groups>2048?open:none,groups,run.notes,rows);
                    go("deepPick",some,1,1024,1,run.notes,here,L.ratio,rows,list+s*2048);
                    if(i==20 && groups>2048){
                        go("deepPeak",(groups+255)/256,some,256,1,run.notes,here,rows,run.tops,groups);
                        go("deepOpen",some,1,1024,1,run.tops,here,groups,run.cand,open);
                    }
                }
            }
            go("deepSpin",n*8,1,32,8,run.q,512,n*64,64,place,freq);
            if(!ample && n<=8){
                go("deepGlance",128,n,256,1,run.q,ring,L.source<0?none:run.blocks[L.source].cells,list,L.sinks,place,L.ratio,run.parts);
                go("deepAgree",8,n,256,1,run.parts,place,freq,run.answer,run.packed,run.scales,run.sums);
            }else if(ample){
                narrow(run.q,32768,run.narrow);
                const int rows=L.ratio?640:128;
                const uint64_t cells=L.source<0?none:run.blocks[L.source].cells;
                for(int s=0;s<n;s+=NemoRun::SMALL){
                    const int some=std::min(NemoRun::SMALL,n-s);
                    const uint64_t here=place+s/NemoRun::SMALL*4,mine=list+s*2048;
                    go("deepStare",rows/128,some,256,1,run.narrow+s*65536ULL,ring,cells,mine,here,L.ratio,run.gaze);
                    go("deepShare",8,some,256,1,run.gaze,L.sinks,rows,run.gazed);
                    go("deepSee",4,some,256,1,run.gazed,ring,cells,mine,here,L.ratio,rows,freq,run.answer+s*131072ULL);
                }
            }else go("deepLook",8,n,256,1,run.q,ring,L.source<0?none:run.blocks[L.source].cells,list,L.sinks,place,L.ratio,freq,run.answer,run.packed,run.scales,run.sums);
            if(ample){
                go("deepDeal",n*64,1,256,1,run.answer,run.narrow,4096,n,8);
                for(int g=0;g<8;g++) go("nemoWide"+std::to_string(L.outA.type),8,(n+63)/64,256,1,Task{L.outA.at+g*1024*L.outA.stride,L.outA.stride,run.narrow+(uint64_t)g*n*8192,0,0,0,run.low+(uint64_t)g*n*4096,1024,4096,0,n,0},tables);
                go("deepBack",n*16,1,256,1,run.low,run.narrow,1024,n,8);
                slim=run.narrow;
            }else{
                go("deepGroups"+std::to_string(L.outA.type),1024,n,32,8,L.outA.at,L.outA.stride,run.answer,run.packed,run.scales,run.sums,run.low,tables);
                pack(run.low,8192);
            }
            mul(L.outB,run.low,y);
            go("deepSpread",H/256,n,256,1,lanes,y,run.coefA);

            go("deepWeigh",20,n,256,1,lanes,L.mixFf[0],run.q);
            go("deepMix",n,1,32,1,run.q,L.mixFf[1],L.mixFf[2],coefF);
            go("deepJoin",n,1,256,1,lanes,run.coefA,L.ffNorm,run.x,run.packed,run.scales,run.sums);
            if(ample) narrow(run.x,H,run.thin+(uint64_t)start*H*2);
            mul(L.router,run.x,run.scores);
            go("deepRoute",n,1,384,1,run.scores,L.bias,run.idsSeen+((uint64_t)i*whole+start)*USED*4,at4(run.shares,USED),run.x,replay?run.latentSeen:none);
            // mientras se buscan los expertos la tarjeta hace el que comparten todas
            mul(L.gateShared,run.x,run.wide1);
            mul(L.upShared,run.x,run.wide2);
            go("deepBend",n*FF/256,1,256,1,run.wide1,run.wide2,run.wide1,run.packed,run.scales,run.sums);
            if(ample) narrow(run.wide1,FF,run.narrow);
            mul(L.downShared,run.wide1,y);
            for(int k=0;k<2;k++) if(ample && cutRows[k]==(int)from+start+n && deepRoom(cutSlots[k])){
                char* room=(char*)hostSnapshots[cutSlots[k]];
                queue.copyDown(room+(ring-run.ring),ring,DeepRun::RING*1024,stream);
                if(L.past) queue.copyDown(room+(L.past-run.ring),L.past,DeepRun::RING*4096,stream);
                savedTokens[cutSlots[k]]=at+start+n;
                cutKept[k]=true;
            }
        };
        auto enter=[&]{
            if(!start) queue.copyUp(run.place,run.placeHost,ends.size()*(ample?EACH:1)*4,stream);
            queue.copyUp(run.words,run.wordsHost,(size_t)n*H*4,stream);
            go("deepEnter",H/256,n,256,1,run.words,at4(run.lanes,4*H),at4(run.coefF,24));
        };
        auto experts=[&](int i,int first,int count){
            DeepRun::Block& L=run.blocks[i];
            go("nemoCall",std::max(n*H/256,(count+255)/256),1,256,1,run.jobsSeen+(uint64_t)(i*n*USED+first)*sizeof(Job),run.jobs,count,run.x,n*H/32,run.packed,run.scales,run.sums);
            go("deepRise"+std::to_string(L.upType),FF/8,count,32,8,run.jobs,L.upBytes/(2*FF),run.x,run.packed,run.scales,run.sums,run.middle,tables);
            go("quantizeInput",count*FF/256,1,32,8,run.middle,count*FF,run.packed,run.scales,run.sums);
            go("nemoExpert"+std::to_string(L.downType),H/8,count,32,8,run.jobs,1,L.downBytes/H,run.middle,run.packed,run.scales,run.sums,run.parts,H,FF,tables);
        };
        auto speech=[&]{
            go("deepJoin",n,1,256,1,at4(run.lanes,4*H),at4(run.coefF,24),run.headNorm,run.x,run.packed,run.scales,run.sums);
            const uint64_t x=run.x+(uint64_t)(n-many)*H*4;
            const int all=n;
            n=many;
            if(all>many) pack(x,H);
            mul(run.head,x,run.logits);
            n=all;
        };
        // texto largo: cada experto trabaja una vez para todas las palabras que lo pidieron. Primero los que ya estan
        // en la tarjeta, y los demas van pasando por unos pocos puestos
        struct Tile{uint64_t weights;int first,have;};
        struct Crew{int tile,tiles;std::vector<std::pair<int,int>> bring;};
        auto listen=[&](int* wanted){
            auto began=std::chrono::steady_clock::now();
            for(int k=0,turns=0;k<n*USED && broken.empty();){
                if(((std::atomic<int>*)wanted)[k].load(std::memory_order_acquire)>=0) k++;
                else if(++turns%256==0){
                    int state=queue.query(stream);
                    if(state && state!=600) broken="the card stopped";
                }
            }
            run.waitMs+=since(began);
            for(int k=0;k<n*USED;k++) if(wanted[k]>=MANY) broken="routing";
        };
        auto settle=[&]{
            if(run.falling.empty()) return;
            queue.streamSync(copyStream);
            pool.run((int)run.falling.size(),[&](int k){
                const DeepRun::Fall& f=run.falling[k];
                if(f.from) memcpy(f.to,f.from,f.bytes);
            });
            run.falling.clear();
        };
        // el lugar de un experto en la ram, ya con sus datos puestos
        auto homeFor=[&](const DeepRun::Block& L,int e){
            char* home=L.find(e);
            for(auto& f : run.falling) if(f.to==home){settle();break;}
            return home;
        };
        // el que deja la tarjeta baja a un lugar libre de la ram, si no hay queda solo en el disco
        auto leave=[&](DeepRun::Block& L,int slot){
            const int e=L.owner[slot];
            if(e<0) return;
            L.slotOf[e]=-1;
            L.owner[slot]=-1;
            if(L.homeOf[e]>=0) return;
            for(int h=0;h<(int)L.lives.size();h++) if(L.lives[h]<0){
                L.lives[h]=e;
                L.homeOf[e]=h;
                const uint64_t one=L.upBytes+L.downBytes;
                char* home=homeFor(L,e);
                if(run.falling.size()==DeepRun::PORCH) settle();
                char* step=L.loose?run.porch+run.falling.size()*(run.porchStep):home;
                if(queue.copyDown(step,L.slots+slot*one,one,copyStream)) broken="expert copy";
                run.falling.push_back({home,L.loose?step:nullptr,one});
                return;
            }
        };
        // el puesto con el experto que menos piden, sin contar los de ahora ni los vacios
        auto coldest=[&](const DeepRun::Block& L){
            int at=-1;
            for(int s=0;s<run.slotCount;s++) if(L.owner[s]>=0 && L.used[s]!=run.clock && (at<0 || L.score[L.owner[s]]<L.score[L.owner[at]])) at=s;
            return at;
        };
        // el borrador guarda lo que el modelo penso de las ultimas palabras
        auto learn=[&](int rows,uint64_t taps,uint64_t spots){
            DeepRun::Guess& d=run.guess;
            const int all=n;
            for(int s=0;s<rows;s+=NemoRun::SMALL){
                n=std::min(NemoRun::SMALL,rows-s);
                const uint64_t from=taps+(uint64_t)s*3*H*4,here=spots+s/NemoRun::SMALL*4;
                pack(from,3*H);
                mul(d.join,from,run.x);
                go("deepNorm",n,1,256,1,run.x,d.joinNorm,H,run.x,run.packed,run.scales,run.sums);
                for(int l=0;l<3;l++){
                    mul(d.layers[l].attnKv,run.x,run.raw);
                    go("deepKeep",n,1,256,1,run.raw,d.layers[l].kvNorm,run.freq[0],here,run.ring+(40ULL+l)*DeepRun::RING*1024);
                }
            }
            n=all;
        };
        struct Early{std::vector<int> who;std::future<void> job;} early[2];
        auto lead=[&](int i){
            DeepRun::Block& L=run.blocks[i];
            Early& mine=early[i&1];
            if(!i) mine.who.clear();
            auto soon=[&](int e){return std::find(mine.who.begin(),mine.who.end(),e)-mine.who.begin();};
            int* wanted=run.idsHost+i*n*USED;
            listen(wanted);
            if(!broken.empty()) return;
            // aqui la capa de antes ya termino, su sitio se puede volver a llenar
            if(run.early && whole>=2048 && i<39){
                DeepRun::Block& M=run.blocks[i+1];
                Early& next=early[(i+1)&1];
                next.who.clear();
                for(int e=0;e<MANY && (int)next.who.size()<DeepRun::EARLY;e++) if(M.slotOf[e]<0 && !M.find(e)) next.who.push_back(e);
                char* room=run.early+((i+1)&1)*DeepRun::EARLY*run.porchStep;
                next.job=std::async(std::launch::async,[&maps=maps,&M,&next,room]{
                    std::vector<std::thread> hands;
                    for(int h=0;h<4;h++) hands.emplace_back([&,h]{
                        for(size_t k=h;k<next.who.size();k+=4) deepFetch(maps,M,next.who[k],room+k*(M.upBytes+M.downBytes));
                    });
                    for(auto& h : hands) h.join();
                });
            }
            int asked[DeepRun::MANY]={},spot[DeepRun::MANY];
            for(int k=0;k<n*USED;k++) asked[wanted[k]]++;
            std::vector<int> order,late,away;
            L.age(n);
            for(int pass=0;pass<2;pass++) for(int e=0;e<MANY;e++) if(asked[e] && pass==(soon(e)<(int)mine.who.size())){
                (L.slotOf[e]>=0?order:late).push_back(e);
                if(!pass && L.slotOf[e]<0 && (L.loose || !L.find(e))) away.push_back(e);
                run.count(i,e,asked[e]);
                L.score[e]+=asked[e]*std::min(1.f,NemoRun::LIFE/float(n));
            }
            run.hits+=order.size();
            run.misses+=late.size();
            // los menos pedidos dejan su puesto a los que van pasando
            const int team=std::clamp(run.slotCount/16,1,8);
            std::vector<int> ring(run.slotCount);
            std::iota(ring.begin(),ring.end(),0);
            std::sort(ring.begin(),ring.end(),[&](int a,int b){return L.used[a]!=L.used[b]?L.used[a]<L.used[b]:a<b;});
            ring.resize(std::min<size_t>(team*DeepRun::LAPS,late.size()));
            std::vector<char> leaves(run.slotCount);
            for(int slot : ring) leaves[slot]=1;
            std::stable_partition(order.begin(),order.end(),[&](int e){return leaves[L.slotOf[e]]!=0;});
            const uint64_t one=L.upBytes+L.downBytes;
            char* desk=run.jobsHost+i*DeepRun::desk(n);
            Tile* tiles=(Tile*)desk;
            const int tileRoom=n*USED/64+512;
            int *rowOf=(int*)(tiles+tileRoom),*homeOf=rowOf+n*USED,tileCount=0,jobCount=0;
            std::vector<Crew> crews(1);
            auto add=[&](int e,int slot){
                spot[e]=jobCount;
                for(int f=0;f<asked[e];f+=64) tiles[tileCount++]={L.slots+slot*one,jobCount+f,std::min(64,asked[e]-f)};
                jobCount+=asked[e];
                crews.back().tiles=tileCount-crews.back().tile;
            };
            crews[0]={0,0,{}};
            for(int e : order) add(e,L.slotOf[e]);
            for(int e : late){
                if(crews.size()==1 || (int)crews.back().bring.size()==team) crews.push_back({tileCount,0,{}});
                Crew& c=crews.back();
                int slot=ring[(crews.size()-2)%DeepRun::LAPS*team+c.bring.size()];
                c.bring.push_back({e,slot});
                add(e,slot);
            }
            for(int k=0;k<n*USED;k++){
                int at=spot[wanted[k]]++;
                rowOf[at]=k/USED;
                homeOf[at]=k;
            }
            const uint64_t rowsAt=run.jobs+tileRoom*sizeof(Tile),homesAt=rowsAt+n*USED*4;
            queue.copyUp(run.jobs,desk,DeepRun::desk(n),stream);
            auto work=[&](const Crew& c){
                // en run.middle caben 4096 pedidos, 64 trozos nunca pasan de ahi
                for(int k=c.tile;k<c.tile+c.tiles;k+=64){
                    const int many=std::min(64,c.tile+c.tiles-k),jobs=tiles[k].first,count=tiles[k+many-1].first+tiles[k+many-1].have-jobs;
                    const uint64_t list=run.jobs+k*sizeof(Tile);
                    go("nemoWide"+std::to_string(L.upType),2*FF/128,many,256,1,Task{0,L.upBytes/(2*FF),run.thin,list,rowsAt,homesAt,run.middle,2*FF,H,4,n,jobs},tables);
                    go("deepFuse",5,count,256,1,run.middle,run.fused);
                    go("nemoWide"+std::to_string(L.downType),H/128,many,256,1,Task{L.upBytes,L.downBytes/H,run.fused,list,rowsAt,homesAt,run.parts,H,FF,5,n,jobs},tables);
                }
            };
            settle();
            // los del disco y los de la ram suelta llegan en el orden en que suben, de a muchos para que trabajen todos los hilos
            int landed=0,taken=0;
            auto pick=[&]{
                if(taken==landed){
                    // la mitad que se va a llenar ya tiene que haber subido
                    const int side=landed/NemoRun::LAND&1;
                    if(landed) queue.eventRecord(run.half[side^1],copyStream);
                    if(landed>=NemoRun::LAND*2) queue.eventSync(run.half[side]);
                    int many=std::min<int>(NemoRun::LAND,(int)away.size()-landed);
                    pool.run(many,[&](int k){
                        const int e=away[landed+k];
                        char* to=run.landing+(landed+k)%(NemoRun::LAND*2)*one;
                        if(const char* home=L.find(e)) memcpy(to,home,one);
                        else deepFetch(maps,L,e,to);
                    });
                    landed+=many;
                }
                return run.landing+taken++%(NemoRun::LAND*2)*one;
            };
            auto bring=[&](int c){
                int set=(c-1)%DeepRun::LAPS;
                queue.streamWait(copyStream,c>DeepRun::LAPS?run.freed[set]:run.cleared,0);
                for(auto& b : crews[c].bring){
                    const char* home=L.loose?nullptr:L.find(b.first);
                    const int at=(int)soon(b.first);
                    if(at<(int)mine.who.size()){
                        if(mine.job.valid()) mine.job.get();
                        home=run.early+(i&1)*DeepRun::EARLY*run.porchStep+at*one;
                    }
                    leave(L,b.second);
                    L.owner[b.second]=b.first;
                    L.slotOf[b.first]=b.second;
                    if(queue.copyUp(L.slots+b.second*one,home?home:pick(),one,copyStream)) broken="expert copy";
                }
                queue.eventRecord(run.moved[set],copyStream);
                queue.query(copyStream);
            };
            work(crews[0]);
            queue.eventRecord(run.cleared,stream);
            queue.query(stream);
            for(int c=1;c<(int)crews.size() && c<=DeepRun::LAPS;c++) bring(c);
            for(int c=1;c<(int)crews.size();c++){
                queue.streamWait(stream,run.moved[(c-1)%DeepRun::LAPS],0);
                work(crews[c]);
                queue.eventRecord(run.freed[(c-1)%DeepRun::LAPS],stream);
                queue.query(stream);
                if(c+DeepRun::LAPS<(int)crews.size()) bring(c+DeepRun::LAPS);
            }
            for(int slot=0;slot<run.slotCount;slot++) if(L.owner[slot]>=0 && asked[L.owner[slot]]) L.used[slot]=run.clock+asked[L.owner[slot]];
            // los que se quedaron arriba dejan su lugar de la ram, y si faltan libres salen los que menos piden
            for(int e : L.owner) if(e>=0) L.forget(e);
            int open=(int)std::count(L.lives.begin(),L.lives.end(),-1);
            for(;open<run.gaps;open++){
                int low=-1;
                for(int e : L.lives) if(e>=0 && (low<0 || L.score[e]<L.score[low])) low=e;
                if(low<0) break;
                L.forget(low);
            }
        };
        for(int i=0;ample && i<=40 && broken.empty();i++){
            pieces([&]{
                if(!i){
                    queue.streamSync(stream);
                    open();
                    enter();
                }else{
                    go("deepBlend",H/256,n,256,1,run.parts+(uint64_t)start*USED*H*2,at4(run.shares,USED),at4(run.y,H));
                    go("deepSpread",H/256,n,256,1,at4(run.lanes,4*H),at4(run.y,H),at4(run.coefF,24));
                }
                if(i<40) attend(i);
                else if(speak && start+n==whole){
                    const int all=n;
                    start+=n-1;
                    n=1;
                    ample=false;
                    speech();
                    ample=true;
                    start-=all-1;
                    n=all;
                }
            });
            if(i<40 && broken.empty()) lead(i);
            if(stopGenerating && broken.empty()) broken="generation cancelled";
        }
        if(ample) run.clock+=n+1;
        if(ample && run.guess.ready && broken.empty()){
            const int rows=std::min(whole,128);
            int* spots=(int*)(run.guess.desk+32);
            for(int s=0;s<2;s++) spots[s]=at+whole-rows+s*NemoRun::SMALL;
            queue.copyUp(run.guess.place+192,spots,8,stream);
            ample=false;
            learn(rows,run.guess.taps+(uint64_t)(NemoRun::PIECE_ROWS-rows)*3*H*4,run.guess.place+192);
            ample=true;
            // lo guardado a mitad de la lectura tambien lleva lo del borrador
            for(int k=0;k<2;k++) if(cutKept[k]) queue.copyDown((char*)hostSnapshots[cutSlots[k]]+40ULL*DeepRun::RING*1024,run.ring+40ULL*DeepRun::RING*1024,3ULL*DeepRun::RING*1024,stream);
        }
        // cada tramo va desde los expertos de una capa hasta que la siguiente decide los suyos
        settle();
        bool aidSent=false;
        for(int i=ample?41:0;i<=40 && broken.empty();i++){
            play([&]{
                if(!i) enter();
                else{
                    if(replay) experts(i-1,0,n*USED);
                    if(replay) go("deepAwait",1,1,1,1,run.readySeen);
                    go("deepGather",H/256,n,256,1,run.parts,run.shares,run.y,run.jobs,run.handsSeen,replay?run.readySeen:none);
                    go("deepSpread",H/256,n,256,1,run.lanes,run.y,run.coefF);
                }
                if(i<40) attend(i);
                else{
                    if(speak) speech();
                    if(run.guess.ready) learn(n,run.guess.taps,place);
                }
            });
            // la tarjeta ya sigue con los suyos, mientras la cpu hace los que faltaban
            if(!run.away.empty() || !run.aided.empty()){
                queue.query(stream);
                auto began=std::chrono::steady_clock::now();
                run.helped+=run.away.size()+run.aided.size();
                if(!run.away.empty()) run.work(pool,run.latentHost);
                if(!run.aided.empty()) deepAidLand(i-1,aidSent);
                run.ready->store(1,std::memory_order_release);
                run.handsMs+=since(began);
            }
            if(i==40) break;
            DeepRun::Block& L=run.blocks[i];
            int* wanted=run.idsHost+i*n*USED;
            listen(wanted);
            if(!broken.empty()) break;
            L.age(n);
            for(int k=0;k<n*USED;k++){
                L.score[wanted[k]]++;
                run.count(i,wanted[k],1);
            }
            Job* jobs=(Job*)run.jobsHost+i*n*USED;
            const uint64_t one=L.upBytes+L.downBytes;
            // el que solo esta en el disco se queda en la ram en lugar del que menos piden
            {
                std::vector<char> asked(MANY);
                std::vector<int> missing,quiet;
                for(int k=0;k<n*USED;k++) asked[wanted[k]]=1;
                for(int e=0;e<MANY;e++) if(asked[e] && L.slotOf[e]<0 && !L.find(e) && !(replay && run.aid.where[i*MANY+e])) missing.push_back(e);
                if(!missing.empty()){
                    for(int h=0;h<(int)L.lives.size();h++) if(L.lives[h]>=0 && !asked[L.lives[h]]) quiet.push_back(h);
                    int swaps=(int)std::min(missing.size(),quiet.size());
                    std::partial_sort(quiet.begin(),quiet.begin()+swaps,quiet.end(),[&](int a,int b){return L.score[L.lives[a]]<L.score[L.lives[b]];});
                    settle();
                    queue.streamSync(copyStream);
                    for(int k=0;k<swaps;k++){
                        L.homeOf[L.lives[quiet[k]]]=-1;
                        L.lives[quiet[k]]=missing[k];
                        L.homeOf[missing[k]]=quiet[k];
                    }
                    pool.run(swaps,[&](int k){deepFetch(maps,L,missing[k],L.find(missing[k]));});
                }
            }
            const bool share=replay && hostDotType(L.upType) && hostDotType(L.downType);
            // si no caben todos los que piden estas palabras se hace en varias tandas
            for(int done=0;done<n*USED && broken.empty();){
                run.clock++;
                if(done) queue.streamSync(stream);
                int first=done,sent=0;
                for(;done<n*USED;done++){
                    int e=wanted[done],slot=L.slotOf[e];
                    int weak=slot<0?L.weakest(run.clock):-1;
                    const char* home=slot<0?homeFor(L,e):nullptr;
                    int cold=slot<0?coldest(L):-1;
                    if(share && slot<0 && run.aid.where[i*MANY+e]){
                        run.aided.push_back({e,done/USED,run.handsHost+(size_t)done*H});
                        jobs[done]={0,0,done/USED,done};
                        continue;
                    }
                    if(home && share && (weak<0 || cold<0 || L.score[e]<=L.score[L.owner[cold]]+1)){
                        run.away.push_back({(const uint8_t*)home,&L,done/USED,run.handsHost+(size_t)done*H});
                        jobs[done]={0,0,done/USED,done};
                        continue;
                    }
                    if(slot<0){
                        if((slot=weak)<0) break;
                        leave(L,slot);
                        L.owner[slot]=e;
                        L.slotOf[e]=slot;
                        if(home){
                            queue.copyUp(L.slots+slot*one,home,one,copyStream);
                            L.forget(e);
                        }else{
                            queue.streamSync(copyStream);
                            std::vector<char> made(one);
                            deepFetch(maps,L,e,made.data());
                            cudaLink().copyUp(L.slots+slot*one,made.data(),one);
                        }
                        sent++;
                        run.misses++;
                    }else run.hits++;
                    L.used[slot]=run.clock;
                    jobs[done]={L.slots+slot*one,L.slots+slot*one+L.upBytes,done/USED,done};
                }
                int guests=0;
                if(run.away.size()>2){
                    // suben los que mas palabras piden
                    std::vector<std::pair<int,int>> asks;
                    for(int k=first;k<done;k++) if(!jobs[k].up && !run.aid.where[i*MANY+wanted[k]]){
                        auto it=std::find_if(asks.begin(),asks.end(),[&](auto& a){return a.second==wanted[k];});
                        if(it==asks.end()) asks.push_back({1,wanted[k]});
                        else it->first++;
                    }
                    std::stable_sort(asks.begin(),asks.end(),[](auto& a,auto& b){return a.first>b.first;});
                    guests=std::min<int>(DeepRun::GUESTS,(int)(asks.size()*run.portion+0.5));
                    if(L.loose && guests) pool.run(guests*8,[&](int k){
                        const uint64_t from=one*(k%8)/8,to=one*(k%8+1)/8;
                        memcpy(run.guestHost+k/8*one+from,L.find(asks[k/8].second)+from,to-from);
                    });
                    for(int g=0;g<guests;g++){
                        const int e=asks[g].second;
                        const char* home=L.find(e);
                        queue.copyUp(run.guests+g*one,L.loose?run.guestHost+g*one:home,one,copyStream);
                        for(int k=first;k<done;k++) if(!jobs[k].up && wanted[k]==e) jobs[k]={run.guests+g*one,run.guests+g*one+L.upBytes,k/USED,k};
                        run.away.erase(std::remove_if(run.away.begin(),run.away.end(),[&](const DeepRun::Call& c){return c.at==(const uint8_t*)home;}),run.away.end());
                    }
                    run.visits+=guests;
                }
                run.ready->store(run.away.empty() && run.aided.empty(),std::memory_order_release);
                if(sent || guests){
                    queue.eventRecord(moved[0],copyStream);
                    queue.query(copyStream);
                    queue.streamWait(stream,moved[0],0);
                    // siempre queda un puesto vacio, asi el que sube no espera a que otro baje
                    int cold=coldest(L);
                    if(cold>=0 && std::count(L.owner.begin(),L.owner.end(),-1)==0) leave(L,cold);
                    queue.query(copyStream);
                }
                if(!replay) experts(i,first,done-first);
            }
            if(!run.aided.empty()) aidSent=deepAidLaunch(i,n);
        }
        if(pieceByPiece){
            queue.streamSync(stream);
            static int turns=0;
            for(size_t i=0;i<run.timed.size();i++){
                float ms=0;
                queue.eventElapsed(&ms,run.clocks[i].first,run.clocks[i].second);
                auto& s=run.spent[run.timed[i]];
                s.first+=ms;
                s.second++;
            }
            run.timed.clear();
            if(ample || ++turns%32==0){
                std::vector<std::pair<double,std::string>> all;
                double sum=0;
                for(auto& s : run.spent) {all.push_back({s.second.first,s.first+" x"+std::to_string(s.second.second)});sum+=s.second.first;}
                std::sort(all.rbegin(),all.rend());
                std::cout<<"deep: "<<whole<<" tokens, card busy "<<(int)sum<<" ms:";
                for(size_t i=0;i<std::min<size_t>(all.size(),24);i++) std::cout<<"\n   "<<all[i].first<<" ms "<<all[i].second;
                std::cout<<std::endl;
                run.spent.clear();
            }
        }
        if(measure && replay){
            static int words=0;
            if(++words%32==0){
                std::cout<<"deep: 32 steps, waiting for the card "<<(int)run.waitMs<<" ms, cpu experts "<<(int)run.handsMs<<" ms ("<<run.helped<<"), on the card "<<run.hits<<", sent "<<run.misses<<", passing by "<<run.visits<<", waited for the second card "<<(int)run.aid.waited<<" ms"<<std::endl;
                run.aid.waited=0;
                run.waitMs=run.handsMs=0;
                run.helped=run.hits=run.misses=run.visits=0;
            }
        }
        if(broken.empty() && speak){
            size_t old=result.size(),size=(size_t)many*129280;
            result.resize(old+size);
            if(queue.streamSync(stream) || cudaLink().copyDown(result.data()+old,run.logits,size*4)) broken="the card stopped";
        }
        for(int k=0;k<2;k++) if(broken.empty() && !ample && cutRows[k]==(int)from+n && deepKeep(cutSlots[k],true)) cutKept[k]=true;
    }
    if(!broken.empty()){
        reset();
        problem="DeepSeek failed: "+broken;
        return {};
    }
    return result;
}
