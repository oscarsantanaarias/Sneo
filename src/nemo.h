#pragma once
#include <numeric>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

// nemo: 40 capas con tres canales. 32 capas llevan una memoria de tamano fijo y 8 miran el texto anterior
// los expertos viven en la ram y los mas usados se quedan en la tarjeta
const char* nemoSource = R"(
template<int T> __device__ __forceinline__ float nemoGroup(const u8* block,int g,const int* q,float dx,int total,const GridTables& t){
    if(T!=10) return dotGroupQ8(T,block,g,q,dx,total,t);
    // Q2_K: dos bits por peso, cada 16 pesos llevan su escala y su minimo
    const u8* codes=block+16+(g/4)*32;
    float d=half(word(block+80)),m=half(word(block+82)),sum=0;
    #pragma unroll
    for(int part=0;part<2;part++){
        int dot=0,plain=0;
        #pragma unroll
        for(int i=0;i<4;i++){
            int four=q[part*4+i];
            dot=__dp4a((int)((load32(codes+part*16+4*i)>>(2*(g%4)))&0x03030303u),four,dot);
            plain=__dp4a(0x01010101,four,plain);
        }
        u8 scale=block[2*g+part];
        sum+=d*(scale&15)*dot-m*(scale>>4)*plain;
    }
    return dx*sum;
}

#ifdef NEMO_EXACT
// sin redondear la entrada a 8 bits, para comprobar
template<int T> __device__ float nemoWhole(const u8* block,int g,const float* x,const GridTables& t){
    if(T!=10) return dotGroup(T,block,g,x,t);
    float sum=0;
    for(int i=0;i<32;i++){
        u8 scale=block[2*g+i/16];
        sum+=x[i]*(half(word(block+80))*(scale&15)*((block[16+(g/4)*32+i]>>(2*(g%4)))&3)-half(word(block+82))*(scale>>4));
    }
    return sum;
}
#endif

// las matrices de 6 y 8 bits se reordenan al cargar: primero todos los numeros de la fila y al final sus escalas
// 113: mitad baja, bit alto, escala y minimo de cada 32 y sus dos factores de cada 256
// 118: ocho codigos y sus signos por cada 32 y factor de cada 256
// 114: mitad baja, dos bits altos, escala de cada 16 y factor de cada 256. 108: numeros y factor de cada 32
// R palabras a la vez, los pesos se leen una sola vez para todas
template<int T,int R> __device__ __forceinline__ void nemoSmooth(const u8* line,int cols,const float* x,const i8* packed,const float* scales,int have,float* sum){
    const u32* low=(const u32*)line;
    const u32* high=(const u32*)(line+cols/2);
    const i8* mark=(const i8*)(line+cols/2+cols/4);
    const u16* factor=(const u16*)(T==114?line+cols/2+cols/4+cols/16:line+cols);
    for(int u=threadIdx.x;u<cols/32;u+=32){
#ifdef NEMO_EXACT
        for(int r=0;r<R && r<have;r++) for(int i=0;i<32;i++){
            int m=i/4,k=8*(i%4);
            float v=x[(u64)r*cols+32*u+i];
            if(T==108) sum[r]+=v*((i8)(low[8*u+m]>>k))*half(factor[u]);
            else sum[r]+=v*(int)((((low[4*u+m/2]>>(4*(m%2)+k))&15)|(((high[2*u+m/4]>>(2*(m%4)+k))&3)<<4))-32)*mark[2*u+i/16]*half(factor[u/8]);
        }
        continue;
#endif
        int w[8];
        float d;
        int left=1,right=1;
        if(T==108){
            uint4 a=((const uint4*)low)[2*u],b=((const uint4*)low)[2*u+1];
            w[0]=a.x;w[1]=a.y;w[2]=a.z;w[3]=a.w;w[4]=b.x;w[5]=b.y;w[6]=b.z;w[7]=b.w;
            d=half(factor[u]);
        }else{
            uint4 all=((const uint4*)low)[u];
            uint2 tops=((const uint2*)high)[u];
            u32 lows[4]={all.x,all.y,all.z,all.w};
            #pragma unroll
            for(int i=0;i<8;i++) w[i]=(int)(((lows[i/2]>>(4*(i%2)))&0x0F0F0F0Fu)|(((i<4?tops.x:tops.y)>>(2*(i%4)))&0x03030303u)<<4);
            left=mark[2*u];
            right=mark[2*u+1];
            d=half(factor[u/8]);
        }
        #pragma unroll
        for(int r=0;r<R;r++) if(r<have){
            const int4* from=(const int4*)(packed+(u64)r*cols+32*u);
            int4 a=from[0],b=from[1];
            int q[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w},dot=0,rest=0;
            #pragma unroll
            for(int i=0;i<4;i++){
                dot=__dp4a(w[i],q[i],dot);
                rest=__dp4a(w[4+i],q[4+i],rest);
                if(T!=108){
                    dot=__dp4a((int)0xE0E0E0E0u,q[i],dot);
                    rest=__dp4a((int)0xE0E0E0E0u,q[4+i],rest);
                }
            }
            sum[r]+=scales[(u64)r*(cols/32)+u]*d*(dot*left+rest*right);
        }
    }
}

template<int R> __device__ __forceinline__ void nemoFive(const u8* line,int cols,const float* x,const i8* packed,const float* scales,const int* sums,int have,float* sum){
    const uint4* low=(const uint4*)line;
    const u32* high=(const u32*)(line+cols/2);
    const u8* step=line+cols/2+cols/8;
    const u16* factor=(const u16*)(step+cols/16);
    for(int u=threadIdx.x;u<cols/32;u+=32){
        float d=half(factor[u/8*2])*step[2*u],m=half(factor[u/8*2+1])*step[2*u+1];
        uint4 all=low[u];
        u32 lows[4]={all.x,all.y,all.z,all.w},top=high[u];
#ifdef NEMO_EXACT
        for(int r=0;r<R && r<have;r++) for(int i=0;i<32;i++) sum[r]+=x[(u64)r*cols+32*u+i]*(d*(((lows[i/8]>>(4*(i/4%2)+8*(i%4)))&15)|(((top>>(i/4+8*(i%4)))&1)<<4))-m);
        continue;
#endif
        int w[8];
        #pragma unroll
        for(int i=0;i<8;i++) w[i]=(int)(((lows[i/2]>>(4*(i%2)))&0x0F0F0F0Fu)|(((top>>i)&0x01010101u)<<4));
        #pragma unroll
        for(int r=0;r<R;r++) if(r<have){
            const int4* q=(const int4*)(packed+(u64)r*cols+32*u);
            int4 a=q[0],b=q[1];
            int from[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w},dot=0;
            u64 at=(u64)r*(cols/32)+u;
            #pragma unroll
            for(int i=0;i<8;i++) dot=__dp4a(w[i],from[i],dot);
            sum[r]+=scales[at]*(d*dot-m*sums[at]);
        }
    }
}

__device__ __forceinline__ float nemoThree(const u8* line,int cols,const float* x,const i8* packed,const float* scales,const GridTables& t){
    const uint2* codes=(const uint2*)line;
    const u32* marks=(const u32*)(line+cols/4);
    const u16* factor=(const u16*)(line+cols/4+cols/8);
    float sum=0;
    for(int u=threadIdx.x;u<cols/32;u+=32){
        uint2 code=codes[u];
        u32 mark=marks[u];
        float d=half(factor[u/8])*(0.5f+(mark>>28))*0.5f;
        const int4* q=(const int4*)(packed+32*u);
        int4 a=q[0],b=q[1];
        int from[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w},dot=0;
        float whole=0;
        #pragma unroll
        for(int i=0;i<8;i++){
            u32 c=((i<4?code.x:code.y)>>(8*(i%4)))&255;
            int v=signed4(t.iq3xxs[c],(u32)t.signs[(mark>>(7*(i/2)))&127]>>(4*(i%2)));
#ifdef NEMO_EXACT
            for(int k=0;k<4;k++) whole+=x[32*u+4*i+k]*(i8)(v>>(8*k));
#else
            dot=__dp4a(v,from[i],dot);
#endif
        }
#ifdef NEMO_EXACT
        sum+=d*whole;
#else
        sum+=d*scales[u]*dot;
#endif
    }
    return sum;
}

template<int T,int R> __device__ __forceinline__ void nemoLine(const u8* line,int cols,const float* x,const i8* packed,const float* scales,const int* sums,const GridTables& t,int have,float* sum){
    #pragma unroll
    for(int r=0;r<R;r++) sum[r]=0;
    if(T==113) nemoFive<R>(line,cols,x,packed,scales,sums,have,sum);
    else if(T==118) sum[0]=nemoThree(line,cols,x,packed,scales,t);
    else if(T>100) nemoSmooth<T,R>(line,cols,x,packed,scales,have,sum);
    else if(T==0 || T==30) for(int i=threadIdx.x;i<cols;i+=32){
        float w=T==0?((const float*)line)[i]:__uint_as_float((u32)((const u16*)line)[i]<<16);
        #pragma unroll
        for(int r=0;r<R;r++) if(r<have) sum[r]+=x[(u64)r*cols+i]*w;
    }else{
        const int per=T==10?8:groupsPerBlock(T),bytes=T==10?84:blockBytes(T);
        for(int u=threadIdx.x;u<cols/32;u+=32){
            const u8* block=line+(u64)(u/per)*bytes;
            #pragma unroll
            for(int r=0;r<R;r++) if(r<have){
#ifdef NEMO_EXACT
                sum[r]+=nemoWhole<T>(block,u%per,x+(u64)r*cols+32*u,t);
#else
                const int* from=(const int*)(packed+(u64)r*cols+32*u);
                u64 at=(u64)r*(cols/32)+u;
                int q[8];
                #pragma unroll
                for(int i=0;i<8;i++) q[i]=from[i];
                sum[r]+=nemoGroup<T>(block,u%per,q,scales[at],sums[at],t);
#endif
            }
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++) for(int n=16;n;n>>=1) sum[r]+=__shfl_down_sync(0xffffffff,sum[r],n);
}

__device__ __forceinline__ float nemoBent(float v){
    v=16*tanhf(fmaxf(v,0.f)/16);
    return v*v;
}

struct NemoJob{u64 up,down;int row,at;};

template<int T,int R> __device__ __forceinline__ void nemoMul(const u8* weights,u64 stride,const float* x,const i8* packed,const float* scales,const int* sums,float* out,int rows,int cols,int bend,int count,GridTables t){
    int row=blockIdx.x*8+threadIdx.y,n=blockIdx.y*R;
    if(row>=rows) return;
    u64 at=(u64)cols*n;
    float sum[R];
    nemoLine<T,R>(weights+stride*row,cols,x+at,packed+at,scales+at/32,sums+at/32,t,count-n,sum);
    if(!threadIdx.x) for(int r=0;r<R && n+r<count;r++) out[(u64)rows*(n+r)+row]=bend?nemoBent(sum[r]):sum[r];
}

// un experto por columna de la malla: la subida lee la fila de su palabra, la bajada lee lo que dejo la subida
template<int T> __device__ __forceinline__ void nemoExpert(const NemoJob* jobs,int down,u64 stride,const float* x,const i8* packed,const float* scales,const int* sums,float* out,int rows,int cols,GridTables t){
    int row=blockIdx.x*8+threadIdx.y,n=blockIdx.y;
    if(row>=rows) return;
    NemoJob job=jobs[n];
    if(!job.up) return;   // este lo calcula la cpu
    u64 at=(u64)cols*(down?n:job.row);
    float sum[1];
    nemoLine<T,1>((const u8*)(down?job.down:job.up)+stride*row,cols,x+at,packed+at,scales+at/32,sums+at/32,t,1,sum);
    if(!threadIdx.x) out[(u64)rows*(down?job.at:n)+row]=down?sum[0]:nemoBent(sum[0]);
}

#define NEMO_MUL(T) \
extern "C" __global__ void nemoMul##T(const u8* w,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,int r,int n,int b,int k,GridTables t){nemoMul<T,1>(w,s,x,p,c,m,o,r,n,b,k,t);} \
extern "C" __global__ void nemoMany##T(const u8* w,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,int r,int n,int b,int k,GridTables t){nemoMul<T,8>(w,s,x,p,c,m,o,r,n,b,k,t);}
#define NEMO_TYPE(T) NEMO_MUL(T) \
extern "C" __global__ void nemoExpert##T(const NemoJob* j,int d,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,int r,int n,GridTables t){nemoExpert<T>(j,d,s,x,p,c,m,o,r,n,t);}
NEMO_TYPE(0) NEMO_TYPE(8) NEMO_TYPE(10) NEMO_TYPE(11) NEMO_TYPE(12) NEMO_TYPE(13) NEMO_TYPE(14) NEMO_TYPE(16) NEMO_TYPE(17) NEMO_TYPE(18) NEMO_TYPE(20) NEMO_TYPE(21) NEMO_TYPE(22) NEMO_TYPE(23) NEMO_TYPE(30) NEMO_TYPE(39)
NEMO_MUL(108) NEMO_MUL(113) NEMO_MUL(114)
#define NEMO_FOUR(T) extern "C" __global__ void nemoFour##T(const u8* w,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,int r,int n,int b,int k,GridTables t){nemoMul<T,4>(w,s,x,p,c,m,o,r,n,b,k,t);}
NEMO_FOUR(108) NEMO_FOUR(113) NEMO_FOUR(114)
extern "C" __global__ void nemoExpert118(const NemoJob* j,int d,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,int r,int n,GridTables t){nemoExpert<118>(j,d,s,x,p,c,m,o,r,n,t);}

__device__ __forceinline__ float nemoSum(float* share,float v){
    for(int n=16;n;n>>=1) v+=__shfl_down_sync(0xffffffff,v,n);
    if(!(threadIdx.x&31)) share[threadIdx.x/32]=v;
    __syncthreads();
    v=0;
    for(int i=0;i<8;i++) v+=share[i];
    __syncthreads();
    return v;
}

struct NemoLeaf{u64 weights,stride,out;int rows,type,start,pad;};

// varias matrices que leen la misma entrada en una sola llamada
template<int R> __device__ __forceinline__ void nemoAll(const NemoLeaf* leaves,const float* x,const i8* packed,const float* scales,const int* sums,int cols,int count,const GridTables& t){
    int b=blockIdx.x,n=blockIdx.y*R,have=count-n;
    while(b>=leaves->start+(leaves->rows+7)/8) leaves++;
    NemoLeaf m=*leaves;
    int row=(b-m.start)*8+threadIdx.y;
    if(row>=m.rows) return;
    const u8* line=(const u8*)m.weights+m.stride*row;
    u64 at=(u64)cols*n;
    x+=at;packed+=at;scales+=at/32;sums+=at/32;
    float sum[R];
    if(m.type==114) nemoLine<114,R>(line,cols,x,packed,scales,sums,t,have,sum);
    else if(m.type==108) nemoLine<108,R>(line,cols,x,packed,scales,sums,t,have,sum);
    else if(m.type==30) nemoLine<30,R>(line,cols,x,packed,scales,sums,t,have,sum);
    else nemoLine<0,R>(line,cols,x,packed,scales,sums,t,have,sum);
    if(!threadIdx.x) for(int r=0;r<R && r<have;r++) ((float*)m.out)[(u64)m.rows*(n+r)+row]=sum[r];
}
extern "C" __global__ void nemoFan(const NemoLeaf* l,const float* x,const i8* p,const float* c,const int* m,int n,int k,GridTables t){nemoAll<1>(l,x,p,c,m,n,k,t);}
extern "C" __global__ void nemoFans(const NemoLeaf* l,const float* x,const i8* p,const float* c,const int* m,int n,int k,GridTables t){nemoAll<8>(l,x,p,c,m,n,k,t);}

extern "C" __global__ void nemoFew(const NemoLeaf* l,const float* x,const i8* p,const float* c,const int* m,int n,int k,GridTables t){nemoAll<4>(l,x,p,c,m,n,k,t);}

// deja listos en 8 bits los 32 numeros que tiene este grupo de hilos, at es el lugar del primero
__device__ __forceinline__ void nemoTight(float v,u64 at,i8* packed,float* scales,int* sums){
    int lane=threadIdx.x&31;
    float peak=fabsf(v);
    for(int n=16;n;n>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,n));
    float d=peak/127;
    int q=d>0?__float2int_rn(v/d):0,sum=q;
    packed[at+lane]=(i8)q;
    for(int n=16;n;n>>=1) sum+=__shfl_xor_sync(0xffffffff,sum,n);
    if(!lane){scales[at/32]=d;sums[at/32]=sum;}
}

// junta los tres canales y normaliza
extern "C" __global__ void nemoRead(const float* lanes,float a,float b,float c,const float* gain,float* out,i8* packed,float* scales,int* sums){
    __shared__ float share[256];
    const float* x=lanes+(u64)blockIdx.x*9216;
    out+=(u64)blockIdx.x*3072;
    float v[12],sum=0;
    for(int i=0;i<12;i++){
        int j=i*256+threadIdx.x;
        v[i]=a*x[j]+b*x[3072+j]+c*x[6144+j];
        sum+=v[i]*v[i];
    }
    float r=1/sqrtf(nemoSum(share,sum)/3072+1e-5f);
    for(int i=0;i<12;i++){
        float y=v[i]*r*gain[i*256+threadIdx.x];
        out[i*256+threadIdx.x]=y;
        nemoTight(y,(u64)blockIdx.x*3072+i*256+(threadIdx.x&~31),packed,scales,sums);
    }
}

// lo que diria el modelo si terminara en esta capa, para el borrador
extern "C" __global__ void nemoTap(const float* lanes,const float* y,const float* extra,float3 keep,float3 put,float3 take,float* out,int slot){
    __shared__ float share[8];
    u64 r=blockIdx.x;
    lanes+=r*9216;
    float v[12],sum=0;
    for(int i=0;i<12;i++){
        int j=i*256+threadIdx.x;
        float add=y[r*3072+j]+(extra?extra[r*3072+j]:0);
        v[i]=take.x*(keep.x*lanes[j]+put.x*add)+take.y*(keep.y*lanes[3072+j]+put.y*add)+take.z*(keep.z*lanes[6144+j]+put.z*add);
        sum+=v[i]*v[i];
    }
    float n=1/sqrtf(nemoSum(share,sum)/3072+1e-5f);
    for(int i=0;i<12;i++) out[(r*5+slot)*3072+i*256+threadIdx.x]=v[i]*n;
}

// escribe lo que salio de una parte y de una vez lee la entrada de la siguiente
extern "C" __global__ void nemoTurn(float* lanes,const float* y,const float* extra,float3 keep,float3 put,float3 take,const float* gain,float* out,i8* packed,float* scales,int* sums){
    __shared__ float share[8];
    u64 r=blockIdx.x;
    lanes+=r*9216;
    float v[12],sum=0;
    for(int i=0;i<12;i++){
        int j=i*256+threadIdx.x;
        float add=y[r*3072+j]+(extra?extra[r*3072+j]:0);
        float a=keep.x*lanes[j]+put.x*add,b=keep.y*lanes[3072+j]+put.y*add,c=keep.z*lanes[6144+j]+put.z*add;
        lanes[j]=a;lanes[3072+j]=b;lanes[6144+j]=c;
        v[i]=take.x*a+take.y*b+take.z*c;
        sum+=v[i]*v[i];
    }
    float n=1/sqrtf(nemoSum(share,sum)/3072+1e-5f);
    for(int i=0;i<12;i++){
        float o=v[i]*n*gain[i*256+threadIdx.x];
        out[r*3072+i*256+threadIdx.x]=o;
        nemoTight(o,r*3072+i*256+(threadIdx.x&~31),packed,scales,sums);
    }
}

// las palabras entran por los tres canales iguales
extern "C" __global__ void nemoEnter(const float* words,float* lanes){
    int j=blockIdx.x*256+threadIdx.x;
    for(int h=0;h<3;h++) lanes[(blockIdx.y*3+h)*3072+j]=words[blockIdx.y*3072+j];
}

// los diez expertos de cada palabra, ordenados por nota mas preferencia, y su peso ya repartido
extern "C" __global__ void nemoRoute(const float* scores,const float* bias,int* ids,float* shares,const float* latent,float* told){
    __shared__ float rank[512];
    __shared__ int who[512];
    int t=threadIdx.x,r=blockIdx.x;
    float score=1/(1+expf(-scores[r*512+t])),key=score+bias[t];
    int wanted[10];
    float got[10],sum=0;
    for(int k=0;k<10;k++){
        rank[t]=key;who[t]=t;
        __syncthreads();
        for(int n=256;n;n>>=1){
            if(t<n && (rank[t+n]>rank[t] || (rank[t+n]==rank[t] && who[t+n]<who[t]))){rank[t]=rank[t+n];who[t]=who[t+n];}
            __syncthreads();
        }
        int best=who[0];
        if(!t){
            wanted[k]=best;
            got[k]=1/(1+expf(-scores[r*512+best]));
            sum+=got[k];
        }
        if(t==best) key=-1e30f;
        __syncthreads();
    }
    // la cpu recibe la entrada antes que los nombres, asi al ver los nombres ya puede trabajar
    if(told){
        for(int i=t;i<768;i+=512) told[r*768+i]=latent[r*768+i];
        __threadfence_system();
        __syncthreads();
    }
    // ids vive en la ram: la cpu los ve en cuanto se escriben
    if(!t) for(int k=0;k<10;k++){
        shares[r*10+k]=got[k]*3.16f/fmaxf(sum,1e-10f);
        ids[r*10+k]=wanted[k];
    }
}

// trae de la ram que expertos tocan y deja lista su entrada
extern "C" __global__ void nemoCall(const NemoJob* host,NemoJob* jobs,int count,const float* x,int groups,i8* packed,float* scales,int* sums){
    int at=blockIdx.x*256+threadIdx.x;
    if(at<count) jobs[at]=host[at];
    if(at/32<groups) nemoTight(x[at],at&~31,packed,scales,sums);
}

extern "C" __global__ void nemoGather(const float* parts,const float* shares,const float* gain,float* out,i8* packed,float* scales,int* sums,const NemoJob* jobs,const volatile float* hands,const volatile int* ready){
    __shared__ float share[256];
    int r=blockIdx.x;
    float v[3]={0,0,0},sum=0;
    // las filas que hizo la cpu se leen de la ram cuando avisa que estan
    if(ready) while(!*ready);
    __threadfence_system();
    for(int i=0;i<3;i++){
        for(int k=0;k<10;k++){
            u64 at=(u64)(r*10+k)*768+i*256+threadIdx.x;
            v[i]+=shares[r*10+k]*(ready && !jobs[r*10+k].up?hands[at]:parts[at]);
        }
        sum+=v[i]*v[i];
    }
    float n=1/sqrtf(nemoSum(share,sum)/768+1e-5f);
    for(int i=0;i<3;i++){
        float y=v[i]*n*gain[i*256+threadIdx.x];
        out[r*768+i*256+threadIdx.x]=y;
        nemoTight(y,(u64)r*768+i*256+(threadIdx.x&~31),packed,scales,sums);
    }
}

// cada canal mezcla su valor con los tres anteriores, past guarda esos tres para la proxima vez
extern "C" __global__ void nemoConv(const float* q,const float* k,const float* v,const float* conv,float* past,float* out,int n,float* trail,u64 leap){
    int c=blockIdx.x*256+threadIdx.x;
    float a=past[3*c],b=past[3*c+1],d=past[3*c+2];
    const float* w=conv+4*c;
    for(int r=0;r<n;r++){
        float x=c<3072?q[r*3072+c]:c<12288?k[r*9216+c-3072]:v[r*4608+c-12288];
        float y=a*w[0]+b*w[1]+d*w[2]+x*w[3];
        out[(u64)r*16896+c]=y/(1+expf(-y));
        a=b;b=d;d=x;
        if(trail && r<n-1){
            float* to=trail+r*leap+3*c;
            to[0]=a;to[1]=b;to[2]=d;
        }
    }
    past[3*c]=a;past[3*c+1]=b;past[3*c+2]=d;
}

extern "C" __global__ void nemoUnit(float* mixed){
    float* x=mixed+(u64)blockIdx.y*16896+(blockIdx.x*8+threadIdx.y)*128+threadIdx.x;
    float sum=0;
    for(int i=0;i<128;i+=32) sum+=x[i]*x[i];
    for(int n=16;n;n>>=1) sum+=__shfl_xor_sync(0xffffffff,sum,n);
    float r=1/sqrtf(sum+1e-6f);
    for(int i=0;i<128;i+=32) x[i]*=r;
}

// la memoria: olvida un poco, corrige tres veces y responde. Una fila de 128 numeros por salida
extern "C" __global__ void nemoRemember(float* memory,const float* mixed,const float* alpha,const float* beta,const float* a,const float* dt,float* out,int n,float* trail,u64 leap){
    int row=blockIdx.x*8+threadIdx.y,h=row/64,j=row%64,t=threadIdx.x;
    float* home=memory+row*128+t;
    float p[4]={home[0],home[32],home[64],home[96]};
    for(int r=0;r<n;r++){
        const float* m=mixed+(u64)r*16896;
        float s=alpha[r*24+h]+dt[h];
        float decay=expf(a[h]*(fmaxf(s,0.f)+log1pf(expf(-fabsf(s)))));
        for(int i=0;i<4;i++) p[i]*=decay;
        for(int step=0;step<3;step++){
            const float* key=m+3072+(step*24+h)*128+t;
            float k[4]={key[0],key[32],key[64],key[96]},dot=0;
            for(int i=0;i<4;i++) dot+=p[i]*k[i];
            for(int w=16;w;w>>=1) dot+=__shfl_xor_sync(0xffffffff,dot,w);
            float delta=(m[12288+(step*24+h)*64+j]-dot)/(1+expf(-beta[r*72+step*24+h]));
            for(int i=0;i<4;i++) p[i]+=delta*k[i];
        }
        const float* ask=m+h*128+t;
        float dot=p[0]*ask[0]+p[1]*ask[32]+p[2]*ask[64]+p[3]*ask[96];
        for(int w=16;w;w>>=1) dot+=__shfl_down_sync(0xffffffff,dot,w);
        if(!t) out[r*1536+row]=dot;
        // al comprobar un borrador se guarda como quedo tras cada palabra, para volver a la ultima buena
        if(trail && r<n-1) for(int i=0;i<4;i++) trail[r*leap+row*128+t+i*32]=p[i];
    }
    for(int i=0;i<4;i++) home[i*32]=p[i];
}

extern "C" __global__ void nemoGate(const float* gate,float* out,const float* gain,i8* packed,float* scales,int* sums){
    int at=(blockIdx.x*4+threadIdx.y)*64+threadIdx.x;
    const float* g=gate+blockIdx.y*1536+at;
    float* o=out+blockIdx.y*1536+at;
    float a=o[0]*g[0]/(1+expf(-g[0]))/sqrtf(128.f),b=o[32]*g[32]/(1+expf(-g[32]))/sqrtf(128.f),sum=a*a+b*b;
    for(int n=16;n;n>>=1) sum+=__shfl_xor_sync(0xffffffff,sum,n);
    float r=1/sqrtf(sum/64+1e-5f);
    o[0]=a*r*gain[at];
    o[32]=b*r*gain[at+32];
    u64 first=(u64)blockIdx.y*1536+at-threadIdx.x;
    nemoTight(o[0],first,packed,scales,sums);
    nemoTight(o[32],first+32,packed,scales,sums);
}

__device__ __forceinline__ u16 nemoHalf(float v){
    u16 r;
    asm("cvt.rn.f16.f32 %0, %1;":"=h"(r):"f"(v));
    return r;
}

extern "C" __global__ void nemoStore(const float* k,const float* v,u16* cells,const int* place){
    int at=*place;
    u16* c=cells+(u64)(at+blockIdx.x)*512+threadIdx.x;
    c[0]=nemoHalf(k[blockIdx.x*256+threadIdx.x]);
    c[256]=nemoHalf(v[blockIdx.x*256+threadIdx.x]);
}

// normaliza quitando la media: 128 numeros de la marca de cada palabra o 3072 de la pregunta
extern "C" __global__ void nemoCenter(const float* x,const float* gain,const float* bias,int width,float* out,u16* marks,const int* place){
    int at=*place;
    __shared__ float share[256];
    int r=blockIdx.x,t=threadIdx.x;
    x+=(u64)r*width;
    float sum=0;
    for(int i=t;i<width;i+=256) sum+=x[i];
    float mean=nemoSum(share,sum)/width;
    sum=0;
    for(int i=t;i<width;i+=256) sum+=(x[i]-mean)*(x[i]-mean);
    float n=1/sqrtf(nemoSum(share,sum)/width+1e-6f);
    for(int i=t;i<width;i+=256){
        float v=(x[i]-mean)*n*gain[i]+bias[i];
        if(marks) marks[(u64)(at+r)*128+i]=nemoHalf(v);
        else out[(u64)r*width+i]=v;
    }
}

// nota de cada palabra anterior para saber cuales mirar
extern "C" __global__ void nemoScan(const float* ask,const float* lift,const u16* marks,const int* place,float* scores,int room){
    int at=*place;
    int c=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
    if(c>at+r) return;
    const u16* m=marks+(u64)c*128;
    float dot[4]={0,0,0,0};
    for(int i=0;i<128;i++){
        float v=half(m[i]);
        for(int h=0;h<4;h++) dot[h]+=v*ask[r*512+h*128+i];
    }
    float sum=0;
    for(int h=0;h<4;h++) sum+=fmaxf(dot[h],0.f)*lift[r*4+h]/sqrtf(512.f);
    scores[(u64)r*room+c]=sum;
}

__device__ __forceinline__ u32 nemoKey(float v){
    u32 k=__float_as_uint(v+0.f);
    return k>>31?~k:k|0x80000000u;
}

// cuantos hilos antes que este levantaron la mano, en count[32] queda el total
__device__ __forceinline__ int nemoBefore(int in,int* count){
    int lane=threadIdx.x&31,w=threadIdx.x/32,v=in;
    for(int n=1;n<32;n*=2){
        int up=__shfl_up_sync(0xffffffff,v,n);
        if(lane>=n) v+=up;
    }
    if(lane==31) count[w]=v;
    __syncthreads();
    int before=0,all=0;
    for(int i=0;i<32;i++){
        if(i==w) before=all;
        all+=count[i];
    }
    __syncthreads();
    if(!threadIdx.x) count[32]=all;
    __syncthreads();
    return before+v-in;
}

// las 2048 mejores: busca la nota de corte por partes y entre iguales gana la mas antigua
__device__ __forceinline__ void nemoBest(const float* scores,int count,int keep,int* list){
    __shared__ int bins[2048],piles[32],left;
    __shared__ u32 cut;
    int t=threadIdx.x;
    if(count<=keep){
        for(int c=t;c<count;c+=1024) list[c]=c;
        return;
    }
    if(!t){cut=0;left=keep;}
    __syncthreads();
    for(int step=0,shift=21;step<3;step++){
        int bits=step<2?11:10;
        for(int i=t;i<2048;i+=1024) bins[i]=0;
        __syncthreads();
        u32 front=cut;
        for(int c=t;c<count;c+=1024){
            u32 k=nemoKey(scores[c]);
            if(!step || (k>>(shift+bits))==front) atomicAdd(&bins[(k>>shift)&((1<<bits)-1)],1);
        }
        __syncthreads();
        // primero de 64 en 64, uno por uno se iba la mitad del tiempo
        if(t<32){
            int all=0;
            for(int i=0;i<64;i++) all+=bins[t*64+i];
            piles[t]=all;
        }
        __syncthreads();
        if(!t){
            int p=31;
            while(p>0 && piles[p]<left) left-=piles[p--];
            int b=p*64+63;
            while(b>0 && bins[b]<left) left-=bins[b--];
            cut=(cut<<bits)|b;
        }
        __syncthreads();
        shift=step?0:10;
    }
    // quedan siempre en el mismo orden, asi repetir la cuenta da lo mismo
    u32 edge=cut;
    int spare=left,done=0,ties=0;
    __syncthreads();
    for(int c=t;c<((count+1023)&~1023);c+=1024){
        u32 k=c<count?nemoKey(scores[c]):0;
        int tie=c<count && k==edge,tied=nemoBefore(tie,bins);
        int all=bins[32];
        __syncthreads();
        int in=c<count && (k>edge || (tie && ties+tied<spare)),spot=nemoBefore(in,bins);
        if(in) list[done+spot]=c;
        done+=bins[32];
        ties+=all;
        __syncthreads();
    }
}
extern "C" __global__ void nemoPick(const float* scores,const int* place,int room,int* list){
    int r=blockIdx.x;
    nemoBest(scores+(u64)r*room,*place+r+1,2048,list+r*2048);
}

// cada cabeza reparte sus 2048 palabras en 16 partes, cada parte deja su suma, su peso y su nota mas alta
extern "C" __global__ void nemoLook(const float* ask,const u16* cells,const int* list,const int* place,float* parts){
    __shared__ float share[256],score[128];
    int t=threadIdx.x,r=blockIdx.y,h=blockIdx.x%16,p=blockIdx.x/16,count=min(*place+r+1,2048);
    int have=min(count-p*128,128),i=t&127,side=(t>>7)*128;
    float* to=parts+((u64)r*256+blockIdx.x)*258;
    if(have<=0){
        if(!t){to[256]=0;to[257]=-1e30f;}
        return;
    }
    int* cell=(int*)score;
    if(t<have) cell[t]=list?list[r*2048+p*128+t]:p*128+t;
    __syncthreads();
    float dot=0;
    if(i<have){
        const uint4* k=(const uint4*)(cells+(u64)cell[i]*512+side);
        const float* q=ask+r*4096+h*256+side;
        for(int d=0;d<16;d++){
            uint4 w=k[d];
            u32 v[4]={w.x,w.y,w.z,w.w};
            #pragma unroll
            for(int j=0;j<4;j++) dot+=q[8*d+2*j]*half((u16)v[j])+q[8*d+2*j+1]*half((u16)(v[j]>>16));
        }
    }
    share[t]=dot;
    __syncthreads();
    float mine=t<128 && t<have?(share[t]+share[t+128])/16:-1e30f,peak=mine;
    int at=t<have?cell[t]:0;
    __syncthreads();
    share[t]=mine;
    __syncthreads();
    for(int n=64;n;n>>=1){
        if(t<n) share[t]=fmaxf(share[t],share[t+n]);
        __syncthreads();
    }
    peak=share[0];
    __syncthreads();
    int where=t<have?at:0;
    share[t<128?t:128+(t&127)]=t<128?__int_as_float(where):0;
    if(t<128) score[t]=t<have?expf(mine-peak):0;
    __syncthreads();
    float v=0,sum=0;
    for(int n=0;n<have;n++){
        float s=score[n];
        sum+=s;
        v+=s*half(cells[(u64)__float_as_int(share[n])*512+256+t]);
    }
    to[t]=v;
    if(!t){to[256]=sum;to[257]=peak;}
}

extern "C" __global__ void nemoBlend(const float* parts,float* out,i8* packed,float* scales,int* sums){
    int t=threadIdx.x,r=blockIdx.y,h=blockIdx.x;
    parts+=((u64)r*256+h)*258;
    float peak=-1e30f,v=0,sum=0;
    for(int p=0;p<16;p++) peak=fmaxf(peak,parts[p*16*258+257]);
    for(int p=0;p<16;p++){
        const float* from=parts+p*16*258;
        if(from[256]<=0) continue;
        float w=expf(from[257]-peak);
        v+=w*from[t];
        sum+=w*from[256];
    }
    v/=sum;
    out[r*4096+h*256+t]=v;
    nemoTight(v,(u64)r*4096+h*256+(t&~31),packed,scales,sums);
}
)";

// lectura de textos largos: cada peso se abre una vez a media precision y sirve para 64 palabras
const char* nemoWideSource = R"(
// w son 32 pesos de 8 bits con signo, cada mitad con su escala y su resta
template<int T> __device__ __forceinline__ void nemoOpen(const u8* line,int cols,int u,int* w,float2& scale,float2& less,const GridTables& t){
    less=make_float2(0,0);
    if(T==108){
        uint4 a=((const uint4*)line)[2*u],b=((const uint4*)line)[2*u+1];
        w[0]=a.x;w[1]=a.y;w[2]=a.z;w[3]=a.w;w[4]=b.x;w[5]=b.y;w[6]=b.z;w[7]=b.w;
        scale.x=scale.y=half(((const u16*)(line+cols))[u]);
    }else if(T==113 || T==114){
        uint4 all=((const uint4*)line)[u];
        u32 lows[4]={all.x,all.y,all.z,all.w};
        uint2 top=make_uint2(0,0);
        if(T==113) top.x=((const u32*)(line+cols/2))[u];
        else top=((const uint2*)(line+cols/2))[u];
        #pragma unroll
        for(int i=0;i<8;i++){
            u32 v=(lows[i/2]>>(4*(i%2)))&0x0F0F0F0Fu;
            if(T==113) w[i]=(int)(v|(((top.x>>i)&0x01010101u)<<4));
            else w[i]=(int)__vsub4(v|((((i<4?top.x:top.y)>>(2*(i%4)))&0x03030303u)<<4),0x20202020u);
        }
        if(T==113){
            const u8* step=line+cols/2+cols/8;
            const u16* factor=(const u16*)(step+cols/16);
            scale.x=scale.y=half(factor[u/8*2])*step[2*u];
            less.x=less.y=half(factor[u/8*2+1])*step[2*u+1];
        }else{
            const i8* mark=(const i8*)(line+cols/2+cols/4);
            float d=half(((const u16*)(mark+cols/16))[u/8]);
            scale=make_float2(d*mark[2*u],d*mark[2*u+1]);
        }
    }else if(T==118){
        uint2 code=((const uint2*)line)[u];
        u32 mark=((const u32*)(line+cols/4))[u];
        #pragma unroll
        for(int i=0;i<8;i++) w[i]=signed4(t.iq3xxs[((i<4?code.x:code.y)>>(8*(i%4)))&255],(u32)t.signs[(mark>>(7*(i/2)))&127]>>(4*(i%2)));
        scale.x=scale.y=half(((const u16*)(line+cols/4+cols/8))[u/8])*(0.5f+(mark>>28))*0.5f;
    }else if(T==10){
        const u8* block=line+(u64)(u/8)*84;
        int g=u%8;
        #pragma unroll
        for(int i=0;i<8;i++) w[i]=(int)((load32(block+16+(g/4)*32+4*i)>>(2*(g%4)))&0x03030303u);
        float d=half(word(block+80)),m=half(word(block+82));
        scale=make_float2(d*(block[2*g]&15),d*(block[2*g+1]&15));
        less=make_float2(m*(block[2*g]>>4),m*(block[2*g+1]>>4));
    }else if(T==41){
        // un bit por peso: 1 suma y 0 resta
        const u8* block=line+(u64)(u/4)*18;
        u32 bits=load32(block+2+4*(u%4));
        #pragma unroll
        for(int i=0;i<8;i++) w[i]=(int)__vsub4(((((bits>>(4*i))&15u)*0x204081u)&0x01010101u)<<1,0x01010101u);
        scale.x=scale.y=half(word(block));
    }else{
        const int per=groupsPerBlock(T);
        unpackGroup(T,line+(u64)(u/per)*blockBytes(T),u%per,w,scale.x,scale.y,less.x,t);
        less.y=less.x;
    }
}

__device__ __forceinline__ u32 nemoPair(float a,float b){
    a=fminf(fmaxf(a,-65504.f),65504.f);
    b=fminf(fmaxf(b,-65504.f),65504.f);
    return (u32)nemoHalf(a)|((u32)nemoHalf(b)<<16);
}

// dos numeros de 0 a 255 escritos encima de 1024 en media precision: quita 1152, multiplica y suma
__device__ __forceinline__ u32 nemoTwo(u32 v,u32 scale,u32 more){
    u32 r;
    asm("add.rn.f16x2 %0, %1, %2;":"=r"(r):"r"(v),"r"(0xE480E480u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;":"=r"(r):"r"(r),"r"(scale),"r"(more));
    return r;
}

extern "C" __global__ void nemoNarrow(const float* x,u32* out,int pairs){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<pairs) out[i]=nemoPair(x[2*i],x[2*i+1]);
}

struct NemoTile{u64 weights;int first,have;};
// mode 0: matriz normal, 1: matriz con su curva, 2: subida de expertos, 3: bajada de expertos, 4 y 5: igual pero sin curva y todo en media precision
struct NemoTask{u64 weights,stride;const u32* x;const NemoTile* tiles;const int *rowOf,*homeOf;void* out;int rows,cols,mode,count,from;};

// filas de 128 bytes, cada una empieza en otro sitio para que los hilos no choquen al leer
__device__ __forceinline__ int nemoSpot(int row,int cell){return row*128+(((cell^row)&7)<<4);}

// un bloque hace 128 filas por 64 palabras: 8 grupos de 32 filas por 32 palabras
template<int T> __device__ __forceinline__ void nemoWide(const NemoTask& job,const GridTables& t){
    __shared__ __align__(16) u8 room[192*128];
    int tid=threadIdx.x,warp=tid/32,gid=(tid&31)/4,tig=tid&3,own=tid/2,rows=job.rows,cols=job.cols;
    int base=blockIdx.x*128,mineRow=warp/2*32,mineWord=warp%2*32;
    NemoTile tile;
    if(job.mode>1) tile=job.tiles[blockIdx.y];
    else{
        tile.weights=job.weights;
        tile.first=blockIdx.y*64;
        tile.have=min(64,job.count-tile.first);
    }
    const u8* line=(const u8*)tile.weights+(job.mode>1?job.weights:0)+job.stride*(base+own);
    bool real=base+own<rows,asks=own<tile.have;
    u64 word=0;
    if(asks) word=job.mode==2 || job.mode==4?job.rowOf[tile.first+own]:tile.first-(job.mode==3 || job.mode==5?job.from:0)+own;
    const u32* source=job.x+word*(cols/2);
    float sum[2][4][4];
    #pragma unroll
    for(int i=0;i<32;i++) sum[i/16][i/4%4][i%4]=0;
    for(int k=0;k<cols;k+=64){
        int u=k/32+(tid&1);
        u32 pairs[16];
        #pragma unroll
        for(int i=0;i<16;i++) pairs[i]=0;
        if(real && (T==0 || T==30)){
            #pragma unroll
            for(int i=0;i<16;i++){
                if(T==0) pairs[i]=nemoPair(((const float*)line)[32*u+2*i]*16,((const float*)line)[32*u+2*i+1]*16);
                else{
                    u32 two=((const u32*)line)[16*u+i];
                    pairs[i]=nemoPair(__uint_as_float(two<<16)*16,__uint_as_float(two&0xFFFF0000u)*16);
                }
            }
        }else if(real){
            int w[8];
            float2 scale,less;
            nemoOpen<T>(line,cols,u,w,scale,less,t);
            u32 d[2]={nemoPair(scale.x*16,scale.x*16),nemoPair(scale.y*16,scale.y*16)};
            u32 m[2]={nemoPair(less.x*-16,less.x*-16),nemoPair(less.y*-16,less.y*-16)};
            #pragma unroll
            for(int i=0;i<8;i++){
                u32 v=(u32)w[i]^0x80808080u;
                pairs[2*i]=nemoTwo(__byte_perm(v,0x64,0x4140),d[i/4],m[i/4]);
                pairs[2*i+1]=nemoTwo(__byte_perm(v,0x64,0x4342),d[i/4],m[i/4]);
            }
        }
        #pragma unroll
        for(int c=0;c<4;c++) *(uint4*)(room+nemoSpot(own,4*(tid&1)+c))=make_uint4(pairs[4*c],pairs[4*c+1],pairs[4*c+2],pairs[4*c+3]);
        if(own<64){
            #pragma unroll
            for(int c=0;c<4;c++) *(uint4*)(room+nemoSpot(128+own,4*(tid&1)+c))=asks?((const uint4*)(source+16*u))[c]:make_uint4(0,0,0,0);
        }
        __syncthreads();
        u32 part[2][4][2];
        #pragma unroll
        for(int i=0;i<16;i++) part[i/8][i/2%4][i%2]=0;
        #pragma unroll
        for(int step=0;step<4;step++){
            const u8 *a0=room+mineRow*128+nemoSpot(gid,2*step)+4*tig,*a1=room+mineRow*128+nemoSpot(gid,2*step+1)+4*tig;
            const u8 *b0=room+(128+mineWord)*128+nemoSpot(gid,2*step)+4*tig,*b1=room+(128+mineWord)*128+nemoSpot(gid,2*step+1)+4*tig;
            u32 b[4][2];
            #pragma unroll
            for(int j=0;j<4;j++){
                b[j][0]=*(const u32*)(b0+j*1024);
                b[j][1]=*(const u32*)(b1+j*1024);
            }
            #pragma unroll
            for(int i=0;i<2;i++){
                u32 a[4]={*(const u32*)(a0+i*2048),*(const u32*)(a0+i*2048+1024),*(const u32*)(a1+i*2048),*(const u32*)(a1+i*2048+1024)};
                #pragma unroll
                for(int j=0;j<4;j++) if(mineWord+8*j<tile.have)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};":"+r"(part[i][j][0]),"+r"(part[i][j][1]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[j][0]),"r"(b[j][1]));
            }
        }
        // solo cuatro sumas seguidas en media precision, el total va en 32 bits
        #pragma unroll
        for(int i=0;i<16;i++){
            u32 two=part[i/8][i/2%4][i%2];
            sum[i/8][i/2%4][2*(i%2)]+=half((u16)two);
            sum[i/8][i/2%4][2*(i%2)+1]+=half((u16)(two>>16));
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<32;i++){
        int row=base+mineRow+i/16*16+(i%4/2)*8+gid,at=mineWord+i/4%4*8+2*tig+i%2;
        if(row>=rows || at>=tile.have) continue;
        // los pesos entran 16 veces mas grandes, los muy chicos pierden cifras en media precision
        float v=sum[i/16][i/4%4][i%4]/16;
        if(job.mode==1 || job.mode==2) v=nemoBent(v);
        if(job.mode==2 || job.mode==4) ((u16*)job.out)[(u64)(tile.first-job.from+at)*rows+row]=nemoHalf(v);
        else if(job.mode==5) ((u16*)job.out)[(u64)job.homeOf[tile.first+at]*rows+row]=nemoHalf(v);
        else ((float*)job.out)[(u64)(job.mode==3?job.homeOf[tile.first+at]:tile.first+at)*rows+row]=v;
    }
}
#define NEMO_WIDE(T) extern "C" __global__ void __launch_bounds__(256,3) nemoWide##T(NemoTask job,GridTables t){nemoWide<T>(job,t);}
NEMO_WIDE(0) NEMO_WIDE(30) NEMO_WIDE(8) NEMO_WIDE(10) NEMO_WIDE(11) NEMO_WIDE(12) NEMO_WIDE(13) NEMO_WIDE(14) NEMO_WIDE(16) NEMO_WIDE(17) NEMO_WIDE(18) NEMO_WIDE(20) NEMO_WIDE(21) NEMO_WIDE(22) NEMO_WIDE(23) NEMO_WIDE(39)
NEMO_WIDE(108) NEMO_WIDE(113) NEMO_WIDE(114) NEMO_WIDE(118)
)";

struct NemoRun {
    // las palabras que entran juntas: de LEAST en adelante se lee por el camino ancho
    static constexpr int BATCH = 8192, PIECE_ROWS = 512, SMALL = 64, CROWD = 4096, SETS = 6;
    bool wide = false;
    int least = SMALL + 1;
    int batch = BATCH;   // en una tarjeta chica entran menos juntas y queda sitio para expertos
    // lo de cada tanda en la mesa: la lista de trozos, y de cada pedido su palabra y su sitio
    static uint64_t desk(uint64_t words) { return std::max<uint64_t>(SMALL * 240, (words * 10 / 64 + 512) * 16 + words * 80); }
    static constexpr int LAND = 48;
    char* landing = nullptr;   // donde caen los expertos que se leen del disco antes de subir
    std::vector<std::unique_ptr<char[]>> loose;   // ram sin fijar, cuando windows ya no deja fijar mas
    uint64_t narrow = 0, thin = 0;   // la entrada en media precision, y la de los expertos aparte
    void* moved[SETS] = {};
    void* freed[SETS] = {};
    void* cleared = nullptr;
    // cuantas veces se pidio cada experto. Un hilo aparte lo guarda cada 20 segundos y al cerrar
    static constexpr size_t EXPERTS = 40 * 512;
    std::vector<std::atomic<uint32_t>> heat = std::vector<std::atomic<uint32_t>>(EXPERTS);
    std::string heatFile;
    std::thread keeper;
    std::mutex door;
    std::condition_variable bell;
    bool leaving = false;
    void count(int layer, int expert, uint32_t times) {
        std::atomic<uint32_t>& h = heat[layer * 512 + expert];
        h.store(h.load(std::memory_order_relaxed) + times, std::memory_order_relaxed);
    }
    void keepHeat() {
        std::vector<uint32_t> last(heat.begin(), heat.end()), now;
        std::unique_lock<std::mutex> lock(door);
        for(bool end = false; !end;){
            end = bell.wait_for(lock, std::chrono::seconds(20), [&]{ return leaving; });
            now.assign(heat.begin(), heat.end());
            if(now == last) continue;
            // primero a un archivo aparte, asi un corte de luz no deja el mapa a medias
            std::string part = heatFile + ".part";
            std::ofstream out(part, std::ios::binary);
            out.write((const char*)now.data(), EXPERTS * 4);
            out.close();
            std::error_code e;
            if(out) std::filesystem::rename(part, heatFile, e);
            if(out && !e) last = now;
        }
    }
    ~NemoRun() {
        if(!keeper.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(door);
            leaving = true;
        }
        bell.notify_all();
        keeper.join();
    }
    struct Matrix {
        uint64_t at = 0, stride = 0;
        int type = 0, rows = 0, cols = 0;
    };
    struct Trio { float x, y, z; };
    struct Leaf { uint64_t weights, stride, out; int rows, type, start, pad; };
    // las matrices que se calculan juntas
    struct Fan {
        uint64_t leaves = 0;
        int blocks = 0;
        std::vector<std::pair<const Matrix*, uint64_t>> all;
    };
    static constexpr int LIFE = 240;
    struct Layer {
        Matrix q, k, v, gate, alpha, beta, out, router, latentDown, latentUp, up, down, askMark, mark, lift;
        Fan ask, choose;
        uint64_t attnNorm, ffnNorm, moeNorm, routedNorm, bias, conv, a, dt, memoryNorm, markGain, markBias, askGain, askBias;
        uint64_t memory = 0, past = 0, cells = 0, marks = 0;
        Trio attnRead, attnPut, attnKeep, ffnRead, ffnPut, ffnKeep, moeRead;
        bool remembers = false, dense = false, routed = false;
        // expertos: donde esta cada uno en la tarjeta y cuando se uso
        const TensorInfo *upHome = nullptr, *downHome = nullptr;
        uint64_t upBytes = 0, downBytes = 0, slots = 0;
        int upType = 0, downType = 0;
        // los que estan en la ram, todos si caben: quien vive en cada lugar y el lugar de cada uno
        char* ram = nullptr;
        std::vector<int> lives, homeOf = std::vector<int>(512, -1);
        char* find(int e) const { return homeOf[e] < 0 ? nullptr : ram + homeOf[e] * (upBytes + downBytes); }
        int slotOf[512];
        std::vector<int> owner;
        std::vector<uint64_t> used;
        float score[512] = {};   // cuanto lo piden, lo de hace unas 240 palabras ya casi no cuenta
        void age(int words) {
            float keep = std::exp(-words / float(NemoRun::LIFE));
            for(float& s : score) s *= keep;
        }
        int weakest(uint64_t clock) const {
            int at = -1;
            for(int s = 0; s < (int)owner.size(); s++){
                if(used[s] == clock) continue;
                if(owner[s] < 0) return s;
                if(at < 0 || score[owner[s]] < score[owner[at]]) at = s;
            }
            return at;
        }
    };
    std::vector<Layer> layers;
    // con pocas palabras, un experto que falta lo hace la cpu, y sube a la tarjeta cuando lo piden mas que al que menos piden ahi
    static constexpr int FEW = 8;
    NemoHands hands;
    std::vector<NemoHands::Call> calls;
    float *latentHost = nullptr, *handsHost = nullptr;
    // los que calcula la segunda tarjeta: donde esta cada uno en ella y los pedidos de esta capa
    struct Help {
        struct Job { uint64_t up, down; int row, at; };
        struct Ask { int expert, word; float* out; };
        std::vector<uint64_t> where = std::vector<uint64_t>(EXPERTS);
        std::vector<Ask> asks;
        uint64_t words = 0, jobs = 0, packed = 0, scales = 0, sums = 0, middle = 0, out = 0;
        float *wordsHost = nullptr, *outHost = nullptr;
        Job* jobsHost = nullptr;
    } help;
    std::atomic<int>* ready = nullptr;
    uint64_t latentSeen = 0, handsSeen = 0, readySeen = 0, helped = 0;
    Matrix head;
    Trio headRead;
    uint64_t headNorm = 0;
    int slotCount = 0;
    // la memoria de las 32 capas va seguida: primero la tabla de cada una y luego sus tres ultimas entradas
    static constexpr uint64_t TABLE = 1536 * 128 * 4, PIECE = TABLE + 16896 * 3 * 4, WHOLE = 32 * PIECE;
    static constexpr int TRAIL = GpuModel::NEMO_TRAIL;
    uint64_t recall = 0, trail = 0;
    int marked = 0;
    uint64_t clock = 0;
    uint64_t hits = 0, misses = 0;
    double waitMs = 0, handsMs = 0;
    std::map<std::string, std::pair<double, int>> spent;   // SNEO_NEMO_PROFILE: tiempo de cada pieza con el reloj de la tarjeta
    std::vector<std::pair<void*, void*>> clocks;
    std::vector<std::string> timed;
    int* idsHost = nullptr;
    uint64_t idsSeen = 0, jobsSeen = 0;   // la misma ram vista desde la tarjeta
    char* jobsHost = nullptr;
    float* wordsHost = nullptr;
    uint64_t words, lanes, x, z, q, k, v, gate, alpha, beta, mixed, answer, y, extra, latent, scores, shares, parts, middle, jobs, marks, ask, lift, notes, list, glance, packed, scales, sums, logits, place;
    int* placeHost = nullptr;
    std::map<int, void*> graphs;   // lo grabado para pocas palabras: modo * 64 + tramo
    KernelModule kit;
    uint64_t brief = 0;
    // propone hasta 4 palabras, comprobar mas cuesta mas de lo que se acierta
    struct Draft {
        static constexpr int REACH = 4, PICKS = REACH * (128 + 1024), DESK = 64 + 16 * 3072 * 4 + PICKS;
        struct Layer {
            uint64_t norm, after, base, shift, baseUp, shiftUp, ask, k, v, out, qNorm, kNorm, rise, down, cells;
            int span, window;
        } layers[5];
        uint64_t join = 0, joinNorm = 0, norm = 0, sense = 0, left = 0, right = 0, taps = 0, picks = 0, place = 0;
        char* desk = nullptr;
        void* graph = nullptr;
        bool ready = false, masked = false;
        // cuanto acierta segun lo seguro que va, y desde donde ya no vale la pena
        std::array<float, 16> kept;
        std::vector<int> sure;
        float floor = 0.3f;
        // mide lo que tarda una palabra con el borrador y sin el, y si no compensa lo deja descansar un rato
        double ms[2] = {}, words[2] = {};
        uint64_t lastTime = 0;
        size_t lastSize = 0;
        int mode = 0, rest = 4, rounds = 0, most = REACH + 1;
        bool worth(uint64_t now, size_t size) {
            if(lastSize && size > lastSize && (int)(size - lastSize) <= most){
                ms[mode] = ms[mode] * 0.97 + (now - lastTime) / 1000.0;
                words[mode] = words[mode] * 0.97 + (size - lastSize);
            }
            lastTime = now;
            lastSize = size;
            if(rest > 0) rest--;
            else if(++rounds % 32 == 0) rest = words[0] > 0 && ms[1] * words[0] > ms[0] * words[1] ? 48 : 2;
            mode = rest > 0 ? 0 : 1;
            return mode == 1;
        }
        Draft() { for(int i = 0; i < 16; i++) kept[i] = 0.25f + 0.045f * i; }
    } draft;
};

// reordena una fila de 6 bits (bloques de 210) o de 8 bits (bloques de 34) sin cambiar ningun valor
inline void nemoReorder(int type,const uint8_t* from,int cols,uint8_t* to){
    if(type==8){
        for(int b=0;b<cols/32;b++){
            memcpy(to+cols+2*b,from+34*b,2);
            memcpy(to+32*b,from+34*b+2,32);
        }
        return;
    }
    if(type==18){
        for(int b=0;b<cols/256;b++){
            const uint8_t* block=from+98*b;
            memcpy(to+cols/4+cols/8+2*b,block,2);
            memcpy(to+64*b,block+2,64);
            memcpy(to+cols/4+32*b,block+66,32);
        }
        return;
    }
    if(type==13){
        memset(to,0,cols/2+cols/8);
        uint8_t *high=to+cols/2,*step=high+cols/8,*factor=step+cols/16;
        for(int b=0;b<cols/256;b++){
            const uint8_t *block=from+176*b,*s=block+4;
            memcpy(factor+4*b,block,4);
            for(int g=0;g<8;g++){
                step[16*b+2*g]=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
                step[16*b+2*g+1]=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
                for(int i=0;i<32;i++){
                    int low=(block[48+32*(g/2)+i]>>(4*(g%2)))&15,top=(block[16+i]>>g)&1;
                    to[128*b+16*g+i/8*4+i%4]|=low<<(4*(i/4%2));
                    high[32*b+4*g+i%4]|=top<<(i/4);
                }
            }
        }
        return;
    }
    memset(to,0,cols/2+cols/4);
    uint8_t *high=to+cols/2,*mark=high+cols/4,*factor=mark+cols/16;
    for(int b=0;b<cols/256;b++){
        const uint8_t* block=from+210*b;
        memcpy(mark+16*b,block+192,16);
        memcpy(factor+2*b,block+208,2);
        for(int i=0;i<256;i++){
            int piece=i/128,row=(i%128)/32,l=i%32;
            uint8_t a=block[piece*64+(row%2)*32+l],h=block[128+piece*32+l];
            int v=((a>>(row/2*4))&15)|(((h>>(2*row))&3)<<4);
            int at=256*b+i,m=(at%32)/4,k=at%4;
            to[(at/32)*16+m/2*4+k]|=(v&15)<<(4*(m%2));
            high[(at/32)*8+m/4*4+k]|=(v>>4)<<(2*(m%4));
        }
    }
}

// saca un experto del archivo como lo quiere la tarjeta
inline void nemoFetch(const TensorInfo* t,int type,const uint8_t* from,uint64_t e,uint64_t bytes,int rows,int cols,char* to){
    uint64_t each=t->bytes/512;
    if(type<100) memcpy(to,from+e*each,each);
    else for(int r=0;r<rows;r++) nemoReorder(t->type,from+e*each+r*(each/rows),cols,(uint8_t*)to+r*(bytes/rows));
    // ya esta copiado: windows puede usar esa ram para otra cosa, y el archivo sigue en su cache mientras sobre
    VirtualUnlock((LPVOID)(from+e*each),(SIZE_T)each);
}

inline bool GpuModel::loadNemo(int threads){
    nemo=true;
    // SNEO_TEST_CARD_GB: ocupa el resto de la tarjeta, para probar como si fuera mas chica
    if(const char* gb=std::getenv("SNEO_TEST_CARD_GB")){
        size_t left=0,all=0;
        uint64_t ptr=0,want=uint64_t(std::atof(gb)*1073741824.0);
        cudaLink().info(&left,&all);
        if(left>want && !cudaLink().alloc(&ptr,left-want)) allocations.push_back(ptr);
    }
    foresee=streamPrefill=residual=false;
    if(file.hidden!=3072 || file.layers!=40 || file.experts!=512 || file.expertsUsed!=10 || file.vocabRows!=262144 ||
       file.meta["tokenizer.ggml.tokens"].texts.size()!=262144){
        problem="Unsupported NemoChonk layout";
        return false;
    }
    // cada palabra ocupa 10 KB en la tarjeta, 128 mil son 1.3 GB menos para los expertos
    contextLimit=std::min(contextLimit,131072);
    CudaLink& cu=cudaLink();
    CudaQueue& queue=cudaQueue();
    char luid[8]={};
    unsigned int nodes=0;
    if(cu.luid && !cu.luid(luid,&nodes,cu.device)) vramBudget.open(luid);
    uint64_t allowed=0,taken=0;
    size_t freeNow=0,total=0;
    cu.info(&freeNow,&total);
    if(vramBudget.read(allowed,taken) && allowed) std::cout<<"windows video memory budget for this card "<<(allowed>>20)<<" MB, used "<<(taken>>20)<<" MB, free on the card "<<(freeNow>>20)<<" MB"<<std::endl;
    if(freeNow<(10ULL<<30) && contextLimit>32768){
        std::cout<<"nemo: a small card, the context goes from "<<contextLimit<<" to 32768 tokens to leave room for the experts"<<std::endl;
        contextLimit=32768;
    }
    bool wide=!amdCards && !legacy && cu.major>=8 && !std::getenv("SNEO_NEMO_EXACT");
    if(!useCuda() || !queue.ready || !buildModule(std::string(quantKernelSource)+(std::getenv("SNEO_NEMO_EXACT")?"\n#define NEMO_EXACT\n":"")+nemoSource+(wide?nemoWideSource:""),module)){
        problem="Nemo CUDA failed "+module.log;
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
            problem="Insufficient GPU memory for Nemo";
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

    nemoRun=std::make_shared<NemoRun>();
    NemoRun& run=*nemoRun;
    run.layers.resize(40);
    std::string wrong;
    auto tensor=[&](const std::string& name,uint64_t cols,uint64_t rows,uint64_t many=1){
        const TensorInfo* t=findTensor(file,name);
        bool fits=t && t->dims[0]==cols && t->dims[1]==rows && t->dims[2]==many && t->dims[3]==1 && (knownType(t->type) || t->type==10) &&
            kernelFunction(module,("nemoMul"+std::to_string(t->type)).c_str());
        if(!fits && wrong.empty()) wrong=name;
        return fits?t:nullptr;
    };
    auto matrix=[&](const std::string& name,int cols,int rows){
        NemoRun::Matrix m;
        const TensorInfo* t=tensor(name+".weight",cols,rows);
        if(!t) return m;
        m.at=grab(t->bytes);
        m.type=t->type;
        m.rows=rows;
        m.cols=cols;
        m.stride=t->bytes/rows;
        uint64_t line=t->type==13?(cols/2+cols/8+cols/16+cols/64+15)&~15:(m.stride+15)&~15ULL;
        if(t->type==8 || t->type==13 || (t->type==14 && cols%1024==0) || (t->type==14 && cols==1536)){
            cu.release(m.at);
            allocations.pop_back();
            vramHeld-=t->bytes;
            m.at=grab(line*rows);
            std::vector<uint8_t> even(line*rows);
            const uint8_t* home=maps[t->file].base+t->offset;
            std::vector<std::thread> hands;
            for(int h=0;h<8;h++) hands.emplace_back([&,h]{
                for(int r=h;r<rows;r+=8) nemoReorder(t->type,home+r*m.stride,cols,even.data()+r*line);
            });
            for(auto& h : hands) h.join();
            m.stride=line;
            m.type=100+t->type;
            if((!m.at || cu.copyUp(m.at,even.data(),even.size())) && wrong.empty()) wrong=name;
            return m;
        }
        if((!m.at || cu.copyUp(m.at,maps[t->file].base+t->offset,t->bytes)) && wrong.empty()) wrong=name;
        return m;
    };
    auto numbers=[&](const std::string& name,uint64_t size){
        std::vector<float> all(size);
        const TensorInfo* t=findTensor(file,name);
        if(t && t->type==0 && t->elements==size) memcpy(all.data(),maps[t->file].base+t->offset,size*4);
        else if(wrong.empty()) wrong=name;
        return all;
    };
    auto list=[&](const std::string& name,uint64_t size){
        std::vector<float> all=numbers(name,size);
        uint64_t ptr=grab(size*4);
        if((!ptr || cu.copyUp(ptr,all.data(),size*4)) && wrong.empty()) wrong=name;
        return ptr;
    };
    auto trio=[&](const std::string& name){
        std::vector<float> a=numbers(name+".weight",3);
        return NemoRun::Trio{a[0],a[1],a[2]};
    };
    auto keeps=[&](const std::string& name){
        std::vector<float> a=numbers(name+".weight",9);
        for(int i=0;i<9;i++) if(i%4 && a[i]!=0 && wrong.empty()) wrong=name;
        return NemoRun::Trio{a[0],a[4],a[8]};
    };
    uint64_t each=0;
    int remembering=0;
    for(int i=0;i<40 && wrong.empty();i++){
        NemoRun::Layer& L=run.layers[i];
        std::string b="blk."+std::to_string(i)+".";
        L.remembers=findTensor(file,b+"ssm_conv1d.weight")!=nullptr;
        L.routed=findTensor(file,b+"hc_moe_read.weight")!=nullptr;
        L.dense=findTensor(file,b+"ffn_norm.weight")!=nullptr;
        L.attnNorm=list(b+"attn_norm.weight",3072);
        L.attnRead=trio(b+"hc_attn_read");
        L.attnPut=trio(b+"hc_attn_write");
        L.attnKeep=keeps(b+"hc_attn_mix");
        if(L.remembers){
            L.q=matrix(b+"attn_q",3072,3072);
            L.k=matrix(b+"attn_k",3072,9216);
            L.v=matrix(b+"attn_v",3072,4608);
            L.gate=matrix(b+"attn_gate",3072,1536);
            L.alpha=matrix(b+"ssm_alpha",3072,24);
            L.beta=matrix(b+"ssm_beta",3072,72);
            L.out=matrix(b+"attn_output",1536,3072);
            L.a=list(b+"ssm_a.weight",24);
            L.dt=list(b+"ssm_dt.bias",24);
            L.conv=list(b+"ssm_conv1d.weight",4*16896);
            L.memoryNorm=list(b+"ssm_norm.weight",1536);
            if(!run.recall){
                run.recall=grab(NemoRun::WHOLE);
                run.trail=grab((NemoRun::TRAIL-1)*NemoRun::WHOLE);
                if(!run.recall || !run.trail) return false;
            }
            L.memory=run.recall+remembering++*NemoRun::PIECE;
            L.past=L.memory+NemoRun::TABLE;
        }else{
            L.q=matrix(b+"attn_q",3072,4096);
            L.k=matrix(b+"attn_k",3072,256);
            L.v=matrix(b+"attn_v",3072,256);
            L.out=matrix(b+"attn_output",4096,3072);
            L.mark=matrix(b+"indexer.attn_k",3072,128);
            L.askMark=matrix(b+"indexer.attn_q_b",3072,512);
            L.lift=matrix(b+"indexer.proj",3072,4);
            L.markGain=list(b+"indexer.k_norm.weight",128);
            L.markBias=list(b+"indexer.k_norm.bias",128);
            L.askGain=list(b+"indexer.q_norm.weight",3072);
            L.askBias=list(b+"indexer.q_norm.bias",3072);
            L.cells=grab((uint64_t)contextLimit*1024);
            L.marks=grab((uint64_t)contextLimit*256);
        }
        if(L.dense){
            std::string tail=L.routed?"_shexp":"";
            int wide=L.routed?4096:12288;
            L.ffnNorm=list(b+"ffn_norm.weight",3072);
            L.ffnRead=trio(b+"hc_ffn_read");
            L.ffnPut=trio(b+"hc_ffn_write");
            L.ffnKeep=keeps(b+"hc_ffn_mix");
            L.up=matrix(b+"ffn_up"+tail,3072,wide);
            L.down=matrix(b+"ffn_down"+tail,wide,3072);
        }
        if(L.routed){
            L.moeNorm=list(b+"ffn_pre_exp_norm.weight",3072);
            L.moeRead=trio(b+"hc_moe_read");
            L.router=matrix(b+"ffn_gate_inp",3072,512);
            L.bias=list(b+"exp_probs_b.bias",512);
            L.latentDown=matrix(b+"ffn_latent_down",3072,768);
            L.latentUp=matrix(b+"ffn_latent_up",768,3072);
            L.routedNorm=list(b+"ffn_routed_norm.weight",768);
            L.upHome=tensor(b+"ffn_up_exps.weight",768,4096,512);
            L.downHome=tensor(b+"ffn_down_exps.weight",4096,768,512);
            if(!wrong.empty()) break;
            L.upType=L.upHome->type;
            L.downType=L.downHome->type;
            L.upBytes=L.upHome->bytes/512;
            L.downBytes=L.downHome->bytes/512;
            if(L.upType==18){
                L.upType=118;
                L.upBytes=(294+15)/16*16*4096;
            }
            if(L.downType==18){
                L.downType=118;
                L.downBytes=(1568+15)/16*16*768;
            }
            each+=L.upBytes+L.downBytes;
        }
        if(L.routed && !L.dense) wrong=b+"ffn_norm.weight";
    }
    if(wrong.empty()){
        run.head=matrix("output",3072,262144);
        run.headNorm=list("output_norm.weight",3072);
        run.headRead=trio("hc_head_read");
    }
    const TensorInfo* emb=findTensor(file,"token_embd.weight");
    if(wrong.empty() && (!emb || !knownType(emb->type) || emb->dims[1]!=262144 || emb->dims[0]!=3072)) wrong="token_embd.weight";
    if(!wrong.empty()){
        problem="Invalid Nemo tensor "+wrong+(problem.empty()?"":", "+problem);
        return false;
    }

    // cada palabra que entra junta ocupa unos 400 KB
    const uint64_t spare=(uint64_t)(total<(13ULL<<30)?350:700)<<20;
    auto slotsWith=[&](uint64_t taken){
        cu.info(&freeNow,&total);
        // pasado el tope que da windows, manda parte de la tarjeta a la ram y todo va lento
        uint64_t most=0,mine=0;
        if(vramBudget.read(most,mine) && most) freeNow=(size_t)std::min<uint64_t>(freeNow,most>mine?most-mine:0);
        return (int)std::min<uint64_t>(512,freeNow>spare+taken?(freeNow-spare-taken)/each:0);
    };
    // los que no caben en la ram se quedan en el disco y se leen cuando hacen falta
    MEMORYSTATUSEX memory={};
    memory.dwLength=sizeof(memory);
    GlobalMemoryStatusEx(&memory);
    uint64_t ramRoom=memory.ullAvailPhys>(4ULL<<30)?memory.ullAvailPhys-(4ULL<<30):0;
    // el programa no puede pasar de hostBudget, y lo que se lee del disco tambien necesita sitio
    if(hostBudget) ramRoom=std::min<uint64_t>(ramRoom,hostBudget>(3ULL<<30)?hostBudget-(3ULL<<30):0);
    // SNEO_TEST_RAM_GB: lo mismo para la ram, sin tener que llenarla
    if(const char* gb=std::getenv("SNEO_TEST_RAM_GB")) ramRoom=std::min<uint64_t>(ramRoom,(uint64_t)(std::atof(gb)*1073741824));
    const int keep=(int)std::min<uint64_t>(512,ramRoom/each);
    // cada tanda trae casi todos los que faltan, asi que las grandes leen mucho mas rapido: solo se achican si no queda sitio
    // la atencion va por trozos de 512 palabras, asi casi toda la memoria (300 KB por palabra) se pide una sola vez
    const uint64_t S=NemoRun::SMALL,N=wide?NemoRun::PIECE_ROWS:S;
    run.batch=std::min(NemoRun::BATCH,std::max(contextLimit,(int)N));
    std::error_code noFile;
    uint64_t draftBytes=draftBlock.empty()?0:std::filesystem::file_size(draftBlock,noFile);
    if(noFile) draftBytes=0;
    // con el borrador cada palabra pide 60 KB mas
    if(draftBytes && slotsWith(draftBytes+(1ULL<<30))>=48) run.batch=std::min(run.batch,4096);
    while(run.batch>(int)N && slotsWith(run.batch*(85ULL<<10)+N*(310ULL<<10))<12) run.batch/=2;
    const uint64_t M=wide?run.batch:S,spots=(M/N+3)*(N/S);
    auto room=[&](std::initializer_list<std::pair<uint64_t*,uint64_t>> all){
        for(auto& a : all) if(!(*a.first=grab(a.second*4))) return false;
        return true;
    };
    if(!room({{&run.words,N*3072},{&run.lanes,M*9216},{&run.x,N*3072},{&run.z,N*3072},{&run.q,N*4096},{&run.k,N*9216},{&run.v,N*4608},
              {&run.gate,N*12288},{&run.alpha,N*24},{&run.beta,N*72},{&run.mixed,N*16896},{&run.answer,N*4096},{&run.y,M*3072},{&run.extra,N*3072},
              {&run.latent,M*768},{&run.scores,N*512},{&run.shares,M*10},{&run.parts,M*10*768},{&run.middle,std::max<uint64_t>(S*10*4096,NemoRun::CROWD*2048)},{&run.narrow,wide?N*6144:1},{&run.thin,wide?M*384:1},
              {&run.jobs,NemoRun::desk(M)/4},{&run.marks,N*3072},{&run.ask,N*512},{&run.lift,N*4},{&run.notes,S*contextLimit},{&run.list,S*2048},{&run.glance,S*256*258},
              {&run.packed,std::max(S*10,N)*1024},{&run.scales,std::max(S*10,N)*128},{&run.sums,std::max(S*10,N)*128},{&run.place,spots},{&run.logits,(uint64_t)std::max(1,verifyLimit)*262144}})) return false;
    run.idsHost=(int*)pin(M*40*40);
    run.placeHost=(int*)pin(spots*4);
    run.jobsHost=pin(NemoRun::desk(M)*40);
    run.wordsHost=(float*)pin(N*3072*4);
    run.latentHost=(float*)pin(NemoRun::FEW*768*4);
    run.handsHost=(float*)pin(NemoRun::FEW*10*768*4+64);
    run.ready=(std::atomic<int>*)(run.handsHost+NemoRun::FEW*10*768);
    if(!run.latentHost || !run.handsHost || queue.hostDevice(&run.latentSeen,run.latentHost,0) || queue.hostDevice(&run.handsSeen,run.handsHost,0)){
        problem="Nemo could not prepare the card";
        return false;
    }
    run.readySeen=run.handsSeen+NemoRun::FEW*10*768*4;
    // con ocho hilos va igual de rapido que con dieciseis
    // dos tercios de los hilos: con todos los lentos frenan a los rapidos
    int crew=std::clamp((int)std::thread::hardware_concurrency()*2/3,8,16);
    pool.start(std::max(0,std::min(threads,crew)-1));
    if(!run.idsHost || !run.jobsHost || queue.hostDevice(&run.idsSeen,run.idsHost,0) || queue.hostDevice(&run.jobsSeen,run.jobsHost,0) || !run.placeHost || !run.jobsHost || !run.wordsHost || queue.streamCreate(&stream,0) || queue.streamCreate(&copyStream,0) ||
       queue.eventCreate(&routed,0) || queue.eventCreate(&moved[0],0)){
        problem="Nemo could not prepare the card";
        return false;
    }

    bool joined=true;
    auto join=[&](std::vector<std::pair<NemoRun::Matrix*,uint64_t>> all){
        std::vector<NemoRun::Leaf> leaves;
        NemoRun::Fan f;
        for(auto& a : all){
            const NemoRun::Matrix& m=*a.first;
            f.all.push_back(a);
            if(m.type!=0 && m.type!=30 && m.type!=108 && m.type!=114) joined=false;
            leaves.push_back({m.at,m.stride,a.second,m.rows,m.type,f.blocks,0});
            f.blocks+=(m.rows+7)/8;
        }
        f.leaves=grab(leaves.size()*sizeof(NemoRun::Leaf));
        if(!f.leaves || cu.copyUp(f.leaves,leaves.data(),leaves.size()*sizeof(NemoRun::Leaf))) joined=false;
        return f;
    };
    for(NemoRun::Layer& L : run.layers){
        if(L.remembers) L.ask=join({{&L.k,run.k},{&L.v,run.v},{&L.q,run.q},{&L.gate,run.gate},{&L.beta,run.beta},{&L.alpha,run.alpha}});
        else L.ask=join({{&L.q,run.q},{&L.k,run.k},{&L.v,run.v},{&L.mark,run.marks},{&L.lift,run.lift}});
        if(L.routed) L.choose=join({{&L.latentDown,run.latent},{&L.router,run.scores}});
    }
    if(!joined){
        problem="This NemoChonk quantization is not supported yet";
        return false;
    }

    if(nemoKit()) run.brief=grab(NemoRun::SMALL*512);
    if(wide && draftBytes && slotsWith(draftBytes)<48) std::cout<<"nemo: the draft does not fit beside the experts on this card, it goes on without it"<<std::endl;
    else if(wide && run.brief && !draftBlock.empty() && !std::getenv("SNEO_NO_DRAFT") && !loadNemoDraft()){
        std::cout<<"nemo: "<<problem<<", it goes on without the draft"<<std::endl;
        problem.clear();
    }

    // las matrices fijas ya estan en la tarjeta, sus paginas del archivo sobran en la ram
    for(const auto& t : file.tensors) if(maps[t.file].base) VirtualUnlock((LPVOID)(maps[t.file].base+t.offset),(SIZE_T)t.bytes);
    // el resto de la tarjeta es para los expertos, el mismo numero de puestos en cada capa
    run.slotCount=slotsWith(0);
    if(run.slotCount<12){
        problem="Insufficient GPU memory for the Nemo experts: "+std::to_string(freeNow>>20)+" MB are free and "+std::to_string((spare+12*each)>>20)+" MB are needed. Close programs that use the card or choose a smaller context";
        return false;
    }
    // la tarjeta y la ram empiezan con los expertos mas pedidos otras veces
    if(!heatSave.empty()){
        run.heatFile=std::filesystem::path(heatSave).replace_extension(".nemoheat").string();
        std::error_code e;
        std::filesystem::create_directories(std::filesystem::path(run.heatFile).parent_path(),e);
        std::vector<uint32_t> saved(NemoRun::EXPERTS);
        std::ifstream in(run.heatFile,std::ios::binary);
        if(in.read((char*)saved.data(),NemoRun::EXPERTS*4)){
            // lo viejo pesa menos que lo nuevo, asi se adapta si cambia el uso
            uint32_t top=*std::max_element(saved.begin(),saved.end());
            for(size_t i=0;i<saved.size();i++) run.heat[i]=top>65536?(uint32_t)((uint64_t)saved[i]*65536/top):saved[i];
        }
        run.keeper=std::thread([&run]{run.keepHeat();});
    }
    std::vector<std::vector<int>> order(40,std::vector<int>(512));
    for(int i=0;i<40;i++){
        std::iota(order[i].begin(),order[i].end(),0);
        std::stable_sort(order[i].begin(),order[i].end(),[&](int a,int b){return run.heat[i*512+a]>run.heat[i*512+b];});
    }
    uint64_t shared=0,sharedUsed=0,pinRoom=~0ULL;
    if(vramBudget.readShared(shared,sharedUsed) && shared) pinRoom=shared>sharedUsed+(3ULL<<29)?shared-sharedUsed-(3ULL<<29):0;
    uint64_t held=0;
    std::vector<std::thread> readers;
    std::atomic<int> next{0};
    std::vector<int> homes;
    for(int i=0;i<40;i++){
        NemoRun::Layer& L=run.layers[i];
        if(!L.routed) continue;
        uint64_t one=L.upBytes+L.downBytes;
        if(!(L.slots=grab(one*run.slotCount))) return false;
        std::fill(L.slotOf,L.slotOf+512,-1);
        L.owner.assign(run.slotCount,-1);
        L.used.assign(run.slotCount,0);
        if(!keep) continue;
        if(held+one*keep<=pinRoom) L.ram=pin(one*keep);
        if(!L.ram){
            run.loose.emplace_back(new(std::nothrow) char[one*keep]);
            L.ram=run.loose.back().get();
        }
        if(L.ram){
            held+=one*keep;
            homes.push_back(i);
            L.lives.assign(order[i].begin(),order[i].begin()+keep);
            for(int h=0;h<keep;h++) L.homeOf[L.lives[h]]=h;
        }
    }
    if(homes.empty() || keep<512){
        uint64_t most=0;
        for(auto& L : run.layers) most=std::max(most,L.upBytes+L.downBytes);
        run.landing=pin(most*NemoRun::LAND*2);
    }
    for(int n=0;n<6;n++) readers.emplace_back([&]{
        for(int at;(at=next++)<(int)homes.size();){
            NemoRun::Layer& L=run.layers[homes[at]];
            const uint8_t* up=maps[L.upHome->file].base+L.upHome->offset;
            const uint8_t* down=maps[L.downHome->file].base+L.downHome->offset;
            for(int e=0;e<512;e++) if(char* to=L.find(e)){
                nemoFetch(L.upHome,L.upType,up,e,L.upBytes,4096,768,to);
                nemoFetch(L.downHome,L.downType,down,e,L.downBytes,768,4096,to+L.upBytes);
            }
        }
    });
    for(auto& r : readers) r.join();
    run.clock=run.slotCount+1;
    bool learned=false;
    for(int i=0;i<40;i++){
        NemoRun::Layer& L=run.layers[i];
        if(!L.routed) continue;
        learned=learned || run.heat[i*512+order[i][0]]>0;
        const uint64_t one=L.upBytes+L.downBytes;
        double sum=1;
        for(int e=0;e<512;e++) sum+=run.heat[i*512+e];
        for(int e=0;e<512;e++) L.score[e]=float(run.heat[i*512+e]/sum*10*NemoRun::LIFE);
        for(int s=0;s<run.slotCount;s++){
            int e=order[i][s];
            const char* home=L.find(e);
            if(!home || cu.copyUp(L.slots+s*one,home,one)) break;
            L.slotOf[e]=s;
            L.owner[s]=e;
            L.used[s]=run.slotCount-s;
        }
    }
    nemoAidOpen(blob);
    std::cout<<"nemo: "<<(learned?"experts placed from the heat map":"no heat map yet, it learns while you use it")<<std::endl;
    // los de la tarjeta tambien tienen copia en la ram, el panel cuenta como del disco solo lo que falta aqui
    warmPinnedBytes=held;
    // con expertos en el disco hace falta donde recibirlos, sin eso se lee de a pocas palabras
    run.wide=wide && (run.landing || std::all_of(run.layers.begin(),run.layers.end(),[](const NemoRun::Layer& L){return !L.routed || (int)L.lives.size()==512;}));
    for(int i=0;i<NemoRun::SETS;i++) if(queue.eventCreate(&run.moved[i],0) || queue.eventCreate(&run.freed[i],0)) run.wide=false;
    if(queue.eventCreate(&run.cleared,0)) run.wide=false;
    std::cout<<"nemo: "<<run.slotCount<<" of 512 experts per layer on the card, "<<(held>>20)<<" MB of experts in ram, reads "<<(run.wide?run.batch:NemoRun::SMALL)<<" tokens at a time";
    if(keep<512) std::cout<<", "<<512-keep<<" per layer stay on the disk";
    std::cout<<std::endl;
    ready=true;
    nemoClear();
    return true;
}

// la segunda tarjeta guarda los mas pedidos de los que no caben en la primera y los calcula a la vez que la cpu
inline void GpuModel::nemoAidOpen(const std::vector<uint8_t>& blob){
    CudaLink& cu=cudaLink();
    CudaQueue& queue=cudaQueue();
    NemoRun& run=*nemoRun;
    NemoRun::Help& a=run.help;
    if(!useHelper || cu.count<2 || !cu.deviceGet || !cu.retain || !cu.attribute || run.slotCount>=512) return;
    for(auto& L : run.layers) if(L.routed && (!NemoHands::knows(L.upType) || !NemoHands::knows(L.downType))) return;
    if(helperOrdinal<0){
        helper.problem="not used in automatic, pick it in the settings to use it with this model";
        return;
    }
    int dev=-1,major=0,minor=0;
    if(cu.deviceGet(&dev,helperOrdinal) || dev==cu.device) return;
    cu.attribute(&major,75,dev);
    cu.attribute(&minor,76,dev);
    if(major*10+minor<61 || cu.retain(&helper.context,dev)){
        helper.context=nullptr;
        return;
    }
    helper.device=dev;
    helper.major=major;
    helper.minor=minor;
    char bus[32]={},name[96]={};
    NvmlLink& nv=nvmlLink();
    void* card=nullptr;
    if(cu.busId && !cu.busId(bus,(int)sizeof(bus),dev) && nv.ready && nv.byBus && !nv.byBus(bus,&card) && card){
        if(!nv.getName(card,name,sizeof(name))) helper.name=name;
        helper.card=card;
    }
    if(helper.name.empty()) helper.name="gpu "+std::to_string(dev);
    bool ok=buildModule(std::string(quantKernelSource)+nemoSource,helper.module,helper.context,major,minor,true);
    if(!ok) helper.problem="the kernels did not build for "+helper.name+": "+helper.module.log;
    auto take=[&](uint64_t bytes){
        uint64_t at=0;
        if(!ok || cu.alloc(&at,bytes)) {ok=false;return uint64_t(0);}
        helper.allocations.push_back(at);
        return at;
    };
    auto share=[&](uint64_t bytes,uint64_t* seen){
        void* at=nullptr;
        if(!ok || cu.hostAlloc(&at,bytes,0)) {ok=false;return (void*)nullptr;}
        helper.pinned.push_back(at);
        ok=!seen || !queue.hostDevice(seen,at,0);
        return at;
    };
    const uint64_t most=NemoRun::FEW*10,table=take(blob.size());
    ok=ok && !cu.copyUp(table,blob.data(),blob.size());
    helper.tables={table,table+2048,table+6144,table+14336,table+15360,table+17408,table+17536,table+17552};
    a.jobs=take(most*sizeof(NemoRun::Help::Job));
    a.packed=take(most*4096);
    a.scales=take(most*512);
    a.sums=take(most*512);
    a.middle=take(most*4096*4);
    a.wordsHost=(float*)share(NemoRun::FEW*768*4,&a.words);
    a.outHost=(float*)share(most*768*4,&a.out);
    a.jobsHost=(NemoRun::Help::Job*)share(most*sizeof(NemoRun::Help::Job),nullptr);
    ok=ok && !queue.eventCreate(&helper.done,2);
    size_t freeNow=0,total=0;
    cu.info(&freeNow,&total);
    uint64_t room=freeNow>(600ULL<<20)?freeNow-(600ULL<<20):0,block=0,left=0;
    if(helperCap) room=std::min<uint64_t>(room,helperCap);
    std::vector<std::pair<float,int>> order;
    for(int i=0;i<40;i++) for(int e=0;e<512;e++){
        const NemoRun::Layer& L=run.layers[i];
        if(L.routed && L.slotOf[e]<0 && L.find(e)) order.push_back({L.score[e],i*512+e});
    }
    std::stable_sort(order.begin(),order.end(),[](auto& p,auto& q){return p.first>q.first;});
    // en trozos de 256 MB: una sola reserva grande puede fallar aunque quede sitio
    int count=0;
    for(auto& o : order){
        const NemoRun::Layer& L=run.layers[o.second/512];
        const uint64_t bytes=L.upBytes+L.downBytes,one=(bytes+255)/256*256;
        if(!ok || stopLoading) break;
        if(left<one){
            if(room<(256ULL<<20) || cu.alloc(&block,256ULL<<20)) break;
            helper.allocations.push_back(block);
            room-=left=256ULL<<20;
        }
        ok=!cu.copyUp(block,L.find(o.second%512),bytes);
        a.where[o.second]=block;
        block+=one;
        left-=one;
        helper.bytes+=one;
        count++;
        if(count%64==0) helperPeak();
    }
    cu.setCurrent(cu.context);
    helper.ready=ok && count>=40;
    helper.perLayer=count/40;
    if(helper.ready) return;
    if(helper.problem.empty()) helper.problem=helper.name+" has no room for experts";
    std::fill(a.where.begin(),a.where.end(),0);
    closeHelper();
}

// lanza en la segunda tarjeta los pedidos que tiene ella
inline bool GpuModel::nemoAidLaunch(int layer,int words){
    CudaLink& cu=cudaLink();
    CudaQueue& queue=cudaQueue();
    NemoRun& run=*nemoRun;
    NemoRun::Help& a=run.help;
    const NemoRun::Layer& L=run.layers[layer];
    const int count=(int)a.asks.size();
    memcpy(a.wordsHost,run.latentHost,(size_t)words*768*4);
    for(int k=0;k<count;k++){
        const uint64_t at=a.where[layer*512+a.asks[k].expert];
        a.jobsHost[k]={at,at+L.upBytes,a.asks[k].word,k};
    }
    bool ok=!cu.setCurrent(helper.context);
    auto go=[&](const std::string& name,int gridX,int gridY,int blockX,int blockY,auto... values){
        void* args[]={(void*)&values...};
        void* fn=kernelFunction(helper.module,name.c_str());
        ok=ok && fn && !cu.launch(fn,gridX,gridY,1,blockX,blockY,1,0,nullptr,args,nullptr);
    };
    ok=ok && !queue.copyUp(a.jobs,a.jobsHost,count*sizeof(NemoRun::Help::Job),nullptr);
    go("quantizeInput",words*3,1,32,8,a.words,words*768,a.packed,a.scales,a.sums);
    go("nemoExpert"+std::to_string(L.upType),512,count,32,8,a.jobs,0,L.upBytes/4096,a.words,a.packed,a.scales,a.sums,a.middle,4096,768,helper.tables);
    go("quantizeInput",count*16,1,32,8,a.middle,count*4096,a.packed,a.scales,a.sums);
    go("nemoExpert"+std::to_string(L.downType),96,count,32,8,a.jobs,1,L.downBytes/768,a.middle,a.packed,a.scales,a.sums,a.out,768,4096,helper.tables);
    ok=ok && !queue.eventRecord(helper.done,nullptr);
    if(ok) queue.query(nullptr);
    cu.setCurrent(cu.context);
    return ok;
}

// espera a la segunda tarjeta. Si falla no vuelve a usarse y lo suyo lo hace la cpu
inline void GpuModel::nemoAidLand(int layer,bool launched,int words){
    CudaLink& cu=cudaLink();
    NemoRun& run=*nemoRun;
    NemoRun::Help& a=run.help;
    auto began=std::chrono::steady_clock::now();
    int state=-1;
    if(launched){
        cu.setCurrent(helper.context);
        while((state=cudaQueue().eventQuery(helper.done))==600 && since(began)<3000) _mm_pause();
        if(!state) helperAwake();
        cu.setCurrent(cu.context);
    }
    helperWaitMs+=since(began);
    if(!state){
        for(size_t k=0;k<a.asks.size();k++) memcpy(a.asks[k].out,a.outHost+k*768,768*4);
        helper.rows+=a.asks.size();
        a.asks.clear();
        return;
    }
    helper.ready=false;
    helper.problem=helper.name+" stopped helping, the cpu computes its experts now";
    std::cout<<"nemo: "<<helper.problem<<std::endl;
    std::fill(a.where.begin(),a.where.end(),0);
    const NemoRun::Layer& L=run.layers[layer];
    const uint8_t *up=maps[L.upHome->file].base+L.upHome->offset,*down=maps[L.downHome->file].base+L.downHome->offset;
    std::vector<std::vector<char>> made(a.asks.size());
    run.calls.clear();
    for(size_t k=0;k<a.asks.size();k++){
        const NemoRun::Help::Ask& c=a.asks[k];
        made[k].resize(L.upBytes+L.downBytes);
        nemoFetch(L.upHome,L.upType,up,c.expert,L.upBytes,4096,768,made[k].data());
        nemoFetch(L.downHome,L.downType,down,c.expert,L.downBytes,768,4096,made[k].data()+L.upBytes);
        const uint8_t* home=(const uint8_t*)made[k].data();
        run.calls.push_back({home,home+L.upBytes,L.upType,L.downType,L.upBytes/4096,L.downBytes/768,c.word,c.out});
    }
    a.asks.clear();
    run.hands.work(pool,run.calls,run.latentHost,words);
    run.calls.clear();
}

inline void GpuModel::nemoClose(){
    if(!nemoRun) return;
    CudaQueue& queue=cudaQueue();
    for(auto& g : nemoRun->graphs) if(g.second) queue.execDestroy(g.second);
    for(auto& c : nemoRun->clocks){
        queue.eventDestroy(c.first);
        queue.eventDestroy(c.second);
    }
    for(int i=0;i<NemoRun::SETS;i++) for(void* e : {nemoRun->moved[i],nemoRun->freed[i]}) if(e) queue.eventDestroy(e);
    if(nemoRun->cleared) queue.eventDestroy(nemoRun->cleared);
    if(nemoRun->draft.graph) queue.execDestroy(nemoRun->draft.graph);
    nemoRun.reset();
}

inline void GpuModel::nemoMark(int rows){
    nemoRun->marked=rows;
}

inline void GpuModel::nemoClear(){
    if(nemoRun) nemoRun->marked=0;
    if(!nemoRun || !useCuda()) return;
    cudaQueue().streamSync(stream);
    cudaLink().memset(nemoRun->recall,0,NemoRun::WHOLE);
}

// guarda o devuelve la memoria de las capas que recuerdan, las celdas de atencion no se borran al volver atras
inline void GpuModel::nemoParts(const Shelf& s,const ShelfEach& each){
    uint64_t cells=s.tokens.size();
    nemoRun->marked=0;
    each(nemoRun->recall,NemoRun::WHOLE,nullptr);
    for(auto& L:nemoRun->layers) if(L.cells){
        each(L.cells,cells*1024,nullptr);
        each(L.marks,cells*256,nullptr);
    }
    if(nemoRun->draft.ready) for(auto& L:nemoRun->draft.layers) each(L.cells,std::min<uint64_t>(cells+64,L.span)*4096,nullptr);
    for(int slot:{0,2}) if(s.marks[slot]) each(0,NemoRun::WHOLE,hostSnapshots[slot]);
}

inline bool GpuModel::nemoRoom(int slot){
    if(slot<0 || slot>=4) return false;
    void*& room=hostSnapshots[slot];
    if(!room && cudaLink().hostAlloc(&room,(size_t)NemoRun::WHOLE,0)) room=nullptr;
    return room!=nullptr;
}

inline bool GpuModel::nemoKeep(int slot, bool keep){
    if(!ready || !nemoRun || !useCuda() || (keep?!nemoRoom(slot):slot<0 || slot>=4 || !hostSnapshots[slot])) return false;
    void* room=hostSnapshots[slot];
    CudaQueue& queue=cudaQueue();
    bool ok=waitStream()==0;
    ok=ok && (keep ? queue.copyDown(room,nemoRun->recall,(size_t)NemoRun::WHOLE,stream) : queue.copyUp(nemoRun->recall,room,(size_t)NemoRun::WHOLE,stream))==0;
    ok=ok && waitStream()==0;
    if(keep) savedTokens[slot]=tokens.size();
    else tokens.resize(std::min(tokens.size(),savedTokens[slot]));
    return ok;
}

// de las palabras comprobadas se quedan las primeras, la memoria vuelve a como estaba tras la ultima
inline bool GpuModel::nemoAccept(int count){
    NemoRun& run=*nemoRun;
    int rows=run.marked;
    run.marked=0;
    if(count<1 || count>rows || tokens.size()!=savedTokens[1]+rows || !useCuda()) return false;
    tokens.resize(savedTokens[1]+count);
    return count==rows || cudaQueue().copyAcross(run.recall,run.trail+(count-1)*NemoRun::WHOLE,(size_t)NemoRun::WHOLE,stream)==0;
}

inline std::vector<float> GpuModel::forwardNemo(const std::vector<int>& ids,const std::vector<int>& positions){
    cutKept[0]=cutKept[1]=false;
    if(!ready || ids.empty() || ids.size()!=positions.size() || !useCuda()) return {};
    for(size_t i=0;i<ids.size();i++) if(ids[i]<0 || ids[i]>=262144 || positions[i]!=(int)(tokens.size()+i) || positions[i]>=contextLimit){
        problem="Nemo requires consecutive positions within "+std::to_string(contextLimit)+" tokens";
        return {};
    }
    NemoRun& run=*nemoRun;
    CudaQueue& queue=cudaQueue();
    const TensorInfo* emb=findTensor(file,"token_embd.weight");
    static const bool measure=std::getenv("SNEO_NEMO_PROFILE")!=nullptr;
    std::string broken;
    std::vector<float> result;
    int n=0,start=0;       // las palabras de este trozo y donde empieza dentro de la tanda
    bool ample=false;      // texto largo, por el camino ancho
    uint64_t spots=0;      // el lugar de sus palabras
    auto at4=[&](uint64_t p,int width){return p+(uint64_t)start*width*4;};
    auto go=[&](const char* name,int gridX,int gridY,int blockX,int blockY,auto... values){
        void* args[]={(void*)&values...};
        void* fn=kernelFunction(module,name);
        if(measure){
            if(run.timed.size()==run.clocks.size()){
                run.clocks.push_back({});
                queue.eventCreate(&run.clocks.back().first,0);
                queue.eventCreate(&run.clocks.back().second,0);
            }
            queue.eventRecord(run.clocks[run.timed.size()].first,stream);
        }
        if((!fn || cudaLink().launch(fn,gridX,gridY,1,blockX,blockY,1,0,stream,args,nullptr)) && broken.empty()) broken=name;
        if(measure){
            queue.eventRecord(run.clocks[run.timed.size()].second,stream);
            run.timed.push_back(std::string(name)+" "+std::to_string(gridX));
        }
    };
    struct Task{uint64_t weights,stride,x,tiles,rowOf,homeOf,out;int rows,cols,mode,count,from;};
    auto big=[&]{return ample;};
    auto narrow=[&](uint64_t from,uint64_t to,int width){
        go("nemoNarrow",(n*(width/2)+255)/256,1,256,1,from,to,n*(width/2));
    };
    auto tile=[&](const NemoRun::Matrix& m,uint64_t to,int mode){
        go(("nemoWide"+std::to_string(m.type)).c_str(),(m.rows+127)/128,(n+63)/64,256,1,Task{m.at,m.stride,run.narrow,0,0,0,to,m.rows,m.cols,mode,n,0},tables);
    };
    auto pack=[&](uint64_t from,int width,int many){
        if(big()) return;
        go("quantizeInput",width*many/256,1,32,8,from,width*many,run.packed,run.scales,run.sums);
    };
    auto mul=[&](const NemoRun::Matrix& m,uint64_t from,uint64_t to,bool bend=false){
        if(big()){
            narrow(from,run.narrow,m.cols);
            tile(m,to,bend);
            return;
        }
        go(((n==1?"nemoMul":n<=4 && m.type>100?"nemoFour":"nemoMany")+std::to_string(m.type)).c_str(),(m.rows+7)/8,n>1?(n+7)/8:1,32,8,m.at,m.stride,from,run.packed,run.scales,run.sums,to,m.rows,m.cols,(int)bend,n,tables);
    };
    auto fan=[&](const NemoRun::Fan& f,uint64_t from){
        if(big()){
            narrow(from,run.narrow,3072);
            for(auto& a : f.all) tile(*a.first,a.second==run.latent?at4(a.second,768):a.second,0);
            return;
        }
        go(n==1?"nemoFan":n<=4?"nemoFew":"nemoFans",f.blocks,n>1?(n+7)/8:1,32,8,f.leaves,from,run.packed,run.scales,run.sums,3072,n,tables);
    };
    // lo que falta por escribir en los canales, se une con la lectura que viene
    bool owed=false;
    NemoRun::Trio owedKeep,owedPut;
    uint64_t owedExtra=0;
    auto read=[&](const NemoRun::Trio& w,uint64_t gain,uint64_t to){
        if(owed) go("nemoTurn",n,1,256,1,at4(run.lanes,9216),at4(run.y,3072),owedExtra,owedKeep,owedPut,w,gain,to,run.packed,run.scales,run.sums);
        else go("nemoRead",n,1,256,1,at4(run.lanes,9216),w.x,w.y,w.z,gain,to,run.packed,run.scales,run.sums);
        owed=false;
    };
    auto write=[&](const NemoRun::Trio& keep,const NemoRun::Trio& put,uint64_t extra){
        owed=true;
        owedKeep=keep;
        owedPut=put;
        owedExtra=extra;
    };
    for(size_t from=0;from<ids.size();from+=n){
        n=(int)std::min<size_t>(run.wide && !everyRow?run.batch:NemoRun::SMALL,ids.size()-from);
        ample=run.wide && n>=run.least;
        // de a pocas palabras la tanda termina donde haya que guardar el chat
        if(!ample) for(int cut : cutRows) if(cut>(int)from && cut<(int)from+n) n=cut-(int)from;
        const int whole=n;
        start=0;
        spots=run.place;
        int at=(int)tokens.size();
        if(!keepReading(from)) broken="generation cancelled";
        queue.streamSync(stream);
        auto open=[&]{for(int r=0;r<n;r++) dequantRow(emb->type,maps[emb->file].base+emb->offset+ids[from+start+r]*(emb->bytes/262144),run.wordsHost+r*3072,3072);};
        if(!ample) open();
        // los trozos terminan tambien donde haya que guardar el chat
        std::vector<int> ends;
        for(int e=0;e<whole;){
            int next=ample?std::min(whole,e+NemoRun::PIECE_ROWS):whole;
            for(int cut : cutRows) if(ample && cut>(int)from+e && cut<(int)from+next) next=cut-(int)from;
            ends.push_back(e=next);
        }
        // cada 64 palabras tienen su lugar, para mirar atras por partes
        for(int p=0;p<(int)ends.size();p++) for(int s=0;s<NemoRun::PIECE_ROWS/NemoRun::SMALL && (ample || !s);s++) run.placeHost[p*(NemoRun::PIECE_ROWS/NemoRun::SMALL)+s]=at+(p?ends[p-1]:0)+s*NemoRun::SMALL;
        auto pieces=[&](auto step){
            for(int p=0;p<(int)ends.size() && broken.empty();p++){
                start=p?ends[p-1]:0;
                n=ends[p]-start;
                spots=run.place+(uint64_t)p*(NemoRun::PIECE_ROWS/NemoRun::SMALL)*4;
                step(p+1==(int)ends.size());
            }
            start=0;
            n=whole;
            spots=run.place;
        };
        owed=false;
        std::fill(run.idsHost,run.idsHost+40*n*10,-1);
        bool last=from+n==ids.size(),speak=everyRow || last;
        uint64_t trail=run.marked && run.marked==n?run.trail:0;
        int skip=everyRow?0:n-1,many=n-skip;
        // con pocas palabras los pasos son siempre los mismos: se graban una vez y se repiten
        const bool replay=n<=NemoRun::FEW && !big() && speak && !measure && run.slotCount>=n*10;
        int mode=((at+n>2048?1+(at+n-1)/4096:0)*8+(shortlist>0?4:0)+(everyRow?2:0)+(trail?1:0))*8+n-1,part=0;
        struct Job{uint64_t up,down;int row,at;};
        // los que no estan en la ram: primero se le piden todos a la vez a windows y luego se acomodan entre varios hilos
        auto call=[&](const NemoRun::Layer& L,const std::vector<int>& all){
            std::vector<WIN32_MEMORY_RANGE_ENTRY> parts;
            for(int e : all) for(const TensorInfo* t : {L.upHome,L.downHome}) parts.push_back({(PVOID)(maps[t->file].base+t->offset+e*(t->bytes/512)),(SIZE_T)(t->bytes/512)});
            if(!parts.empty()) PrefetchVirtualMemory(GetCurrentProcess(),parts.size(),parts.data(),0);
        };
        auto fetch=[&](const NemoRun::Layer& L,int e,char* to){
            nemoFetch(L.upHome,L.upType,maps[L.upHome->file].base+L.upHome->offset,e,L.upBytes,4096,768,to);
            nemoFetch(L.downHome,L.downType,maps[L.downHome->file].base+L.downHome->offset,e,L.downBytes,768,4096,to+L.upBytes);
        };
        auto route=[&](int i){
            NemoRun::Layer& L=run.layers[i];
            // primero se decide que expertos hacen falta, y se traen mientras corre la atencion
            if(L.routed){
                read(L.moeRead,L.moeNorm,run.z);
                fan(L.choose,run.z);
                go("nemoRoute",n,1,512,1,run.scores,L.bias,run.idsSeen+((uint64_t)i*whole+start)*40,at4(run.shares,10),at4(run.latent,768),replay?run.latentSeen:0);
            }
        };
        auto attend=[&](int i){
            NemoRun::Layer& L=run.layers[i];
            read(L.attnRead,L.attnNorm,run.x);
            fan(L.ask,run.x);
            if(L.remembers){
                go("nemoConv",66,1,256,1,run.q,run.k,run.v,L.conv,L.past,run.mixed,n,trail?trail+(L.past-run.recall):0,NemoRun::WHOLE/4);
                go("nemoUnit",12,n,32,8,run.mixed);
                go("nemoRemember",192,1,32,8,L.memory,run.mixed,run.alpha,run.beta,L.a,L.dt,run.answer,n,trail?trail+(L.memory-run.recall):0,NemoRun::WHOLE/4);
                for(int k=0;k<2;k++) if(ample && cutRows[k]==(int)from+start+n && nemoRoom(cutSlots[k])){
                    queue.copyDown((char*)hostSnapshots[cutSlots[k]]+(L.memory-run.recall),L.memory,NemoRun::PIECE,stream);
                    savedTokens[cutSlots[k]]=at+start+n;
                    cutKept[k]=true;
                }
                go("nemoGate",6,n,32,4,run.gate,run.answer,L.memoryNorm,run.packed,run.scales,run.sums);
            }else{
                uint64_t none=0;
                go("nemoCenter",n,1,256,1,run.marks,L.markGain,L.markBias,128,none,L.marks,spots);
                go("nemoStore",n,1,256,1,run.k,run.v,L.cells,spots);
                const int here=at+start;
                bool choose=here+n>2048;
                if(choose){
                    go("nemoCenter",n,1,256,1,run.x,L.askGain,L.askBias,3072,run.marks,none,spots);
                    pack(run.marks,3072,n);
                    mul(L.askMark,run.marks,run.ask);
                }
                for(int s=0;s*NemoRun::SMALL<n;s++){
                    uint64_t skip=(uint64_t)s*NemoRun::SMALL*4,place=spots+s*4;
                    int some=std::min(NemoRun::SMALL,n-s*NemoRun::SMALL),end=here+s*NemoRun::SMALL+some;
                    if(choose){
                        int span=replay?std::min(contextLimit,((at+n-1)/4096+1)*4096):end;
                        go("nemoScan",(span+255)/256,some,256,1,run.ask+skip*512,run.lift+skip*4,L.marks,place,run.notes,span);
                        go("nemoPick",some,1,1024,1,run.notes,place,span,run.list);
                    }
                    go("nemoLook",256,some,256,1,run.q+skip*4096,L.cells,choose?run.list:none,place,run.glance);
                    go("nemoBlend",16,some,256,1,run.glance,run.answer+skip*4096,run.packed+skip*1024,run.scales+skip*128,run.sums+skip*128);
                }
            }
            mul(L.out,run.answer,at4(run.y,3072));
            write(L.attnKeep,L.attnPut,0);
        };
        auto before=[&](int i){
            route(i);
            attend(i);
        };
        auto experts=[&](int i,int first,int count){
            NemoRun::Layer& L=run.layers[i];
            uint64_t mine=run.jobs+first*sizeof(Job);
            uint64_t told=run.jobsSeen+(i*n*10+first)*sizeof(Job);
            go("nemoCall",std::max((n*768+255)/256,(count+255)/256),1,256,1,told,mine,count,run.latent,n*24,run.packed,run.scales,run.sums);
            go(("nemoExpert"+std::to_string(L.upType)).c_str(),512,count,32,8,mine,0,L.upBytes/4096,run.latent,run.packed,run.scales,run.sums,run.middle,4096,768,tables);
            pack(run.middle,4096,count);
            go(("nemoExpert"+std::to_string(L.downType)).c_str(),96,count,32,8,mine,1,L.downBytes/768,run.middle,run.packed,run.scales,run.sums,run.parts,768,4096,tables);
        };
        auto gather=[&](int i){
            NemoRun::Layer& L=run.layers[i];
            if(L.routed){
                go("nemoGather",n,1,256,1,at4(run.parts,7680),at4(run.shares,10),L.routedNorm,at4(run.latent,768),run.packed,run.scales,run.sums,run.jobs,run.handsSeen,replay?run.readySeen:0);
                mul(L.latentUp,at4(run.latent,768),run.extra);
            }
        };
        auto dense=[&](int i){
            NemoRun::Layer& L=run.layers[i];
            if(L.dense){
                read(L.ffnRead,L.ffnNorm,run.x);
                mul(L.up,run.x,run.gate,true);
                pack(run.gate,L.up.rows,n);
                mul(L.down,run.gate,at4(run.y,3072));
                write(L.ffnKeep,L.ffnPut,L.routed?run.extra:0);
            }
        };
        auto tap=[&](int i){
            const int taps[]={0,10,19,29,39};
            for(int t=0;t<5;t++) if(run.draft.ready && taps[t]==i) go("nemoTap",n,1,256,1,at4(run.lanes,9216),at4(run.y,3072),owedExtra,owedKeep,owedPut,run.headRead,at4(run.draft.taps,15360),t);
        };
        auto after=[&](int i){
            gather(i);
            dense(i);
            tap(i);
        };
        // las mejores palabras se eligen en la tarjeta, asi el procesador no ordena las 262144
        const bool brief=run.brief && shortlist>0 && shortlist<=64 && many<=NemoRun::SMALL;
        auto kitGo=[&](const char* name,int x,int y,int block,auto... values){
            void* args[]={(void*)&values...};
            void* fn=kernelFunction(run.kit,name);
            if((!fn || cudaLink().launch(fn,x,y,1,block,1,1,0,stream,args,nullptr)) && broken.empty()) broken=name;
        };
        auto speech=[&]{
            read(run.headRead,run.headNorm,run.x);
            int all=n;
            n=many;
            if(skip) pack(run.x+(uint64_t)skip*3072*4,3072,many);
            mul(run.head,run.x+(uint64_t)skip*3072*4,run.logits);
            n=all;
            if(brief) kitGo("museTop",many,1,512,run.logits,262144,shortlist,1.f,1.e6f,run.brief);
        };
        auto learn=[&]{
            if(run.draft.ready) nemoLearn(n,at4(run.draft.taps,15360),spots,[&](const char* name,int x,int y,void** args){
                void* fn=kernelFunction(run.kit,name);
                if((!fn || cudaLink().launch(fn,x,y,1,name==std::string("museReady")?64:256,1,1,0,stream,args,nullptr)) && broken.empty()) broken=name;
            });
        };
        auto play=[&](auto steps){
            if(!replay){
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
        auto listen=[&](int* wanted){
            auto began=std::chrono::steady_clock::now();
            for(int k=0,turns=0;k<n*10;){
                if(((std::atomic<int>*)wanted)[k].load(std::memory_order_acquire)>=0) k++;
                else if(++turns%256==0){
                    int state=queue.query(stream);
                    if(state && state!=600){
                        broken="the card stopped";
                        break;
                    }
                }
            }
            run.waitMs+=since(began);
        };
        auto enter=[&]{
            if(!start) queue.copyUp(run.place,run.placeHost,ends.size()*(ample?NemoRun::PIECE_ROWS/NemoRun::SMALL:1)*4,stream);
            queue.copyUp(run.words,run.wordsHost,n*3072*4,stream);
            go("nemoEnter",12,n,256,1,run.words,at4(run.lanes,9216));
        };
        // texto largo: cada experto trabaja una vez para todas las palabras que lo pidieron. Primero los que ya estan
        // en la tarjeta, y los demas van pasando por unos pocos puestos mientras la tarjeta sigue con lo suyo
        struct Tile{uint64_t weights;int first,have;};
        struct Crew{int tile,tiles,from,jobs;std::vector<std::pair<int,int>> bring;};
        auto lead=[&](int i){
            NemoRun::Layer& L=run.layers[i];
            int* wanted=run.idsHost+i*n*10;
            listen(wanted);
            if(!broken.empty()) return;
            int asked[512]={},spot[512];
            for(int k=0;k<n*10;k++) asked[wanted[k]]++;
            std::vector<int> order,late;
            for(int e=0;e<512;e++) if(asked[e]) (L.slotOf[e]>=0?order:late).push_back(e);
            L.age(n);
            for(int e=0;e<512;e++) if(asked[e]){
                run.count(i,e,asked[e]);
                L.score[e]+=asked[e]*std::min(1.f,NemoRun::LIFE/float(n));
            }
            run.hits+=order.size();
            run.misses+=late.size();
            const int team=std::min(16,run.slotCount/8);
            std::vector<int> ring(run.slotCount);
            std::iota(ring.begin(),ring.end(),0);
            std::sort(ring.begin(),ring.end(),[&](int a,int b){return L.used[a]!=L.used[b]?L.used[a]<L.used[b]:a<b;});
            ring.resize(std::min<size_t>(team*NemoRun::SETS,late.size()));
            // los que ocupan esos puestos van delante, su lugar hace falta pronto
            std::vector<char> leaves(run.slotCount);
            for(int slot : ring) leaves[slot]=1;
            int front=int(std::stable_partition(order.begin(),order.end(),[&](int e){return leaves[L.slotOf[e]]!=0;})-order.begin());
            const uint64_t one=L.upBytes+L.downBytes;
            char* desk=run.jobsHost+i*NemoRun::desk(n);
            Tile* tiles=(Tile*)desk;
            const int tileRoom=n*10/64+512;
            int *rowOf=(int*)(tiles+tileRoom),*homeOf=rowOf+n*10,tileCount=0,jobCount=0;
            std::vector<Crew> crews;
            auto open=[&]{crews.push_back({tileCount,0,jobCount,0,{}});};
            auto add=[&](int e,uint64_t home){
                Crew& c=crews.back();
                spot[e]=jobCount;
                for(int f=0;f<asked[e];f+=64) tiles[tileCount++]={home,jobCount+f,std::min(64,asked[e]-f)};
                jobCount+=asked[e];
                c.tiles=tileCount-c.tile;
                c.jobs=jobCount-c.from;
            };
            open();
            int first=0;
            for(int k=0;k<(int)order.size();k++){
                if(k==front && k) {open();first=(int)crews.size()-1;}
                add(order[k],L.slots+L.slotOf[order[k]]*one);
            }
            if(front==(int)order.size()) first=(int)crews.size();
            const int stay=(int)crews.size();
            for(int e : late){
                if((int)crews.size()==stay || (int)crews.back().bring.size()==team) open();
                Crew& c=crews.back();
                int slot=ring[(crews.size()-1-stay)%NemoRun::SETS*team+c.bring.size()];
                c.bring.push_back({e,slot});
                add(e,L.slots+slot*one);
            }
            for(int k=0;k<n*10;k++){
                int at=spot[wanted[k]]++;
                rowOf[at]=k/10;
                homeOf[at]=k;
            }
            const uint64_t rowsAt=run.jobs+tileRoom*sizeof(Tile),homesAt=rowsAt+n*40;
            queue.copyUp(run.jobs,desk,tileRoom*sizeof(Tile)+n*80,stream);
            narrow(run.latent,run.thin,768);
            auto work=[&](const Crew& c){
                // en run.middle caben 4096 pedidos, 64 trozos nunca pasan de ahi
                for(int k=c.tile;k<c.tile+c.tiles;k+=64){
                int many=std::min(64,c.tile+c.tiles-k),jobs=tiles[k].first;
                uint64_t list=run.jobs+k*sizeof(Tile);
                go(("nemoWide"+std::to_string(L.upType)).c_str(),32,many,256,1,Task{0,L.upBytes/4096,run.thin,list,rowsAt,homesAt,run.middle,4096,768,2,n,jobs},tables);
                // la bajada de cada experto va justo detras de su subida
                go(("nemoWide"+std::to_string(L.downType)).c_str(),6,many,256,1,Task{L.upBytes,L.downBytes/768,run.middle,list,rowsAt,homesAt,run.parts,768,4096,3,n,jobs},tables);
                }
            };
            std::vector<int> away;
            for(int e : late) if(!L.find(e)) away.push_back(e);
            call(L,away);
            // los del disco llegan en el orden en que suben, de a muchos para que trabajen todos los hilos
            int landed=0,taken=0;
            auto pick=[&]{
                if(taken==landed){
                    // la otra mitad puede estar subiendo todavia, esta tiene que haber subido ya
                    queue.streamSync(copyStream);
                    int many=std::min<int>(NemoRun::LAND,(int)away.size()-landed);
                    pool.run(many,[&](int k){fetch(L,away[landed+k],run.landing+(landed+k)%(NemoRun::LAND*2)*one);});
                    landed+=many;
                }
                return run.landing+taken++%(NemoRun::LAND*2)*one;
            };
            auto bring=[&](int c){
                int set=(c-stay)%NemoRun::SETS;
                if(c-stay>=NemoRun::SETS) queue.streamWait(copyStream,run.freed[set],0);
                for(size_t k=0;k<crews[c].bring.size();k++){
                    auto& b=crews[c].bring[k];
                    const char* home=L.find(b.first);
                    if(L.owner[b.second]>=0) L.slotOf[L.owner[b.second]]=-1;
                    L.owner[b.second]=b.first;
                    L.slotOf[b.first]=b.second;
                    if(queue.copyUp(L.slots+b.second*one,home?home:pick(),one,copyStream)) broken="expert copy";
                }
                queue.eventRecord(run.moved[set],copyStream);
                queue.query(copyStream);
            };
            for(int c=0;c<first;c++) work(crews[c]);
            queue.eventRecord(run.cleared,stream);
            queue.query(stream);
            queue.streamWait(copyStream,run.cleared,0);
            for(int c=stay;c<(int)crews.size() && c<stay+NemoRun::SETS;c++) bring(c);
            pieces([&](bool){
                owed=false;
                attend(i);
                dense(i);
            });
            for(int c=first;c<(int)crews.size();c++){
                if(c>=stay) queue.streamWait(stream,run.moved[(c-stay)%NemoRun::SETS],0);
                work(crews[c]);
                if(c<stay) continue;
                queue.eventRecord(run.freed[(c-stay)%NemoRun::SETS],stream);
                if(c+NemoRun::SETS<(int)crews.size()) bring(c+NemoRun::SETS);
            }
            // los menos pedidos dejan su puesto primero la proxima vez
            for(int slot=0;slot<run.slotCount;slot++) if(L.owner[slot]>=0 && asked[L.owner[slot]]) L.used[slot]=run.clock+asked[L.owner[slot]];
        };
        for(int i=0,behind=-1;ample && i<=40 && broken.empty();i++){
            int stop=i;
            while(stop<40 && !run.layers[stop].routed) stop++;
            // lo que quedo por escribir es igual para todos los trozos
            const auto keep=owedKeep,put=owedPut;
            pieces([&](bool end){
                if(behind<0){
                    queue.streamSync(stream);
                    open();
                    enter();
                    owed=false;
                }else{
                    write(keep,put,run.extra);
                    gather(behind);
                    tap(behind);
                }
                for(int l=i;l<stop;l++){
                    attend(l);
                    dense(l);
                    tap(l);
                }
                if(stop<40) route(stop);
                else{
                    if(end && speak){
                        skip=n-1;
                        ample=false;
                        speech();
                        ample=true;
                    }
                    learn();
                }
            });
            if(stop<40 && broken.empty()) lead(stop);
            if(stopGenerating && broken.empty()) broken="generation cancelled";
            behind=i=stop;
        }
        if(ample) run.clock+=n+1;
        // cada tramo va desde los expertos de una capa hasta que la siguiente decide los suyos
        int waiting=-1;
        bool aidSent=false;
        for(int i=ample?41:0;i<=40 && broken.empty();){
            int stop=i;
            while(stop<40 && !run.layers[stop].routed) stop++;
            play([&]{
                if(!i) enter();
                if(waiting>=0){
                    if(replay) experts(waiting,0,n*10);
                    after(waiting);
                }
                for(int l=i;l<=std::min(stop,39);l++){
                    before(l);
                    if(l<stop) after(l);
                }
                if(stop==40 && speak) speech();
                if(stop==40) learn();
            });
            // la tarjeta ya sigue con los suyos y con la capa que viene, mientras la cpu hace los que faltaban
            if(!run.calls.empty() || !run.help.asks.empty()){
                queue.query(stream);
                auto began=std::chrono::steady_clock::now();
                if(!run.calls.empty()) run.hands.work(pool,run.calls,run.latentHost,n);
                run.handsMs+=since(began);
                run.helped+=run.calls.size();
                run.calls.clear();
                if(!run.help.asks.empty()) nemoAidLand(waiting,aidSent,n);
                run.ready->store(1,std::memory_order_release);
            }
            if(stop==40) break;
            waiting=stop;
            i=stop+1;
            NemoRun::Layer& L=run.layers[stop];
            int* wanted=run.idsHost+stop*n*10;
            listen(wanted);
            L.age(n);
            for(int k=0;k<n*10;k++) L.score[wanted[k]]++;
            Job* jobs=(Job*)run.jobsHost+stop*n*10;
            // el que falta se queda en la ram en lugar del que menos piden de los que hoy no hacen falta
            std::vector<int> away;
            if((int)L.lives.size()<512){
                std::vector<char> asked(512);
                for(int k=0;k<n*10;k++) asked[wanted[k]]=1;
                for(int e=0;e<512;e++) if(asked[e] && L.slotOf[e]<0 && !L.find(e)) away.push_back(e);
                if(!away.empty()){
                    call(L,away);
                    std::vector<int> quiet;
                    for(int h=0;h<(int)L.lives.size();h++) if(!asked[L.lives[h]]) quiet.push_back(h);
                    int swaps=(int)std::min(away.size(),quiet.size());
                    std::partial_sort(quiet.begin(),quiet.begin()+swaps,quiet.end(),[&](int a,int b){return L.score[L.lives[a]]<L.score[L.lives[b]];});
                    queue.streamSync(copyStream);
                    for(int k=0;k<swaps;k++){
                        L.homeOf[L.lives[quiet[k]]]=-1;
                        L.lives[quiet[k]]=away[k];
                        L.homeOf[away[k]]=quiet[k];
                    }
                    pool.run(swaps,[&](int k){fetch(L,away[k],L.find(away[k]));});
                }
            }
            const bool share=replay && NemoHands::knows(L.upType) && NemoHands::knows(L.downType);
            // si no caben todos los que piden estas palabras se hace en varias tandas
            for(int done=0;done<n*10 && broken.empty();){
                run.clock++;
                if(done) queue.streamSync(stream);
                int first=done,sent=0;
                for(;done<n*10;done++){
                    int e=wanted[done],slot=L.slotOf[e];
                    run.count(stop,e,1);
                    int weak=slot<0?L.weakest(run.clock):-1;
                    if(slot<0 && share && L.find(e) && (weak<0 || (L.owner[weak]>=0 && L.score[e]<=L.score[L.owner[weak]]+1))){
                        const uint8_t* up=(const uint8_t*)L.find(e);
                        if(run.help.where[stop*512+e]) run.help.asks.push_back({e,done/10,run.handsHost+done*768});
                        else run.calls.push_back({up,up+L.upBytes,L.upType,L.downType,L.upBytes/4096,L.downBytes/768,done/10,run.handsHost+done*768});
                        jobs[done]={0,0,done/10,done};
                        continue;
                    }
                    if(slot<0){
                        slot=weak;
                        if(slot<0) break;
                        if(L.owner[slot]>=0) L.slotOf[L.owner[slot]]=-1;
                        L.owner[slot]=e;
                        L.slotOf[e]=slot;
                        uint64_t one=L.upBytes+L.downBytes,to=L.slots+slot*one;
                        if(const char* home=L.find(e)) queue.copyUp(to,home,one,copyStream);
                        else{
                            std::vector<char> made(one);
                            fetch(L,e,made.data());
                            cudaLink().copyUp(to,made.data(),one);
                        }
                        sent++;
                        run.misses++;
                    }else run.hits++;
                    L.used[slot]=run.clock;
                    uint64_t home=L.slots+slot*(L.upBytes+L.downBytes);
                    jobs[done]={home,home+L.upBytes,done/10,done};
                }
                run.ready->store(run.calls.empty() && run.help.asks.empty(),std::memory_order_release);
                if(sent){
                    queue.eventRecord(moved[0],copyStream);
                    // windows guarda los envios un rato, asi sale ya y corre mientras la atencion
                    queue.query(copyStream);
                    queue.streamWait(stream,moved[0],0);
                }
                if(!replay) experts(stop,first,done-first);
            }
            if(!run.help.asks.empty()) aidSent=nemoAidLaunch(stop,n);
        }
        if(measure){
            queue.streamSync(stream);
            for(size_t i=0;i<run.timed.size();i++){
                float ms=0;
                queue.eventElapsed(&ms,run.clocks[i].first,run.clocks[i].second);
                auto& s=run.spent[run.timed[i]];
                s.first+=ms;
                s.second++;
            }
            run.timed.clear();
            if(ample){
                std::map<std::string,double> sums;
                double all=0;
                for(auto& s : run.spent){
                    sums[s.first.substr(0,s.first.find(' '))]+=s.second.first;
                    all+=s.second.first;
                }
                std::cout<<"nemo: "<<n<<" tokens, card busy "<<(int)all<<" ms:";
                for(auto& s : sums) if(s.second>all/50) std::cout<<" "<<s.first<<" "<<(int)s.second;
                std::cout<<", waiting for the routing "<<(int)run.waitMs<<" ms"<<std::endl;
                run.spent.clear();
                run.waitMs=0;
            }
        }
        if(broken.empty() && speak){
            size_t old=result.size();
            size_t size=(size_t)many*(brief?2*shortlist:262144);
            result.resize(old+size);
            if(queue.streamSync(stream) || cudaLink().copyDown(result.data()+old,brief?run.brief:run.logits,size*4)) broken="the card stopped";
        }
        if(!broken.empty()){
            reset();
            problem="Nemo failed: "+broken;
            return {};
        }
        tokens.insert(tokens.end(),ids.begin()+from,ids.begin()+from+n);
        for(int k=0;k<2;k++) if(!ample && cutRows[k]==(int)from+n && nemoKeep(cutSlots[k],true)) cutKept[k]=true;
    }
    return result;
}
