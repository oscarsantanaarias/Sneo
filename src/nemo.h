#pragma once
#include <numeric>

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
template<int T> __device__ __forceinline__ float nemoSmooth(const u8* line,int cols,const float* x,const i8* packed,const float* scales){
    const u32* low=(const u32*)line;
    const u32* high=(const u32*)(line+cols/2);
    const i8* mark=(const i8*)(line+cols/2+cols/4);
    const u16* factor=(const u16*)(T==114?line+cols/2+cols/4+cols/16:line+cols);
    float sum=0;
    for(int u=threadIdx.x;u<cols/32;u+=32){
#ifdef NEMO_EXACT
        for(int i=0;i<32;i++){
            int m=i/4,k=8*(i%4);
            if(T==108) sum+=x[32*u+i]*((i8)(low[8*u+m]>>k))*half(factor[u]);
            else sum+=x[32*u+i]*(int)((((low[4*u+m/2]>>(4*(m%2)+k))&15)|(((high[2*u+m/4]>>(2*(m%4)+k))&3)<<4))-32)*mark[2*u+i/16]*half(factor[u/8]);
        }
        continue;
#endif
        int4 qa=((const int4*)(packed+32*u))[0],qb=((const int4*)(packed+32*u))[1];
        int q[8]={qa.x,qa.y,qa.z,qa.w,qb.x,qb.y,qb.z,qb.w};
        if(T==108){
            uint4 wa=((const uint4*)low)[2*u],wb=((const uint4*)low)[2*u+1];
            u32 w[8]={wa.x,wa.y,wa.z,wa.w,wb.x,wb.y,wb.z,wb.w};
            int dot=0;
            #pragma unroll
            for(int i=0;i<8;i++) dot=__dp4a((int)w[i],q[i],dot);
            sum+=scales[u]*half(factor[u])*dot;
            continue;
        }
        uint4 all=((const uint4*)low)[u];
        uint2 tops=((const uint2*)high)[u];
        u32 lows[4]={all.x,all.y,all.z,all.w};
        int both=0;
        #pragma unroll
        for(int side=0;side<2;side++){
            int dot=0;
            u32 top=side?tops.y:tops.x;
            #pragma unroll
            for(int i=0;i<2;i++){
                u32 w=lows[2*side+i];
                int a=q[4*side+2*i],b=q[4*side+2*i+1];
                dot=__dp4a((int)((w&0x0F0F0F0Fu)|((top>>(4*i))&0x03030303u)<<4),a,dot);
                dot=__dp4a((int)(((w>>4)&0x0F0F0F0Fu)|((top>>(4*i+2))&0x03030303u)<<4),b,dot);
                dot=__dp4a((int)0xE0E0E0E0u,a,dot);
                dot=__dp4a((int)0xE0E0E0E0u,b,dot);
            }
            both+=dot*mark[2*u+side];
        }
        sum+=scales[u]*half(factor[u/8])*both;
    }
    for(int n=16;n;n>>=1) sum+=__shfl_down_sync(0xffffffff,sum,n);
    return sum;
}

__device__ __forceinline__ float nemoFive(const u8* line,int cols,const float* x,const i8* packed,const float* scales,const int* sums){
    const uint4* low=(const uint4*)line;
    const u32* high=(const u32*)(line+cols/2);
    const u8* step=line+cols/2+cols/8;
    const u16* factor=(const u16*)(step+cols/16);
    float sum=0;
    for(int u=threadIdx.x;u<cols/32;u+=32){
        float d=half(factor[u/8*2])*step[2*u],m=half(factor[u/8*2+1])*step[2*u+1];
        uint4 w=low[u];
        u32 lows[4]={w.x,w.y,w.z,w.w},top=high[u];
#ifdef NEMO_EXACT
        for(int i=0;i<32;i++) sum+=x[32*u+i]*(d*(((lows[i/8]>>(4*(i/4%2)+8*(i%4)))&15)|(((top>>(i/4+8*(i%4)))&1)<<4))-m);
        continue;
#endif
        const int4* q=(const int4*)(packed+32*u);
        int4 a=q[0],b=q[1];
        int from[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w},dot=0;
        #pragma unroll
        for(int i=0;i<8;i++) dot=__dp4a((int)(((lows[i/2]>>(4*(i%2)))&0x0F0F0F0Fu)|(((top>>i)&0x01010101u)<<4)),from[i],dot);
        sum+=scales[u]*(d*dot-m*sums[u]);
    }
    for(int n=16;n;n>>=1) sum+=__shfl_down_sync(0xffffffff,sum,n);
    return sum;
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
    for(int n=16;n;n>>=1) sum+=__shfl_down_sync(0xffffffff,sum,n);
    return sum;
}

template<int T> __device__ __forceinline__ float nemoLine(const u8* line,int cols,const float* x,const i8* packed,const float* scales,const int* sums,const GridTables& t){
    if(T==113) return nemoFive(line,cols,x,packed,scales,sums);
    if(T==118) return nemoThree(line,cols,x,packed,scales,t);
    if(T>100) return nemoSmooth<T>(line,cols,x,packed,scales);
    if(T==0 || T==30){
        float sum=0;
        for(int i=threadIdx.x;i<cols;i+=32) sum+=x[i]*(T==0?((const float*)line)[i]:__uint_as_float((u32)((const u16*)line)[i]<<16));
        for(int n=16;n;n>>=1) sum+=__shfl_down_sync(0xffffffff,sum,n);
        return sum;
    }
    const int per=T==10?8:groupsPerBlock(T),bytes=T==10?84:blockBytes(T);
    float sum=0;
    for(int u=threadIdx.x;u<cols/32;u+=32){
        const u8* block=line+(u64)(u/per)*bytes;
#ifdef NEMO_EXACT
        sum+=nemoWhole<T>(block,u%per,x+32*u,t);
        continue;
#endif
        if(T==0 || T==30) sum+=dotGroup(T,block,u%per,x+32*u,t);
        else{
            const int* from=(const int*)(packed+32*u);
            int q[8];
            #pragma unroll
            for(int i=0;i<8;i++) q[i]=from[i];
            sum+=nemoGroup<T>(block,u%per,q,scales[u],sums[u],t);
        }
    }
    for(int n=16;n;n>>=1) sum+=__shfl_down_sync(0xffffffff,sum,n);
    return sum;
}

__device__ __forceinline__ float nemoBent(float v){
    v=16*tanhf(fmaxf(v,0.f)/16);
    return v*v;
}

struct NemoJob{u64 up,down;int row,at;};

template<int T> __device__ __forceinline__ void nemoMul(const u8* weights,u64 stride,const float* x,const i8* packed,const float* scales,const int* sums,float* out,int rows,int cols,int bend,GridTables t){
    int row=blockIdx.x*8+threadIdx.y,n=blockIdx.y;
    if(row>=rows) return;
    u64 at=(u64)cols*n;
    float sum=nemoLine<T>(weights+stride*row,cols,x+at,packed+at,scales+at/32,sums+at/32,t);
    if(!threadIdx.x) out[(u64)rows*n+row]=bend?nemoBent(sum):sum;
}

// un experto por columna de la malla: la subida lee la fila de su palabra, la bajada lee lo que dejo la subida
template<int T> __device__ __forceinline__ void nemoExpert(const NemoJob* jobs,int down,u64 stride,const float* x,const i8* packed,const float* scales,const int* sums,float* out,int rows,int cols,GridTables t){
    int row=blockIdx.x*8+threadIdx.y,n=blockIdx.y;
    if(row>=rows) return;
    NemoJob job=jobs[n];
    u64 at=(u64)cols*(down?n:job.row);
    float sum=nemoLine<T>((const u8*)(down?job.down:job.up)+stride*row,cols,x+at,packed+at,scales+at/32,sums+at/32,t);
    if(!threadIdx.x) out[(u64)rows*(down?job.at:n)+row]=down?sum:nemoBent(sum);
}

#define NEMO_TYPE(T) \
extern "C" __global__ void nemoMul##T(const u8* w,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,int r,int n,int b,GridTables t){nemoMul<T>(w,s,x,p,c,m,o,r,n,b,t);} \
extern "C" __global__ void nemoExpert##T(const NemoJob* j,int d,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,int r,int n,GridTables t){nemoExpert<T>(j,d,s,x,p,c,m,o,r,n,t);}
NEMO_TYPE(0) NEMO_TYPE(8) NEMO_TYPE(10) NEMO_TYPE(11) NEMO_TYPE(12) NEMO_TYPE(13) NEMO_TYPE(14) NEMO_TYPE(16) NEMO_TYPE(17) NEMO_TYPE(18) NEMO_TYPE(20) NEMO_TYPE(21) NEMO_TYPE(22) NEMO_TYPE(23) NEMO_TYPE(30) NEMO_TYPE(39)
extern "C" __global__ void nemoMul108(const u8* w,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,int r,int n,int b,GridTables t){nemoMul<108>(w,s,x,p,c,m,o,r,n,b,t);}
extern "C" __global__ void nemoMul113(const u8* w,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,int r,int n,int b,GridTables t){nemoMul<113>(w,s,x,p,c,m,o,r,n,b,t);}
extern "C" __global__ void nemoExpert118(const NemoJob* j,int d,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,int r,int n,GridTables t){nemoExpert<118>(j,d,s,x,p,c,m,o,r,n,t);}
extern "C" __global__ void nemoMul114(const u8* w,u64 s,const float* x,const i8* p,const float* c,const int* m,float* o,int r,int n,int b,GridTables t){nemoMul<114>(w,s,x,p,c,m,o,r,n,b,t);}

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
extern "C" __global__ void nemoFan(const NemoLeaf* leaves,const float* x,const i8* packed,const float* scales,const int* sums,int cols,GridTables t){
    int b=blockIdx.x,n=blockIdx.y;
    while(b>=leaves->start+(leaves->rows+7)/8) leaves++;
    NemoLeaf m=*leaves;
    int row=(b-m.start)*8+threadIdx.y;
    if(row>=m.rows) return;
    const u8* line=(const u8*)m.weights+m.stride*row;
    u64 at=(u64)cols*n;
    x+=at;packed+=at;scales+=at/32;sums+=at/32;
    float v=m.type==114?nemoLine<114>(line,cols,x,packed,scales,sums,t):m.type==108?nemoLine<108>(line,cols,x,packed,scales,sums,t):
        m.type==30?nemoLine<30>(line,cols,x,packed,scales,sums,t):nemoLine<0>(line,cols,x,packed,scales,sums,t);
    if(!threadIdx.x) ((float*)m.out)[(u64)m.rows*n+row]=v;
}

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
extern "C" __global__ void nemoRoute(const float* scores,const float* bias,int* ids,float* shares){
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

extern "C" __global__ void nemoGather(const float* parts,const float* shares,const float* gain,float* out,i8* packed,float* scales,int* sums){
    __shared__ float share[256];
    int r=blockIdx.x;
    float v[3]={0,0,0},sum=0;
    for(int i=0;i<3;i++){
        for(int k=0;k<10;k++) v[i]+=shares[r*10+k]*parts[(u64)(r*10+k)*768+i*256+threadIdx.x];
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
extern "C" __global__ void nemoConv(const float* q,const float* k,const float* v,const float* conv,float* past,float* out,int n){
    int c=blockIdx.x*256+threadIdx.x;
    float a=past[3*c],b=past[3*c+1],d=past[3*c+2];
    const float* w=conv+4*c;
    for(int r=0;r<n;r++){
        float x=c<3072?q[r*3072+c]:c<12288?k[r*9216+c-3072]:v[r*4608+c-12288];
        float y=a*w[0]+b*w[1]+d*w[2]+x*w[3];
        out[(u64)r*16896+c]=y/(1+expf(-y));
        a=b;b=d;d=x;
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
extern "C" __global__ void nemoRemember(float* memory,const float* mixed,const float* alpha,const float* beta,const float* a,const float* dt,float* out,int n){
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

// las 2048 mejores: busca la nota de corte por partes y entre iguales gana la mas antigua
extern "C" __global__ void nemoPick(const float* scores,const int* place,int room,int* list){
    int at=*place;
    __shared__ int bins[2048],base,left,taken;
    __shared__ u32 cut;
    __shared__ u8 same[1024];
    int t=threadIdx.x,r=blockIdx.x,count=at+r+1;
    scores+=(u64)r*room;
    list+=r*2048;
    if(count<=2048){
        for(int c=t;c<count;c+=1024) list[c]=c;
        return;
    }
    if(!t){cut=0;left=2048;taken=0;base=0;}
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
        if(!t){
            int b=(1<<bits)-1;
            while(b>0 && bins[b]<left) left-=bins[b--];
            cut=(cut<<bits)|b;
        }
        __syncthreads();
        shift=step?0:10;
    }
    u32 edge=cut;
    for(int c=t;c<((count+1023)&~1023);c+=1024){
        u32 k=c<count?nemoKey(scores[c]):0;
        if(c<count && k>edge) list[atomicAdd(&taken,1)]=c;
        same[t]=c<count && k==edge;
        int before=base;
        __syncthreads();
        if(before<left && same[t]){
            int mine=before;
            for(int i=0;i<t;i++) mine+=same[i];
            if(mine<left) list[2047-mine]=c;
            atomicAdd(&base,1);
        }
        __syncthreads();
    }
}

extern "C" __global__ void nemoLook(const float* ask,const u16* cells,const int* list,const int* place,float* out,i8* packed,float* scales,int* sums){
    int at=*place;
    __shared__ float score[2048],share[256];
    int t=threadIdx.x,r=blockIdx.y,count=min(at+r+1,2048);
    const float* q=ask+r*4096+blockIdx.x*256;
    float peak=-1e30f;
    for(int i=t;i<count;i+=256){
        const u16* k=cells+(u64)(list?list[r*2048+i]:i)*512;
        float dot=0;
        for(int d=0;d<256;d++) dot+=q[d]*half(k[d]);
        score[i]=dot/16;
        peak=fmaxf(peak,score[i]);
    }
    share[t]=peak;
    __syncthreads();
    for(int n=128;n;n>>=1){
        if(t<n) share[t]=fmaxf(share[t],share[t+n]);
        __syncthreads();
    }
    peak=share[0];
    __syncthreads();
    float sum=0;
    for(int i=t;i<count;i+=256){
        score[i]=expf(score[i]-peak);
        sum+=score[i];
    }
    float all=nemoSum(share,sum),v=0;
    for(int i=0;i<count;i++) v+=score[i]*half(cells[(u64)(list?list[r*2048+i]:i)*512+256+t]);
    out[r*4096+blockIdx.x*256+t]=v/all;
    nemoTight(v/all,(u64)r*4096+blockIdx.x*256+(t&~31),packed,scales,sums);
}
)";

struct NemoRun {
    static constexpr int BATCH = 64;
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
    };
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
        char* ram = nullptr;
        int slotOf[512];
        std::vector<int> owner;
        std::vector<uint64_t> used;
    };
    std::vector<Layer> layers;
    Matrix head;
    Trio headRead;
    uint64_t headNorm = 0;
    int slotCount = 0;
    uint64_t clock = 0;
    uint64_t hits = 0, misses = 0;
    double waitMs = 0;
    std::map<std::string, std::pair<double, int>> spent;   // SNEO_NEMO_PROFILE: tiempo de cada pieza con el reloj de la tarjeta
    std::vector<std::pair<void*, void*>> clocks;
    std::vector<std::string> timed;
    int* idsHost = nullptr;
    uint64_t idsSeen = 0, jobsSeen = 0;   // la misma ram vista desde la tarjeta
    char* jobsHost = nullptr;
    float* wordsHost = nullptr;
    uint64_t words, lanes, x, z, q, k, v, gate, alpha, beta, mixed, answer, y, extra, latent, scores, shares, parts, middle, jobs, marks, ask, lift, notes, list, packed, scales, sums, logits, place;
    int* placeHost = nullptr;
    std::map<int, void*> graphs;   // lo grabado para una palabra: modo * 64 + tramo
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
}

inline bool GpuModel::loadNemo(){
    nemo=true;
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
    if(!useCuda() || !queue.ready || !buildModule(std::string(quantKernelSource)+(std::getenv("SNEO_NEMO_EXACT")?"\n#define NEMO_EXACT\n":"")+nemoSource,module)){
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
            L.memory=grab(1536*128*4);
            L.past=grab(16896*3*4);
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

    const uint64_t N=NemoRun::BATCH;
    auto room=[&](std::initializer_list<std::pair<uint64_t*,uint64_t>> all){
        for(auto& a : all) if(!(*a.first=grab(a.second*4))) return false;
        return true;
    };
    if(!room({{&run.words,N*3072},{&run.lanes,N*9216},{&run.x,N*3072},{&run.z,N*3072},{&run.q,N*4096},{&run.k,N*9216},{&run.v,N*4608},
              {&run.gate,N*12288},{&run.alpha,N*24},{&run.beta,N*72},{&run.mixed,N*16896},{&run.answer,N*4096},{&run.y,N*3072},{&run.extra,N*3072},
              {&run.latent,N*768},{&run.scores,N*512},{&run.shares,N*10},{&run.parts,N*10*768},{&run.middle,N*10*4096},
              {&run.jobs,N*60*40},{&run.marks,N*3072},{&run.ask,N*512},{&run.lift,N*4},{&run.notes,N*contextLimit},{&run.list,N*2048},
              {&run.packed,N*10*1024},{&run.scales,N*10*128},{&run.sums,N*10*128},{&run.place,1},{&run.logits,(uint64_t)std::max(1,verifyLimit)*262144}})) return false;
    run.idsHost=(int*)pin(N*40*40);
    run.placeHost=(int*)pin(4);
    run.jobsHost=pin(N*240*40);
    run.wordsHost=(float*)pin(N*3072*4);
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

    // el resto de la tarjeta es para los expertos, el mismo numero de puestos en cada capa
    size_t freeNow=0,total=0;
    cu.info(&freeNow,&total);
    uint64_t spare=(uint64_t)700<<20;
    run.slotCount=(int)std::min<uint64_t>(512,freeNow>spare?(freeNow-spare)/each:0);
    if(run.slotCount<24){
        problem="Insufficient GPU memory for the Nemo experts";
        return false;
    }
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
        L.ram=pin(one*512);
        if(L.ram){
            held+=one*512;
            homes.push_back(i);
        }
    }
    for(int n=0;n<6;n++) readers.emplace_back([&]{
        for(int at;(at=next++)<(int)homes.size();){
            NemoRun::Layer& L=run.layers[homes[at]];
            const uint8_t* up=maps[L.upHome->file].base+L.upHome->offset;
            const uint8_t* down=maps[L.downHome->file].base+L.downHome->offset;
            for(uint64_t e=0;e<512;e++){
                nemoFetch(L.upHome,L.upType,up,e,L.upBytes,4096,768,L.ram+e*(L.upBytes+L.downBytes));
                nemoFetch(L.downHome,L.downType,down,e,L.downBytes,768,4096,L.ram+e*(L.upBytes+L.downBytes)+L.upBytes);
            }
        }
    });
    for(auto& r : readers) r.join();
    std::cout<<"nemo: "<<run.slotCount<<" of 512 experts per layer on the card, "<<(held>>20)<<" MB of experts in pinned ram"<<std::endl;
    ready=true;
    nemoClear();
    return true;
}

inline void GpuModel::nemoClose(){
    if(!nemoRun) return;
    CudaQueue& queue=cudaQueue();
    for(auto& g : nemoRun->graphs) if(g.second) queue.execDestroy(g.second);
    for(auto& c : nemoRun->clocks){
        queue.eventDestroy(c.first);
        queue.eventDestroy(c.second);
    }
    nemoRun.reset();
}

inline void GpuModel::nemoClear(){
    if(!nemoRun || !useCuda()) return;
    cudaQueue().streamSync(stream);
    for(NemoRun::Layer& L : nemoRun->layers) if(L.remembers){
        cudaLink().memset(L.memory,0,1536*128*4);
        cudaLink().memset(L.past,0,16896*3*4);
    }
}

inline std::vector<float> GpuModel::forwardNemo(const std::vector<int>& ids,const std::vector<int>& positions){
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
    int n=0;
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
    auto pack=[&](uint64_t from,int width,int many){
        go("quantizeInput",width*many/256,1,32,8,from,width*many,run.packed,run.scales,run.sums);
    };
    auto mul=[&](const NemoRun::Matrix& m,uint64_t from,uint64_t to,bool bend=false){
        go(("nemoMul"+std::to_string(m.type)).c_str(),(m.rows+7)/8,n,32,8,m.at,m.stride,from,run.packed,run.scales,run.sums,to,m.rows,m.cols,(int)bend,tables);
    };
    auto fan=[&](const NemoRun::Fan& f,uint64_t from){
        go("nemoFan",f.blocks,n,32,8,f.leaves,from,run.packed,run.scales,run.sums,3072,tables);
    };
    // lo que falta por escribir en los canales, se une con la lectura que viene
    bool owed=false;
    NemoRun::Trio owedKeep,owedPut;
    uint64_t owedExtra=0;
    auto read=[&](const NemoRun::Trio& w,uint64_t gain,uint64_t to){
        if(owed) go("nemoTurn",n,1,256,1,run.lanes,run.y,owedExtra,owedKeep,owedPut,w,gain,to,run.packed,run.scales,run.sums);
        else go("nemoRead",n,1,256,1,run.lanes,w.x,w.y,w.z,gain,to,run.packed,run.scales,run.sums);
        owed=false;
    };
    auto write=[&](const NemoRun::Trio& keep,const NemoRun::Trio& put,uint64_t extra){
        owed=true;
        owedKeep=keep;
        owedPut=put;
        owedExtra=extra;
    };
    for(size_t from=0;from<ids.size();from+=n){
        n=(int)std::min<size_t>(NemoRun::BATCH,ids.size()-from);
        int at=(int)tokens.size();
        if(stopGenerating) broken="generation cancelled";
        queue.streamSync(stream);
        for(int r=0;r<n;r++) dequantRow(emb->type,maps[emb->file].base+emb->offset+ids[from+r]*(emb->bytes/262144),run.wordsHost+r*3072,3072);
        *run.placeHost=at;
        owed=false;
        std::fill(run.idsHost,run.idsHost+40*NemoRun::BATCH*10,-1);
        bool last=from+n==ids.size(),speak=everyRow || last;
        int skip=everyRow?0:n-1,many=n-skip;
        struct Job{uint64_t up,down;int row,at;};
        auto before=[&](int i){
            NemoRun::Layer& L=run.layers[i];
            // primero se decide que expertos hacen falta, y se traen mientras corre la atencion
            if(L.routed){
                read(L.moeRead,L.moeNorm,run.z);
                fan(L.choose,run.z);
                go("nemoRoute",n,1,512,1,run.scores,L.bias,run.idsSeen+(uint64_t)i*NemoRun::BATCH*40,run.shares);
            }
            read(L.attnRead,L.attnNorm,run.x);
            fan(L.ask,run.x);
            if(L.remembers){
                go("nemoConv",66,1,256,1,run.q,run.k,run.v,L.conv,L.past,run.mixed,n);
                go("nemoUnit",12,n,32,8,run.mixed);
                go("nemoRemember",192,1,32,8,L.memory,run.mixed,run.alpha,run.beta,L.a,L.dt,run.answer,n);
                go("nemoGate",6,n,32,4,run.gate,run.answer,L.memoryNorm,run.packed,run.scales,run.sums);
            }else{
                uint64_t none=0;
                go("nemoCenter",n,1,256,1,run.marks,L.markGain,L.markBias,128,none,L.marks,run.place);
                go("nemoStore",n,1,256,1,run.k,run.v,L.cells,run.place);
                bool choose=at+n>2048;
                if(choose){
                    int span=n==1?std::min(contextLimit,(at/4096+1)*4096):at+n;
                    go("nemoCenter",n,1,256,1,run.x,L.askGain,L.askBias,3072,run.marks,none,run.place);
                    pack(run.marks,3072,n);
                    mul(L.askMark,run.marks,run.ask);
                    go("nemoScan",(span+255)/256,n,256,1,run.ask,run.lift,L.marks,run.place,run.notes,span);
                    go("nemoPick",n,1,1024,1,run.notes,run.place,span,run.list);
                }
                go("nemoLook",16,n,256,1,run.q,L.cells,choose?run.list:none,run.place,run.answer,run.packed,run.scales,run.sums);
            }
            mul(L.out,run.answer,run.y);
            write(L.attnKeep,L.attnPut,0);
        };
        auto experts=[&](int i,int first,int count){
            NemoRun::Layer& L=run.layers[i];
            uint64_t mine=run.jobs+first*sizeof(Job);
            uint64_t told=run.jobsSeen+(i*NemoRun::BATCH*10+first)*sizeof(Job);
            go("nemoCall",std::max((n*768+255)/256,(count+255)/256),1,256,1,told,mine,count,run.latent,n*24,run.packed,run.scales,run.sums);
            go(("nemoExpert"+std::to_string(L.upType)).c_str(),512,count,32,8,mine,0,L.upBytes/4096,run.latent,run.packed,run.scales,run.sums,run.middle,4096,768,tables);
            pack(run.middle,4096,count);
            go(("nemoExpert"+std::to_string(L.downType)).c_str(),96,count,32,8,mine,1,L.downBytes/768,run.middle,run.packed,run.scales,run.sums,run.parts,768,4096,tables);
        };
        auto after=[&](int i){
            NemoRun::Layer& L=run.layers[i];
            if(L.routed){
                go("nemoGather",n,1,256,1,run.parts,run.shares,L.routedNorm,run.latent,run.packed,run.scales,run.sums);
                mul(L.latentUp,run.latent,run.extra);
            }
            if(L.dense){
                read(L.ffnRead,L.ffnNorm,run.x);
                mul(L.up,run.x,run.gate,true);
                pack(run.gate,L.up.rows,n);
                mul(L.down,run.gate,run.y);
                write(L.ffnKeep,L.ffnPut,L.routed?run.extra:0);
            }
        };
        auto speech=[&]{
            read(run.headRead,run.headNorm,run.x);
            if(skip) pack(run.x+(uint64_t)skip*3072*4,3072,many);
            int all=n;
            n=many;
            mul(run.head,run.x+(uint64_t)skip*3072*4,run.logits);
            n=all;
        };
        // con una sola palabra los pasos son siempre los mismos: se graban una vez y se repiten
        bool replay=n==1 && speak && !measure;
        int mode=at+n>2048?1+at/4096:0,part=0;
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
        // cada tramo va desde los expertos de una capa hasta que la siguiente decide los suyos
        int waiting=-1;
        for(int i=0;i<=40 && broken.empty();){
            int stop=i;
            while(stop<40 && !run.layers[stop].routed) stop++;
            play([&]{
                if(!i){
                    queue.copyUp(run.place,run.placeHost,4,stream);
                    queue.copyUp(run.words,run.wordsHost,n*3072*4,stream);
                    go("nemoEnter",12,n,256,1,run.words,run.lanes);
                }
                if(waiting>=0){
                    if(replay) experts(waiting,0,10);
                    after(waiting);
                }
                for(int l=i;l<=std::min(stop,39);l++){
                    before(l);
                    if(l<stop) after(l);
                }
                if(stop==40 && speak) speech();
            });
            if(stop==40) break;
            waiting=stop;
            i=stop+1;
            NemoRun::Layer& L=run.layers[stop];
            int* wanted=run.idsHost+stop*NemoRun::BATCH*10;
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
            Job* jobs=(Job*)run.jobsHost+stop*NemoRun::BATCH*10;
            // si no caben todos los que piden estas palabras se hace en varias tandas
            for(int done=0;done<n*10 && broken.empty();){
                run.clock++;
                if(done) queue.streamSync(stream);
                int first=done,sent=0;
                for(;done<n*10;done++){
                    int e=wanted[done],slot=L.slotOf[e];
                    if(slot<0){
                        slot=int(std::min_element(L.used.begin(),L.used.end())-L.used.begin());
                        if(L.used[slot]==run.clock) break;
                        if(L.owner[slot]>=0) L.slotOf[L.owner[slot]]=-1;
                        L.owner[slot]=e;
                        L.slotOf[e]=slot;
                        uint64_t one=L.upBytes+L.downBytes,to=L.slots+slot*one;
                        if(L.ram) queue.copyUp(to,L.ram+e*one,one,copyStream);
                        else{
                            std::vector<char> made(one);
                            nemoFetch(L.upHome,L.upType,maps[L.upHome->file].base+L.upHome->offset,e,L.upBytes,4096,768,made.data());
                            nemoFetch(L.downHome,L.downType,maps[L.downHome->file].base+L.downHome->offset,e,L.downBytes,768,4096,made.data()+L.upBytes);
                            cudaLink().copyUp(to,made.data(),one);
                        }
                        sent++;
                        run.misses++;
                    }else run.hits++;
                    L.used[slot]=run.clock;
                    uint64_t home=L.slots+slot*(L.upBytes+L.downBytes);
                    jobs[done]={home,home+L.upBytes,done/10,done};
                }
                if(sent){
                    queue.eventRecord(moved[0],copyStream);
                    queue.streamWait(stream,moved[0],0);
                }
                if(!replay) experts(stop,first,done-first);
            }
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
        }
        if(broken.empty() && speak){
            size_t old=result.size();
            result.resize(old+(size_t)many*262144);
            if(queue.streamSync(stream) || cudaLink().copyDown(result.data()+old,run.logits,(size_t)many*262144*4)) broken="the card stopped";
        }
        if(!broken.empty()){
            reset();
            problem="Nemo failed: "+broken;
            return {};
        }
        tokens.insert(tokens.end(),ids.begin()+from,ids.begin()+from+n);
    }
    return result;
}
