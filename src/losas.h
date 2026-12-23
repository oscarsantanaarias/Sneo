#pragma once
#include "draftlean.h"
const char* slabSource = R"(
// la funcion de la compuerta y el minimo de la norma, cada modelo puede traer los suyos
#ifndef GATE
#define GATE(x) ((x)/(1.f+expf(-(x))))
#define LEAST 1e-8f
#endif
__device__ float museSum(float x){
    for(int k=16;k;k>>=1) x+=__shfl_xor_sync(0xffffffff,x,k);
    return x;
}
// un ladrillo son 32 filas por 256 columnas: 4096 bytes de pesos y detras, para cada fila, su escala y su suma fija
// asi ocupa 33 lineas justas de la cache de la tarjeta y se lee en dos mitades de 16 filas
#define BRICK 4224
// la entrada va en rebanadas de 256 valores por 8 palabras, cada valor en 3 cifras de base 16 con signo (de -8 a 7)
struct MuseSlice {
    int4 digits[2][3][32];
    float2 size[8];
#ifdef SLABS
    // lo que suma cada grupo de 32 valores, para los pesos que llevan minimo
    int part[8][8];
    // los mismos valores en dos numeros de 8 bits, valor=16*x+y
    int4 wide[8][32];
    // y en media precision partidos por el mayor, para leer textos
    int4 fine[8][32];
#endif
};
// 8 valores seguidos por hilo, el sitio de cada hilo lo fija la instruccion que multiplica
__device__ __forceinline__ int museSpot(){
    int lane=threadIdx.x&31;
    return (lane&24)*8+(lane&4)*8+(lane&3)*8;
}
// 8 valores en dos lecturas de 16 bytes
__device__ __forceinline__ void museEight(float* v,const float* from){
    *(float4*)v=((const float4*)from)[0];
    *(float4*)(v+4)=((const float4*)from)[1];
}
#ifdef SLABS
__device__ __forceinline__ int musePair(float a,float b){
    int r;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(r):"f"(b),"f"(a));
    return r;
}
#endif
__device__ __forceinline__ void museCarve(const float* v,MuseSlice& slice,int word){
    int lane=threadIdx.x&31,total=0;
    float top=0.f;
    #pragma unroll
    for(int i=0;i<8;i++) top=fmaxf(top,fabsf(v[i]));
    for(int k=16;k;k>>=1) top=fmaxf(top,__shfl_xor_sync(0xffffffff,top,k));
    float step=top/1911.f,back=top>0.f?1911.f/top:0.f;
    u32 low=0,mid=0,high=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        int whole=__float2int_rn(v[i]*back);
        total+=whole;
        // sumar 2184 (888 en base 16) deja cada cifra en su sitio sin arrastrar el signo
        u32 code=(u32)(whole+2184)^0x888u;
        low|=(code&15u)<<(4*i);
        mid|=((code>>4)&15u)<<(4*i);
        high|=((code>>8)&15u)<<(4*i);
    }
#ifdef SLABS
    total+=__shfl_xor_sync(0xffffffff,total,1);
    total+=__shfl_xor_sync(0xffffffff,total,2);
    if(!(lane&3)) slice.part[lane>>2][word]=total;
    for(int k=16;k>2;k>>=1) total+=__shfl_xor_sync(0xffffffff,total,k);
#else
    for(int k=16;k;k>>=1) total+=__shfl_xor_sync(0xffffffff,total,k);
#endif
    int half=lane>>4,at=((lane>>3)&1)*2+((lane>>2)&1),to=word*4+(lane&3);
    ((u32*)&slice.digits[half][0][to])[at]=low;
    ((u32*)&slice.digits[half][1][to])[at]=mid;
    ((u32*)&slice.digits[half][2][to])[at]=high;
#ifdef SLABS
    const u32 even=0x0F0F0F0Fu,flip=0x80808080u;
    low^=0x88888888u;mid^=0x88888888u;high^=0x88888888u;
    slice.wide[lane>>2][word*4+(lane&3)]=make_int4((int)((((high&even)<<4|(mid&even))-0x08080808u)^flip),(int)((((high&~even)|(mid>>4&even))-0x08080808u)^flip),
                                                   (int)(((low&even)+0x78787878u)^flip),(int)(((low>>4&even)+0x78787878u)^flip));
#endif
#ifdef SLABS
    float turn=top>0.f?1.f/top:0.f;
    slice.fine[lane>>2][word*4+(lane&3)]=make_int4(musePair(v[0]*turn,v[2]*turn),musePair(v[4]*turn,v[6]*turn),musePair(v[1]*turn,v[3]*turn),musePair(v[5]*turn,v[7]*turn));
#endif
    if(!lane) slice.size[word]=make_float2(step,step*(float)total);
}
extern "C" __global__ void __launch_bounds__(256) museSliceRows(const float* x,MuseSlice* slices,int units,int count){
    int row=blockIdx.y*8+threadIdx.y,at=museSpot();
    const float* from=x+((u64)min(row,count-1)*units+blockIdx.x)*256+at;
    float v[8];
    museEight(v,from);
    museCarve(v,slices[(u64)blockIdx.y*units+blockIdx.x],threadIdx.y);
}
// raiz inversa del cuadrado medio de toda la fila, cada grupo de 32 hilos trae sus 256 valores
__device__ __forceinline__ float museLevel(const float* v,float* room,int units,float eps){
    float own=0.f;
    #pragma unroll
    for(int i=0;i<8;i++) own+=v[i]*v[i];
    own=museSum(own);
    if(!threadIdx.x) room[threadIdx.y]=own;
    __syncthreads();
    own=threadIdx.x<units?room[threadIdx.x]:0.f;
    return rsqrtf(museSum(own)/(units*256)+eps);
}
// normaliza la fila y la deja en rebanadas, y en keep tal cual si alguien mas la usa; con ADD primero la suma a residual con su propia norma
template<bool ADD>
__device__ __forceinline__ void museLeave(const float* x,const float* after,float* residual,const float* before,MuseSlice* slices,int units,float eps,float* keep=0){
    __shared__ float room[32];
    int row=blockIdx.x,at=threadIdx.y*256+museSpot();
    u64 from=(u64)row*units*256+at;
    float v[8],old[8],first[8],second[8];
    museEight(v,x+from);
    museEight(second,before+at);
    if(ADD){
        museEight(old,residual+from);
        museEight(first,after+at);
    }
    if(ADD){
        float level=museLevel(v,room,units,LEAST);
        #pragma unroll
        for(int i=0;i<8;i++) v[i]=v[i]*level*first[i]+old[i];
        *(float4*)(residual+from)=*(float4*)v;
        *(float4*)(residual+from+4)=*(float4*)(v+4);
        __syncthreads();
    }
    float level=museLevel(v,room,units,eps);
    #pragma unroll
    for(int i=0;i<8;i++) v[i]*=level*second[i];
    if(keep){
        *(float4*)(keep+from)=*(float4*)v;
        *(float4*)(keep+from+4)=*(float4*)(v+4);
    }
    museCarve(v,slices[(u64)(row>>3)*units+threadIdx.y],row&7);
}
extern "C" __global__ void __launch_bounds__(1024) museSliceNorm(const float* x,const float* before,MuseSlice* slices,int units,float eps,float* keep){museLeave<false>(x,0,0,before,slices,units,eps,keep);}
#ifdef SLAB_JOIN
// suma la salida de la parte anterior al residuo, lo normaliza y lo deja en rebanadas y tal cual en keep
extern "C" __global__ void __launch_bounds__(1024) slabJoin(float* residual,const float* added,const float* before,float* keep,MuseSlice* slices,int units){
    __shared__ float room[32];
    int row=blockIdx.x,at=threadIdx.y*256+museSpot();
    u64 from=(u64)row*units*256+at;
    float v[8],w[8];
    museEight(v,residual+from);
    if(added){
        museEight(w,added+from);
        #pragma unroll
        for(int i=0;i<8;i++) v[i]+=w[i];
        *(float4*)(residual+from)=*(float4*)v;
        *(float4*)(residual+from+4)=*(float4*)(v+4);
    }
    museEight(w,before+at);
    float level=museLevel(v,room,units,1e-6f);
    #pragma unroll
    for(int i=0;i<8;i++) v[i]*=level*w[i];
    *(float4*)(keep+from)=*(float4*)v;
    *(float4*)(keep+from+4)=*(float4*)(v+4);
    museCarve(v,slices[(u64)(row>>3)*units+threadIdx.y],row&7);
}
#endif
extern "C" __global__ void __launch_bounds__(1024) museSliceAdd(const float* x,const float* after,float* residual,const float* before,MuseSlice* slices,int units,float eps){museLeave<true>(x,after,residual,before,slices,units,eps);}
// las matrices que leen la misma entrada van en fila, until dice en que bloque acaba cada una
struct MuseWall {
    const u8* bricks[4];
    float* out[4];
    int rows[4];
    int until[4];
    const u16* lean;
    const float* aim;
};
// el borrador solo lee las primeras 12 partes de la salida, las otras 14 se estiman
#define READ 12
#define SKIP 14
__constant__ int musePart[READ+SKIP]={)" DRAFT_PARTS R"(};
// lo que se espera que sumen las partes sin leer para una palabra: la media y 6 direcciones
__device__ __forceinline__ float museGuess(const u16* lean,const float* aim){
    float4 a=*(const float4*)aim,b=*(const float4*)(aim+4);
    int4 w=*(const int4*)lean;
    return half((u16)w.x)*a.x+half((u16)(w.x>>16))*a.y+half((u16)w.y)*a.z+half((u16)(w.y>>16))*a.w
          +half((u16)w.z)*b.x+half((u16)(w.z>>16))*b.y+half((u16)w.w)*b.z;
}
struct MuseLoad {
    int4 part[4];
    float2 step,fixed;
};
__device__ __forceinline__ MuseLoad museLift(const u8* brick,int side){
    MuseLoad load;
    int lane=threadIdx.x;
    #pragma unroll
    for(int i=0;i<4;i++){
        const u8* p=brick+side*2048+i*512+lane*16;
        asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(load.part[i].x),"=r"(load.part[i].y),"=r"(load.part[i].z),"=r"(load.part[i].w):"l"(p));
    }
    const u32* tail=(const u32*)(brick+4096)+side*16+(lane>>2);
    u32 a=tail[0],b=tail[8];
    load.step=make_float2(half((u16)a),half((u16)b));
    load.fixed=make_float2(half((u16)(a>>16)),half((u16)(b>>16)));
    return load;
}
// suma en s las 16 filas de un ladrillo por las 8 palabras de una rebanada
__device__ __forceinline__ void museMeet(float* s,const MuseLoad& load,const int4 (&digits)[2][3],float2 a,float2 b){
    int c[4]={0,0,0,0};
    #pragma unroll
    for(int d=2;d>=0;d--){
        #pragma unroll
        for(int i=0;i<4;i++) c[i]*=16;
        #pragma unroll
        for(int i=0;i<4;i++){
            const int4& w=load.part[i];
            const int4& pack=digits[i>>1][d];
            int x=i&1?pack.z:pack.x,y=i&1?pack.w:pack.y;
#if __CUDA_ARCH__ >= 800
            asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                :"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(w.x),"r"(w.y),"r"(w.z),"r"(w.w),"r"(x),"r"(y));
#endif
        }
    }
    s[0]+=load.step.x*(a.x*c[0])+load.fixed.x*a.y;
    s[1]+=load.step.x*(b.x*c[1])+load.fixed.x*b.y;
    s[2]+=load.step.y*(a.x*c[2])+load.fixed.y*a.y;
    s[3]+=load.step.y*(b.x*c[3])+load.fixed.y*b.y;
}
// una losa es un ladrillo con escalas propias: 8 por fila en 4 y 5 bits, 16 en 6 bits
// cada mitad: 2048 bytes con los 4 bits bajos, los bits que faltan y al final las escalas de sus 16 filas
template<int KIND> struct MuseSlab {
    int4 part[4];
    int4 more[2];
    int4 head[2];
    float size[2];
};
template<int KIND> struct MuseKind {
    typedef MuseSlab<KIND> Load;
    static const int BYTES=KIND==12?4608:KIND==13?5632:6912;
};
template<> struct MuseKind<0> {
    typedef MuseLoad Load;
    static const int BYTES=BRICK;
};
// en 8 bits cada columna es un byte entero y detras van las 8 escalas de cada fila
struct MuseByte {
    int4 part[8];
    int4 head[2];
};
template<> struct MuseKind<8> {
    typedef MuseByte Load;
    static const int BYTES=8704;
};
__device__ __forceinline__ void museLift(MuseByte& load,const u8* brick,int side){
    const u8* p=brick+side*4352;
    int lane=threadIdx.x;
    #pragma unroll
    for(int i=0;i<10;i++){
        int4 v;
        const u8* from=i<8?p+i*512+lane*16:p+4096+((lane>>2)+(i-8)*8)*16;
        asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(from));
        if(i<8) load.part[i]=v;
        else load.head[i-8]=v;
    }
}
// la escala j de una fila de 8 bits
__device__ __forceinline__ float museGrow(const int4& head,int j){
    u32 v=(u32)(j<2?head.x:j<4?head.y:j<6?head.z:head.w);
    return half((u16)(v>>(j&1)*16));
}
__device__ __forceinline__ void museLift(MuseLoad& load,const u8* brick,int side){load=museLift(brick,side);}
template<int KIND>
__device__ __forceinline__ void museLift(MuseSlab<KIND>& load,const u8* brick,int side){
    const int MORE=KIND-12;
    int lane=threadIdx.x;
    const u8* p=brick+side*(MuseKind<KIND>::BYTES/2);
    #pragma unroll
    for(int i=0;i<4+MORE+2;i++){
        int4 v;
        const u8* from=p+i*512+lane*16;
        if(i>=4+MORE) from=p+(4+MORE)*512+((lane>>2)+(i-4-MORE)*8)*16;
        asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(from));
        if(i<4) load.part[i]=v;
        else if(i<4+MORE) load.more[i-4]=v;
        else load.head[i-4-MORE]=v;
    }
    if(KIND==14){
        const u16* tail=(const u16*)(p+3328)+(lane>>2);
        load.size[0]=half(tail[0]);
        load.size[1]=half(tail[8]);
    }
}
__device__ __forceinline__ void museTile(int* c,int a0,int a1,int a2,int a3,int x,int y){
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(x),"r"(y));
#endif
}
// 6 bits a partir de bit, dentro de las 3 palabras que siguen a la primera
__device__ __forceinline__ int museSix(const int4& head,int bit){
    u32 a=bit<32?head.y:bit<64?head.z:head.w,b=bit<32?head.z:head.w;
    return (int)(((bit&31)>26?__funnelshift_r(a,b,bit&31):a>>(bit&31))&63u);
}
// las rebanadas por los ladrillos o las losas que ya estan leidos
template<int SLICES,int LOADS>
__device__ __forceinline__ void museCross(float (*s)[4],const MuseLoad (&load)[LOADS],const MuseSlice* const* feed,int at){
    int lane=threadIdx.x;
    #pragma unroll
    for(int c=0;c<SLICES;c++){
        const MuseSlice& slice=feed[c][at];
        int4 digits[2][3];
        #pragma unroll
        for(int i=0;i<6;i++) digits[i/3][i%3]=slice.digits[i/3][i%3][lane];
        float2 a=slice.size[(lane&3)*2],b=slice.size[(lane&3)*2+1];
        #pragma unroll
        for(int k=0;k<LOADS;k++) museMeet(s[k*SLICES+c],load[k],digits,a,b);
    }
}
#ifdef SLABS
template<int SLICES,int LOADS>
__device__ __forceinline__ void museCross(float (*s)[4],const MuseByte (&load)[LOADS],const MuseSlice* const* feed,int at){
    int lane=threadIdx.x;
    float all[LOADS*SLICES][4];
    #pragma unroll
    for(int i=0;i<LOADS*SLICES*4;i++) all[i>>2][i&3]=0.f;
    #pragma unroll
    for(int j=0;j<8;j++){
        int4 x[SLICES];
        #pragma unroll
        for(int c=0;c<SLICES;c++) x[c]=feed[c][at].wide[j][lane];
        #pragma unroll
        for(int k=0;k<LOADS;k++){
            const int4& w=load[k].part[j];
            float up=museGrow(load[k].head[0],j),down=museGrow(load[k].head[1],j);
            #pragma unroll
            for(int c=0;c<SLICES;c++){
                int t[4]={0,0,0,0};
                float* sum=all[k*SLICES+c];
                museTile(t,w.x,w.y,w.z,w.w,x[c].x,x[c].y);
                #pragma unroll
                for(int i=0;i<4;i++) t[i]*=16;
                museTile(t,w.x,w.y,w.z,w.w,x[c].z,x[c].w);
                sum[0]+=up*t[0];sum[1]+=up*t[1];
                sum[2]+=down*t[2];sum[3]+=down*t[3];
            }
        }
    }
    #pragma unroll
    for(int k=0;k<LOADS;k++){
        #pragma unroll
        for(int c=0;c<SLICES;c++){
            float a=feed[c][at].size[(lane&3)*2].x,b=feed[c][at].size[(lane&3)*2+1].x;
            #pragma unroll
            for(int i=0;i<4;i++) s[k*SLICES+c][i]+=(i&1?b:a)*all[k*SLICES+c][i];
        }
    }
}
// dos bytes a media precision: 1024+v tiene los bits 0x6400|v, asi el entero sale exacto
__device__ __forceinline__ u32 museHalves(u32 two,u32 scale,u32 floor){
    u32 r;
#if __CUDA_ARCH__ >= 800
    asm("add.rn.f16x2 %0,%1,%2;":"=r"(r):"r"(two|0x64006400u),"r"(0xE400E400u));
    asm("fma.rn.f16x2 %0,%1,%2,%3;":"=r"(r):"r"(r),"r"(scale),"r"(floor));
#endif
    return r;
}
// suma en 16 bits, en las tarjetas de juego sumar en 32 va a la mitad
__device__ __forceinline__ void museHalfTile(u32* c,const u32* a,int x,int y){
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        :"+r"(c[0]),"+r"(c[1]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(x),"r"(y));
#endif
}
__device__ __forceinline__ int4 museLine(const u8* p){
    int4 v;
    asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
    return v;
}
// para leer textos: cada grupo de 32 columnas se abre una vez a media precision y pasan por el todas las rebanadas
template<int SLICES,int KIND>
__device__ __forceinline__ void museMany(float (*s)[4],const u8* slab,const MuseSlice* const* feed,int at){
    const u32 low=0x0F0F0F0Fu;
    const int MORE=KIND-12;
    int lane=threadIdx.x;
    int4 head[2]={museLine(slab+(4+MORE)*512+(lane>>2)*16),museLine(slab+(4+MORE)*512+((lane>>2)+8)*16)},rest=make_int4(0,0,0,0);
    if(KIND==13) rest=museLine(slab+2048+lane*16);
    float c[SLICES][4];
    #pragma unroll
    for(int i=0;i<SLICES*4;i++) c[i>>2][i&3]=0.f;
    float grow[2],sink[2];
    #pragma unroll
    for(int h=0;h<2;h++){
        u32 word=(u32)head[h].x;
        if(KIND==14){grow[h]=4.f*half(((const u16*)(slab+3328))[(lane>>2)+h*8]);continue;}
        grow[h]=half((u16)word);
        // los minimos van partidos por la escala, que se pone al final
        sink[h]=grow[h]!=0.f?-half((u16)(word>>16))/grow[h]:0.f;
    }
    int4 pack;
    u32 near[SLICES][2];
    #pragma unroll
    for(int j=0;j<8;j++){
        if(!(j&1)) pack=museLine(slab+j*256+lane*16);
        if(KIND==14&&!(j&3)) rest=museLine(slab+2048+j*128+lane*16);
        u32 v[4]={(u32)pack.x,(u32)pack.y,(u32)pack.z,(u32)pack.w},more[4]={(u32)rest.x,(u32)rest.y,(u32)rest.z,(u32)rest.w},a[2][4];
        #pragma unroll
        for(int h=0;h<2;h++){
            float scale=(float)museSix(head[h],6*j)*0.5f,floor=(float)museSix(head[h],48+6*j)*sink[h]*0.5f;
            if(KIND==14){
                // la escala a la octava parte, que 64 productos no se salgan
                int spot=j*2+(lane>>1&1);
                const int4& p=head[h];
                scale=0.125f*(float)(signed char)((spot<4?p.x:spot<8?p.y:spot<12?p.z:p.w)>>(8*(spot&3)));
                floor=-32.f*scale;
            }
            u32 up=(u32)musePair(scale,scale),down=(u32)musePair(floor,floor);
            #pragma unroll
            for(int o=0;o<2;o++){
                // las palabras 0 y 2 son de la primera fila, 1 y 3 de la otra
                int i=o*2+h;
                u32 q=(j&1?v[i]>>4:v[i])&low;
                if(KIND==13) q|=(j<4?more[i]<<(4-j):more[i]>>(j-4))&0x10101010u;
                if(KIND==14) q|=((more[i]>>(2*(j&3)))&0x03030303u)<<4;
                a[o][h]=museHalves((q&255u)|(q&0xFF00u)<<8,up,down);
                a[o][h+2]=museHalves((q>>16&255u)|(q>>24)<<16,up,down);
            }
        }
        #pragma unroll
        for(int k=0;k<SLICES;k++){
            int4 x=feed[k][at].fine[j][lane];
            if(!(j&1)) near[k][0]=near[k][1]=0u;
            museHalfTile(near[k],a[0],x.x,x.y);
            museHalfTile(near[k],a[1],x.z,x.w);
            // 64 productos a mitad de escala caben siempre en 16 bits
            if(j&1){
                #pragma unroll
                for(int i=0;i<4;i++) c[k][i]+=half((u16)(near[k][i>>1]>>(i&1)*16));
            }
        }
    }
    #pragma unroll
    for(int k=0;k<SLICES;k++){
        float x=feed[k][at].size[(lane&3)*2].x*3822.f,y=feed[k][at].size[(lane&3)*2+1].x*3822.f;
        s[k][0]+=grow[0]*x*c[k][0];
        s[k][1]+=grow[0]*y*c[k][1];
        s[k][2]+=grow[1]*x*c[k][2];
        s[k][3]+=grow[1]*y*c[k][3];
    }
}
// lo mismo con pesos de 8 bits, la mayor de sus 8 escalas se pone al final
template<int SLICES>
__device__ __forceinline__ void museManyBytes(float (*s)[4],const u8* slab,const MuseSlice* const* feed,int at){
    int lane=threadIdx.x;
    int4 head[2]={museLine(slab+4096+(lane>>2)*16),museLine(slab+4096+((lane>>2)+8)*16)};
    float c[SLICES][4],top[2]={0.f,0.f},turn[2];
    #pragma unroll
    for(int i=0;i<SLICES*4;i++) c[i>>2][i&3]=0.f;
    #pragma unroll
    for(int h=0;h<2;h++){
        #pragma unroll
        for(int j=0;j<8;j++) top[h]=fmaxf(top[h],museGrow(head[h],j));
        turn[h]=top[h]>0.f?0.5f/top[h]:0.f;
    }
    u32 near[SLICES][2];
    #pragma unroll
    for(int j=0;j<8;j++){
        int4 pack=museLine(slab+j*512+lane*16);
        u32 v[4]={(u32)pack.x,(u32)pack.y,(u32)pack.z,(u32)pack.w},a[2][4];
        #pragma unroll
        for(int h=0;h<2;h++){
            float scale=museGrow(head[h],j)*turn[h];
            u32 up=(u32)musePair(scale,scale),down=(u32)musePair(-128.f*scale,-128.f*scale);
            #pragma unroll
            for(int o=0;o<2;o++){
                u32 q=v[o*2+h]^0x80808080u;
                a[o][h]=museHalves((q&255u)|(q&0xFF00u)<<8,up,down);
                a[o][h+2]=museHalves((q>>16&255u)|(q>>24)<<16,up,down);
            }
        }
        #pragma unroll
        for(int k=0;k<SLICES;k++){
            int4 x=feed[k][at].fine[j][lane];
            if(!(j&1)) near[k][0]=near[k][1]=0u;
            museHalfTile(near[k],a[0],x.x,x.y);
            museHalfTile(near[k],a[1],x.z,x.w);
            if(j&1){
                #pragma unroll
                for(int i=0;i<4;i++) c[k][i]+=half((u16)(near[k][i>>1]>>(i&1)*16));
            }
        }
    }
    #pragma unroll
    for(int k=0;k<SLICES;k++){
        float x=feed[k][at].size[(lane&3)*2].x*3822.f,y=feed[k][at].size[(lane&3)*2+1].x*3822.f;
        s[k][0]+=top[0]*x*c[k][0];
        s[k][1]+=top[0]*y*c[k][1];
        s[k][2]+=top[1]*x*c[k][2];
        s[k][3]+=top[1]*y*c[k][3];
    }
}
template<int SLICES,int LOADS,int KIND>
__device__ __forceinline__ void museCross(float (*s)[4],const MuseSlab<KIND> (&load)[LOADS],const MuseSlice* const* feed,int at){
    const u32 low=0x0F0F0F0Fu;
    int lane=threadIdx.x;
    bool late=(lane&2)!=0;
    int all[LOADS*SLICES][4],floor[LOADS*SLICES][4];
    #pragma unroll
    for(int i=0;i<LOADS*SLICES*4;i++){all[i>>2][i&3]=0;floor[i>>2][i&3]=0;}
    #pragma unroll
    for(int j=0;j<8;j++){
        int4 x[SLICES];
        int2 part[SLICES];
        #pragma unroll
        for(int c=0;c<SLICES;c++){
            x[c]=feed[c][at].wide[j][lane];
            if(KIND!=14) part[c]=*(const int2*)&feed[c][at].part[j][(lane&3)*2];
        }
        #pragma unroll
        for(int k=0;k<LOADS;k++){
            const int4 &pack=load[k].part[j>>1],&rest=load[k].more[KIND==14?j>>2:0],&p=load[k].head[0],&q=load[k].head[1];
            u32 w[4]={(u32)pack.x,(u32)pack.y,(u32)pack.z,(u32)pack.w},more[4]={(u32)rest.x,(u32)rest.y,(u32)rest.z,(u32)rest.w};
            #pragma unroll
            for(int i=0;i<4;i++){
                w[i]=(j&1?w[i]>>4:w[i])&low;
                if(KIND==13) w[i]|=(j<4?more[i]<<(4-j):more[i]>>(j-4))&0x10101010u;
                if(KIND==14) w[i]=((w[i]|((more[i]>>(2*(j&3)))&0x03030303u)<<4)+0x60606060u)^0x80808080u;
            }
            #pragma unroll
            for(int h=0;h<(KIND==14?2:1);h++){
                int up,down,m=0,n=0,mask=KIND!=14||late==(h==1)?-1:0;
                if(KIND==14){
                    int spot=j*2+h;
                    up=(int)(signed char)((spot<4?p.x:spot<8?p.y:spot<12?p.z:p.w)>>(8*(spot&3)));
                    down=(int)(signed char)((spot<4?q.x:spot<8?q.y:spot<12?q.z:q.w)>>(8*(spot&3)));
                }else{
                    up=museSix(p,6*j);down=museSix(q,6*j);
                    m=museSix(p,48+6*j);n=museSix(q,48+6*j);
                }
                #pragma unroll
                for(int c=0;c<SLICES;c++){
                    int t[4]={0,0,0,0},*sum=all[k*SLICES+c],*less=floor[k*SLICES+c];
                    museTile(t,w[0],w[1],w[2],w[3],x[c].x&mask,x[c].y&mask);
                    #pragma unroll
                    for(int i=0;i<4;i++) t[i]*=16;
                    museTile(t,w[0],w[1],w[2],w[3],x[c].z&mask,x[c].w&mask);
                    sum[0]+=up*t[0];sum[1]+=up*t[1];
                    sum[2]+=down*t[2];sum[3]+=down*t[3];
                    if(KIND!=14){
                        less[0]+=m*part[c].x;less[1]+=m*part[c].y;
                        less[2]+=n*part[c].x;less[3]+=n*part[c].y;
                    }
                }
            }
        }
    }
    #pragma unroll
    for(int k=0;k<LOADS;k++){
        float d[2],m[2];
        #pragma unroll
        for(int i=0;i<2;i++){
            d[i]=KIND==14?load[k].size[i]:half((u16)load[k].head[i].x);
            m[i]=KIND==14?0.f:half((u16)((u32)load[k].head[i].x>>16));
        }
        #pragma unroll
        for(int c=0;c<SLICES;c++){
            float2 a=feed[c][at].size[(lane&3)*2],b=feed[c][at].size[(lane&3)*2+1];
            #pragma unroll
            for(int i=0;i<4;i++) s[k*SLICES+c][i]+=(i&1?b.x:a.x)*(d[i>>1]*all[k*SLICES+c][i]-(KIND==14?0.f:m[i>>1]*floor[k*SLICES+c][i]));
        }
    }
}
#endif
// cada bloque saca dos ladrillos seguidos (64 filas) para SLICES rebanadas y sus CREW grupos de hilos se reparten las columnas
// con uno solo se iba mas tiempo en leer las rebanadas que en leer los pesos
// GATED: lee a la vez la compuerta y la subida, sale ya su producto
// TWIN: la misma matriz en dos capas de 4 bits, la segunda lleva lo que le falta a la primera
// LEAN: lee solo unas partes y pone la estimacion del resto
// FLAT: un solo ladrillo, con pocas filas va mejor si hay varias matrices o muchas columnas
template<int SLICES,int CREW,bool GATED,bool TWIN=false,bool LEAN=false,bool FLAT=false,int KIND=0>
__device__ __forceinline__ void museBuild(const MuseWall& wall,const MuseSlice* slices,int units,int count){
    const bool TALL=!GATED&&!TWIN&&!FLAT;
    const int LOADS=FLAT?2:4,SUMS=LOADS*SLICES;
    __shared__ float room[CREW][SUMS][128];
    int lane=threadIdx.x,mate=threadIdx.y,which=0;
    while(!GATED&&blockIdx.y>=wall.until[which]) which++;
    int wide=wall.rows[which],start=blockIdx.y-(which?wall.until[which-1]:0),groups=(count+7)>>3;
    const u8* at[2];
    const MuseSlice* feed[SLICES];
    float s[SUMS][4];
    #pragma unroll
    for(int m=0;m<LOADS/2;m++) at[m]=wall.bricks[which+(TALL?0:m)]+((u64)(TALL?2*start+m:start)*units+mate)*MuseKind<KIND>::BYTES;
    #pragma unroll
    for(int c=0;c<SLICES;c++) feed[c]=slices+(u64)min(blockIdx.x*SLICES+c,groups-1)*units+mate;
    #pragma unroll
    for(int i=0;i<SUMS;i++){s[i][0]=0.f;s[i][1]=0.f;s[i][2]=0.f;s[i][3]=0.f;}
    for(int part=mate;part<(LEAN?READ:units);part+=CREW){
        int u=LEAN?musePart[part]:part;
        const int ONCE=KIND?(SLICES>2?1:2):LOADS;
        #pragma unroll
        for(int from=0;from<LOADS;from+=ONCE){
            typename MuseKind<KIND>::Load load[ONCE];
            #pragma unroll
            for(int k=0;k<ONCE;k++) museLift(load[k],at[(from+k)>>1]+(u64)(u-mate)*MuseKind<KIND>::BYTES,(from+k)&1);
            museCross<SLICES>(s+from*SLICES,load,feed,u-mate);
        }
    }
    #pragma unroll
    for(int i=0;i<SUMS;i++) *(float4*)&room[mate][i][lane*4]=make_float4(s[i][0],s[i][1],s[i][2],s[i][3]);
    __syncthreads();
    // cada grupo de hilos termina su parte de las sumas
    for(int i=mate;i<(TALL?4:2)*SLICES;i+=CREW){
        int k=i/SLICES,group=blockIdx.x*SLICES+i%SLICES;
        if(group>=groups) continue;
        float4 sum=make_float4(0.f,0.f,0.f,0.f),up=sum;
        #pragma unroll
        for(int m=0;m<CREW;m++){
            float4 x=*(const float4*)&room[m][i][lane*4];
            sum.x+=x.x;sum.y+=x.y;sum.z+=x.z;sum.w+=x.w;
            if(GATED||TWIN){
                x=*(const float4*)&room[m][i+2*SLICES][lane*4];
                up.x+=x.x;up.y+=x.y;up.z+=x.z;up.w+=x.w;
            }
        }
        if(GATED){
            sum.x=GATE(sum.x)*up.x;
            sum.y=GATE(sum.y)*up.y;
            sum.z=GATE(sum.z)*up.z;
            sum.w=GATE(sum.w)*up.w;
        }
        if(TWIN){sum.x+=up.x;sum.y+=up.y;sum.z+=up.z;sum.w+=up.w;}
        int word=group*8+(lane&3)*2;
        int row=start*(TALL?64:32)+k*16+(lane>>2);
        if(LEAN){
            const u16* lean=wall.lean+row*8;
            const float* aim=wall.aim+word*8;
            sum.x+=museGuess(lean,aim);sum.y+=museGuess(lean,aim+8);
            sum.z+=museGuess(lean+64,aim);sum.w+=museGuess(lean+64,aim+8);
        }
        float* out=wall.out[which]+(u64)word*wide+row;
        if(word<count){out[0]=sum.x;out[8]=sum.z;}
        if(word+1<count){out[wide]=sum.y;out[wide+8]=sum.w;}
    }
}
#ifndef ONLY_SLABS
// los programas de ladrillos solo los usan los modelos que los traen
extern "C" __global__ void __launch_bounds__(96) museBuild1(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<1,3,false>(wall,slices,units,count);}
extern "C" __global__ void __launch_bounds__(64) museBuild2(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<2,2,false>(wall,slices,units,count);}
extern "C" __global__ void __launch_bounds__(128) museBuild3(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<3,4,false>(wall,slices,units,count);}
extern "C" __global__ void __launch_bounds__(128) museBuild4(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<4,4,false>(wall,slices,units,count);}
extern "C" __global__ void __launch_bounds__(64) museBuild6(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<6,2,false>(wall,slices,units,count);}
extern "C" __global__ void __launch_bounds__(96) museFlat1(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<1,3,false,false,false,true>(wall,slices,units,count);}
extern "C" __global__ void __launch_bounds__(64) museFlat2(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<2,2,false,false,false,true>(wall,slices,units,count);}
extern "C" __global__ void __launch_bounds__(96) museTwin2(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<2,3,false,true>(wall,slices,units,count);}
#ifdef SLABS
extern "C" __global__ void __launch_bounds__(128,2) museLean2(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<2,4,false,false,true,true,14>(wall,slices,units,count);}
#else
extern "C" __global__ void __launch_bounds__(96) museLean2(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<2,3,false,false,true>(wall,slices,units,count);}
#endif
extern "C" __global__ void __launch_bounds__(96) museGated1(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<1,3,true>(wall,slices,units,count);}
extern "C" __global__ void __launch_bounds__(96) museGated2(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<2,3,true>(wall,slices,units,count);}
extern "C" __global__ void __launch_bounds__(32) museGated3(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<3,1,true>(wall,slices,units,count);}
extern "C" __global__ void __launch_bounds__(64) museGated4(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<4,2,true>(wall,slices,units,count);}
extern "C" __global__ void __launch_bounds__(64) museGated6(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<6,2,true>(wall,slices,units,count);}
#endif
#ifdef SLABS
// los bloques avanzan primero por filas: los que caen en el mismo nucleo comparten el trozo de texto y sale de la cache
// para leer textos: cada grupo de hilos lleva 16 filas y todos van a la vez por el mismo trozo del texto, asi se trae una sola vez
// GATED: la primera mitad de los grupos lleva la compuerta y la otra la subida
template<int SLICES,int CREW,bool GATED,int KIND>
__device__ __forceinline__ void museRead(const MuseWall& wall,const MuseSlice* slices,int units,int count){
    const int SPAN=GATED?CREW/2:CREW,HALF=MuseKind<KIND>::BYTES/2;
    __shared__ float room[GATED?SPAN:1][SLICES][128];
    int lane=threadIdx.x,mate=threadIdx.y%SPAN,which=GATED?threadIdx.y/SPAN:0;
    while(!GATED&&blockIdx.x>=wall.until[which]) which++;
    int wide=wall.rows[which],start=(blockIdx.x-(which&&!GATED?wall.until[which-1]:0))*SPAN+mate,groups=(count+7)>>3;
    const u8* slab=wall.bricks[which]+((u64)(start>>1)*units*2+(start&1))*HALF;
    const MuseSlice* feed[SLICES];
    float s[SLICES][4];
    #pragma unroll
    for(int c=0;c<SLICES;c++){
        feed[c]=slices+(u64)min(blockIdx.y*SLICES+c,groups-1)*units;
        s[c][0]=0.f;s[c][1]=0.f;s[c][2]=0.f;s[c][3]=0.f;
    }
    #pragma unroll 1
    for(int u=0;u<units;u++){
        if constexpr(KIND==8) museManyBytes<SLICES>(s,slab+(u64)u*2*HALF,feed,u);
        else museMany<SLICES,KIND>(s,slab+(u64)u*2*HALF,feed,u);
        __syncthreads();
    }
    if(GATED){
        if(which){
            #pragma unroll
            for(int c=0;c<SLICES;c++) *(float4*)&room[mate][c][lane*4]=make_float4(s[c][0],s[c][1],s[c][2],s[c][3]);
        }
        __syncthreads();
        if(which) return;
    }
    #pragma unroll
    for(int c=0;c<SLICES;c++){
        int word=(blockIdx.y*SLICES+c)*8+(lane&3)*2,row=start*16+(lane>>2);
        if(GATED){
            float4 up=*(const float4*)&room[mate][c][lane*4];
            s[c][0]=GATE(s[c][0])*up.x;
            s[c][1]=GATE(s[c][1])*up.y;
            s[c][2]=GATE(s[c][2])*up.z;
            s[c][3]=GATE(s[c][3])*up.w;
        }
        float* out=wall.out[which]+(u64)word*wide+row;
        if(word<count){out[0]=s[c][0];out[8]=s[c][2];}
        if(word+1<count){out[wide]=s[c][1];out[wide+8]=s[c][3];}
    }
}
// hasta 24 palabras de una lectura, con mas a la vez faltan registros
// FEW: cuantos bloques entran a la vez en cada parte de la tarjeta, reparte los registros
#define MUSE_SLAB(NAME,KIND,SLICES,CREW,FEW,GATED) extern "C" __global__ void __launch_bounds__(CREW*32,FEW) NAME##KIND##x##SLICES(const MuseWall wall,const MuseSlice* slices,int units,int count){museBuild<SLICES,CREW,GATED,false,false,!GATED,KIND>(wall,slices,units,count);}
#define MUSE_SLABS(KIND,CREW,FEW) MUSE_SLAB(museSlab,KIND,1,CREW,FEW,false) MUSE_SLAB(museSlab,KIND,2,CREW,FEW,false) MUSE_SLAB(museSlabGated,KIND,1,1,8,true) MUSE_SLAB(museSlabGated,KIND,2,1,8,true)
#ifdef SLAB8
MUSE_SLAB(museSlab,8,1,2,4,false) MUSE_SLAB(museSlab,8,2,2,4,false) MUSE_SLAB(museSlab,8,3,2,4,false)
MUSE_SLAB(museSlabGated,8,1,2,4,true) MUSE_SLAB(museSlabGated,8,2,2,4,true) MUSE_SLAB(museSlabGated,8,3,2,4,true)
#endif
#ifndef ONLY8
MUSE_SLABS(12,3,2) MUSE_SLABS(13,2,4) MUSE_SLABS(14,4,2)
#endif
#define MUSE_READ(NAME,KIND,GATED) extern "C" __global__ void __launch_bounds__(64,4) NAME##KIND(const MuseWall wall,const MuseSlice* slices,int units,int count){museRead<8,2,GATED,KIND>(wall,slices,units,count);}
#ifdef SLAB8
MUSE_READ(museRead,8,false) MUSE_READ(museReadGated,8,true)
#endif
#ifndef ONLY8
MUSE_READ(museRead,12,false) MUSE_READ(museRead,13,false) MUSE_READ(museRead,14,false)
MUSE_READ(museReadGated,12,true) MUSE_READ(museReadGated,13,true) MUSE_READ(museReadGated,14,true)
MUSE_SLAB(museSlab,12,3,2,4,false) MUSE_SLAB(museSlab,13,3,2,4,false) MUSE_SLAB(museSlabGated,12,3,2,4,true) MUSE_SLAB(museSlabGated,13,3,2,4,true)
#endif
#endif
)";

// media losa son 16 filas por 256 columnas
inline int slabHalf(int type) { return type == 8 ? 4352 : type == 12 ? 2304 : type == 13 ? 2816 : 3456; }

// pasa una matriz Q8_0, Q4_K, Q5_K o Q6_K al orden en que la lee la tarjeta
inline std::vector<uint8_t> slabWall(const uint8_t* data, int type, int cols, int rows) {
    const int units = cols / 256, size = type == 8 ? 272 : type == 12 ? 144 : type == 13 ? 176 : 210, half = slabHalf(type);
    std::vector<uint8_t> wall(uint64_t(rows) / 16 * units * half);
    auto lay = [&](int from, int to) {
        for(int row = from; row < to; row++) for(int u = 0; u < units; u++) {
            const uint8_t* block = data + (uint64_t(row) * units + u) * size;
            uint8_t* slab = wall.data() + (uint64_t(row / 32) * units * 2 + u * 2 + row % 32 / 16) * half;
            if(type == 8) {
                for(int col = 0; col < 256; col++) slab[col / 32 * 512 + (row % 8 * 4 + col % 32 / 8) * 16 + ((col & 1) * 2 + row % 16 / 8) * 4 + col % 8 / 2] = block[col / 32 * 34 + 2 + col % 32];
                for(int i = 0; i < 8; i++) memcpy(slab + 4096 + row % 16 * 16 + i * 2, block + i * 34, 2);
                continue;
            }
            for(int col = 0; col < 32; col++) {
                int at = (row % 8 * 4 + col / 8) * 16 + ((col & 1) * 2 + row % 16 / 8) * 4 + col % 8 / 2;
                for(int i = 0; i < 4; i++) {
                    const uint8_t* q = block + i / 2 * 64 + col;
                    slab[i * 512 + at] = type == 14 ? (q[0] >> i % 2 * 4 & 15) | (q[32] >> i % 2 * 4 & 15) << 4 : block[(type == 12 ? 16 : 48) + i * 32 + col];
                }
                if(type == 13) slab[2048 + at] = block[16 + col];
                if(type == 14) slab[2048 + at] = block[128 + col], slab[2560 + at] = block[160 + col];
            }
            uint8_t* head = slab + (type == 12 ? 2048 : type == 13 ? 2560 : 3072) + row % 16 * 16;
            if(type == 14) {
                memcpy(head, block + 192, 16);
                memcpy(slab + 3328 + row % 16 * 2, block + 208, 2);
                continue;
            }
            memcpy(head, block, 4);
            const uint8_t* s = block + 4;
            uint64_t scales = 0, floors = 0;
            for(int i = 0; i < 8; i++) {
                uint64_t scale = i < 4 ? s[i] & 63 : (s[i + 4] & 15) | (s[i - 4] >> 6) << 4;
                uint64_t floor = i < 4 ? s[i + 4] & 63 : s[i + 4] >> 4 | (s[i] >> 6) << 4;
                scales |= scale << 6 * i;
                floors |= floor << 6 * i;
            }
            memcpy(head + 4, &scales, 6);
            memcpy(head + 10, &floors, 6);
        }
    };
    std::vector<std::thread> crew;
    int each = (rows / 32 + 11) / 12 * 32;
    for(int from = 0; from < rows; from += each) crew.emplace_back(lay, from, std::min(rows, from + each));
    for(auto& t : crew) t.join();
    return wall;
}
