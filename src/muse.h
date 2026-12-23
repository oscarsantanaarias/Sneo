#pragma once
#include "draftlean.h"
const char* museSource = R"(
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
        float level=museLevel(v,room,units,1e-8f);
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
    if(MORE) rest=museLine(slab+2048+lane*16);
    float c[SLICES][4];
    #pragma unroll
    for(int i=0;i<SLICES*4;i++) c[i>>2][i&3]=0.f;
    float grow[2],sink[2];
    #pragma unroll
    for(int h=0;h<2;h++){
        u32 word=(u32)head[h].x;
        grow[h]=half((u16)word);
        // los minimos van partidos por la escala, que se pone al final
        sink[h]=grow[h]!=0.f?-half((u16)(word>>16))/grow[h]:0.f;
    }
    int4 pack;
    u32 near[SLICES][2];
    #pragma unroll
    for(int j=0;j<8;j++){
        if(!(j&1)) pack=museLine(slab+j*256+lane*16);
        u32 v[4]={(u32)pack.x,(u32)pack.y,(u32)pack.z,(u32)pack.w},more[4]={(u32)rest.x,(u32)rest.y,(u32)rest.z,(u32)rest.w},a[2][4];
        #pragma unroll
        for(int h=0;h<2;h++){
            float scale=(float)museSix(head[h],6*j)*0.5f,floor=(float)museSix(head[h],48+6*j)*sink[h]*0.5f;
            u32 up=(u32)musePair(scale,scale),down=(u32)musePair(floor,floor);
            #pragma unroll
            for(int o=0;o<2;o++){
                // las palabras 0 y 2 son de la primera fila, 1 y 3 de la otra
                int i=o*2+h;
                u32 q=(j&1?v[i]>>4:v[i])&low;
                if(KIND==13) q|=(j<4?more[i]<<(4-j):more[i]>>(j-4))&0x10101010u;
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
            sum.x*=up.x/(1.f+expf(-sum.x));
            sum.y*=up.y/(1.f+expf(-sum.y));
            sum.z*=up.z/(1.f+expf(-sum.z));
            sum.w*=up.w/(1.f+expf(-sum.w));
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
#ifdef SLABS
// para leer textos: cada grupo de hilos lleva 16 filas y todos van a la vez por el mismo trozo del texto, asi se trae una sola vez
// GATED: la primera mitad de los grupos lleva la compuerta y la otra la subida
template<int SLICES,int CREW,bool GATED,int KIND>
__device__ __forceinline__ void museRead(const MuseWall& wall,const MuseSlice* slices,int units,int count){
    const int SPAN=GATED?CREW/2:CREW,HALF=MuseKind<KIND>::BYTES/2;
    __shared__ float room[GATED?SPAN:1][SLICES][128];
    int lane=threadIdx.x,mate=threadIdx.y%SPAN,which=GATED?threadIdx.y/SPAN:0;
    while(!GATED&&blockIdx.y>=wall.until[which]) which++;
    int wide=wall.rows[which],start=(blockIdx.y-(which&&!GATED?wall.until[which-1]:0))*SPAN+mate,groups=(count+7)>>3;
    const u8* slab=wall.bricks[which]+((u64)(start>>1)*units*2+(start&1))*HALF;
    const MuseSlice* feed[SLICES];
    float s[SLICES][4];
    #pragma unroll
    for(int c=0;c<SLICES;c++){
        feed[c]=slices+(u64)min(blockIdx.x*SLICES+c,groups-1)*units;
        s[c][0]=0.f;s[c][1]=0.f;s[c][2]=0.f;s[c][3]=0.f;
    }
    #pragma unroll 1
    for(int u=0;u<units;u++){
        museMany<SLICES,KIND>(s,slab+(u64)u*2*HALF,feed,u);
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
        int word=(blockIdx.x*SLICES+c)*8+(lane&3)*2,row=start*16+(lane>>2);
        if(GATED){
            float4 up=*(const float4*)&room[mate][c][lane*4];
            s[c][0]*=up.x/(1.f+expf(-s[c][0]));
            s[c][1]*=up.y/(1.f+expf(-s[c][1]));
            s[c][2]*=up.z/(1.f+expf(-s[c][2]));
            s[c][3]*=up.w/(1.f+expf(-s[c][3]));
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
MUSE_SLABS(12,3,2) MUSE_SLABS(13,2,4) MUSE_SLABS(14,4,2)
#define MUSE_READ(NAME,KIND,GATED) extern "C" __global__ void __launch_bounds__(64,4) NAME##KIND(const MuseWall wall,const MuseSlice* slices,int units,int count){museRead<8,2,GATED,KIND>(wall,slices,units,count);}
MUSE_READ(museRead,12,false) MUSE_READ(museRead,13,false) MUSE_READ(museReadGated,12,true) MUSE_READ(museReadGated,13,true)
MUSE_SLAB(museSlab,12,3,2,4,false) MUSE_SLAB(museSlab,13,3,2,4,false) MUSE_SLAB(museSlabGated,12,3,2,4,true) MUSE_SLAB(museSlabGated,13,3,2,4,true)
#endif
extern "C" __global__ void __launch_bounds__(256) museArgmax(const float* logits,int vocab,int* winners){
    int row=blockIdx.x,t=threadIdx.x;
    const float* p=logits+(u64)row*vocab;
    float best=-1.e30f;
    int idx=0;
    int v4=vocab>>2;
    const float4* p4=(const float4*)p;
    for(int j=t;j<v4;j+=256){
        float4 q=__ldg(p4+j);
        int base=j<<2;
        if(q.x>best){best=q.x;idx=base;}
        if(q.y>best){best=q.y;idx=base+1;}
        if(q.z>best){best=q.z;idx=base+2;}
        if(q.w>best){best=q.w;idx=base+3;}
    }
    for(int j=(v4<<2)+t;j<vocab;j+=256){
        float v=__ldg(p+j);
        if(v>best){best=v;idx=j;}
    }
    __shared__ float vals[256];
    __shared__ int inds[256];
    vals[t]=best;
    inds[t]=idx;
    __syncthreads();
    for(int s=128;s;s>>=1){
        if(t<s&&(vals[t+s]>vals[t]||(vals[t+s]==vals[t]&&inds[t+s]<inds[t]))){
            vals[t]=vals[t+s];
            inds[t]=inds[t+s];
        }
        __syncthreads();
    }
    if(!t) winners[row]=inds[0];
}
extern "C" __global__ void __launch_bounds__(256) museBf16Mma16(const u16* weights,const float* input,float* output,int rows,int cols){
    __shared__ float shared[8][128];
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int rowBase=blockIdx.x*16;
    const u16* w0=weights+(u64)(rowBase+g)*cols;
    const u16* w1=weights+(u64)(rowBase+g+8)*cols;
    float c0=0.f,c1=0.f,c2=0.f,c3=0.f;
    float d0=0.f,d1=0.f,d2=0.f,d3=0.f;
    auto f2bf=[](float x)->u32{
        u32 u=__float_as_uint(x);
        return (u+0x7fffu+((u>>16)&1u))>>16;
    };
    auto p2bf=[&](float a,float b)->u32{
        return f2bf(a)|(f2bf(b)<<16);
    };
    for(int k=warp*16;k<cols;k+=128){
        u32 a0=*(const u32*)(w0+k+2*t);
        u32 a1=*(const u32*)(w1+k+2*t);
        u32 a2=*(const u32*)(w0+k+8+2*t);
        u32 a3=*(const u32*)(w1+k+8+2*t);
        const float* x0=input+(u64)g*cols+k+2*t;
        const float* x1=input+(u64)(g+8)*cols+k+2*t;
        u32 b0=p2bf(x0[0],x0[1]),b1=p2bf(x0[8],x0[9]);
        u32 e0=p2bf(x1[0],x1[1]),e1=p2bf(x1[8],x1[9]);
#if __CUDA_ARCH__ >= 800
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            :"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(e0),"r"(e1));
#endif
    }
    shared[warp][lane*4]=c0;
    shared[warp][lane*4+1]=c1;
    shared[warp][lane*4+2]=c2;
    shared[warp][lane*4+3]=c3;
    __syncthreads();
    if(!warp){
        float s0=0.f,s1=0.f,s2=0.f,s3=0.f;
        #pragma unroll
        for(int w=0;w<8;w++){s0+=shared[w][lane*4];s1+=shared[w][lane*4+1];s2+=shared[w][lane*4+2];s3+=shared[w][lane*4+3];}
        int r0=rowBase+g,r1=r0+8,col0=t*2,col1=col0+1;
        output[(u64)col0*rows+r0]=s0;
        output[(u64)col1*rows+r0]=s1;
        output[(u64)col0*rows+r1]=s2;
        output[(u64)col1*rows+r1]=s3;
    }
    __syncthreads();
    shared[warp][lane*4]=d0;
    shared[warp][lane*4+1]=d1;
    shared[warp][lane*4+2]=d2;
    shared[warp][lane*4+3]=d3;
    __syncthreads();
    if(!warp){
        float s0=0.f,s1=0.f,s2=0.f,s3=0.f;
        #pragma unroll
        for(int w=0;w<8;w++){s0+=shared[w][lane*4];s1+=shared[w][lane*4+1];s2+=shared[w][lane*4+2];s3+=shared[w][lane*4+3];}
        int r0=rowBase+g,r1=r0+8,col0=8+t*2,col1=col0+1;
        output[(u64)col0*rows+r0]=s0;
        output[(u64)col1*rows+r0]=s1;
        output[(u64)col0*rows+r1]=s2;
        output[(u64)col1*rows+r1]=s3;
    }
}
__device__ __forceinline__ void museMma32(int* c,int a0,int a1,int a2,int a3,int b0,int b1){
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" : "=r"(c[0]),"=r"(c[1]),"=r"(c[2]),"=r"(c[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(0),"r"(0),"r"(0),"r"(0));
#else
    c[0]=c[1]=c[2]=c[3]=0;
#endif
}
extern "C" __global__ void __launch_bounds__(256) museU4Row(const u8* qs,const float2* sb,const i8* packed,const float* scales,const int* sums,float* output,int rows,int cols){
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int row=blockIdx.x*8+warp;
    if(row>=rows) return;
    int blocks=cols>>8;
    int groups=cols>>5;
    const uint4* qRow=(const uint4*)(qs+(u64)row*(u64)blocks*128);
    const float2* sbRow=sb+(u64)row*(u64)blocks;
    float acc=0.f;
    for(int b=lane;b<blocks;b+=32){
        float2 pair=__ldg(sbRow+b);
        const uint4* bp=qRow+b*8;
        float bc=0.f,bz=0.f;
        #pragma unroll
        for(int p=0;p<4;p++){
            uint4 qa=__ldg(bp+2*p);
            uint4 qb=__ldg(bp+2*p+1);
            int u0=(b<<3)+2*p;
            int u1=u0+1;
            const int4* x0=(const int4*)(packed+(u0<<5));
            const int4* x1=(const int4*)(packed+(u1<<5));
            int4 a0=__ldg(x0),b0=__ldg(x0+1);
            int4 a1=__ldg(x1),b1=__ldg(x1+1);
            int c0=__dp4a((int)(qa.w&0x0F0F0F0Fu),a0.w,__dp4a((int)(qa.z&0x0F0F0F0Fu),a0.z,__dp4a((int)(qa.y&0x0F0F0F0Fu),a0.y,__dp4a((int)(qa.x&0x0F0F0F0Fu),a0.x,0))));
            c0=__dp4a((int)(qb.w&0x0F0F0F0Fu),b0.w,__dp4a((int)(qb.z&0x0F0F0F0Fu),b0.z,__dp4a((int)(qb.y&0x0F0F0F0Fu),b0.y,__dp4a((int)(qb.x&0x0F0F0F0Fu),b0.x,c0))));
            int c1=__dp4a((int)((qa.w>>4)&0x0F0F0F0Fu),a1.w,__dp4a((int)((qa.z>>4)&0x0F0F0F0Fu),a1.z,__dp4a((int)((qa.y>>4)&0x0F0F0F0Fu),a1.y,__dp4a((int)((qa.x>>4)&0x0F0F0F0Fu),a1.x,0))));
            c1=__dp4a((int)((qb.w>>4)&0x0F0F0F0Fu),b1.w,__dp4a((int)((qb.z>>4)&0x0F0F0F0Fu),b1.z,__dp4a((int)((qb.y>>4)&0x0F0F0F0Fu),b1.y,__dp4a((int)((qb.x>>4)&0x0F0F0F0Fu),b1.x,c1))));
            float s0=__ldg(scales+u0),s1=__ldg(scales+u1);
            float z0=(float)__ldg(sums+u0),z1=(float)__ldg(sums+u1);
            bc+=s0*(float)c0+s1*(float)c1;
            bz+=s0*z0+s1*z1;
        }
        acc+=pair.x*bc-pair.y*bz;
    }
    acc=museSum(acc);
    if(!lane) output[row]=acc;
}
template<int TILES>
__device__ __forceinline__ void museU4MmaCore(const u8* qs,const float2* sb,const i8* packed,const float* scales,const int* sums,float* output,int rows,int cols,int count){
    __shared__ float parts[8][32][TILES*4];
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,gid=lane>>2,quad=lane&3;
    int base=blockIdx.x*16;
    int r0=base+gid,r1=base+gid+8;
    bool has0=r0<rows,has1=r1<rows;
    int groups=cols>>5;
    int blocks=groups>>3;
    u64 qStride=(u64)blocks*128;
    const u8* q0=qs+qStride*(u64)(has0?r0:0);
    const u8* q1=qs+qStride*(u64)(has1?r1:0);
    const float2* s0p=sb+(u64)blocks*(u64)(has0?r0:0);
    const float2* s1p=sb+(u64)blocks*(u64)(has1?r1:0);
    float acc[TILES][4];
    #pragma unroll
    for(int nt=0;nt<TILES;nt++){
        acc[nt][0]=0.f;acc[nt][1]=0.f;acc[nt][2]=0.f;acc[nt][3]=0.f;
    }
    for(int b=warp;b<blocks;b+=8){
        float2 p0=__ldg(s0p+b);
        float2 p1=__ldg(s1p+b);
        const u8* b0=q0+(u64)b*128;
        const u8* b1=q1+(u64)b*128;
        float bc[TILES][4];
        float bz[TILES][2];
        #pragma unroll
        for(int nt=0;nt<TILES;nt++){
            bc[nt][0]=0.f;bc[nt][1]=0.f;bc[nt][2]=0.f;bc[nt][3]=0.f;
            bz[nt][0]=0.f;bz[nt][1]=0.f;
        }
        #pragma unroll
        for(int p=0;p<4;p++){
            u32 qa0=__ldg((const u32*)(b0+32*p+4*quad));
            u32 qb0=__ldg((const u32*)(b0+32*p+16+4*quad));
            u32 qa1=__ldg((const u32*)(b1+32*p+4*quad));
            u32 qb1=__ldg((const u32*)(b1+32*p+16+4*quad));
            #pragma unroll
            for(int sub=0;sub<2;sub++){
                int u=(b<<3)+p*2+sub;
                int sh=sub*4;
                int a0=(int)((qa0>>sh)&0x0F0F0F0Fu);
                int a2=(int)((qb0>>sh)&0x0F0F0F0Fu);
                int a1=(int)((qa1>>sh)&0x0F0F0F0Fu);
                int a3=(int)((qb1>>sh)&0x0F0F0F0Fu);
                #pragma unroll
                for(int nt=0;nt<TILES;nt++){
                    int token=nt*8+gid;
                    int x0=0,x1=0;
                    if(token<count){
                        const int* q=(const int*)(packed+(((u64)token*groups+u)<<5));
                        x0=__ldg(q+quad);
                        x1=__ldg(q+4+quad);
                    }
                    int ta=nt*8+quad*2,tb=ta+1;
                    float sa=0.f,sbv=0.f,za=0.f,zb=0.f;
                    if(ta<count){u64 at=(u64)ta*groups+u;sa=__ldg(scales+at);za=(float)__ldg(sums+at);}
                    if(tb<count){u64 at=(u64)tb*groups+u;sbv=__ldg(scales+at);zb=(float)__ldg(sums+at);}
                    int c[4];
                    museMma32(c,a0,a1,a2,a3,x0,x1);
                    bc[nt][0]+=sa*(float)c[0];
                    bc[nt][1]+=sbv*(float)c[1];
                    bc[nt][2]+=sa*(float)c[2];
                    bc[nt][3]+=sbv*(float)c[3];
                    bz[nt][0]+=sa*za;
                    bz[nt][1]+=sbv*zb;
                }
            }
        }
        #pragma unroll
        for(int nt=0;nt<TILES;nt++){
            acc[nt][0]+=p0.x*bc[nt][0]-p0.y*bz[nt][0];
            acc[nt][1]+=p0.x*bc[nt][1]-p0.y*bz[nt][1];
            acc[nt][2]+=p1.x*bc[nt][2]-p1.y*bz[nt][0];
            acc[nt][3]+=p1.x*bc[nt][3]-p1.y*bz[nt][1];
        }
    }
    #pragma unroll
    for(int nt=0;nt<TILES;nt++){
        #pragma unroll
        for(int e=0;e<4;e++) parts[warp][lane][nt*4+e]=acc[nt][e];
    }
    __syncthreads();
    if(warp) return;
    #pragma unroll
    for(int nt=0;nt<TILES;nt++){
        float total[4]={0.f,0.f,0.f,0.f};
        for(int w=0;w<8;w++){
            #pragma unroll
            for(int e=0;e<4;e++) total[e]+=parts[w][lane][nt*4+e];
        }
        int ta=nt*8+quad*2,tb=ta+1;
        if(has0&&ta<count) output[(u64)ta*rows+r0]=total[0];
        if(has0&&tb<count) output[(u64)tb*rows+r0]=total[1];
        if(has1&&ta<count) output[(u64)ta*rows+r1]=total[2];
        if(has1&&tb<count) output[(u64)tb*rows+r1]=total[3];
    }
}
#define MUSE_U4_MMA(TILES) extern "C" __global__ void __launch_bounds__(256,3) museU4Mma##TILES(const u8* qs,const float2* sb,const i8* packed,const float* scales,const int* sums,float* output,int rows,int cols,int count){museU4MmaCore<TILES>(qs,sb,packed,scales,sums,output,rows,cols,count);}
MUSE_U4_MMA(1)
MUSE_U4_MMA(2)
template<int TYPE, int TILES>
__device__ __forceinline__ void museMmaCore(const u8* weights,u64 rowBytes,const i8* packed,const float* scales,const int* sums,float* output,int rows,int cols,int count,const GridTables& t){
    constexpr bool simple=(TYPE==18||TYPE==21);
    __shared__ __align__(16) i8 decoded[8][16][128];
    __shared__ float scaled[8][16][4][simple?1:3];
    __shared__ __align__(16) u32 s3xxs[simple?256:1];
    __shared__ __align__(16) u32 s3s[simple?512:1];
    __shared__ __align__(16) u8 sSigns[simple?128:1];
    int tid=threadIdx.x;
    if(simple){
        s3xxs[tid]=t.iq3xxs[tid];
        s3s[tid]=t.iq3s[tid];
        s3s[tid+256]=t.iq3s[tid+256];
        if(tid<128) sSigns[tid]=t.signs[tid];
        __syncthreads();
    }
    int warp=tid>>5,lane=tid&31,gid=lane>>2,quad=lane&3;
    int base=blockIdx.x*16;
    int r0=base+gid,r1=base+gid+8;
    bool has0=r0<rows,has1=r1<rows;
    int groups=cols>>5;
    const int perBlock=8;
    const int bytes=TYPE==12?144:TYPE==13?176:TYPE==18?98:110;
    float acc[TILES][4];
    #pragma unroll
    for(int nt=0;nt<TILES;nt++){
        acc[nt][0]=0.f;acc[nt][1]=0.f;acc[nt][2]=0.f;acc[nt][3]=0.f;
    }
    int steps=(groups+3)>>2;
    for(int s=warp;s<steps;s+=8){
        int first=s<<2;
        #pragma unroll
        for(int it=0;it<2;it++){
            int pair=(it<<5)+lane;
            int r=pair>>2,gl=pair&3;
            int u=first+gl,row=base+r;
            int w[8]={0,0,0,0,0,0,0,0};
            float low=0.f,high=0.f,shift=0.f;
            if(u<groups&&row<rows){
                const u8* blk=weights+rowBytes*(u64)row+(u64)(u/perBlock)*bytes;
                int g=u%perBlock;
                if(TYPE==18){
                    float d=half(word(blk));
                    const u8* qs=blk+2+8*g;
                    u32 aux=load32(blk+66+4*g);
                    low=d*(0.5f+(float)(aux>>28))*0.5f;
                    #pragma unroll
                    for(int l=0;l<4;l++){
                        u32 sg=sSigns[(aux>>(7*l))&127];
                        w[2*l]=signed4(s3xxs[qs[2*l]],sg);
                        w[2*l+1]=signed4(s3xxs[qs[2*l+1]],sg>>4);
                    }
                } else if(TYPE==21){
                    float d=half(word(blk));
                    const u8* qs=blk+2+8*g;
                    u8 qh=blk[66+g];
                    const u8* sg=blk+74+4*g;
                    low=d*(float)(1+2*((blk[106+(g>>1)]>>(4*(g&1)))&15));
                    #pragma unroll
                    for(int l=0;l<4;l++){
                        u32 first=s3s[qs[2*l]|((qh<<(8-2*l))&256)];
                        u32 second=s3s[qs[2*l+1]|((qh<<(7-2*l))&256)];
                        w[2*l]=signed4(first,sg[l]);
                        w[2*l+1]=signed4(second,(u32)sg[l]>>4);
                    }
                } else {
                    unpackGroup(TYPE,blk,g,w,low,high,shift,t);
                }
            }
            int4* into=(int4*)(decoded[warp][r]+(gl<<5));
            into[0]=make_int4(w[0],w[1],w[2],w[3]);
            into[1]=make_int4(w[4],w[5],w[6],w[7]);
            scaled[warp][r][gl][0]=low;
            if(!simple){
                scaled[warp][r][gl][1]=high;
                scaled[warp][r][gl][2]=shift;
            }
        }
        __syncwarp();
        int stepGroups=min(4,groups-first);
        for(int gl=0;gl<stepGroups;gl++){
            int u=first+gl;
            int a0=*(const int*)(decoded[warp][gid]+(gl<<5)+(quad<<2));
            int a2=*(const int*)(decoded[warp][gid]+(gl<<5)+16+(quad<<2));
            int a1=*(const int*)(decoded[warp][gid+8]+(gl<<5)+(quad<<2));
            int a3=*(const int*)(decoded[warp][gid+8]+(gl<<5)+16+(quad<<2));
            float low0=scaled[warp][gid][gl][0],low1=scaled[warp][gid+8][gl][0];
            float high0=simple?low0:scaled[warp][gid][gl][1];
            float high1=simple?low1:scaled[warp][gid+8][gl][1];
            float shift0=simple?0.f:scaled[warp][gid][gl][2];
            float shift1=simple?0.f:scaled[warp][gid+8][gl][2];
            #pragma unroll
            for(int nt=0;nt<TILES;nt++){
                int token=nt*8+gid;
                int x0=0,x1=0;
                if(token<count){
                    const int* q=(const int*)(packed+(((u64)token*groups+u)<<5));
                    x0=__ldg(q+quad);
                    x1=__ldg(q+4+quad);
                }
                int ta=nt*8+quad*2,tb=ta+1;
                float sa=ta<count?__ldg(scales+(u64)ta*groups+u):0.f;
                float sb=tb<count?__ldg(scales+(u64)tb*groups+u):0.f;
                if(simple){
                    int c[4];
                    museMma32(c,a0,a1,a2,a3,x0,x1);
                    acc[nt][0]+=sa*low0*(float)c[0];
                    acc[nt][1]+=sb*low0*(float)c[1];
                    acc[nt][2]+=sa*low1*(float)c[2];
                    acc[nt][3]+=sb*low1*(float)c[3];
                } else {
                    float za=ta<count?(float)__ldg(sums+(u64)ta*groups+u):0.f;
                    float zb=tb<count?(float)__ldg(sums+(u64)tb*groups+u):0.f;
                    int c[4],e[4];
                    tensorStep(c,a0,a1,x0);
                    tensorStep(e,a2,a3,x1);
                    acc[nt][0]+=sa*(low0*(float)c[0]+high0*(float)e[0]-shift0*za);
                    acc[nt][1]+=sb*(low0*(float)c[1]+high0*(float)e[1]-shift0*zb);
                    acc[nt][2]+=sa*(low1*(float)c[2]+high1*(float)e[2]-shift1*za);
                    acc[nt][3]+=sb*(low1*(float)c[3]+high1*(float)e[3]-shift1*zb);
                }
            }
        }
        __syncwarp();
    }
    __syncthreads();
    float* parts=(float*)decoded;
    #pragma unroll
    for(int nt=0;nt<TILES;nt++){
        #pragma unroll
        for(int e=0;e<4;e++) parts[(warp*32+lane)*(TILES*4)+nt*4+e]=acc[nt][e];
    }
    __syncthreads();
    if(warp) return;
    #pragma unroll
    for(int nt=0;nt<TILES;nt++){
        float total[4]={0.f,0.f,0.f,0.f};
        for(int w=0;w<8;w++){
            #pragma unroll
            for(int e=0;e<4;e++) total[e]+=parts[(w*32+lane)*(TILES*4)+nt*4+e];
        }
        int ta=nt*8+quad*2,tb=ta+1;
        if(has0&&ta<count) output[(u64)ta*rows+r0]=total[0];
        if(has0&&tb<count) output[(u64)tb*rows+r0]=total[1];
        if(has1&&ta<count) output[(u64)ta*rows+r1]=total[2];
        if(has1&&tb<count) output[(u64)tb*rows+r1]=total[3];
    }
}
template<int TILES>
__device__ __forceinline__ void museMmaQ4Core(const u8* weights,u64 rowBytes,const i8* packed,const float* scales,const int* sums,float* output,int rows,int cols,int count){
    __shared__ float parts[8][32][TILES*4];
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,gid=lane>>2,quad=lane&3;
    int base=blockIdx.x*16;
    int r0=base+gid,r1=base+gid+8;
    bool has0=r0<rows,has1=r1<rows;
    int groups=cols>>5;
    int blocks=groups>>3;
    const u8* ptr0=weights+rowBytes*(u64)(has0?r0:0);
    const u8* ptr1=weights+rowBytes*(u64)(has1?r1:0);
    float acc[TILES][4];
    #pragma unroll
    for(int nt=0;nt<TILES;nt++){
        acc[nt][0]=0.f;acc[nt][1]=0.f;acc[nt][2]=0.f;acc[nt][3]=0.f;
    }
    for(int b=warp;b<blocks;b+=8){
        const u8* b0=ptr0+(u64)b*144;
        const u8* b1=ptr1+(u64)b*144;
        float d0=half(word(b0)),dm0=half(word(b0+2));
        float d1=half(word(b1)),dm1=half(word(b1+2));
        #pragma unroll
        for(int p=0;p<4;p++){
            const u8* qs0=b0+16+32*p;
            const u8* qs1=b1+16+32*p;
            u32 qa0=__ldg((const u32*)(qs0+4*quad));
            u32 qb0=__ldg((const u32*)(qs0+16+4*quad));
            u32 qa1=__ldg((const u32*)(qs1+4*quad));
            u32 qb1=__ldg((const u32*)(qs1+16+4*quad));
            #pragma unroll
            for(int sub=0;sub<2;sub++){
                int g=p*2+sub;
                int u=(b<<3)+g;
                int sc0,m0,sc1,m1;
                scaleMin(g,b0+4,sc0,m0);
                scaleMin(g,b1+4,sc1,m1);
                float low0=d0*sc0,shift0=dm0*m0;
                float low1=d1*sc1,shift1=dm1*m1;
                int sh=sub*4;
                int a0=(int)((qa0>>sh)&0x0F0F0F0Fu);
                int a2=(int)((qb0>>sh)&0x0F0F0F0Fu);
                int a1=(int)((qa1>>sh)&0x0F0F0F0Fu);
                int a3=(int)((qb1>>sh)&0x0F0F0F0Fu);
                #pragma unroll
                for(int nt=0;nt<TILES;nt++){
                    int token=nt*8+gid;
                    int x0=0,x1=0;
                    if(token<count){
                        const int* q=(const int*)(packed+(((u64)token*groups+u)<<5));
                        x0=__ldg(q+quad);
                        x1=__ldg(q+4+quad);
                    }
                    int ta=nt*8+quad*2,tb=ta+1;
                    float sa=0.f,sb=0.f,za=0.f,zb=0.f;
                    if(ta<count){u64 at=(u64)ta*groups+u;sa=__ldg(scales+at);za=(float)__ldg(sums+at);}
                    if(tb<count){u64 at=(u64)tb*groups+u;sb=__ldg(scales+at);zb=(float)__ldg(sums+at);}
                    int c[4];
                    museMma32(c,a0,a1,a2,a3,x0,x1);
                    acc[nt][0]+=sa*(low0*(float)c[0]-shift0*za);
                    acc[nt][1]+=sb*(low0*(float)c[1]-shift0*zb);
                    acc[nt][2]+=sa*(low1*(float)c[2]-shift1*za);
                    acc[nt][3]+=sb*(low1*(float)c[3]-shift1*zb);
                }
            }
        }
    }
    #pragma unroll
    for(int nt=0;nt<TILES;nt++){
        #pragma unroll
        for(int e=0;e<4;e++) parts[warp][lane][nt*4+e]=acc[nt][e];
    }
    __syncthreads();
    if(warp) return;
    #pragma unroll
    for(int nt=0;nt<TILES;nt++){
        float total[4]={0.f,0.f,0.f,0.f};
        for(int w=0;w<8;w++){
            #pragma unroll
            for(int e=0;e<4;e++) total[e]+=parts[w][lane][nt*4+e];
        }
        int ta=nt*8+quad*2,tb=ta+1;
        if(has0&&ta<count) output[(u64)ta*rows+r0]=total[0];
        if(has0&&tb<count) output[(u64)tb*rows+r0]=total[1];
        if(has1&&ta<count) output[(u64)ta*rows+r1]=total[2];
        if(has1&&tb<count) output[(u64)tb*rows+r1]=total[3];
    }
}
#define MUSE_MMA_Q4(TILES) extern "C" __global__ void __launch_bounds__(256,3) museMma12t##TILES(const u8* weights,u64 rowBytes,const i8* packed,const float* scales,const int* sums,float* output,int rows,int cols,int count,GridTables t){museMmaQ4Core<TILES>(weights,rowBytes,packed,scales,sums,output,rows,cols,count);}
#define MUSE_MMA(T,TILES) extern "C" __global__ void __launch_bounds__(256,3) museMma##T##t##TILES(const u8* weights,u64 rowBytes,const i8* packed,const float* scales,const int* sums,float* output,int rows,int cols,int count,GridTables t){museMmaCore<T,TILES>(weights,rowBytes,packed,scales,sums,output,rows,cols,count,t);}
#define MUSE_MMA_FREE(T,TILES) extern "C" __global__ void __launch_bounds__(256) museMma##T##t##TILES(const u8* weights,u64 rowBytes,const i8* packed,const float* scales,const int* sums,float* output,int rows,int cols,int count,GridTables t){museMmaCore<T,TILES>(weights,rowBytes,packed,scales,sums,output,rows,cols,count,t);}
MUSE_MMA_Q4(1) MUSE_MMA_Q4(2)
MUSE_MMA(13,1) MUSE_MMA(13,2)
MUSE_MMA_FREE(18,1) MUSE_MMA_FREE(18,2)
MUSE_MMA_FREE(21,1) MUSE_MMA_FREE(21,2)
extern "C" __global__ void __launch_bounds__(256,3) museBf16(const u8* weights,u64 rowBytes,const float* input,float* output,int rows,int cols,int count,int split){
    __shared__ float partial[8][16];
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int row=blockIdx.x*(8/split)+warp/split;
    int part=warp%split;
    bool valid=row<rows;
    const uint4* line=(const uint4*)(weights+rowBytes*(valid?row:0));
    int chunks=cols>>3;
    for(int first=0;first<count;first+=16){
        int limit=min(16,count-first);
        float acc[16]={};
        if(valid){
            for(int c=part*32+lane;c<chunks;c+=split*32){
                uint4 raw=__ldg(line+c);
                for(int j=0;j<limit;j++){
                    const float4* x=(const float4*)(input+(u64)(first+j)*cols+8*c);
                    float4 a=__ldg(x);
                    float4 b=__ldg(x+1);
                    acc[j]+=__int_as_float(raw.x<<16)*a.x+__int_as_float(raw.x&0xFFFF0000u)*a.y
                           +__int_as_float(raw.y<<16)*a.z+__int_as_float(raw.y&0xFFFF0000u)*a.w
                           +__int_as_float(raw.z<<16)*b.x+__int_as_float(raw.z&0xFFFF0000u)*b.y
                           +__int_as_float(raw.w<<16)*b.z+__int_as_float(raw.w&0xFFFF0000u)*b.w;
                }
            }
        }
        #pragma unroll
        for(int j=0;j<16;j++){
            for(int step=16;step>0;step>>=1) acc[j]+=__shfl_xor_sync(0xffffffff,acc[j],step);
        }
        if(split==1){
            if(valid && !lane){
                #pragma unroll
                for(int j=0;j<16;j++){
                    if(j<limit) output[(u64)(first+j)*rows+row]=acc[j];
                }
            }
            continue;
        }
        if(!lane){
            #pragma unroll
            for(int j=0;j<16;j++) partial[warp][j]=acc[j];
        }
        __syncthreads();
        if(valid && !part && lane<limit){
            float v=0.f;
            for(int s=0;s<split;s++) v+=partial[warp+s][lane];
            output[(u64)(first+lane)*rows+row]=v;
        }
        __syncthreads();
    }
}
extern "C" __global__ void museRms(const float* in,const float* scale,float* out,int width,float eps,float* residual){
    __shared__ float sums[8];
    int t=threadIdx.x,base=blockIdx.x*width;
    float v=0;
    for(int j=t;j<width;j+=256) v+=in[base+j]*in[base+j];
    v=museSum(v);
    if(!(t&31)) sums[t>>5]=v;
    __syncthreads();
    float r=rsqrtf(museSum((t&31)<8?sums[t&31]:0.f)/width+eps);
    for(int j=t;j<width;j+=256){
        float y=in[base+j]*r*(scale?scale[j]:1.f);
        out[base+j]=residual?residual[base+j]+y:y;
    }
}
__device__ __forceinline__ u32 museHalves(float a,float b){
    u32 r;
    asm("{.reg .b16 l, h; cvt.rn.f16.f32 l, %1; cvt.rn.f16.f32 h, %2; mov.b32 %0, {l, h};}":"=r"(r):"f"(a),"f"(b));
    return r;
}
__device__ __forceinline__ u16 museHalf(float x){return (u16)museHalves(x,0.f);}
// normaliza y gira las preguntas de cada fila y en la misma pasada guarda sus claves y valores en 16 bits
// los bloques que pasan de heads llevan las claves, depths viene vacio cuando se lee una sola linea
extern "C" __global__ void museReady(float* query,const float* queryNorm,const float* key,const float* keyNorm,const float* value,u16* cache,const int* pos,const int* depths,int heads,int groups,int span,float theta,float eps){
    __shared__ float pair[2];
    int t=threadIdx.x,row=blockIdx.y,group=blockIdx.x-heads,place=*pos+(depths?depths[row]:row);
    bool asks=group<0;
    int at=(asks?row*heads+blockIdx.x:row*groups+group)*128+2*t;
    // el borrador gira cada numero con el que esta 64 mas alla, aqui se guardan juntos
    int one=theta<0.f?t:2*t,two=theta<0.f?t+64:2*t+1;
    const float* from=(asks?query:key)+at-2*t;
    const float* norm=asks?queryNorm:keyNorm;
    float u=from[one],v=from[two],sum=museSum(u*u+v*v),s=0.f,c=1.f;
    if(!(t&31)) pair[t>>5]=sum;
    __syncthreads();
    float level=rsqrtf((pair[0]+pair[1])/128.f+eps);
    u*=level*norm[one];
    v*=level*norm[two];
    if(theta!=0.f) sincosf(place*powf(fabsf(theta),-t/64.f),&s,&c);
    float2 turned=make_float2(u*c-v*s,u*s+v*c);
    if(asks){
        *(float2*)(query+at)=turned;
        return;
    }
    u32* to=(u32*)(cache+(u64)((*pos+row)%span)*groups*256+group*128)+t;
    to[0]=museHalves(turned.x,turned.y);
    to[groups*64]=museHalves(value[at],value[at+1]);
}
// una pagina son 64 palabras del contexto; con 8 filas por pagina el contexto se lee 8 veces menos
#define PAGE 64
#define WIDE 136
__device__ __forceinline__ void museOpen(const u16* cache,int begin,int span,int side,int groups,u16* keys,u16* values){
    int spot=threadIdx.x&15,line=threadIdx.x>>4;
    int4 k[4],v[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        const int4* from=(const int4*)(cache+(u64)((begin+line+16*i)%span)*groups*256)+side*16+spot;
        k[i]=from[0];
        v[i]=from[groups*16];
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;i++){
        ((int4*)(keys+(line+16*i)*WIDE))[spot]=k[i];
        ((int4*)(values+(line+16*i)*WIDE))[spot]=v[i];
    }
    __syncthreads();
}
// producto de 16 filas por 16 columnas, right se recoge de memoria compartida (turned lo gira)
__device__ __forceinline__ void museCross(float* near,float* far,const u32* left,const u16* right,bool turned){
#if __CUDA_ARCH__ >= 800
    u32 at=(u32)__cvta_generic_to_shared(right),b[4];
    if(turned) asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]):"r"(at));
    else asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]):"r"(at));
    #pragma unroll
    for(int i=0;i<2;i++){
        float* c=i?far:near;
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(left[0]),"r"(left[1]),"r"(left[2]),"r"(left[3]),"r"(b[2*i]),"r"(b[2*i+1]));
    }
#endif
}
// cada 32 hilos llevan una fila con las 16 cabezas de su lado, y cada bloque un trozo del contexto
// depths y masks vienen vacios al leer en linea, en el arbol masks dice que filas son sus ancestros
extern "C" __global__ void __launch_bounds__(256) museLook(const float* query,const u16* cache,const int* pos,const int* depths,const u32* masks,float* sums,float2* tops,int rows,int span,int window){
    __shared__ __align__(16) u16 keys[PAGE*WIDE];
    __shared__ __align__(16) u16 values[PAGE*WIDE];
    int lane=threadIdx.x&31,head=lane>>2,pair=(lane&3)*2,side=blockIdx.z,base=*pos;
    int first=blockIdx.y*8,row=first+(threadIdx.x>>5),own=min(row,rows-1);
    int oldest=max(0,base+(depths?depths[own]:own)+1-window),newest=masks?base+rows-1:base+own;
    u32 family=masks?masks[own]:0xffffffffu;
    // de la primera pagina que ve la fila de arriba a la ultima que ve la de abajo
    int page=max(0,base+(depths?depths[first]:first)+1-window)/PAGE,end=(masks?base+rows:base+min(first+8,rows))+PAGE-1;
    int pages=end/PAGE-page,stop=page+(int)((u64)pages*(blockIdx.x+1)/gridDim.x);
    page+=(int)((u64)pages*blockIdx.x/gridDim.x);
    float mix[16][4]={},top[2]={-1.e30f,-1.e30f},mass[2]={0.f,0.f};
    u32 ask[8][4];
    if(page<stop){
        const float* from=query+((u64)own*32+side*16+head)*128+pair;
        #pragma unroll
        for(int i=0;i<32;i++){
            float2 x=*(const float2*)(from+(i&1)*1024+(i>>1)*8);
            ask[i>>2][i&3]=museHalves(x.x,x.y);
        }
    }
    for(;page<stop;page++){
        museOpen(cache,page*PAGE,span,side,2,keys,values);
        float match[8][4]={};
        #pragma unroll
        for(int i=0;i<32;i++){
            int up=i&3,part=i>>2;
            museCross(match[2*up],match[2*up+1],ask[part],keys+(16*up+(lane>>4)*8+(lane&7))*WIDE+part*16+(lane&8),false);
        }
        u32 share[4][4];
        #pragma unroll
        for(int h=0;h<2;h++){
            float best=top[h];
            #pragma unroll
            for(int i=0;i<16;i++){
                int where=page*PAGE+(i>>1)*8+pair+(i&1);
                bool seen=where>=oldest&&where<=newest&&(where<base||!masks||(family>>((where-base)&31)&1u));
                float& m=match[i>>1][2*h+(i&1)];
                m=seen?m*0.12751743f:-1.e30f;
                best=fmaxf(best,m);
            }
            best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,1));
            best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,2));
            float fade=exp2f(top[h]-best);
            top[h]=best;
            mass[h]*=fade;
            #pragma unroll
            for(int i=0;i<32;i++) mix[i>>1][2*h+(i&1)]*=fade;
            #pragma unroll
            for(int i=0;i<8;i++){
                float a=exp2f(match[i][2*h]-best),b=exp2f(match[i][2*h+1]-best);
                mass[h]+=a+b;
                share[i>>1][(i&1)*2+h]=museHalves(a,b);
            }
        }
        #pragma unroll
        for(int i=0;i<32;i++){
            int part=i>>2,up=i&3;
            museCross(mix[2*part],mix[2*part+1],share[up],values+(16*up+(lane&15))*WIDE+part*16+(lane>>4)*8,true);
        }
    }
    if(row>=rows) return;
    #pragma unroll
    for(int h=0;h<2;h++){
        u64 to=((u64)blockIdx.x*rows+row)*32+side*16+head+8*h;
        float all=mass[h]+__shfl_xor_sync(0xffffffff,mass[h],1);
        all+=__shfl_xor_sync(0xffffffff,all,2);
        if(!pair) tops[to]=make_float2(top[h],all);
        #pragma unroll
        for(int i=0;i<16;i++) *(float2*)(sums+to*128+i*8+pair)=make_float2(mix[i][2*h],mix[i][2*h+1]);
    }
}
// el borrador mira el contexto con sus 16 filas a la vez y sin orden entre ellas
// un bloque lleva un trozo para las 4 cabezas de un grupo, y 32 hilos hacen una cabeza con media pagina
extern "C" __global__ void __launch_bounds__(256) museGlance(const float* query,const u16* cache,const int* pos,float* sums,float2* tops,int span,int window){
    __shared__ __align__(16) u16 keys[PAGE*WIDE];
    __shared__ __align__(16) u16 values[PAGE*WIDE];
    int lane=threadIdx.x&31,row=lane>>2,pair=(lane&3)*2,mate=threadIdx.x>>5,head=blockIdx.y*4+(mate&3),half=mate>>2,base=*pos;
    int page=max(0,base+1-window)/PAGE,pages=(base+16+PAGE-1)/PAGE-page,stop=page+pages*(int)(blockIdx.x+1)/(int)gridDim.x;
    page+=pages*(int)blockIdx.x/(int)gridDim.x;
    float mix[16][4]={},top[2]={-1.e30f,-1.e30f},mass[2]={0.f,0.f};
    u32 ask[8][4];
    #pragma unroll
    for(int i=0;i<32;i++){
        float2 x=*(const float2*)(query+((row+(i&1)*8)*32+head)*128+pair+(i>>1)*8);
        ask[i>>2][i&3]=museHalves(x.x,x.y);
    }
    for(;page<stop;page++){
        museOpen(cache,page*PAGE,span,blockIdx.y,8,keys,values);
        float match[4][4]={};
        #pragma unroll
        for(int i=0;i<16;i++){
            int up=i&1,part=i>>1;
            museCross(match[2*up],match[2*up+1],ask[part],keys+(32*half+16*up+(lane>>4)*8+(lane&7))*WIDE+part*16+(lane&8),false);
        }
        u32 share[2][4];
        #pragma unroll
        for(int h=0;h<2;h++){
            float best=top[h];
            int oldest=base+row+8*h+1-window;
            #pragma unroll
            for(int i=0;i<8;i++){
                int where=page*PAGE+32*half+(i>>1)*8+pair+(i&1);
                float& m=match[i>>1][2*h+(i&1)];
                m=where>=oldest&&where<base+16?m*0.12751743f:-1.e30f;
                best=fmaxf(best,m);
            }
            best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,1));
            best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,2));
            float fade=exp2f(top[h]-best);
            top[h]=best;
            mass[h]*=fade;
            #pragma unroll
            for(int i=0;i<32;i++) mix[i>>1][2*h+(i&1)]*=fade;
            #pragma unroll
            for(int i=0;i<4;i++){
                float a=exp2f(match[i][2*h]-best),b=exp2f(match[i][2*h+1]-best);
                mass[h]+=a+b;
                share[i>>1][(i&1)*2+h]=museHalves(a,b);
            }
        }
        #pragma unroll
        for(int i=0;i<16;i++){
            int part=i>>1,up=i&1;
            museCross(mix[2*part],mix[2*part+1],share[up],values+(32*half+16*up+(lane&15))*WIDE+part*16+(lane>>4)*8,true);
        }
    }
    #pragma unroll
    for(int h=0;h<2;h++){
        u64 to=((blockIdx.x*2+half)*16+row+8*h)*32+head;
        float all=mass[h]+__shfl_xor_sync(0xffffffff,mass[h],1);
        all+=__shfl_xor_sync(0xffffffff,all,2);
        // si no vio ninguna palabra todas las cuentas salen con el mismo tope, no valen
        if(!pair) tops[to]=make_float2(top[h],top[h]>-1.e29f?all:0.f);
        #pragma unroll
        for(int i=0;i<16;i++) *(float2*)(sums+to*128+i*8+pair)=make_float2(mix[i][2*h],mix[i][2*h+1]);
    }
}
// suma los trozos del contexto de cada cabeza, aplica la compuerta y rebana la fila; un bloque lleva 16 cabezas
extern "C" __global__ void __launch_bounds__(256) museGather(const float* sums,const float2* tops,const float* gate,MuseSlice* slices,int rows,int pieces){
    int row=blockIdx.x>>1,unit=(blockIdx.x&1)*8+threadIdx.y,at=museSpot();
    u64 head=(u64)row*32+unit*2+(at>>7);
    float top=-1.e30f,mass=0.f,v[8]={};
    // de 4 en 4, uno por uno se esperaba cada lectura
    for(int p=0;p<pieces;p+=4){
        float2 piece[4];
        #pragma unroll
        for(int i=0;i<4;i++) piece[i]=tops[(u64)min(p+i,pieces-1)*rows*32+head];
        #pragma unroll
        for(int i=0;i<4;i++) if(piece[i].y>0.f) top=fmaxf(top,piece[i].x);
    }
    for(int p=0;p<pieces;p+=4){
        float2 piece[4];
        float part[4][8];
        #pragma unroll
        for(int i=0;i<4;i++){
            u64 from=(u64)min(p+i,pieces-1)*rows*32+head;
            piece[i]=tops[from];
            museEight(part[i],sums+from*128+(at&127));
        }
        #pragma unroll
        for(int i=0;i<4;i++){
            if(p+i>=pieces||piece[i].y<=0.f) continue;
            float fade=exp2f(piece[i].x-top);
            mass+=piece[i].y*fade;
            #pragma unroll
            for(int k=0;k<8;k++) v[k]+=part[i][k]*fade;
        }
    }
    float open[8];
    if(gate) museEight(open,gate+head*128+(at&127));
    #pragma unroll
    for(int i=0;i<8;i++) v[i]/=gate?mass*(1.f+expf(-open[i])):mass;
    museCarve(v,slices[(u64)(row>>3)*16+unit],row&7);
}
extern "C" __global__ void musePrepare(float* x,const float* w,float* cache,const float* value,const int* pos,int heads,int stride,int span,float theta,float eps){
    int t=threadIdx.x,h=blockIdx.x,row=blockIdx.y,p=*pos+row;
    int a=row*stride+h*128;
    int j=theta<0?t:2*t,other=theta<0?64:1;
    float u=x[a+j],v=x[a+j+other];
    __shared__ float pair[2];
    float sum=museSum(u*u+v*v);
    if(!(t&31)) pair[t>>5]=sum;
    __syncthreads();
    float r=rsqrtf((pair[0]+pair[1])/128.f+eps);
    u*=r*w[j]; v*=r*w[j+other];
    float s=0,c=1;
    if(theta!=0) sincosf(p*powf(fabsf(theta),-t/64.f),&s,&c);
    float* dst=cache?cache+(u64)(p%span)*heads*256+h*128:x+a;
    dst[j]=u*c-v*s;
    dst[j+other]=u*s+v*c;
    if(cache){
        dst[heads*128+j]=value[row*heads*128+h*128+j];
        dst[heads*128+j+other]=value[row*heads*128+h*128+j+other];
    }
}
extern "C" __global__ void museAttend(float* query,const float* gate,const float* cache,const int* pos,int heads,int groups,int stride,int span,int window){
    int lane=threadIdx.x,w=threadIdx.y,h=blockIdx.x,p=*pos+blockIdx.y;
    int a=blockIdx.y*stride+h*128+lane,g=h/(heads/groups);
    float q[4],acc[4]={};
    for(int j=0;j<4;j++) q[j]=query[a+j*32];
    float peak=-1.e30f,den=0;
    for(int i=max(0,p+1-window)+w;i<=(gate?p:*pos+15);i+=8){
        auto k=cache+(u64)(i%span)*groups*256+g*128+lane;
        float dot=0;
        for(int j=0;j<4;j++) dot+=q[j]*k[j*32];
        dot=museSum(dot)*0.08838834765f;
        float top=fmaxf(dot,peak),old=expf(peak-top),add=expf(dot-top);
        for(int j=0;j<4;j++) acc[j]=old*acc[j]+add*k[groups*128+j*32];
        den=den*old+add;
        peak=top;
    }
    __shared__ float peaks[8],mass[8],values[8][128];
    if(!lane){peaks[w]=peak;mass[w]=den;}
    for(int j=0;j<4;j++) values[w][lane+j*32]=acc[j];
    __syncthreads();
    if(w>=4) return;
    float top=peaks[0];
    for(int i=1;i<8;i++) top=fmaxf(top,peaks[i]);
    float sum=0,total=0;
    for(int i=0;i<8;i++){
        float weight=expf(peaks[i]-top);
        sum+=values[i][lane+w*32]*weight;
        total+=mass[i]*weight;
    }
    int b=blockIdx.y*heads*128+h*128+lane+w*32;
    query[a+w*32]=sum/(total*(gate?1.f+expf(-gate[b]):1.f));
}
extern "C" __global__ void museTreePrepare(float* x,const float* w,float* cache,const float* value,const int* pos,const int* depths,int heads,int stride,int span,float theta,float eps){
    int t=threadIdx.x,h=blockIdx.x,row=blockIdx.y;
    int p=*pos+depths[row],slot=*pos+row;
    int a=row*stride+h*128;
    int j=theta<0?t:2*t,other=theta<0?64:1;
    float u=x[a+j],v=x[a+j+other];
    __shared__ float pair[2];
    float sum=museSum(u*u+v*v);
    if(!(t&31)) pair[t>>5]=sum;
    __syncthreads();
    float r=rsqrtf((pair[0]+pair[1])/128.f+eps);
    u*=r*w[j]; v*=r*w[j+other];
    float s=0,c=1;
    if(theta!=0) sincosf(p*powf(fabsf(theta),-t/64.f),&s,&c);
    float* dst=cache?cache+(u64)(slot%span)*heads*256+h*128:x+a;
    dst[j]=u*c-v*s;
    dst[j+other]=u*s+v*c;
    if(cache){
        dst[heads*128+j]=value[row*heads*128+h*128+j];
        dst[heads*128+j+other]=value[row*heads*128+h*128+j+other];
    }
}
extern "C" __global__ void museTreeAttend(float* query,const float* gate,const float* cache,const int* pos,const int* depths,const unsigned* masks,int heads,int groups,int stride,int span,int window){
    int lane=threadIdx.x,w=threadIdx.y,h=blockIdx.x,row=blockIdx.y,base=*pos;
    unsigned mask=masks[row];
    int a=row*stride+h*128+lane,g=h/(heads/groups);
    float q[4],acc[4]={};
    for(int j=0;j<4;j++) q[j]=query[a+j*32];
    float peak=-1.e30f,den=0;
    for(int i=max(0,base+depths[row]+1-window)+w;i<=base+row;i+=8){
        if(i>=base&&!((mask>>(i-base))&1u)) continue;
        auto k=cache+(u64)(i%span)*groups*256+g*128+lane;
        float dot=0;
        for(int j=0;j<4;j++) dot+=q[j]*k[j*32];
        dot=museSum(dot)*0.08838834765f;
        float top=fmaxf(dot,peak),old=expf(peak-top),add=expf(dot-top);
        for(int j=0;j<4;j++) acc[j]=old*acc[j]+add*k[groups*128+j*32];
        den=den*old+add;
        peak=top;
    }
    __shared__ float peaks[8],mass[8],values[8][128];
    if(!lane){peaks[w]=peak;mass[w]=den;}
    for(int j=0;j<4;j++) values[w][lane+j*32]=acc[j];
    __syncthreads();
    if(w>=4) return;
    float top=peaks[0];
    for(int i=1;i<8;i++) top=fmaxf(top,peaks[i]);
    float sum=0,total=0;
    for(int i=0;i<8;i++){
        float weight=expf(peaks[i]-top);
        sum+=values[i][lane+w*32]*weight;
        total+=mass[i]*weight;
    }
    int b=row*heads*128+h*128+lane+w*32;
    query[a+w*32]=sum/(total*(1.f+expf(-gate[b])));
}
// junta en el contexto las filas del camino aceptado: path trae cuantas son y cuales, siempre de menor a mayor
extern "C" __global__ void museKeepPath(float* cache,const int* pos,const int* path,int floats,int span){
    int c=blockIdx.x*256+threadIdx.x;
    if(c>=floats) return;
    for(int i=1;i<path[0];i++){
        int from=path[1+i];
        if(from!=i) cache[(u64)((*pos+i)%span)*floats+c]=cache[(u64)((*pos+from)%span)*floats+c];
    }
}
extern "C" __global__ void museRmsPack(const float* in,const float* scale,i8* packed,float* scales,int* sums,int width,float eps){
    __shared__ float sumsBlock[8];
    int t=threadIdx.x,lane=t&31,warp=t>>5,row=blockIdx.x;
    const float* x=in+(u64)row*width;
    float v=0.f;
    for(int j=t;j<width;j+=256) v+=x[j]*x[j];
    v=museSum(v);
    if(!lane) sumsBlock[warp]=v;
    __syncthreads();
    float r=rsqrtf(museSum(lane<8?sumsBlock[lane]:0.f)/width+eps);
    int groups=width>>5;
    u64 base=(u64)row*groups;
    for(int g=warp;g<groups;g+=8){
        int j=(g<<5)+lane;
        float y=x[j]*r*(scale?scale[j]:1.f);
        float peak=fabsf(y);
        for(int k=16;k;k>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,k));
        float d=peak/127.f;
        int q=d>0.f?__float2int_rn(y/d):0;
        packed[(base+g)*32+lane]=(i8)q;
        int total=q;
        for(int k=16;k;k>>=1) total+=__shfl_xor_sync(0xffffffff,total,k);
        if(!lane){scales[base+g]=d;sums[base+g]=total;}
    }
}
extern "C" __global__ void musePostRmsPack(const float* in,const float* postScale,float* residual,const float* nextScale,i8* packed,float* scales,int* sums,int width,float eps){
    extern __shared__ float cached[];
    __shared__ float sumsBlock[8];
    __shared__ float sumsBlock2[8];
    int t=threadIdx.x,lane=t&31,warp=t>>5,row=blockIdx.x;
    const float* x=in+(u64)row*width;
    float* res=residual+(u64)row*width;
    float v=0.f;
    for(int j=t;j<width;j+=256) v+=x[j]*x[j];
    v=museSum(v);
    if(!lane) sumsBlock[warp]=v;
    __syncthreads();
    float r1=rsqrtf(museSum(lane<8?sumsBlock[lane]:0.f)/width+1e-8f);
    float v2=0.f;
    for(int j=t;j<width;j+=256){
        float y=res[j]+x[j]*r1*postScale[j];
        res[j]=y;
        cached[j]=y;
        v2+=y*y;
    }
    v2=museSum(v2);
    if(!lane) sumsBlock2[warp]=v2;
    __syncthreads();
    float r2=rsqrtf(museSum(lane<8?sumsBlock2[lane]:0.f)/width+eps);
    int groups=width>>5;
    u64 base=(u64)row*groups;
    for(int g=warp;g<groups;g+=8){
        int j=(g<<5)+lane;
        float y=cached[j]*r2*nextScale[j];
        float peak=fabsf(y);
        for(int k=16;k;k>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,k));
        float d=peak/127.f;
        int q=d>0.f?__float2int_rn(y/d):0;
        packed[(base+g)*32+lane]=(i8)q;
        int total=q;
        for(int k=16;k;k>>=1) total+=__shfl_xor_sync(0xffffffff,total,k);
        if(!lane){scales[base+g]=d;sums[base+g]=total;}
    }
}
extern "C" __global__ void museSwigluPack(const float* up,const float* gate,i8* packed,float* scales,int* sums,int groups){
    int g=blockIdx.x*8+threadIdx.y;
    if(g>=groups) return;
    int lane=threadIdx.x;
    int j=(g<<5)+lane;
    float gv=gate[j];
    float y=up[j]*(gv/(1.f+expf(-gv)));
    float peak=fabsf(y);
    for(int k=16;k;k>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,k));
    float d=peak/127.f;
    int q=d>0.f?__float2int_rn(y/d):0;
    packed[j]=(i8)q;
    int total=q;
    for(int k=16;k;k>>=1) total+=__shfl_xor_sync(0xffffffff,total,k);
    if(!lane){scales[g]=d;sums[g]=total;}
}
extern "C" __global__ void museSoftcap(float* out,int count,float scale,float cap){
    int j=blockIdx.x*256+threadIdx.x;
    if(j<count) out[j]=cap*tanhf(out[j]*scale/cap);
}
extern "C" __global__ void museSwiglu(float* up,const float* gate,int count){
    int j=blockIdx.x*256+threadIdx.x;
    if(j<count) up[j]*=gate[j]/(1.f+expf(-gate[j]));
}
extern "C" __global__ void museTap(const float* src,float* out,int width,int slot){
    int j=blockIdx.x*256+threadIdx.x;
    if(j<width) out[(blockIdx.y*5+slot)*width+j]=src[blockIdx.y*width+j];
}
extern "C" __global__ void museFilter(const float* x,const float* coeff,const float* delta,float* out,int width,int post){
    int col=blockIdx.x*256+threadIdx.x,row=blockIdx.y;
    if(col>=width) return;
    int groups=width/16;
    int i=row*width+col;
    int d=(row*4+2*post)*groups+col/16;
    int c=post*2*width+col;
    float y=x[i]*(coeff[c]+delta[d]);
    if(row) y+=x[i-width]*(coeff[c+width]+delta[d+groups]);
    out[i]=post?out[i]+y:y;
}
extern "C" __global__ void __launch_bounds__(256) museShortlist(const float* logits,int vocab,int* ids,float* scores,float scale,float cap){
    int r=blockIdx.x,t=threadIdx.x;
    const float* row=logits+(u64)(r+1)*vocab;
    __shared__ float rank[256];
    __shared__ int word[256];
    __shared__ float candV[512];
    __shared__ int candI[512];
    __shared__ int candN;
    __shared__ float floorVal;
    float best=-1.e30f;
    int bestI=0;
    int v4=vocab>>2;
    const float4* row4=(const float4*)row;
    for(int j=t;j<v4;j+=256){
        float4 q=__ldg(row4+j);
        int base=j<<2;
        if(q.x>best){best=q.x;bestI=base;}
        if(q.y>best){best=q.y;bestI=base+1;}
        if(q.z>best){best=q.z;bestI=base+2;}
        if(q.w>best){best=q.w;bestI=base+3;}
    }
    for(int j=(v4<<2)+t;j<vocab;j+=256){
        float v=__ldg(row+j);
        if(v>best){best=v;bestI=j;}
    }
    rank[t]=best;
    word[t]=bestI;
    __syncthreads();
    if(!t){
        int selI[16];
        float selV[16];
        for(int k=0;k<16;k++){
            int bPos=0;
            float bv=-1.e30f;
            int bi=0;
            for(int i=0;i<256;i++){
                float cv=rank[i];
                int ci=word[i];
                if(cv>bv||(cv==bv&&ci<bi)){bv=cv;bi=ci;bPos=i;}
            }
            selV[k]=bv;
            selI[k]=bi;
            rank[bPos]=-1.e30f;
        }
        floorVal=selV[15];
        candN=0;
    }
    __syncthreads();
    float thr=floorVal;
    for(int j=t;j<v4;j+=256){
        float4 q=__ldg(row4+j);
        int base=j<<2;
        if(q.x>=thr){int p=atomicAdd(&candN,1);if(p<512){candV[p]=q.x;candI[p]=base;}}
        if(q.y>=thr){int p=atomicAdd(&candN,1);if(p<512){candV[p]=q.y;candI[p]=base+1;}}
        if(q.z>=thr){int p=atomicAdd(&candN,1);if(p<512){candV[p]=q.z;candI[p]=base+2;}}
        if(q.w>=thr){int p=atomicAdd(&candN,1);if(p<512){candV[p]=q.w;candI[p]=base+3;}}
    }
    for(int j=(v4<<2)+t;j<vocab;j+=256){
        float v=__ldg(row+j);
        if(v>=thr){int p=atomicAdd(&candN,1);if(p<512){candV[p]=v;candI[p]=j;}}
    }
    __syncthreads();
    if(!t){
        int total=min(candN,512);
        int previous=-1;
        float bound=1.e30f;
        for(int k=0;k<16;k++){
            float bv=-1.e30f;
            int bi=0;
            for(int i=0;i<total;i++){
                float v=candV[i];
                int idx=candI[i];
                if((v<bound||(v==bound&&idx>previous))&&(v>bv||(v==bv&&idx<bi))){bv=v;bi=idx;}
            }
            previous=bi;
            bound=bv;
            ids[r*16+k]=bi;
            scores[r*16+k]=bv;
        }
    }
}
// una palabra por las partes que no se leyeron, x trae esas columnas y cada grupo de 32 hilos hace una
__device__ __forceinline__ float museRest(const u8* bricks,int word,const float* x){
    int lane=threadIdx.x&31,row=word&31,col=(lane>>3)*64+(lane&1)*32+(lane>>1&3)*8;
#ifdef SLABS
    // la salida en losas de 6 bits: columnas pares e impares en palabras distintas y una escala cada 16
    int j=col>>5,place=((row&7)*4+(lane>>1&3))*16+(row>>3&1)*4;
    float sum=0.f;
    #pragma unroll
    for(int i=0;i<SKIP;i++){
        const u8* p=bricks+((u64)(word>>5)*(READ+SKIP)*2+musePart[READ+i]*2+(row>>4))*(MuseKind<14>::BYTES/2);
        const u32 *low=(const u32*)(p+(j>>1)*512+place),*high=(const u32*)(p+2048+(j>>2)*512+place);
        u32 pair[2]={((low[0]>>(j&1)*4)&0x0F0F0F0Fu)|((high[0]>>(j&3)*2)&0x03030303u)<<4,((low[2]>>(j&1)*4)&0x0F0F0F0Fu)|((high[2]>>(j&3)*2)&0x03030303u)<<4};
        float some=0.f;
        #pragma unroll
        for(int k=0;k<8;k++) some+=x[i*256+col+k]*(float)((int)((pair[k&1]>>(k>>1)*8)&63u)-32);
        sum+=half(*(const u16*)(p+3328+(row&15)*2))*(float)((const signed char*)p)[3072+(row&15)*16+(col>>4)]*some;
    }
    return museSum(sum);
#else
    const u8* brick=bricks+(u64)(word>>5)*(READ+SKIP)*BRICK;
    int spot=(row>>4)*2048+(lane>>3)*512+((row&7)*4+(lane>>1&3))*16+((lane&1)*2+(row>>3&1))*4;
    u32 codes[SKIP],tail[SKIP];
    #pragma unroll
    for(int i=0;i<SKIP;i++){
        const u8* p=brick+musePart[READ+i]*BRICK;
        codes[i]=*(const u32*)(p+spot);
        tail[i]=*(const u32*)(p+4096+row*4);
    }
    float total=0.f;
    #pragma unroll
    for(int i=0;i<SKIP;i++){
        float some=0.f,all=0.f;
        #pragma unroll
        for(int k=0;k<8;k++){
            float v=x[i*256+col+k];
            some+=v*(float)((int)(codes[i]<<(28-4*k))>>28);
            all+=v;
        }
        total+=half((u16)tail[i])*some+half((u16)(tail[i]>>16))*all;
    }
    return museSum(total);
#endif
}
// al cargar: lo que suma cada palabra con la media y con cada direccion
extern "C" __global__ void __launch_bounds__(256) museLeanRows(const u8* bricks,const float* columns,float* out){
    __shared__ float x[SKIP*256];
    int t=threadIdx.x;
    for(int i=t;i<SKIP*256;i+=256) x[i]=columns[blockIdx.y*SKIP*256+i];
    __syncthreads();
    for(int i=0;i<4;i++){
        int word=blockIdx.x*32+i*8+(t>>5);
        float v=museRest(bricks,word,x);
        if(!(t&31)) out[word*8+blockIdx.y]=v;
    }
}
// cuanto tiene cada fila del borrador en cada direccion
extern "C" __global__ void __launch_bounds__(256) museAim(const float* x,const float* columns,float* aim){
    __shared__ float room[8][6];
    int t=threadIdx.x;
    float sum[6]={0.f,0.f,0.f,0.f,0.f,0.f};
    #pragma unroll 2
    for(int i=0;i<SKIP;i++){
        float v=x[(blockIdx.x*(READ+SKIP)+musePart[READ+i])*256+t]-columns[i*256+t];
        #pragma unroll
        for(int d=0;d<6;d++) sum[d]+=v*columns[((d+1)*SKIP+i)*256+t];
    }
    #pragma unroll
    for(int d=0;d<6;d++){
        sum[d]=museSum(sum[d]);
        if(!(t&31)) room[t>>5][d]=sum[d];
    }
    __syncthreads();
    if(t<8){
        float all=t?0.f:1.f;
        if(t&&t<7) for(int w=0;w<8;w++) all+=room[w][t-1];
        aim[blockIdx.x*8+t]=all;
    }
}
struct MuseBid { float value; int word; };
__device__ __forceinline__ bool museOver(MuseBid a,MuseBid b){return a.value>b.value||(a.value==b.value&&a.word<b.word);}
// cuantos de la lista van por delante
__device__ __forceinline__ int museRank(const MuseBid* list,int count,MuseBid mine){
    int ahead=0;
    for(int i=0;i<count;i++) ahead+=museOver(list[i],mine);
    return ahead;
}
// 48 bloques por fila se reparten el vocabulario, cada uno termina de sumar las palabras que mejor pintan
extern "C" __global__ void __launch_bounds__(256) museFinish(const float* logits,int vocab,const float* x,const u8* bricks,const u16* lean,const float* aim,MuseBid* bids){
    __shared__ float rest[SKIP*256];
    __shared__ MuseBid best[256],list[48];
    __shared__ MuseBid least;
    __shared__ int found;
    int t=threadIdx.x,row=blockIdx.y+1,quota=blockIdx.y<6?32:16;
    const float* from=logits+(u64)row*vocab;
    bids+=(blockIdx.y*48+blockIdx.x)*48;
    for(int i=t;i<SKIP*256;i+=256) rest[i]=x[(row*(READ+SKIP)+musePart[READ+(i>>8)])*256+t];
    MuseBid first={-1.e30f,0x7fffffff},second=first;
    // de 8 en 8 y salteadas, las palabras comunes estan juntas
    for(int j=((t>>3)*48+blockIdx.x)*8+(t&7);j<vocab;j+=32*48*8){
        // las marcas de turno y de pensar no se parecen a las palabras y la estimacion les falla, esas pasan siempre
        MuseBid now={j>=vocab-2048&&j<vocab-2000?from[j]+1.e6f:from[j],j};
        if(museOver(now,first)){second=first;first=now;}
        else if(museOver(now,second)) second=now;
    }
    best[t]=first;
    if(!t) found=0;
    if(t<48){bids[t].value=-1.e30f;bids[t].word=0x7fffffff;}
    __syncthreads();
    if(museRank(best,256,first)==quota-1) least=first;
    __syncthreads();
    if(!museOver(least,first)) list[atomicAdd(&found,1)]=first;
    __syncthreads();
    if(!museOver(least,second)){
        int i=atomicAdd(&found,1);
        if(i<48) list[i]=second;
    }
    __syncthreads();
    int count=min(found,48);
    for(int i=t>>5;i<count;i+=8){
        MuseBid now=list[i];
        now.value=from[now.word]+museRest(bricks,now.word,rest)-museGuess(lean+now.word*8,aim+row*8);
        if(!(t&31)) bids[i]=now;
    }
}
// las keep palabras mas altas de cada fila en orden, con el tope de los puntajes ya puesto
extern "C" __global__ void __launch_bounds__(512) museTop(const float* logits,int vocab,int keep,float scale,float cap,float* out){
    __shared__ MuseBid best[512],list[1024];
    __shared__ MuseBid least;
    __shared__ int found;
    int t=threadIdx.x;
    const float* row=logits+(u64)blockIdx.x*vocab;
    MuseBid mine={-1.e30f,0x7fffffff};
    int j=t;
    for(;j+7*512<vocab;j+=8*512){
        float v[8];
        #pragma unroll
        for(int i=0;i<8;i++) v[i]=row[j+i*512];
        #pragma unroll
        for(int i=0;i<8;i++) if(v[i]>mine.value){mine.value=v[i];mine.word=j+i*512;}
    }
    for(;j<vocab;j+=512) if(row[j]>mine.value){mine.value=row[j];mine.word=j;}
    best[t]=mine;
    if(!t) found=0;
    __syncthreads();
    if(museRank(best,512,mine)==keep-1) least=mine;
    __syncthreads();
    // si un grupo no llega a este valor tampoco esta entre las keep primeras
    MuseBid floor=least;
    if(!museOver(floor,mine)){
        for(j=t;j<vocab;j+=512) if(row[j]>=floor.value){
            int i=atomicAdd(&found,1);
            if(i<1024){list[i].value=row[j];list[i].word=j;}
        }
    }
    __syncthreads();
    int count=min(found,1024);
    out+=(u64)blockIdx.x*2*keep;
    for(int i=t;i<count;i+=512){
        int rank=museRank(list,count,list[i]);
        if(rank>=keep) continue;
        out[rank]=cap*tanhf(list[i].value*scale/cap);
        out[keep+rank]=__int_as_float(list[i].word);
    }
}
// junta los 48 bloques de una fila y deja sus 16 mejores en orden
extern "C" __global__ void __launch_bounds__(256) museWinners(const MuseBid* bids,int* ids,float* scores){
    __shared__ MuseBid best[256],list[256];
    __shared__ MuseBid least;
    __shared__ int found;
    int t=threadIdx.x;
    bids+=blockIdx.x*48*48;
    MuseBid mine[9],top;
    #pragma unroll
    for(int i=0;i<9;i++){
        mine[i]=bids[i*256+t];
        if(!i||museOver(mine[i],top)) top=mine[i];
    }
    best[t]=top;
    if(!t) found=0;
    __syncthreads();
    if(top.value>-1.e30f&&museRank(best,256,top)==15) least=top;
    __syncthreads();
    #pragma unroll
    for(int i=0;i<9;i++) if(!museOver(least,mine[i])){
        int k=atomicAdd(&found,1);
        if(k<256) list[k]=mine[i];
    }
    __syncthreads();
    int count=min(found,256);
    if(t>=count) return;
    int rank=museRank(list,count,list[t]);
    if(rank<16){ids[blockIdx.x*16+rank]=list[t].word;scores[blockIdx.x*16+rank]=list[t].value;}
}
// puntaje de cada candidato despues de cada candidato de la fila anterior
extern "C" __global__ void museLinks(const int* anchor,const int* ids,const float* scores,const float* features,const unsigned short* left,const unsigned short* right,float* out){
    int r=blockIdx.x,t=threadIdx.x,k=threadIdx.y;
    int b=ids[r*16+k]*256;
    float mine[8];
    for(int j=0;j<8;j++) mine[j]=__uint_as_float((unsigned)right[b+j*32+t]<<16)*features[256*(r+1)+j*32+t];
    for(int p=0;p<(r?16:1);p++){
        int a=(r?ids[(r-1)*16+p]:*anchor)*256;
        float sum=0;
        for(int j=0;j<8;j++) sum+=__uint_as_float((unsigned)left[a+j*32+t]<<16)*mine[j];
        sum=museSum(sum);
        if(!t) out[(r*16+p)*16+k]=sum+scores[r*16+k];
    }
}
extern "C" __global__ void museChoose(const int* ids,const float* scores,const float* features,const unsigned short* left,const unsigned short* right,int* selected){
    int t=threadIdx.x,candidate=threadIdx.y;
    __shared__ float values[16];
    for(int r=0;r<15;r++){
        int idx=r*16+candidate;
        int a=selected[r]*256,b=ids[idx]*256;
        float sum=0;
        for(int j=t;j<256;j+=32){
            float u=__uint_as_float((unsigned)left[a+j]<<16);
            float v=__uint_as_float((unsigned)right[b+j]<<16);
            sum+=u*v*features[256*(r+1)+j];
        }
        sum=museSum(sum);
        if(!t) values[candidate]=sum+scores[idx];
        __syncthreads();
        if(!t && !candidate){
            int best=0;
            for(int j=1;j<16;j++) if(values[j]>values[best]) best=j;
            selected[r+1]=ids[16*r+best];
        }
        __syncthreads();
    }
}
)";

#pragma once

inline bool GpuModel::loadMuse(int threads) {
    muse = dense = true;
    foresee = residual = streamPrefill = pinWarm = false;
    auto number = [&](std::string key) {
        auto it = file.meta.find(file.arch + "." + key);
        return it == file.meta.end() ? 0.f : (float)it->second.real;
    };
    int width = file.hidden;
    museHeads = metaWhole(file, file.arch + ".attention.head_count", 0);
    museGroups = metaWhole(file, file.arch + ".attention.head_count_kv", 0);
    museDim = metaWhole(file, file.arch + ".attention.key_length", 0);
    museWindow = metaWhole(file, file.arch + ".attention.sliding_window", 0);
    museTheta = number("rope.freq_base");
    museEps = number("attention.layer_norm_rms_epsilon");
    museScale = number("logit_scale");
    museCap = number("final_logit_softcapping");
    museLocal = file.meta[file.arch + ".attention.sliding_window_pattern"].wholes;
    contextLimit = std::min(contextLimit, (int)file.contextLength);
    if(width <= 0 || width > 65536 || width % 32 || !file.layers || file.layers > 512 || museLocal.size() != file.layers || museHeads <= 0 ||
       museHeads > 512 || museGroups <= 0 || museHeads % museGroups || museDim != 128 || contextLimit <= 0 || museWindow <= 0 ||
       !(museTheta > 0 && museEps > 0 && museScale > 0 && museCap > 0)) {
        problem = "Invalid Muse attention or output metadata";
        return false;
    }
    auto embed = findTensor(file, "token_embd.weight");
    if(!embed || !embed->dims[1] || embed->dims[1] > 2000000 || embed->dims[1] != file.meta["tokenizer.ggml.tokens"].texts.size()) {
        problem = "Invalid Muse vocabulary";
        return false;
    }

    std::vector<const TensorInfo*> weights;
    auto check = [&](std::string key, int cols, int rows = 1) {
        auto t = findTensor(file, key + ".weight");
        if(!t || !knownType(t->type) || t->dims[0] != cols || t->dims[1] != rows || t->dims[2] != 1 || t->dims[3] != 1 ||
           cols % typeInfo(t->type).blockElements || (rows > 1 && cols % 32)) {
            problem = "Missing or incompatible Muse tensor " + key;
            return false;
        }

        weights.push_back(t);
        return true;
    };
    if(!check("token_embd", width, (int)embed->dims[1]) || !check("output_norm", width) || !check("output", width, (int)embed->dims[1]))
        return false;
    int q = museHeads * museDim, kv = museGroups * museDim;
    for(unsigned i = 0; i < file.layers; ++i) {
        std::string b = "blk." + std::to_string(i) + ".";
        auto up = findTensor(file, b + "ffn_up.weight");
        if(!up || !up->dims[1] || up->dims[1] > 262144) {
            problem = "Invalid " + b + "ffn_up";
            return false;
        }
        int ff = (int)up->dims[1];
        for(auto name : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
            if(!check(b + name, width)) return false;
        if(findTensor(file, b + "attn_qkv.weight")) {
            problem = "Muse needs separate Q, K and V projections";
            return false;
        } else if(!check(b + "attn_q", width, q) || !check(b + "attn_k", width, kv) || !check(b + "attn_v", width, kv))
            return false;
        if(!check(b + "attn_q_norm", museDim) || !check(b + "attn_k_norm", museDim) || !check(b + "attn_gate", width, q) ||
           !check(b + "attn_output", q, width) || !check(b + "ffn_up", width, ff) || !check(b + "ffn_gate", width, ff) ||
           !check(b + "ffn_down", ff, width))
            return false;
    }
    std::string source = R"(
#define HIDDEN 6656
#define HC 1
#define HCW 6656
#define HCR 32
#define KUSED 1
#define EXPERTS 32
#define PLAN_EXPERTS 32
#define CONVW 4
#define INNER 19968
#define VHEADS 32
#define KHEADS 2
#define QHEADS 32
#define KVHEADS 2
#define KVW 256
#define IHEADS 0
#define EXACT_MIX 0
#define SILU_NORM 1
)";
    source += quantKernelSource;
    source += modelKernelSource;
    source += museSource;
    if(!useCuda()) {
        problem = "Muse CUDA initialization failed";
        return false;
    }
    for(const std::string& blockKey : file.paths) {
        MappedFile mapped;
        mapped.file = CreateFileA(blockKey.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if(mapped.file != INVALID_HANDLE_VALUE) mapped.mapping = CreateFileMappingA(mapped.file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if(mapped.mapping) mapped.base = (const uint8_t*)MapViewOfFile(mapped.mapping, FILE_MAP_READ, 0, 0, 0);
        maps.push_back(mapped);
        if(!mapped.base) {
            problem = "cannot map " + blockKey;
            return false;
        }
    }
    // con escalas distintas dentro del bloque van en losas: los mismos bits del archivo en el orden en que los lee la tarjeta
    bool slabs = !legacy && !amdCards && cudaLink().major >= 8 && width <= 8192 && !std::getenv("SNEO_NO_SLABS"), even = true;
    for(auto t : weights) {
        if(t == embed || t->dims[1] == 1) continue;
        if(t->type < 12 || t->type > 14 || t->dims[0] % 256 || t->dims[1] % 64) slabs = false;
        // si la primera fila de todas trae una sola escala por bloque el archivo va en ladrillos
        for(int u = 0; slabs && even && u < int(t->dims[0] / 256); u++) {
            const uint8_t* s = maps[t->file].base + t->offset + u * 144 + 4;
            if(t->type != 12) even = false;
            else for(int i = 0; i < 4; i++) if(s[i] != s[0] || (s[i + 8] & 15) != (s[0] & 15) || s[i + 4] != s[4]) even = false;
        }
        auto at = t->name.find(".ffn_up.");
        if(at != std::string::npos) {
            auto gate = findTensor(file, t->name.substr(0, at) + ".ffn_gate.weight");
            if(!gate || gate->type != t->type) slabs = false;
        }
    }
    if(even) slabs = false;
    museSlabs = slabs;
    // sin losas se compila lo mismo de siempre
    if(slabs) source = "#define SLABS 1\n" + source;
    if(!buildModule(source, module)) {
        problem = "Muse CUDA initialization failed " + module.log;
        return false;
    }

    auto grab = [&](uint64_t bytes) {
        uint64_t ptr = 0;
        if(cudaLink().alloc(&ptr, bytes)) {
            problem = "Insufficient GPU memory for Muse weights";
            return uint64_t(0);
        }
        allocations.push_back(ptr);
        vramHeld += bytes;
        return ptr;
    };
    std::vector<uint8_t> blob(33936);
    memcpy(blob.data(), grid2xxs, 2048);
    memcpy(blob.data() + 2048, grid2xs, 4096);
    memcpy(blob.data() + 6144, grid2s, 8192);
    memcpy(blob.data() + 14336, grid3xxs, 1024);
    memcpy(blob.data() + 15360, grid3s, 2048);
    memcpy(blob.data() + 17408, signTable, 128);
    memcpy(blob.data() + 17536, nonLinear4, 16);
    memcpy(blob.data() + 17552, grid1s, 16384);
    uint64_t table = grab(blob.size());
    if(!table || cudaLink().copyUp(table, blob.data(), blob.size()) != 0) {
        problem = "Cannot upload quantization tables";
        return false;
    }
    tables = {table, table + 2048, table + 6144, table + 14336, table + 15360, table + 17408, table + 17536, table + 17552};

    legacy = legacy || cudaLink().major < 8;
    auto& queue = cudaQueue();
    if(!queue.ready || queue.streamCreate(&stream, 0)) {
        problem = "Muse stream unavailable";
        return false;
    }
    auto fp16Float = [](uint16_t h) {
        uint32_t s = (uint32_t)(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1fu;
        uint32_t m = h & 0x3ffu;
        uint32_t f;
        if(e == 0) {
            if(m == 0) f = s;
            else {
                e = 113u;
                while((m & 0x400u) == 0) { m <<= 1; e--; }
                f = s | (e << 23) | ((m & 0x3ffu) << 13);
            }
        } else if(e == 31) f = s | 0x7f800000u | (m << 13);
        else f = s | ((e + 112u) << 23) | (m << 13);
        float out;
        memcpy(&out, &f, 4);
        return out;
    };
    auto floatFp16 = [](float x) -> uint16_t {
        uint32_t u;
        memcpy(&u, &x, 4);
        uint32_t s = (u >> 16) & 0x8000u;
        int32_t e = (int32_t)((u >> 23) & 0xffu) - 112;
        uint32_t m = u & 0x7fffffu;
        if(e <= 0) {
            if(e < -10) return (uint16_t)s;
            m |= 0x800000u;
            int sh = 14 - e;
            uint32_t r = (m >> (sh - 1)) & 1u;
            return (uint16_t)(s | ((m >> sh) + r));
        }
        if(e >= 31) return (uint16_t)(s | 0x7c00u);
        uint32_t r = (m >> 12) & 1u;
        uint32_t out = s | ((uint32_t)e << 10) | (m >> 13);
        return (uint16_t)(out + r);
    };
    // sitio de un peso de 4 bits dentro de su ladrillo, el mismo orden en que lo lee la tarjeta
    auto putCode = [](uint8_t* brick, int row, int col, int code) {
        int lane = row % 8 * 4 + col % 32 / 8, word = (col & 32) / 16 + row % 16 / 8;
        brick[row % 32 / 16 * 2048 + col / 64 * 512 + lane * 16 + word * 4 + col % 8 / 2] |= (code & 15) << (col & 1) * 4;
    };
    // Q4_K con la misma escala en cada bloque de 256 se guarda en ladrillos, si no cuadra se usa como viene
    auto layBricks = [&](const std::string& name, const uint8_t* data, uint64_t bytes, int cols, int rows) {
        int units = cols / 256;
        if(legacy || amdCards || cudaLink().major < 8 || width > 8192 || cols < 256 || cols % 256 || rows % 64 || bytes != uint64_t(rows) * units * 144) return false;
        std::vector<uint8_t> wall(uint64_t(rows) / 32 * units * 4224);
        std::atomic<bool> fits{true};
        auto lay = [&](int from, int to) {
            for(int row = from; row < to && fits; row++) for(int u = 0; u < units; u++) {
                const uint8_t* block = data + (uint64_t(row) * units + u) * 144;
                uint8_t* brick = wall.data() + (uint64_t(row / 32) * units + u) * 4224;
                const uint8_t *scales = block + 4, *codes = block + 16;
                for(int i = 0; i < 4; i++) {
                    int scaleLow = scales[i] & 63, floorLow = scales[i + 4] & 63;
                    int scaleHigh = (scales[i + 8] & 15) | (scales[i] >> 6) << 4, floorHigh = scales[i + 8] >> 4 | (scales[i + 4] >> 6) << 4;
                    if(scaleLow != (scales[0] & 63) || scaleHigh != scaleLow || floorLow != (scales[4] & 63) || floorHigh != floorLow) fits = false;
                }
                uint16_t head[2];
                memcpy(head, block, 4);
                float scale = fp16Float(head[0]) * (scales[0] & 63);
                uint16_t tail[2] = {floatFp16(scale), floatFp16(8 * scale - fp16Float(head[1]) * (scales[4] & 63))};
                memcpy(brick + 4096 + row % 32 * 4, tail, 4);
                for(int col = 0; col < 256; col++) {
                    int code = codes[col / 64 * 32 + col % 32] >> (col & 32 ? 4 : 0) & 15;
                    putCode(brick, row, col, code ^ 8);
                }
            }
        };
        std::vector<std::thread> crew;
        int each = (rows / 32 + 7) / 8 * 32;
        for(int from = 0; from < rows; from += each) crew.emplace_back(lay, from, std::min(rows, from + each));
        for(auto& t : crew) t.join();
        uint64_t to = fits ? grab(wall.size()) : 0;
        if(!to || cudaLink().copyUp(to, wall.data(), wall.size())) return false;
        museMatrix[name + ".bricks"] = to;
        return true;
    };
    auto laySlabs = [&](const std::string& name, const uint8_t* data, int type, int cols, int rows) {
        const int units = cols / 256, size = type == 12 ? 144 : type == 13 ? 176 : 210, half = type == 12 ? 2304 : type == 13 ? 2816 : 3456;
        std::vector<uint8_t> wall(uint64_t(rows) / 16 * units * half);
        auto lay = [&](int from, int to) {
            for(int row = from; row < to; row++) for(int u = 0; u < units; u++) {
                const uint8_t* block = data + (uint64_t(row) * units + u) * size;
                uint8_t* slab = wall.data() + (uint64_t(row / 32) * units * 2 + u * 2 + row % 32 / 16) * half;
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
        uint64_t to = grab(wall.size());
        if(!to || cudaLink().copyUp(to, wall.data(), wall.size())) return false;
        museMatrix[name + ".bricks"] = to;
        return true;
    };
    // una matriz de 16 bits se parte en dos capas de 4: la primera redondea y la segunda guarda el resto, pesa la mitad
    auto layTwin = [&](const std::string& name, const uint16_t* data, int cols, int rows) {
        int units = cols / 256;
        if(legacy || amdCards || cudaLink().major < 8 || width > 8192 || cols % 256 || rows % 32) return false;
        std::vector<uint8_t> walls[2];
        for(auto& wall : walls) wall.resize(uint64_t(rows) / 32 * units * 4224);
        for(int row = 0; row < rows; row++) for(int u = 0; u < units; u++) {
            float left[256], peak = 0;
            for(int col = 0; col < 256; col++) {
                uint32_t bits = uint32_t(data[(uint64_t(row) * units + u) * 256 + col]) << 16;
                memcpy(&left[col], &bits, 4);
                peak = std::max(peak, std::fabs(left[col]));
            }
            for(auto& wall : walls) {
                uint8_t* brick = wall.data() + (uint64_t(row / 32) * units + u) * 4224;
                uint16_t scale[2] = {floatFp16(peak / 7), 0};
                memcpy(brick + 4096 + row % 32 * 4, scale, 4);
                float step = fp16Float(scale[0]);
                peak = step / 2;
                for(int col = 0; col < 256 && step > 0; col++) {
                    int code = std::max(-8, std::min(7, (int)std::lround(left[col] / step)));
                    left[col] -= code * step;
                    putCode(brick, row, col, code);
                }
            }
        }
        for(int i = 0; i < 2; i++) {
            uint64_t to = grab(walls[i].size());
            if(!to || cudaLink().copyUp(to, walls[i].data(), walls[i].size())) return false;
            museMatrix[name + (i ? ".rest" : ".bricks")] = to;
        }
        return true;
    };
    int ffMax = 0;
    for(auto t : weights) {
        if(t == embed) continue;
        auto data = maps[t->file].base + t->offset;
        if(t->dims[1] == 1) {
            std::vector<float> values(t->dims[0]);
            dequantRow(t->type, data, values.data(), values.size());
            auto ptr = grab(values.size() * 4);
            if(!ptr || cudaLink().copyUp(ptr, values.data(), values.size() * 4)) {
                problem = "Muse norm upload failed";
                return false;
            }
            museMatrix[t->name] = ptr;
        } else if(slabs) {
            if(!laySlabs(t->name, data, t->type, (int)t->dims[0], (int)t->dims[1])) {
                problem = "Muse upload failed for " + t->name;
                return false;
            }
            museMatrix[t->name] = 0;
            if(t->name.find(".ffn_up.") != std::string::npos) ffMax = std::max(ffMax, (int)t->dims[1]);
        } else if(t->type == 12 && layBricks(t->name, data, t->bytes, (int)t->dims[0], (int)t->dims[1])) {
            museMatrix[t->name] = 0;
            if(t->name.find(".ffn_up.") != std::string::npos) ffMax = std::max(ffMax, (int)t->dims[1]);
        } else {
            auto ptr = grab(t->bytes);
            if(!ptr || cudaLink().copyUp(ptr, data, t->bytes)) {
                problem = "Muse upload failed for " + t->name;
                return false;
            }
            museMatrix[t->name] = ptr;
            if(t->name.find(".ffn_up.") != std::string::npos) ffMax = std::max(ffMax, (int)t->dims[1]);
        }
    }
    chunk = 512;
    if(const char* path = std::getenv("SNEO_MUSE_DFLASH")) {
        if(*path && !std::getenv("SNEO_NO_DRAFT")) {
            draftPath = path;
            museFlash = true;
        }
    }
    if(museFlash) verifyLimit = 32;
    museHalf = museMatrix.count("blk.0.attn_q.weight.bricks") && museHeads == 32 && museGroups == 2 && q == 4096 && width <= 12288;
    const int maxIn = std::max({museFlash ? 5 * width : width, ffMax, q});
    const int work = std::max({width, ffMax, q + 2 * kv, museFlash ? 19968 : 0});
    musePos = grab(4);
    museInput = grab(4ULL * width * chunk);
    museOutput = grab(4ULL * embed->dims[1] * verifyLimit);
    museShort = grab(512ULL * verifyLimit);
    for(auto& ptr : museWork)
        ptr = grab(4ULL * work * chunk);
    musePacked = grab((slabs ? 4ULL : 2ULL) * maxIn * chunk);
    museScalePtr = musePacked + maxIn * chunk;
    museSumPtr = museScalePtr + maxIn * chunk / 8;
    if(!musePos || !museInput || !museOutput || !musePacked || !museWork[0] || !museWork[1] || !museWork[2] || !museWork[3] || !museWork[4])
        return false;
    for(unsigned i = 0; i < file.layers; i++) {
        int span = museLocal[i] ? std::min<int64_t>(contextLimit, int64_t(museWindow) + chunk + museBack) : contextLimit;
        uint64_t ptr = grab((museHalf ? 4ULL : 8ULL) * kv * span);
        if(!ptr) return false;
        museCache.push_back(ptr);
    }
    if(museFlash) {
        if(!openModel(draftPath, museAssistant, problem)) return false;
        auto& draft = museAssistant;
        auto taps = draft.meta["dflash.target_layers"].wholes;
        museMask = metaWhole(draft, "tokenizer.ggml.mask_token_id", UINT32_MAX);
        if(embed->dims[1] != 202048 || draft.arch != "dflash" || draft.paths.size() != 1 || draft.hidden != 6656 || width != 6656 ||
           draft.layers != 5 || museMask < 0 || museMask >= embed->dims[1] || taps.size() != 5 || file.layers < 50 ||
           metaWhole(draft, "dflash.block_size", 0) != 16 || metaWhole(draft, "dflash.attention.sliding_window", 0) != 2048 ||
           draft.meta["tokenizer.ggml.tokens"].texts != file.meta["tokenizer.ggml.tokens"].texts) {
            problem = "Incompatible Muse DFlash 2 model";
            return false;
        }
        std::ifstream in(draftPath, std::ios::binary);
        auto read = [&](std::string key, int cols, int out, int kind) {
            auto t = findTensor(draft, key);
            if(!t || t->dims[0] != cols || t->elements != uint64_t(cols) * out || (int)t->type != kind ||
               (kind != 0 && (t->dims[1] != out || t->dims[2] != 1 || t->dims[3] != 1))) {
                problem = "Unsupported Muse draft weight " + key;
                return false;
            }
            std::vector<uint8_t> data(t->bytes);
            if(!in.seekg(t->offset).read((char*)data.data(), data.size())) {
                problem = "Cannot read Muse draft weight " + key;
                return false;
            }
            if(kind == 30 && key.find("_conv_proj") != std::string::npos && layTwin("draft." + key, (const uint16_t*)data.data(), cols, out)) {
                museMatrix["draft." + key] = 0;
                return true;
            }
            if(kind == 12 && layBricks("draft." + key, data.data(), data.size(), cols, out)) {
                museMatrix["draft." + key] = 0;
                return true;
            }
            auto ptr = grab(t->bytes);
            if(!ptr || cudaLink().copyUp(ptr, data.data(), data.size())) {
                problem = "Cannot upload Muse draft weight " + key;
                return false;
            }
            museMatrix["draft." + key] = ptr;
            return true;
        };
        if(!read("fc.weight", 5 * width, width, 12) || !read("enc.output_norm.weight", width, 1, 0) ||
           !read("output_norm.weight", width, 1, 0) || !read("selector_hidden.weight", width, 256, 30) ||
           !read("selector_predecessor.weight", 256, (int)embed->dims[1], 30) ||
           !read("selector_successor.weight", 256, (int)embed->dims[1], 30))
            return false;
        for(int i = 0; i < 5; i++) {
            if(taps[i] < 1 || taps[i] > file.layers || (i && taps[i] <= taps[i - 1])) {
                problem = "Invalid Muse draft layer index";
                return false;
            }
            museTapIndex[taps[i] - 1] = i;
            std::string b = "blk." + std::to_string(i) + ".";
            for(auto side : {"attn", "ffn"}) {
                if(!read(b + side + "_conv_base", width, 4, 0) || !read(b + side + "_conv_proj.weight", width, 1664, 30) ||
                   !read(b + side + "_norm.weight", width, 1, 0))
                    return false;
            }
            if(!read(b + "attn_q_norm.weight", 128, 1, 0) || !read(b + "attn_k_norm.weight", 128, 1, 0) ||
               !read(b + "attn_q.weight", width, 4096, 12) || !read(b + "attn_k.weight", width, 1024, 12) ||
               !read(b + "attn_v.weight", width, 1024, 12) || !read(b + "attn_output.weight", 4096, width, 12) ||
               !read(b + "ffn_gate.weight", width, 19968, 12) || !read(b + "ffn_up.weight", width, 19968, 12) ||
               !read(b + "ffn_down.weight", 19968, width, 12))
                return false;
            auto ptr = grab(8ULL * 1024 * museDraftSpan);
            if(!ptr) return false;
            museDraftCache.push_back(ptr);
        }
        museTaps = grab(4ULL * width * 5 * chunk);
        museDelta = grab(4ULL * 1664 * 16);
        museChoices = grab(4096);
        museTree = grab(4096);
        museLatticePtr = grab(4ULL * 15 * 256);
        if(!museTaps || !museDelta || !museChoices || !museTree || !museLatticePtr) return false;
        // la tabla es para este tamano, con otro modelo se lee la salida entera
        auto tensorOut = findTensor(file, "output.weight");
        if(width == 6656 && embed->dims[1] == 202048 && museMatrix.count("output.weight.bricks") && (!museSlabs || tensorOut->type == 14) && !std::getenv("SNEO_FULL_OUTPUT")) {
            const int columns = (int)std::size(draftLeanTable) / 7, words = (int)embed->dims[1];
            std::vector<float> lines(columns * 7), sums(words * 8);
            std::vector<uint16_t> brief(words * 8);
            for(int d = 0; d < 7; d++) {
                double size = 0;
                for(int c = 0; c < columns; c++) size += double(draftLeanTable[c * 7 + d]) * draftLeanTable[c * 7 + d];
                for(int c = 0; c < columns; c++) lines[d * columns + c] = float(draftLeanTable[c * 7 + d] / (d ? std::sqrt(size) : 1e4));
            }
            museLeanColumns = grab(4 * lines.size());
            museAimPtr = grab(4 * 16 * 8);
            museBids = grab(8 * 15 * 48 * 48);
            uint64_t table = grab(2 * brief.size());
            // museOutput todavia no se usa, sirve para sacar las sumas
            if(!museLeanColumns || !museAimPtr || !museBids || !table || cudaLink().copyUp(museLeanColumns, lines.data(), 4 * lines.size())) return false;
            go("museLeanRows", words / 32, 7, 256, 1, museMatrix.at("output.weight.bricks"), museLeanColumns, museOutput);
            if(waitStream() || failed || cudaLink().copyDown(sums.data(), museOutput, 4 * sums.size())) return false;
            for(size_t i = 0; i < sums.size(); i++) brief[i] = i % 8 == 7 ? 0 : floatFp16(sums[i]);
            if(cudaLink().copyUp(table, brief.data(), 2 * brief.size())) return false;
            museLean = table;
        }
        relayLimit = 16;
    }
    ready = true;
    return true;
}

inline std::vector<float> GpuModel::forwardMuse(const std::vector<int>& ids, const std::vector<int>& positions, std::vector<int>* proposal) {
    bool greedyVerify = proposal != nullptr && everyRow && museFlash;
    bool proposing = proposal != nullptr && !greedyVerify;
    bool tree = !proposing && !museDepths.empty();
    bool narrow = proposal == nullptr && shortlist > 0 && shortlist <= 64;
    // con mucho contexto la atencion se parte en mas trozos
    bool distant = tokens.size() > 4096;
    if(tree && (museDepths.size() != ids.size() || museMasks.size() != ids.size() || ids.size() > 32)) return {};
    if(proposing && (!museFlash || ids.size() != 16)) return {};
    if(!ready || ids.empty() || ids.size() != positions.size() || !useCuda()) return {};
    if(ids.size() > (size_t)contextLimit || tokens.size() > contextLimit-ids.size()){
        problem = "Muse request exceeds the allocated context";
        return {};
    }
    auto embed = findTensor(file, "token_embd.weight");
    for(size_t i = 0; i < ids.size(); i++) {
        if(ids[i] < 0 || ids[i] >= embed->dims[1] || positions[i] < 0 || positions[i] >= contextLimit || positions[i] != tokens.size() + (tree ? museDepths[i] : i)) {
            problem = "Invalid Muse token or non-contiguous context";
            return {};
        }
    }
    int width = file.hidden, q = museHeads * 128, kv = museGroups * 128;
    int outputs = everyRow ? (int)ids.size() : 1;
    if(outputs > verifyLimit) return {};
    std::vector<float> logits(proposal != nullptr ? 0 : narrow ? 2ULL * shortlist * outputs : embed->dims[1] * outputs);
    failed = false;
    for(size_t at = 0; at < ids.size(); at += chunk) {
        int n = (int)std::min<size_t>(chunk, ids.size() - at);
        bool last = at + n == ids.size();
        std::vector<float> rows(n * width);
        for(int j = 0; j < n; j++) {
            auto data = maps[embed->file].base + embed->offset + ids[at + j] * (embed->bytes / embed->dims[1]);
            dequantRow(embed->type, data, rows.data() + j * width, width);
        }
        if(stopGenerating || cudaLink().copyUp(museInput, rows.data(), 4 * rows.size()) || cudaLink().copyUp(musePos, &positions[at], 4)) {
            problem = "Muse input interrupted";
            reset();
            return {};
        }
        if(tree && (cudaLink().copyUp(museTree, museDepths.data(), 4 * n) || cudaLink().copyUp(museTree + 128, museMasks.data(), 4 * n))) return {};
        auto matrix = [&](std::string name) { return museMatrix.at(name + ".weight"); };
        uint64_t none = 0;
        auto norm = [&](uint64_t src, uint64_t scale, uint64_t dst, bool add = false) {
            go("museRms", n, 1, 256, 1, src, scale, dst, width, add ? 1e-8f : museEps, add ? museInput : none);
        };
        auto pack = [&](uint64_t src, int cols, int count) {
            if(museMatrix.count("blk.0.attn_q.weight.bricks") && (!museFlash || museMatrix.count("draft.fc.weight.bricks"))) return;
            int total = cols * count;
            go("quantizeInput", (total + 255) / 256, 1, 32, 8, src, total, musePacked, museScalePtr, museSumPtr);
        };
        auto tensor = [&](const std::string& name) {
            return name.compare(0, 6, "draft.") == 0 ? findTensor(museAssistant, name.substr(6) + ".weight") : findTensor(file, name + ".weight");
        };
        auto slice = [&](uint64_t src, int cols, int count) { go("museSliceRows", cols / 256, (count + 7) / 8, 32, 8, src, musePacked, cols / 256, count); };
        // multiplica la entrada ya rebanada por varias matrices a la vez; gated: la compuerta y la subida, sale su producto
        // con .rest son las dos capas de una misma matriz, siempre para las 16 filas del borrador
        std::function<void(std::vector<std::pair<std::string, uint64_t>>, int, bool)> build = [&](std::vector<std::pair<std::string, uint64_t>> list, int count, bool gated) {
            // en losas cada tipo de peso tiene su propio programa, las matrices de otro tipo van aparte
            int kind = museSlabs && list[0].first.compare(0, 6, "draft.") ? tensor(list[0].first)->type : 0;
            if(kind) {
                auto other = std::stable_partition(list.begin(), list.end(), [&](const auto& m) { return tensor(m.first)->type == kind; });
                if(other != list.end()) build({other, list.end()}, count, gated);
                list.erase(other, list.end());
            }
            struct { uint64_t bricks[4] = {}, out[4] = {}; int rows[4] = {}, until[4] = {}; uint64_t lean = 0, aim = 0; } wall;
            // hilos que mejor salieron con 1, 2, 3, 4 y 6 rebanadas
            static const int crew[2][6] = {{3, 2, 4, 4, 0, 2}, {3, 3, 1, 2, 0, 2}};
            // para leer textos largos conviene llevar mas rebanadas por bloque
            int slices = count > 32 ? 6 : (count + 7) / 8, blocks = 0, units = int(tensor(list[0].first)->dims[0] / 256);
            auto rest = museMatrix.find(list[0].first + ".weight.rest");
            bool twin = rest != museMatrix.end();
            // los textos van por su propio programa, de 64 en 64 palabras
            bool reading = kind && kind < 14 && count > 32;
            if(kind) slices = reading ? 8 : std::min(slices, kind == 14 || count > 24 ? 2 : 3);
            bool flat = !gated && !twin && (kind || slices < 3) && (kind || list.size() > 1 || units > 32), lean = proposing && museLean && list[0].first == "output";
            for(size_t i = 0; i < list.size(); i++) {
                wall.bricks[i] = museMatrix.at(list[i].first + ".weight.bricks");
                wall.out[i] = list[i].second;
                wall.rows[i] = (int)tensor(list[i].first)->dims[1];
                if(!gated || !i) blocks += wall.rows[i] / (reading && gated ? 16 : gated || twin || flat ? 32 : 64);
                wall.until[i] = blocks;
            }
            if(twin) wall.bricks[1] = rest->second;
            if(lean) wall.lean = museLean, wall.aim = museAimPtr;
            std::string kernel = (gated ? "museGated" : twin ? "museTwin" : lean ? "museLean" : flat ? "museFlat" : "museBuild") + std::to_string(slices);
            if(kind && !lean) kernel = (gated ? "museSlabGated" : "museSlab") + std::to_string(kind) + "x" + std::to_string(slices);
            if(reading) kernel = (gated ? "museReadGated" : "museRead") + std::to_string(kind);
            go(kernel.c_str(), (count + 8 * slices - 1) / (8 * slices), blocks, 32, reading ? 2 : lean && kind ? 4 : twin || lean ? 3 : kind ? (gated ? (slices > 2 ? 2 : 1) : kind == 12 ? (slices > 2 ? 2 : 3) : kind == 13 ? 2 : 4) : crew[gated][slices - 1], wall, musePacked, units, count);
        };
        auto multiply = [&](std::string name, uint64_t src, uint64_t dst, int count, bool skipQuant = false) {
            auto t = tensor(name);
            int cols = t->dims[0], out = t->dims[1], type = t->type;
            struct RestorePhase {
                std::string& tag;
                bool active;
                ~RestorePhase(){ if(active) tag="other"; }
            } restore{phase,profile};
            if(profile){
                auto at=name.rfind('.');
                phase=name.substr(at==std::string::npos?0:at+1)+" "+typeInfo(type).name;
            }
            uint64_t weights = matrix(name), stride = t->bytes / out;
            if(museMatrix.count(name + ".weight.bricks")) {
                if(!skipQuant) slice(src, cols, count);
                build({{name, dst}}, count, false);
                return;
            }
            if(count >= 6 && count <= 16 && !legacy && !amdCards && cudaLink().major >= 8 && !(cols & 31) &&
               (type == 12 || type == 13 || type == 18 || type == 21)) {
                std::string k = "museMma" + std::to_string(type) + "t" + std::to_string((count + 7) / 8);
                go(k.c_str(), (out + 15) / 16, 1, 256, 1, weights, stride, musePacked, museScalePtr, museSumPtr, dst, out, cols, count, tables);
                return;
            }
            if(smallProjection({weights, t->type, out, cols, stride}, {musePacked, museScalePtr, museSumPtr, cols * count}, dst, count)) return;
            if(count > 16 && count <= 128 && out <= 512 && !legacy && !amdCards && cudaLink().major >= 8 && !(cols & 31) &&
               (type == 12 || type == 13 || type == 18 || type == 21)) {
                for(int at = 0; at < count; at += 16) {
                    int step = std::min(16, count - at);
                    std::string k = "museMma" + std::to_string(type) + "t" + std::to_string((step + 7) / 8);
                    uint64_t off = uint64_t(at) * cols;
                    go(k.c_str(), (out + 15) / 16, 1, 256, 1, weights, stride, musePacked + off, museScalePtr + off / 8, museSumPtr + off / 8,
                       dst + 4ULL * at * out, out, cols, step, tables);
                }
                return;
            }
            if(count > 1 && cudaLink().major >= 8 && (type == 12 || type == 13 || type == 18 || type == 21)) {
                int tiles = (count + 127) / 128;
                go("mmaWide", (out + 63) / 64, tiles, 256, 1, type, weights, stride, none, none, none, none, none, musePacked, museScalePtr,
                   museSumPtr, none, none, none, dst, out, cols, count, tiles, none, none, none, tables);
                return;
            }
            if(count == 16 && type == 30 && !(out & 15) && !(cols & 15) && cudaLink().major >= 8) {
                go("museBf16Mma16", out / 16, 1, 256, 1, weights, src, dst, out, cols);
                return;
            }
            if(count > 1 && type == 30 && !(cols & 7) && !(stride & 15)) {
                int split = out <= 512 ? 4 : 1;
                go("museBf16", (out + (8 / split) - 1) / (8 / split), 1, 256, 1, weights, stride, src, dst, out, cols, count, split);
                return;
            }
            for(int j = 0; j < count; j++) {
                uint64_t offset = uint64_t(j) * cols;
                go("quantRowsQ8", (out + 7) / 8, 1, 32, 8, type, weights, stride, src + 4 * offset, musePacked + offset,
                   museScalePtr + offset / 8, museSumPtr + offset / 8, dst + 4ULL * j * out, out, cols, tables);
            }
        };
        auto step = [&] {
            auto z = museWork[0], query = museWork[1], key = museWork[2], value = museWork[3], gate = museWork[4];
            if(proposing) {
                auto normSlice = [&](uint64_t scale) {
                    if(museHalf) go("museSliceNorm", n, 1, 32, width / 256, museInput, scale, musePacked, width / 256, museEps, z);
                    else norm(museInput, scale, z);
                };
                for(int i = 0; i < 5; i++) {
                    std::string b = "draft.blk." + std::to_string(i) + ".";
                    auto prepare = [&](std::string side) {
                        normSlice(matrix(b + side + "_norm"));
                        multiply(b + side + "_conv_proj", z, museDelta, n, museHalf);
                        go("museFilter", (width + 255) / 256, n, 256, 1, z, museMatrix.at(b + side + "_conv_base"), museDelta, gate, width, 0);
                        pack(gate, width, n);
                    };
                    auto finish = [&](std::string side) {
                        go("museFilter", (width + 255) / 256, n, 256, 1, z, museMatrix.at(b + side + "_conv_base"), museDelta, museInput, width,
                           1);
                    };
                    prepare("attn");
                    bool packed = museMatrix.count(b + "attn_q.weight.bricks") != 0;
                    if(packed) {
                        slice(gate, width, n);
                        build({{b + "attn_q", query}, {b + "attn_k", key}, {b + "attn_v", value}}, n, false);
                    } else {
                        multiply(b + "attn_q", gate, query, n);
                        multiply(b + "attn_k", gate, key, n, true);
                        multiply(b + "attn_v", gate, value, n, true);
                    }
                    if(museHalf) {
                        go("museReady", 40, n, 64, 1, query, matrix(b + "attn_q_norm"), key, matrix(b + "attn_k_norm"), value, museDraftCache[i], musePos, none, 32, 8,
                           museDraftSpan, -500000.f, 1e-5f);
                        go("museGlance", 8, 8, 256, 1, query, museDraftCache[i], musePos, z, key, museDraftSpan, 2048);
                        go("museGather", n * 2, 1, 32, 8, z, key, none, musePacked, n, 16);
                        multiply(b + "attn_output", query, z, n, true);
                    } else {
                        go("musePrepare", 32, n, 64, 1, query, matrix(b + "attn_q_norm"), none, none, musePos, 32, 4096, museDraftSpan, -500000.f, 1e-5f);
                        go("musePrepare", 8, n, 64, 1, key, matrix(b + "attn_k_norm"), museDraftCache[i], value, musePos, 8, 1024, museDraftSpan, -500000.f,
                           1e-5f);
                        go("museAttend", 32, n, 32, 8, query, none, museDraftCache[i], musePos, 32, 8, 4096, museDraftSpan, 2048);
                        pack(query, 4096, n);
                        multiply(b + "attn_output", query, z, n);
                    }
                    finish("attn");
                    prepare("ffn");
                    if(packed) {
                        slice(gate, width, n);
                        build({{b + "ffn_gate", query}, {b + "ffn_up", query}}, n, true);
                    } else {
                        multiply(b + "ffn_up", gate, query, n);
                        multiply(b + "ffn_gate", gate, key, n, true);
                        go("museSwiglu", n * 19968 / 256, 1, 256, 1, query, key, n * 19968);
                    }
                    pack(query, 19968, n);
                    multiply(b + "ffn_down", query, z, n);
                    finish("ffn");
                }
                normSlice(matrix("draft.output_norm"));
                pack(z, width, n);
                if(museLean) go("museAim", n, 1, 256, 1, z, museLeanColumns, museAimPtr);
                multiply("output", z, museOutput, n, museHalf);
                multiply("draft.selector_hidden", z, key, n);
                if(museLean) {
                    go("museFinish", 48, 15, 256, 1, museOutput, (int)embed->dims[1], z, museMatrix.at("output.weight.bricks"), museLean, museAimPtr, museBids);
                    go("museWinners", 15, 1, 256, 1, museBids, museChoices + 256, museChoices + 1280);
                } else go("museShortlist", 15, 1, 256, 1, museOutput, (int)embed->dims[1], museChoices + 256, museChoices + 1280, museScale, museCap);
                go("museChoose", 1, 1, 32, 16, museChoices + 256, museChoices + 1280, key, matrix("draft.selector_predecessor"),
                   matrix("draft.selector_successor"), museChoices);
                go("museLinks", 15, 1, 32, 16, museChoices, museChoices + 256, museChoices + 1280, key, matrix("draft.selector_predecessor"),
                   matrix("draft.selector_successor"), museLatticePtr);
                return;
            }
            bool bricks = museMatrix.count("blk.0.attn_q.weight.bricks") != 0;
            uint64_t treeMasks = tree ? museTree + 128 : 0;
            int units = width / 256;
            norm(museInput, none, museInput);
            if(width <= 12288) {
                if(bricks)
                    go("museSliceNorm", n, 1, 32, units, museInput, matrix("blk.0.attn_norm"), musePacked, units, museEps, none);
                else
                    go("museRmsPack", n, 1, 256, 1, museInput, matrix("blk.0.attn_norm"), musePacked, museScalePtr, museSumPtr, width, museEps);
            }
            for(unsigned i = 0; i < file.layers; i++) {
                std::string b = "blk." + std::to_string(i) + ".";
                if(width > 12288) {
                    norm(museInput, matrix(b + "attn_norm"), z);
                    if(!bricks) pack(z, width, n);
                }
                if(bricks) {
                    build({{b + "attn_q", query}, {b + "attn_k", key}, {b + "attn_v", value}, {b + "attn_gate", gate}}, n, false);
                } else {
                    multiply(b + "attn_q", z, query, n, bricks);
                    multiply(b + "attn_k", z, key, n, bricks);
                    multiply(b + "attn_v", z, value, n, bricks);
                    multiply(b + "attn_gate", z, gate, n, bricks);
                }
                int window = museLocal[i] ? museWindow : contextLimit;
                int span = std::min<int64_t>(contextLimit, int64_t(window) + chunk + museBack);
                float theta = museLocal[i] ? museTheta : 0.f;
                if(museHalf) {
                    int eights = (n + 7) / 8, pieces = n > 32 ? 2 : (distant ? 40 : 24) / eights;
                    go("museReady", museHeads + museGroups, n, 64, 1, query, matrix(b + "attn_q_norm"), key, matrix(b + "attn_k_norm"), value, museCache[i], musePos,
                       tree ? museTree : none, museHeads, museGroups, span, theta, museEps);
                    void* args[] = {&query, &museCache[i], &musePos, tree ? &museTree : &none, &treeMasks, &z, &key, &n, &span, &window};
                    start("museLook", pieces, eights, 256, 1, 0, args, 2);
                    go("museGather", n * 2, 1, 32, 8, z, key, gate, musePacked, n, pieces);
                } else if(tree) {
                    go("museTreePrepare", museHeads, n, 64, 1, query, matrix(b + "attn_q_norm"), none, none, musePos, museTree, museHeads, q, span,
                       theta, museEps);
                    go("museTreePrepare", museGroups, n, 64, 1, key, matrix(b + "attn_k_norm"), museCache[i], value, musePos, museTree, museGroups,
                       kv, span, theta, museEps);
                    go("museTreeAttend", museHeads, n, 32, 8, query, gate, museCache[i], musePos, museTree, museTree + 128, museHeads, museGroups, q,
                       span, window);
                } else {
                    go("musePrepare", museHeads, n, 64, 1, query, matrix(b + "attn_q_norm"), none, none, musePos, museHeads, q, span, theta,
                       museEps);
                    go("musePrepare", museGroups, n, 64, 1, key, matrix(b + "attn_k_norm"), museCache[i], value, musePos, museGroups, kv, span,
                       theta, museEps);
                    go("museAttend", museHeads, n, 32, 8, query, gate, museCache[i], musePos, museHeads, museGroups, q, span, window);
                }
                if(!bricks) pack(query, q, n);
                multiply(b + "attn_output", query, z, n, museHalf);
                if(width <= 12288) {
                    if(bricks)
                        go("museSliceAdd", n, 1, 32, units, z, matrix(b + "post_attention_norm"), museInput, matrix(b + "ffn_norm"), musePacked, units, museEps);
                    else
                        goShared(4 * width, "musePostRmsPack", n, 1, 256, 1, z, matrix(b + "post_attention_norm"), museInput, matrix(b + "ffn_norm"),
                                 musePacked, museScalePtr, museSumPtr, width, museEps);
                } else {
                    norm(z, matrix(b + "post_attention_norm"), museInput, true);
                    norm(museInput, matrix(b + "ffn_norm"), z);
                    if(!bricks) pack(z, width, n);
                }
                int ff = findTensor(file, b + "ffn_up.weight")->dims[1];
                if(bricks) {
                    build({{b + "ffn_gate", query}, {b + "ffn_up", query}}, n, true);
                    slice(query, ff, n);
                } else {
                    multiply(b + "ffn_up", z, query, n, bricks);
                    multiply(b + "ffn_gate", z, gate, n, bricks);
                    int groups = n * ff / 32;
                    go("museSwigluPack", (groups + 7) / 8, 1, 32, 8, query, gate, musePacked, museScalePtr, museSumPtr, groups);
                }
                multiply(b + "ffn_down", query, z, n, bricks);
                if(width <= 12288 && i + 1 < file.layers && !(museFlash && museTapIndex.count(i))) {
                    std::string next = "blk." + std::to_string(i + 1) + ".";
                    if(bricks)
                        go("museSliceAdd", n, 1, 32, units, z, matrix(b + "post_ffw_norm"), museInput, matrix(next + "attn_norm"), musePacked, units, museEps);
                    else
                        goShared(4 * width, "musePostRmsPack", n, 1, 256, 1, z, matrix(b + "post_ffw_norm"), museInput, matrix(next + "attn_norm"),
                                 musePacked, museScalePtr, museSumPtr, width, museEps);
                } else {
                    norm(z, matrix(b + "post_ffw_norm"), museInput, true);
                    if(museFlash && museTapIndex.count(i))
                        go("museTap", (width + 255) / 256, n, 256, 1, museInput, museTaps, width, museTapIndex.at(i));
                    if(width <= 12288 && i + 1 < file.layers) {
                        std::string next = "blk." + std::to_string(i + 1) + ".";
                        if(bricks)
                            go("museSliceNorm", n, 1, 32, units, museInput, matrix(next + "attn_norm"), musePacked, units, museEps, none);
                        else
                            go("museRmsPack", n, 1, 256, 1, museInput, matrix(next + "attn_norm"), musePacked, museScalePtr, museSumPtr, width, museEps);
                    }
                }
            }
            if(museFlash) {
                pack(museTaps, width * 5, n);
                multiply("draft.fc", museTaps, z, n);
                norm(z, matrix("draft.enc.output_norm"), gate);
                pack(gate, width, n);
                for(int i = 0; i < 5; i++) {
                    std::string b = "draft.blk." + std::to_string(i) + ".";
                    multiply(b + "attn_k", gate, key, n, bricks && i > 0);
                    multiply(b + "attn_v", gate, value, n, bricks);
                    if(museHalf) go("museReady", 8, n, 64, 1, none, none, key, matrix(b + "attn_k_norm"), value, museDraftCache[i], musePos, tree ? museTree : none, 0, 8,
                                    museDraftSpan, -500000.f, 1e-5f);
                    else if(tree) go("museTreePrepare", 8, n, 64, 1, key, matrix(b + "attn_k_norm"), museDraftCache[i], value, musePos, museTree, 8, 1024, museDraftSpan, -500000.f, 1e-5f);
                    else go("musePrepare", 8, n, 64, 1, key, matrix(b + "attn_k_norm"), museDraftCache[i], value, musePos, 8, 1024, museDraftSpan, -500000.f,
                       1e-5f);
                }
            }
            if(last) {
                go("museRms", outputs, 1, 256, 1, museInput + 4ULL * width * (n - outputs), matrix("output_norm"), z, width, museEps, none);
                pack(z, width, outputs);
                multiply("output", z, museOutput, outputs);
                if(greedyVerify) {
                    go("museArgmax", outputs, 1, 256, 1, museOutput, (int)embed->dims[1], museChoices + 2048);
                } else if(narrow) {
                    go("museTop", outputs, 1, 512, 1, museOutput, (int)embed->dims[1], shortlist, museScale, museCap, museShort);
                } else {
                    int totalLogits = (int)embed->dims[1] * outputs;
                    go("museSoftcap", (totalLogits + 255) / 256, 1, 256, 1, museOutput, totalLogits, museScale, museCap);
                }
            }
        };
        if(proposing && cudaLink().copyUp(museChoices, ids.data(), 4)) return {};
        int graphId = greedyVerify ? 200 : proposing ? 100 : n + (tree ? 1000 : 0) + (last ? 0 : 2000) + (narrow ? 10000 * shortlist : 0) + (everyRow ? 0 : 4000) + (distant ? 8000 : 0);
        bool capture = proposing || greedyVerify || n == 1 || (everyRow && n <= verifyLimit);
        if(!capture || !useGraphs || profile || graphless.count(graphId))
            step();
        else if(!replay(tokenGraphs[graphId], step)) {
            graphless.insert(graphId);
            step();
        }
        int waitErr = waitStream();
        if(waitErr || failed || (last && proposal == nullptr && cudaLink().copyDown(logits.data(), narrow ? museShort : museOutput, 4 * logits.size()))) {
            problem = "Muse CUDA forward failed err=" + std::to_string(waitErr) + " " + launchProblem;
            reset();
            return {};
        }
        if(proposing) {
            proposal->resize(15);
            if(cudaLink().copyDown(proposal->data(), museChoices + 4, 60)) proposal->clear();
            return {};
        }
        tokens.insert(tokens.end(), ids.begin() + at, ids.begin() + at + n);
        if(greedyVerify && last) {
            proposal->resize(outputs);
            if(cudaLink().copyDown(proposal->data(), museChoices + 2048, 4 * outputs)) proposal->clear();
            return {};
        }
    }
    return logits;
}

inline std::vector<int> GpuModel::musePropose(int anchor, int count) {
    if(!museFlash || count <= 0 || tokens.size() + 16 > contextLimit) return {};
    std::vector<int> input(16, museMask), pos(16), out;
    input[0] = anchor;
    for(int i = 0; i < 16; i++)
        pos[i] = (int)tokens.size() + i;
    forwardMuse(input, pos, &out);
    if(out.size() > (size_t)count) out.resize(count);
    return out;
}

// deja en museIds y museScores los 16 candidatos de cada fila y sus puntajes
inline bool GpuModel::museLattice(int anchor) {
    if(musePropose(anchor, 15).empty()) return false;
    museIds.resize(15 * 16);
    museScores.resize(15 * 256);
    return cudaLink().copyDown(museIds.data(), museChoices + 256, 960) == 0 && cudaLink().copyDown(museScores.data(), museLatticePtr, 15360) == 0;
}

inline bool GpuModel::museKeep(const std::vector<int>& path) {
    std::vector<int> ids, list = {(int)path.size()};
    bool moved = false;
    for(size_t i = 0; i < path.size(); i++){
        ids.push_back(tokens[savedTokens[1] + path[i]]);
        list.push_back(path[i]);
        if(path[i] != (int)i) moved = true;
    }
    tokens.resize(savedTokens[1]);
    tokens.insert(tokens.end(), ids.begin(), ids.end());
    if(!moved) return true;
    if(cudaLink().copyUp(museTree + 256, list.data(), 4 * list.size())) return false;
    auto step = [&] {
        for(unsigned i = 0; i < file.layers; i++){
            int span = museLocal[i] ? std::min<int64_t>(contextLimit, int64_t(museWindow) + chunk + museBack) : contextLimit;
            go("museKeepPath", museGroups, 1, 256, 1, museCache[i], musePos, museTree + 256, museHalf ? museGroups * 128 : museGroups * 256, span);
        }
        for(uint64_t cache : museDraftCache) go("museKeepPath", 8, 1, 256, 1, cache, musePos, museTree + 256, museHalf ? 1024 : 2048, museDraftSpan);
    };
    if(!replay(tokenGraphs[300], step)) step();
    return waitStream() == 0 && !failed;
}

inline std::vector<int> museVerifyGreedy(GpuModel& g, const std::vector<int>& ids) {
    std::vector<int> pos(ids.size()), out;
    std::iota(pos.begin(), pos.end(), (int)g.tokens.size());
    bool old = g.everyRow;
    g.everyRow = true;
    g.forwardMuse(ids, pos, &out);
    g.everyRow = old;
    return out;
}
