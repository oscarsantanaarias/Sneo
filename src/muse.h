#pragma once
const char* museSource = R"(
__device__ float museSum(float x){
    for(int k=16;k;k>>=1) x+=__shfl_xor_sync(0xffffffff,x,k);
    return x;
}
struct MuseP4Act {
    int4 q[3][2][32];
    float4 s[4];
};
__device__ __forceinline__ int4 museLoadCg(const int4* p){
    int4 v;
    asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
    return v;
}
template<bool SGN>
__device__ __forceinline__ void museMma64(int* c,const int4& a,int b0,int b1){
#if __CUDA_ARCH__ >= 800
    if(SGN){
        asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            :"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
    } else {
        asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            :"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
    }
#endif
}
__device__ __forceinline__ void museP4PackLane(const float (&v)[8],MuseP4Act* act,int u,int col,int nu,int ncg,int lane){
    int j=lane>>3,w=(lane>>2)&1,t=lane&3;
    float peak=0.f;
    #pragma unroll
    for(int i=0;i<8;i++) peak=fmaxf(peak,fabsf(v[i]));
    for(int o=16;o>0;o>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,o));
    float s=peak/2047.f,inv=peak>0.f?2047.f/peak:0.f;
    int q[8],total=0;
    #pragma unroll
    for(int i=0;i<8;i++){q[i]=(int)rintf(v[i]*inv);total+=q[i];}
    for(int o=16;o>0;o>>=1) total+=__shfl_xor_sync(0xffffffff,total,o);
    int cg=col>>3,slot=col&7;
    MuseP4Act& dst=act[((u64)(cg/ncg)*nu+u)*ncg+cg%ncg];
    #pragma unroll
    for(int p=0;p<3;p++){
        u32 packedWord=0;
        #pragma unroll
        for(int i=0;i<8;i++) packedWord|=((u32)(q[i]>>(4*p))&15u)<<(4*i);
        ((u32*)&dst.q[p][j>>1][slot*4+t])[2*(j&1)+w]=packedWord;
    }
    if(!lane){
        float* sp=(float*)&dst.s[slot>>1]+(slot&1);
        sp[0]=s;
        sp[2]=s*(float)total;
    }
}
extern "C" __global__ void __launch_bounds__(256) museP4RmsQuant(const float* in,const float* scale,MuseP4Act* act,int width,int nu,int ncg,int ncol,float eps){
    extern __shared__ float cached[];
    __shared__ float sumsBlock[8];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,col=blockIdx.x;
    float vSum=0.f;
    if(col<ncol){
        const float* x=in+(u64)col*width;
        for(int j=tid;j<width;j+=256){
            float y=x[j];
            cached[j]=y;
            vSum+=y*y;
        }
    }
    vSum=museSum(vSum);
    if(!lane) sumsBlock[warp]=vSum;
    __syncthreads();
    float r=rsqrtf(museSum(lane<8?sumsBlock[lane]:0.f)/width+eps);
    int jL=lane>>3,wL=(lane>>2)&1,tL=lane&3;
    int off=(jL<<6)+(wL<<5)+(tL<<3);
    for(int u=warp;u<nu;u+=8){
        float v[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        if(col<ncol){
            int base=(u<<8)+off;
            #pragma unroll
            for(int i=0;i<8;i++) v[i]=cached[base+i]*r*scale[base+i];
        }
        museP4PackLane(v,act,u,col,nu,ncg,lane);
    }
}
extern "C" __global__ void __launch_bounds__(256) museP4PostRmsQuant(const float* in,const float* postScale,float* residual,const float* nextScale,MuseP4Act* act,int width,int nu,int ncg,int ncol,float eps){
    extern __shared__ float cached[];
    __shared__ float sumsBlock[8];
    __shared__ float sumsBlock2[8];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,col=blockIdx.x;
    float vSum=0.f;
    if(col<ncol){
        const float* x=in+(u64)col*width;
        for(int j=tid;j<width;j+=256) vSum+=x[j]*x[j];
    }
    vSum=museSum(vSum);
    if(!lane) sumsBlock[warp]=vSum;
    __syncthreads();
    float r1=rsqrtf(museSum(lane<8?sumsBlock[lane]:0.f)/width+1e-8f);
    float v2=0.f;
    if(col<ncol){
        const float* x=in+(u64)col*width;
        float* res=residual+(u64)col*width;
        for(int j=tid;j<width;j+=256){
            float y=res[j]+x[j]*r1*postScale[j];
            res[j]=y;
            cached[j]=y;
            v2+=y*y;
        }
    }
    v2=museSum(v2);
    if(!lane) sumsBlock2[warp]=v2;
    __syncthreads();
    float r2=rsqrtf(museSum(lane<8?sumsBlock2[lane]:0.f)/width+eps);
    int jL=lane>>3,wL=(lane>>2)&1,tL=lane&3;
    int off=(jL<<6)+(wL<<5)+(tL<<3);
    for(int u=warp;u<nu;u+=8){
        float v[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        if(col<ncol){
            int base=(u<<8)+off;
            #pragma unroll
            for(int i=0;i<8;i++) v[i]=cached[base+i]*r2*nextScale[base+i];
        }
        museP4PackLane(v,act,u,col,nu,ncg,lane);
    }
}
extern "C" __global__ void __launch_bounds__(256) museP4SwigluQuant(const float* up,const float* gate,int stride,MuseP4Act* act,int nu,int ncg,int ncol){
    int u=blockIdx.x,col=blockIdx.y*8+threadIdx.y,lane=threadIdx.x;
    int jL=lane>>3,wL=(lane>>2)&1,tL=lane&3;
    int off=(jL<<6)+(wL<<5)+(tL<<3);
    float v[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    if(col<ncol){
        u64 base=(u64)col*stride+(u<<8)+off;
        float4 ua=__ldg((const float4*)(up+base));
        float4 ub=__ldg((const float4*)(up+base+4));
        float4 ga=__ldg((const float4*)(gate+base));
        float4 gb=__ldg((const float4*)(gate+base+4));
        v[0]=ua.x*(ga.x/(1.f+expf(-ga.x)));
        v[1]=ua.y*(ga.y/(1.f+expf(-ga.y)));
        v[2]=ua.z*(ga.z/(1.f+expf(-ga.z)));
        v[3]=ua.w*(ga.w/(1.f+expf(-ga.w)));
        v[4]=ub.x*(gb.x/(1.f+expf(-gb.x)));
        v[5]=ub.y*(gb.y/(1.f+expf(-gb.y)));
        v[6]=ub.z*(gb.z/(1.f+expf(-gb.z)));
        v[7]=ub.w*(gb.w/(1.f+expf(-gb.w)));
    }
    museP4PackLane(v,act,u,col,nu,ncg,lane);
}
extern "C" __global__ void __launch_bounds__(256) museP4Quant(const float* x,int stride,MuseP4Act* act,int nu,int ncg,int ncol){
    int u=blockIdx.x,col=blockIdx.y*8+threadIdx.y,lane=threadIdx.x;
    int j=lane>>3,w=(lane>>2)&1,t=lane&3;
    int off=(j<<6)+(w<<5)+(t<<3);
    float v[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    if(col<ncol){
        const float* p=x+(u64)col*stride+(u<<8)+off;
        float4 a=__ldg((const float4*)p);
        float4 b=__ldg((const float4*)(p+4));
        v[0]=a.x;v[1]=a.y;v[2]=a.z;v[3]=a.w;
        v[4]=b.x;v[5]=b.y;v[6]=b.z;v[7]=b.w;
    }
    float peak=0.f;
    #pragma unroll
    for(int i=0;i<8;i++) peak=fmaxf(peak,fabsf(v[i]));
    for(int o=16;o>0;o>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,o));
    float s=peak/2047.f,inv=peak>0.f?2047.f/peak:0.f;
    int q[8],total=0;
    #pragma unroll
    for(int i=0;i<8;i++){q[i]=(int)rintf(v[i]*inv);total+=q[i];}
    for(int o=16;o>0;o>>=1) total+=__shfl_xor_sync(0xffffffff,total,o);
    int cg=col>>3,slot=col&7;
    MuseP4Act& dst=act[((u64)(cg/ncg)*nu+u)*ncg+cg%ncg];
    #pragma unroll
    for(int p=0;p<3;p++){
        u32 packedWord=0;
        #pragma unroll
        for(int i=0;i<8;i++) packedWord|=((u32)(q[i]>>(4*p))&15u)<<(4*i);
        ((u32*)&dst.q[p][j>>1][slot*4+t])[2*(j&1)+w]=packedWord;
    }
    if(!lane){
        float* sp=(float*)&dst.s[slot>>1]+(slot&1);
        sp[0]=s;
        sp[2]=s*(float)total;
    }
}
template<int NCG,int NW,int NV>
__device__ __forceinline__ void museP4MulCore(const u8* qs,const u32* dm,const MuseP4Act* act,float* out,int rows,int nu,int ncol){
    __shared__ float shared[NV][NW][NCG][128];
    int lane=threadIdx.x,g=lane>>2,t=lane&3,iw=threadIdx.y%NW,iv=threadIdx.y/NW;
    int tile=blockIdx.y*NV+iv;
    int tiles=(rows+15)>>4;
    if(tile>=tiles) return;
    int cgBase=blockIdx.x*NCG;
    const MuseP4Act* actSet=act+(u64)blockIdx.x*nu*NCG;
    const int4* xq=(const int4*)qs+(u64)tile*nu*128+lane;
    const u32* xd=dm+(u64)tile*nu*16+g;
    float sum[NCG][4];
    #pragma unroll
    for(int c=0;c<NCG;c++){sum[c][0]=0.f;sum[c][1]=0.f;sum[c][2]=0.f;sum[c][3]=0.f;}
    for(int u=iw;u<nu;u+=NW){
        int4 a0=museLoadCg(xq+(u64)u*128);
        int4 a1=museLoadCg(xq+(u64)u*128+32);
        int4 a2=museLoadCg(xq+(u64)u*128+64);
        int4 a3=museLoadCg(xq+(u64)u*128+96);
        u32 p0=__ldg(xd+(u64)u*16);
        u32 p1=__ldg(xd+(u64)u*16+8);
        float2 dm0=make_float2(half((u16)(p0&0xFFFFu)),half((u16)(p0>>16)));
        float2 dm1=make_float2(half((u16)(p1&0xFFFFu)),half((u16)(p1>>16)));
        #pragma unroll
        for(int c=0;c<NCG;c++){
            const MuseP4Act& y=actSet[(u64)u*NCG+c];
            int q[4]={0,0,0,0};
            #pragma unroll
            for(int p=2;p>=0;p--){
                q[0]<<=4;q[1]<<=4;q[2]<<=4;q[3]<<=4;
                int4 b0=y.q[p][0][lane];
                int4 b1=y.q[p][1][lane];
                if(p==2){
                    museMma64<true>(q,a0,b0.x,b0.y);
                    museMma64<true>(q,a1,b0.z,b0.w);
                    museMma64<true>(q,a2,b1.x,b1.y);
                    museMma64<true>(q,a3,b1.z,b1.w);
                } else {
                    museMma64<false>(q,a0,b0.x,b0.y);
                    museMma64<false>(q,a1,b0.z,b0.w);
                    museMma64<false>(q,a2,b1.x,b1.y);
                    museMma64<false>(q,a3,b1.z,b1.w);
                }
            }
            float4 s=y.s[t];
            sum[c][0]+=dm0.x*s.x*(float)q[0]+dm0.y*s.z;
            sum[c][1]+=dm0.x*s.y*(float)q[1]+dm0.y*s.w;
            sum[c][2]+=dm1.x*s.x*(float)q[2]+dm1.y*s.z;
            sum[c][3]+=dm1.x*s.y*(float)q[3]+dm1.y*s.w;
        }
    }
    #pragma unroll
    for(int c=0;c<NCG;c++){
        shared[iv][iw][c][lane*4]=sum[c][0];
        shared[iv][iw][c][lane*4+1]=sum[c][1];
        shared[iv][iw][c][lane*4+2]=sum[c][2];
        shared[iv][iw][c][lane*4+3]=sum[c][3];
    }
    __syncthreads();
    if(iw) return;
    int r0=tile*16+g,r1=r0+8;
    bool h0=r0<rows,h1=r1<rows;
    #pragma unroll
    for(int c=0;c<NCG;c++){
        float tot[4]={0.f,0.f,0.f,0.f};
        #pragma unroll
        for(int w=0;w<NW;w++){
            tot[0]+=shared[iv][w][c][lane*4];
            tot[1]+=shared[iv][w][c][lane*4+1];
            tot[2]+=shared[iv][w][c][lane*4+2];
            tot[3]+=shared[iv][w][c][lane*4+3];
        }
        int col0=(cgBase+c)*8+t*2,col1=col0+1;
        if(h0&&col0<ncol) out[(u64)col0*rows+r0]=tot[0];
        if(h0&&col1<ncol) out[(u64)col1*rows+r0]=tot[1];
        if(h1&&col0<ncol) out[(u64)col0*rows+r1]=tot[2];
        if(h1&&col1<ncol) out[(u64)col1*rows+r1]=tot[3];
    }
}
extern "C" __global__ void __launch_bounds__(256) museP4Mul1(const u8* qs,const u32* dm,const MuseP4Act* act,float* out,int rows,int nu,int ncol){
    museP4MulCore<1,4,2>(qs,dm,act,out,rows,nu,ncol);
}
extern "C" __global__ void __launch_bounds__(256) museP4Mul2(const u8* qs,const u32* dm,const MuseP4Act* act,float* out,int rows,int nu,int ncol){
    museP4MulCore<2,4,2>(qs,dm,act,out,rows,nu,ncol);
}
extern "C" __global__ void __launch_bounds__(256) museP4Mul2s(const u8* qs,const u32* dm,const MuseP4Act* act,float* out,int rows,int nu,int ncol){
    museP4MulCore<2,8,1>(qs,dm,act,out,rows,nu,ncol);
}
template<int NCG,int NW,int NV>
__device__ __forceinline__ void museP4QkvgCore(
    const u8* qQ,const u32* dQ,float* oQ,int rQ,
    const u8* qK,const u32* dK,float* oK,int rK,
    const u8* qV,const u32* dV,float* oV,int rV,
    const u8* qG,const u32* dG,float* oG,int rG,
    const MuseP4Act* act,int nu,int ncol){
    int bQ=((rQ+15)>>4)/NV;
    int bK=((rK+15)>>4)/NV;
    int bV=((rV+15)>>4)/NV;
    int by=blockIdx.y;
    const u8* qs;
    const u32* dm;
    float* out;
    int rows,localBy;
    if(by<bQ){qs=qQ;dm=dQ;out=oQ;rows=rQ;localBy=by;}
    else if(by<bQ+bK){qs=qK;dm=dK;out=oK;rows=rK;localBy=by-bQ;}
    else if(by<bQ+bK+bV){qs=qV;dm=dV;out=oV;rows=rV;localBy=by-bQ-bK;}
    else{qs=qG;dm=dG;out=oG;rows=rG;localBy=by-bQ-bK-bV;}
    __shared__ float shared[NV][NW][NCG][128];
    int lane=threadIdx.x,g=lane>>2,t=lane&3,iw=threadIdx.y%NW,iv=threadIdx.y/NW;
    int tile=localBy*NV+iv;
    int tiles=(rows+15)>>4;
    if(tile>=tiles) return;
    int cgBase=blockIdx.x*NCG;
    const MuseP4Act* actSet=act+(u64)blockIdx.x*nu*NCG;
    const int4* xq=(const int4*)qs+(u64)tile*nu*128+lane;
    const u32* xd=dm+(u64)tile*nu*16+g;
    float sum[NCG][4];
    #pragma unroll
    for(int c=0;c<NCG;c++){sum[c][0]=0.f;sum[c][1]=0.f;sum[c][2]=0.f;sum[c][3]=0.f;}
    for(int u=iw;u<nu;u+=NW){
        int4 a0=museLoadCg(xq+(u64)u*128);
        int4 a1=museLoadCg(xq+(u64)u*128+32);
        int4 a2=museLoadCg(xq+(u64)u*128+64);
        int4 a3=museLoadCg(xq+(u64)u*128+96);
        u32 p0=__ldg(xd+(u64)u*16);
        u32 p1=__ldg(xd+(u64)u*16+8);
        float2 dm0=make_float2(half((u16)(p0&0xFFFFu)),half((u16)(p0>>16)));
        float2 dm1=make_float2(half((u16)(p1&0xFFFFu)),half((u16)(p1>>16)));
        #pragma unroll
        for(int c=0;c<NCG;c++){
            const MuseP4Act& y=actSet[(u64)u*NCG+c];
            int q[4]={0,0,0,0};
            #pragma unroll
            for(int p=2;p>=0;p--){
                q[0]<<=4;q[1]<<=4;q[2]<<=4;q[3]<<=4;
                int4 b0=y.q[p][0][lane];
                int4 b1=y.q[p][1][lane];
                if(p==2){
                    museMma64<true>(q,a0,b0.x,b0.y);
                    museMma64<true>(q,a1,b0.z,b0.w);
                    museMma64<true>(q,a2,b1.x,b1.y);
                    museMma64<true>(q,a3,b1.z,b1.w);
                } else {
                    museMma64<false>(q,a0,b0.x,b0.y);
                    museMma64<false>(q,a1,b0.z,b0.w);
                    museMma64<false>(q,a2,b1.x,b1.y);
                    museMma64<false>(q,a3,b1.z,b1.w);
                }
            }
            float4 s=y.s[t];
            sum[c][0]+=dm0.x*s.x*(float)q[0]+dm0.y*s.z;
            sum[c][1]+=dm0.x*s.y*(float)q[1]+dm0.y*s.w;
            sum[c][2]+=dm1.x*s.x*(float)q[2]+dm1.y*s.z;
            sum[c][3]+=dm1.x*s.y*(float)q[3]+dm1.y*s.w;
        }
    }
    #pragma unroll
    for(int c=0;c<NCG;c++){
        shared[iv][iw][c][lane*4]=sum[c][0];
        shared[iv][iw][c][lane*4+1]=sum[c][1];
        shared[iv][iw][c][lane*4+2]=sum[c][2];
        shared[iv][iw][c][lane*4+3]=sum[c][3];
    }
    __syncthreads();
    if(iw) return;
    int r0=tile*16+g,r1=r0+8;
    bool h0=r0<rows,h1=r1<rows;
    #pragma unroll
    for(int c=0;c<NCG;c++){
        float tot[4]={0.f,0.f,0.f,0.f};
        #pragma unroll
        for(int w=0;w<NW;w++){
            tot[0]+=shared[iv][w][c][lane*4];
            tot[1]+=shared[iv][w][c][lane*4+1];
            tot[2]+=shared[iv][w][c][lane*4+2];
            tot[3]+=shared[iv][w][c][lane*4+3];
        }
        int col0=(cgBase+c)*8+t*2,col1=col0+1;
        if(h0&&col0<ncol) out[(u64)col0*rows+r0]=tot[0];
        if(h0&&col1<ncol) out[(u64)col1*rows+r0]=tot[1];
        if(h1&&col0<ncol) out[(u64)col0*rows+r1]=tot[2];
        if(h1&&col1<ncol) out[(u64)col1*rows+r1]=tot[3];
    }
}
extern "C" __global__ void __launch_bounds__(256) museP4Qkvg1(
    const u8* qQ,const u32* dQ,float* oQ,int rQ,
    const u8* qK,const u32* dK,float* oK,int rK,
    const u8* qV,const u32* dV,float* oV,int rV,
    const u8* qG,const u32* dG,float* oG,int rG,
    const MuseP4Act* act,int nu,int ncol){
    museP4QkvgCore<1,4,2>(qQ,dQ,oQ,rQ,qK,dK,oK,rK,qV,dV,oV,rV,qG,dG,oG,rG,act,nu,ncol);
}
extern "C" __global__ void __launch_bounds__(256) museP4Qkvg2(
    const u8* qQ,const u32* dQ,float* oQ,int rQ,
    const u8* qK,const u32* dK,float* oK,int rK,
    const u8* qV,const u32* dV,float* oV,int rV,
    const u8* qG,const u32* dG,float* oG,int rG,
    const MuseP4Act* act,int nu,int ncol){
    museP4QkvgCore<2,4,2>(qQ,dQ,oQ,rQ,qK,dK,oK,rK,qV,dV,oV,rV,qG,dG,oG,rG,act,nu,ncol);
}
template<int NCG,int NW>
__device__ __forceinline__ void museP4UpGateCore(
    const u8* qU,const u32* dU,
    const u8* qG,const u32* dG,
    const MuseP4Act* act,float* out,int rows,int nu,int ncol){
    __shared__ float shared[2][NW][NCG][128];
    int lane=threadIdx.x,g=lane>>2,t=lane&3,iw=threadIdx.y%NW,iv=threadIdx.y/NW;
    int tile=blockIdx.y;
    int tiles=(rows+15)>>4;
    if(tile>=tiles) return;
    int cgBase=blockIdx.x*NCG;
    const MuseP4Act* actSet=act+(u64)blockIdx.x*nu*NCG;
    const u8* qs=iv?qG:qU;
    const u32* dm=iv?dG:dU;
    const int4* xq=(const int4*)qs+(u64)tile*nu*128+lane;
    const u32* xd=dm+(u64)tile*nu*16+g;
    float sum[NCG][4];
    #pragma unroll
    for(int c=0;c<NCG;c++){sum[c][0]=0.f;sum[c][1]=0.f;sum[c][2]=0.f;sum[c][3]=0.f;}
    for(int u=iw;u<nu;u+=NW){
        int4 a0=museLoadCg(xq+(u64)u*128);
        int4 a1=museLoadCg(xq+(u64)u*128+32);
        int4 a2=museLoadCg(xq+(u64)u*128+64);
        int4 a3=museLoadCg(xq+(u64)u*128+96);
        u32 p0=__ldg(xd+(u64)u*16);
        u32 p1=__ldg(xd+(u64)u*16+8);
        float2 dm0=make_float2(half((u16)(p0&0xFFFFu)),half((u16)(p0>>16)));
        float2 dm1=make_float2(half((u16)(p1&0xFFFFu)),half((u16)(p1>>16)));
        #pragma unroll
        for(int c=0;c<NCG;c++){
            const MuseP4Act& y=actSet[(u64)u*NCG+c];
            int q[4]={0,0,0,0};
            #pragma unroll
            for(int p=2;p>=0;p--){
                q[0]<<=4;q[1]<<=4;q[2]<<=4;q[3]<<=4;
                int4 b0=y.q[p][0][lane];
                int4 b1=y.q[p][1][lane];
                if(p==2){
                    museMma64<true>(q,a0,b0.x,b0.y);
                    museMma64<true>(q,a1,b0.z,b0.w);
                    museMma64<true>(q,a2,b1.x,b1.y);
                    museMma64<true>(q,a3,b1.z,b1.w);
                } else {
                    museMma64<false>(q,a0,b0.x,b0.y);
                    museMma64<false>(q,a1,b0.z,b0.w);
                    museMma64<false>(q,a2,b1.x,b1.y);
                    museMma64<false>(q,a3,b1.z,b1.w);
                }
            }
            float4 s=y.s[t];
            sum[c][0]+=dm0.x*s.x*(float)q[0]+dm0.y*s.z;
            sum[c][1]+=dm0.x*s.y*(float)q[1]+dm0.y*s.w;
            sum[c][2]+=dm1.x*s.x*(float)q[2]+dm1.y*s.z;
            sum[c][3]+=dm1.x*s.y*(float)q[3]+dm1.y*s.w;
        }
    }
    #pragma unroll
    for(int c=0;c<NCG;c++){
        shared[iv][iw][c][lane*4]=sum[c][0];
        shared[iv][iw][c][lane*4+1]=sum[c][1];
        shared[iv][iw][c][lane*4+2]=sum[c][2];
        shared[iv][iw][c][lane*4+3]=sum[c][3];
    }
    __syncthreads();
    if(iv||iw) return;
    int r0=tile*16+g,r1=r0+8;
    bool h0=r0<rows,h1=r1<rows;
    #pragma unroll
    for(int c=0;c<NCG;c++){
        float u0=0.f,u1=0.f,u2=0.f,u3=0.f;
        float g0=0.f,g1=0.f,g2=0.f,g3=0.f;
        #pragma unroll
        for(int w=0;w<NW;w++){
            u0+=shared[0][w][c][lane*4];
            u1+=shared[0][w][c][lane*4+1];
            u2+=shared[0][w][c][lane*4+2];
            u3+=shared[0][w][c][lane*4+3];
            g0+=shared[1][w][c][lane*4];
            g1+=shared[1][w][c][lane*4+1];
            g2+=shared[1][w][c][lane*4+2];
            g3+=shared[1][w][c][lane*4+3];
        }
        int col0=(cgBase+c)*8+t*2,col1=col0+1;
        if(h0&&col0<ncol) out[(u64)col0*rows+r0]=u0*(g0/(1.f+expf(-g0)));
        if(h0&&col1<ncol) out[(u64)col1*rows+r0]=u1*(g1/(1.f+expf(-g1)));
        if(h1&&col0<ncol) out[(u64)col0*rows+r1]=u2*(g2/(1.f+expf(-g2)));
        if(h1&&col1<ncol) out[(u64)col1*rows+r1]=u3*(g3/(1.f+expf(-g3)));
    }
}
extern "C" __global__ void __launch_bounds__(256) museP4UpGate1(const u8* qU,const u32* dU,const u8* qG,const u32* dG,const MuseP4Act* act,float* out,int rows,int nu,int ncol){
    museP4UpGateCore<1,4>(qU,dU,qG,dG,act,out,rows,nu,ncol);
}
extern "C" __global__ void __launch_bounds__(256) museP4UpGate2(const u8* qU,const u32* dU,const u8* qG,const u32* dG,const MuseP4Act* act,float* out,int rows,int nu,int ncol){
    museP4UpGateCore<2,4>(qU,dU,qG,dG,act,out,rows,nu,ncol);
}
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
            scores[r*16+k]=cap*tanhf(scale*bv/cap);
        }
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
    if(!useCuda() || !buildModule(source, module)) {
        problem = "Muse CUDA initialization failed " + module.log;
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
    auto uploadU4 = [&](const std::string& name, const uint8_t* data, uint64_t bytes, int cols, int out) -> bool {
        if(cols <= 0 || out <= 0 || (cols & 255) || (out & 15)) return false;
        int nu = cols >> 8, tiles = out >> 4;
        uint64_t blocks = uint64_t(out) * nu;
        if(bytes != blocks * 144) return false;
        for(uint64_t i = 0; i < blocks; i++) {
            const uint8_t* s = data + i * 144 + 4;
            int sc0 = s[0] & 63, m0 = s[4] & 63;
            for(int j = 1; j < 8; j++) {
                int sc = j < 4 ? (s[j] & 63) : ((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4));
                int m = j < 4 ? (s[j + 4] & 63) : ((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
                if(sc != sc0 || m != m0) return false;
            }
        }
        std::vector<uint8_t> qs(uint64_t(tiles) * nu * 2048);
        std::vector<uint32_t> dm(uint64_t(tiles) * nu * 16);
        for(int tile = 0; tile < tiles; tile++) {
            for(int u = 0; u < nu; u++) {
                uint8_t* tileOut = qs.data() + (uint64_t(tile) * nu + u) * 2048;
                uint32_t* dmOut = dm.data() + (uint64_t(tile) * nu + u) * 16;
                uint8_t qRow[16][256];
                for(int r = 0; r < 16; r++) {
                    const uint8_t* b = data + (uint64_t(tile * 16 + r) * nu + u) * 144;
                    uint16_t dh, dmh;
                    memcpy(&dh, b, 2);
                    memcpy(&dmh, b + 2, 2);
                    int sc0 = b[4] & 63, m0 = b[8] & 63;
                    float scale = fp16Float(dh) * (float)sc0;
                    float bias = fp16Float(dmh) * (float)m0;
                    uint16_t s16 = floatFp16(scale);
                    uint16_t m16 = floatFp16(8.f * scale - bias);
                    dmOut[r] = (uint32_t)s16 | ((uint32_t)m16 << 16);
                    const uint8_t* bp = b + 16;
                    for(int p = 0; p < 4; p++) {
                        for(int i = 0; i < 32; i++) {
                            uint8_t v = bp[32 * p + i];
                            qRow[r][64 * p + i] = ((v & 15) - 8) & 15;
                            qRow[r][64 * p + 32 + i] = ((v >> 4) - 8) & 15;
                        }
                    }
                }
                for(int j = 0; j < 4; j++) {
                    for(int lane = 0; lane < 32; lane++) {
                        int g = lane >> 2, t = lane & 3;
                        uint32_t* dstWord = (uint32_t*)(tileOut + (j * 32 + lane) * 16);
                        uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                        int c0 = 64 * j + 8 * t;
                        int c1 = c0 + 32;
                        for(int k = 0; k < 8; k++) {
                            w0 |= uint32_t(qRow[g][c0 + k]) << (4 * k);
                            w1 |= uint32_t(qRow[g + 8][c0 + k]) << (4 * k);
                            w2 |= uint32_t(qRow[g][c1 + k]) << (4 * k);
                            w3 |= uint32_t(qRow[g + 8][c1 + k]) << (4 * k);
                        }
                        dstWord[0] = w0;
                        dstWord[1] = w1;
                        dstWord[2] = w2;
                        dstWord[3] = w3;
                    }
                }
            }
        }
        uint64_t qPtr = grab(qs.size());
        uint64_t sPtr = grab(dm.size() * 4);
        if(!qPtr || !sPtr || cudaLink().copyUp(qPtr, qs.data(), qs.size()) || cudaLink().copyUp(sPtr, dm.data(), dm.size() * 4))
            return false;
        museMatrix[name + ".u4"] = qPtr;
        museMatrix[name + ".u4sb"] = sPtr;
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
        } else if(t->type == 12 && uploadU4(t->name, data, t->bytes, (int)t->dims[0], (int)t->dims[1])) {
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
    const int maxIn = std::max({museFlash ? 5 * width : width, ffMax, q});
    const int work = std::max({width, ffMax, q + 2 * kv, museFlash ? 19968 : 0});
    musePos = grab(4);
    museInput = grab(4ULL * width * chunk);
    museOutput = grab(4ULL * embed->dims[1] * verifyLimit);
    for(auto& ptr : museWork)
        ptr = grab(4ULL * work * chunk);
    musePacked = grab(2ULL * maxIn * chunk);
    museScalePtr = musePacked + maxIn * chunk;
    museSumPtr = museScalePtr + maxIn * chunk / 8;
    if(!musePos || !museInput || !museOutput || !musePacked || !museWork[0] || !museWork[1] || !museWork[2] || !museWork[3] || !museWork[4])
        return false;
    for(unsigned i = 0; i < file.layers; i++) {
        int span = museLocal[i] ? std::min<int64_t>(contextLimit, int64_t(museWindow) + chunk) : contextLimit;
        uint64_t ptr = grab(8ULL * kv * span);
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
            if(kind == 12 && uploadU4("draft." + key, data.data(), data.size(), cols, out)) {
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
            auto ptr = grab(8ULL * 1024 * 2560);
            if(!ptr) return false;
            museDraftCache.push_back(ptr);
        }
        museTaps = grab(4ULL * width * 5 * chunk);
        museDelta = grab(4ULL * 1664 * 16);
        museChoices = grab(4096);
        if(!museTaps || !museDelta || !museChoices) return false;
        relayLimit = 16;
    }
    ready = true;
    return true;
}

inline std::vector<float> GpuModel::forwardMuse(const std::vector<int>& ids, const std::vector<int>& positions, std::vector<int>* proposal) {
    bool greedyVerify = proposal != nullptr && everyRow && museFlash;
    bool proposing = proposal != nullptr && !greedyVerify;
    if(proposing && (!museFlash || ids.size() != 16)) return {};
    if(!ready || ids.empty() || ids.size() != positions.size() || !useCuda()) return {};
    if(ids.size() > (size_t)contextLimit || tokens.size() > contextLimit-ids.size()){
        problem = "Muse request exceeds the allocated context";
        return {};
    }
    auto embed = findTensor(file, "token_embd.weight");
    for(size_t i = 0; i < ids.size(); i++) {
        if(ids[i] < 0 || ids[i] >= embed->dims[1] || positions[i] < 0 || positions[i] >= contextLimit || positions[i] != tokens.size() + i) {
            problem = "Invalid Muse token or non-contiguous context";
            return {};
        }
    }
    int width = file.hidden, q = museHeads * 128, kv = museGroups * 128;
    int outputs = everyRow ? (int)ids.size() : 1;
    if(outputs > verifyLimit) return {};
    std::vector<float> logits(proposal != nullptr ? 0 : embed->dims[1] * outputs);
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
        auto matrix = [&](std::string name) { return museMatrix.at(name + ".weight"); };
        uint64_t none = 0;
        auto norm = [&](uint64_t src, uint64_t scale, uint64_t dst, bool add = false) {
            go("museRms", n, 1, 256, 1, src, scale, dst, width, add ? 1e-8f : museEps, add ? museInput : none);
        };
        auto pack = [&](uint64_t src, int cols, int count) {
            int total = cols * count;
            go("quantizeInput", (total + 255) / 256, 1, 32, 8, src, total, musePacked, museScalePtr, museSumPtr);
        };
        auto multiply = [&](std::string name, uint64_t src, uint64_t dst, int count, bool skipQuant = false) {
            auto t =
                name.compare(0, 6, "draft.") == 0 ? findTensor(museAssistant, name.substr(6) + ".weight") : findTensor(file, name + ".weight");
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
            auto u4It = museMatrix.find(name + ".weight.u4");
            if(u4It != museMatrix.end()) {
                uint64_t qPtr = u4It->second;
                uint64_t dmPtr = museMatrix.at(name + ".weight.u4sb");
                int nu = cols >> 8;
                int ncg = count <= 8 ? 1 : 2;
                int cgTotal = (count + 7) >> 3;
                int sets = (cgTotal + ncg - 1) / ncg;
                if(!skipQuant) go("museP4Quant", nu, cgTotal, 32, 8, src, cols, musePacked, nu, ncg, count);
                if(ncg == 1) {
                    go("museP4Mul1", sets, ((out + 15) / 16 + 1) / 2, 32, 8, qPtr, dmPtr, musePacked, dst, out, nu, count);
                } else if(out <= 512) {
                    go("museP4Mul2s", sets, (out + 15) / 16, 32, 8, qPtr, dmPtr, musePacked, dst, out, nu, count);
                } else {
                    go("museP4Mul2", sets, ((out + 15) / 16 + 1) / 2, 32, 8, qPtr, dmPtr, musePacked, dst, out, nu, count);
                }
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
                for(int i = 0; i < 5; i++) {
                    std::string b = "draft.blk." + std::to_string(i) + ".";
                    auto prepare = [&](std::string side) {
                        norm(museInput, matrix(b + side + "_norm"), z);
                        multiply(b + side + "_conv_proj", z, museDelta, n);
                        go("museFilter", (width + 255) / 256, n, 256, 1, z, museMatrix.at(b + side + "_conv_base"), museDelta, gate, width, 0);
                        pack(gate, width, n);
                    };
                    auto finish = [&](std::string side) {
                        go("museFilter", (width + 255) / 256, n, 256, 1, z, museMatrix.at(b + side + "_conv_base"), museDelta, museInput, width,
                           1);
                    };
                    prepare("attn");
                    multiply(b + "attn_q", gate, query, n);
                    multiply(b + "attn_k", gate, key, n, true);
                    multiply(b + "attn_v", gate, value, n, true);
                    go("musePrepare", 32, n, 64, 1, query, matrix(b + "attn_q_norm"), none, none, musePos, 32, 4096, 2560, -500000.f, 1e-5f);
                    go("musePrepare", 8, n, 64, 1, key, matrix(b + "attn_k_norm"), museDraftCache[i], value, musePos, 8, 1024, 2560, -500000.f,
                       1e-5f);
                    go("museAttend", 32, n, 32, 8, query, none, museDraftCache[i], musePos, 32, 8, 4096, 2560, 2048);
                    pack(query, 4096, n);
                    multiply(b + "attn_output", query, z, n);
                    finish("attn");
                    prepare("ffn");
                    multiply(b + "ffn_up", gate, query, n);
                    multiply(b + "ffn_gate", gate, key, n, true);
                    go("museSwiglu", n * 19968 / 256, 1, 256, 1, query, key, n * 19968);
                    pack(query, 19968, n);
                    multiply(b + "ffn_down", query, z, n);
                    finish("ffn");
                }
                norm(museInput, matrix("draft.output_norm"), z);
                pack(z, width, n);
                multiply("output", z, museOutput, n);
                multiply("draft.selector_hidden", z, key, n);
                go("museShortlist", 15, 1, 256, 1, museOutput, (int)embed->dims[1], museChoices + 256, museChoices + 1280, museScale, museCap);
                go("museChoose", 1, 1, 32, 16, museChoices + 256, museChoices + 1280, key, matrix("draft.selector_predecessor"),
                   matrix("draft.selector_successor"), museChoices);
                return;
            }
            bool useP4 = museMatrix.count("blk.0.attn_q.weight.u4") != 0;
            int ncgN = n <= 8 ? 1 : 2;
            int cgTotN = (n + 7) >> 3;
            int padN = ((cgTotN + ncgN - 1) / ncgN) * ncgN * 8;
            int wUnits = width >> 8;
            norm(museInput, none, museInput);
            if(width <= 12288) {
                if(useP4)
                    goShared(4 * width, "museP4RmsQuant", padN, 1, 256, 1, museInput, matrix("blk.0.attn_norm"), musePacked, width, wUnits, ncgN, n, museEps);
                else
                    go("museRmsPack", n, 1, 256, 1, museInput, matrix("blk.0.attn_norm"), musePacked, museScalePtr, museSumPtr, width, museEps);
            }
            for(unsigned i = 0; i < file.layers; i++) {
                std::string b = "blk." + std::to_string(i) + ".";
                if(width > 12288) {
                    norm(museInput, matrix(b + "attn_norm"), z);
                    if(!useP4) pack(z, width, n);
                }
                if(useP4 && width <= 12288) {
                    int sets = (cgTotN + ncgN - 1) / ncgN;
                    int bQkvg = ((q + 15) / 16) / 2 + ((kv + 15) / 16) / 2 + ((kv + 15) / 16) / 2 + ((q + 15) / 16) / 2;
                    go(ncgN == 1 ? "museP4Qkvg1" : "museP4Qkvg2", sets, bQkvg, 32, 8,
                       museMatrix.at(b + "attn_q.weight.u4"), museMatrix.at(b + "attn_q.weight.u4sb"), query, q,
                       museMatrix.at(b + "attn_k.weight.u4"), museMatrix.at(b + "attn_k.weight.u4sb"), key, kv,
                       museMatrix.at(b + "attn_v.weight.u4"), museMatrix.at(b + "attn_v.weight.u4sb"), value, kv,
                       museMatrix.at(b + "attn_gate.weight.u4"), museMatrix.at(b + "attn_gate.weight.u4sb"), gate, q,
                       musePacked, wUnits, n);
                } else {
                    multiply(b + "attn_q", z, query, n, useP4 && width <= 12288);
                    multiply(b + "attn_k", z, key, n, useP4);
                    multiply(b + "attn_v", z, value, n, useP4);
                    multiply(b + "attn_gate", z, gate, n, useP4);
                }
                int window = museLocal[i] ? museWindow : contextLimit;
                int span = std::min<int64_t>(contextLimit, int64_t(window) + chunk);
                float theta = museLocal[i] ? museTheta : 0.f;
                go("musePrepare", museHeads, n, 64, 1, query, matrix(b + "attn_q_norm"), none, none, musePos, museHeads, q, span, theta,
                   museEps);
                go("musePrepare", museGroups, n, 64, 1, key, matrix(b + "attn_k_norm"), museCache[i], value, musePos, museGroups, kv, span,
                   theta, museEps);
                go("museAttend", museHeads, n, 32, 8, query, gate, museCache[i], musePos, museHeads, museGroups, q, span, window);
                if(!useP4) pack(query, q, n);
                multiply(b + "attn_output", query, z, n);
                if(width <= 12288) {
                    if(useP4)
                        goShared(4 * width, "museP4PostRmsQuant", padN, 1, 256, 1, z, matrix(b + "post_attention_norm"), museInput, matrix(b + "ffn_norm"),
                                 musePacked, width, wUnits, ncgN, n, museEps);
                    else
                        goShared(4 * width, "musePostRmsPack", n, 1, 256, 1, z, matrix(b + "post_attention_norm"), museInput, matrix(b + "ffn_norm"),
                                 musePacked, museScalePtr, museSumPtr, width, museEps);
                } else {
                    norm(z, matrix(b + "post_attention_norm"), museInput, true);
                    norm(museInput, matrix(b + "ffn_norm"), z);
                    if(!useP4) pack(z, width, n);
                }
                int ff = findTensor(file, b + "ffn_up.weight")->dims[1];
                if(useP4 && width <= 12288) {
                    int sets = (cgTotN + ncgN - 1) / ncgN;
                    go(ncgN == 1 ? "museP4UpGate1" : "museP4UpGate2", sets, (ff + 15) / 16, 32, 8,
                       museMatrix.at(b + "ffn_up.weight.u4"), museMatrix.at(b + "ffn_up.weight.u4sb"),
                       museMatrix.at(b + "ffn_gate.weight.u4"), museMatrix.at(b + "ffn_gate.weight.u4sb"),
                       musePacked, query, ff, wUnits, n);
                    go("museP4Quant", ff >> 8, cgTotN, 32, 8, query, ff, musePacked, ff >> 8, ncgN, n);
                } else {
                    multiply(b + "ffn_up", z, query, n, useP4 && width <= 12288);
                    multiply(b + "ffn_gate", z, gate, n, useP4);
                    if(useP4) {
                        go("museP4SwigluQuant", ff >> 8, cgTotN, 32, 8, query, gate, ff, musePacked, ff >> 8, ncgN, n);
                    } else {
                        int groups = n * ff / 32;
                        go("museSwigluPack", (groups + 7) / 8, 1, 32, 8, query, gate, musePacked, museScalePtr, museSumPtr, groups);
                    }
                }
                multiply(b + "ffn_down", query, z, n, useP4);
                if(width <= 12288 && i + 1 < file.layers && !(museFlash && museTapIndex.count(i))) {
                    std::string next = "blk." + std::to_string(i + 1) + ".";
                    if(useP4)
                        goShared(4 * width, "museP4PostRmsQuant", padN, 1, 256, 1, z, matrix(b + "post_ffw_norm"), museInput, matrix(next + "attn_norm"),
                                 musePacked, width, wUnits, ncgN, n, museEps);
                    else
                        goShared(4 * width, "musePostRmsPack", n, 1, 256, 1, z, matrix(b + "post_ffw_norm"), museInput, matrix(next + "attn_norm"),
                                 musePacked, museScalePtr, museSumPtr, width, museEps);
                } else {
                    norm(z, matrix(b + "post_ffw_norm"), museInput, true);
                    if(museFlash && museTapIndex.count(i))
                        go("museTap", (width + 255) / 256, n, 256, 1, museInput, museTaps, width, museTapIndex.at(i));
                    if(width <= 12288 && i + 1 < file.layers) {
                        std::string next = "blk." + std::to_string(i + 1) + ".";
                        if(useP4)
                            goShared(4 * width, "museP4RmsQuant", padN, 1, 256, 1, museInput, matrix(next + "attn_norm"), musePacked, width, wUnits, ncgN, n, museEps);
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
                    multiply(b + "attn_k", gate, key, n, useP4 && i > 0);
                    multiply(b + "attn_v", gate, value, n, useP4);
                    go("musePrepare", 8, n, 64, 1, key, matrix(b + "attn_k_norm"), museDraftCache[i], value, musePos, 8, 1024, 2560, -500000.f,
                       1e-5f);
                }
            }
            if(last) {
                go("museRms", outputs, 1, 256, 1, museInput + 4ULL * width * (n - outputs), matrix("output_norm"), z, width, museEps, none);
                pack(z, width, outputs);
                multiply("output", z, museOutput, outputs);
                if(greedyVerify) {
                    go("museArgmax", outputs, 1, 256, 1, museOutput, (int)embed->dims[1], museChoices + 2048);
                } else {
                    int totalLogits = (int)embed->dims[1] * outputs;
                    go("museSoftcap", (totalLogits + 255) / 256, 1, 256, 1, museOutput, totalLogits, museScale, museCap);
                }
            }
        };
        if(proposing && cudaLink().copyUp(museChoices, ids.data(), 4)) return {};
        int graphId = greedyVerify ? 200 : proposing ? 100 : n;
        bool capture = proposing || greedyVerify || n == 1 || (everyRow && n <= verifyLimit);
        if(!capture || !useGraphs || profile || graphless.count(graphId))
            step();
        else if(!replay(tokenGraphs[graphId], step)) {
            graphless.insert(graphId);
            step();
        }
        int waitErr = waitStream();
        if(waitErr || failed || (last && proposal == nullptr && cudaLink().copyDown(logits.data(), museOutput, 4 * logits.size()))) {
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

inline std::vector<int> museVerifyGreedy(GpuModel& g, const std::vector<int>& ids) {
    std::vector<int> pos(ids.size()), out;
    std::iota(pos.begin(), pos.end(), (int)g.tokens.size());
    bool old = g.everyRow;
    g.everyRow = true;
    g.forwardMuse(ids, pos, &out);
    g.everyRow = old;
    return out;
}
