#pragma once
#include <numeric>

inline bool GpuModel::loadNemo(){
    nemo=true;
    foresee=streamPrefill=residual=false;
    if(file.hidden!=3072 || file.layers!=40 || file.experts!=512 || file.expertsUsed!=10 || file.vocabRows!=262144 ||
       file.meta["tokenizer.ggml.tokens"].texts.size()!=262144){
        problem="Unsupported NemoChonk layout";
        return false;
    }
    contextLimit=std::min(contextLimit,2048);
    std::string source=quantKernelSource;
    source+=R"(
extern "C" __global__ void nemoQ2(const u8* data,const float* x,float* out){
    int row=blockIdx.x*8+threadIdx.y;
    float acc=0;
    for(int g=threadIdx.x;g<256;g+=32){
        const u8* block=data+84*(row*16+g/16);
        int part=g%16;
        float mul=half(word(block+80))*(block[part]&15);
        float bias=half(word(block+82))*(block[part]>>4);
        const u8* codes=block+16+(part/8)*32+(part%2)*16;
        for(int i=0;i<16;i++) acc+=x[g*16+i]*(mul*((codes[i]>>(2*((part/2)%4)))&3)-bias);
    }
    for(int n=16;n;n>>=1) acc+=__shfl_down_sync(0xffffffff,acc,n);
    if(!threadIdx.x) out[row]=acc;
}
)";
    if(!useCuda() || !buildModule(source,module)){
        problem="Nemo CUDA failed "+module.log;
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
            problem = "Insufficient GPU memory for Nemo weights";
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


    nemoIn=grab(12288*4);
    nemoOut=grab(262144*4);
    nemoStage=grab(4096*768*4);
    if(!nemoIn || !nemoOut || !nemoStage) return false;
    for(auto& t:file.tensors){
        if(t.name=="token_embd.weight" || t.expert) continue;
        auto data=maps[t.file].base+t.offset;
        if(t.type==0 && t.elements<=70000){
            auto& w=nemoSmall[t.name];
            w.resize(t.elements);
            memcpy(w.data(),data,t.bytes);
        }else{
            auto ptr=grab(t.bytes);
            if(!ptr || cudaLink().copyUp(ptr,data,t.bytes)){
                problem="Nemo weight upload failed "+t.name;
                return false;
            }
            nemoGpu[t.name]=ptr;
        }
    }
    auto emb=findTensor(file,"token_embd.weight");
    if(!emb || emb->type!=13 || emb->dims[1]!=262144 || emb->dims[0]!=3072 || emb->dims[2]!=1 || emb->dims[3]!=1){
        problem="Unsupported Nemo embeddings";
        return false;
    }
    ready=true;
    return true;
}

inline std::vector<float> GpuModel::forwardNemo(const std::vector<int>& ids,const std::vector<int>& positions){
    using V=std::vector<float>;
    if(!ready || ids.empty() || ids.size()!=positions.size() || !useCuda()) return {};
    auto emb=findTensor(file,"token_embd.weight");
    auto weight=[&](std::string key,size_t size)->const V&{
        auto it=nemoSmall.find(key);
        if(it==nemoSmall.end() || it->second.size()!=size) throw std::runtime_error("Invalid "+key);
        return it->second;
    };
    auto mul=[&](std::string name,const V& x,int rows,int expert=-1){
        name+=".weight";
        auto t=findTensor(file,name);
        if(!t || t->dims[0]!=x.size() || t->dims[1]!=rows || t->dims[2]!=(expert<0?1:512) || t->dims[3]!=1 ||
           expert>=512 || !(knownType(t->type) || (t->type==10 && x.size()==4096 && rows==768)) ||
           x.size()%typeInfo(t->type).blockElements) throw std::runtime_error("Invalid "+name);
        uint64_t bytes=t->bytes/t->dims[2],ptr=nemoStage;
        auto start=std::chrono::steady_clock::now();
        if(expert>=0){
            if(bytes>4096*768*4 || cudaLink().copyUp(ptr,maps[t->file].base+t->offset+bytes*expert,bytes)) throw std::runtime_error("Expert upload failed");
            nemoUploadMs+=since(start);
            start=std::chrono::steady_clock::now();
        }else ptr=nemoGpu.at(name);
        V y(rows);
        if(cudaLink().copyUp(nemoIn,x.data(),x.size()*4)) throw std::runtime_error("Input upload failed");
        if(t->type==10){
            void* args[]={&ptr,&nemoIn,&nemoOut};
            if(!launchKernel(kernelFunction(module,"nemoQ2"),96,1,32,8,0,args)) throw std::runtime_error("Q2_K failed");
        }else if(!launchRows(module,t->type,ptr,bytes/rows,nemoIn,nemoOut,rows,(int)x.size(),tables)) throw std::runtime_error("Nemo projection failed "+name);
        if(cudaLink().copyDown(y.data(),nemoOut,rows*4)) throw std::runtime_error("Nemo CUDA read failed");
        (expert>=0?nemoExpertMs:nemoDenseMs)+=since(start);
        return y;
    };
    auto sig=[](float x){return 1.f/(1.f+expf(-x));};
    auto norm=[&](V x,std::string key,int width){
        auto& gains=weight(key+".weight",x.size());
        for(size_t i=0;i<x.size();i+=width){
            float ss=0;
            for(int j=0;j<width;j++) ss+=x[i+j]*x[i+j];
            float r=1/sqrtf(ss/width+1e-5f);
            for(int j=0;j<width;j++) x[i+j]*=r*gains[i+j];
        }
        return x;
    };
    auto activate=[](V x){
        for(float& v:x){v=16*tanhf(std::max(0.f,v)/16);v*=v;}
        return x;
    };
    try{
        V hidden;
        for(size_t n=0;n<ids.size();n++){
            if(ids[n]<0 || ids[n]>=262144 || positions[n]!=tokens.size() || positions[n]>=contextLimit) throw std::runtime_error("Nemo requires consecutive positions within 2048 tokens");
            V streams[3];
            streams[0].resize(3072);
            dequantRow(emb->type,maps[emb->file].base+emb->offset+ids[n]*(emb->bytes/262144),streams[0].data(),3072);
            streams[1]=streams[2]=streams[0];
            auto read=[&](std::string key,std::string gain){
                auto& w=weight(key+".weight",3);
                V x(3072);
                for(int h=0;h<3;h++) for(int j=0;j<3072;j++) x[j]+=w[h]*streams[h][j];
                return norm(std::move(x),gain,3072);
            };
            auto write=[&](std::string key,const V& y){
                auto& w=weight(key+"_write.weight",3);
                auto& keep=weight(key+"_mix.weight",9);
                for(int h=0;h<3;h++) for(int j=0;j<3072;j++) streams[h][j]=keep[h*4]*streams[h][j]+w[h]*y[j];
            };
            for(int i=0;i<40;i++){
                if(stopGenerating) throw std::runtime_error("Generation cancelled");
                auto b="blk."+std::to_string(i)+".";
                auto x=read(b+"hc_attn_read",b+"attn_norm");
                auto& state=nemoState[i];
                V routed;
                if(findTensor(file,b+"hc_moe_read.weight")){
                    auto z=read(b+"hc_moe_read",b+"ffn_pre_exp_norm");
                    auto scores=mul(b+"ffn_gate_inp",z,512);
                    auto& bias=weight(b+"exp_probs_b.bias",512);
                    for(float& v:scores) v=sig(v);
                    int order[512];
                    std::iota(order,order+512,0);
                    std::partial_sort(order,order+10,order+512,[&](int a,int c){return scores[a]+bias[a]>scores[c]+bias[c];});
                    auto latent=mul(b+"ffn_latent_down",z,768);
                    V sum(768);
                    float total=0;
                    for(int j=0;j<10;j++){
                        int e=order[j];
                        auto y=mul(b+"ffn_down_exps",activate(mul(b+"ffn_up_exps",latent,4096,e)),768,e);
                        total+=scores[e];
                        for(int k=0;k<768;k++) sum[k]+=scores[e]*y[k];
                    }
                    for(float& v:sum) v*=3.16f/std::max(total,1e-10f);
                    routed=mul(b+"ffn_latent_up",norm(sum,b+"ffn_routed_norm",768),3072);
                }
                V mixed;
                auto dot=[](const float* p,const float* q,int len){
                    float v=0;
                    for(int j=0;j<len;j++) v+=p[j]*q[j];
                    return v;
                };
                if(findTensor(file,b+"ssm_conv1d.weight")){
                    auto z=mul(b+"attn_q",x,3072);
                    auto k=mul(b+"attn_k",x,9216),v=mul(b+"attn_v",x,4608);
                    z.insert(z.end(),k.begin(),k.end());
                    z.insert(z.end(),v.begin(),v.end());
                    auto gate=mul(b+"attn_gate",x,1536);
                    auto alpha=mul(b+"ssm_alpha",x,24),beta=mul(b+"ssm_beta",x,72);
                    auto& a=weight(b+"ssm_a.weight",24);
                    auto& dt=weight(b+"ssm_dt.bias",24);
                    auto& conv=weight(b+"ssm_conv1d.weight",4*z.size());
                    auto& history=nemoHistory[i];
                    history.resize(z.size()*3);
                    for(int j=0;j<16896;j++){
                        auto p=history.data()+3*j;
                        float t=dot(p,&conv[4*j],3)+z[j]*conv[4*j+3];
                        p[0]=p[1];p[1]=p[2];p[2]=z[j];
                        z[j]=t*sig(t);
                    }
                    state.resize(1536*128);
                    for(int j=0;j<12288;j+=128){
                        float scale=1/sqrtf(dot(&z[j],&z[j],128)+1e-6f);
                        for(int d=0;d<128;d++) z[j+d]*=scale;
                    }
                    for(int h=0;h<24;h++){
                        float t=alpha[h]+dt[h];
                        float decay=expf(a[h]*(std::max(t,0.f)+log1pf(expf(-fabsf(t)))));
                        for(int j=0;j<64;j++){
                            int row=h*64+j;
                            auto p=&state[row*128];
                            for(int d=0;d<128;d++) p[d]*=decay;
                            for(int step=0;step<3;step++){
                                int r=step*24+h;
                                auto key=&z[3072+r*128];
                                float delta=sig(beta[r])*(z[12288+r*64+j]-dot(p,key,128));
                                for(int d=0;d<128;d++) p[d]+=delta*key[d];
                            }
                            gate[row]*=sig(gate[row])*dot(p,&z[h*128],128)/sqrtf(128);
                        }
                    }
                    mixed=norm(std::move(gate),b+"ssm_norm",64);
                }else{
                    auto q=mul(b+"attn_q",x,4096);
                    auto k=mul(b+"attn_k",x,256),v=mul(b+"attn_v",x,256);
                    state.insert(state.end(),k.begin(),k.end());
                    state.insert(state.end(),v.begin(),v.end());
                    V scores(state.size()/512);
                    mixed.resize(4096);
                    for(int h=0;h<4096;h+=256){
                        for(size_t j=0;j<scores.size();j++) scores[j]=dot(&q[h],&state[j*512],256)/16;
                        float peak=*std::max_element(scores.begin(),scores.end()),sum=0;
                        for(auto& s:scores) sum+=(s=expf(s-peak));
                        for(size_t j=0;j<scores.size();j++)
                            for(int d=0;d<256;d++) mixed[h+d]+=scores[j]/sum*state[j*512+256+d];
                    }
                }
                write(b+"hc_attn",mul(b+"attn_output",mixed,3072));
                if(findTensor(file,b+"ffn_norm.weight")){
                    auto z=read(b+"hc_ffn_read",b+"ffn_norm");
                    std::string suffix=routed.empty()?"":"_shexp";
                    auto y=mul(b+"ffn_down"+suffix,activate(mul(b+"ffn_up"+suffix,z,routed.empty()?12288:4096)),3072);
                    for(size_t j=0;j<routed.size();j++) y[j]+=routed[j];
                    write(b+"hc_ffn",y);
                }
            }
            if(n+1==ids.size()) hidden=read("hc_head_read","output_norm");
            tokens.push_back(ids[n]);
        }
        return mul("output",hidden,262144);
    }catch(const std::exception& e){
        reset();
        problem=e.what();
        return {};
    }
}
