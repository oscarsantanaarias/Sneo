// nemoundo <gguf> <texto> <palabras>: deshacer un borrador malo debe dejar todo como si nunca se hubiera leido
#include "../src/net.h"
#include "../src/brain.h"
#include "../src/tokenizer.h"
int main(int argc,char** argv){
    auto gpu=std::make_unique<GpuModel>();gpu->contextLimit=32768;Tokenizer tok;
    if(!gpu->load(argv[1],4)||!tok.load(gpu->file,gpu->problem)){std::cerr<<gpu->problem;return 1;}
    std::ifstream in(argv[2],std::ios::binary);std::string text(std::istreambuf_iterator<char>(in),{});
    auto ids=tok.encode(text);ids.resize(std::min<size_t>(ids.size(),atoi(argv[3])));std::vector<int> tail(ids.end()-24,ids.end());ids.resize(ids.size()-24);
    auto at=[&](size_t n){std::vector<int> p(n);std::iota(p.begin(),p.end(),(int)gpu->tokens.size());return p;};
    if(gpu->forward(ids,at(ids.size())).empty()){std::cerr<<gpu->problem;return 1;}
    gpu->saveState(2);
    std::vector<std::vector<float>> want;
    for(int k=0;k<24;k++){want.push_back(gpu->forward({tail[k]},at(1)));auto& w=want.back();if(w.empty()){std::cerr<<gpu->problem;return 1;}if(k%6==0){int b=std::max_element(w.begin(),w.end())-w.begin();std::cout<<"nota "<<k<<" "<<b<<" "<<w[b]<<std::endl;}}
#ifndef VIEJO
    for(int n:{1,4}){gpu->restoreState(2);for(int k=0;k<8;k+=n){gpu->everyRow=true;auto a=gpu->forward(std::vector<int>(tail.begin()+k,tail.begin()+k+n),at(n));gpu->everyRow=false;for(int r=0;r<n;r++){double d=0,s=0;auto& w=want[k+r];for(int i=0;i<262144;i++){double e=a[(size_t)r*262144+i]-w[i];d+=e*e;s+=w[i]*w[i];}std::cout<<"repite de "<<n<<" fila "<<k+r<<" error "<<std::sqrt(d/s)<<std::endl;}}}
    gpu->restoreState(2);
    int equal=0,all=0;double worst=0;
    for(int k=0,g=0;k+8<24;g++){
        int good=1+g%5,rows=std::min(8,good+1+g%3);std::vector<int> v(tail.begin()+k,tail.begin()+k+good);while((int)v.size()<rows) v.push_back(1000+g*7);
        if(!gpu->markRows(rows)) return 2;
        auto got=gpu->forwardAll(v,at(rows));if(got.empty()){std::cerr<<gpu->problem;return 1;}
        for(int r=0;r<good;r++){auto& w=want[k+r];const float* a=got.data()+(size_t)r*262144;double d=0,s=0;for(int i=0;i<262144;i++){d+=(a[i]-w[i])*(a[i]-w[i]);s+=w[i]*w[i];}worst=std::max(worst,std::sqrt(d/s));std::cout<<"fila "<<k+r<<" lote "<<rows<<" r "<<r<<" error "<<std::sqrt(d/s)<<std::endl;equal+=std::max_element(a,a+262144)-a==std::max_element(w.begin(),w.end())-w.begin();all++;}
        if(!gpu->commitRows(std::vector<int>(v.begin(),v.begin()+good))) return 3;
        k+=good;
    }
    std::cout<<"con borradores malos en medio: misma palabra "<<equal<<" de "<<all<<", peor error "<<worst<<std::endl;
#endif
}
