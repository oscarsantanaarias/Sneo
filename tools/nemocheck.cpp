// nemocheck <gguf> <notas>: compara con las notas guardadas de otra version, una a una y todas juntas
#include "../src/net.h"
#include "../src/brain.h"
#include "../src/tokenizer.h"
int main(int argc,char** argv){
    auto gpu=std::make_unique<GpuModel>();
    gpu->contextLimit=32768;
    auto start=std::chrono::steady_clock::now();
    if(!gpu->load(argv[1],4)){std::cerr<<gpu->problem<<std::endl;return 1;}
    std::cout<<"carga "<<gpu->since(start)<<" ms"<<std::endl;
    std::ifstream in(argv[2],std::ios::binary);
    int n;in.read((char*)&n,4);
    std::vector<int> ids(n);in.read((char*)ids.data(),4*n);
    std::vector<std::vector<float>> want(n,std::vector<float>(262144));
    for(auto& w:want) in.read((char*)w.data(),4*262144);
    auto same=[&](const std::vector<float>& got,const std::vector<float>& ref,double& error){
        size_t a=std::max_element(got.begin(),got.end())-got.begin(),b=std::max_element(ref.begin(),ref.end())-ref.begin();
        double diff=0,size=0;
        for(size_t i=0;i<ref.size();i++){diff+=(got[i]-ref[i])*(got[i]-ref[i]);size+=ref[i]*ref[i];}
        error=std::sqrt(diff/size);
        return a==b;
    };
    int equal=0;double worst=0,mean=0,e;
    std::vector<float> last;
    for(int i=0;i<n;i++){
        last=gpu->forward({ids[i]},{i});
        if(last.empty()){std::cerr<<gpu->problem<<std::endl;return 1;}
        equal+=same(last,want[i],e);
        worst=std::max(worst,e);mean+=e/n;
    }
    std::cout<<"una a una: misma palabra "<<equal<<" de "<<n<<" error medio "<<mean<<" peor "<<worst<<std::endl;
    gpu->reset();
    std::vector<int> pos(n);std::iota(pos.begin(),pos.end(),0);
    auto all=gpu->forward(ids,pos);
    if(all.empty()){std::cerr<<gpu->problem<<std::endl;return 1;}
    std::cout<<"juntas: misma palabra "<<same(all,want.back(),e)<<" error "<<e<<std::endl;
    // el camino de los textos largos con cada trozo del texto
    gpu->nemoRun->least=2;
    equal=0;worst=mean=0;
    for(int i=2;i<=n;i++){
        gpu->reset();
        auto got=gpu->forward(std::vector<int>(ids.begin(),ids.begin()+i),std::vector<int>(pos.begin(),pos.begin()+i));
        if(got.empty()){std::cerr<<gpu->problem<<std::endl;return 1;}
        equal+=same(got,want[i-1],e);
        worst=std::max(worst,e);mean+=e/(n-1);
    }
    std::cout<<"lectura larga: misma palabra "<<equal<<" de "<<n-1<<" error medio "<<mean<<" peor "<<worst<<std::endl;
}
