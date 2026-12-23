#include "../src/net.h"
#include "../src/brain.h"
#include "../src/tokenizer.h"

int main(int argc,char** argv){
    if(argc<2) return 2;
    auto gpu=std::make_unique<GpuModel>();
    gpu->contextLimit=32768;
    Tokenizer tok;
    if(!gpu->load(argv[1],4) || !gpu->nemo || !tok.load(gpu->file,gpu->problem)){
        std::cerr<<gpu->problem<<std::endl;
        return 1;
    }
    using Clock=std::chrono::steady_clock;
    auto run=[&](std::string prompt,int limit){
        gpu->reset();
        auto ids=tok.encode("<s>[INST]"+prompt+"[/INST][THINK][/THINK]");
        auto& nemo=*gpu->nemoRun;
        nemo.hits=nemo.misses=0;nemo.waitMs=0;
        std::string answer;
        std::cout<<std::endl;
        auto start=Clock::now(),first=start;
        int count=0,input=int(ids.size());
        for(;count<limit;count++){
            std::vector<int> pos(ids.size());
            std::iota(pos.begin(),pos.end(),int(gpu->tokens.size()));
            auto logits=gpu->forward(ids,pos);
            if(logits.empty()){std::cerr<<gpu->problem<<std::endl;exit(1);}
            if(!count) first=Clock::now();
            int id=int(std::max_element(logits.begin(),logits.end())-logits.begin());
            if(tok.isStop(id)) break;
            ids={id};
            answer+=tok.decode(ids);
        }
        double ms=gpu->since(start);
        std::cout<<answer<<" ms "<<ms<<" traidos "<<nemo.misses<<" ya estaban "<<nemo.hits<<" espera "<<nemo.waitMs<<" in "<<input<<" out "<<count<<" prefill "<<input/std::chrono::duration<double>(first-start).count()<<" decode "<<std::min(count,limit-1)/std::chrono::duration<double>(Clock::now()-first).count()<<std::endl;
        for(auto& s:nemo.spent) std::cout<<"pieza "<<s.first<<" "<<s.second.first/std::max(1,count)<<" ms por palabra, veces "<<s.second.second/std::max(1,count)<<std::endl;
        nemo.spent.clear();
        return answer;
    };
    if(argc>2){
        std::ifstream in(argv[2],std::ios::binary);
        std::string text(std::istreambuf_iterator<char>(in),{});
        for(int again=argc>3?atoi(argv[3]):1;again>0;again--) run(text,120);
        return 0;
    }
    auto start=Clock::now();
    if(run("What is 7+5? Answer only with the number.",16).find("12")==std::string::npos) return 3;
    do{run("List ten European capitals and their countries.",96);}while(Clock::now()-start<std::chrono::seconds(30));
    run("Create a complete HTML page for a coffee shop with CSS, menu and a reservation button. Output only HTML.",384);
}
