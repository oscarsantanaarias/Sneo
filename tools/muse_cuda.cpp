#include "../src/net.h"
#include "../src/brain.h"
#include "../src/tokenizer.h"
#include <cassert>

int main(int argc, char** argv) {
    if(argc != 2) return 2;
    auto gpu = std::make_unique<GpuModel>();
    gpu->contextLimit = 4096;
    if(!gpu->load(argv[1], 4) || !gpu->muse) {
        std::cerr << gpu->problem << std::endl;
        return 1;
    }
    auto top = [](const std::vector<float>& scores) {
        assert(!scores.empty());
        for(float s : scores)
            assert(std::isfinite(s));
        return int(std::max_element(scores.begin(), scores.end()) - scores.begin());
    };
    std::vector<int> prompt(513), pos(513);
    for(int i = 0; i < 513; i++) {
        prompt[i] = 100 + i % 97;
        pos[i] = i;
    }
    if(gpu->museFlash) {
        Tokenizer tok;
        std::string error;
        assert(tok.load(gpu->file, error));
        auto text =
            tok.encode("<|start|>user<|message|>Write a short HTML page with two buttons.<|eot|><|start|>assistant to=user<|message|>", true);
        if(tok.addBos) text.insert(text.begin(), tok.bos);
        std::vector<int> at(text.size()), answer;
        for(int i = 0; i < at.size(); i++)
            at[i] = i;
        auto score = gpu->forward(text, at);
        int anchor = top(score), cycles = 0;
        auto begin = std::chrono::steady_clock::now();
        while(answer.size() < 64 && !tok.isStop(anchor)) {
            auto draft = gpu->musePropose(anchor, 15);
            assert(draft.size() == 15);
            draft.insert(draft.begin(), anchor);
            assert(gpu->markRows(16));
            at.resize(16);
            for(int i = 0; i < 16; i++)
                at[i] = gpu->tokens.size() + i;
            auto block = gpu->forwardAll(draft, at);
            assert(block.size() == score.size() * 16);
            int keep = 0;
            do {
                answer.push_back(draft[keep]);
                auto row = block.begin() + keep * score.size();
                anchor = int(std::max_element(row, row + score.size()) - row);
                keep++;
            } while(keep < 16 && draft[keep] == anchor && !tok.isStop(anchor));
            draft.resize(keep);
            assert(gpu->commitRows(draft));
            cycles++;
        }
        std::cout << "DFlash " << answer.size() << " tokens in " << cycles << " rounds " << 1000 * answer.size() / gpu->since(begin)
                  << " tokens/s" << std::endl;
        std::cout << tok.decode(answer) << std::endl;
        gpu->reset();
    }
    auto start = std::chrono::steady_clock::now();
    auto a = gpu->forward(prompt, pos);
    std::cout << "513 token prefill " << 513000 / gpu->since(start) << " tokens/s" << std::endl;
    int first = top(a);
    assert(gpu->markRows(3));
    auto verified = gpu->forwardAll({first, 125, 127}, {513, 514, 515});
    assert(verified.size() == a.size() * 3);
    assert(gpu->commitRows({first}));
    auto after = gpu->forward({120}, {514});
    assert(gpu->tokenGraphs[1]);
    gpu->reset();
    gpu->useGraphs = false;
    assert(top(gpu->forward(prompt, pos)) == first);
    auto single = gpu->forward({first}, {513});
    assert(top(single) == top(std::vector<float>(verified.begin(), verified.begin() + a.size())));
    auto reference = gpu->forward({120}, {514});
    assert(top(reference) == top(after));
    gpu->useGraphs = true;
    assert(gpu->markRows(3));
    auto repeated = gpu->forwardAll({first, 125, 127}, {515, 516, 517});
    assert(repeated.size() == verified.size());
    assert(gpu->rewindRows() && gpu->tokens.size() == 515);
    auto last = gpu->forward({first}, {515});
    assert(top(last) == top(std::vector<float>(repeated.begin(), repeated.begin() + a.size())));
    std::cout << "Graph replay and rollback passed" << std::endl;
}
