#pragma once

inline bool GpuModel::loadLfm(const std::string& path, int threads) {
    lfm = true;
    dense = true;
    usePle = false;
    streamPrefill = false;
    pinWarm = false;
    foresee = false;
    residual = false;
    firstLayer = 0;
    endLayer = 0;
    layers.clear();
    LfmShape& shape = lfmShape;
    LfmBuffers& buffers = lfmBuffers;
    std::string archKey = file.arch + ".";
    auto real = [&](const std::string& key, double fallback) {
        auto found = file.meta.find(archKey + key);
        return found == file.meta.end() ? fallback : found->second.real;
    };
    shape.layers = (int)file.layers;
    shape.hidden = (int)metaWhole(file, archKey + "embedding_length", 0);
    shape.heads = (int)metaWhole(file, archKey + "attention.head_count", 0);
    shape.ffnWidth = (int)metaWhole(file, archKey + "feed_forward_length", 0);
    shape.headDim = (int)metaWhole(file, archKey + "attention.key_length", 128);
    shape.window = (int)metaWhole(file, archKey + "attention.sliding_window", 256);
    shape.epsilon = (float)real("attention.layer_norm_rms_epsilon", 1e-5);
    shape.theta = (float)real("rope.freq_base", 1e6);
    shape.thetaSliding = (float)real("rope.freq_base_swa", 1e4);
    std::vector<int64_t> kvList, sliding;
    if(auto found = file.meta.find(archKey + "attention.head_count_kv"); found != file.meta.end()) kvList = found->second.wholes;
    if(auto found = file.meta.find(archKey + "attention.sliding_window_pattern"); found != file.meta.end()) sliding = found->second.wholes;
    for(int64_t heads : kvList) shape.kvHeads = std::max(shape.kvHeads, (int)heads);
    if(shape.layers <= 0 || shape.hidden <= 0 || shape.hidden % 32 != 0 || shape.ffnWidth % 32 != 0 || shape.headDim != 128 || shape.kvHeads <= 0 || shape.heads % shape.kvHeads != 0 || shape.heads / shape.kvHeads > 4 || (int)kvList.size() < shape.layers){
        problem = "this lfm3 layout is not the one the engine runs";
        return false;
    }
    if(!useCuda()){
        problem = "no cuda device";
        return false;
    }
    CudaQueue& queue = cudaQueue();
    if(!queue.ready || !cudaLink().hostAlloc || !cudaLink().memset){
        problem = "cuda driver entry points missing";
        return false;
    }
    size_t startFree = 0, startTotal = 0;
    cudaLink().info(&startFree, &startTotal);
    freeAtStart = startFree;
    legacy = legacy || cudaLink().major < 8;

    std::string sizes = "#define LFM 1"
        "\n#define HIDDEN " + std::to_string(hidden)
        + "\n#define HC " + std::to_string(hcCount)
        + "\n#define HCW " + std::to_string(hcWidth)
        + "\n#define HCR " + std::to_string(std::max(hcRank, 32))
        + "\n#define KUSED " + std::to_string(expertsUsed)
        + "\n#define EXPERTS 32"
        + "\n#define CONVW " + std::to_string(convWidth)
        + "\n#define INNER " + std::to_string(innerWidth)
        + "\n#define VHEADS " + std::to_string(valueHeads)
        + "\n#define KHEADS " + std::to_string(keyHeads)
        + "\n#define QHEADS " + std::to_string(queryHeads)
        + "\n#define KVHEADS " + std::to_string(kvHeads)
        + "\n#define KVW " + std::to_string(kvHeads * headWidth)
        + "\n#define IHEADS 0"
        + "\n#define EXACT_MIX 0"
        + "\n#define SILU_NORM 1\n";
    loadSay("Building the GPU kernels");
    if(!buildModule(sizes + quantKernelSource + modelKernelSource + gemmaKernelSource + hyKernelSource + glmKernelSource + inkKernelSource + lfmKernelSource, module)){
        problem = "kernel build failed: " + module.log;
        return false;
    }

    for(const std::string& blockKey : file.paths){
        MappedFile mapped;
        mapped.file = CreateFileA(blockKey.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if(mapped.file != INVALID_HANDLE_VALUE) mapped.mapping = CreateFileMappingA(mapped.file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if(mapped.mapping) mapped.base = (const uint8_t*)MapViewOfFile(mapped.mapping, FILE_MAP_READ, 0, 0, 0);
        maps.push_back(mapped);
        if(!mapped.base){
            problem = "cannot map " + blockKey;
            return false;
        }
    }

    auto grab = [&](uint64_t bytes) -> uint64_t {
        uint64_t ptr = 0;
        int code = cudaLink().alloc(&ptr, (size_t)std::max<uint64_t>(bytes, 256));
        if(code != 0){
            if(problem.empty()) problem = code == 2
                ? "out of video memory allocating " + std::to_string(bytes >> 20) + " MB"
                : "cuda error " + std::to_string(code) + " allocating " + std::to_string(bytes >> 20) + " MB";
            return 0;
        }
        allocations.push_back(ptr);
        return ptr;
    };
    auto shared = [&](uint64_t bytes, uint64_t& alias) -> void* {
        void* blockKey = nullptr;
        bytes = std::max<uint64_t>(bytes, 256);
        if(cudaLink().hostAlloc(&blockKey, (size_t)bytes, 3) != 0 || queue.hostDevice(&alias, blockKey, 0) != 0){
            if(problem.empty()) problem = "cannot map " + std::to_string(bytes >> 20) + " MB of host memory for the gpu";
            return nullptr;
        }
        pinned.push_back(blockKey);
        return blockKey;
    };
    auto host = [&](const TensorInfo* tensor) { return maps[tensor->file].base + tensor->offset; };

    std::vector<std::pair<const TensorInfo*, uint64_t*>> wanted, widened;
    auto matrix = [&](const std::string& name, GpuMatrix& out) {
        const TensorInfo* tensor = findTensor(file, name);
        if(!tensor || (!knownType(tensor->type) && tensor->type != 0)){
            if(problem.empty()) problem = tensor
                ? name + " is " + typeInfo(tensor->type).name + ", a tensor type the engine cannot read yet"
                : "missing tensor " + name;
            return;
        }
        out.type = tensor->type;
        out.cols = (int)tensor->dims[0];
        out.rows = (int)(tensor->elements / tensor->dims[0]);
        out.stride = rowBytes(out.type, tensor->dims[0]);
        wanted.push_back({tensor, &out.data});
    };
    auto floats = [&](const std::string& name, uint64_t& out) {
        const TensorInfo* tensor = findTensor(file, name);
        if(!tensor){
            if(problem.empty()) problem = "missing tensor " + name;
            return;
        }
        if(tensor->type == 0) wanted.push_back({tensor, &out});
        else widened.push_back({tensor, &out});
    };

    const TensorInfo* table = findTensor(file, "token_embd.weight");
    if(!table || !knownType(table->type) || (int)table->dims[0] != shape.hidden){
        problem = "missing or unsupported token_embd.weight";
        return false;
    }
    embed.data = host(table);
    embed.type = table->type;
    embed.cols = (int)table->dims[0];
    embed.rows = (int)table->dims[1];
    embed.stride = rowBytes(table->type, table->dims[0]);
    shape.vocab = embed.rows;
    matrix(findTensor(file, "output.weight") ? "output.weight" : "token_embd.weight", head);
    floats("output_norm.weight", buffers.outNorm);

    lfmLayers.assign(shape.layers, LfmLayer());
    for(int index = 0; index < shape.layers && problem.empty(); index++){
        LfmLayer& layer = lfmLayers[index];
        std::string blockKey = "blk." + std::to_string(index) + ".";
        layer.attention = kvList[index] > 0;
        layer.sliding = layer.attention && index < (int)sliding.size() && sliding[index] != 0;
        floats(blockKey + "attn_norm.weight", layer.norm);
        floats(blockKey + "post_attention_norm.weight", layer.postNorm);
        floats(blockKey + "ffn_norm.weight", layer.ffnNorm);
        floats(blockKey + "post_ffw_norm.weight", layer.postFfnNorm);
        matrix(blockKey + "ffn_gate.weight", layer.ffnGate);
        matrix(blockKey + "ffn_up.weight", layer.ffnUp);
        matrix(blockKey + "ffn_down.weight", layer.ffnDown);
        if(layer.attention){
            matrix(blockKey + "attn_q.weight", layer.query);
            matrix(blockKey + "attn_k.weight", layer.keys);
            matrix(blockKey + "attn_v.weight", layer.values);
            matrix(blockKey + "attn_gate.weight", layer.gate);
            matrix(blockKey + "attn_output.weight", layer.output);
            floats(blockKey + "attn_q_norm.weight", layer.queryNorm);
            floats(blockKey + "attn_k_norm.weight", layer.keyNorm);
            continue;
        }
        const TensorInfo* conv = findTensor(file, blockKey + "shortconv.conv.weight");
        if(!conv || conv->dims[0] != 7 || (int)conv->dims[1] != shape.hidden){
            problem = "unexpected short convolution in layer " + std::to_string(index);
            return false;
        }
        floats(blockKey + "shortconv.conv.weight", layer.convWeight);
        matrix(blockKey + "shortconv.in_proj.weight", layer.convIn);
        matrix(blockKey + "shortconv.out_proj.weight", layer.convOut);
    }
    if(!problem.empty()) return false;

    std::vector<uint8_t> blob(33936);
    memcpy(blob.data(), grid2xxs, 2048);
    memcpy(blob.data() + 2048, grid2xs, 4096);
    memcpy(blob.data() + 6144, grid2s, 8192);
    memcpy(blob.data() + 14336, grid3xxs, 1024);
    memcpy(blob.data() + 15360, grid3s, 2048);
    memcpy(blob.data() + 17408, signTable, 128);
    memcpy(blob.data() + 17536, nonLinear4, 16);
    memcpy(blob.data() + 17552, grid1s, 16384);
    uint64_t tablesOnGpu = grab(blob.size());
    if(!tablesOnGpu || cudaLink().copyUp(tablesOnGpu, blob.data(), blob.size()) != 0) return false;
    tables = {tablesOnGpu, tablesOnGpu + 2048, tablesOnGpu + 6144, tablesOnGpu + 14336, tablesOnGpu + 15360, tablesOnGpu + 17408, tablesOnGpu + 17536, tablesOnGpu + 17552};

    for(auto& item : wanted) denseBytes += (item.first->bytes + 255) / 256 * 256;
    for(auto& item : widened) denseBytes += (item.first->elements * 4 + 255) / 256 * 256;
    const char* rowsAsked = getenv("SNEO_LFM_ROWS");
    chunk = rowsAsked ? std::max(32, atoi(rowsAsked)) / 32 * 32 : 256;
    uint64_t rowsMost = (uint64_t)chunk, width = (uint64_t)shape.hidden, ffnWidth = (uint64_t)shape.ffnWidth;
    int attentionLayers = 0, convLayers = 0;
    for(const LfmLayer& layer : lfmLayers) (layer.attention ? attentionLayers : convLayers)++;
    uint64_t perToken = (uint64_t)attentionLayers * shape.kvHeads * 128 * 4 * 2;
    uint64_t widest = std::max<uint64_t>(3 * width, ffnWidth);
    uint64_t bufferBytes = rowsMost * 4 * (width * 4 + widest * 3 + (uint64_t)shape.heads * 128 * 2 + shape.kvHeads * 128 * 2 + shape.heads) + (uint64_t)shape.vocab * 4 + (uint64_t)convLayers * 6 * width * 4 + rowsMost * widest * 2 * 2;
    uint64_t alignedBytes = 0;
    for(auto& item : wanted) alignedBytes += item.first->type == 8 ? item.first->bytes + 512 : 0;
    uint64_t fixedBytes = denseBytes + alignedBytes + bufferBytes + (600ULL << 20);
    if(fixedBytes >= startFree){
        problem = "lfm3 needs " + std::to_string((fixedBytes >> 20) + 1) + " MB of video memory before any context and " + std::to_string(startFree >> 20) + " MB are free";
        return false;
    }
    uint64_t room = (startFree - fixedBytes) / perToken;
    if((uint64_t)contextLimit > room){
        int fitted = (int)(room / 256 * 256);
        if(fitted < 4096){
            problem = "lfm3 fits only " + std::to_string(fitted) + " tokens of context in the free video memory";
            return false;
        }
        contextLimit = fitted;
    }

    loadSay("Copying the model to the gpu");
    uint64_t arena = grab(denseBytes + 256);
    if(!arena) return false;
    uint64_t used = 0;
    std::vector<std::array<uint64_t, 4>> reads;
    for(auto& item : wanted){
        *item.second = arena + used;
        reads.push_back({item.first->file, item.first->offset, item.first->bytes, arena + used});
        used += (item.first->bytes + 255) / 256 * 256;
    }
    if(!fetchAll(reads)) return false;
    auto alignQ8 = [&](const GpuMatrix& source, InkQ8& aligned){
        if(source.type != 8) return;
        aligned.rows = source.rows;
        aligned.cols = source.cols;
        aligned.values = grab((uint64_t)source.rows * source.cols);
        aligned.scales = grab((uint64_t)source.rows * (source.cols / 32) * 2);
        if(!aligned.values || !aligned.scales) return;
        go("inkSplitQ8", (unsigned int)(((uint64_t)source.rows * (source.cols / 32) + 7) / 8), 1, 32, 8, source.data, source.stride, aligned.values, aligned.scales, source.rows, source.cols);
    };
    alignQ8(head, buffers.headFast);
    for(LfmLayer& layer : lfmLayers){
        alignQ8(layer.convIn, layer.convInFast);
        alignQ8(layer.convOut, layer.convOutFast);
        alignQ8(layer.query, layer.queryFast);
        alignQ8(layer.keys, layer.keysFast);
        alignQ8(layer.values, layer.valuesFast);
        alignQ8(layer.gate, layer.gateFast);
        alignQ8(layer.output, layer.outputFast);
        alignQ8(layer.ffnGate, layer.ffnGateFast);
        alignQ8(layer.ffnUp, layer.ffnUpFast);
        alignQ8(layer.ffnDown, layer.ffnDownFast);
    }
    if(!problem.empty() || waitStream() != 0) return false;
    for(auto& item : widened){
        const TensorInfo* tensor = item.first;
        int cols = (int)tensor->dims[0];
        uint64_t rows = tensor->elements / cols;
        uint64_t stride = rowBytes(tensor->type, cols);
        std::vector<float> full((size_t)tensor->elements);
        for(uint64_t r = 0; r < rows; r++) dequantRow(tensor->type, host(tensor) + r * stride, full.data() + r * cols, cols);
        *item.second = arena + used;
        if(cudaLink().copyUp(arena + used, full.data(), full.size() * 4) != 0){
            problem = "cannot copy " + tensor->name + " to the gpu";
            return false;
        }
        used += (full.size() * 4 + 255) / 256 * 256;
    }

    for(LfmLayer& layer : lfmLayers){
        if(layer.attention){
            layer.keyCache = grab((uint64_t)contextLimit * shape.kvHeads * 128 * 4);
            layer.valueCache = grab((uint64_t)contextLimit * shape.kvHeads * 128 * 4);
            cacheBytes += (uint64_t)contextLimit * shape.kvHeads * 128 * 8;
        } else layer.convState = grab(6 * width * 4);
    }
    buffers.hidden = grab(rowsMost * width * 4);
    buffers.normed = grab(rowsMost * width * 4);
    buffers.projected = grab(rowsMost * width * 4);
    buffers.wide = grab(rowsMost * widest * 4);
    buffers.middle = grab(rowsMost * widest * 4);
    buffers.upper = grab(rowsMost * widest * 4);
    buffers.queries = grab(rowsMost * shape.heads * 128 * 4);
    buffers.attended = grab(rowsMost * shape.heads * 128 * 4);
    buffers.keys = grab(rowsMost * shape.kvHeads * 128 * 4);
    buffers.values = grab(rowsMost * shape.kvHeads * 128 * 4);
    buffers.gates = grab(rowsMost * shape.heads * 4);
    buffers.positions = grab(rowsMost * 4);
    buffers.lastRow = grab(width * 4);
    buffers.vocabRow = grab((uint64_t)shape.vocab * 4);
    buffers.scratch = grab(256ULL * shape.kvHeads * 4 * 130 * 4);
    splitScratch = grab(4ULL << 20);
    for(int slot = 0; slot < 2; slot++){
        PackedInput* packed = &packs[slot];
        int capacity = (int)((rowsMost * widest + 255) / 256 * 256);
        if(cudaLink().alloc(&packed->values, capacity) != 0 || cudaLink().alloc(&packed->scales, capacity / 8) != 0 || cudaLink().alloc(&packed->sums, capacity / 8) != 0){
            problem = "out of video memory for packed inputs";
            return false;
        }
        packed->capacity = capacity;
    }
    buffers.hostEmbed = (float*)shared(rowsMost * width * 4, buffers.mappedEmbed);
    buffers.hostLogits = (float*)shared((uint64_t)shape.vocab * 4, buffers.mappedLogits);
    void* hostPos = nullptr;
    if(cudaLink().hostAlloc(&hostPos, (size_t)(rowsMost * 4), 0) == 0){
        pinned.push_back(hostPos);
        buffers.hostPositions = (int*)hostPos;
    }
    if(!problem.empty() || !buffers.hostEmbed || !buffers.hostLogits || !buffers.hostPositions){
        if(problem.empty()) problem = "cannot pin host memory for lfm3";
        return false;
    }
    if(queue.streamCreate(&stream, 0) != 0){
        problem = "cannot create a cuda stream";
        return false;
    }
    buffers.saved.assign(4, std::vector<uint8_t>());
    buffers.savedTokens.assign(4, 0);
    size_t nowFree = 0, nowTotal = 0;
    cudaLink().info(&nowFree, &nowTotal);
    vramHeld = startFree > nowFree ? startFree - nowFree : 0;
    residentBytes = 0;
    residentExperts = 0;
    pool.start(std::max(0, threads - 1));
    profile = getenv("SNEO_LFM_PROFILE") != nullptr;
    std::cout << "lfm3: " << shape.layers << " layers (" << attentionLayers << " attention, " << convLayers << " short convolution), context " << contextLimit << ", " << (nowFree >> 20) << " MB left" << std::endl;
    ready = true;
    reset();
    return true;
}

inline void GpuModel::lfmReset() {
    if(!ready || !useCuda()) return;
    for(LfmLayer& layer : lfmLayers) if(layer.convState) cudaLink().memset(layer.convState, 0, 6ULL * lfmShape.hidden * 4);
}

inline bool GpuModel::moveLfm(int slot, bool keep) {
    LfmBuffers& buffers = lfmBuffers;
    if(!ready || slot < 0 || slot >= 4 || !useCuda()) return false;
    uint64_t stateBytes = 6ULL * lfmShape.hidden * 4;
    uint64_t total = 0;
    for(LfmLayer& layer : lfmLayers) total += layer.convState ? stateBytes : 0;
    if(waitStream() != 0) return false;
    std::vector<uint8_t>& copy = buffers.saved[slot];
    if(keep){
        copy.resize((size_t)total);
        uint64_t offset = 0;
        for(LfmLayer& layer : lfmLayers){
            if(!layer.convState) continue;
            if(cudaLink().copyDown(copy.data() + offset, layer.convState, (size_t)stateBytes) != 0) return false;
            offset += stateBytes;
        }
        buffers.savedTokens[slot] = tokens.size();
        savedTokens[slot] = tokens.size();
        return true;
    }
    if(copy.size() != total || buffers.savedTokens[slot] > tokens.size()) return false;
    uint64_t offset = 0;
    for(LfmLayer& layer : lfmLayers){
        if(!layer.convState) continue;
        if(cudaLink().copyUp(layer.convState, copy.data() + offset, (size_t)stateBytes) != 0) return false;
        offset += stateBytes;
    }
    tokens.resize(buffers.savedTokens[slot]);
    return true;
}

inline bool GpuModel::lfmChunk(const int* ids, const int* positions, int rows, bool last) {
    LfmShape& shape = lfmShape;
    LfmBuffers& buffers = lfmBuffers;
    CudaQueue& queue = cudaQueue();
    int width = shape.hidden;
    auto blocks = [](uint64_t count){ return (unsigned int)((count + 255) / 256); };
    if(waitStream() != 0) failed = true;
    pool.run(rows, [&](int at){
        int token = ids[at];
        if(token < 0 || token >= embed.rows) token = 0;
        dequantRow(embed.type, embed.data + (uint64_t)token * embed.stride, buffers.hostEmbed + (size_t)at * width, width);
    });
    int newest = 0;
    for(int at = 0; at < rows; at++){
        buffers.hostPositions[at] = positions[at];
        newest = std::max(newest, positions[at]);
    }
    if(queue.copyUp(buffers.positions, buffers.hostPositions, (size_t)rows * 4, stream) != 0) failed = true;
    bool graphed = useGraphs && !profile && rows == 1;
    int reachLog = 8;
    if(graphed){
        while((1 << reachLog) < newest + 1 && (1 << reachLog) < contextLimit) reachLog++;
        newest = std::min(1 << reachLog, contextLimit) - 1;
    }
    float scale = 1.0f / sqrtf(128.0f);
    auto many = [&](const std::vector<std::pair<const GpuMatrix*, const InkQ8*>>& list, const std::vector<uint64_t>& outputs, uint64_t input){
        bool aligned = rows <= 4;
        for(const auto& item : list) aligned = aligned && item.second->values;
        if(!aligned){
            std::vector<std::pair<const GpuMatrix*, uint64_t>> plainList;
            for(size_t at = 0; at < list.size(); at++) plainList.push_back({list[at].first, outputs[at]});
            hyProjectSame(plainList, input, rows);
            return;
        }
        hyPack(input, rows * list[0].second->cols, 0);
        InkQ8 none;
        const InkQ8* slots[6] = {&none, &none, &none, &none, &none, &none};
        uint64_t into[6] = {0, 0, 0, 0, 0, 0};
        int total = 0;
        for(size_t at = 0; at < list.size(); at++){
            slots[at] = list[at].second;
            into[at] = outputs[at];
            total += list[at].second->rows;
        }
        go("inkRowsQ8", (unsigned int)((total + 15) / 16), (unsigned int)rows, 128, 1, slots[0]->values, slots[0]->scales, slots[0]->rows, into[0], slots[1]->values, slots[1]->scales, slots[1]->rows, into[1], slots[2]->values, slots[2]->scales, slots[2]->rows, into[2], slots[3]->values, slots[3]->scales, slots[3]->rows, into[3], slots[4]->values, slots[4]->scales, slots[4]->rows, into[4], slots[5]->values, slots[5]->scales, slots[5]->rows, into[5], packs[0].values, packs[0].scales, list[0].second->cols, rows);
    };
    auto work = [&]{
        go("lfmCopy", blocks((uint64_t)rows * width), 1, 256, 1, buffers.mappedEmbed, buffers.hidden, rows * width);
        for(LfmLayer& layer : lfmLayers){
            if(failed) break;
            go("lfmNorm", (unsigned int)rows, 1, 512, 1, buffers.hidden, layer.norm, buffers.normed, width, shape.epsilon, 0);
            if(layer.attention){
                many({{&layer.query, &layer.queryFast}, {&layer.keys, &layer.keysFast}, {&layer.values, &layer.valuesFast}, {&layer.gate, &layer.gateFast}}, {buffers.queries, buffers.keys, buffers.values, buffers.gates}, buffers.normed);
                go("lfmHeads", (unsigned int)rows, (unsigned int)(shape.heads + shape.kvHeads), 128, 1, buffers.queries, buffers.keys, buffers.values, layer.queryNorm, layer.keyNorm, layer.keyCache, layer.valueCache, buffers.positions, shape.heads, shape.kvHeads, layer.sliding ? shape.thetaSliding : shape.theta, layer.sliding ? 64 : shape.fullPairs, shape.epsilon);
                int reach = layer.sliding ? std::min(shape.window, newest + 1) : newest + 1;
                int splits = std::max(1, std::min({32, (reach + 63) / 64, 256 / rows}));
                int span = (reach + splits - 1) / splits;
                go("lfmAttendPart", (unsigned int)rows, (unsigned int)(shape.kvHeads * splits), 128, 1, buffers.queries, layer.keyCache, layer.valueCache, buffers.positions, buffers.scratch, shape.heads, shape.kvHeads, layer.sliding ? shape.window : 0, scale, span, splits);
                go("lfmAttendMerge", (unsigned int)rows, (unsigned int)shape.heads, 128, 1, buffers.scratch, buffers.gates, buffers.attended, shape.heads, shape.kvHeads, splits);
                many({{&layer.output, &layer.outputFast}}, {buffers.projected}, buffers.attended);
            } else {
                many({{&layer.convIn, &layer.convInFast}}, {buffers.wide}, buffers.normed);
                go("lfmConv", (unsigned int)((width + 127) / 128), 1, 128, 1, buffers.wide, layer.convWeight, layer.convState, buffers.middle, rows, width);
                many({{&layer.convOut, &layer.convOutFast}}, {buffers.projected}, buffers.middle);
            }
            go("lfmNorm", (unsigned int)rows, 1, 512, 1, buffers.projected, layer.postNorm, buffers.hidden, width, shape.epsilon, 1);
            go("lfmNorm", (unsigned int)rows, 1, 512, 1, buffers.hidden, layer.ffnNorm, buffers.normed, width, shape.epsilon, 0);
            many({{&layer.ffnGate, &layer.ffnGateFast}, {&layer.ffnUp, &layer.ffnUpFast}}, {buffers.wide, buffers.upper}, buffers.normed);
            go("lfmSwiGlu", blocks((uint64_t)rows * shape.ffnWidth), 1, 256, 1, buffers.wide, buffers.upper, buffers.middle, rows * shape.ffnWidth);
            many({{&layer.ffnDown, &layer.ffnDownFast}}, {buffers.projected}, buffers.middle);
            go("lfmNorm", (unsigned int)rows, 1, 512, 1, buffers.projected, layer.postFfnNorm, buffers.hidden, width, shape.epsilon, 1);
        }
        if(!last || failed) return;
        go("lfmNorm", 1, 1, 512, 1, buffers.hidden + 4ULL * (rows - 1) * width, buffers.outNorm, buffers.lastRow, width, shape.epsilon, 0);
        if(buffers.headFast.values){
            uint64_t none = 0;
            hyPack(buffers.lastRow, width, 0);
            go("inkRowsQ8", (unsigned int)((buffers.headFast.rows + 15) / 16), 1, 128, 1, buffers.headFast.values, buffers.headFast.scales, buffers.headFast.rows, buffers.vocabRow, none, none, 0, none, none, none, 0, none, none, none, 0, none, none, none, 0, none, none, none, 0, none, packs[0].values, packs[0].scales, buffers.headFast.cols, 1);
        } else hyProject(head, buffers.lastRow, buffers.vocabRow, 1);
        if(shortlist > 0) go("shortRows", 1, 1, 512, 1, buffers.vocabRow, shape.vocab, shortlist, buffers.mappedLogits);
        else go("lfmCopy", blocks(shape.vocab), 1, 256, 1, buffers.vocabRow, buffers.mappedLogits, shape.vocab);
    };
    if(!graphed || failed){
        work();
        return !failed;
    }
    int key = (reachLog * 2 + (last ? 1 : 0)) * 65536 + std::min(std::max(shortlist, 0), 65535);
    if(!graphless.count(key) && replay(tokenGraphs[key], work)) return !failed;
    if(graphless.insert(key).second && !graphProblem.empty()) std::cout << "lfm3: one row runs without a graph: " << graphProblem << std::endl;
    work();
    return !failed;
}

inline std::vector<float> GpuModel::forwardLfm(const std::vector<int>& ids, const std::vector<int>& positions) {
    std::vector<float> logits;
    LfmShape& shape = lfmShape;
    LfmBuffers& buffers = lfmBuffers;
    if(!ready || ids.empty() || ids.size() != positions.size()) return logits;
    for(int blockKey : positions){
        if(blockKey < 0 || blockKey >= contextLimit){
            problem = "position " + std::to_string(blockKey) + " is past the context limit of " + std::to_string(contextLimit);
            return logits;
        }
    }
    if(!useCuda()){
        problem = "cuda context is not available";
        return logits;
    }
    if(everyRow){
        problem = "lfm3 does not check drafted rows yet";
        return logits;
    }
    int start = positions[0];
    if(start != (int)tokens.size()){
        if(start != 0){
            problem = "lfm3 keeps a running state and can only continue at position " + std::to_string(tokens.size()) + ", not " + std::to_string(start);
            return logits;
        }
        tokens.clear();
        lfmReset();
    }
    failed = false;
    for(size_t offset = 0; offset < ids.size() && !failed && keepReading(offset);){
        int rows = (int)std::min(ids.size() - offset, (size_t)chunk);
        tokens.insert(tokens.end(), ids.begin() + offset, ids.begin() + offset + rows);
        lfmChunk(ids.data() + offset, positions.data() + offset, rows, offset + rows == ids.size());
        offset += rows;
    }
    int code = waitStream();
    if(stopGenerating && !failed){
        problem = "stopped";
        return logits;
    }
    if(failed || code != 0){
        problem = "gpu forward failed" + (code != 0 ? ", cuda error " + std::to_string(code) : "") + (launchProblem.empty() ? "" : ", " + launchProblem);
        launchProblem.clear();
        failed = false;
        return logits;
    }
    size_t width = shortlist > 0 ? 2 * (size_t)shortlist : (size_t)shape.vocab;
    logits.assign(buffers.hostLogits, buffers.hostLogits + width);
    static const char* dump = getenv("SNEO_LFM_DUMP");
    if(dump && ids.size() > 1 && positions[0] == 0){
        std::vector<float> all(shape.vocab);
        FILE* out = fopen(dump, "wb");
        if(out && cudaLink().copyDown(all.data(), buffers.vocabRow, all.size() * 4) == 0){
            int count = (int)ids.size();
            fwrite(&count, 4, 1, out);
            fwrite(ids.data(), 4, ids.size(), out);
            fwrite(all.data(), 4, all.size(), out);
        }
        if(out) fclose(out);
    }
    for(size_t offset = 0; offset < markUsed; offset++){
        float spent = 0;
        cudaQueue().eventElapsed(&spent, marks[offset].second.first, marks[offset].second.second);
        kernelMs[marks[offset].first] += spent;
        kernelCalls[marks[offset].first]++;
    }
    markUsed = 0;
    static int profiled = 0;
    if(profile && (++profiled % 64 == 0 || ids.size() > 1)){
        std::vector<std::pair<double, std::string>> ranked;
        for(auto& kernel : kernelMs) ranked.push_back({kernel.second, kernel.first});
        std::sort(ranked.rbegin(), ranked.rend());
        double spentAll = 0;
        for(auto& kernel : ranked) spentAll += kernel.first;
        std::cout << "lfm3 kernels over " << (ids.size() > 1 ? 1 : 64) << " calls with " << ids.size() << " rows, " << (int)spentAll << " ms in all:";
        for(size_t offset = 0; offset < ranked.size() && offset < 16; offset++) std::cout << " | " << ranked[offset].second << " " << (int)ranked[offset].first << " ms x" << kernelCalls[ranked[offset].second];
        std::cout << std::endl;
        kernelMs.clear();
        kernelCalls.clear();
    }
    return logits;
}
