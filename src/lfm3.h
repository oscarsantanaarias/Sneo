#pragma once
#include "ink.h"

struct LfmLayer {
    bool attention = false;
    bool sliding = false;
    GpuMatrix convIn, convOut, query, keys, values, gate, output, ffnGate, ffnUp, ffnDown;
    InkQ8 convInFast, convOutFast, queryFast, keysFast, valuesFast, gateFast, outputFast, ffnGateFast, ffnUpFast, ffnDownFast;
    uint64_t convWeight = 0, norm = 0, postNorm = 0, ffnNorm = 0, postFfnNorm = 0, queryNorm = 0, keyNorm = 0;
    uint64_t convState = 0, keyCache = 0, valueCache = 0;
};

struct LfmShape {
    int layers = 0, hidden = 0, heads = 0, kvHeads = 0, headDim = 128, ffnWidth = 0, vocab = 0, window = 256;
    float epsilon = 1e-5f, theta = 1e6f, thetaSliding = 1e4f;
    int fullPairs = 32;
};

struct LfmBuffers {
    uint64_t hidden = 0, normed = 0, wide = 0, middle = 0, projected = 0, queries = 0, keys = 0, values = 0, gates = 0, attended = 0, upper = 0;
    uint64_t positions = 0, lastRow = 0, vocabRow = 0, outNorm = 0, scratch = 0;
    InkQ8 headFast;
    float* hostEmbed = nullptr;
    float* hostLogits = nullptr;
    int* hostPositions = nullptr;
    uint64_t mappedEmbed = 0, mappedLogits = 0;
    std::vector<std::vector<uint8_t>> saved;
    std::vector<size_t> savedTokens;
};

const char* lfmKernelSource = R"(
extern "C" __global__ void lfmNorm(const float* source, const float* weight, float* target, int width, float epsilon, int addInto) {
    __shared__ float partial[32];
    const float* line = source + (size_t)blockIdx.x * width;
    float* into = target + (size_t)blockIdx.x * width;
    float sum = 0.0f;
    for(int index = threadIdx.x; index < width; index += blockDim.x) sum += line[index] * line[index];
    for(int step = 16; step > 0; step >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, step);
    if((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = sum;
    __syncthreads();
    if(threadIdx.x < 32){
        sum = threadIdx.x < (blockDim.x >> 5) ? partial[threadIdx.x] : 0.0f;
        for(int step = 16; step > 0; step >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, step);
        if(threadIdx.x == 0) partial[0] = sum;
    }
    __syncthreads();
    float scale = rsqrtf(partial[0] / width + epsilon);
    for(int index = threadIdx.x; index < width; index += blockDim.x){
        float value = line[index] * scale * weight[index];
        into[index] = addInto ? into[index] + value : value;
    }
}

extern "C" __global__ void lfmConv(const float* packed, const float* weight, float* state, float* target, int rows, int width) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if(channel >= width) return;
    float taps[7], history[6];
    for(int tap = 0; tap < 7; tap++) taps[tap] = weight[channel * 7 + tap];
    for(int tap = 0; tap < 6; tap++) history[tap] = state[tap * width + channel];
    for(int step = 0; step < rows; step++){
        const float* line = packed + (size_t)step * 3 * width;
        float mixed = line[channel] * line[2 * width + channel];
        float result = taps[6] * mixed;
        for(int tap = 0; tap < 6; tap++) result += taps[tap] * history[tap];
        for(int tap = 0; tap < 5; tap++) history[tap] = history[tap + 1];
        history[5] = mixed;
        target[(size_t)step * width + channel] = line[width + channel] * result;
    }
    for(int tap = 0; tap < 6; tap++) state[tap * width + channel] = history[tap];
}

extern "C" __global__ void lfmHeads(float* queries, float* keys, const float* values, const float* queryNorm, const float* keyNorm, float* keyCache, float* valueCache, const int* positions, int heads, int kvHeads, float theta, int pairs, float epsilon) {
    __shared__ float normed[128];
    __shared__ float partial[4];
    int line = blockIdx.x, head = blockIdx.y, dim = threadIdx.x;
    bool isKey = head >= heads;
    int kvHead = head - heads;
    float* vector = isKey ? keys + ((size_t)line * kvHeads + kvHead) * 128 : queries + ((size_t)line * heads + head) * 128;
    const float* weight = isKey ? keyNorm : queryNorm;
    float value = vector[dim];
    float sum = value * value;
    for(int step = 16; step > 0; step >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, step);
    if((dim & 31) == 0) partial[dim >> 5] = sum;
    __syncthreads();
    float scale = rsqrtf((partial[0] + partial[1] + partial[2] + partial[3]) / 128.0f + epsilon);
    normed[dim] = value * scale * weight[dim];
    __syncthreads();
    int place = positions[line];
    int pair = dim & 63;
    float angle = pair < pairs ? (float)place * (float)(1.0 / pow((double)theta, (double)(2 * pair) / 128.0)) : 0.0f;
    double sine, cosine;
    sincos((double)angle, &sine, &cosine);
    float rotated = dim < 64 ? normed[dim] * (float)cosine - normed[dim + 64] * (float)sine : normed[dim] * (float)cosine + normed[dim - 64] * (float)sine;
    vector[dim] = rotated;
    if(!isKey) return;
    size_t slot = ((size_t)place * kvHeads + kvHead) * 128 + dim;
    keyCache[slot] = rotated;
    valueCache[slot] = values[((size_t)line * kvHeads + kvHead) * 128 + dim];
}

extern "C" __global__ void lfmAttendPart(const float* queries, const float* keyCache, const float* valueCache, const int* positions, float* scratch, int heads, int kvHeads, int window, float scale, int span, int splits) {
    __shared__ float warpMost[4][4], warpTotal[4][4];
    __shared__ float4 warpSum[4][4][32];
    int line = blockIdx.x, kvHead = blockIdx.y / splits, split = blockIdx.y % splits;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int group = heads / kvHeads;
    int place = positions[line];
    int lowest = window > 0 ? max(0, place - window + 1) : 0;
    int first = lowest + split * span;
    int final = min(place, first + span - 1);
    float4 query[4], sum[4];
    float most[4], total[4];
    for(int head = 0; head < 4; head++){
        query[head] = head < group ? ((const float4*)(queries + ((size_t)line * heads + kvHead * group + head) * 128))[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sum[head] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        most[head] = -1e30f;
        total[head] = 0.0f;
    }
    for(int past = first + warp; past <= final; past += 4){
        float4 keyPart = ((const float4*)(keyCache + ((size_t)past * kvHeads + kvHead) * 128))[lane];
        float4 valuePart = ((const float4*)(valueCache + ((size_t)past * kvHeads + kvHead) * 128))[lane];
        for(int head = 0; head < group; head++){
            float product = query[head].x * keyPart.x + query[head].y * keyPart.y + query[head].z * keyPart.z + query[head].w * keyPart.w;
            for(int step = 16; step > 0; step >>= 1) product += __shfl_xor_sync(0xffffffff, product, step);
            float score = product * scale;
            float highest = fmaxf(most[head], score);
            float shrink = __expf(most[head] - highest);
            float weight = __expf(score - highest);
            total[head] = total[head] * shrink + weight;
            sum[head].x = sum[head].x * shrink + weight * valuePart.x;
            sum[head].y = sum[head].y * shrink + weight * valuePart.y;
            sum[head].z = sum[head].z * shrink + weight * valuePart.z;
            sum[head].w = sum[head].w * shrink + weight * valuePart.w;
            most[head] = highest;
        }
    }
    for(int head = 0; head < group; head++){
        warpSum[warp][head][lane] = sum[head];
        if(lane == 0){
            warpMost[warp][head] = most[head];
            warpTotal[warp][head] = total[head];
        }
    }
    __syncthreads();
    int dim = threadIdx.x;
    for(int head = 0; head < group; head++){
        float highest = fmaxf(fmaxf(warpMost[0][head], warpMost[1][head]), fmaxf(warpMost[2][head], warpMost[3][head]));
        float merged = 0.0f, mass = 0.0f;
        for(int from = 0; from < 4; from++){
            float weight = __expf(warpMost[from][head] - highest);
            mass += warpTotal[from][head] * weight;
            merged += ((const float*)&warpSum[from][head][dim >> 2])[dim & 3] * weight;
        }
        float* slot = scratch + ((((size_t)line * kvHeads + kvHead) * splits + split) * 4 + head) * 130;
        if(dim == 0){
            slot[0] = highest;
            slot[1] = mass;
        }
        slot[2 + dim] = merged;
    }
}

extern "C" __global__ void lfmAttendMerge(const float* scratch, const float* gates, float* target, int heads, int kvHeads, int splits) {
    int line = blockIdx.x, head = blockIdx.y, dim = threadIdx.x;
    int group = heads / kvHeads;
    int kvHead = head / group, inGroup = head % group;
    const float* base = scratch + (((size_t)line * kvHeads + kvHead) * splits * 4 + inGroup) * 130;
    float highest = -1e30f;
    for(int split = 0; split < splits; split++) highest = fmaxf(highest, base[(size_t)split * 4 * 130]);
    float merged = 0.0f, mass = 0.0f;
    for(int split = 0; split < splits; split++){
        const float* slot = base + (size_t)split * 4 * 130;
        float weight = __expf(slot[0] - highest);
        mass += slot[1] * weight;
        merged += slot[2 + dim] * weight;
    }
    float open = 1.0f / (1.0f + __expf(-gates[(size_t)line * heads + head]));
    target[((size_t)line * heads + head) * 128 + dim] = merged / mass * open;
}

extern "C" __global__ void lfmSwiGlu(const float* gateRows, const float* upRows, float* target, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count) return;
    float gated = gateRows[index];
    target[index] = gated / (1.0f + expf(-gated)) * upRows[index];
}

extern "C" __global__ void lfmCopy(const float* source, float* target, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index < count) target[index] = source[index];
}
)";
