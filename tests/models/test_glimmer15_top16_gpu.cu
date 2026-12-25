#include "models/muse_glimmer15/glimmer15_dflash2.cuh"
#include "../core/check.hpp"
#include <random>

using namespace hdlab::glimmer15::dflash2;

template<class T> T* allocate(size_t n) {
    T* ptr;
    CHECK(cudaMallocManaged(&ptr,n*sizeof(T)) == cudaSuccess);
    return ptr;
}

int main() {
    constexpr unsigned rows = 20, vocab = 202048, count = rows*16;
    auto* logits = allocate<float>(rows*vocab);
    auto* tiles = allocate<DraftWinner>(rows*tile_count*16);
    auto* ids = allocate<int>(2*count);
    auto* vals = allocate<float>(2*count);
    std::mt19937 rng(306000);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream)==cudaSuccess);
    CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal)==cudaSuccess);
    dflash2_topk_tiles<false><<<dim3(tile_count,rows),512,0,stream>>>(logits,tiles,nullptr,nullptr);
    dflash2_topk_tiles<true><<<dim3(1,rows),128,0,stream>>>(nullptr,tiles,ids,vals);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamEndCapture(stream,&graph)==cudaSuccess);
    CHECK(cudaGraphInstantiate(&exec,graph,0)==cudaSuccess);
    for (unsigned b=0;b<50;++b) {
        for (unsigned r=0;r<rows;++r) for (unsigned i=0;i<vocab;++i) {
            unsigned x = rng();
            float v = float(int(x))*0x1p-27f;
            switch (r) {
                case 0: v = NAN; break;
                case 1: v = (i&1) ? -0.f : 0.f; break;
                case 2: v = x%17; break;
                case 3: v = x%11 ? -INFINITY : -1e30f; break;
                case 4: v = i%2048 ? NAN : INFINITY; break;
                case 5: v = i>=vocab-7 ? 1.f : -INFINITY; break;
                case 6: v = i<16 ? 99.f : v; break;
                case 7: v = x%2 ? NAN : v; break;
                case 8: v = float(i); break;
                case 9: v = -float(i); break;
            }
            logits[r*vocab+i] = v;
        }
        dflash2_topk_kernel<<<rows,512,0,stream>>>(logits,ids+count,vals+count,rows,vocab,16);
        CHECK(cudaGraphLaunch(exec,stream)==cudaSuccess);
        CHECK(cudaStreamSynchronize(stream)==cudaSuccess);
        CHECK(!memcmp(ids,ids+count,count*sizeof(int)));
        CHECK(!memcmp(vals,vals+count,count*sizeof(float)));
    }
    CHECK(cudaGraphExecDestroy(exec)==cudaSuccess);
    CHECK(cudaGraphDestroy(graph)==cudaSuccess);
    CHECK(cudaStreamDestroy(stream)==cudaSuccess);
    CHECK(cudaFree(ids)==cudaSuccess);
    CHECK(cudaFree(vals)==cudaSuccess);
    CHECK(cudaFree(tiles)==cudaSuccess);
    CHECK(cudaFree(logits)==cudaSuccess);
    puts("1000 rows, 16000 IDs and scores bit-identical");
}
