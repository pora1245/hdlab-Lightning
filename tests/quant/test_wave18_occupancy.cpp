// SPDX-License-Identifier: Apache-2.0
// Standalone host calculator. No CUDA runtime or driver is linked.
#include <cuda_occupancy.h>
#include <cstdio>
#include <cstdlib>

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const int regs=std::atoi(argv[1]),threads=std::atoi(argv[2]);
    const unsigned smem=std::atoi(argv[3]),dynamic=std::atoi(argv[4]);
    cudaOccDeviceProp sm{};
    sm.computeMajor=8;
    sm.computeMinor=0;
    sm.warpSize=32;
    sm.maxThreadsPerBlock=1024;
    sm.maxThreadsPerMultiprocessor=2048;
    sm.regsPerBlock=sm.regsPerMultiprocessor=65536;
    sm.sharedMemPerBlock=48*1024;
    sm.sharedMemPerMultiprocessor=164*1024;
    sm.sharedMemPerBlockOptin=163*1024;
    sm.reservedSharedMemPerBlock=1024;
    sm.numSms=1;
    cudaOccDeviceState state{};
    cudaOccFuncAttributes fn{};
    fn.numRegs=regs;
    fn.maxThreadsPerBlock=threads;
    fn.sharedSizeBytes=smem;
    fn.numBlockBarriers=1;
    if (dynamic) {
        fn.maxDynamicSharedSizeBytes=dynamic;
        fn.shmemLimitConfig=FUNC_SHMEM_LIMIT_OPTIN;
        state.carveoutConfig=SHAREDMEM_CARVEOUT_MAX_SHARED;
    }
    cudaOccResult r{};
    if (cudaOccMaxActiveBlocksPerMultiprocessor(&r,&sm,&fn,&state,threads,dynamic)!=CUDA_OCC_SUCCESS) return 2;
    std::printf("SM80 regs=%d threads=%d static=%u dynamic=%u alloc_smem=%zu regs_limit=%d smem_limit=%d CTA/SM=%d warps/SM=%d\n",
                regs,threads,smem,dynamic,r.allocatedSharedMemPerBlock,r.blockLimitRegs,
                r.blockLimitSharedMem,r.activeBlocksPerMultiprocessor,r.activeBlocksPerMultiprocessor*threads/32);
    return r.activeBlocksPerMultiprocessor*threads<512;
}
