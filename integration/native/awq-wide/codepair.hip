#define MI210_SINGLE_CODEPAIR
#include "projection8_codepair.hip"

constexpr int K=8704, N=5120, Count=K*N/8;

__global__ void pair_codes(const uint32_t* __restrict__ original,uint32_t* __restrict__ paired) {
    const int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if (idx>=Count) return;
    const uint32_t w=original[idx];
    paired[idx]=(w&0xf000000fu)|((w&0x000000f0u)<<12)|((w&0x00000f00u)>>4)
        |((w&0x0000f000u)<<8)|((w&0x000f0000u)>>8)|((w&0x00f00000u)<<4)
        |((w&0x0f000000u)>>12);
}

extern "C" int mi210_awq_pack_codes(const void* old,void* packed,hipStream_t stream) {
    if (!old||!packed||old==packed) return hipErrorInvalidValue;
    hipLaunchKernelGGL(pair_codes,dim3((Count+255)/256),dim3(256),0,stream,
        static_cast<const uint32_t*>(old),static_cast<uint32_t*>(packed));
    return hipPeekAtLastError();
}

extern "C" int mi210_awq_down_codes(const void* x,const void* w,const void* m,void* y,
                                   hipStream_t stream) {
    if(!x||!w||!m||!y) return hipErrorInvalidValue;
    return launch<K,N,2,2,2,1,true,true>(x,w,m,y,stream);
}
