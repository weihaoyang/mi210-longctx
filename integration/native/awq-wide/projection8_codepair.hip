#include <cstdint>
#include <type_traits>
#include <hip/hip_runtime.h>

using Half = _Float16;
using Half2 = Half __attribute__((ext_vector_type(2)));
using Half4 = Half __attribute__((ext_vector_type(4)));
using Half8 = Half __attribute__((ext_vector_type(8)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Word2 = uint32_t __attribute__((ext_vector_type(2)));
using Word4 = uint32_t __attribute__((ext_vector_type(4)));
using Resource = __amdgpu_buffer_rsrc_t;

__device__ __forceinline__ Resource resource(const void* ptr) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(ptr), 0, 0xffffffffu, 0x00020000u);
}

template<class T, int Mode>
__device__ __forceinline__ T fetch(const void* ptr, Resource r, uint32_t byte_offset) {
    if constexpr (Mode == 1 || Mode == 2) {
        constexpr int cache = Mode == 1 ? 0 : 1;
        if constexpr (sizeof(T) == 16)
            return __builtin_bit_cast(T, __builtin_amdgcn_raw_buffer_load_b128(r, byte_offset, 0, cache));
        if constexpr (sizeof(T) == 8)
            return __builtin_bit_cast(T, __builtin_amdgcn_raw_buffer_load_b64(r, byte_offset, 0, cache));
        if constexpr (sizeof(T) == 4)
            return __builtin_bit_cast(T, __builtin_amdgcn_raw_buffer_load_b32(r, byte_offset, 0, cache));
    } else {
        const auto* addr = reinterpret_cast<const T*>(static_cast<const uint8_t*>(ptr)+byte_offset);
        if constexpr (Mode == 3)
            return __builtin_nontemporal_load(addr);
        return *addr;
    }
}

template<int Splits>
struct Packet {
    using Words = std::conditional_t<Splits == 1, Word4, Word2>;
    Words weight;
    uint32_t metadata;
    Half8 activation[4/Splits];
};

template<int Splits, int Mode, bool PrefetchA, int K, int N>
__device__ __forceinline__ Packet<Splits> load_packet(
    const Half8* x, const uint32_t* w,const uint32_t* m,
    Resource rw, Resource rm, Resource rx, int group,int tile,
    int lane,int act_lane,int split) {
    const unsigned packet = group*(N/16)+tile;
    const unsigned weight = (packet*256+lane*4+(Splits==2?split*2:0))*4;
    const unsigned meta = (group*N+tile*16+(lane%16))*4;
    Packet<Splits> p;
    p.weight = fetch<typename Packet<Splits>::Words,Mode>(w,rw,weight);
    p.metadata = fetch<uint32_t,(Mode==3?0:Mode)>(m,rm,meta);
    if constexpr (PrefetchA) {
        #pragma unroll
        for (int s=0;s<4/Splits;++s) {
            const unsigned offset=(group*128+(s+split*(4/Splits))*32+act_lane)*16;
            p.activation[s]=fetch<Half8,(Mode==3||Mode==2?0:Mode)>(x,rx,offset);
        }
    }
    return p;
}

template<int Splits,bool PrefetchA,int Mode,bool PairedCodes=false>
__device__ __forceinline__ Float4 product(
    const Half8* __restrict__ x, Resource rx, const Packet<Splits>& p, Float4 acc,
    int group,int lane,int split) {
    const Half scale=__builtin_bit_cast(Half,static_cast<uint16_t>(p.metadata));
    const uint32_t zero_bits=p.metadata>>16;
    const Half2 scaled{scale,scale};
    const Half2 zero=__builtin_bit_cast(Half2,zero_bits|(zero_bits<<16));
    #pragma unroll
    for (int s=0;s<4/Splits;++s) {
        Half8 a;
        if constexpr (PrefetchA)
            a=p.activation[s];
        else
            a=fetch<Half8,(Mode==3||Mode==2?0:Mode)>(x,rx,(group*128+(s+split*(4/Splits))*32+lane)*16);
        #pragma unroll
        for (int j=0;j<2;++j) {
            const uint32_t bits=p.weight[s]>>(j*(Splits==1||PairedCodes?8:16));
            uint32_t low,high;
            if constexpr (Splits==1||PairedCodes) {
                low=(bits&0x000f000fu)|0x64006400u;
                high=((bits>>4)&0x000f000fu)|0x64006400u;
            } else {
                low=(bits&15u)|((bits&240u)<<12)|0x64006400u;
                high=((bits>>8)&15u)|((bits&61440u)<<4)|0x64006400u;
            }
            const auto b0=(__builtin_bit_cast(Half2,low)-zero)*scaled;
            const auto b1=(__builtin_bit_cast(Half2,high)-zero)*scaled;
            const Half4 wa{b0[0],b0[1],b1[0],b1[1]};
            const Half4 xx{a[j*4],a[j*4+1],a[j*4+2],a[j*4+3]};
            acc=__builtin_amdgcn_mfma_f32_16x16x16f16(xx,wa,acc,0,0,0);
        }
    }
    return acc;
}

template<int K,int N,int Splits,int Tiles,int Ahead,int Mode,bool PrefetchA,bool PairedCodes=false>
__global__ void weight_stream(const Half8* __restrict__ x,
        const uint32_t* __restrict__ w,const uint32_t* __restrict__ m,Half* __restrict__ y) {
    const int wave=threadIdx.x/64;
    const int lane=threadIdx.x%64;
    const int split=wave%Splits;
    const int local=lane%16;
    const int chunk=lane/16;
    const int in=chunk*8+(local&7);
    const int column_group=wave/Splits;
    const int tile=blockIdx.x*Tiles+column_group;
    const Resource wx=resource(w);
    const Resource mx=resource(m);
    const Resource ax=resource(x);
    Float4 acc{};
    int group=0;
    for (;group+Ahead<=K/128;group+=Ahead) {
        Packet<Splits> values[Ahead];
        #pragma unroll
        for (int i=0;i<Ahead;++i)
            values[i]=load_packet<Splits,Mode,PrefetchA,K,N>(x,w,m,wx,mx,ax,group+i,tile,lane,in,split);
        #pragma unroll
        for (int i=0;i<Ahead;++i)
            acc=product<Splits,PrefetchA,Mode,PairedCodes>(x,ax,values[i],acc,group+i,in,split);
    }
    for (;group<K/128;++group) {
        const auto v=load_packet<Splits,Mode,PrefetchA,K,N>(x,w,m,wx,mx,ax,group,tile,lane,in,split);
        acc=product<Splits,PrefetchA,Mode,PairedCodes>(x,ax,v,acc,group,in,split);
    }
    __shared__ float partial[Splits==1?1:Tiles][8][16];
    if constexpr (Splits==2) {
        if (chunk<2 && split==1) {
            #pragma unroll
            for (int i=0;i<4;++i)
                partial[column_group][chunk*4+i][local]=acc[i];
        }
        __syncthreads();
    }
    if (chunk<2 && split==0) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int row=chunk*4+i;
            if constexpr (Splits==2)
                acc[i]+=partial[column_group][row][local];
            y[row*N+tile*16+local]=static_cast<Half>(acc[i]);
        }
    }
}

template<int K,int N,int S,int T,int A,int M,bool AP=false,bool PairedCodes=false>
int launch(const void* x,const void* w,const void* m,void* y,hipStream_t s) {
    hipLaunchKernelGGL((weight_stream<K,N,S,T,A,M,AP,PairedCodes>),dim3(N/(16*T)),dim3(T*S*64),0,s,
        static_cast<const Half8*>(x),static_cast<const uint32_t*>(w),static_cast<const uint32_t*>(m),static_cast<Half*>(y));
    return hipPeekAtLastError();
}

template<int K,int N,int S,int T,int A>
int select(int method,const void* x,const void* w,const void* m,void* y,hipStream_t s) {
    switch (method) {
        case 0: return launch<K,N,S,T,A,0>(x,w,m,y,s);
        case 1: return launch<K,N,S,T,A,1>(x,w,m,y,s);
        case 2: return launch<K,N,S,T,A,2>(x,w,m,y,s);
        case 3: return launch<K,N,S,T,A,3>(x,w,m,y,s);
        case 4: return launch<K,N,S,T,A,0,true>(x,w,m,y,s);
        case 5: return launch<K,N,S,T,A,1,true>(x,w,m,y,s);
        case 6: return launch<K,N,S,T,2,1,true>(x,w,m,y,s);
        case 7: return launch<K,N,S,2,2,1>(x,w,m,y,s);
        default: return hipErrorInvalidValue;
    }
}

#ifndef MI210_SINGLE_CODEPAIR
extern "C" int launch_stream(int method,int k,int n,const void* x,const void* w,const void* m,void* y,hipStream_t s) {
    if (!x||!w||!m||!y) return hipErrorInvalidValue;
    if (k==8704&&n==5120) return select<8704,5120,2,2,4>(method,x,w,m,y,s);
    if (k==5120&&n==7168) return select<5120,7168,1,1,2>(method,x,w,m,y,s);
    if (k==5120&&n==8192) return select<5120,8192,1,1,2>(method,x,w,m,y,s);
    if (k==3072&&n==5120) return select<3072,5120,1,1,2>(method,x,w,m,y,s);
    return hipErrorInvalidValue;
}
#endif
