#include <cstdint>
#include <type_traits>
#include <hip/hip_runtime.h>

using Half = _Float16;
using Half2 = Half __attribute__((ext_vector_type(2)));
using Half4 = Half __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Word2 = uint32_t __attribute__((ext_vector_type(2)));
using Word4 = uint32_t __attribute__((ext_vector_type(4)));
using Activation = Half __attribute__((ext_vector_type(8)));

template<int Splits>
struct Packet {
    using Weights = std::conditional_t<Splits == 1, Word4, Word2>;
    Weights weight;
    Half2 scale;
    Half2 zero;
};

template<int Splits, int Layout>
__device__ __forceinline__ Packet<Splits> fetch(
    const uint32_t* __restrict__ weights, const uint32_t* __restrict__ metadata,
    int group, int groups, int tile, int local, int lane, int n, int band, int split) {
    int packet;
    if constexpr (Layout==0) packet=group*(n/16)+tile;
    else packet=((tile/band*groups+group)*band+tile%band);
    const int stride = Layout == 2 ? 272 : 256;
    const auto* data = weights + packet * stride;
    using Words = typename Packet<Splits>::Weights;
    const int lane_offset = (Splits == 1 || Layout == 0)
        ? lane * 4 + (Splits == 2 ? split * 2 : 0)
        : (split * 64 + lane) * 2;
    const Words encoded = *reinterpret_cast<const Words*>(data + lane_offset);
    uint32_t bits;
    if constexpr (Layout == 2) {
        bits = data[256 + local];
    } else if constexpr (Layout == 1) {
        bits = metadata[packet * 16 + local];
    } else {
        bits = metadata[group * n + tile * 16 + local];
    }
    const Half s = __builtin_bit_cast(Half, static_cast<uint16_t>(bits));
    const uint32_t z = bits >> 16;
    return {encoded, Half2{s,s}, __builtin_bit_cast(Half2, z | (z << 16))};
}

template<int Splits, bool HalfPairs>
__device__ __forceinline__ Float4 product(
    const Activation* __restrict__ x, const Packet<Splits>& p, Float4 acc,
    int group, int input_lane, int split, int input_rows) {
    constexpr int part = 8 / Splits;
    #pragma unroll
    for (int stripe = 0; stripe < part / 2; ++stripe) {
        const auto act = x[(group * 16 + (stripe + split * (part / 2)) * 4) * input_rows + input_lane];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t code = p.weight[stripe] >> (i * (HalfPairs ? 8 : 16));
            uint32_t lo, hi;
            if constexpr (HalfPairs) {
                lo = (code & 0x000f000fu) | 0x64006400u;
                hi = ((code >> 4) & 0x000f000fu) | 0x64006400u;
            } else {
                lo = (code & 15u) | ((code & 240u) << 12) | 0x64006400u;
                hi = ((code >> 8) & 15u) | ((code & 61440u) << 4) | 0x64006400u;
            }
            const Half2 w0 = (__builtin_bit_cast(Half2, lo) - p.zero) * p.scale;
            const Half2 w1 = (__builtin_bit_cast(Half2, hi) - p.zero) * p.scale;
            const Half4 b{w0[0],w0[1],w1[0],w1[1]};
            const Half4 a{act[i*4],act[i*4+1],act[i*4+2],act[i*4+3]};
            acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a,b,acc,0,0,0);
        }
    }
    return acc;
}

template<int Splits, int Tiles, int Layout, int Prefetch>
__global__ void awq_striped_projection(
    const Activation* __restrict__ x, const uint32_t* __restrict__ weights,
    const uint32_t* __restrict__ metadata, Half* __restrict__ y, int k, int n, int band) {
    constexpr int input_rows=8;
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int split = wave % Splits;
    const int column_group = wave / Splits;
    const int tile = blockIdx.x * Tiles + column_group;
    const int local = lane % 16;
    const int chunk = lane / 16;
    const int row_lane = local & 7;
    const int in = chunk * input_rows + row_lane;
    const int groups = k / 128;
    Float4 acc{};
    int group = 0;
    for (; group + Prefetch <= groups; group += Prefetch) {
        Packet<Splits> p[Prefetch];
        #pragma unroll
        for (int i = 0; i < Prefetch; ++i)
            p[i] = fetch<Splits,Layout>(weights,metadata,group+i,groups,tile,local,lane,n,band,split);
        #pragma unroll
        for (int i = 0; i < Prefetch; ++i)
            acc = product<Splits,(Splits==1 || Layout!=0)>(x,p[i],acc,group+i,in,split,input_rows);
    }
    for (; group < groups; ++group) {
        const auto p = fetch<Splits,Layout>(weights,metadata,group,groups,tile,local,lane,n,band,split);
        acc = product<Splits,(Splits==1 || Layout!=0)>(x,p,acc,group,in,split,input_rows);
    }

    __shared__ float partial[Splits==1 ? 1 : Tiles][8][16];
    if constexpr (Splits == 2) {
        if (chunk < 2 && split == 1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = 4*chunk + i;
                partial[column_group][row][local] = acc[i];
            }
        }
        __syncthreads();
    }
    if (chunk < 2 && split == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 4*chunk + i;
            if constexpr (Splits == 2)
                acc[i] += partial[column_group][row][local];
            y[row*n + tile*16 + local] = static_cast<Half>(acc[i]);
        }
    }
}

template<int S, int T, int L, int P>
int launch(const void* x,const void* q,const void* m,void* y,int k,int n,int band,int input_rows,hipStream_t stream) {
    hipLaunchKernelGGL((awq_striped_projection<S,T,L,P>),dim3(n/(16*T)),dim3(T*S*64),0,stream,
                        static_cast<const Activation*>(x),static_cast<const uint32_t*>(q),
                        static_cast<const uint32_t*>(m),static_cast<Half*>(y),k,n,band);
    return hipPeekAtLastError();
}

template<int S,int T,int L>
int prefetch(int p,const void* x,const void* q,const void* m,void* y,int k,int n,int band,int input_rows,hipStream_t st) {
    if (p==1) return launch<S,T,L,1>(x,q,m,y,k,n,band,input_rows,st);
    if (p==2) return launch<S,T,L,2>(x,q,m,y,k,n,band,input_rows,st);
    return launch<S,T,L,4>(x,q,m,y,k,n,band,input_rows,st);
}

template<int S, int T>
int layout(int l,int p,const void* x,const void* q,const void* m,void* y,int k,int n,int band,int input_rows,hipStream_t st) {
    if (l==0) return prefetch<S,T,0>(p,x,q,m,y,k,n,band,input_rows,st);
    if (l==1) return prefetch<S,T,1>(p,x,q,m,y,k,n,band,input_rows,st);
    return prefetch<S,T,2>(p,x,q,m,y,k,n,band,input_rows,st);
}

extern "C" int awq_striped_launch(int splits,int tiles,int l,int p,int band,const void* x,
                                   const void* q,const void* m,void* y,int k,int n,int input_rows,hipStream_t stream) {
    if (input_rows!=8 || !x || !q || !y || (l!=2 && !m) || k<=0 || k%128 || n<=0 ||
        (tiles!=1 && tiles!=2 && tiles!=4) || n%(16*tiles) ||
        band<=0 || (n/16)%band || l<0 || l>2 || (p!=1 && p!=2 && p!=4) ||
        (splits!=1 && splits!=2) || (splits==2 && tiles==4) || (l==0 && band!=n/16))
        return hipErrorInvalidValue;
    if (splits==2) {
        if (tiles==1) return layout<2,1>(l,p,x,q,m,y,k,n,band,input_rows,stream);
        return layout<2,2>(l,p,x,q,m,y,k,n,band,input_rows,stream);
    }
    if (tiles==1) return layout<1,1>(l,p,x,q,m,y,k,n,band,input_rows,stream);
    if (tiles==2) return layout<1,2>(l,p,x,q,m,y,k,n,band,input_rows,stream);
    return layout<1,4>(l,p,x,q,m,y,k,n,band,input_rows,stream);
}
