#include "projection8_stream.hip"

constexpr int GateIn = 5120;
constexpr int GateOut = 8704;

template<int Mode,bool AheadA>
__device__ __forceinline__ Packet<1> load_gate(
    const Half8* x,const uint32_t* w,const uint32_t* m,Resource rx,Resource rw,Resource rm,
    int group,int tile,int side,int lane,int in_lane) {
    Packet<1> p;
    const unsigned packet=(tile*(GateIn/128)+group)*2+side;
    const unsigned w_byte=(packet*256+lane*4)*4;
    const unsigned m_byte=(group*(2*GateOut)+tile*16+lane%16+side*GateOut)*4;
    p.weight=fetch<Word4,Mode>(w,rw,w_byte);
    p.metadata=fetch<uint32_t,(Mode==3?0:Mode)>(m,rm,m_byte);
    if constexpr (AheadA) {
        #pragma unroll
        for (int stripe=0;stripe<4;++stripe)
            p.activation[stripe]=fetch<Half8,(Mode==3||Mode==2?0:Mode)>(x,rx,(group*128+stripe*32+in_lane)*16);
    }
    return p;
}

__device__ __forceinline__ Half gate_silu_value(float gate,float up) {
    const float sigmoid=1.f/(1.f+__builtin_amdgcn_exp2f(-gate*0x1.715476p+0f));
    const float activated=gate*sigmoid;
    float out;
    asm("v_mul_f32 %0, %1, %2" : "=v"(out) : "v"(activated), "v"(up));
    return static_cast<Half>(out);
}

template<int Pairs,int Ahead,int Mode,bool AheadA,bool PackedOut>
__global__ void gate_stream(const Half8* __restrict__ x,
        const uint32_t* __restrict__ w,const uint32_t* __restrict__ m,Half* __restrict__ out, int rows) {
    const int wave=threadIdx.x/64;
    const int side=wave%2;
    const int pair=wave/2;
    const int tile=blockIdx.x*Pairs+pair;
    const int lane=threadIdx.x%64;
    const int chunk=lane/16;
    const int local=lane%16;
    const int col=tile*16+local;
    const int act_lane=chunk*8+(local&7);
    const Resource rx=resource(x);
    const Resource rw=resource(w);
    const Resource rm=resource(m);
    Float4 acc{};
    static_assert((GateIn/128)%Ahead==0);
    for (int group=0;group<GateIn/128;group+=Ahead) {
        Packet<1> packets[Ahead];
        #pragma unroll
        for (int i=0;i<Ahead;++i)
            packets[i]=load_gate<Mode,AheadA>(x,w,m,rx,rw,rm,group+i,tile,side,lane,act_lane);
        #pragma unroll
        for (int i=0;i<Ahead;++i)
            acc=product<1,AheadA,Mode>(x,rx,packets[i],acc,group+i,act_lane,0);
    }
    __shared__ Half up[Pairs][8][16];
    if (chunk<2&&side==1) {
        #pragma unroll
        for (int i=0;i<4;++i)
            up[pair][chunk*4+i][local]=static_cast<Half>(acc[i]);
    }
    __syncthreads();
    if (chunk<2&&side==0) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int row=chunk*4+i;
            int address=row*GateOut+col;
            if constexpr (PackedOut) {
                const int slot=col%128;
                const int exchange=((slot>>2)^(slot>>3))&1;
                const int logical=slot^(exchange<<2)^(exchange<<3);
                const int quartet=logical/16;
                const int chunk4=(logical%16)/4;
                address=(col/128)*1024+(quartet/2)*256
                    +(chunk4*8+row)*8+(quartet%2)*4+(logical%4);
            }
            const auto left=static_cast<float>(static_cast<Half>(acc[i]));
            out[address]=row >= rows ? static_cast<Half>(0) : gate_silu_value(left,static_cast<float>(up[pair][row][local]));
        }
    }
}

template<int Pairs,int Ahead,int Mode,bool AheadA,bool PackedOut>
int gate_launch(const void* x,const void* w,const void* m,void* y,int rows,hipStream_t s) {
    hipLaunchKernelGGL((gate_stream<Pairs,Ahead,Mode,AheadA,PackedOut>),
        dim3(GateOut/(16*Pairs)),dim3(Pairs*128),0,s,
        static_cast<const Half8*>(x),static_cast<const uint32_t*>(w),
        static_cast<const uint32_t*>(m),static_cast<Half*>(y),rows);
    return hipPeekAtLastError();
}

template<bool PackedOut>
int gate_select(int kind,const void* x,const void* w,const void* m,void* y,int rows,hipStream_t s) {
    switch (kind) {
        case 0: return gate_launch<2,1,0,false,PackedOut>(x,w,m,y,rows,s);
        case 1: return gate_launch<2,1,1,false,PackedOut>(x,w,m,y,rows,s);
        case 2: return gate_launch<2,1,2,false,PackedOut>(x,w,m,y,rows,s);
        case 3: return gate_launch<2,1,3,false,PackedOut>(x,w,m,y,rows,s);
        case 4: return gate_launch<2,1,0,true,PackedOut>(x,w,m,y,rows,s);
        case 5: return gate_launch<2,1,1,true,PackedOut>(x,w,m,y,rows,s);
        case 6: return gate_launch<2,2,1,true,PackedOut>(x,w,m,y,rows,s);
        case 7: return gate_launch<2,4,1,true,PackedOut>(x,w,m,y,rows,s);
        case 8: return gate_launch<1,2,1,true,PackedOut>(x,w,m,y,rows,s);
        case 9: return gate_launch<2,2,2,true,PackedOut>(x,w,m,y,rows,s);
        default: return hipErrorInvalidValue;
    }
}

extern "C" int launch_gate_stream(int kind,int packed_out,const void* x,const void* w,
                                  const void* m,void* y,int rows,hipStream_t s) {
    if (!x||!w||!m||!y||rows<5||rows>8) return hipErrorInvalidValue;
    if (packed_out) return gate_select<true>(kind,x,w,m,y,rows,s);
    return gate_select<false>(kind,x,w,m,y,rows,s);
}
