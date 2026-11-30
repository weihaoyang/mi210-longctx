#include <cstdint>
#include <hip/hip_runtime.h>

using InputWords = int32_t __attribute__((ext_vector_type(2)));
using ActivationPacket = int32_t __attribute__((ext_vector_type(16)));
using ActivationQuad = int32_t __attribute__((ext_vector_type(4)));

template<int Mode>
__device__ __forceinline__ InputWords gather_input(InputWords v, int lane, int quartet) {
    const unsigned from = ((lane & ~12u) | ((quartet & 3u) << 2)) << 2;
    if constexpr (Mode == 0) {
        return {__builtin_amdgcn_ds_bpermute(from, v[0]),
                __builtin_amdgcn_ds_bpermute(from, v[1])};
    } else {
        // Source lanes stay in their half-wave, with the cohort in bits 2 and 3.
        switch (quartet & 3) {
            case 0:
                return {__builtin_amdgcn_ds_swizzle(v[0], 0x013),
                        __builtin_amdgcn_ds_swizzle(v[1], 0x013)};
            case 1:
                return {__builtin_amdgcn_ds_swizzle(v[0], 0x093),
                        __builtin_amdgcn_ds_swizzle(v[1], 0x093)};
            case 2:
                return {__builtin_amdgcn_ds_swizzle(v[0], 0x113),
                        __builtin_amdgcn_ds_swizzle(v[1], 0x113)};
            default:
                return {__builtin_amdgcn_ds_swizzle(v[0], 0x193),
                        __builtin_amdgcn_ds_swizzle(v[1], 0x193)};
        }
    }
}

namespace {
using Half = _Float16;
using Half2 = Half __attribute__((ext_vector_type(2)));
using Half4 = Half __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Words = uint32_t __attribute__((ext_vector_type(4)));


__device__ __forceinline__ uint32_t fp16_pair(uint32_t bits) {
    constexpr uint32_t mantissa = 0x000f000fu;
    constexpr uint32_t bias = 0x64006400u;
#ifdef AWQ_USE_BFI
    uint32_t output;
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(output) : "s"(mantissa), "v"(bits), "v"(bias));
    return output;
#else
    return (bits & mantissa) | bias;
#endif
}

constexpr int Input = 5120;
constexpr int Inner = 8704;
constexpr int Groups = Input / 128;
constexpr int Tiles = Inner / 16;

struct WeightGroup {
    Words values;
    Half2 scale;
    Half2 zero;
};

template<int PacketStride, bool Streaming, int InputMode = 0, int Band = 1>
__device__ __forceinline__ WeightGroup load_group(
    const uint16_t* __restrict__ weights, const Half* __restrict__ scales,
    int tile, int side, int lane, int col, int group) {
    static_assert(Tiles % Band == 0);
    const int packet = (((tile / Band * Groups + group) * Band) + tile % Band) * 2 + side;
    const int scale_index = group * (2 * Inner) + col + side * Inner;
    constexpr int WeightWords = 256;
    const auto* data = reinterpret_cast<const uint32_t*>(weights)
                       + packet * (PacketStride <= 0 ? WeightWords : PacketStride);
    const auto* ptr =
        reinterpret_cast<const Words*>(data + lane * 4);
    const Words values = Streaming ? __builtin_nontemporal_load(ptr) : *ptr;
    uint32_t metadata;
    if constexpr (PacketStride == 0)
        metadata = reinterpret_cast<const uint32_t*>(scales)[scale_index];
    else if constexpr (PacketStride < 0)
        metadata = reinterpret_cast<const uint32_t*>(scales)[packet * 16 + (col % 16)];
    else
        metadata = data[WeightWords + (col % 16)];
    const uint32_t zero_bits = metadata >> 16;
    const Half scale = __builtin_bit_cast(Half, static_cast<uint16_t>(metadata));
    return {values, Half2{scale, scale}, __builtin_bit_cast(Half2, zero_bits | (zero_bits << 16))};
}

template<int InputMode>
__device__ __forceinline__ Float4 product(
    const Half* __restrict__ x, const WeightGroup& weights, Float4 result,
    int group, int local, int chunk, int input_rows) {
    InputWords lower{}, upper{};
    ActivationPacket packet{};
    ActivationQuad stripe[4]{};
    const int input_lane = chunk * 4 + (local & 3);
    const int wave_lane = chunk * 16 + local;
    if constexpr (InputMode == 0) {
        const int cohort = local >> 2;
        const auto* bias = x + (local & 3) * Input + group * 128 + cohort * 16 + chunk * 4;
        lower = *reinterpret_cast<const InputWords*>(bias);
        upper = *reinterpret_cast<const InputWords*>(bias + 64);
    } else if constexpr (InputMode == 1) {
        packet = *reinterpret_cast<const ActivationPacket*>(x + (group * 16 + input_lane) * 32);
    } else if constexpr (InputMode == 3) {
        const int row_lane = local & 7;
        const int row = row_lane;
        const auto* base = reinterpret_cast<const ActivationQuad*>(x)
                           + (group*16 + chunk)*input_rows + row;
        #pragma unroll
        for (int i = 0; i < 4; ++i) stripe[i] = base[i * 4 * input_rows];
    } else {
        const auto* base = reinterpret_cast<const ActivationQuad*>(x) + group * 64 + input_lane;
        #pragma unroll
        for (int i = 0; i < 4; ++i) stripe[i] = base[i * 16];
    }
    #pragma unroll
    for (int quartet = 0; quartet < 8; ++quartet) {
        const uint32_t bits = weights.values[quartet / 2] >> ((quartet % 2) * 8);
        const uint32_t low = fp16_pair(bits);
        const uint32_t high = fp16_pair(bits >> 4);
        const Half2 low_pair = (__builtin_bit_cast(Half2, low) - weights.zero) * weights.scale;
        const Half2 high_pair = (__builtin_bit_cast(Half2, high) - weights.zero) * weights.scale;
        const Half4 b{low_pair[0], low_pair[1], high_pair[0], high_pair[1]};
        InputWords bits_a;
        if constexpr (InputMode == 0) {
            bits_a = gather_input<AWQ_INPUT_GATHER>(quartet < 4 ? lower : upper, wave_lane, quartet);
        } else if constexpr (InputMode == 1) {
            bits_a = {packet[quartet * 2], packet[quartet * 2 + 1]};
        } else {
            const auto quad = stripe[quartet / 2];
            bits_a = {quad[(quartet % 2) * 2], quad[(quartet % 2) * 2 + 1]};
        }
        const auto a = __builtin_bit_cast(Half4, bits_a);
        result = __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, result, 0, 0, 0);
    }
    return result;
}

__device__ __forceinline__ Half silu_product(float gate, float up) {
    const float sigmoid = 1.0f / (1.0f + __builtin_amdgcn_exp2f((-gate) * 0x1.715476p+0f));
    const float activated = gate * sigmoid;
    float result;
    asm("v_mul_f32 %0, %1, %2" : "=v"(result) : "v"(activated), "v"(up));
    return static_cast<Half>(result);
}

template<int Pairs, int Prefetch, bool Interleaved, int PacketStride, bool Streaming, int InputMode = 0, int Band = 1, bool StripedOut = false>
__global__ void gate_paired_inline_group(
    const Half* __restrict__ x, const uint16_t* __restrict__ weights,
    const Half* __restrict__ scales, const uint32_t* __restrict__ zeros,
    Half* __restrict__ output) {
    constexpr int input_rows=8;
    const int wave = threadIdx.x / 64;
    const int side = Interleaved ? wave % 2 : wave / Pairs;
    const int pair = Interleaved ? wave / 2 : wave % Pairs;
    const int tile = blockIdx.x * Pairs + pair;
    const int lane = threadIdx.x % 64;
    const int local = lane % 16;
    const int chunk = lane / 16;
    const int col = tile * 16 + local;
    constexpr int Rows = InputMode == 3 ? 8 : 4;
    __shared__ Half up_projection[Pairs][Rows][16];

    Float4 accumulator{};
    static_assert(Groups % Prefetch == 0);
    for (int group = 0; group < Groups; group += Prefetch) {
        WeightGroup fetched[Prefetch];
        #pragma unroll
        for (int i = 0; i < Prefetch; ++i) {
            fetched[i] = load_group<PacketStride, Streaming, InputMode, Band>(weights, scales, tile, side, lane, col, group + i);
        }
        #pragma unroll
        for (int i = 0; i < Prefetch; ++i) {
            accumulator = product<InputMode>(x, fetched[i], accumulator, group + i, local, chunk, input_rows);
        }
    }

    // Keep the original independent FP16 result rounding before SiLU.
    if (chunk < (Rows / 4) && side == 1) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = chunk * 4 + i;
            if (row < Rows)
                up_projection[pair][row][local] = static_cast<Half>(accumulator[i]);
        }
    }
    __syncthreads();
    if (chunk < (Rows / 4) && side == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = chunk * 4 + i;
            if (row < Rows) {
                const float gate = static_cast<float>(static_cast<Half>(accumulator[i]));
                const float up = static_cast<float>(up_projection[pair][row][local]);
                output[row*Inner+col] = silu_product(gate, up);
            }
        }
    }
}

template<int Pairs, int Prefetch, bool Interleaved, int PacketStride, bool Streaming, int InputMode = 0, int Band = 1, bool StripedOut = false>
int launch(const void* x, const void* weights, const void* scales, const void* zeros,
           void* out, int input_rows, hipStream_t stream) {
    hipLaunchKernelGGL((gate_paired_inline_group<Pairs, Prefetch, Interleaved, PacketStride, Streaming, InputMode, Band, StripedOut>), dim3(Tiles / Pairs),
        dim3(Pairs * 128), 0, stream, static_cast<const Half*>(x),
        static_cast<const uint16_t*>(weights), static_cast<const Half*>(scales),
        static_cast<const uint32_t*>(zeros), static_cast<Half*>(out));
    return hipPeekAtLastError();
}

}
extern "C" int launch_gate_inline(int variant, const void* x, const void* weights,
                        const void* scales, const void* zeros, void* out, int input_rows, hipStream_t stream) {
    if (input_rows!=8) return hipErrorInvalidValue;
    switch(variant) {
        case 0: return launch<2,1,true,0,false,3,1>(x,weights,scales,zeros,out,input_rows,stream);
        case 1: return launch<2,1,true,-16,false,3,544>(x,weights,scales,zeros,out,input_rows,stream);
        case 2: return launch<1,1,true,0,false,3,1>(x,weights,scales,zeros,out,input_rows,stream);
        default: return hipErrorInvalidValue;
    }
}
