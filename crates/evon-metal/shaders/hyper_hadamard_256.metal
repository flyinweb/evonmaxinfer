#include <metal_stdlib>
using namespace metal;

struct EvonHadamardArgs {
    uint n_rows;
};

inline float evon_rademacher_sign(uint i) {
    uint h = (i + 1u) * 0x9e3779b1u;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

template <bool INV>
kernel void kernel_evon_hadamard_256(
        constant EvonHadamardArgs & args [[buffer(0)]],
        device const float * src0 [[buffer(1)]],
        device       float * dst  [[buffer(2)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    if (tgpig.x >= args.n_rows) {
        return;
    }
    const uint idx0 = uint(tid) * 4u;
    const uint base = tgpig.x * 256u + idx0;

    const float4 sgn = float4(
        evon_rademacher_sign(idx0 + 0u),
        evon_rademacher_sign(idx0 + 1u),
        evon_rademacher_sign(idx0 + 2u),
        evon_rademacher_sign(idx0 + 3u));

    float4 v = float4(src0[base + 0u], src0[base + 1u], src0[base + 2u], src0[base + 3u]);
    if (!INV) {
        v *= sgn;
    }

    const float a0 = v.x + v.y, a1 = v.x - v.y;
    const float a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);

    #pragma clang loop unroll(full)
    for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
        const float4 p = simd_shuffle_xor(v, mask);
        v = ((lane & mask) != 0u) ? (p - v) : (v + p);
    }

    threadgroup float4 tg_buf[64];
    tg_buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 p = tg_buf[tid ^ 32u];
    v = (sg != 0u) ? (p - v) : (v + p);

    v *= 0.0625f;
    if (INV) {
        v *= sgn;
    }

    dst[base + 0u] = v.x;
    dst[base + 1u] = v.y;
    dst[base + 2u] = v.z;
    dst[base + 3u] = v.w;
}

template [[host_name("kernel_evon_hadamard_256_fwd")]] kernel void kernel_evon_hadamard_256<false>(
    constant EvonHadamardArgs &, device const float *, device float *, uint3, ushort, ushort, ushort);
template [[host_name("kernel_evon_hadamard_256_inv")]] kernel void kernel_evon_hadamard_256<true>(
    constant EvonHadamardArgs &, device const float *, device float *, uint3, ushort, ushort, ushort);

[[host_name("kernel_evon_hadamard_256_inv_gated")]]
kernel void kernel_evon_hadamard_256_inv_gated(
        constant EvonHadamardArgs & args [[buffer(0)]],
        device const float * src0 [[buffer(1)]],
        device const float * gate [[buffer(2)]],
        device       float * dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    if (tgpig.x >= args.n_rows) {
        return;
    }
    const uint idx0 = uint(tid) * 4u;
    const uint base = tgpig.x * 256u + idx0;

    const float4 sgn = float4(
        evon_rademacher_sign(idx0 + 0u),
        evon_rademacher_sign(idx0 + 1u),
        evon_rademacher_sign(idx0 + 2u),
        evon_rademacher_sign(idx0 + 3u));

    float4 v = float4(src0[base + 0u], src0[base + 1u], src0[base + 2u], src0[base + 3u]);
    float4 g = float4(gate[base + 0u], gate[base + 1u], gate[base + 2u], gate[base + 3u]);

    const float a0 = v.x + v.y, a1 = v.x - v.y;
    const float a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);

    #pragma clang loop unroll(full)
    for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
        const float4 p = simd_shuffle_xor(v, mask);
        v = ((lane & mask) != 0u) ? (p - v) : (v + p);
    }

    threadgroup float4 tg_buf[64];
    tg_buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 p = tg_buf[tid ^ 32u];
    v = (sg != 0u) ? (p - v) : (v + p);

    v = (v * 0.0625f * sgn) / (1.0f + exp(-g));

    dst[base + 0u] = v.x;
    dst[base + 1u] = v.y;
    dst[base + 2u] = v.z;
    dst[base + 3u] = v.w;
}
