#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Argument structs (16-byte aligned, matched identically in Rust mega.rs)
// ---------------------------------------------------------------------------

struct EvonMvArgs {
    uint k;
    uint n;
};

struct EvonHcNormArgs {
    uint n_embd;
    uint hc;
    float eps;
    uint _pad;
};

struct EvonHcDownArgs {
    uint hc_dim;
    uint n_lo;
    uint hc;
    float inv_hc;
};

struct EvonHcUpMixArgs {
    uint n_lo;
    uint n_embd;
    uint hc;
    float inv_hc;
};

struct EvonGdnStepArgs {
    uint n_k_heads;
    uint n_v_heads;
    uint head_dim;
    float eps;
};

// ---------------------------------------------------------------------------
// Shared inline helpers (zero [[clang::noinline]])
// ---------------------------------------------------------------------------

inline float evon_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float evon_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline void evon_get_scale_min_k4(uint j, device const uchar *sc, thread float &d_s, thread float &m_s) {
    if (j < 4u) {
        d_s = float(sc[j] & 63u);
        m_s = float(sc[j + 4u] & 63u);
    } else {
        d_s = float((sc[j + 4u] & 0x0Fu) | ((sc[j - 4u] >> 6u) << 4u));
        m_s = float((sc[j + 4u] >> 4u)  | ((sc[j] >> 6u) << 4u));
    }
}

// ---------------------------------------------------------------------------
// 1. Q8_0 matvec & fused mega_hc_down_q8_0
//    Block layout (34 bytes / 32 elements): half d (0..2), int8 qs[32] (2..34)
//    4 simdgroups / threadgroup (128 threads), NR0 rows / simdgroup
// ---------------------------------------------------------------------------

template <uint NR0>
inline void evon_q8_0_mv_body(
        device const uchar *w,
        device const float *x,
        uint k,
        uint n,
        uint row0,
        uint lane,
        thread float (&acc)[NR0]) {
    const uint nb = k >> 5u; // k / 32
    const ulong row_bytes = ulong(nb) * 34ul;
    const uint ix = lane >> 3u; // 0..3 blocks in parallel
    const uint il = lane & 7u;  // 0..7 -> 4 elements per thread

    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        acc[r] = 0.0f;
    }

    const bool full = (row0 + NR0 <= n);
    device const uchar *w_base = w + ulong(row0) * row_bytes;

    for (uint ib = ix; ib < nb; ib += 4u) {
        const float4 xv = *(device const float4 *)(x + (ib << 5u) + (il << 2u));
        const ulong blk_off = ulong(ib) * 34ul;
        if (full) {
            #pragma unroll
            for (uint r = 0u; r < NR0; ++r) {
                device const uchar *blk = w_base + ulong(r) * row_bytes + blk_off;
                const float d = float(*(device const half *)blk);
                const char4 q4 = char4(*(device const packed_char4 *)(blk + 2u + (il << 2u)));
                acc[r] = fma(dot(float4(q4), xv), d, acc[r]);
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < NR0; ++r) {
                const uint row = row0 + r;
                if (row < n) {
                    device const uchar *blk = w + ulong(row) * row_bytes + blk_off;
                    const float d = float(*(device const half *)blk);
                    const char4 q4 = char4(*(device const packed_char4 *)(blk + 2u + (il << 2u)));
                    acc[r] = fma(dot(float4(q4), xv), d, acc[r]);
                }
            }
        }
    }
}

kernel void kernel_evon_mv_q8_0_f32(
        constant EvonMvArgs &args [[buffer(0)]],
        device const uchar *w     [[buffer(1)]],
        device const float *x     [[buffer(2)]],
        device float *y           [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint NR0 = 4u;
    const uint row0 = (tgpig * 4u + sg) * NR0;
    if (row0 >= args.n) return;
    float acc[NR0];
    evon_q8_0_mv_body<NR0>(w, x, args.k, args.n, row0, lane, acc);
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < args.n) {
            y[row0 + r] = s;
        }
    }
}

kernel void kernel_evon_mv_q8_0_f32_nr2(
        constant EvonMvArgs &args [[buffer(0)]],
        device const uchar *w     [[buffer(1)]],
        device const float *x     [[buffer(2)]],
        device float *y           [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint NR0 = 2u;
    const uint row0 = (tgpig * 4u + sg) * NR0;
    if (row0 >= args.n) return;
    float acc[NR0];
    evon_q8_0_mv_body<NR0>(w, x, args.k, args.n, row0, lane, acc);
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < args.n) {
            y[row0 + r] = s;
        }
    }
}

kernel void kernel_evon_mega_hc_down_q8_0(
        constant EvonHcDownArgs &args [[buffer(0)]],
        device const uchar *w         [[buffer(1)]],
        device const float *xn        [[buffer(2)]],
        device float *lo_out          [[buffer(3)]],
        device float *inject_out      [[buffer(4)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint NR0 = 4u;
    const uint total_n = args.n_lo + args.hc;
    const uint row0 = (tgpig * 4u + sg) * NR0;
    if (row0 >= total_n) return;
    float acc[NR0];
    evon_q8_0_mv_body<NR0>(w, xn, args.hc_dim, total_n, row0, lane, acc);
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(acc[r]);
        const uint row = row0 + r;
        if (lane == 0u && row < total_n) {
            const float u = s * args.inv_hc;
            if (row < args.n_lo) {
                lo_out[row] = evon_silu(u);
            } else {
                inject_out[row - args.n_lo] = 2.0f * evon_sigmoid(u);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Q4_K matvec (NR0 = 2 and NR0 = 4) & fused mega_hc_up_mix_q4_k
//    Block layout (144 bytes / 256 elements):
//      half2 dm (0..4), uint8 scales[12] (4..16), uint8 qs[128] (16..144)
// ---------------------------------------------------------------------------

template <uint NR0>
inline void evon_q4_k_mv_body(
        device const uchar *w,
        device const float *x,
        uint k,
        uint n,
        uint row0,
        uint lane,
        thread float (&acc)[NR0]) {
    constexpr ushort kmask1 = 0x3f3fu;
    constexpr ushort kmask2 = 0x0f0fu;
    constexpr ushort kmask3 = 0xc0c0u;

    const uint nb = k >> 8u; // k / 256
    const ulong row_bytes = ulong(nb) * 144ul;

    // 4-block-parallel across 32 lanes (same coalescing & ILP as ggml-metal Apple Silicon)
    const uint ix = lane >> 3u; // 0..3 (block index mod 4)
    const uint it = lane & 7u;  // 0..7
    const uint iq = it >> 2u;   // 0 or 1
    const uint ir = it & 3u;    // 0..3

    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        acc[r] = 0.0f;
    }

    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qs_lane_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);
    const bool full = (row0 + NR0 <= n);
    device const uchar *blk_r[NR0];
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const uint row = (full || row0 + r < n) ? (row0 + r) : row0;
        blk_r[r] = w + ulong(row) * row_bytes + ulong(ix) * 144ul;
    }

    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float *y4 = x + (ib << 8u) + y_lane_off;
        const float4 yl_a = *(device const float4 *)(y4 + 0u);
        const float4 yl_b = *(device const float4 *)(y4 + 4u);
        const float4 yl_c = *(device const float4 *)(y4 + 32u);
        const float4 yl_d = *(device const float4 *)(y4 + 36u);
        const float4 yh_a = *(device const float4 *)(y4 + 128u);
        const float4 yh_b = *(device const float4 *)(y4 + 132u);
        const float4 yh_c = *(device const float4 *)(y4 + 160u);
        const float4 yh_d = *(device const float4 *)(y4 + 164u);

        const float4 yl_even = float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z);
        const float4 yl_odd  = float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w);
        const float4 ylh_ev  = float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z);
        const float4 ylh_od  = float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w);
        const float4 yh_even = float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z);
        const float4 yh_odd  = float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w);
        const float4 yhh_ev  = float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z);
        const float4 yhh_od  = float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w);

        const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
        const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
        const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
        const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);

        #pragma unroll
        for (uint r = 0u; r < NR0; ++r) {
            if (!full && row0 + r >= n) continue;
            device const uchar *blk = blk_r[r];
            blk_r[r] += 576u; // 4 * 144
            const float2 dm = float2(*(device const half2 *)blk);
            device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
            const ushort s0 = sc[0];
            const ushort s2 = sc[2];
            const ushort s4 = sc[4];
            const ushort sc16_0 = s0 & kmask1;
            const ushort sc16_1 = s2 & kmask1;
            const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);

            const float d_0 = float(sc16_0 & 0xFFu);
            const float d_1 = float(sc16_0 >> 8u);
            const float m_0 = float(sc16_1 & 0xFFu);
            const float m_1 = float(sc16_1 >> 8u);
            const float d_4 = float(sc16_2 & 0xFFu);
            const float d_5 = float(sc16_2 >> 8u);
            const float m_4 = float(sc16_3 & 0xFFu);
            const float m_5 = float(sc16_3 >> 8u);

            const ushort4 q1 = *(device const ushort4 *)(blk + qs_lane_off);
            const ushort4 q2 = *(device const ushort4 *)(blk + qs_lane_off + 64u);

            // Shift-free nibble dot products (folds 1/16 and 1/256 into scale combine)
            const float a10 = dot(yl_even, float4(q1 & 0x000Fu));
            const float a11 = dot(yl_odd,  float4(q1 & 0x0F00u));
            const float a12 = dot(ylh_ev,  float4(q1 & 0x00F0u));
            const float a13 = dot(ylh_od,  float4(q1 & 0xF000u));
            const float a20 = dot(yh_even, float4(q2 & 0x000Fu));
            const float a21 = dot(yh_odd,  float4(q2 & 0x0F00u));
            const float a22 = dot(yhh_ev,  float4(q2 & 0x00F0u));
            const float a23 = dot(yhh_od,  float4(q2 & 0xF000u));

            const float pos = fma(d_0, fma(a11, 1.0f / 256.0f, a10),
                              fma(d_1 * (1.0f / 16.0f), fma(a13, 1.0f / 256.0f, a12),
                              fma(d_4, fma(a21, 1.0f / 256.0f, a20),
                                  d_5 * (1.0f / 16.0f) * fma(a23, 1.0f / 256.0f, a22))));
            const float neg = fma(sy0, m_0, fma(sy1, m_1, fma(sy2, m_4, sy3 * m_5)));
            acc[r] = fma(dm.x, pos, fma(-dm.y, neg, acc[r]));
        }
    }
}

kernel void kernel_evon_mv_q4_k_f32(
        constant EvonMvArgs &args [[buffer(0)]],
        device const uchar *w     [[buffer(1)]],
        device const float *x     [[buffer(2)]],
        device float *y           [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint NR0 = 4u;
    const uint row0 = (tgpig * 4u + sg) * NR0;
    if (row0 >= args.n) return;
    float acc[NR0];
    evon_q4_k_mv_body<NR0>(w, x, args.k, args.n, row0, lane, acc);
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < args.n) {
            y[row0 + r] = s;
        }
    }
}

kernel void kernel_evon_mv_q4_k_f32_nr2(
        constant EvonMvArgs &args [[buffer(0)]],
        device const uchar *w     [[buffer(1)]],
        device const float *x     [[buffer(2)]],
        device float *y           [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint NR0 = 2u;
    const uint row0 = (tgpig * 4u + sg) * NR0;
    if (row0 >= args.n) return;
    float acc[NR0];
    evon_q4_k_mv_body<NR0>(w, x, args.k, args.n, row0, lane, acc);
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < args.n) {
            y[row0 + r] = s;
        }
    }
}

kernel void kernel_evon_mega_hc_up_mix_q4_k(
        constant EvonHcUpMixArgs &args [[buffer(0)]],
        device const uchar *w_up       [[buffer(1)]],
        device const float *lo         [[buffer(2)]],
        device const float *xn         [[buffer(3)]],
        device float *mixed_out        [[buffer(4)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint i = tgpig * 4u + sg;
    if (i >= args.n_embd) return;

    const uint nb = args.n_lo >> 8u;
    const ulong row_bytes = ulong(nb) * 144ul;
    const uint iq = lane >> 3u;
    const uint il = lane & 7u;
    const uint is0 = iq << 1u;
    const uint is1 = is0 + 1u;
    const uint x_lane_off = (iq << 6u) + (il << 2u);
    const uint qs_lane_off = 16u + (iq << 5u) + (il << 2u);

    if (args.hc == 4u && nb == 1u) {
        // Fast path for Qwen4-35B-A3B (hc=4, low_rank=256):
        // Branchless sc16 + shift-free ushort4 Q4_K dot product with lo loaded once.
        constexpr ushort kmask1 = 0x3f3fu;
        constexpr ushort kmask2 = 0x0f0fu;
        constexpr ushort kmask3 = 0xc0c0u;

        const uint it = lane & 7u;
        const uint iq_b = it >> 2u;   // 0 or 1
        const uint ir_b = it & 3u;    // 0..3
        const uint stream_b = lane >> 3u; // 0..3? No: each simdgroup handles 1 dim `i`, 4 streams.
        (void)stream_b;

        // 4 streams computed in parallel by the 4 quarter-warps (ix = lane/8 = 0..3)!
        // Zero intra-block serialization, 4x coalesced, lo loaded from 256-elem vector.
        const uint s = lane >> 3u; // stream 0..3
        const uint y_lane_off_b = (iq_b << 6u) + (ir_b << 3u);
        const uint qs_lane_off_b = 16u + (iq_b << 5u) + (ir_b << 3u);
        const uint sc_lane_off_b = 4u + (iq_b << 1u);

        device const float *y4 = lo + y_lane_off_b;
        const float4 yl_a = *(device const float4 *)(y4 + 0u);
        const float4 yl_b = *(device const float4 *)(y4 + 4u);
        const float4 yl_c = *(device const float4 *)(y4 + 32u);
        const float4 yl_d = *(device const float4 *)(y4 + 36u);
        const float4 yh_a = *(device const float4 *)(y4 + 128u);
        const float4 yh_b = *(device const float4 *)(y4 + 132u);
        const float4 yh_c = *(device const float4 *)(y4 + 160u);
        const float4 yh_d = *(device const float4 *)(y4 + 164u);

        const float4 yl_even = float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z);
        const float4 yl_odd  = float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w);
        const float4 ylh_ev  = float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z);
        const float4 ylh_od  = float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w);
        const float4 yh_even = float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z);
        const float4 yh_odd  = float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w);
        const float4 yhh_ev  = float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z);
        const float4 yhh_od  = float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w);

        const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
        const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
        const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
        const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);

        const uint row = s * args.n_embd + i;
        device const uchar *blk = w_up + ulong(row) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const ushort *sc = (device const ushort *)(blk + sc_lane_off_b);
        const ushort s0 = sc[0];
        const ushort s2 = sc[2];
        const ushort s4 = sc[4];
        const ushort sc16_0 = s0 & kmask1;
        const ushort sc16_1 = s2 & kmask1;
        const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
        const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);

        const float d_0 = float(sc16_0 & 0xFFu);
        const float d_1 = float(sc16_0 >> 8u);
        const float m_0 = float(sc16_1 & 0xFFu);
        const float m_1 = float(sc16_1 >> 8u);
        const float d_4 = float(sc16_2 & 0xFFu);
        const float d_5 = float(sc16_2 >> 8u);
        const float m_4 = float(sc16_3 & 0xFFu);
        const float m_5 = float(sc16_3 >> 8u);

        const ushort4 q1 = *(device const ushort4 *)(blk + qs_lane_off_b);
        const ushort4 q2 = *(device const ushort4 *)(blk + qs_lane_off_b + 64u);

        const float a10 = dot(yl_even, float4(q1 & 0x000Fu));
        const float a11 = dot(yl_odd,  float4(q1 & 0x0F00u));
        const float a12 = dot(ylh_ev,  float4(q1 & 0x00F0u));
        const float a13 = dot(ylh_od,  float4(q1 & 0xF000u));
        const float a20 = dot(yh_even, float4(q2 & 0x000Fu));
        const float a21 = dot(yh_odd,  float4(q2 & 0x0F00u));
        const float a22 = dot(yhh_ev,  float4(q2 & 0x00F0u));
        const float a23 = dot(yhh_od,  float4(q2 & 0xF000u));

        const float pos = fma(d_0, fma(a11, 1.0f / 256.0f, a10),
                          fma(d_1 * (1.0f / 16.0f), fma(a13, 1.0f / 256.0f, a12),
                          fma(d_4, fma(a21, 1.0f / 256.0f, a20),
                              d_5 * (1.0f / 16.0f) * fma(a23, 1.0f / 256.0f, a22))));
        const float neg = fma(sy0, m_0, fma(sy1, m_1, fma(sy2, m_4, sy3 * m_5)));
        float g_part = fma(dm.x, pos, -dm.y * neg);

        // Reduce within each 8-lane group (one stream `s` per group)
        g_part += simd_shuffle_xor(g_part, 4u);
        g_part += simd_shuffle_xor(g_part, 2u);
        g_part += simd_shuffle_xor(g_part, 1u);

        // Quarter-warp leaders (lanes 0, 8, 16, 24) apply sigmoid(gate) * xn[row]
        float contrib = 0.0f;
        if (it == 0u) {
            contrib = xn[row] * evon_sigmoid(g_part);
        }
        const float mixed = simd_sum(contrib);
        if (lane == 0u) {
            mixed_out[i] = mixed * args.inv_hc;
        }
        return;
    }

    // General path for arbitrary hc / n_lo (multiple of 256).
    float mixed = 0.0f;
    for (uint s = 0u; s < args.hc; ++s) {
        const uint row = s * args.n_embd + i;
        float acc = 0.0f;
        for (uint ib = 0u; ib < nb; ++ib) {
            device const float *xb = lo + (ib << 8u) + x_lane_off;
            const float4 x_lo = *(device const float4 *)xb;
            const float4 x_hi = *(device const float4 *)(xb + 32u);
            const float s_lo = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
            const float s_hi = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);
            device const uchar *blk = w_up + ulong(row) * row_bytes + ulong(ib) * 144ul;
            const float2 dm = float2(*(device const half2 *)blk);
            float sc1, m1, sc2, m2;
            evon_get_scale_min_k4(is0, blk + 4u, sc1, m1);
            evon_get_scale_min_k4(is1, blk + 4u, sc2, m2);
            const float d1 = dm.x * sc1;
            const float min1 = dm.y * m1;
            const float d2 = dm.x * sc2;
            const float min2 = dm.y * m2;
            const uint q4 = *(device const uint *)(blk + qs_lane_off);
            const float4 ql = float4(float(q4 & 0x0Fu), float((q4 >> 8u) & 0x0Fu),
                                     float((q4 >> 16u) & 0x0Fu), float((q4 >> 24u) & 0x0Fu));
            const float4 qh = float4(float((q4 >> 4u) & 0x0Fu), float((q4 >> 12u) & 0x0Fu),
                                     float((q4 >> 20u) & 0x0Fu), float((q4 >> 28u) & 0x0Fu));
            acc = fma(d1, dot(ql, x_lo),
                  fma(-min1, s_lo,
                  fma(d2, dot(qh, x_hi),
                  fma(-min2, s_hi, acc))));
        }
        const float gate = simd_sum(acc);
        if (lane == 0u) {
            mixed = fma(xn[row], evon_sigmoid(gate), mixed);
        }
    }
    if (lane == 0u) {
        mixed_out[i] = mixed * args.inv_hc;
    }
}

// ---------------------------------------------------------------------------
// 3. Q5_K matvec (NR0 = 4 and NR0 = 2)
//    Block layout (176 bytes / 256 elements):
//      half2 dm (0..4), uint8 scales[12] (4..16), uint8 qh[32] (16..48), uint8 qs[128] (48..176)
// ---------------------------------------------------------------------------

template <uint NR0>
inline void evon_q5_k_mv_body(
        device const uchar *w,
        device const float *x,
        uint k,
        uint n,
        uint row0,
        uint lane,
        thread float (&acc)[NR0]) {
    constexpr ushort kmask1 = 0x3f3fu;
    constexpr ushort kmask2 = 0x0f0fu;
    constexpr ushort kmask3 = 0xc0c0u;

    const uint nb = k >> 8u; // k / 256
    const ulong row_bytes = ulong(nb) * 176ul;

    // 4-block-parallel across 32 lanes (coalesced 32-byte chunk reads per row)
    const uint ix = lane >> 3u; // 0..3
    const uint it = lane & 7u;  // 0..7
    const uint iq = it >> 2u;   // 0 or 1
    const uint ir = it & 3u;    // 0..3

    const uchar hm1 = uchar(1u << (2u * iq));
    const uchar hm2 = uchar(hm1 << 1u);
    const uchar hm3 = uchar(hm1 << 4u);
    const uchar hm4 = uchar(hm2 << 4u);

    const float hm1_s = (iq == 0u) ? 16.0f : 4.0f;
    const float hm2_s = hm1_s * 0.5f;
    const float hm3_s = hm1_s * 0.0625f;
    const float hm4_s = hm2_s * 0.0625f;

    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        acc[r] = 0.0f;
    }

    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qh_lane_off = 16u + (ir << 3u);
    const uint qs_lane_off = 48u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);
    const bool full = (row0 + NR0 <= n);
    device const uchar *blk_r[NR0];
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const uint row = (full || row0 + r < n) ? (row0 + r) : row0;
        blk_r[r] = w + ulong(row) * row_bytes + ulong(ix) * 176ul;
    }

    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float *y4 = x + (ib << 8u) + y_lane_off;
        const float4 yl_a = *(device const float4 *)(y4 + 0u);
        const float4 yl_b = *(device const float4 *)(y4 + 4u);
        const float4 yl_c = *(device const float4 *)(y4 + 32u);
        const float4 yl_d = *(device const float4 *)(y4 + 36u);
        const float4 yh_a = *(device const float4 *)(y4 + 128u);
        const float4 yh_b = *(device const float4 *)(y4 + 132u);
        const float4 yh_c = *(device const float4 *)(y4 + 160u);
        const float4 yh_d = *(device const float4 *)(y4 + 164u);

        const float4 yl_even = float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z);
        const float4 yl_odd  = float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w);
        const float4 ylh_ev  = float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z);
        const float4 ylh_od  = float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w);
        const float4 yh_even = float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z);
        const float4 yh_odd  = float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w);
        const float4 yhh_ev  = float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z);
        const float4 yhh_od  = float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w);

        const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
        const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
        const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
        const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);

        #pragma unroll
        for (uint r = 0u; r < NR0; ++r) {
            if (!full && row0 + r >= n) continue;
            device const uchar *blk = blk_r[r];
            blk_r[r] += 704u; // 4 * 176
            const float2 dm = float2(*(device const half2 *)blk);
            device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
            const ushort s0 = sc[0];
            const ushort s2 = sc[2];
            const ushort s4 = sc[4];
            const ushort sc16_0 = s0 & kmask1;
            const ushort sc16_1 = s2 & kmask1;
            const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);

            const float d_0 = float(sc16_0 & 0xFFu);
            const float d_1 = float(sc16_0 >> 8u);
            const float m_0 = float(sc16_1 & 0xFFu);
            const float m_1 = float(sc16_1 >> 8u);
            const float d_4 = float(sc16_2 & 0xFFu);
            const float d_5 = float(sc16_2 >> 8u);
            const float m_4 = float(sc16_3 & 0xFFu);
            const float m_5 = float(sc16_3 >> 8u);

            const ushort4 q1 = *(device const ushort4 *)(blk + qs_lane_off);
            const ushort4 q2 = *(device const ushort4 *)(blk + qs_lane_off + 64u);
            const uchar4 h0 = *(device const uchar4 *)(blk + qh_lane_off);
            const uchar4 h1 = *(device const uchar4 *)(blk + qh_lane_off + 4u);

            const float4 h0_f1 = float4(h0 & hm1) * hm1_s;
            const float4 h1_f1 = float4(h1 & hm1) * hm1_s;
            const float4 h0_f2 = float4(h0 & hm2) * hm2_s;
            const float4 h1_f2 = float4(h1 & hm2) * hm2_s;
            const float4 h0_f3 = float4(h0 & hm3) * hm3_s;
            const float4 h1_f3 = float4(h1 & hm3) * hm3_s;
            const float4 h0_f4 = float4(h0 & hm4) * hm4_s;
            const float4 h1_f4 = float4(h1 & hm4) * hm4_s;

            const float a10 = dot(yl_even, float4(q1 & 0x000Fu)) + dot(yl_a, h0_f1) + dot(yl_b, h1_f1);
            const float a11 = dot(yl_odd,  float4(q1 & 0x0F00u)) * (1.0f / 256.0f);
            const float a12 = dot(ylh_ev,  float4(q1 & 0x00F0u)) * (1.0f / 16.0f) + dot(yl_c, h0_f2) + dot(yl_d, h1_f2);
            const float a13 = dot(ylh_od,  float4(q1 & 0xF000u)) * (1.0f / 4096.0f);
            const float a20 = dot(yh_even, float4(q2 & 0x000Fu)) + dot(yh_a, h0_f3) + dot(yh_b, h1_f3);
            const float a21 = dot(yh_odd,  float4(q2 & 0x0F00u)) * (1.0f / 256.0f);
            const float a22 = dot(yhh_ev,  float4(q2 & 0x00F0u)) * (1.0f / 16.0f) + dot(yh_c, h0_f4) + dot(yh_d, h1_f4);
            const float a23 = dot(yhh_od,  float4(q2 & 0xF000u)) * (1.0f / 4096.0f);

            const float pos = fma(d_0, a10 + a11,
                              fma(d_1, a12 + a13,
                              fma(d_4, a20 + a21,
                                  d_5 * (a22 + a23))));
            const float neg = fma(sy0, m_0, fma(sy1, m_1, fma(sy2, m_4, sy3 * m_5)));
            acc[r] = fma(dm.x, pos, fma(-dm.y, neg, acc[r]));
        }
    }
}

kernel void kernel_evon_mv_q5_k_f32(
        constant EvonMvArgs &args [[buffer(0)]],
        device const uchar *w     [[buffer(1)]],
        device const float *x     [[buffer(2)]],
        device float *y           [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint NR0 = 4u;
    const uint row0 = (tgpig * 4u + sg) * NR0;
    if (row0 >= args.n) return;
    float acc[NR0];
    evon_q5_k_mv_body<NR0>(w, x, args.k, args.n, row0, lane, acc);
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < args.n) {
            y[row0 + r] = s;
        }
    }
}

kernel void kernel_evon_mv_q5_k_f32_nr2(
        constant EvonMvArgs &args [[buffer(0)]],
        device const uchar *w     [[buffer(1)]],
        device const float *x     [[buffer(2)]],
        device float *y           [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint NR0 = 2u;
    const uint row0 = (tgpig * 4u + sg) * NR0;
    if (row0 >= args.n) return;
    float acc[NR0];
    evon_q5_k_mv_body<NR0>(w, x, args.k, args.n, row0, lane, acc);
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < args.n) {
            y[row0 + r] = s;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Grouped HC RMSNorm & fused HC_POST + RMSNorm(next)
//    hc threadgroups, 256 threads/TG
// ---------------------------------------------------------------------------

kernel void kernel_evon_mega_hc_norm(
        constant EvonHcNormArgs &args [[buffer(0)]],
        device const float *res_hc    [[buffer(1)]],
        device const float *w_norm    [[buffer(2)]],
        device float *xn_out          [[buffer(3)]],
        uint s    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    if (s >= args.hc) return;
    const uint base = s * args.n_embd;
    device const float *xr = res_hc + base;
    device const float *wr = w_norm + base;
    device float *yr = xn_out + base;

    float sum_sq = 0.0f;
    for (uint i = tid; i < args.n_embd; i += 256u) {
        const float v = xr[i];
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float tg_red[8];
    if (lane == 0u) tg_red[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = (sg == 0u) ? simd_sum(lane < 8u ? tg_red[lane] : 0.0f) : 0.0f;
    if (tid == 0u) tg_red[0] = 1.0f / sqrt(total_sq / float(args.n_embd) + args.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_red[0];

    for (uint i = tid; i < args.n_embd; i += 256u) {
        yr[i] = xr[i] * inv_rms * wr[i];
    }
}

kernel void kernel_evon_mega_hc_post_norm(
        constant EvonHcNormArgs &args [[buffer(0)]],
        device float *res_hc          [[buffer(1)]],
        device const float *block_out [[buffer(2)]],
        device const float *inject    [[buffer(3)]],
        device const float *w_norm_n  [[buffer(4)]],
        device float *xn_out          [[buffer(5)]],
        uint s    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    if (s >= args.hc) return;
    const uint base = s * args.n_embd;
    const float inj = inject[s];
    device float *rr = res_hc + base;
    device const float *wr = w_norm_n + base;
    device float *yr = xn_out + base;

    float sum_sq = 0.0f;
    for (uint i = tid; i < args.n_embd; i += 256u) {
        const float v = fma(block_out[i], inj, rr[i]);
        rr[i] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float tg_red[8];
    if (lane == 0u) tg_red[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = (sg == 0u) ? simd_sum(lane < 8u ? tg_red[lane] : 0.0f) : 0.0f;
    if (tid == 0u) tg_red[0] = 1.0f / sqrt(total_sq / float(args.n_embd) + args.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_red[0];

    for (uint i = tid; i < args.n_embd; i += 256u) {
        yr[i] = rr[i] * inv_rms * wr[i];
    }
}

// ---------------------------------------------------------------------------
// 5. Fused single-token DeltaNet mega-kernel (32 TGs x 128 threads)
//    conv1d(k=4) + SiLU + L2_norm(q,k) + EVBA(beta,gate) + S[128x128] + EVDN
//    Double-buffered conv_state_in -> conv_state_out for 100% race-free update.
// ---------------------------------------------------------------------------

kernel void kernel_evon_mega_gdn_step(
        constant EvonGdnStepArgs &args [[buffer(0)]],
        device const float *qkvz       [[buffer(1)]],
        device const float *ba         [[buffer(2)]],
        device const float *conv_in    [[buffer(3)]],
        device float *conv_out         [[buffer(4)]],
        device const float *conv_w     [[buffer(5)]],
        device const float *ssm_dt     [[buffer(6)]],
        device const float *ssm_a      [[buffer(7)]],
        device const float *ssm_norm   [[buffer(8)]],
        device float *state            [[buffer(9)]],
        device float *out              [[buffer(10)]],
        uint h    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint n_k_heads = args.n_k_heads;
    const uint n_v_heads = args.n_v_heads;
    const uint D = args.head_dim; // 128 for Qwen4-35B-A3B
    if (h >= n_v_heads || D != 128u) return;

    const uint key_dim = n_k_heads * D;
    const uint value_dim = n_v_heads * D;
    const uint conv_dim = 2u * key_dim + value_dim;
    const uint kh = h % n_k_heads;

    threadgroup float tg_q[128];
    threadgroup float tg_k[128];
    threadgroup float tg_v[128];
    threadgroup float tg_y[128];
    threadgroup float tg_red[4];
    threadgroup float tg_scalar[4]; // [inv_q, inv_k, beta, g_exp]

    // Phase 1: depthwise conv1d(k=4) + SiLU + race-free state shift
    const uint c_q = kh * D + tid;
    const uint c_k = key_dim + kh * D + tid;
    const uint c_v = 2u * key_dim + h * D + tid;

    const float qs0 = conv_in[c_q];
    const float qs1 = conv_in[conv_dim + c_q];
    const float qs2 = conv_in[2u * conv_dim + c_q];
    const float qx3 = qkvz[c_q];
    const float4 qw = *(device const float4 *)(conv_w + c_q * 4u);
    const float q_raw = evon_silu(dot(float4(qs0, qs1, qs2, qx3), qw));

    const float ks0 = conv_in[c_k];
    const float ks1 = conv_in[conv_dim + c_k];
    const float ks2 = conv_in[2u * conv_dim + c_k];
    const float kx3 = qkvz[c_k];
    const float4 kw = *(device const float4 *)(conv_w + c_k * 4u);
    const float k_raw = evon_silu(dot(float4(ks0, ks1, ks2, kx3), kw));

    const float vs0 = conv_in[c_v];
    const float vs1 = conv_in[conv_dim + c_v];
    const float vs2 = conv_in[2u * conv_dim + c_v];
    const float vx3 = qkvz[c_v];
    const float4 vw = *(device const float4 *)(conv_w + c_v * 4u);
    tg_v[tid] = evon_silu(dot(float4(vs0, vs1, vs2, vx3), vw));

    // Unique writer per conv_state_out element (no inter-TG race)
    if (h < n_k_heads) {
        conv_out[c_q] = qs1;
        conv_out[conv_dim + c_q] = qs2;
        conv_out[2u * conv_dim + c_q] = qx3;
        conv_out[c_k] = ks1;
        conv_out[conv_dim + c_k] = ks2;
        conv_out[2u * conv_dim + c_k] = kx3;
    }
    conv_out[c_v] = vs1;
    conv_out[conv_dim + c_v] = vs2;
    conv_out[2u * conv_dim + c_v] = vx3;

    // L2 norm reduction for q & k
    float q2 = simd_sum(q_raw * q_raw);
    if (lane == 0u) tg_red[sg] = q2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_scalar[0] = 1.0f / sqrt(tot + args.eps);
    }
    float k2 = simd_sum(k_raw * k_raw);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) tg_red[sg] = k2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
        if (lane == 0u) {
            tg_scalar[1] = 1.0f / sqrt(tot + args.eps);
            tg_scalar[2] = evon_sigmoid(ba[h]);
            const float xg = ba[n_v_heads + h] + ssm_dt[h];
            const float sp = (xg > 20.0f) ? xg : log(1.0f + exp(xg));
            tg_scalar[3] = exp(sp * ssm_a[h]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tg_q[tid] = q_raw * tg_scalar[0];
    tg_k[tid] = k_raw * tg_scalar[1];
    const float beta = tg_scalar[2];
    const float g_exp = tg_scalar[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: transposed S[128, 128] recurrence (32 rows per simdgroup)
    const float4 k4 = *(threadgroup const float4 *)(tg_k + (lane << 2u));
    const float4 q4 = *(threadgroup const float4 *)(tg_q + (lane << 2u));
    const float scale = 1.0f / sqrt(128.0f);
    device float *s_head = state + ulong(h) * 16384ul;

    for (uint i20 = sg; i20 < 128u; i20 += 4u) {
        device float4 *s_row = (device float4 *)(s_head + i20 * 128u) + lane;
        float4 ls = (*s_row) * g_exp;
        const float s_k = simd_sum(dot(ls, k4));
        const float delta = (tg_v[i20] - s_k) * beta;
        ls = fma(k4, delta, ls);
        *s_row = ls;
        const float y = simd_sum(dot(ls, q4)) * scale;
        if (lane == 0u) tg_y[i20] = y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: fused EVDN (RMSNorm + ssm_norm * sigmoid(z))
    const float yv = tg_y[tid];
    float y2 = simd_sum(yv * yv);
    if (lane == 0u) tg_red[sg] = y2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_scalar[0] = 1.0f / sqrt(tot / 128.0f + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_scalar[0];
    const float zv = qkvz[conv_dim + h * D + tid];
    out[h * D + tid] = (yv * inv_rms) * ssm_norm[tid] * evon_sigmoid(zv);
}
