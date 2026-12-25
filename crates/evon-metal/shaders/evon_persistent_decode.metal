#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Persistent single-dispatch decode mega-kernel (0 Metal encoder barriers!)
// Uses a sense-reversing device atomic grid barrier across resident TGs.
//
// Compile-time toggle: scratch buffer stays plain `device` by default so we
// empirically verify Apple Silicon L1 coherence with the 200-round stress test.
// ---------------------------------------------------------------------------

struct EvonBarrierStressArgs {
    uint n_tgs;
    uint n_rounds;
    uint tpg;
    uint _pad;
};

struct EvonPersistentLayerDesc {
    uint is_recr;
    uint _pad;
    ulong hc_attn_down_off;   // Q8_0 [8192, 260]
    ulong hc_attn_up_off;     // Q4_K [256, 8192]
    ulong hc_attn_norm_off;   // F32  [8192]
    ulong hc_ffn_down_off;    // Q8_0 [8192, 260]
    ulong hc_ffn_up_off;      // Q4_K [256, 8192]
    ulong hc_ffn_norm_off;    // F32  [8192]
    ulong attn_qkv_gate_off;  // Q4_K [2048, 12288] (if is_recr)
    ulong ssm_beta_alpha_off; // Q8_0 [2048, 64]    (if is_recr)
    ulong ssm_conv1d_off;     // F32  [4, 8192]     (if is_recr)
    ulong ssm_dt_off;         // F32  [32]          (if is_recr)
    ulong ssm_a_off;          // F32  [32]          (if is_recr)
    ulong ssm_norm_off;       // F32  [128]         (if is_recr)
    ulong ssm_out_off;        // Q4_K [4096, 2048]  (if is_recr)
    ulong ffn_gate_inp_off;       // F32  [2048, 256]
    ulong ffn_gate_inp_shexp_off; // F32  [2048]
    ulong ffn_gate_shexp_off;     // Q8_0 [2048, 512]
    ulong ffn_up_shexp_off;       // Q8_0 [2048, 512]
    ulong ffn_down_shexp_off;     // Q8_0 [512, 2048]
    uint gdn_slot;
    uint _pad2;
};

struct EvonPersistentDecodeArgs {
    uint n_layers;
    uint n_tgs;
    uint include_ffn_shexp;
    uint _pad;
    ulong output_weight_off; // Q5_K [2048, 248320]
    float rms_eps;
    uint _pad2;
};

// Scratch layout (all 16-byte aligned offsets in f32 elements, total 38,400 floats = 150 KiB)
constant uint OFF_RES_HC       =     0u; // 8192
constant uint OFF_XN           =  8192u; // 8192
constant uint OFF_LO           = 16384u; //  256
constant uint OFF_INJ          = 16640u; //   16 (4 used)
constant uint OFF_MIXED        = 16656u; // 2048
constant uint OFF_QKVZ         = 18704u; // 12288
constant uint OFF_BA           = 30992u; //   64
constant uint OFF_GDN_OUT      = 31056u; // 4096
constant uint OFF_BLK_OUT      = 35152u; // 2048
constant uint OFF_SHEXP_MID    = 37200u; //  512
constant uint OFF_ROUTER_LOGIT = 37712u; //  256
constant uint OFF_SHEXP_GATE   = 37968u; //    4

inline float evp_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float evp_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Monotonic phase-counter device-scope barrier across all `n_tgs` threadgroups.
// `bar_state[0]` = arrival count, `bar_state[32]` = phase counter (distinct 128B cache lines).
// Uses `atomic_fetch_add_explicit(bar_sense, 0u, ...)` because Apple7 L1 caches
// `atomic_load_explicit(..., relaxed)` for ~7-21 ms, whereas an atomic RMW hits L2 immediately.
inline void evon_grid_barrier(
        device atomic_uint *bar_count,
        device atomic_uint *bar_sense,
        uint n_tgs,
        uint tid,
        thread uint &phase) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        uint arrived = atomic_fetch_add_explicit(bar_count, 1u, memory_order_relaxed);
        if (arrived + 1u == n_tgs) {
            atomic_store_explicit(bar_count, 0u, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(bar_sense, phase + 1u, memory_order_relaxed);
        } else {
            while (atomic_fetch_add_explicit(bar_sense, 0u, memory_order_relaxed) == phase) {}
        }
    }
    phase += 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

inline uint evon_grid_barrier_checked(
        device atomic_uint *bar_count,
        device atomic_uint *bar_sense,
        uint n_tgs,
        uint tid,
        thread uint &phase,
        device atomic_uint *spin_out) {
    uint timed_out = 0u;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        uint arrived = atomic_fetch_add_explicit(bar_count, 1u, memory_order_relaxed);
        if (arrived + 1u == n_tgs) {
            atomic_store_explicit(bar_count, 0u, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(bar_sense, phase + 1u, memory_order_relaxed);
        } else {
            uint spins = 0u;
            while (atomic_fetch_add_explicit(bar_sense, 0u, memory_order_relaxed) == phase) {
                if (++spins > 2000000u) {
                    timed_out = 1u;
                    break;
                }
            }
            atomic_fetch_add_explicit(spin_out, spins, memory_order_relaxed);
        }
    }
    phase += 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return timed_out;
}

// ---------------------------------------------------------------------------
// 1. Cross-core coherence & latency stress test kernel
// ---------------------------------------------------------------------------

kernel void kernel_evon_grid_barrier_stress(
        constant EvonBarrierStressArgs &args           [[buffer(0)]],
        coherent(device) device uint *scratch          [[buffer(1)]],
        device atomic_uint *bar_state                  [[buffer(2)]],
        device atomic_uint *err_count                  [[buffer(3)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]]) {
    const uint n_tgs = args.n_tgs;
    const uint tpg = args.tpg;
    if (tg_id >= n_tgs || tid >= tpg) return;

    device atomic_uint *bar_count = bar_state + 0u;
    device atomic_uint *bar_sense = bar_state + 32u;
    uint phase = 0u;
    const uint peer_tg = (tg_id + 1u) % n_tgs;

    for (uint r = 0u; r < args.n_rounds; ++r) {
        const uint val = r * 100000u + tg_id * 1024u + tid + 1u;
        scratch[tg_id * tpg + tid] = val;
        uint to1 = evon_grid_barrier_checked(bar_count, bar_sense, n_tgs, tid, phase, err_count + 2u);
        if (to1 != 0u) {
            atomic_fetch_add_explicit(err_count + 1u, 1u, memory_order_relaxed);
            return;
        }

        const uint got = scratch[peer_tg * tpg + tid];
        const uint exp = r * 100000u + peer_tg * 1024u + tid + 1u;
        if (got != exp) {
            atomic_fetch_add_explicit(err_count, 1u, memory_order_relaxed);
        }
        uint to2 = evon_grid_barrier_checked(bar_count, bar_sense, n_tgs, tid, phase, err_count + 2u);
        if (to2 != 0u) {
            atomic_fetch_add_explicit(err_count + 1u, 1u, memory_order_relaxed);
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Inline quantized matvec building blocks (identical math to Stage 2A)
// ---------------------------------------------------------------------------

template <uint NR0>
inline void evp_q8_0_row_dot(
        device const uchar *w,
        threadgroup const float *x,
        uint k,
        uint n,
        uint row0,
        uint lane,
        thread float (&acc)[NR0]) {
    const uint nb = k >> 5u;
    const ulong row_bytes = ulong(nb) * 34ul;
    const uint ix = lane >> 3u;
    const uint il = lane & 7u;

    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) acc[r] = 0.0f;

    const bool full = (row0 + NR0 <= n);
    device const uchar *w_base = w + ulong(row0) * row_bytes;

    for (uint ib = ix; ib < nb; ib += 4u) {
        const float4 xv = *(threadgroup const float4 *)(x + (ib << 5u) + (il << 2u));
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

template <uint NR0>
inline void evp_q4_k_row_dot(
        device const uchar *w,
        threadgroup const float *x,
        uint k,
        uint n,
        uint row0,
        uint lane,
        thread float (&acc)[NR0]) {
    constexpr ushort kmask1 = 0x3f3fu;
    constexpr ushort kmask2 = 0x0f0fu;
    constexpr ushort kmask3 = 0xc0c0u;

    const uint nb = k >> 8u;
    const ulong row_bytes = ulong(nb) * 144ul;
    const uint ix = lane >> 3u;
    const uint it = lane & 7u;
    const uint iq = it >> 2u;
    const uint ir = it & 3u;

    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) acc[r] = 0.0f;

    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qs_lane_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);
    const bool full = (row0 + NR0 <= n);
    device const uchar *w_base = w + ulong(row0) * row_bytes;

    for (uint ib = ix; ib < nb; ib += 4u) {
        threadgroup const float *y4 = x + (ib << 8u) + y_lane_off;
        const ulong blk_off = ulong(ib) * 144ul;

        // Low half (yl, q1) — keeps only 4 float4s live instead of 16!
        {
            const float4 yl_a = *(threadgroup const float4 *)(y4 + 0u);
            const float4 yl_b = *(threadgroup const float4 *)(y4 + 4u);
            const float4 yl_c = *(threadgroup const float4 *)(y4 + 32u);
            const float4 yl_d = *(threadgroup const float4 *)(y4 + 36u);
            const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
            const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);

            #pragma unroll
            for (uint r = 0u; r < NR0; ++r) {
                if (!full && row0 + r >= n) continue;
                device const uchar *blk = (full ? (w_base + ulong(r) * row_bytes) : (w + ulong(row0 + r) * row_bytes)) + blk_off;
                const float2 dm = float2(*(device const half2 *)blk);
                device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
                const ushort sc16_0 = sc[0] & kmask1;
                const ushort sc16_1 = sc[2] & kmask1;
                const float d_0 = float(sc16_0 & 0xFFu);
                const float d_1 = float(sc16_0 >> 8u);
                const float m_0 = float(sc16_1 & 0xFFu);
                const float m_1 = float(sc16_1 >> 8u);
                const ushort4 q1 = *(device const ushort4 *)(blk + qs_lane_off);

                const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), float4(q1 & 0x000Fu));
                const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), float4(q1 & 0x0F00u));
                const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), float4(q1 & 0x00F0u));
                const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), float4(q1 & 0xF000u));

                const float pos = fma(d_0, fma(a11, 1.0f / 256.0f, a10),
                                      d_1 * (1.0f / 16.0f) * fma(a13, 1.0f / 256.0f, a12));
                const float neg = fma(sy0, m_0, sy1 * m_1);
                acc[r] = fma(dm.x, pos, fma(-dm.y, neg, acc[r]));
            }
        }

        // High half (yh, q2) — reuses the same register slots.
        {
            const float4 yh_a = *(threadgroup const float4 *)(y4 + 128u);
            const float4 yh_b = *(threadgroup const float4 *)(y4 + 132u);
            const float4 yh_c = *(threadgroup const float4 *)(y4 + 160u);
            const float4 yh_d = *(threadgroup const float4 *)(y4 + 164u);
            const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
            const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);

            #pragma unroll
            for (uint r = 0u; r < NR0; ++r) {
                if (!full && row0 + r >= n) continue;
                device const uchar *blk = (full ? (w_base + ulong(r) * row_bytes) : (w + ulong(row0 + r) * row_bytes)) + blk_off;
                const float2 dm = float2(*(device const half2 *)blk);
                device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
                const ushort s0 = sc[0];
                const ushort s2 = sc[2];
                const ushort s4 = sc[4];
                const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
                const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
                const float d_4 = float(sc16_2 & 0xFFu);
                const float d_5 = float(sc16_2 >> 8u);
                const float m_4 = float(sc16_3 & 0xFFu);
                const float m_5 = float(sc16_3 >> 8u);
                const ushort4 q2 = *(device const ushort4 *)(blk + qs_lane_off + 64u);

                const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), float4(q2 & 0x000Fu));
                const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), float4(q2 & 0x0F00u));
                const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), float4(q2 & 0x00F0u));
                const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), float4(q2 & 0xF000u));

                const float pos = fma(d_4, fma(a21, 1.0f / 256.0f, a20),
                                      d_5 * (1.0f / 16.0f) * fma(a23, 1.0f / 256.0f, a22));
                const float neg = fma(sy2, m_4, sy3 * m_5);
                acc[r] = fma(dm.x, pos, fma(-dm.y, neg, acc[r]));
            }
        }
    }
}

template <uint NR0>
inline void evp_q5_k_row_dot(
        device const uchar *w,
        threadgroup const float *x,
        uint k,
        uint n,
        uint row0,
        uint lane,
        thread float (&acc)[NR0]) {
    constexpr ushort kmask1 = 0x3f3fu;
    constexpr ushort kmask2 = 0x0f0fu;
    constexpr ushort kmask3 = 0xc0c0u;

    const uint nb = k >> 8u;
    const ulong row_bytes = ulong(nb) * 176ul;
    const uint ix = lane >> 3u;
    const uint it = lane & 7u;
    const uint iq = it >> 2u;
    const uint ir = it & 3u;

    const uchar hm1 = uchar(1u << (2u * iq));
    const uchar hm2 = uchar(hm1 << 1u);
    const uchar hm3 = uchar(hm1 << 4u);
    const uchar hm4 = uchar(hm2 << 4u);

    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) acc[r] = 0.0f;

    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qh_lane_off = 16u + (ir << 3u);
    const uint qs_lane_off = 48u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);
    const bool full = (row0 + NR0 <= n);
    device const uchar *w_base = w + ulong(row0) * row_bytes;

    for (uint ib = ix; ib < nb; ib += 4u) {
        threadgroup const float *y4 = x + (ib << 8u) + y_lane_off;
        const ulong blk_off = ulong(ib) * 176ul;

        // Low half (yl, q1, hm1/hm2)
        {
            const float4 yl_a = *(threadgroup const float4 *)(y4 + 0u);
            const float4 yl_b = *(threadgroup const float4 *)(y4 + 4u);
            const float4 yl_c = *(threadgroup const float4 *)(y4 + 32u);
            const float4 yl_d = *(threadgroup const float4 *)(y4 + 36u);
            const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
            const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);

            #pragma unroll
            for (uint r = 0u; r < NR0; ++r) {
                if (!full && row0 + r >= n) continue;
                device const uchar *blk = (full ? (w_base + ulong(r) * row_bytes) : (w + ulong(row0 + r) * row_bytes)) + blk_off;
                const float2 dm = float2(*(device const half2 *)blk);
                device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
                const ushort sc16_0 = sc[0] & kmask1;
                const ushort sc16_1 = sc[2] & kmask1;
                const float d_0 = float(sc16_0 & 0xFFu);
                const float d_1 = float(sc16_0 >> 8u);
                const float m_0 = float(sc16_1 & 0xFFu);
                const float m_1 = float(sc16_1 >> 8u);

                const ushort4 q1 = *(device const ushort4 *)(blk + qs_lane_off);
                const uchar4 h0 = *(device const uchar4 *)(blk + qh_lane_off);
                const uchar4 h1 = *(device const uchar4 *)(blk + qh_lane_off + 4u);

                const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), float4(q1 & 0x000Fu))
                                + (dot(yl_a, float4(h0 & hm1)) + dot(yl_b, float4(h1 & hm1))) * (16.0f / float(hm1));
                const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), float4(q1 & 0x0F00u)) * (1.0f / 256.0f);
                const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), float4(q1 & 0x00F0u)) * (1.0f / 16.0f)
                                + (dot(yl_c, float4(h0 & hm2)) + dot(yl_d, float4(h1 & hm2))) * (16.0f / float(hm2));
                const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), float4(q1 & 0xF000u)) * (1.0f / 4096.0f);

                const float pos = fma(d_0, a10 + a11, d_1 * (a12 + a13));
                const float neg = fma(sy0, m_0, sy1 * m_1);
                acc[r] = fma(dm.x, pos, fma(-dm.y, neg, acc[r]));
            }
        }

        // High half (yh, q2, hm3/hm4)
        {
            const float4 yh_a = *(threadgroup const float4 *)(y4 + 128u);
            const float4 yh_b = *(threadgroup const float4 *)(y4 + 132u);
            const float4 yh_c = *(threadgroup const float4 *)(y4 + 160u);
            const float4 yh_d = *(threadgroup const float4 *)(y4 + 164u);
            const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
            const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);

            #pragma unroll
            for (uint r = 0u; r < NR0; ++r) {
                if (!full && row0 + r >= n) continue;
                device const uchar *blk = (full ? (w_base + ulong(r) * row_bytes) : (w + ulong(row0 + r) * row_bytes)) + blk_off;
                const float2 dm = float2(*(device const half2 *)blk);
                device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
                const ushort s0 = sc[0];
                const ushort s2 = sc[2];
                const ushort s4 = sc[4];
                const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
                const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
                const float d_4 = float(sc16_2 & 0xFFu);
                const float d_5 = float(sc16_2 >> 8u);
                const float m_4 = float(sc16_3 & 0xFFu);
                const float m_5 = float(sc16_3 >> 8u);

                const ushort4 q2 = *(device const ushort4 *)(blk + qs_lane_off + 64u);
                const uchar4 h0 = *(device const uchar4 *)(blk + qh_lane_off);
                const uchar4 h1 = *(device const uchar4 *)(blk + qh_lane_off + 4u);

                const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), float4(q2 & 0x000Fu))
                                + (dot(yh_a, float4(h0 & hm3)) + dot(yh_b, float4(h1 & hm3))) * (16.0f / float(hm3));
                const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), float4(q2 & 0x0F00u)) * (1.0f / 256.0f);
                const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), float4(q2 & 0x00F0u)) * (1.0f / 16.0f)
                                + (dot(yh_c, float4(h0 & hm4)) + dot(yh_d, float4(h1 & hm4))) * (16.0f / float(hm4));
                const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), float4(q2 & 0xF000u)) * (1.0f / 4096.0f);

                const float pos = fma(d_4, a20 + a21, d_5 * (a22 + a23));
                const float neg = fma(sy2, m_4, sy3 * m_5);
                acc[r] = fma(dm.x, pos, fma(-dm.y, neg, acc[r]));
            }
        }
    }
}

inline void evp_load_tg(
        threadgroup float *dst,
        coherent(device) device const float *src,
        uint count,
        uint tid,
        uint tpg) {
    const uint n4 = count >> 2u;
    threadgroup float4 *dst4 = (threadgroup float4 *)dst;
    coherent(device) device const float4 *src4 = (coherent(device) device const float4 *)src;
    for (uint j = tid; j < n4; j += tpg) {
        dst4[j] = src4[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// TG-cooperative split-K `hc_down` across ALL `n_tgs` threadgroups:
// Each TG owns distinct rows (`260 / 32 = 8.125` waves, `260 / 64 = 4.06` waves),
// and all `n_sg` simdgroups cooperatively split `nb = 256` Q8_0 blocks.
inline void evp_hc_down_tg_coop(
        device const uchar *w,
        coherent(device) device const float *xn,
        coherent(device) device float *lo_out,
        coherent(device) device float *inj_out,
        threadgroup float *tg_red,
        uint tg_id,
        uint n_tgs,
        uint tid,
        uint sg,
        uint n_sg,
        uint lane) {
    constexpr uint N_LO = 256u;
    constexpr uint HC = 4u;
    constexpr uint TOTAL_N = N_LO + HC;
    constexpr uint NB = 256u; // 8192 / 32
    constexpr ulong ROW_BYTES = ulong(NB) * 34ul;
    constexpr float INV_HC = 0.25f;

    const uint ix = lane >> 3u;
    const uint il = lane & 7u;

    for (uint row = tg_id; row < TOTAL_N; row += n_tgs) {
        device const uchar *w_row = w + ulong(row) * ROW_BYTES;
        float acc = 0.0f;
        for (uint ib = sg * 4u + ix; ib < NB; ib += n_sg * 4u) {
            const float4 xv = *(coherent(device) device const float4 *)(xn + (ib << 5u) + (il << 2u));
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = float(*(device const half *)blk);
            const char4 q4 = char4(*(device const packed_char4 *)(blk + 2u + (il << 2u)));
            acc = fma(dot(float4(q4), xv), d, acc);
        }
        const float s_sg = simd_sum(acc);
        if (lane == 0u) tg_red[sg] = s_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float total = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f);
            if (lane == 0u) {
                const float u = total * INV_HC;
                if (row < N_LO) {
                    lo_out[row] = evp_silu(u);
                } else {
                    inj_out[row - N_LO] = 2.0f * evp_sigmoid(u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    (void)tid;
}

inline void evp_hc_up_mix(
        device const uchar *w_up,
        threadgroup const float *lo,
        coherent(device) device const float *xn,
        coherent(device) device float *mixed_out,
        uint sg_global,
        uint total_sg,
        uint lane) {
    constexpr ushort kmask1 = 0x3f3fu;
    constexpr ushort kmask2 = 0x0f0fu;
    constexpr ushort kmask3 = 0xc0c0u;

    const uint it = lane & 7u;
    const uint iq_b = it >> 2u;
    const uint ir_b = it & 3u;
    const uint s = lane >> 3u;
    const uint y_lane_off_b = (iq_b << 6u) + (ir_b << 3u);
    const uint qs_lane_off_b = 16u + (iq_b << 5u) + (ir_b << 3u);
    const uint sc_lane_off_b = 4u + (iq_b << 1u);

    threadgroup const float *y4 = lo + y_lane_off_b;

    for (uint i = sg_global; i < 2048u; i += total_sg) {
        const uint row = s * 2048u + i;
        device const uchar *blk = w_up + ulong(row) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const ushort *sc = (device const ushort *)(blk + sc_lane_off_b);
        const ushort s0 = sc[0];
        const ushort s2 = sc[2];
        const ushort s4 = sc[4];

        float g_part = 0.0f;
        // Low half (lo[0..40], q1)
        {
            const float4 yl_a = *(threadgroup const float4 *)(y4 + 0u);
            const float4 yl_b = *(threadgroup const float4 *)(y4 + 4u);
            const float4 yl_c = *(threadgroup const float4 *)(y4 + 32u);
            const float4 yl_d = *(threadgroup const float4 *)(y4 + 36u);
            const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
            const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
            const ushort sc16_0 = s0 & kmask1;
            const ushort sc16_1 = s2 & kmask1;
            const float d_0 = float(sc16_0 & 0xFFu);
            const float d_1 = float(sc16_0 >> 8u);
            const float m_0 = float(sc16_1 & 0xFFu);
            const float m_1 = float(sc16_1 >> 8u);
            const ushort4 q1 = *(device const ushort4 *)(blk + qs_lane_off_b);
            const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), float4(q1 & 0x000Fu));
            const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), float4(q1 & 0x0F00u));
            const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), float4(q1 & 0x00F0u));
            const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), float4(q1 & 0xF000u));
            const float pos = fma(d_0, fma(a11, 1.0f / 256.0f, a10),
                                  d_1 * (1.0f / 16.0f) * fma(a13, 1.0f / 256.0f, a12));
            g_part = fma(dm.x, pos, -dm.y * fma(sy0, m_0, sy1 * m_1));
        }
        // High half (lo[128..168], q2)
        {
            const float4 yh_a = *(threadgroup const float4 *)(y4 + 128u);
            const float4 yh_b = *(threadgroup const float4 *)(y4 + 132u);
            const float4 yh_c = *(threadgroup const float4 *)(y4 + 160u);
            const float4 yh_d = *(threadgroup const float4 *)(y4 + 164u);
            const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
            const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);
            const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
            const float d_4 = float(sc16_2 & 0xFFu);
            const float d_5 = float(sc16_2 >> 8u);
            const float m_4 = float(sc16_3 & 0xFFu);
            const float m_5 = float(sc16_3 >> 8u);
            const ushort4 q2 = *(device const ushort4 *)(blk + qs_lane_off_b + 64u);
            const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), float4(q2 & 0x000Fu));
            const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), float4(q2 & 0x0F00u));
            const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), float4(q2 & 0x00F0u));
            const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), float4(q2 & 0xF000u));
            const float pos = fma(d_4, fma(a21, 1.0f / 256.0f, a20),
                                  d_5 * (1.0f / 16.0f) * fma(a23, 1.0f / 256.0f, a22));
            g_part = fma(dm.x, pos, fma(-dm.y, fma(sy2, m_4, sy3 * m_5), g_part));
        }

        g_part += simd_shuffle_xor(g_part, 4u);
        g_part += simd_shuffle_xor(g_part, 2u);
        g_part += simd_shuffle_xor(g_part, 1u);

        float contrib = (it == 0u) ? (xn[row] * evp_sigmoid(g_part)) : 0.0f;
        const float mixed = simd_sum(contrib);
        if (lane == 0u) mixed_out[i] = mixed * 0.25f;
    }
}

// ---------------------------------------------------------------------------
// 3. Persistent single-dispatch 40-layer decode mega-kernel
//    Grid: n_tgs TGs x 256 threads (8 simdgroups / TG).
//    Total Metal dispatches = 1, total Metal encoder barriers = 0!
// ---------------------------------------------------------------------------

// Shared 40-layer persistent trunk (HC + DeltaNet + optional F32 router & Q8_0 shexp).
// Uses `tg_x[4096]` (16 KiB) so 2 resident TGs/core fit on Apple M1 Max.
inline void evp_run_trunk(
        constant EvonPersistentDecodeArgs &args,
        device const EvonPersistentLayerDesc *descs,
        device const uchar *weights,
        coherent(device) device float *scratch,
        device const float *conv_in,
        device float *conv_out,
        device float *ssm_state,
        device atomic_uint *bar_count,
        device atomic_uint *bar_sense,
        thread uint &local_sense,
        threadgroup float *tg_x,
        uint tg_id,
        uint tid,
        uint tpg,
        uint sg,
        uint lane) {
    const uint n_tgs = args.n_tgs;
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_global = tg_id * n_sg + sg;

    coherent(device) device float *res_hc   = scratch + OFF_RES_HC;
    coherent(device) device float *xn       = scratch + OFF_XN;
    coherent(device) device float *lo       = scratch + OFF_LO;
    coherent(device) device float *inj      = scratch + OFF_INJ;
    coherent(device) device float *mixed    = scratch + OFF_MIXED;
    coherent(device) device float *qkvz     = scratch + OFF_QKVZ;
    coherent(device) device float *ba       = scratch + OFF_BA;
    coherent(device) device float *gdn_out  = scratch + OFF_GDN_OUT;
    coherent(device) device float *blk_out  = scratch + OFF_BLK_OUT;
    coherent(device) device float *sh_mid   = scratch + OFF_SHEXP_MID;
    coherent(device) device float *r_logits = scratch + OFF_ROUTER_LOGIT;
    coherent(device) device float *sh_gate  = scratch + OFF_SHEXP_GATE;

    threadgroup float *tg_q      = tg_x +   0u; // 128
    threadgroup float *tg_k      = tg_x + 128u; // 128
    threadgroup float *tg_v      = tg_x + 256u; // 128
    threadgroup float *tg_y      = tg_x + 384u; // 128
    threadgroup float *tg_red    = tg_x + 512u; //  32 (max 1024 threads / 32)
    threadgroup float *tg_scalar = tg_x + 544u; //   4

    const float eps = args.rms_eps;

    for (uint il = 0u; il < args.n_layers; ++il) {
        device const EvonPersistentLayerDesc &d = descs[il];

        // Attn HC down (Q8_0 [8192, 260] + EVHC): TG-cooperative across ALL n_tgs TGs!
        evp_hc_down_tg_coop(weights + d.hc_attn_down_off, xn, lo, inj, tg_red,
                            tg_id, n_tgs, tid, sg, n_sg, lane);
        evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

        // Attn HC up_mix (Q4_K [256, 8192]): load lo[256] once into SRAM
        evp_load_tg(tg_x, lo, 256u, tid, tpg);
        evp_hc_up_mix(weights + d.hc_attn_up_off, tg_x, xn, mixed, sg_global, total_sg, lane);
        evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

        if (d.is_recr != 0u) {
            // Load mixed[2048] once into SRAM for both attn_qkv_gate (NR0=2) and ssm_beta_alpha
            evp_load_tg(tg_x, mixed, 2048u, tid, tpg);
            device const uchar *w_qkv = weights + d.attn_qkv_gate_off;
            for (uint row0 = sg_global * 2u; row0 < 12288u; row0 += total_sg * 2u) {
                float acc[2];
                evp_q4_k_row_dot<2u>(w_qkv, tg_x, 2048u, 12288u, row0, lane, acc);
                #pragma unroll
                for (uint r = 0u; r < 2u; ++r) {
                    const float s = simd_sum(acc[r]);
                    if (lane == 0u && row0 + r < 12288u) qkvz[row0 + r] = s;
                }
            }
            if (sg_global * 4u < 64u) {
                const uint row0 = sg_global * 4u;
                float acc[4];
                evp_q8_0_row_dot<4u>(weights + d.ssm_beta_alpha_off, tg_x, 2048u, 64u, row0, lane, acc);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    const float s = simd_sum(acc[r]);
                    if (lane == 0u && row0 + r < 64u) ba[row0 + r] = s;
                }
            }
            evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

            // Fused DeltaNet step (grid-stride across 32 value heads, all n_sg simdgroups in Phase 2)
            device const float *conv_w = (device const float *)(weights + d.ssm_conv1d_off);
            device const float *ssm_dt = (device const float *)(weights + d.ssm_dt_off);
            device const float *ssm_a  = (device const float *)(weights + d.ssm_a_off);
            device const float *ssm_n  = (device const float *)(weights + d.ssm_norm_off);
            const ulong cv_base = ulong(d.gdn_slot) * 3ul * 8192ul;
            const ulong st_base = ulong(d.gdn_slot) * 32ul * 16384ul;
            device const float *c_in  = conv_in + cv_base;
            device float       *c_out = conv_out + cv_base;
            device float       *st    = ssm_state + st_base;

            for (uint h = tg_id; h < 32u; h += n_tgs) {
                const uint kh = h & 15u;
                const uint conv_dim = 8192u;
                const uint key_dim = 2048u;

                float q_raw = 0.0f;
                float k_raw = 0.0f;
                if (tid < 128u) {
                    const uint c_q = kh * 128u + tid;
                    const uint c_k = key_dim + kh * 128u + tid;
                    const uint c_v = 2u * key_dim + h * 128u + tid;

                    const float qs0 = c_in[c_q];
                    const float qs1 = c_in[conv_dim + c_q];
                    const float qs2 = c_in[2u * conv_dim + c_q];
                    const float qx3 = qkvz[c_q];
                    q_raw = evp_silu(dot(float4(qs0, qs1, qs2, qx3), *(device const float4 *)(conv_w + c_q * 4u)));

                    const float ks0 = c_in[c_k];
                    const float ks1 = c_in[conv_dim + c_k];
                    const float ks2 = c_in[2u * conv_dim + c_k];
                    const float kx3 = qkvz[c_k];
                    k_raw = evp_silu(dot(float4(ks0, ks1, ks2, kx3), *(device const float4 *)(conv_w + c_k * 4u)));

                    const float vs0 = c_in[c_v];
                    const float vs1 = c_in[conv_dim + c_v];
                    const float vs2 = c_in[2u * conv_dim + c_v];
                    const float vx3 = qkvz[c_v];
                    tg_v[tid] = evp_silu(dot(float4(vs0, vs1, vs2, vx3), *(device const float4 *)(conv_w + c_v * 4u)));

                    if (h < 16u) {
                        c_out[c_q] = qs1;
                        c_out[conv_dim + c_q] = qs2;
                        c_out[2u * conv_dim + c_q] = qx3;
                        c_out[c_k] = ks1;
                        c_out[conv_dim + c_k] = ks2;
                        c_out[2u * conv_dim + c_k] = kx3;
                    }
                    c_out[c_v] = vs1;
                    c_out[conv_dim + c_v] = vs2;
                    c_out[2u * conv_dim + c_v] = vx3;
                }

                float q2 = simd_sum(q_raw * q_raw);
                if (sg < 4u && lane == 0u) tg_red[sg] = q2;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
                    if (lane == 0u) tg_scalar[0] = 1.0f / sqrt(tot + eps);
                }
                float k2 = simd_sum(k_raw * k_raw);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg < 4u && lane == 0u) tg_red[sg] = k2;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
                    if (lane == 0u) {
                        tg_scalar[1] = 1.0f / sqrt(tot + eps);
                        tg_scalar[2] = evp_sigmoid(ba[h]);
                        const float xg = ba[32u + h] + ssm_dt[h];
                        const float sp = (xg > 20.0f) ? xg : log(1.0f + exp(xg));
                        tg_scalar[3] = exp(sp * ssm_a[h]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid < 128u) {
                    tg_q[tid] = q_raw * tg_scalar[0];
                    tg_k[tid] = k_raw * tg_scalar[1];
                }
                const float beta = tg_scalar[2];
                const float g_exp = tg_scalar[3];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Phase 2: all n_sg simdgroups share the 128 rows of S[128, 128]
                const float4 k4 = *(threadgroup const float4 *)(tg_k + (lane << 2u));
                const float4 q4 = *(threadgroup const float4 *)(tg_q + (lane << 2u));
                const float scale = 1.0f / sqrt(128.0f);
                device float *s_head = st + ulong(h) * 16384ul;

                for (uint i20 = sg; i20 < 128u; i20 += n_sg) {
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

                // Phase 3: fused EVDN
                float yv = (tid < 128u) ? tg_y[tid] : 0.0f;
                float y2 = simd_sum(yv * yv);
                if (sg < 4u && lane == 0u) tg_red[sg] = y2;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
                    if (lane == 0u) tg_scalar[0] = 1.0f / sqrt(tot / 128.0f + eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128u) {
                    const float zv = qkvz[conv_dim + h * 128u + tid];
                    gdn_out[h * 128u + tid] = (yv * tg_scalar[0]) * ssm_n[tid] * evp_sigmoid(zv);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

            // ssm_out (Q4_K [4096, 2048], NR0=2 -> 1024 tiles = exact 2.0 waves @ 512 sg)
            evp_load_tg(tg_x, gdn_out, 4096u, tid, tpg);
            device const uchar *w_sout = weights + d.ssm_out_off;
            for (uint row0 = sg_global * 2u; row0 < 2048u; row0 += total_sg * 2u) {
                float acc[2];
                evp_q4_k_row_dot<2u>(w_sout, tg_x, 4096u, 2048u, row0, lane, acc);
                #pragma unroll
                for (uint r = 0u; r < 2u; ++r) {
                    const float s = simd_sum(acc[r]);
                    if (lane == 0u && row0 + r < 2048u) blk_out[row0 + r] = s;
                }
            }
            evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

            // Fused HC_POST + RMSNorm(ffn)
            if (tg_id < 4u) {
                const uint base = tg_id * 2048u;
                const float inj_s = inj[tg_id];
                coherent(device) device float *rr = res_hc + base;
                device const float *wr = (device const float *)(weights + d.hc_ffn_norm_off) + base;
                coherent(device) device float *yr = xn + base;

                float sum_sq = 0.0f;
                for (uint i = tid; i < 2048u; i += tpg) {
                    const float v = fma(blk_out[i], inj_s, rr[i]);
                    rr[i] = v;
                    sum_sq = fma(v, v, sum_sq);
                }
                sum_sq = simd_sum(sum_sq);
                if (lane == 0u) tg_red[sg] = sum_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total_sq = (sg == 0u) ? simd_sum(lane < n_sg ? tg_red[lane] : 0.0f) : 0.0f;
                if (tid == 0u) tg_scalar[0] = 1.0f / sqrt(total_sq / 2048.0f + eps);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float inv_rms = tg_scalar[0];
                for (uint i = tid; i < 2048u; i += tpg) {
                    yr[i] = rr[i] * inv_rms * wr[i];
                }
            }
            evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);
        }

        // FFN HC down -> up_mix (TG-cooperative down + SRAM lo up_mix)
        evp_hc_down_tg_coop(weights + d.hc_ffn_down_off, xn, lo, inj, tg_red,
                            tg_id, n_tgs, tid, sg, n_sg, lane);
        evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

        evp_load_tg(tg_x, lo, 256u, tid, tpg);
        evp_hc_up_mix(weights + d.hc_ffn_up_off, tg_x, xn, mixed, sg_global, total_sg, lane);
        evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

        if (args.include_ffn_shexp != 0u) {
            evp_load_tg(tg_x, mixed, 2048u, tid, tpg);
            // Concurrent: F32 router [2048, 256] + shexp_gate scalar + fused Q8_0 shexp gate/up/SiLU
            device const float *w_r = (device const float *)(weights + d.ffn_gate_inp_off);
            threadgroup const float4 *x4 = (threadgroup const float4 *)tg_x;
            for (uint row = sg_global; row < 256u; row += total_sg) {
                device const float4 *wr4 = (device const float4 *)(w_r + ulong(row) * 2048ul);
                float acc = 0.0f;
                for (uint j = lane; j < 512u; j += 32u) {
                    acc = fma(dot(wr4[j], x4[j]), 1.0f, acc);
                }
                const float s = simd_sum(acc);
                if (lane == 0u) r_logits[row] = s;
            }
            if (sg_global == 0u) {
                device const float4 *ws4 = (device const float4 *)(weights + d.ffn_gate_inp_shexp_off);
                float acc = 0.0f;
                for (uint j = lane; j < 512u; j += 32u) {
                    acc += dot(ws4[j], x4[j]);
                }
                const float s = simd_sum(acc);
                if (lane == 0u) sh_gate[0] = evp_sigmoid(s);
            }
            device const uchar *wg = weights + d.ffn_gate_shexp_off;
            device const uchar *wu = weights + d.ffn_up_shexp_off;
            for (uint row0 = sg_global * 2u; row0 < 512u; row0 += total_sg * 2u) {
                float ag[2], au[2];
                evp_q8_0_row_dot<2u>(wg, tg_x, 2048u, 512u, row0, lane, ag);
                evp_q8_0_row_dot<2u>(wu, tg_x, 2048u, 512u, row0, lane, au);
                #pragma unroll
                for (uint r = 0u; r < 2u; ++r) {
                    const float g = simd_sum(ag[r]);
                    const float u = simd_sum(au[r]);
                    if (lane == 0u && row0 + r < 512u) sh_mid[row0 + r] = evp_silu(g) * u;
                }
            }
            evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

            // Q8_0 shexp down [512, 2048] scaled by sh_gate[0]
            evp_load_tg(tg_x, sh_mid, 512u, tid, tpg);
            device const uchar *wd = weights + d.ffn_down_shexp_off;
            const float sg_val = sh_gate[0];
            for (uint row0 = sg_global * 4u; row0 < 2048u; row0 += total_sg * 4u) {
                float acc[4];
                evp_q8_0_row_dot<4u>(wd, tg_x, 512u, 2048u, row0, lane, acc);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    const float s = simd_sum(acc[r]);
                    if (lane == 0u && row0 + r < 2048u) blk_out[row0 + r] = s * sg_val;
                }
            }
            evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);
        }
    }
}

kernel void kernel_evon_persistent_decode_pass(
        constant EvonPersistentDecodeArgs &args     [[buffer(0)]],
        device const EvonPersistentLayerDesc *descs [[buffer(1)]],
        device const uchar *weights                 [[buffer(2)]],
        coherent(device) device float *scratch      [[buffer(3)]],
        device const float *conv_in                 [[buffer(4)]],
        device float *conv_out                      [[buffer(5)]],
        device float *ssm_state                     [[buffer(6)]],
        device float *logits_out                    [[buffer(7)]],
        device atomic_uint *bar_state               [[buffer(8)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_tgs = args.n_tgs;
    if (tg_id >= n_tgs) return;

    device atomic_uint *bar_count = bar_state + 0u;
    device atomic_uint *bar_sense = bar_state + 32u;
    uint local_sense = 0u;
    threadgroup float tg_x[4096];

    evp_run_trunk(args, descs, weights, scratch, conv_in, conv_out, ssm_state,
                  bar_count, bar_sense, local_sense, tg_x, tg_id, tid, tpg, sg, lane);

    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_global = tg_id * n_sg + sg;
    evp_load_tg(tg_x, scratch + OFF_MIXED, 2048u, tid, tpg);
    device const uchar *w_out = weights + args.output_weight_off;
    for (uint row0 = sg_global * 2u; row0 < 248320u; row0 += total_sg * 2u) {
        float acc[2];
        evp_q5_k_row_dot<2u>(w_out, tg_x, 2048u, 248320u, row0, lane, acc);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u && row0 + r < 248320u) logits_out[row0 + r] = s;
        }
    }
}

// Lean 40-layer trunk without Q5_K lm_head (paired with dedicated mv_q5_k_nr2).
kernel void kernel_evon_persistent_trunk_pass(
        constant EvonPersistentDecodeArgs &args     [[buffer(0)]],
        device const EvonPersistentLayerDesc *descs [[buffer(1)]],
        device const uchar *weights                 [[buffer(2)]],
        coherent(device) device float *scratch      [[buffer(3)]],
        device const float *conv_in                 [[buffer(4)]],
        device float *conv_out                      [[buffer(5)]],
        device float *ssm_state                     [[buffer(6)]],
        device float *logits_out                    [[buffer(7)]],
        device atomic_uint *bar_state               [[buffer(8)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    (void)logits_out;
    const uint n_tgs = args.n_tgs;
    if (tg_id >= n_tgs) return;

    device atomic_uint *bar_count = bar_state + 0u;
    device atomic_uint *bar_sense = bar_state + 32u;
    uint local_sense = 0u;
    threadgroup float tg_x[4096];

    evp_run_trunk(args, descs, weights, scratch, conv_in, conv_out, ssm_state,
                  bar_count, bar_sense, local_sense, tg_x, tg_id, tid, tpg, sg, lane);
}
