#include <metal_stdlib>
using namespace metal;

// ===========================================================================
// Wave 10 Stage 2C-1: Complete Qwen4-35B-A3B (`qwen4exp`) Metal 3.2 Kernels
//   1. IQ4_NL token_embd lookup + 4-stream HC init + fused blk.0 hc_attn_norm
//   2. Engram / PLE BF16 key/value projections + gated dilated depthwise Conv1D
//   3. 10L QSA full attention (Q5_K Q/gate/K/V/O, BF16 indexer, IMRoPE n_rot=64,
//      deterministic exact top-512 SelectionVector, split-KV Flash-Decoding in
//      both F16 and HyperHadamard-256 + Q4_0 KV cache modes)
//   4. Final output_hc collapse (Q8_0 down/up, grouped RMSNorm -> OFF_MIXED)
// ===========================================================================

constant int8_t KVALUES_IQ4_NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

constant uint EVQ_OFF_RES_HC =     0u;
constant uint EVQ_OFF_XN     =  8192u;
constant uint EVQ_OFF_LO     = 16384u;
constant uint EVQ_OFF_INJ    = 16640u;
constant uint EVQ_OFF_MIXED  = 16656u;
constant uint EVQ_OFF_BLKOUT = 35152u;

inline float evq_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float evq_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float evq_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

inline float evq_rademacher_sign(uint i) {
    uint h = (i + 1u) * 0x9e3779b1u;
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return (h & 1u) ? -1.0f : 1.0f;
}

inline float evq_half_load(device const uchar *p) {
    return float(*(device const half *)p);
}

inline void evq_load_tg(
        threadgroup float *dst,
        device const float *src,
        uint count,
        uint tid,
        uint tpg) {
    const uint n4 = count >> 2u;
    threadgroup float4 *dst4 = (threadgroup float4 *)dst;
    device const float4 *src4 = (device const float4 *)src;
    for (uint j = tid; j < n4; j += tpg) {
        dst4[j] = src4[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------
// Quantized dot-product helpers (threadgroup activations, 2-byte-safe loads)
// ---------------------------------------------------------------------------
template <uint NR0>
inline void evq_bf16_row_dot(
        device const uchar *w,
        threadgroup const float *x,
        uint k,
        uint n,
        uint row0,
        uint lane,
        thread float (&acc)[NR0]) {
    const ulong row_bytes = ulong(k) * 2ul;
    const uint k4 = k >> 2u;
    threadgroup const float4 *x4 = (threadgroup const float4 *)x;
    const bool full = (row0 + NR0 <= n);
    device const ushort4 *w_r[NR0];
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const uint row = (full || row0 + r < n) ? (row0 + r) : row0;
        w_r[r] = (device const ushort4 *)(w + ulong(row) * row_bytes);
        acc[r] = 0.0f;
    }
    for (uint j = lane; j < k4; j += 32u) {
        const float4 xv = x4[j];
        #pragma unroll
        for (uint r = 0u; r < NR0; ++r) {
            if (!full && row0 + r >= n) continue;
            const ushort4 b = w_r[r][j];
            const float4 wv = float4(
                evq_bf16_to_f32(b.x),
                evq_bf16_to_f32(b.y),
                evq_bf16_to_f32(b.z),
                evq_bf16_to_f32(b.w));
            acc[r] = fma(dot(wv, xv), 1.0f, acc[r]);
        }
    }
}

template <uint NR0>
inline void evq_q8_0_row_dot(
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
    const bool full = (row0 + NR0 <= n);
    device const uchar *blk_r[NR0];
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const uint row = (full || row0 + r < n) ? (row0 + r) : row0;
        blk_r[r] = w + ulong(row) * row_bytes + ulong(ix) * 34ul;
        acc[r] = 0.0f;
    }
    for (uint ib = ix; ib < nb; ib += 4u) {
        const float4 xv = *(threadgroup const float4 *)(x + (ib << 5u) + (il << 2u));
        #pragma unroll
        for (uint r = 0u; r < NR0; ++r) {
            if (!full && row0 + r >= n) continue;
            device const uchar *blk = blk_r[r];
            blk_r[r] += 136u;
            const float d = evq_half_load(blk);
            const char4 q4 = char4(*(device const packed_char4 *)(blk + 2u + (il << 2u)));
            acc[r] = fma(dot(float4(q4), xv), d, acc[r]);
        }
    }
}

template <uint NR0>
inline void evq_q5_k_row_dot(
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

    const float hm1_s = (iq == 0u) ? 16.0f : 4.0f;
    const float hm2_s = hm1_s * 0.5f;
    const float hm3_s = hm1_s * 0.0625f;
    const float hm4_s = hm2_s * 0.0625f;

    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) acc[r] = 0.0f;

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
        threadgroup const float *y4 = x + (ib << 8u) + y_lane_off;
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
                device const uchar *blk = blk_r[r];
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
                                + (dot(yl_a, float4(h0 & hm1)) + dot(yl_b, float4(h1 & hm1))) * hm1_s;
                const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), float4(q1 & 0x0F00u)) * (1.0f / 256.0f);
                const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), float4(q1 & 0x00F0u)) * (1.0f / 16.0f)
                                + (dot(yl_c, float4(h0 & hm2)) + dot(yl_d, float4(h1 & hm2))) * hm2_s;
                const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), float4(q1 & 0xF000u)) * (1.0f / 4096.0f);

                const float pos = fma(d_0, a10 + a11, d_1 * (a12 + a13));
                const float neg = fma(sy0, m_0, sy1 * m_1);
                acc[r] = fma(dm.x, pos, fma(-dm.y, neg, acc[r]));
            }
        }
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
                device const uchar *blk = blk_r[r];
                blk_r[r] += 704u;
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
                                + (dot(yh_a, float4(h0 & hm3)) + dot(yh_b, float4(h1 & hm3))) * hm3_s;
                const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), float4(q2 & 0x0F00u)) * (1.0f / 256.0f);
                const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), float4(q2 & 0x00F0u)) * (1.0f / 16.0f)
                                + (dot(yh_c, float4(h0 & hm4)) + dot(yh_d, float4(h1 & hm4))) * hm4_s;
                const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), float4(q2 & 0xF000u)) * (1.0f / 4096.0f);

                const float pos = fma(d_4, a20 + a21, d_5 * (a22 + a23));
                const float neg = fma(sy2, m_4, sy3 * m_5);
                acc[r] = fma(dm.x, pos, fma(-dm.y, neg, acc[r]));
            }
        }
    }
}

// Half-split IMRoPE on threadgroup buffer (requires `tid < n_rot / 2`).
inline void evq_imrope_tg(
        threadgroup float *vec,
        uint tid,
        uint n_rot,
        int4 pos,
        int4 sections,
        float freq_base) {
    const uint half_rot = n_rot >> 1u;
    if (tid < half_rot) {
        const int sect_dims = sections.x + sections.y + sections.z + sections.w;
        const int sector = (sect_dims > 0) ? (int(tid) % sect_dims) : 0;
        int p = pos.w;
        if (sector % 3 == 1 && sector < 3 * sections.y) {
            p = pos.y;
        } else if (sector % 3 == 2 && sector < 3 * sections.z) {
            p = pos.z;
        } else if (sector % 3 == 0 && sector < 3 * sections.x) {
            p = pos.x;
        }
        const float freq = pow(freq_base, -2.0f * float(tid) / float(n_rot));
        const float theta = float(p) * freq;
        const float s = sin(theta);
        const float c = cos(theta);
        const float x0 = vec[tid];
        const float x1 = vec[tid + half_rot];
        vec[tid] = x0 * c - x1 * s;
        vec[tid + half_rot] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Cooperative 256-dim Signed Walsh-Hadamard transform on threadgroup `vec[256]`.
// Requires `tpg >= 64` and `tg_had[64]` scratch.
template <bool INV>
inline void evq_hadamard_256_tg(
        threadgroup float *vec,
        threadgroup float4 *tg_had,
        uint tid) {
    if (tid < 64u) {
        const uint idx0 = tid << 2u;
        const uint lane = tid & 31u;
        const uint sg = tid >> 5u;
        const float4 sgn = float4(
            evq_rademacher_sign(idx0 + 0u),
            evq_rademacher_sign(idx0 + 1u),
            evq_rademacher_sign(idx0 + 2u),
            evq_rademacher_sign(idx0 + 3u));
        float4 v = float4(vec[idx0 + 0u], vec[idx0 + 1u], vec[idx0 + 2u], vec[idx0 + 3u]);
        if (!INV) v *= sgn;
        const float a0 = v.x + v.y, a1 = v.x - v.y;
        const float a2 = v.z + v.w, a3 = v.z - v.w;
        v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        #pragma clang loop unroll(full)
        for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
            const float4 p = simd_shuffle_xor(v, mask);
            v = ((lane & mask) != 0u) ? (p - v) : (v + p);
        }
        tg_had[tid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint idx0 = tid << 2u;
        const uint sg = tid >> 5u;
        const float4 sgn = float4(
            evq_rademacher_sign(idx0 + 0u),
            evq_rademacher_sign(idx0 + 1u),
            evq_rademacher_sign(idx0 + 2u),
            evq_rademacher_sign(idx0 + 3u));
        float4 v = tg_had[tid];
        const float4 p = tg_had[tid ^ 32u];
        v = (sg != 0u) ? (p - v) : (v + p);
        v *= 0.0625f;
        if (INV) v *= sgn;
        vec[idx0 + 0u] = v.x;
        vec[idx0 + 1u] = v.y;
        vec[idx0 + 2u] = v.z;
        vec[idx0 + 3u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Packs `vec[256]` into 8 GGML `block_q4_0` blocks (144 bytes) using 8 threads (1 block/thread).
inline void evq_q4_0_pack_256(
        threadgroup const float *vec,
        device uchar *dst,
        uint tid) {
    if (tid < 8u) {
        const uint base = tid << 5u;
        float amax = 0.0f;
        float vmax = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            const float v = vec[base + i];
            const float av = fabs(v);
            if (av > amax) {
                amax = av;
                vmax = v;
            }
        }
        const half d_h = half(vmax / -8.0f);
        const float d = float(d_h);
        const float inv_d = (d == 0.0f) ? 0.0f : (1.0f / d);
        device uchar *blk = dst + tid * 18u;
        *(device half *)blk = d_h;
        for (uint i = 0u; i < 16u; ++i) {
            const int q0 = clamp(int(floor(vec[base + i] * inv_d + 8.5f)), 0, 15);
            const int q1 = clamp(int(floor(vec[base + 16u + i] * inv_d + 8.5f)), 0, 15);
            blk[2u + i] = uchar(q0 | (q1 << 4));
        }
    }
}

// ===========================================================================
// 1. IQ4_NL Token Embedding + 4-Stream HC Init + Fused blk.0 hc_attn_norm
// ===========================================================================
struct EvonTokEmbdArgs {
    uint token_id;
    uint n_embd;
    uint hc_mult;
    uint fuse_hc_norm;
    float rms_eps;
    uint _pad;
};

kernel void kernel_evon_token_embd_iq4_nl(
        constant EvonTokEmbdArgs &args [[buffer(0)]],
        device const uchar *tok_embd   [[buffer(1)]],
        device const float *hc_norm_w  [[buffer(2)]],
        device float *scratch          [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint tpg [[threads_per_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint n_embd = args.n_embd;
    const uint nb = n_embd >> 5u;
    const ulong row_bytes = ulong(nb) * 18ul;
    device const uchar *row = tok_embd + ulong(args.token_id) * row_bytes;

    threadgroup float tg_emb[2048];
    threadgroup float tg_red[32];
    threadgroup float tg_inv;

    float sum_sq = 0.0f;
    for (uint ib = tid; ib < nb; ib += tpg) {
        device const uchar *blk = row + ib * 18u;
        const float d = evq_half_load(blk);
        const uint base = ib << 5u;
        for (uint j = 0u; j < 16u; ++j) {
            const uchar b = blk[2u + j];
            const float v0 = d * float(KVALUES_IQ4_NL[b & 0x0Fu]);
            const float v1 = d * float(KVALUES_IQ4_NL[b >> 4u]);
            tg_emb[base + j] = v0;
            tg_emb[base + 16u + j] = v1;
            sum_sq = fma(v0, v0, fma(v1, v1, sum_sq));
        }
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) tg_red[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint n_sg = tpg >> 5u;
        const float tot = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(n_embd) + args.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = tg_inv;
    device float *res_hc = scratch + EVQ_OFF_RES_HC;
    device float *xn = scratch + EVQ_OFF_XN;
    for (uint s = 0u; s < args.hc_mult; ++s) {
        const uint base = s * n_embd;
        for (uint j = tid; j < n_embd; j += tpg) {
            const float v = tg_emb[j];
            res_hc[base + j] = v;
            if (args.fuse_hc_norm != 0u) {
                xn[base + j] = (v * inv_rms) * hc_norm_w[base + j];
            }
        }
    }
}

// ===========================================================================
// 2A. Engram / PLE BF16 Projections: ple_key [2048, 8192] + ple_value [2048, 2048]
// ===========================================================================
struct EvonPleProjArgs {
    uint n_embd;
    uint hc_mult;
    uint _pad0;
    uint _pad1;
};

kernel void kernel_evon_ple_proj(
        constant EvonPleProjArgs &args [[buffer(0)]],
        device const uchar *w_key      [[buffer(1)]],
        device const uchar *w_val      [[buffer(2)]],
        device const float *ple_emb    [[buffer(3)]],
        device float *key_out          [[buffer(4)]],
        device float *val_out          [[buffer(5)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_embd = args.n_embd;
    const uint hc_dim = n_embd * args.hc_mult;
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_global = tg_id * n_sg + sg;

    threadgroup float tg_x[2048];
    evq_load_tg(tg_x, ple_emb, n_embd, tid, tpg);

    const uint total_rows = hc_dim + n_embd;
    for (uint row0 = sg_global * 4u; row0 < total_rows; row0 += total_sg * 4u) {
        if (row0 < hc_dim) {
            float acc[4];
            evq_bf16_row_dot<4u>(w_key, tg_x, n_embd, hc_dim, row0, lane, acc);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u && row0 + r < hc_dim) key_out[row0 + r] = s;
            }
        } else {
            const uint vrow0 = row0 - hc_dim;
            float acc[4];
            evq_bf16_row_dot<4u>(w_val, tg_x, n_embd, n_embd, vrow0, lane, acc);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u && vrow0 + r < n_embd) val_out[vrow0 + r] = s;
            }
        }
    }
}

// ===========================================================================
// 2B. Engram / PLE Gate + Dilated Causal Conv1D + Fused next hc_attn_norm
//     Grid: (hc_mult=4, 1, 1) x (256, 1, 1)
// ===========================================================================
struct EvonPleGateConvArgs {
    uint n_embd;
    uint hc_mult;
    uint conv_kernel;
    uint ngram_size;
    uint fuse_hc_norm;
    float rms_eps;
    uint _pad0;
    uint _pad1;
};

kernel void kernel_evon_ple_gate_conv(
        constant EvonPleGateConvArgs &args [[buffer(0)]],
        device const float *key_in         [[buffer(1)]],
        device const float *val_in         [[buffer(2)]],
        device const float *norm_key_w     [[buffer(3)]],
        device const float *norm_query_w   [[buffer(4)]],
        device const float *norm_conv_w    [[buffer(5)]],
        device const uchar *conv1d_f16     [[buffer(6)]],
        device const float *next_hc_norm_w [[buffer(7)]],
        device float *ple_conv_state       [[buffer(8)]],
        device float *scratch              [[buffer(9)]],
        uint s    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint tpg  [[threads_per_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint n_embd = args.n_embd;
    const uint hc_dim = n_embd * args.hc_mult;
    const uint base = s * n_embd;
    const uint n_sg = tpg >> 5u;
    const uint hist = (args.conv_kernel - 1u) * args.ngram_size;

    threadgroup float tg_red[32];
    threadgroup float tg_s[4];

    device float *res_hc = scratch + EVQ_OFF_RES_HC + base;
    device float *xn = scratch + EVQ_OFF_XN + base;

    // 1. RMS stats for key & query streams
    float k_sq = 0.0f, q_sq = 0.0f;
    for (uint j = tid; j < n_embd; j += tpg) {
        const float kv = key_in[base + j];
        const float qv = res_hc[j];
        k_sq = fma(kv, kv, k_sq);
        q_sq = fma(qv, qv, q_sq);
    }
    k_sq = simd_sum(k_sq);
    q_sq = simd_sum(q_sq);
    if (lane == 0u) { tg_red[sg] = k_sq; tg_red[16u + sg] = q_sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tk = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f);
        const float tq = simd_sum(lane < n_sg ? tg_red[16u + lane] : 0.0f);
        if (lane == 0u) {
            tg_s[0] = 1.0f / sqrt(tk / float(n_embd) + args.rms_eps);
            tg_s[1] = 1.0f / sqrt(tq / float(n_embd) + args.rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Dot(key_n, query_n) / sqrt(n_embd) -> signed-sqrt sigmoid gate
    const float inv_k = tg_s[0];
    const float inv_q = tg_s[1];
    float dot_acc = 0.0f;
    for (uint j = tid; j < n_embd; j += tpg) {
        const float kn = (key_in[base + j] * inv_k) * norm_key_w[base + j];
        const float qn = (res_hc[j] * inv_q) * norm_query_w[base + j];
        dot_acc = fma(kn, qn, dot_acc);
    }
    dot_acc = simd_sum(dot_acc);
    if (lane == 0u) tg_red[sg] = dot_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float td = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f) / sqrt(float(n_embd));
        if (lane == 0u) {
            const float sgn = (td > 0.0f) ? 1.0f : ((td < 0.0f) ? -1.0f : 0.0f);
            tg_s[2] = evq_sigmoid(sgn * sqrt(max(fabs(td), 1.0e-6f)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Gated value RMS stat
    const float gate_s = tg_s[2];
    float g_sq = 0.0f;
    for (uint j = tid; j < n_embd; j += tpg) {
        const float gv = val_in[j] * gate_s;
        g_sq = fma(gv, gv, g_sq);
    }
    g_sq = simd_sum(g_sq);
    if (lane == 0u) tg_red[sg] = g_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tg = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_s[3] = 1.0f / sqrt(tg / float(n_embd) + args.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Dilated causal depthwise conv1d + shift state + res_hc update + next hc_attn_norm RMS
    const float inv_g = tg_s[3];
    float r_sq = 0.0f;
    for (uint j = tid; j < n_embd; j += tpg) {
        const uint c = base + j;
        const float gv = val_in[j] * gate_s;
        const float ng = (gv * inv_g) * norm_conv_w[c];

        device const half *wc = (device const half *)(conv1d_f16 + ulong(c) * ulong(args.conv_kernel) * 2ul);
        float acc = 0.0f;
        for (uint k = 0u; k < args.conv_kernel; ++k) {
            const float xk = (k + 1u == args.conv_kernel)
                ? ng
                : ple_conv_state[ulong(k * args.ngram_size) * ulong(hc_dim) + ulong(c)];
            acc = fma(float(wc[k]), xk, acc);
        }
        const float conv_out = evq_silu(acc);

        // Shift state [hist, hc_dim] in-place per channel (independent across threads!).
        for (uint t = 0u; t + 1u < hist; ++t) {
            ple_conv_state[ulong(t) * ulong(hc_dim) + ulong(c)] =
                ple_conv_state[ulong(t + 1u) * ulong(hc_dim) + ulong(c)];
        }
        ple_conv_state[ulong(hist - 1u) * ulong(hc_dim) + ulong(c)] = ng;

        const float rv = res_hc[j] + gv + conv_out;
        res_hc[j] = rv;
        r_sq = fma(rv, rv, r_sq);
    }
    if (args.fuse_hc_norm != 0u) {
        r_sq = simd_sum(r_sq);
        if (lane == 0u) tg_red[sg] = r_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tr = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_s[0] = 1.0f / sqrt(tr / float(n_embd) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_r = tg_s[0];
        for (uint j = tid; j < n_embd; j += tpg) {
            xn[j] = (res_hc[j] * inv_r) * next_hc_norm_w[base + j];
        }
    }
}

// ===========================================================================
// 3A. QSA Input Projections: Q5_K attn_q/k/v + BF16 indexer q/k
// ===========================================================================
struct EvonQsaProjArgs {
    uint n_embd;
    uint q_full_dim;  // 8192
    uint kv_dim;      // 512
    uint idx_q_dim;   // 512
    uint idx_k_dim;   // 128
    uint ring_slot;   // pos % kpool
    uint _pad0;
    uint _pad1;
};

kernel void kernel_evon_qsa_qkv_idx_proj(
        constant EvonQsaProjArgs &args [[buffer(0)]],
        device const uchar *w_q        [[buffer(1)]],
        device const uchar *w_k        [[buffer(2)]],
        device const uchar *w_v        [[buffer(3)]],
        device const uchar *w_idx_q    [[buffer(4)]],
        device const uchar *w_idx_k    [[buffer(5)]],
        device const float *x_mixed    [[buffer(6)]],
        device float *q_full_out       [[buffer(7)]],
        device float *k_out            [[buffer(8)]],
        device float *v_out            [[buffer(9)]],
        device float *idx_q_out        [[buffer(10)]],
        device float *idx_k_ring       [[buffer(11)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_global = tg_id * n_sg + sg;
    const uint k = args.n_embd;

    threadgroup float tg_x[2048];
    evq_load_tg(tg_x, x_mixed, k, tid, tpg);

    const uint b1 = args.q_full_dim;
    const uint b2 = b1 + args.kv_dim;
    const uint b3 = b2 + args.kv_dim;
    const uint b4 = b3 + args.idx_q_dim;
    const uint total = b4 + args.idx_k_dim;
    device float *k_ring_dst = idx_k_ring + ulong(args.ring_slot) * ulong(args.idx_k_dim);

    for (uint row0 = sg_global * 4u; row0 < total; row0 += total_sg * 4u) {
        float acc[4];
        if (row0 < b3) {
            device const uchar *wq = (row0 < b1) ? w_q : ((row0 < b2) ? w_k : w_v);
            const uint r0 = (row0 < b1) ? row0 : ((row0 < b2) ? (row0 - b1) : (row0 - b2));
            const uint n_lim = (row0 < b1) ? args.q_full_dim : args.kv_dim;
            device float *dst = (row0 < b1) ? q_full_out : ((row0 < b2) ? k_out : v_out);
            evq_q5_k_row_dot<4u>(wq, tg_x, k, n_lim, r0, lane, acc);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u && r0 + r < n_lim) dst[r0 + r] = s;
            }
        } else {
            device const uchar *wb = (row0 < b4) ? w_idx_q : w_idx_k;
            const uint r0 = (row0 < b4) ? (row0 - b3) : (row0 - b4);
            const uint n_lim = (row0 < b4) ? args.idx_q_dim : args.idx_k_dim;
            device float *dst = (row0 < b4) ? idx_q_out : k_ring_dst;
            evq_bf16_row_dot<4u>(wb, tg_x, k, n_lim, r0, lane, acc);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u && r0 + r < n_lim) dst[r0 + r] = s;
            }
        }
    }
}

// ===========================================================================
// 3B. QSA Prep (Norm + IMRoPE + Optional Hadamard-256 + KV Write + K-Pool)
//     Grid: (n_head + 2*n_head_kv + n_idx_head + 1 = 25, 1, 1) x (256, 1, 1)
// ===========================================================================
struct EvonQsaPrepArgs {
    uint seq_pos;
    uint max_ctx;
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint n_idx_head;
    uint idx_dim;
    uint kpool;
    uint n_rot;
    uint kv_mode;      // 0 = F16, 1 = HyperHadamard-256 + Q4_0
    float rope_freq_base;
    float rms_eps;
    int4 pos;
    int4 sections;
};

kernel void kernel_evon_qsa_prep_kv_and_pool(
        constant EvonQsaPrepArgs &args [[buffer(0)]],
        device const float *q_full_in  [[buffer(1)]],
        device const float *k_in       [[buffer(2)]],
        device const float *v_in       [[buffer(3)]],
        device const float *idx_q_in   [[buffer(4)]],
        device const float *idx_k_ring [[buffer(5)]],
        device const float *q_norm_w   [[buffer(6)]],
        device const float *k_norm_w   [[buffer(7)]],
        device const float *iq_norm_w  [[buffer(8)]],
        device const float *ik_norm_w  [[buffer(9)]],
        device float *q_out            [[buffer(10)]],
        device float *gate_out         [[buffer(11)]],
        device float *idx_q_out        [[buffer(12)]],
        device uchar *kv_k_cache       [[buffer(13)]],
        device uchar *kv_v_cache       [[buffer(14)]],
        device half  *idx_k_pooled     [[buffer(15)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint hd = args.head_dim;
    const uint n_h = args.n_head;
    const uint n_kv = args.n_head_kv;
    const uint n_ih = args.n_idx_head;
    const uint id = args.idx_dim;
    const ulong kv_elem_bytes = (args.kv_mode == 1u) ? 144ul : ulong(hd) * 2ul;

    threadgroup float tg_vec[256];
    threadgroup float4 tg_had[64];
    threadgroup float tg_red[8];
    threadgroup float tg_inv;

    if (tg_id < n_h) {
        // Q head `h` (interleaved [Q_h(256), gate_h(256)])
        const uint h = tg_id;
        const float qv = q_full_in[h * hd * 2u + tid];
        gate_out[h * hd + tid] = q_full_in[h * hd * 2u + hd + tid];
        float sq = simd_sum(qv * qv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(hd) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_vec[tid] = (qv * tg_inv) * q_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        evq_imrope_tg(tg_vec, tid, args.n_rot, args.pos, args.sections, args.rope_freq_base);
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<false>(tg_vec, tg_had, tid);
        }
        q_out[h * hd + tid] = tg_vec[tid];
    } else if (tg_id < n_h + n_kv) {
        // K head `kh`
        const uint kh = tg_id - n_h;
        const float kv = k_in[kh * hd + tid];
        float sq = simd_sum(kv * kv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(hd) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_vec[tid] = (kv * tg_inv) * k_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        evq_imrope_tg(tg_vec, tid, args.n_rot, args.pos, args.sections, args.rope_freq_base);
        device uchar *dst = kv_k_cache + (ulong(kh) * ulong(args.max_ctx) + ulong(args.seq_pos)) * kv_elem_bytes;
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<false>(tg_vec, tg_had, tid);
            evq_q4_0_pack_256(tg_vec, dst, tid);
        } else {
            ((device half *)dst)[tid] = half(tg_vec[tid]);
        }
    } else if (tg_id < n_h + 2u * n_kv) {
        // V head `kh`
        const uint kh = tg_id - (n_h + n_kv);
        tg_vec[tid] = v_in[kh * hd + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device uchar *dst = kv_v_cache + (ulong(kh) * ulong(args.max_ctx) + ulong(args.seq_pos)) * kv_elem_bytes;
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<false>(tg_vec, tg_had, tid);
            evq_q4_0_pack_256(tg_vec, dst, tid);
        } else {
            ((device half *)dst)[tid] = half(tg_vec[tid]);
        }
    } else if (tg_id < n_h + 2u * n_kv + n_ih) {
        // Indexer Q head `ih` (128 dims)
        const uint ih = tg_id - (n_h + 2u * n_kv);
        const float qv = (tid < id) ? idx_q_in[ih * id + tid] : 0.0f;
        float sq = simd_sum(qv * qv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(id) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < id) tg_vec[tid] = (qv * tg_inv) * iq_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        evq_imrope_tg(tg_vec, tid, args.n_rot, args.pos, args.sections, args.rope_freq_base);
        if (tid < id) idx_q_out[ih * id + tid] = tg_vec[tid];
    } else {
        // Indexer K pool update on every `kpool`-th token
        if (((args.seq_pos + 1u) % args.kpool) != 0u) return;
        float mv = 0.0f;
        if (tid < id) {
            const float inv_k = 1.0f / float(args.kpool);
            for (uint s = 0u; s < args.kpool; ++s) {
                mv = fma(idx_k_ring[s * id + tid], inv_k, mv);
            }
        }
        float sq = simd_sum(mv * mv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(id) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < id) tg_vec[tid] = (mv * tg_inv) * ik_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int off = int(args.kpool - 1u);
        const int4 first_pos = int4(args.pos.x - off, args.pos.y - off, args.pos.z - off, args.pos.w - off);
        evq_imrope_tg(tg_vec, tid, args.n_rot, first_pos, args.sections, args.rope_freq_base);
        if (tid < id) {
            const uint pool_id = args.seq_pos / args.kpool;
            idx_k_pooled[ulong(pool_id) * ulong(id) + ulong(tid)] = half(tg_vec[tid]);
        }
    }
}

// ===========================================================================
// 3C. QSA Indexer Pool Scoring (1 simdgroup per pool, 4 heads x 128 dims)
// ===========================================================================
struct EvonQsaIdxScoreArgs {
    uint n_pool;
    uint n_idx_head;
    uint idx_dim;
    float scale;
};

kernel void kernel_evon_qsa_idx_score(
        constant EvonQsaIdxScoreArgs &args [[buffer(0)]],
        device const float *idx_q          [[buffer(1)]],
        device const half  *idx_k_pooled   [[buffer(2)]],
        device float *pool_scores          [[buffer(3)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_global = tg_id * n_sg + sg;
    const uint id = args.idx_dim;
    const uint id4 = id >> 2u;

    threadgroup float tg_q[512];
    evq_load_tg(tg_q, idx_q, args.n_idx_head * id, tid, tpg);

    for (uint p = sg_global; p < args.n_pool; p += total_sg) {
        device const half4 *kp4 = (device const half4 *)(idx_k_pooled + ulong(p) * ulong(id));
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint j = lane; j < id4; j += 32u) {
            const float4 kv = float4(kp4[j]);
            d0 = fma(dot(((threadgroup const float4 *)tg_q)[j], kv), 1.0f, d0);
            d1 = fma(dot(((threadgroup const float4 *)(tg_q + id))[j], kv), 1.0f, d1);
            d2 = fma(dot(((threadgroup const float4 *)(tg_q + 2u * id))[j], kv), 1.0f, d2);
            d3 = fma(dot(((threadgroup const float4 *)(tg_q + 3u * id))[j], kv), 1.0f, d3);
        }
        const float s0 = max(simd_sum(d0), 0.0f);
        const float s1 = max(simd_sum(d1), 0.0f);
        const float s2 = max(simd_sum(d2), 0.0f);
        const float s3 = max(simd_sum(d3), 0.0f);
        if (lane == 0u) {
            pool_scores[p] = (s0 + s1 + s2 + s3) * args.scale;
        }
    }
}

// ===========================================================================
// 3D. Deterministic Exact Top-K SelectionVector Builder (1 TG x 256 threads)
//     Fast path (n_pool <= n_top): fills [0..seq_pos], pads -1.
//     Sparse path: 8-pass 4-bit descending radix threshold + ordered emit.
// ===========================================================================
struct EvonQsaSelArgs {
    uint seq_pos;
    uint kpool;
    uint n_top_pool;
    uint n_sel_padded;
};

inline uint evq_score_key(float s) {
    return (s > 0.0f && isfinite(s)) ? as_type<uint>(s) : 0u;
}

inline void evq_sel_grid_barrier(
        device atomic_uint *bar_count,
        device atomic_uint *bar_sense,
        uint n_tgs,
        uint tid,
        thread uint &phase) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        const uint arrived = atomic_fetch_add_explicit(bar_count, 1u, memory_order_relaxed);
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

kernel void kernel_evon_qsa_selvec_top512(
        constant EvonQsaSelArgs &args [[buffer(0)]],
        device const float *scores    [[buffer(1)]],
        device int *out_sel           [[buffer(2)]],
        device atomic_uint *sel_state [[buffer(3)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]]) {
    const uint n_kv = args.seq_pos + 1u;
    const uint n_pool = n_kv / args.kpool;
    const uint n_top = min(args.n_top_pool, n_pool);
    const uint tail_start = n_pool * args.kpool;
    const uint tail_len = n_kv - tail_start;

    if (n_pool <= n_top) {
        for (uint i = tg_id * tpg + tid; i < args.n_sel_padded; i += n_tgs * tpg) {
            out_sel[i] = (i < n_kv) ? int(i) : -1;
        }
        return;
    }

    // Pad tail and unused slots upfront
    const uint pool_slots = n_top * args.kpool;
    if (tg_id == 0u) {
        for (uint i = pool_slots + tid; i < args.n_sel_padded; i += tpg) {
            const uint t_pos = i - pool_slots;
            out_sel[i] = (t_pos < tail_len) ? int(tail_start + t_pos) : -1;
        }
    }

    // sel_state layout (128 u32s):
    // [0]=bar_count, [32]=bar_sense, [64..80]=dev_hist,
    // [80]=prefix, [81]=k_rem, [82]=min_key, [83]=max_key, [84]=total_gt,
    // [96..128]=dev_tg_counts[32]
    device atomic_uint *bar_count = sel_state + 0u;
    device atomic_uint *bar_sense = sel_state + 32u;
    device atomic_uint *dev_hist  = sel_state + 64u;
    coherent(device) device uint *dev_scalars   = (coherent(device) device uint *)(sel_state + 80u);
    device atomic_uint *dev_min_k = sel_state + 82u;
    device atomic_uint *dev_max_k = sel_state + 83u;
    coherent(device) device uint *dev_tg_counts = (coherent(device) device uint *)(sel_state + 96u);
    coherent(device) device uint *dev_eq_counts = (coherent(device) device uint *)(sel_state + 128u);
    uint phase = 0u;

    const uint p_start = (n_pool * tg_id) / n_tgs;
    const uint p_end   = (n_pool * (tg_id + 1u)) / n_tgs;

    if (tg_id == 0u && tid == 0u) {
        dev_scalars[0] = 0u;
        dev_scalars[1] = n_top;
        atomic_store_explicit(dev_min_k, 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(dev_max_k, 0u, memory_order_relaxed);
    }
    if (tg_id == 0u && tid < 16u) {
        atomic_store_explicit(&dev_hist[tid], 0u, memory_order_relaxed);
    }
    evq_sel_grid_barrier(bar_count, bar_sense, n_tgs, tid, phase);

    // Early min/max pass (0 radix iterations when all scores are equal, e.g., zeros!)
    uint l_min = 0xFFFFFFFFu;
    uint l_max = 0u;
    for (uint p = p_start + tid; p < p_end; p += tpg) {
        const uint k = evq_score_key(scores[p]);
        l_min = min(l_min, k);
        l_max = max(l_max, k);
    }
    l_min = simd_min(l_min);
    l_max = simd_max(l_max);
    threadgroup atomic_uint tg_hist[16];
    threadgroup atomic_uint tg_min_u;
    threadgroup atomic_uint tg_max_u;
    if (tid == 0u) {
        atomic_store_explicit(&tg_min_u, 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&tg_max_u, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) {
        atomic_fetch_min_explicit(&tg_min_u, l_min, memory_order_relaxed);
        atomic_fetch_max_explicit(&tg_max_u, l_max, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_fetch_min_explicit(dev_min_k, atomic_load_explicit(&tg_min_u, memory_order_relaxed), memory_order_relaxed);
        atomic_fetch_max_explicit(dev_max_k, atomic_load_explicit(&tg_max_u, memory_order_relaxed), memory_order_relaxed);
    }
    evq_sel_grid_barrier(bar_count, bar_sense, n_tgs, tid, phase);

    const uint g_min = atomic_fetch_add_explicit(dev_min_k, 0u, memory_order_relaxed);
    const uint g_max = atomic_fetch_add_explicit(dev_max_k, 0u, memory_order_relaxed);

    uint thresh = g_min;
    if (g_min != g_max) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            if (tid < 16u) atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint mask_hi = (shift == 28) ? 0u : (0xFFFFFFFFu << uint(shift + 4));
            const uint pref = dev_scalars[0];
            uint local_h[16];
            #pragma unroll
            for (uint b = 0u; b < 16u; ++b) local_h[b] = 0u;
            for (uint p = p_start + tid; p < p_end; p += tpg) {
                const uint k = evq_score_key(scores[p]);
                if ((k & mask_hi) == pref) {
                    local_h[(k >> uint(shift)) & 0xFu] += 1u;
                }
            }
            #pragma unroll
            for (uint b = 0u; b < 16u; ++b) {
                if (local_h[b] != 0u) {
                    atomic_fetch_add_explicit(&tg_hist[b], local_h[b], memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16u) {
                const uint c = atomic_load_explicit(&tg_hist[tid], memory_order_relaxed);
                if (c != 0u) atomic_fetch_add_explicit(&dev_hist[tid], c, memory_order_relaxed);
            }
            evq_sel_grid_barrier(bar_count, bar_sense, n_tgs, tid, phase);

            if (tg_id == 0u && tid == 0u) {
                uint rem = dev_scalars[1];
                uint next_pref = pref;
                bool picked = false;
                for (int b = 15; b >= 0; --b) {
                    const uint c = atomic_exchange_explicit(&dev_hist[b], 0u, memory_order_relaxed);
                    if (!picked) {
                        if (rem <= c) {
                            next_pref = pref | (uint(b) << uint(shift));
                            dev_scalars[1] = rem;
                            picked = true;
                        } else {
                            rem -= c;
                        }
                    }
                }
                dev_scalars[0] = next_pref;
            }
            evq_sel_grid_barrier(bar_count, bar_sense, n_tgs, tid, phase);
        }
        thresh = dev_scalars[0];
    }

    // Pass A: count `key > thresh` per TG
    uint cnt_gt = 0u;
    uint cnt_eq = 0u;
    for (uint p = p_start + tid; p < p_end; p += tpg) {
        const uint k = evq_score_key(scores[p]);
        if (k > thresh) cnt_gt += 1u;
        else if (k == thresh) cnt_eq += 1u;
    }
    cnt_gt = simd_sum(cnt_gt);
    cnt_eq = simd_sum(cnt_eq);
    threadgroup uint tg_sg_gt[8];
    threadgroup uint tg_sg_eq[8];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    if (lane == 0u) { tg_sg_gt[sg] = cnt_gt; tg_sg_eq[sg] = cnt_eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint s_gt = 0u, s_eq = 0u;
        for (uint i = 0u; i < (tpg >> 5u); ++i) { s_gt += tg_sg_gt[i]; s_eq += tg_sg_eq[i]; }
        dev_tg_counts[tg_id] = s_gt;
        dev_eq_counts[tg_id] = s_eq;
    }
    evq_sel_grid_barrier(bar_count, bar_sense, n_tgs, tid, phase);

    // Compute exact deterministic prefix sums across TGs 0..n_tgs-1
    uint base_gt = 0u;
    uint total_gt = 0u;
    uint base_eq = 0u;
    for (uint i = 0u; i < n_tgs; ++i) {
        const uint g = dev_tg_counts[i];
        const uint e = dev_eq_counts[i];
        if (i < tg_id) {
            base_gt += g;
            base_eq += e;
        }
        total_gt += g;
    }
    base_eq += total_gt;

    // Emit `key > thresh` in exact ascending order (only when total_gt > 0)
    threadgroup uint tg_emit_gt;
    threadgroup uint tg_emit_eq;
    threadgroup uint tg_base;
    if (tid == 0u) {
        tg_emit_gt = base_gt;
        tg_emit_eq = base_eq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint chunk = p_start; chunk < p_end; chunk += tpg) {
        const uint p = chunk + tid;
        const uint k = (p < p_end) ? evq_score_key(scores[p]) : 0u;
        const uint m_gt = (p < p_end && k > thresh) ? 1u : 0u;
        const uint sg_ex = simd_prefix_exclusive_sum(m_gt);
        const uint sg_sum = simd_sum(m_gt);
        if (lane == 0u) tg_sg_gt[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) tg_base = tg_emit_gt;
        if (sg == 0u) {
            const uint n_sg = tpg >> 5u;
            const uint v = (lane < n_sg) ? tg_sg_gt[lane] : 0u;
            const uint ex = simd_prefix_exclusive_sum(v);
            const uint tot = simd_sum(v);
            if (lane < n_sg) tg_sg_gt[lane] = ex;
            if (lane == 0u) tg_emit_gt += tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_gt != 0u) {
            const uint slot = tg_base + tg_sg_gt[sg] + sg_ex;
            if (slot < n_top) {
                for (uint j = 0u; j < args.kpool; ++j) {
                    out_sel[slot * args.kpool + j] = int(p * args.kpool + j);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Emit `key == thresh` in exact ascending order up to n_top
    if (base_eq < n_top) {
        for (uint chunk = p_start; chunk < p_end; chunk += tpg) {
            if (tg_emit_eq >= n_top) break;
            const uint p = chunk + tid;
            const uint k = (p < p_end) ? evq_score_key(scores[p]) : 0xFFFFFFFFu;
            const uint m_eq = (p < p_end && k == thresh) ? 1u : 0u;
            const uint sg_ex = simd_prefix_exclusive_sum(m_eq);
            const uint sg_sum = simd_sum(m_eq);
            if (lane == 0u) tg_sg_eq[sg] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) tg_base = tg_emit_eq;
            if (sg == 0u) {
                const uint n_sg = tpg >> 5u;
                const uint v = (lane < n_sg) ? tg_sg_eq[lane] : 0u;
                const uint ex = simd_prefix_exclusive_sum(v);
                const uint tot = simd_sum(v);
                if (lane < n_sg) tg_sg_eq[lane] = ex;
                if (lane == 0u) tg_emit_eq += tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (m_eq != 0u) {
                const uint slot = tg_base + tg_sg_eq[sg] + sg_ex;
                if (slot < n_top) {
                    for (uint j = 0u; j < args.kpool; ++j) {
                        out_sel[slot * args.kpool + j] = int(p * args.kpool + j);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Race-free reset of bar_sense: ONLY the last TG to finish exits & clears bar_sense!
    // Every TG reaches here strictly AFTER exiting the final evq_sel_grid_barrier.
    if (tid == 0u) {
        device atomic_uint *exit_cnt = sel_state + 160u;
        const uint done = atomic_fetch_add_explicit(exit_cnt, 1u, memory_order_relaxed);
        if (done + 1u == n_tgs) {
            atomic_store_explicit(exit_cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(bar_sense, 0u, memory_order_relaxed);
        }
    }
}

// ===========================================================================
// 3E. Split-KV Flash-Decoding GQA Attention (F16 or HyperHadamard-256 + Q4_0)
//     Grid: (n_head * n_splits, 1, 1) x (256, 1, 1)
//     When n_splits == 1: writes gated (+ inv-Hadamard) output directly!
//     When n_splits > 1: writes partial (m, l, o[256]) for `gqa_reduce`.
// ===========================================================================
struct EvonQsaAttnArgs {
    uint max_ctx;
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint n_sel_padded;
    uint n_splits;
    uint kv_mode;     // 0 = F16, 1 = HyperHadamard-256 + Q4_0
    float kq_scale;
};

inline float evq_q4_0_load_elem(device const uchar *base, uint idx) {
    const uint b = idx >> 5u;
    const uint i = idx & 31u;
    device const uchar *blk = base + b * 18u;
    const float d = evq_half_load(blk);
    const uchar byte = blk[2u + (i & 15u)];
    const int q = (i < 16u) ? int(byte & 0x0Fu) : int(byte >> 4u);
    return float(q - 8) * d;
}

kernel void kernel_evon_qsa_gqa_decode(
        constant EvonQsaAttnArgs &args [[buffer(0)]],
        device const float *q_in       [[buffer(1)]],
        device const float *gate_in    [[buffer(2)]],
        device const uchar *kv_k_cache [[buffer(3)]],
        device const uchar *kv_v_cache [[buffer(4)]],
        device const int   *sel_idxs   [[buffer(5)]],
        device float *out_or_part_o    [[buffer(6)]],
        device float *part_ml          [[buffer(7)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint hd = args.head_dim;
    const uint n_splits = args.n_splits;
    const uint h = tg_id / n_splits;
    const uint sp = tg_id % n_splits;
    const uint kh = h / (args.n_head / args.n_head_kv);
    const ulong kv_elem_bytes = (args.kv_mode == 1u) ? 144ul : ulong(hd) * 2ul;

    threadgroup float tg_q[256];
    threadgroup float tg_o[256];
    threadgroup float4 tg_had[64];
    threadgroup float tg_scores[8];
    threadgroup float tg_m;
    threadgroup float tg_l;
    threadgroup float tg_rescale;

    tg_q[tid] = q_in[h * hd + tid];
    float o_acc = 0.0f;
    if (tid == 0u) {
        tg_m = -INFINITY;
        tg_l = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 simdgroups cooperatively score 8 selected KV tokens per iteration
    device const uchar *k_head = kv_k_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;
    device const uchar *v_head = kv_v_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;

    for (uint s_base = sp * 8u; s_base < args.n_sel_padded; s_base += n_splits * 8u) {
        const uint s_idx = s_base + sg;
        const int c = (s_idx < args.n_sel_padded) ? sel_idxs[s_idx] : -1;
        float dot_val = -INFINITY;
        if (c >= 0) {
            device const uchar *kc = k_head + ulong(c) * kv_elem_bytes;
            float acc = 0.0f;
            if (args.kv_mode == 1u) {
                // Vectorized Q4_0 K-dot: 32 lanes cover 256 dims (8 blocks, 4 lanes/block)
                // Each lane reads 1 `half` scale + 1 `packed_uchar4` (8 elements/lane!)
                const uint b = lane >> 2u;
                const uint sub = lane & 3u;
                device const uchar *blk = kc + b * 18u;
                const float d = evq_half_load(blk);
                const uchar4 q4 = uchar4(*(device const packed_uchar4 *)(blk + 2u + (sub << 2u)));
                const float4 q_lo = *(threadgroup const float4 *)(tg_q + (b << 5u) + (sub << 2u));
                const float4 q_hi = *(threadgroup const float4 *)(tg_q + (b << 5u) + 16u + (sub << 2u));
                const float4 v_lo = float4(q4 & uchar(0x0Fu)) - 8.0f;
                const float4 v_hi = float4(q4 >> 4u) - 8.0f;
                acc = (dot(q_lo, v_lo) + dot(q_hi, v_hi)) * d;
            } else {
                device const half4 *kh4 = (device const half4 *)kc;
                const float4 q0 = *(threadgroup const float4 *)(tg_q + (lane << 3u));
                const float4 q1 = *(threadgroup const float4 *)(tg_q + (lane << 3u) + 4u);
                acc = dot(q0, float4(kh4[lane << 1u])) + dot(q1, float4(kh4[(lane << 1u) + 1u]));
            }
            dot_val = simd_sum(acc) * args.kq_scale;
        }
        if (lane == 0u) tg_scores[sg] = dot_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float local_max = -INFINITY;
        if (tid == 0u) {
            for (uint i = 0u; i < 8u; ++i) local_max = max(local_max, tg_scores[i]);
            if (local_max > -INFINITY) {
                const float new_m = max(tg_m, local_max);
                const float resc = (tg_m > -INFINITY) ? exp(tg_m - new_m) : 0.0f;
                tg_rescale = resc;
                float l_new = tg_l * resc;
                for (uint i = 0u; i < 8u; ++i) {
                    const float p = (tg_scores[i] > -INFINITY) ? exp(tg_scores[i] - new_m) : 0.0f;
                    tg_scores[i] = p;
                    l_new += p;
                }
                tg_m = new_m;
                tg_l = l_new;
            } else {
                tg_rescale = 1.0f;
                for (uint i = 0u; i < 8u; ++i) tg_scores[i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        o_acc *= tg_rescale;
        for (uint i = 0u; i < 8u; ++i) {
            const float p = tg_scores[i];
            if (p == 0.0f) continue;
            const uint si = s_base + i;
            const int cv = sel_idxs[si];
            device const uchar *vc = v_head + ulong(cv) * kv_elem_bytes;
            float vv;
            if (args.kv_mode == 1u) {
                device const uchar *blk = vc + sg * 18u;
                const float d = simd_broadcast((lane == 0u) ? evq_half_load(blk) : 0.0f, 0u);
                const uchar byte = blk[2u + (lane & 15u)];
                const int q = (lane < 16u) ? int(byte & 0x0Fu) : int(byte >> 4u);
                vv = float(q - 8) * d;
            } else {
                vv = float(((device const half *)vc)[tid]);
            }
            o_acc = fma(p, vv, o_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n_splits == 1u) {
        const float inv_l = (tg_l > 0.0f) ? (1.0f / tg_l) : 0.0f;
        tg_o[tid] = o_acc * inv_l;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<true>(tg_o, tg_had, tid);
        }
        out_or_part_o[h * hd + tid] = tg_o[tid] * evq_sigmoid(gate_in[h * hd + tid]);
    } else {
        const uint p_idx = h * n_splits + sp;
        out_or_part_o[p_idx * hd + tid] = o_acc;
        if (tid == 0u) {
            part_ml[p_idx * 2u + 0u] = tg_m;
            part_ml[p_idx * 2u + 1u] = tg_l;
        }
    }
}

kernel void kernel_evon_qsa_gqa_reduce(
        constant EvonQsaAttnArgs &args [[buffer(0)]],
        device const float *part_o     [[buffer(1)]],
        device const float *part_ml    [[buffer(2)]],
        device const float *gate_in    [[buffer(3)]],
        device float *out_gated        [[buffer(4)]],
        uint h   [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint hd = args.head_dim;
    const uint n_splits = args.n_splits;
    threadgroup float tg_o[256];
    threadgroup float4 tg_had[64];

    float max_m = -INFINITY;
    for (uint sp = 0u; sp < n_splits; ++sp) {
        const float m = part_ml[(h * n_splits + sp) * 2u];
        max_m = max(max_m, m);
    }
    float l_tot = 0.0f;
    float o_acc = 0.0f;
    if (max_m > -INFINITY) {
        for (uint sp = 0u; sp < n_splits; ++sp) {
            const uint p_idx = h * n_splits + sp;
            const float m = part_ml[p_idx * 2u];
            const float l = part_ml[p_idx * 2u + 1u];
            if (l > 0.0f && m > -INFINITY) {
                const float w = exp(m - max_m);
                l_tot += l * w;
                o_acc = fma(part_o[p_idx * hd + tid], w, o_acc);
            }
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    tg_o[tid] = o_acc * inv_l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (args.kv_mode == 1u) {
        evq_hadamard_256_tg<true>(tg_o, tg_had, tid);
    }
    out_gated[h * hd + tid] = tg_o[tid] * evq_sigmoid(gate_in[h * hd + tid]);
}

// ===========================================================================
// 3F. QSA Output Projection: Q5_K [4096, 2048] -> scratch + OFF_BLKOUT
// ===========================================================================
struct EvonQsaOutArgs {
    uint k;
    uint n;
};

kernel void kernel_evon_qsa_out_proj(
        constant EvonQsaOutArgs &args [[buffer(0)]],
        device const uchar *w_out     [[buffer(1)]],
        device const float *x_in      [[buffer(2)]],
        device float *blk_out         [[buffer(3)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_global = tg_id * n_sg + sg;
    threadgroup float tg_x[4096];
    evq_load_tg(tg_x, x_in, args.k, tid, tpg);
    for (uint row0 = sg_global * 4u; row0 < args.n; row0 += total_sg * 4u) {
        float acc[4];
        evq_q5_k_row_dot<4u>(w_out, tg_x, args.k, args.n, row0, lane, acc);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u && row0 + r < args.n) blk_out[row0 + r] = s;
        }
    }
}

// ===========================================================================
// 4A. Final output_hc Grouped RMSNorm + Q8_0 down (8192 -> 256)
// 4B. Final output_hc Q8_0 up (256 -> 8192) + sigmoid gate + stream mean
// ===========================================================================
struct EvonOutputHcArgs {
    uint n_embd;
    uint hc_mult;
    uint hc_lr;
    float rms_eps;
};

kernel void kernel_evon_output_hc_norm(
        constant EvonOutputHcArgs &args [[buffer(0)]],
        device const float *w_norm      [[buffer(1)]],
        device float *scratch           [[buffer(2)]],
        uint s    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint tpg  [[threads_per_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint n_embd = args.n_embd;
    const uint base = s * n_embd;
    const uint n_sg = tpg >> 5u;
    threadgroup float tg_red[32];
    threadgroup float tg_inv;
    device const float *res_hc = scratch + EVQ_OFF_RES_HC + base;
    device float *xn = scratch + EVQ_OFF_XN + base;
    float sq = 0.0f;
    for (uint j = tid; j < n_embd; j += tpg) {
        const float v = res_hc[j];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) tg_red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(n_embd) + args.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_inv;
    for (uint j = tid; j < n_embd; j += tpg) {
        xn[j] = (res_hc[j] * inv_rms) * w_norm[base + j];
    }
}

kernel void kernel_evon_output_hc_down(
        constant EvonOutputHcArgs &args [[buffer(0)]],
        device const uchar *w_down      [[buffer(1)]],
        device float *scratch           [[buffer(2)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint hc_dim = args.n_embd * args.hc_mult;
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_global = tg_id * n_sg + sg;
    const float inv_hc = 1.0f / float(args.hc_mult);

    threadgroup float tg_x[4096];
    const uint nb_full = hc_dim >> 5u;
    const ulong row_bytes = ulong(nb_full) * 34ul;
    const uint ix = lane >> 3u;
    const uint il = lane & 7u;

    for (uint row_base = 0u; row_base < args.hc_lr; row_base += total_sg * 2u) {
        const uint row0 = row_base + sg_global * 2u;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint chunk = 0u; chunk < hc_dim; chunk += 4096u) {
            const uint len = min(4096u, hc_dim - chunk);
            evq_load_tg(tg_x, scratch + EVQ_OFF_XN + chunk, len, tid, tpg);
            if (row0 < args.hc_lr) {
                const uint nb_chunk = len >> 5u;
                const uint ib_off = chunk >> 5u;
                for (uint ib = ix; ib < nb_chunk; ib += 4u) {
                    const float4 xv = *(threadgroup const float4 *)(tg_x + (ib << 5u) + (il << 2u));
                    device const uchar *b0 = w_down + ulong(row0) * row_bytes + ulong(ib_off + ib) * 34ul;
                    acc0 = fma(dot(float4(char4(*(device const packed_char4 *)(b0 + 2u + (il << 2u)))), xv), evq_half_load(b0), acc0);
                    if (row0 + 1u < args.hc_lr) {
                        device const uchar *b1 = w_down + ulong(row0 + 1u) * row_bytes + ulong(ib_off + ib) * 34ul;
                        acc1 = fma(dot(float4(char4(*(device const packed_char4 *)(b1 + 2u + (il << 2u)))), xv), evq_half_load(b1), acc1);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row0 < args.hc_lr) {
            const float s0 = simd_sum(acc0);
            const float s1 = simd_sum(acc1);
            if (lane == 0u) {
                scratch[EVQ_OFF_LO + row0] = evq_silu(s0 * inv_hc);
                if (row0 + 1u < args.hc_lr) {
                    scratch[EVQ_OFF_LO + row0 + 1u] = evq_silu(s1 * inv_hc);
                }
            }
        }
    }
}

kernel void kernel_evon_output_hc_up_mix(
        constant EvonOutputHcArgs &args [[buffer(0)]],
        device const uchar *w_up        [[buffer(1)]],
        device float *scratch           [[buffer(2)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_embd = args.n_embd;
    const uint hc_mult = args.hc_mult;
    const uint hc_lr = args.hc_lr;
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_global = tg_id * n_sg + sg;
    const float inv_hc = 1.0f / float(hc_mult);

    threadgroup float tg_lo[256];
    evq_load_tg(tg_lo, scratch + EVQ_OFF_LO, hc_lr, tid, tpg);

    for (uint j = sg_global; j < n_embd; j += total_sg) {
        float mix = 0.0f;
        for (uint s = 0u; s < hc_mult; ++s) {
            const uint row = s * n_embd + j;
            float acc[1];
            evq_q8_0_row_dot<1u>(w_up, tg_lo, hc_lr, n_embd * hc_mult, row, lane, acc);
            const float g = simd_sum(acc[0]);
            if (lane == 0u) {
                mix = fma(scratch[EVQ_OFF_XN + row], evq_sigmoid(g) * inv_hc, mix);
            }
        }
        if (lane == 0u) {
            scratch[EVQ_OFF_MIXED + j] = mix;
        }
    }
}

// ===========================================================================
// 5. L1-Cached Non-Persistent FFN Router + Shared Expert (Stage 2C-2 A/B)
//    Runs without `coherent(device)` or grid barriers on serial encoders.
// ===========================================================================
struct EvonRouterShexpArgs {
    uint n_embd;
    uint n_expert;
    uint n_ff_shexp;
    uint top_k;
};

kernel void kernel_evon_ffn_router_shexp(
        constant EvonRouterShexpArgs &args [[buffer(0)]],
        device const float *w_router       [[buffer(1)]],
        device const float *w_shexp_gate   [[buffer(2)]],
        device const uchar *wg_shexp       [[buffer(3)]],
        device const uchar *wu_shexp       [[buffer(4)]],
        device const float *x_mixed        [[buffer(5)]],
        device float *router_logits        [[buffer(6)]],
        device float *shexp_gate_out       [[buffer(7)]],
        device float *shexp_mid_out        [[buffer(8)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_g = tg_id * n_sg + sg;
    const uint k = args.n_embd;
    const uint k4 = k >> 2u;

    threadgroup float tg_x[2048];
    evq_load_tg(tg_x, x_mixed, k, tid, tpg);
    threadgroup const float4 *x4 = (threadgroup const float4 *)tg_x;

    // 1. Router logits [n_expert] + scalar shexp_gate
    const uint r_pairs = (args.n_expert + 1u) >> 1u;
    for (uint pid = sg_g; pid < r_pairs; pid += total_sg) {
        const uint r0 = pid << 1u;
        device const float4 *wr0 = (device const float4 *)(w_router + ulong(r0) * ulong(k));
        device const float4 *wr1 = (device const float4 *)(w_router + ulong(min(r0 + 1u, args.n_expert - 1u)) * ulong(k));
        float a0 = 0.0f, a1 = 0.0f;
        for (uint j = lane; j < k4; j += 32u) {
            const float4 xv = x4[j];
            a0 = fma(dot(wr0[j], xv), 1.0f, a0);
            a1 = fma(dot(wr1[j], xv), 1.0f, a1);
        }
        const float s0 = simd_sum(a0);
        const float s1 = simd_sum(a1);
        if (lane == 0u) {
            router_logits[r0] = s0;
            if (r0 + 1u < args.n_expert) router_logits[r0 + 1u] = s1;
        }
    }
    if (sg_g == 0u) {
        device const float4 *ws4 = (device const float4 *)w_shexp_gate;
        float acc = 0.0f;
        for (uint j = lane; j < k4; j += 32u) acc = fma(dot(ws4[j], x4[j]), 1.0f, acc);
        const float s = simd_sum(acc);
        if (lane == 0u) shexp_gate_out[0] = evq_sigmoid(s);
    }

    // 2. Shared expert gate + up + SiLU (Q8_0 [2048, 512])
    const uint s_pairs = (args.n_ff_shexp + 1u) >> 1u;
    for (uint pid = sg_g; pid < s_pairs; pid += total_sg) {
        const uint row0 = pid << 1u;
        float ag[2], au[2];
        evq_q8_0_row_dot<2u>(wg_shexp, tg_x, k, args.n_ff_shexp, row0, lane, ag);
        evq_q8_0_row_dot<2u>(wu_shexp, tg_x, k, args.n_ff_shexp, row0, lane, au);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const float g = simd_sum(ag[r]);
            const float u = simd_sum(au[r]);
            if (lane == 0u && row0 + r < args.n_ff_shexp) {
                shexp_mid_out[row0 + r] = evq_silu(g) * u;
            }
        }
    }
}

kernel void kernel_evon_ffn_shexp_down(
        constant EvonRouterShexpArgs &args [[buffer(0)]],
        device const uchar *wd_shexp       [[buffer(1)]],
        device const float *shexp_mid      [[buffer(2)]],
        device const float *shexp_gate     [[buffer(3)]],
        device float *blk_out              [[buffer(4)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_g = tg_id * n_sg + sg;
    const float sg_val = shexp_gate[0];
    threadgroup float tg_x[512];
    evq_load_tg(tg_x, shexp_mid, args.n_ff_shexp, tid, tpg);
    for (uint row0 = sg_g * 4u; row0 < args.n_embd; row0 += total_sg * 4u) {
        float acc[4];
        evq_q8_0_row_dot<4u>(wd_shexp, tg_x, args.n_ff_shexp, args.n_embd, row0, lane, acc);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u && row0 + r < args.n_embd) {
                blk_out[row0 + r] = s * sg_val;
            }
        }
    }
}

// ===========================================================================
// 6. Wave 10 Stage 2C-2.5 (Option B): High-Occupancy L1-Cached GDN & HC Kernels
//    All plain `device` (zero `coherent(device)`), zero grid barriers, STKL=0.
// ===========================================================================
template <uint NR0>
inline void evq_q8_0_row_dot_dev(
        device const uchar *w,
        device const float *x,
        uint k,
        uint n,
        uint row0,
        uint lane,
        thread float (&acc)[NR0]) {
    const uint nb = k >> 5u;
    const ulong row_bytes = ulong(nb) * 34ul;
    const uint ix = lane >> 3u;
    const uint il = lane & 7u;
    const bool full = (row0 + NR0 <= n);
    device const uchar *blk_r[NR0];
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const uint row = (full || row0 + r < n) ? (row0 + r) : row0;
        blk_r[r] = w + ulong(row) * row_bytes + ulong(ix) * 34ul;
        acc[r] = 0.0f;
    }
    for (uint ib = ix; ib < nb; ib += 4u) {
        const float4 xv = *(device const float4 *)(x + (ib << 5u) + (il << 2u));
        #pragma unroll
        for (uint r = 0u; r < NR0; ++r) {
            if (!full && row0 + r >= n) continue;
            device const uchar *blk = blk_r[r];
            blk_r[r] += 136u;
            const float d = evq_half_load(blk);
            const char4 q4 = char4(*(device const packed_char4 *)(blk + 2u + (il << 2u)));
            acc[r] = fma(dot(float4(q4), xv), d, acc[r]);
        }
    }
}

template <uint NR0>
inline void evq_q4_k_row_dot_dev(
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

        const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
        const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
        const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
        const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);

        #pragma unroll
        for (uint r = 0u; r < NR0; ++r) {
            if (!full && row0 + r >= n) continue;
            device const uchar *blk = blk_r[r];
            blk_r[r] += 576u;
            const float2 dm = float2(*(device const half2 *)blk);
            device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
            const ushort sc16_0 = s0 & kmask1;
            const ushort sc16_1 = s2 & kmask1;
            const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
            const ushort4 q1 = *(device const ushort4 *)(blk + qs_lane_off);
            const ushort4 q2 = *(device const ushort4 *)(blk + qs_lane_off + 64u);
            const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), float4(q1 & 0x000Fu));
            const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), float4(q1 & 0x0F00u));
            const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), float4(q1 & 0x00F0u));
            const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), float4(q1 & 0xF000u));
            const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), float4(q2 & 0x000Fu));
            const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), float4(q2 & 0x0F00u));
            const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), float4(q2 & 0x00F0u));
            const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), float4(q2 & 0xF000u));
            const float pos = fma(float(sc16_0 & 0xFFu), fma(a11, 1.0f / 256.0f, a10),
                              fma(float(sc16_0 >> 8u) * (1.0f / 16.0f), fma(a13, 1.0f / 256.0f, a12),
                              fma(float(sc16_2 & 0xFFu), fma(a21, 1.0f / 256.0f, a20),
                                  float(sc16_2 >> 8u) * (1.0f / 16.0f) * fma(a23, 1.0f / 256.0f, a22))));
            const float neg = fma(sy0, float(sc16_1 & 0xFFu),
                              fma(sy1, float(sc16_1 >> 8u),
                              fma(sy2, float(sc16_3 & 0xFFu),
                                  sy3 * float(sc16_3 >> 8u))));
            acc[r] = fma(dm.x, pos, fma(-dm.y, neg, acc[r]));
        }
    }
}

struct EvonHcDownFastArgs {
    uint hc_dim;
    uint n_lo;
    uint hc;
    float inv_hc;
};

// Full-GPU split-K Q8_0 hc_down_inject:
// Grid: (130, 1, 1) x (256, 1, 1) -> 2 rows/TG, 8 simdgroups splitting K=8192 inside TG SRAM.
kernel void kernel_evon_hc_down_q8_0_fast(
        constant EvonHcDownFastArgs &args [[buffer(0)]],
        device const uchar *w             [[buffer(1)]],
        device const float *xn            [[buffer(2)]],
        device float *lo_out              [[buffer(3)]],
        device float *inj_out             [[buffer(4)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + args.hc;
    const uint row0 = tg_id * 2u;
    if (row0 >= total_n) return;
    const uint nb = args.hc_dim >> 5u;
    const ulong row_bytes = ulong(nb) * 34ul;
    const uint ix = lane >> 3u;
    const uint il = lane & 7u;
    const bool has_r1 = (row0 + 1u < total_n);

    device const uchar *b0 = w + ulong(row0) * row_bytes + ulong(sg * 4u + ix) * 34ul;
    device const uchar *b1 = w + ulong(has_r1 ? row0 + 1u : row0) * row_bytes + ulong(sg * 4u + ix) * 34ul;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint ib = sg * 4u + ix; ib < nb; ib += 32u) {
        const float4 xv = *(device const float4 *)(xn + (ib << 5u) + (il << 2u));
        a0 = fma(dot(float4(char4(*(device const packed_char4 *)(b0 + 2u + (il << 2u)))), xv), evq_half_load(b0), a0);
        b0 += 32u * 34u;
        if (has_r1) {
            a1 = fma(dot(float4(char4(*(device const packed_char4 *)(b1 + 2u + (il << 2u)))), xv), evq_half_load(b1), a1);
            b1 += 32u * 34u;
        }
    }
    const float s0 = simd_sum(a0);
    const float s1 = simd_sum(a1);
    threadgroup float tg_red[16];
    if (lane == 0u) {
        tg_red[sg] = s0;
        tg_red[8u + sg] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float t0 = simd_sum(lane < 8u ? tg_red[lane] : 0.0f);
        const float t1 = simd_sum(lane < 8u ? tg_red[8u + lane] : 0.0f);
        if (lane == 0u) {
            const float u0 = t0 * args.inv_hc;
            if (row0 < args.n_lo) lo_out[row0] = evq_silu(u0);
            else inj_out[row0 - args.n_lo] = 2.0f * evq_sigmoid(u0);
            if (has_r1) {
                const uint r1 = row0 + 1u;
                const float u1 = t1 * args.inv_hc;
                if (r1 < args.n_lo) lo_out[r1] = evq_silu(u1);
                else inj_out[r1 - args.n_lo] = 2.0f * evq_sigmoid(u1);
            }
        }
    }
}

struct EvonGdnQkvzBaArgs {
    uint k;
    uint n_qkvz;
    uint n_ba;
    uint _pad;
};

// Fused high-occupancy attn_qkv_gate (Q4_K, NR0=2) + ssm_beta_alpha (Q8_0, NR0=2).
// Grid: (1544, 1, 1) x (128, 1, 1) -> 6144 Q4_K row-pairs + 32 Q8_0 row-pairs = 6176 sgs EXACTLY.
kernel void kernel_evon_gdn_qkvz_ba_fast(
        constant EvonGdnQkvzBaArgs &args [[buffer(0)]],
        device const uchar *w_qkvz       [[buffer(1)]],
        device const uchar *w_ba         [[buffer(2)]],
        device const float *x_mixed      [[buffer(3)]],
        device float *qkvz_out           [[buffer(4)]],
        device float *ba_out             [[buffer(5)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint sg_g = tg_id * 4u + sg;
    const uint n_q_pairs = (args.n_qkvz + 1u) >> 1u;
    if (sg_g < n_q_pairs) {
        const uint row0 = sg_g * 2u;
        float acc[2];
        evq_q4_k_row_dot_dev<2u>(w_qkvz, x_mixed, args.k, args.n_qkvz, row0, lane, acc);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u && row0 + r < args.n_qkvz) qkvz_out[row0 + r] = s;
        }
    } else {
        const uint row0 = (sg_g - n_q_pairs) * 2u;
        if (row0 >= args.n_ba) return;
        float acc[2];
        evq_q8_0_row_dot_dev<2u>(w_ba, x_mixed, args.k, args.n_ba, row0, lane, acc);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u && row0 + r < args.n_ba) ba_out[row0 + r] = s;
        }
    }
}

struct EvonGdnFastArgs {
    uint n_k_heads;
    uint n_v_heads;
    uint head_dim;
    float eps;
};

// High-occupancy split-row DeltaNet step (4 TGs/head x 256 threads = 128 TGs total).
// Writes raw un-normalized `y_raw[32*128]` and exact deterministic `y_sq_part[32*4]`.
// `kernel_evon_gdn_ssm_out_evdn_fast` finishes EVDN deterministically inside `tg_x` staging.
kernel void kernel_evon_gdn_step_fast(
        constant EvonGdnFastArgs &args [[buffer(0)]],
        device const float *qkvz       [[buffer(1)]],
        device const float *ba         [[buffer(2)]],
        device const float *conv_in    [[buffer(3)]],
        device float *conv_out         [[buffer(4)]],
        device const float *conv_w     [[buffer(5)]],
        device const float *ssm_dt     [[buffer(6)]],
        device const float *ssm_a      [[buffer(7)]],
        device float *state            [[buffer(8)]],
        device float *y_raw_out        [[buffer(9)]],
        device float *y_sq_part_out    [[buffer(10)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint h = tg_id >> 2u;
    const uint sub = tg_id & 3u;
    const uint n_k = args.n_k_heads;
    const uint n_v = args.n_v_heads;
    const uint D = args.head_dim; // 128
    if (h >= n_v || D != 128u) return;

    const uint key_dim = n_k * D;
    const uint val_dim = n_v * D;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint kh = h % n_k;
    const uint row_start = sub * 32u;

    threadgroup float tg_q[128];
    threadgroup float tg_k[128];
    threadgroup float tg_v[32];
    threadgroup float tg_y[32];
    threadgroup float tg_red[8];
    threadgroup float tg_scalar[4]; // [inv_q, inv_k, beta, g_exp]

    // First 128 threads compute q/k conv1d (needed by all 4 sub-TGs via L1 cache);
    // sub==0 also writes q/k/v conv_out uniquely (zero race!).
    float q_raw = 0.0f, k_raw = 0.0f;
    if (tid < 128u) {
        const uint c_q = kh * D + tid;
        const uint c_k = key_dim + kh * D + tid;
        const float qs0 = conv_in[c_q];
        const float qs1 = conv_in[conv_dim + c_q];
        const float qs2 = conv_in[2u * conv_dim + c_q];
        const float qx3 = qkvz[c_q];
        q_raw = evq_silu(dot(float4(qs0, qs1, qs2, qx3), *(device const float4 *)(conv_w + c_q * 4u)));

        const float ks0 = conv_in[c_k];
        const float ks1 = conv_in[conv_dim + c_k];
        const float ks2 = conv_in[2u * conv_dim + c_k];
        const float kx3 = qkvz[c_k];
        k_raw = evq_silu(dot(float4(ks0, ks1, ks2, kx3), *(device const float4 *)(conv_w + c_k * 4u)));

        if (sub == 0u && h < n_k) {
            conv_out[c_q] = qs1;
            conv_out[conv_dim + c_q] = qs2;
            conv_out[2u * conv_dim + c_q] = qx3;
            conv_out[c_k] = ks1;
            conv_out[conv_dim + c_k] = ks2;
            conv_out[2u * conv_dim + c_k] = kx3;
        }
        const uint c_v = 2u * key_dim + h * D + tid;
        const float vs0 = conv_in[c_v];
        const float vs1 = conv_in[conv_dim + c_v];
        const float vs2 = conv_in[2u * conv_dim + c_v];
        const float vx3 = qkvz[c_v];
        const float v_raw = evq_silu(dot(float4(vs0, vs1, vs2, vx3), *(device const float4 *)(conv_w + c_v * 4u)));
        if (tid >= row_start && tid < row_start + 32u) {
            tg_v[tid - row_start] = v_raw;
        }
        if (sub == 0u) {
            conv_out[c_v] = vs1;
            conv_out[conv_dim + c_v] = vs2;
            conv_out[2u * conv_dim + c_v] = vx3;
        }
    }

    float q2 = simd_sum(q_raw * q_raw);
    float k2 = simd_sum(k_raw * k_raw);
    if (sg < 4u && lane == 0u) {
        tg_red[sg] = q2;
        tg_red[4u + sg] = k2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tq = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
        const float tk = simd_sum(lane < 4u ? tg_red[4u + lane] : 0.0f);
        if (lane == 0u) {
            tg_scalar[0] = 1.0f / sqrt(tq + args.eps);
            tg_scalar[1] = 1.0f / sqrt(tk + args.eps);
            tg_scalar[2] = evq_sigmoid(ba[h]);
            const float xg = ba[n_v + h] + ssm_dt[h];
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

    // 8 simdgroups handle 32 rows -> EXACTLY 4 rows per simdgroup, zero tail!
    const float4 k4 = *(threadgroup const float4 *)(tg_k + (lane << 2u));
    const float4 q4 = *(threadgroup const float4 *)(tg_q + (lane << 2u));
    const float scale = 1.0f / sqrt(128.0f);
    device float *s_head = state + ulong(h) * 16384ul;

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint local_row = r * 8u + sg;
        const uint row = row_start + local_row;
        device float4 *s_row = (device float4 *)(s_head + row * 128u) + lane;
        float4 ls = (*s_row) * g_exp;
        const float s_k = simd_sum(dot(ls, k4));
        const float delta = (tg_v[local_row] - s_k) * beta;
        ls = fma(k4, delta, ls);
        *s_row = ls;
        const float y = simd_sum(dot(ls, q4)) * scale;
        if (lane == 0u) tg_y[local_row] = y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float yv = tg_y[lane];
        y_raw_out[h * 128u + row_start + lane] = yv;
        const float ys = simd_sum(yv * yv);
        if (lane == 0u) {
            y_sq_part_out[h * 4u + sub] = ys;
        }
    }
}

struct EvonSsmOutEvdnArgs {
    uint k;
    uint n;
    float eps;
    uint _pad;
};

template <uint NR0>
inline void evq_q4_k_row_dot_tg(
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
    device const uchar *blk_r[NR0];
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const uint row = (full || row0 + r < n) ? (row0 + r) : row0;
        blk_r[r] = w + ulong(row) * row_bytes + ulong(ix) * 144ul;
    }

    for (uint ib = ix; ib < nb; ib += 4u) {
        threadgroup const float *y4 = x + (ib << 8u) + y_lane_off;
        const float4 yl_a = *(threadgroup const float4 *)(y4 + 0u);
        const float4 yl_b = *(threadgroup const float4 *)(y4 + 4u);
        const float4 yl_c = *(threadgroup const float4 *)(y4 + 32u);
        const float4 yl_d = *(threadgroup const float4 *)(y4 + 36u);
        const float4 yh_a = *(threadgroup const float4 *)(y4 + 128u);
        const float4 yh_b = *(threadgroup const float4 *)(y4 + 132u);
        const float4 yh_c = *(threadgroup const float4 *)(y4 + 160u);
        const float4 yh_d = *(threadgroup const float4 *)(y4 + 164u);

        const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
        const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
        const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
        const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);

        #pragma unroll
        for (uint r = 0u; r < NR0; ++r) {
            if (!full && row0 + r >= n) continue;
            device const uchar *blk = blk_r[r];
            blk_r[r] += 576u;
            const float2 dm = float2(*(device const half2 *)blk);
            device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
            const ushort sc16_0 = s0 & kmask1;
            const ushort sc16_1 = s2 & kmask1;
            const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
            const ushort4 q1 = *(device const ushort4 *)(blk + qs_lane_off);
            const ushort4 q2 = *(device const ushort4 *)(blk + qs_lane_off + 64u);
            const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), float4(q1 & 0x000Fu));
            const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), float4(q1 & 0x0F00u));
            const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), float4(q1 & 0x00F0u));
            const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), float4(q1 & 0xF000u));
            const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), float4(q2 & 0x000Fu));
            const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), float4(q2 & 0x0F00u));
            const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), float4(q2 & 0x00F0u));
            const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), float4(q2 & 0xF000u));
            const float pos = fma(float(sc16_0 & 0xFFu), fma(a11, 1.0f / 256.0f, a10),
                              fma(float(sc16_0 >> 8u) * (1.0f / 16.0f), fma(a13, 1.0f / 256.0f, a12),
                              fma(float(sc16_2 & 0xFFu), fma(a21, 1.0f / 256.0f, a20),
                                  float(sc16_2 >> 8u) * (1.0f / 16.0f) * fma(a23, 1.0f / 256.0f, a22))));
            const float neg = fma(sy0, float(sc16_1 & 0xFFu),
                              fma(sy1, float(sc16_1 >> 8u),
                              fma(sy2, float(sc16_3 & 0xFFu),
                                  sy3 * float(sc16_3 >> 8u))));
            acc[r] = fma(dm.x, pos, fma(-dm.y, neg, acc[r]));
        }
    }
}

// Fused deterministic EVDN (from `y_raw` + `y_sq_part`) + high-occupancy Q4_K ssm_out.
// Grid: (128, 1, 1) x (128, 1, 1) -> NR0=4, 512 sgs x 4 = 2048 rows EXACTLY.
kernel void kernel_evon_gdn_ssm_out_evdn_fast(
        constant EvonSsmOutEvdnArgs &args [[buffer(0)]],
        device const uchar *w_out         [[buffer(1)]],
        device const float *y_raw         [[buffer(2)]],
        device const float *y_sq_part     [[buffer(3)]],
        device const float *qkvz          [[buffer(4)]],
        device const float *ssm_norm      [[buffer(5)]],
        device float *blk_out             [[buffer(6)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_sg = tpg >> 5u;
    const uint sg_g = tg_id * n_sg + sg;
    const uint row0 = sg_g * 4u;
    if (row0 >= args.n) return;

    // Cooperatively finish deterministic EVDN into tg_x[4096] (16 KiB).
    threadgroup float tg_inv[32];
    threadgroup float tg_x[4096];
    if (tid < 32u) {
        const uint p = tid * 4u;
        const float tot = (y_sq_part[p + 0u] + y_sq_part[p + 1u])
                        + (y_sq_part[p + 2u] + y_sq_part[p + 3u]);
        tg_inv[tid] = 1.0f / sqrt(tot / 128.0f + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float *z_base = qkvz + 8192u;
    for (uint j = tid; j < 4096u; j += tpg) {
        const uint h = j >> 7u;
        const uint d = j & 127u;
        tg_x[j] = (y_raw[j] * tg_inv[h]) * ssm_norm[d] * evq_sigmoid(z_base[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[4];
    evq_q4_k_row_dot_tg<4u>(w_out, tg_x, args.k, args.n, row0, lane, acc);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < args.n) blk_out[row0 + r] = s;
    }
}

// Balanced 512-sg router + shexp_gu (zero tg_x staging, 1.000x exact byte balance!).
// Grid: (128, 1, 1) x (128, 1, 1) -> sg 0..255: router (1 row/sg = 8.19 KB/sg),
//                                     sg 256..511: shexp_gu (2 rows/sg = 8.70 KB/sg).
kernel void kernel_evon_ffn_router_shexp_fast(
        constant EvonRouterShexpArgs &args [[buffer(0)]],
        device const float *w_router       [[buffer(1)]],
        device const float *w_shexp_gate   [[buffer(2)]],
        device const uchar *wg_shexp       [[buffer(3)]],
        device const uchar *wu_shexp       [[buffer(4)]],
        device const float *x_mixed        [[buffer(5)]],
        device float *router_logits        [[buffer(6)]],
        device float *shexp_gate_out       [[buffer(7)]],
        device float *shexp_mid_out        [[buffer(8)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint sg_g = tg_id * 4u + sg;
    const uint k = args.n_embd;
    const uint k4 = k >> 2u;
    device const float4 *x4 = (device const float4 *)x_mixed;

    if (sg_g < args.n_expert) {
        device const float4 *wr = (device const float4 *)(w_router + ulong(sg_g) * ulong(k));
        float acc = 0.0f;
        for (uint j = lane; j < k4; j += 32u) {
            acc = fma(dot(wr[j], x4[j]), 1.0f, acc);
        }
        const float s = simd_sum(acc);
        if (lane == 0u) router_logits[sg_g] = s;
        if (sg_g == 0u) {
            device const float4 *ws = (device const float4 *)w_shexp_gate;
            float gs = 0.0f;
            for (uint j = lane; j < k4; j += 32u) gs = fma(dot(ws[j], x4[j]), 1.0f, gs);
            const float g = simd_sum(gs);
            if (lane == 0u) shexp_gate_out[0] = evq_sigmoid(g);
        }
    } else {
        const uint row0 = (sg_g - args.n_expert) * 2u;
        if (row0 >= args.n_ff_shexp) return;
        float ag[2], au[2];
        evq_q8_0_row_dot_dev<2u>(wg_shexp, x_mixed, k, args.n_ff_shexp, row0, lane, ag);
        evq_q8_0_row_dot_dev<2u>(wu_shexp, x_mixed, k, args.n_ff_shexp, row0, lane, au);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const float g = simd_sum(ag[r]);
            const float u = simd_sum(au[r]);
            if (lane == 0u && row0 + r < args.n_ff_shexp) {
                shexp_mid_out[row0 + r] = evq_silu(g) * u;
            }
        }
    }
}

// Full-GPU 1.000-wave shexp_down (128 TGs x 128 threads, NR0=4 -> 2048 rows EXACTLY).
kernel void kernel_evon_ffn_shexp_down_fast(
        constant EvonRouterShexpArgs &args [[buffer(0)]],
        device const uchar *wd_shexp       [[buffer(1)]],
        device const float *shexp_mid      [[buffer(2)]],
        device const float *shexp_gate     [[buffer(3)]],
        device float *blk_out              [[buffer(4)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg_id * 4u + sg) * 4u;
    if (row0 >= args.n_embd) return;
    const float sg_val = shexp_gate[0];
    float acc[4];
    evq_q8_0_row_dot_dev<4u>(wd_shexp, shexp_mid, args.n_ff_shexp, args.n_embd, row0, lane, acc);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < args.n_embd) {
            blk_out[row0 + r] = s * sg_val;
        }
    }
}

// Tiny 32-TG deterministic EVDN tail: finishes RMSNorm(y_raw) * ssm_norm * sigmoid(z)
// using the exact 4-element `y_sq_part` produced by `kernel_evon_gdn_step_fast`.
kernel void kernel_evon_gdn_evdn_fast(
        constant EvonSsmOutEvdnArgs &args [[buffer(0)]],
        device const float *y_raw         [[buffer(1)]],
        device const float *y_sq_part     [[buffer(2)]],
        device const float *qkvz          [[buffer(3)]],
        device const float *ssm_norm      [[buffer(4)]],
        device float *gdn_out             [[buffer(5)]],
        uint h    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]]) {
    if (h >= 32u || tid >= 128u) return;
    const uint p = h * 4u;
    const float tot = (y_sq_part[p + 0u] + y_sq_part[p + 1u])
                    + (y_sq_part[p + 2u] + y_sq_part[p + 3u]);
    const float inv = 1.0f / sqrt(tot / 128.0f + args.eps);
    const uint j = h * 128u + tid;
    gdn_out[j] = (y_raw[j] * inv) * ssm_norm[tid] * evq_sigmoid(qkvz[8192u + j]);
}

// ===========================================================================
// 7. Stage 2C-3A: blk.40 MTP Draft Layer Kernels (all quantized weights Q4_K)
// ===========================================================================
struct EvonCopyArgs {
    uint count_f32;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void kernel_evon_copy_f32(
        constant EvonCopyArgs &args [[buffer(0)]],
        device const float *src     [[buffer(1)]],
        device float *dst           [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    const uint n4 = args.count_f32 >> 2u;
    if (gid < n4) {
        ((device float4 *)dst)[gid] = ((device const float4 *)src)[gid];
    }
}

struct EvonMtpEhArgs {
    uint token_id;
    uint n_embd;
    uint hc_mult;
    float rms_eps;
};

// Grid: (2, 1, 1) x (256, 1, 1)
// TG 0: IQ4_NL token_embd[token_id] -> RMSNorm(enorm) -> eh_buf[0..n_embd]
// TG 1: FULL-(hc_mult*n_embd) RMSNorm(h_in, hnorm) -> eh_buf[n_embd..n_embd+hc_dim]
kernel void kernel_evon_mtp_eh_norm(
        constant EvonMtpEhArgs &args [[buffer(0)]],
        device const uchar *tok_embd [[buffer(1)]],
        device const float *w_enorm  [[buffer(2)]],
        device const float *h_in     [[buffer(3)]],
        device const float *w_hnorm  [[buffer(4)]],
        device float *eh_buf         [[buffer(5)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_embd = args.n_embd;
    const uint hc_dim = n_embd * args.hc_mult;
    const uint n_sg = tpg >> 5u;
    threadgroup float tg_red[32];
    threadgroup float tg_inv;

    if (tg_id == 0u) {
        const uint nb = n_embd >> 5u;
        const ulong row_bytes = ulong(nb) * 18ul;
        device const uchar *row = tok_embd + ulong(args.token_id) * row_bytes;
        threadgroup float tg_e[2048];
        float sq = 0.0f;
        for (uint ib = tid; ib < nb; ib += tpg) {
            device const uchar *blk = row + ulong(ib) * 18ul;
            const float d = evq_half_load(blk);
            const uint base = ib << 5u;
            for (uint j = 0u; j < 16u; ++j) {
                const uchar b = blk[2u + j];
                const float v0 = float(KVALUES_IQ4_NL[b & 0x0Fu]) * d;
                const float v1 = float(KVALUES_IQ4_NL[b >> 4u]) * d;
                tg_e[base + j] = v0;
                tg_e[base + 16u + j] = v1;
                sq = fma(v0, v0, fma(v1, v1, sq));
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(n_embd) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = tg_inv;
        for (uint j = tid; j < n_embd; j += tpg) {
            eh_buf[j] = (tg_e[j] * inv) * w_enorm[j];
        }
    } else {
        float sq = 0.0f;
        for (uint j = tid; j < hc_dim; j += tpg) {
            const float v = h_in[j];
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(hc_dim) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = tg_inv;
        device float *h_out = eh_buf + n_embd;
        for (uint j = tid; j < hc_dim; j += tpg) {
            h_out[j] = (h_in[j] * inv) * w_hnorm[j];
        }
    }
}

// Reuses eh_proj Q4_K weights 4x across all streams (e_norm computed ONCE per row).
// Grid: (64, 1, 1) x (256, 1, 1)
kernel void kernel_evon_mtp_eh_proj(
        constant EvonMtpEhArgs &args [[buffer(0)]],
        device const uchar *w_eh     [[buffer(1)]],
        device const float *eh_buf   [[buffer(2)]],
        device float *scratch        [[buffer(3)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr ushort kmask1 = 0x3f3fu;
    constexpr ushort kmask2 = 0x0f0fu;
    constexpr ushort kmask3 = 0xc0c0u;

    const uint n_embd = args.n_embd;
    const uint nb_half = n_embd >> 8u;
    const uint nb_full = nb_half << 1u;
    const ulong row_bytes = ulong(nb_full) * 144ul;
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_g = tg_id * n_sg + sg;

    const uint ix = lane >> 3u;
    const uint it = lane & 7u;
    const uint iq = it >> 2u;
    const uint ir = it & 3u;
    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qs_lane_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);

    threadgroup float tg_e[2048];
    evq_load_tg(tg_e, eh_buf, n_embd, tid, tpg);
    device const float *h_base = eh_buf + n_embd;

    for (uint row = sg_g; row < n_embd; row += total_sg) {
        device const uchar *row_ptr = w_eh + ulong(row) * row_bytes;
        float e_acc = 0.0f;
        for (uint ib = ix; ib < nb_half; ib += 4u) {
            threadgroup const float *y4 = tg_e + (ib << 8u) + y_lane_off;
            const float4 yl_a = *(threadgroup const float4 *)(y4 + 0u);
            const float4 yl_b = *(threadgroup const float4 *)(y4 + 4u);
            const float4 yl_c = *(threadgroup const float4 *)(y4 + 32u);
            const float4 yl_d = *(threadgroup const float4 *)(y4 + 36u);
            const float4 yh_a = *(threadgroup const float4 *)(y4 + 128u);
            const float4 yh_b = *(threadgroup const float4 *)(y4 + 132u);
            const float4 yh_c = *(threadgroup const float4 *)(y4 + 160u);
            const float4 yh_d = *(threadgroup const float4 *)(y4 + 164u);
            const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
            const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
            const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
            const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);

            device const uchar *blk = row_ptr + ulong(ib) * 144ul;
            const float2 dm = float2(*(device const half2 *)blk);
            device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
            const ushort sc16_0 = s0 & kmask1;
            const ushort sc16_1 = s2 & kmask1;
            const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
            const ushort4 q1 = *(device const ushort4 *)(blk + qs_lane_off);
            const ushort4 q2 = *(device const ushort4 *)(blk + qs_lane_off + 64u);
            const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), float4(q1 & 0x000Fu));
            const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), float4(q1 & 0x0F00u));
            const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), float4(q1 & 0x00F0u));
            const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), float4(q1 & 0xF000u));
            const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), float4(q2 & 0x000Fu));
            const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), float4(q2 & 0x0F00u));
            const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), float4(q2 & 0x00F0u));
            const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), float4(q2 & 0xF000u));
            const float pos = fma(float(sc16_0 & 0xFFu), fma(a11, 1.0f / 256.0f, a10),
                              fma(float(sc16_0 >> 8u) * (1.0f / 16.0f), fma(a13, 1.0f / 256.0f, a12),
                              fma(float(sc16_2 & 0xFFu), fma(a21, 1.0f / 256.0f, a20),
                                  float(sc16_2 >> 8u) * (1.0f / 16.0f) * fma(a23, 1.0f / 256.0f, a22))));
            const float neg = fma(sy0, float(sc16_1 & 0xFFu),
                              fma(sy1, float(sc16_1 >> 8u),
                              fma(sy2, float(sc16_3 & 0xFFu),
                                  sy3 * float(sc16_3 >> 8u))));
            e_acc = fma(dm.x, pos, fma(-dm.y, neg, e_acc));
        }

        float h_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint ib = ix; ib < nb_half; ib += 4u) {
            device const uchar *blk = row_ptr + ulong(nb_half + ib) * 144ul;
            const float2 dm = float2(*(device const half2 *)blk);
            device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
            const ushort sc16_0 = s0 & kmask1;
            const ushort sc16_1 = s2 & kmask1;
            const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
            const float d0 = float(sc16_0 & 0xFFu);
            const float d1 = float(sc16_0 >> 8u) * (1.0f / 16.0f);
            const float d2 = float(sc16_2 & 0xFFu);
            const float d3 = float(sc16_2 >> 8u) * (1.0f / 16.0f);
            const float m0 = float(sc16_1 & 0xFFu);
            const float m1 = float(sc16_1 >> 8u);
            const float m2 = float(sc16_3 & 0xFFu);
            const float m3 = float(sc16_3 >> 8u);
            const ushort4 q1 = *(device const ushort4 *)(blk + qs_lane_off);
            const ushort4 q2 = *(device const ushort4 *)(blk + qs_lane_off + 64u);
            const float4 w10 = float4(q1 & 0x000Fu);
            const float4 w11 = float4(q1 & 0x0F00u);
            const float4 w12 = float4(q1 & 0x00F0u);
            const float4 w13 = float4(q1 & 0xF000u);
            const float4 w20 = float4(q2 & 0x000Fu);
            const float4 w21 = float4(q2 & 0x0F00u);
            const float4 w22 = float4(q2 & 0x00F0u);
            const float4 w23 = float4(q2 & 0xF000u);

            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                device const float *y4 = h_base + s * n_embd + (ib << 8u) + y_lane_off;
                const float4 yl_a = *(device const float4 *)(y4 + 0u);
                const float4 yl_b = *(device const float4 *)(y4 + 4u);
                const float4 yl_c = *(device const float4 *)(y4 + 32u);
                const float4 yl_d = *(device const float4 *)(y4 + 36u);
                const float4 yh_a = *(device const float4 *)(y4 + 128u);
                const float4 yh_b = *(device const float4 *)(y4 + 132u);
                const float4 yh_c = *(device const float4 *)(y4 + 160u);
                const float4 yh_d = *(device const float4 *)(y4 + 164u);
                const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
                const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
                const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
                const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);
                const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), w10);
                const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), w11);
                const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), w12);
                const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), w13);
                const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), w20);
                const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), w21);
                const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), w22);
                const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), w23);
                const float pos = fma(d0, fma(a11, 1.0f / 256.0f, a10),
                                  fma(d1, fma(a13, 1.0f / 256.0f, a12),
                                  fma(d2, fma(a21, 1.0f / 256.0f, a20),
                                      d3 * fma(a23, 1.0f / 256.0f, a22))));
                const float neg = fma(sy0, m0, fma(sy1, m1, fma(sy2, m2, sy3 * m3)));
                h_acc[s] = fma(dm.x, pos, fma(-dm.y, neg, h_acc[s]));
            }
        }
        const float e_sum = simd_sum(e_acc);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const float h_sum = simd_sum(h_acc[s]);
            if (lane == 0u) {
                scratch[EVQ_OFF_RES_HC + s * n_embd + row] = e_sum + h_sum;
            }
        }
    }
}

struct EvonHcDownQ4KArgs {
    uint n_embd;
    uint hc_mult;
    uint hc_lr;
    uint has_inject;
};

// Handles both `hc_{attn,ffn}_down_inject` (260 rows, has_inject=1) and `hc_head_down` (256 rows, has_inject=0).
kernel void kernel_evon_hc_down_q4_k(
        constant EvonHcDownQ4KArgs &args [[buffer(0)]],
        device const uchar *w_down       [[buffer(1)]],
        device float *scratch            [[buffer(2)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr ushort kmask1 = 0x3f3fu;
    constexpr ushort kmask2 = 0x0f0fu;
    constexpr ushort kmask3 = 0xc0c0u;

    const uint hc_dim = args.n_embd * args.hc_mult;
    const uint n_rows = args.hc_lr + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_g = tg_id * n_sg + sg;
    const float inv_hc = 1.0f / float(args.hc_mult);

    const uint nb_full = hc_dim >> 8u;
    const ulong row_bytes = ulong(nb_full) * 144ul;
    const uint ix = lane >> 3u;
    const uint it = lane & 7u;
    const uint iq = it >> 2u;
    const uint ir = it & 3u;
    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qs_lane_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);

    threadgroup float tg_x[4096];

    for (uint row_base = 0u; row_base < n_rows; row_base += total_sg * 2u) {
        const uint row0 = row_base + sg_g * 2u;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint chunk = 0u; chunk < hc_dim; chunk += 4096u) {
            const uint len = min(4096u, hc_dim - chunk);
            evq_load_tg(tg_x, scratch + EVQ_OFF_XN + chunk, len, tid, tpg);
            if (row0 < n_rows) {
                const uint nb_chunk = len >> 8u;
                const uint ib_off = chunk >> 8u;
                for (uint ib = ix; ib < nb_chunk; ib += 4u) {
                    threadgroup const float *y4 = tg_x + (ib << 8u) + y_lane_off;
                    const float4 yl_a = *(threadgroup const float4 *)(y4 + 0u);
                    const float4 yl_b = *(threadgroup const float4 *)(y4 + 4u);
                    const float4 yl_c = *(threadgroup const float4 *)(y4 + 32u);
                    const float4 yl_d = *(threadgroup const float4 *)(y4 + 36u);
                    const float4 yh_a = *(threadgroup const float4 *)(y4 + 128u);
                    const float4 yh_b = *(threadgroup const float4 *)(y4 + 132u);
                    const float4 yh_c = *(threadgroup const float4 *)(y4 + 160u);
                    const float4 yh_d = *(threadgroup const float4 *)(y4 + 164u);
                    const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
                    const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
                    const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
                    const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);

                    for (uint r = 0u; r < 2u; ++r) {
                        const uint row = row0 + r;
                        if (row >= n_rows) continue;
                        device const uchar *blk = w_down + ulong(row) * row_bytes + ulong(ib_off + ib) * 144ul;
                        const float2 dm = float2(*(device const half2 *)blk);
                        device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
                        const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
                        const ushort sc16_0 = s0 & kmask1;
                        const ushort sc16_1 = s2 & kmask1;
                        const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
                        const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
                        const ushort4 q1 = *(device const ushort4 *)(blk + qs_lane_off);
                        const ushort4 q2 = *(device const ushort4 *)(blk + qs_lane_off + 64u);
                        const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), float4(q1 & 0x000Fu));
                        const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), float4(q1 & 0x0F00u));
                        const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), float4(q1 & 0x00F0u));
                        const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), float4(q1 & 0xF000u));
                        const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), float4(q2 & 0x000Fu));
                        const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), float4(q2 & 0x0F00u));
                        const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), float4(q2 & 0x00F0u));
                        const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), float4(q2 & 0xF000u));
                        const float pos = fma(float(sc16_0 & 0xFFu), fma(a11, 1.0f / 256.0f, a10),
                                          fma(float(sc16_0 >> 8u) * (1.0f / 16.0f), fma(a13, 1.0f / 256.0f, a12),
                                          fma(float(sc16_2 & 0xFFu), fma(a21, 1.0f / 256.0f, a20),
                                              float(sc16_2 >> 8u) * (1.0f / 16.0f) * fma(a23, 1.0f / 256.0f, a22))));
                        const float neg = fma(sy0, float(sc16_1 & 0xFFu),
                                          fma(sy1, float(sc16_1 >> 8u),
                                          fma(sy2, float(sc16_3 & 0xFFu),
                                              sy3 * float(sc16_3 >> 8u))));
                        const float val = fma(dm.x, pos, -dm.y * neg);
                        if (r == 0u) acc0 += val; else acc1 += val;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row0 < n_rows) {
            const float s0 = simd_sum(acc0);
            const float s1 = simd_sum(acc1);
            if (lane == 0u) {
                if (row0 < args.hc_lr) scratch[EVQ_OFF_LO + row0] = evq_silu(s0 * inv_hc);
                else scratch[EVQ_OFF_INJ + (row0 - args.hc_lr)] = 2.0f * evq_sigmoid(s0 * inv_hc);
                const uint r1 = row0 + 1u;
                if (r1 < n_rows) {
                    if (r1 < args.hc_lr) scratch[EVQ_OFF_LO + r1] = evq_silu(s1 * inv_hc);
                    else scratch[EVQ_OFF_INJ + (r1 - args.hc_lr)] = 2.0f * evq_sigmoid(s1 * inv_hc);
                }
            }
        }
    }
}

kernel void kernel_evon_qsa_qkv_idx_proj_q4_k(
        constant EvonQsaProjArgs &args [[buffer(0)]],
        device const uchar *w_q        [[buffer(1)]],
        device const uchar *w_k        [[buffer(2)]],
        device const uchar *w_v        [[buffer(3)]],
        device const uchar *w_idx_q    [[buffer(4)]],
        device const uchar *w_idx_k    [[buffer(5)]],
        device const float *x_mixed    [[buffer(6)]],
        device float *q_full_out       [[buffer(7)]],
        device float *k_out            [[buffer(8)]],
        device float *v_out            [[buffer(9)]],
        device float *idx_q_out        [[buffer(10)]],
        device float *idx_k_ring       [[buffer(11)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_global = tg_id * n_sg + sg;
    const uint k = args.n_embd;

    threadgroup float tg_x[2048];
    evq_load_tg(tg_x, x_mixed, k, tid, tpg);

    const uint b1 = args.q_full_dim;
    const uint b2 = b1 + args.kv_dim;
    const uint b3 = b2 + args.kv_dim;
    const uint b4 = b3 + args.idx_q_dim;
    const uint total = b4 + args.idx_k_dim;
    device float *k_ring_dst = idx_k_ring + ulong(args.ring_slot) * ulong(args.idx_k_dim);

    for (uint row0 = sg_global * 4u; row0 < total; row0 += total_sg * 4u) {
        float acc[4];
        if (row0 < b3) {
            device const uchar *wq = (row0 < b1) ? w_q : ((row0 < b2) ? w_k : w_v);
            const uint r0 = (row0 < b1) ? row0 : ((row0 < b2) ? (row0 - b1) : (row0 - b2));
            const uint n_lim = (row0 < b1) ? args.q_full_dim : args.kv_dim;
            device float *dst = (row0 < b1) ? q_full_out : ((row0 < b2) ? k_out : v_out);
            evq_q4_k_row_dot_tg<4u>(wq, tg_x, k, n_lim, r0, lane, acc);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u && r0 + r < n_lim) dst[r0 + r] = s;
            }
        } else {
            device const uchar *wb = (row0 < b4) ? w_idx_q : w_idx_k;
            const uint r0 = (row0 < b4) ? (row0 - b3) : (row0 - b4);
            const uint n_lim = (row0 < b4) ? args.idx_q_dim : args.idx_k_dim;
            device float *dst = (row0 < b4) ? idx_q_out : k_ring_dst;
            evq_bf16_row_dot<4u>(wb, tg_x, k, n_lim, r0, lane, acc);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u && r0 + r < n_lim) dst[r0 + r] = s;
            }
        }
    }
}

kernel void kernel_evon_qsa_out_proj_q4_k(
        constant EvonQsaOutArgs &args [[buffer(0)]],
        device const uchar *w_out     [[buffer(1)]],
        device const float *x_in      [[buffer(2)]],
        device float *blk_out         [[buffer(3)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_global = tg_id * n_sg + sg;
    threadgroup float tg_x[4096];
    evq_load_tg(tg_x, x_in, args.k, tid, tpg);
    for (uint row0 = sg_global * 4u; row0 < args.n; row0 += total_sg * 4u) {
        float acc[4];
        evq_q4_k_row_dot_tg<4u>(w_out, tg_x, args.k, args.n, row0, lane, acc);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u && row0 + r < args.n) blk_out[row0 + r] = s;
        }
    }
}

kernel void kernel_evon_ffn_router_shexp_q4_k(
        constant EvonRouterShexpArgs &args [[buffer(0)]],
        device const float *w_router       [[buffer(1)]],
        device const float *w_shexp_gate   [[buffer(2)]],
        device const uchar *wg_shexp       [[buffer(3)]],
        device const uchar *wu_shexp       [[buffer(4)]],
        device const float *x_mixed        [[buffer(5)]],
        device float *router_logits        [[buffer(6)]],
        device float *shexp_gate_out       [[buffer(7)]],
        device float *shexp_mid_out        [[buffer(8)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_g = tg_id * n_sg + sg;
    const uint k = args.n_embd;
    const uint k4 = k >> 2u;

    threadgroup float tg_x[2048];
    evq_load_tg(tg_x, x_mixed, k, tid, tpg);
    threadgroup const float4 *x4 = (threadgroup const float4 *)tg_x;

    const uint r_pairs = (args.n_expert + 1u) >> 1u;
    for (uint pid = sg_g; pid < r_pairs; pid += total_sg) {
        const uint r0 = pid << 1u;
        device const float4 *wr0 = (device const float4 *)(w_router + ulong(r0) * ulong(k));
        device const float4 *wr1 = (device const float4 *)(w_router + ulong(min(r0 + 1u, args.n_expert - 1u)) * ulong(k));
        float a0 = 0.0f, a1 = 0.0f;
        for (uint j = lane; j < k4; j += 32u) {
            const float4 xv = x4[j];
            a0 = fma(dot(wr0[j], xv), 1.0f, a0);
            a1 = fma(dot(wr1[j], xv), 1.0f, a1);
        }
        const float s0 = simd_sum(a0);
        const float s1 = simd_sum(a1);
        if (lane == 0u) {
            router_logits[r0] = s0;
            if (r0 + 1u < args.n_expert) router_logits[r0 + 1u] = s1;
        }
    }
    if (sg_g == 0u) {
        device const float4 *ws4 = (device const float4 *)w_shexp_gate;
        float acc = 0.0f;
        for (uint j = lane; j < k4; j += 32u) acc = fma(dot(ws4[j], x4[j]), 1.0f, acc);
        const float s = simd_sum(acc);
        if (lane == 0u) shexp_gate_out[0] = evq_sigmoid(s);
    }

    const uint s_pairs = (args.n_ff_shexp + 1u) >> 1u;
    for (uint pid = sg_g; pid < s_pairs; pid += total_sg) {
        const uint row0 = pid << 1u;
        float ag[2], au[2];
        evq_q4_k_row_dot_tg<2u>(wg_shexp, tg_x, k, args.n_ff_shexp, row0, lane, ag);
        evq_q4_k_row_dot_tg<2u>(wu_shexp, tg_x, k, args.n_ff_shexp, row0, lane, au);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const float g = simd_sum(ag[r]);
            const float u = simd_sum(au[r]);
            if (lane == 0u && row0 + r < args.n_ff_shexp) {
                shexp_mid_out[row0 + r] = evq_silu(g) * u;
            }
        }
    }
}

kernel void kernel_evon_ffn_shexp_down_q4_k(
        constant EvonRouterShexpArgs &args [[buffer(0)]],
        device const uchar *wd_shexp       [[buffer(1)]],
        device const float *shexp_mid      [[buffer(2)]],
        device const float *shexp_gate     [[buffer(3)]],
        device float *blk_out              [[buffer(4)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tpg   [[threads_per_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_g = tg_id * n_sg + sg;
    const float sg_val = shexp_gate[0];
    threadgroup float tg_x[512];
    evq_load_tg(tg_x, shexp_mid, args.n_ff_shexp, tid, tpg);
    for (uint row0 = sg_g * 4u; row0 < args.n_embd; row0 += total_sg * 4u) {
        float acc[4];
        evq_q4_k_row_dot_tg<4u>(wd_shexp, tg_x, args.n_ff_shexp, args.n_embd, row0, lane, acc);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u && row0 + r < args.n_embd) {
                blk_out[row0 + r] = s * sg_val;
            }
        }
    }
}

// ===========================================================================
// 5. Stage 2C-3C: 1-TG Zero-Spin-Wait SelectionVector & Shared-KV Grouped GQA
// ===========================================================================
struct EvonQsaSelBatchArgs {
    uint seq_pos0;
    uint kpool;
    uint n_top_pool;
    uint n_tok;
    uint score_stride;
    uint sel_stride;
    uint _pad0;
    uint _pad1;
};

struct EvonQsaAttnBatchArgs {
    uint max_ctx;
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint seq_pos0;
    uint kpool;
    uint n_top_pool;
    uint n_tok;
    uint n_splits;
    uint kv_mode;       // 0 = F16, 1 = HyperHadamard-256 + Q4_0
    float kq_scale;
    uint q_stride;
    uint sel_stride;
    uint part_o_stride;
    uint part_ml_stride;
    uint _pad0;
};

// 1-TG deterministic exact top-K SelectionVector builder (zero device atomics / spin-wait!).
// Grid: (n_tok, 1, 1) x (256, 1, 1)
kernel void kernel_evon_qsa_selvec_top512_1tg(
        constant EvonQsaSelBatchArgs &args [[buffer(0)]],
        device const float *scores_all     [[buffer(1)]],
        device int *out_sel_all            [[buffer(2)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint b = tg_id;
    if (b >= args.n_tok) return;
    const uint seq_pos = args.seq_pos0 + b;
    const uint n_kv = seq_pos + 1u;
    const uint n_pool = n_kv / args.kpool;
    const uint n_top = min(args.n_top_pool, n_pool);
    const uint tail_start = n_pool * args.kpool;
    const uint tail_len = n_kv - tail_start;
    const uint n_sel_raw = n_top * args.kpool + tail_len;
    const uint n_sel_padded = ((n_sel_raw + 31u) / 32u) * 32u;

    device int *out_sel = out_sel_all + ulong(b) * ulong(args.sel_stride);
    if (n_pool <= n_top) {
        for (uint i = tid; i < n_sel_padded; i += 256u) {
            out_sel[i] = (i < n_kv) ? int(i) : -1;
        }
        return;
    }

    device const float *scores = scores_all + ulong(b) * ulong(args.score_stride);
    const uint pool_slots = n_top * args.kpool;
    for (uint i = pool_slots + tid; i < n_sel_padded; i += 256u) {
        const uint t_pos = i - pool_slots;
        out_sel[i] = (t_pos < tail_len) ? int(tail_start + t_pos) : -1;
    }

    threadgroup uint tg_sg_a[8];
    threadgroup uint tg_sg_b[8];
    threadgroup atomic_uint tg_hist[16];
    threadgroup uint tg_pref;
    threadgroup uint tg_rem;
    threadgroup uint tg_emit_gt;
    threadgroup uint tg_emit_eq;
    threadgroup uint tg_base;

    // 1. Min/max pass (0 radix iterations when all scores are equal)
    uint l_min = 0xFFFFFFFFu;
    uint l_max = 0u;
    for (uint p = tid; p < n_pool; p += 256u) {
        const uint k = evq_score_key(scores[p]);
        l_min = min(l_min, k);
        l_max = max(l_max, k);
    }
    l_min = simd_min(l_min);
    l_max = simd_max(l_max);
    if (lane == 0u) {
        tg_sg_a[sg] = l_min;
        tg_sg_b[sg] = l_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint gmin = simd_min(lane < 8u ? tg_sg_a[lane] : 0xFFFFFFFFu);
        const uint gmax = simd_max(lane < 8u ? tg_sg_b[lane] : 0u);
        if (lane == 0u) {
            tg_sg_a[0] = gmin;
            tg_sg_b[0] = gmax;
            tg_pref = 0u;
            tg_rem = n_top;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g_min = tg_sg_a[0];
    const uint g_max = tg_sg_b[0];
    uint thresh = g_min;
    if (g_min != g_max) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            if (tid < 16u) atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint mask_hi = (shift == 28) ? 0u : (0xFFFFFFFFu << uint(shift + 4));
            const uint pref = tg_pref;
            uint local_h[16];
            #pragma unroll
            for (uint bi = 0u; bi < 16u; ++bi) local_h[bi] = 0u;
            for (uint p = tid; p < n_pool; p += 256u) {
                const uint k = evq_score_key(scores[p]);
                if ((k & mask_hi) == pref) {
                    local_h[(k >> uint(shift)) & 0xFu] += 1u;
                }
            }
            #pragma unroll
            for (uint bi = 0u; bi < 16u; ++bi) {
                if (local_h[bi] != 0u) {
                    atomic_fetch_add_explicit(&tg_hist[bi], local_h[bi], memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint rem = tg_rem;
                uint next_pref = pref;
                bool picked = false;
                for (int bi = 15; bi >= 0; --bi) {
                    const uint c = atomic_load_explicit(&tg_hist[bi], memory_order_relaxed);
                    if (!picked) {
                        if (rem <= c) {
                            next_pref = pref | (uint(bi) << uint(shift));
                            tg_rem = rem;
                            picked = true;
                        } else {
                            rem -= c;
                        }
                    }
                }
                tg_pref = next_pref;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        thresh = tg_pref;
    }

    // 2. Count exact `key > thresh` so `key == thresh` starts immediately after `total_gt`
    uint cnt_gt = 0u;
    for (uint p = tid; p < n_pool; p += 256u) {
        if (evq_score_key(scores[p]) > thresh) cnt_gt += 1u;
    }
    cnt_gt = simd_sum(cnt_gt);
    if (lane == 0u) tg_sg_a[sg] = cnt_gt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint tot = simd_sum(lane < 8u ? tg_sg_a[lane] : 0u);
        if (lane == 0u) {
            tg_emit_gt = 0u;
            tg_emit_eq = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Emit `key > thresh` in exact ascending order
    for (uint chunk = 0u; chunk < n_pool; chunk += 256u) {
        const uint p = chunk + tid;
        const uint m_gt = (p < n_pool && evq_score_key(scores[p]) > thresh) ? 1u : 0u;
        const uint sg_ex = simd_prefix_exclusive_sum(m_gt);
        const uint sg_sum = simd_sum(m_gt);
        if (lane == 0u) tg_sg_a[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) tg_base = tg_emit_gt;
        if (sg == 0u) {
            const uint v = (lane < 8u) ? tg_sg_a[lane] : 0u;
            const uint ex = simd_prefix_exclusive_sum(v);
            const uint tot = simd_sum(v);
            if (lane < 8u) tg_sg_a[lane] = ex;
            if (lane == 0u) tg_emit_gt += tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_gt != 0u) {
            const uint slot = tg_base + tg_sg_a[sg] + sg_ex;
            if (slot < n_top) {
                const uint base_tok = p * args.kpool;
                for (uint j = 0u; j < args.kpool; ++j) {
                    out_sel[slot * args.kpool + j] = int(base_tok + j);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Emit `key == thresh` in exact ascending order up to `n_top`
    for (uint chunk = 0u; chunk < n_pool; chunk += 256u) {
        if (tg_emit_eq >= n_top) break;
        const uint p = chunk + tid;
        const uint m_eq = (p < n_pool && evq_score_key(scores[p]) == thresh) ? 1u : 0u;
        const uint sg_ex = simd_prefix_exclusive_sum(m_eq);
        const uint sg_sum = simd_sum(m_eq);
        if (lane == 0u) tg_sg_b[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) tg_base = tg_emit_eq;
        if (sg == 0u) {
            const uint v = (lane < 8u) ? tg_sg_b[lane] : 0u;
            const uint ex = simd_prefix_exclusive_sum(v);
            const uint tot = simd_sum(v);
            if (lane < 8u) tg_sg_b[lane] = ex;
            if (lane == 0u) tg_emit_eq += tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_eq != 0u) {
            const uint slot = tg_base + tg_sg_b[sg] + sg_ex;
            if (slot < n_top) {
                const uint base_tok = p * args.kpool;
                for (uint j = 0u; j < args.kpool; ++j) {
                    out_sel[slot * args.kpool + j] = int(base_tok + j);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stage 2C-4X: 16-bin thread-local radix + leading-nibble skip + fused single-pass gt/eq emit!
// Zero 256-bin atomic contention; strictly bit-exact index order matching selvec_top512_1tg.
kernel void kernel_evon_qsa_selvec_top512_1tg_fast(
        constant EvonQsaSelBatchArgs &args [[buffer(0)]],
        device const float *scores_all     [[buffer(1)]],
        device int *out_sel_all            [[buffer(2)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint b = tg_id;
    if (b >= args.n_tok) return;
    const uint seq_pos = args.seq_pos0 + b;
    const uint n_kv = seq_pos + 1u;
    const uint n_pool = n_kv / args.kpool;
    const uint n_top = min(args.n_top_pool, n_pool);
    const uint tail_start = n_pool * args.kpool;
    const uint tail_len = n_kv - tail_start;
    const uint n_sel_raw = n_top * args.kpool + tail_len;
    const uint n_sel_padded = ((n_sel_raw + 31u) / 32u) * 32u;

    device int *out_sel = out_sel_all + ulong(b) * ulong(args.sel_stride);
    if (n_pool <= n_top) {
        for (uint i = tid; i < n_sel_padded; i += 256u) {
            out_sel[i] = (i < n_kv) ? int(i) : -1;
        }
        return;
    }

    device const float *scores = scores_all + ulong(b) * ulong(args.score_stride);
    const uint pool_slots = n_top * args.kpool;
    for (uint i = pool_slots + tid; i < n_sel_padded; i += 256u) {
        const uint t_pos = i - pool_slots;
        out_sel[i] = (t_pos < tail_len) ? int(tail_start + t_pos) : -1;
    }

    threadgroup uint tg_sg_a[8];
    threadgroup uint tg_sg_b[8];
    threadgroup atomic_uint tg_hist[16];
    threadgroup uint tg_pref;
    threadgroup uint tg_rem;
    threadgroup uint tg_emit_gt;
    threadgroup uint tg_emit_eq;
    threadgroup uint tg_base_gt;
    threadgroup uint tg_base_eq;

    uint l_min = 0xFFFFFFFFu;
    uint l_max = 0u;
    for (uint p = tid; p < n_pool; p += 256u) {
        const uint k = evq_score_key(scores[p]);
        l_min = min(l_min, k);
        l_max = max(l_max, k);
    }
    l_min = simd_min(l_min);
    l_max = simd_max(l_max);
    if (lane == 0u) {
        tg_sg_a[sg] = l_min;
        tg_sg_b[sg] = l_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint gmin = simd_min(lane < 8u ? tg_sg_a[lane] : 0xFFFFFFFFu);
        const uint gmax = simd_max(lane < 8u ? tg_sg_b[lane] : 0u);
        if (lane == 0u) {
            tg_sg_a[0] = gmin;
            tg_sg_b[0] = gmax;
            tg_pref = 0u;
            tg_rem = n_top;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g_min = tg_sg_a[0];
    const uint g_max = tg_sg_b[0];
    uint thresh = g_min;
    if (g_min != g_max) {
        bool started = false;
        for (int shift = 28; shift >= 0; shift -= 4) {
            const uint nib_mask = 0xFu << uint(shift);
            if (!started && ((g_min & nib_mask) == (g_max & nib_mask))) {
                if (tid == 0u) tg_pref |= (g_min & nib_mask);
                continue;
            }
            started = true;
            if (tid < 16u) atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint mask_hi = (shift == 28) ? 0u : (0xFFFFFFFFu << uint(shift + 4));
            const uint pref = tg_pref;
            uint local_h[16];
            #pragma unroll
            for (uint bi = 0u; bi < 16u; ++bi) local_h[bi] = 0u;
            for (uint p = tid; p < n_pool; p += 256u) {
                const uint k = evq_score_key(scores[p]);
                if ((k & mask_hi) == pref) {
                    local_h[(k >> uint(shift)) & 0xFu] += 1u;
                }
            }
            #pragma unroll
            for (uint bi = 0u; bi < 16u; ++bi) {
                if (local_h[bi] != 0u) {
                    atomic_fetch_add_explicit(&tg_hist[bi], local_h[bi], memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint rem = tg_rem;
                uint next_pref = pref;
                for (int bi = 15; bi >= 0; --bi) {
                    const uint c = atomic_load_explicit(&tg_hist[bi], memory_order_relaxed);
                    if (rem <= c) {
                        next_pref = pref | (uint(bi) << uint(shift));
                        tg_rem = rem;
                        break;
                    }
                    rem -= c;
                }
                tg_pref = next_pref;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        thresh = tg_pref;
    }

    uint cnt_gt = 0u;
    for (uint p = tid; p < n_pool; p += 256u) {
        if (evq_score_key(scores[p]) > thresh) cnt_gt += 1u;
    }
    cnt_gt = simd_sum(cnt_gt);
    if (lane == 0u) tg_sg_a[sg] = cnt_gt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint tot = simd_sum(lane < 8u ? tg_sg_a[lane] : 0u);
        if (lane == 0u) {
            tg_emit_gt = 0u;
            tg_emit_eq = tot;
            tg_sg_b[0] = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_gt = tg_sg_b[0];

    for (uint chunk = 0u; chunk < n_pool; chunk += 256u) {
        if (tg_emit_gt >= total_gt && tg_emit_eq >= n_top) break;
        const uint p = chunk + tid;
        uint m_gt = 0u;
        uint m_eq = 0u;
        if (p < n_pool) {
            const uint k = evq_score_key(scores[p]);
            if (k > thresh) m_gt = 1u;
            else if (k == thresh && tg_emit_eq < n_top) m_eq = 1u;
        }
        const uint ex_gt = simd_prefix_exclusive_sum(m_gt);
        const uint sm_gt = simd_sum(m_gt);
        const uint ex_eq = simd_prefix_exclusive_sum(m_eq);
        const uint sm_eq = simd_sum(m_eq);
        if (lane == 0u) {
            tg_sg_a[sg] = sm_gt;
            tg_sg_b[sg] = sm_eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            tg_base_gt = tg_emit_gt;
            tg_base_eq = tg_emit_eq;
        }
        if (sg == 0u) {
            const uint vg = (lane < 8u) ? tg_sg_a[lane] : 0u;
            const uint eg = simd_prefix_exclusive_sum(vg);
            const uint tg_tot = simd_sum(vg);
            if (lane < 8u) tg_sg_a[lane] = eg;
            if (lane == 0u) tg_emit_gt += tg_tot;
        } else if (sg == 1u) {
            const uint ve = (lane < 8u) ? tg_sg_b[lane] : 0u;
            const uint ee = simd_prefix_exclusive_sum(ve);
            const uint te_tot = simd_sum(ve);
            if (lane < 8u) tg_sg_b[lane] = ee;
            if (lane == 0u) tg_emit_eq += te_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_gt != 0u) {
            const uint slot = tg_base_gt + tg_sg_a[sg] + ex_gt;
            if (slot < n_top) {
                const uint base_tok = p * args.kpool;
                for (uint j = 0u; j < args.kpool; ++j) {
                    out_sel[slot * args.kpool + j] = int(base_tok + j);
                }
            }
        } else if (m_eq != 0u) {
            const uint slot = tg_base_eq + tg_sg_b[sg] + ex_eq;
            if (slot < n_top) {
                const uint base_tok = p * args.kpool;
                for (uint j = 0u; j < args.kpool; ++j) {
                    out_sel[slot * args.kpool + j] = int(base_tok + j);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Shared-KV Grouped GQA Flash-Decoding (loads K & V ONCE per 8 query heads!).
// Grid: (n_head_kv * n_splits, n_tok, 1) x (256, 1, 1)
kernel void kernel_evon_qsa_gqa_grouped(
        constant EvonQsaAttnBatchArgs &args [[buffer(0)]],
        device const float *q_all           [[buffer(1)]],
        device const float *gate_all        [[buffer(2)]],
        device const uchar *kv_k_cache      [[buffer(3)]],
        device const uchar *kv_v_cache      [[buffer(4)]],
        device const int   *sel_all         [[buffer(5)]],
        device float *out_or_part_o         [[buffer(6)]],
        device float *part_ml_all           [[buffer(7)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint tid = tid2.x;
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint hd = args.head_dim;
    const uint n_splits = args.n_splits;
    const uint kh = tg_id.x / n_splits;
    const uint sp = tg_id.x % n_splits;
    const uint gqa = args.n_head / args.n_head_kv; // 8 for Qwen4
    const ulong kv_elem_bytes = (args.kv_mode == 1u) ? 144ul : ulong(hd) * 2ul;

    const uint n_kv = args.seq_pos0 + b + 1u;
    const uint n_pool = n_kv / args.kpool;
    const bool dense_sel = (n_pool <= args.n_top_pool);
    const uint tail_len = n_kv - n_pool * args.kpool;
    const uint n_sel_raw = min(args.n_top_pool, n_pool) * args.kpool + tail_len;
    const uint n_sel_padded = ((n_sel_raw + 31u) / 32u) * 32u;

    device const float *q_b = q_all + ulong(b) * ulong(args.q_stride);
    device const float *gate_b = gate_all + ulong(b) * ulong(args.q_stride);
    device const int *sel_b = sel_all + ulong(b) * ulong(args.sel_stride);

    threadgroup float tg_q[8u * 256u];
    threadgroup float tg_scores[8u * 8u];
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_resc[8];
    threadgroup float4 tg_had[64];

    const uint h0 = kh * gqa;
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        if (g < gqa) {
            tg_q[g * 256u + tid] = q_b[(h0 + g) * hd + tid];
        }
    }
    float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (tid < 8u) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_resc[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *k_head = kv_k_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;
    device const uchar *v_head = kv_v_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;

    for (uint s_base = sp * 8u; s_base < n_sel_padded; s_base += n_splits * 8u) {
        const uint s_idx = s_base + sg;
        const int c = (s_idx < n_sel_padded) ? (dense_sel ? ((s_idx < n_kv) ? int(s_idx) : -1) : sel_b[s_idx]) : -1;

        if (c >= 0) {
            device const uchar *kc = k_head + ulong(c) * kv_elem_bytes;
            if (args.kv_mode == 1u) {
                const uint qb = lane >> 2u;
                const uint sub = lane & 3u;
                device const uchar *blk = kc + qb * 18u;
                const float d = evq_half_load(blk);
                const uchar4 q4 = uchar4(*(device const packed_uchar4 *)(blk + 2u + (sub << 2u)));
                const float4 v_lo = (float4(q4 & uchar(0x0Fu)) - 8.0f) * d;
                const float4 v_hi = (float4(q4 >> 4u) - 8.0f) * d;
                const uint q_off_lo = (qb << 5u) + (sub << 2u);
                const uint q_off_hi = q_off_lo + 16u;
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    if (g < gqa) {
                        const float4 q_lo = *(threadgroup const float4 *)(tg_q + g * 256u + q_off_lo);
                        const float4 q_hi = *(threadgroup const float4 *)(tg_q + g * 256u + q_off_hi);
                        const float acc = dot(q_lo, v_lo) + dot(q_hi, v_hi);
                        const float dv = simd_sum(acc) * args.kq_scale;
                        if (lane == 0u) tg_scores[g * 8u + sg] = dv;
                    }
                }
            } else {
                device const half4 *kh4 = (device const half4 *)kc;
                const float4 k0 = float4(kh4[lane << 1u]);
                const float4 k1 = float4(kh4[(lane << 1u) + 1u]);
                const uint q_off = lane << 3u;
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    if (g < gqa) {
                        const float4 q0 = *(threadgroup const float4 *)(tg_q + g * 256u + q_off);
                        const float4 q1 = *(threadgroup const float4 *)(tg_q + g * 256u + q_off + 4u);
                        const float dv = simd_sum(dot(q0, k0) + dot(q1, k1)) * args.kq_scale;
                        if (lane == 0u) tg_scores[g * 8u + sg] = dv;
                    }
                }
            }
        } else {
            if (lane == 0u) {
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) tg_scores[g * 8u + sg] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel online softmax: simdgroup `sg` handles query head `g = sg`
        if (sg < gqa) {
            const float sc = (lane < 8u) ? tg_scores[sg * 8u + lane] : -INFINITY;
            const float local_max = simd_max(sc);
            if (local_max > -INFINITY) {
                const float old_m = tg_m[sg];
                const float new_m = max(old_m, local_max);
                const float resc = (old_m > -INFINITY) ? exp(old_m - new_m) : 0.0f;
                const float p = (lane < 8u && sc > -INFINITY) ? exp(sc - new_m) : 0.0f;
                const float p_sum = simd_sum(p);
                if (lane < 8u) tg_scores[sg * 8u + lane] = p;
                if (lane == 0u) {
                    tg_resc[sg] = resc;
                    tg_m[sg] = new_m;
                    tg_l[sg] = tg_l[sg] * resc + p_sum;
                }
            } else {
                if (lane < 8u) tg_scores[sg * 8u + lane] = 0.0f;
                if (lane == 0u) tg_resc[sg] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            o_acc[g] *= tg_resc[g];
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float p_max = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                p_max = max(p_max, tg_scores[g * 8u + i]);
            }
            if (p_max == 0.0f) continue;
            const int cv = dense_sel ? int(s_base + i) : sel_b[s_base + i];
            device const uchar *vc = v_head + ulong(cv) * kv_elem_bytes;
            float vv;
            if (args.kv_mode == 1u) {
                device const uchar *blk = vc + sg * 18u;
                const float d = simd_broadcast((lane == 0u) ? evq_half_load(blk) : 0.0f, 0u);
                const uchar byte = blk[2u + (lane & 15u)];
                const int q = (lane < 16u) ? int(byte & 0x0Fu) : int(byte >> 4u);
                vv = float(q - 8) * d;
            } else {
                vv = float(((device const half *)vc)[tid]);
            }
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                o_acc[g] = fma(tg_scores[g * 8u + i], vv, o_acc[g]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n_splits == 1u) {
        threadgroup float *tg_o = tg_q; // reuse tg_q[0..256] after KV loop
        for (uint g = 0u; g < gqa; ++g) {
            const uint h = h0 + g;
            const float l_v = tg_l[g];
            const float inv_l = (l_v > 0.0f) ? (1.0f / l_v) : 0.0f;
            tg_o[tid] = o_acc[g] * inv_l;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (args.kv_mode == 1u) {
                evq_hadamard_256_tg<true>(tg_o, tg_had, tid);
            }
            out_or_part_o[ulong(b) * ulong(args.q_stride) + ulong(h) * ulong(hd) + tid] =
                tg_o[tid] * evq_sigmoid(gate_b[ulong(h) * ulong(hd) + tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device float *po_b = out_or_part_o + ulong(b) * ulong(args.part_o_stride);
        device float *ml_b = part_ml_all + ulong(b) * ulong(args.part_ml_stride);
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            if (g < gqa) {
                const uint h = h0 + g;
                const uint p_idx = h * n_splits + sp;
                po_b[ulong(p_idx) * ulong(hd) + tid] = o_acc[g];
                if (tid == 0u) {
                    ml_b[ulong(p_idx) * 2u + 0u] = tg_m[g];
                    ml_b[ulong(p_idx) * 2u + 1u] = tg_l[g];
                }
            }
        }
    }
}

// Batched split-KV reduction + optional inverse Hadamard-256 + sigmoid gate.
// Grid: (n_head, n_tok, 1) x (256, 1, 1)
kernel void kernel_evon_qsa_gqa_reduce_batch(
        constant EvonQsaAttnBatchArgs &args [[buffer(0)]],
        device const float *part_o_all      [[buffer(1)]],
        device const float *part_ml_all     [[buffer(2)]],
        device const float *gate_all        [[buffer(3)]],
        device float *out_gated_all         [[buffer(4)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]]) {
    const uint h = tg_id.x;
    const uint b = tg_id.y;
    const uint tid = tid2.x;
    if (h >= args.n_head || b >= args.n_tok) return;
    const uint hd = args.head_dim;
    const uint n_splits = args.n_splits;
    device const float *part_o = part_o_all + ulong(b) * ulong(args.part_o_stride);
    device const float *part_ml = part_ml_all + ulong(b) * ulong(args.part_ml_stride);
    device const float *gate_b = gate_all + ulong(b) * ulong(args.q_stride);
    device float *out_b = out_gated_all + ulong(b) * ulong(args.q_stride);

    threadgroup float tg_o[256];
    threadgroup float4 tg_had[64];

    float max_m = -INFINITY;
    for (uint sp = 0u; sp < n_splits; ++sp) {
        const float m = part_ml[(h * n_splits + sp) * 2u];
        max_m = max(max_m, m);
    }
    float l_tot = 0.0f;
    float o_acc = 0.0f;
    if (max_m > -INFINITY) {
        for (uint sp = 0u; sp < n_splits; ++sp) {
            const uint p_idx = h * n_splits + sp;
            const float m = part_ml[p_idx * 2u];
            const float l = part_ml[p_idx * 2u + 1u];
            if (l > 0.0f && m > -INFINITY) {
                const float w = exp(m - max_m);
                l_tot += l * w;
                o_acc = fma(part_o[p_idx * hd + tid], w, o_acc);
            }
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    tg_o[tid] = o_acc * inv_l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (args.kv_mode == 1u) {
        evq_hadamard_256_tg<true>(tg_o, tg_had, tid);
    }
    out_b[ulong(h) * ulong(hd) + tid] = tg_o[tid] * evq_sigmoid(gate_b[ulong(h) * ulong(hd) + tid]);
}

// ===========================================================================
// Stage 2C-3F: 2D Parallel QSA Prep + Ring Update + Indexer Pool Scoring
// Eliminates O(n_tok) serial kernel launches & barriers in B=32 prefill.
// ===========================================================================
struct EvonQsaPrepBatchArgs {
    uint seq_pos0;
    uint n_tok;
    uint max_ctx;
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint n_idx_head;
    uint idx_dim;
    uint kpool;
    uint n_rot;
    uint kv_mode;      // 0 = F16, 1 = HyperHadamard-256 + Q4_0
    float rope_freq_base;
    float rms_eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    int4 sections;
};

// Grid: (n_head + 2*n_head_kv + n_idx_head + 1 = 25, n_tok, 1) x (256, 1, 1)
// Reads `idx_k_ring` READ-ONLY; causal pool sums fetch in-batch tokens from
// `idx_k_raw_all` and pre-batch tokens from `idx_k_ring` -> ZERO cross-token races!
kernel void kernel_evon_qsa_prep_batch(
        constant EvonQsaPrepBatchArgs &args [[buffer(0)]],
        device const float *q_full_all      [[buffer(1)]],
        device const float *k_all           [[buffer(2)]],
        device const float *v_all           [[buffer(3)]],
        device const float *idx_q_raw_all   [[buffer(4)]],
        device const float *idx_k_raw_all   [[buffer(5)]],
        device const float *idx_k_ring      [[buffer(6)]],
        device const float *q_norm_w        [[buffer(7)]],
        device const float *k_norm_w        [[buffer(8)]],
        device const float *iq_norm_w       [[buffer(9)]],
        device const float *ik_norm_w       [[buffer(10)]],
        device float *q_all                 [[buffer(11)]],
        device float *gate_all              [[buffer(12)]],
        device float *idx_q_all             [[buffer(13)]],
        device uchar *kv_k_cache            [[buffer(14)]],
        device uchar *kv_v_cache            [[buffer(15)]],
        device half  *idx_k_pooled          [[buffer(16)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint ht = tg_id.x;
    const uint tid = tid2.x;
    const uint p_b = args.seq_pos0 + b;
    const int4 pos = int4(int(p_b));

    const uint hd = args.head_dim;
    const uint n_h = args.n_head;
    const uint n_kv = args.n_head_kv;
    const uint n_ih = args.n_idx_head;
    const uint id = args.idx_dim;
    const ulong kv_elem_bytes = (args.kv_mode == 1u) ? 144ul : ulong(hd) * 2ul;

    device const float *q_full_in = q_full_all + ulong(b) * ulong(n_h * hd * 2u);
    device const float *k_in      = k_all + ulong(b) * ulong(n_kv * hd);
    device const float *v_in      = v_all + ulong(b) * ulong(n_kv * hd);
    device const float *idx_q_in  = idx_q_raw_all + ulong(b) * ulong(n_ih * id);
    device float *q_out           = q_all + ulong(b) * ulong(n_h * hd);
    device float *gate_out        = gate_all + ulong(b) * ulong(n_h * hd);
    device float *idx_q_out       = idx_q_all + ulong(b) * ulong(n_ih * id);

    threadgroup float tg_vec[256];
    threadgroup float4 tg_had[64];
    threadgroup float tg_red[8];
    threadgroup float tg_inv;

    if (ht < n_h) {
        const uint h = ht;
        const float qv = q_full_in[h * hd * 2u + tid];
        gate_out[h * hd + tid] = q_full_in[h * hd * 2u + hd + tid];
        float sq = simd_sum(qv * qv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(hd) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_vec[tid] = (qv * tg_inv) * q_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        evq_imrope_tg(tg_vec, tid, args.n_rot, pos, args.sections, args.rope_freq_base);
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<false>(tg_vec, tg_had, tid);
        }
        q_out[h * hd + tid] = tg_vec[tid];
    } else if (ht < n_h + n_kv) {
        const uint kh = ht - n_h;
        const float kv = k_in[kh * hd + tid];
        float sq = simd_sum(kv * kv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(hd) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_vec[tid] = (kv * tg_inv) * k_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        evq_imrope_tg(tg_vec, tid, args.n_rot, pos, args.sections, args.rope_freq_base);
        device uchar *dst = kv_k_cache + (ulong(kh) * ulong(args.max_ctx) + ulong(p_b)) * kv_elem_bytes;
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<false>(tg_vec, tg_had, tid);
            evq_q4_0_pack_256(tg_vec, dst, tid);
        } else {
            ((device half *)dst)[tid] = half(tg_vec[tid]);
        }
    } else if (ht < n_h + 2u * n_kv) {
        const uint kh = ht - (n_h + n_kv);
        tg_vec[tid] = v_in[kh * hd + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device uchar *dst = kv_v_cache + (ulong(kh) * ulong(args.max_ctx) + ulong(p_b)) * kv_elem_bytes;
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<false>(tg_vec, tg_had, tid);
            evq_q4_0_pack_256(tg_vec, dst, tid);
        } else {
            ((device half *)dst)[tid] = half(tg_vec[tid]);
        }
    } else if (ht < n_h + 2u * n_kv + n_ih) {
        const uint ih = ht - (n_h + 2u * n_kv);
        const float qv = (tid < id) ? idx_q_in[ih * id + tid] : 0.0f;
        float sq = simd_sum(qv * qv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(id) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < id) tg_vec[tid] = (qv * tg_inv) * iq_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        evq_imrope_tg(tg_vec, tid, args.n_rot, pos, args.sections, args.rope_freq_base);
        if (tid < id) idx_q_out[ih * id + tid] = tg_vec[tid];
    } else {
        if (((p_b + 1u) % args.kpool) != 0u) return;
        float mv = 0.0f;
        if (tid < id) {
            const float inv_k = 1.0f / float(args.kpool);
            const uint first_u = p_b - (args.kpool - 1u);
            for (uint s = 0u; s < args.kpool; ++s) {
                const uint tok_pos = first_u + s;
                const float kv = (tok_pos >= args.seq_pos0)
                    ? idx_k_raw_all[ulong(tok_pos - args.seq_pos0) * ulong(id) + tid]
                    : idx_k_ring[ulong(tok_pos % args.kpool) * ulong(id) + tid];
                mv = fma(kv, inv_k, mv);
            }
        }
        float sq = simd_sum(mv * mv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(id) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < id) tg_vec[tid] = (mv * tg_inv) * ik_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int off = int(args.kpool - 1u);
        const int4 first_pos = int4(pos.x - off, pos.y - off, pos.z - off, pos.w - off);
        evq_imrope_tg(tg_vec, tid, args.n_rot, first_pos, args.sections, args.rope_freq_base);
        if (tid < id) {
            const uint pool_id = p_b / args.kpool;
            idx_k_pooled[ulong(pool_id) * ulong(id) + ulong(tid)] = half(tg_vec[tid]);
        }
    }
}

// Updates `idx_k_ring` with the last `min(n_tok, kpool)` raw indexer keys AFTER `prep_batch`.
// Grid: (1, 1, 1) x (128, 1, 1)
kernel void kernel_evon_qsa_ring_update_batch(
        constant EvonQsaPrepBatchArgs &args [[buffer(0)]],
        device const float *idx_k_raw_all   [[buffer(1)]],
        device float *idx_k_ring            [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint id = args.idx_dim;
    if (tid >= id) return;
    const uint m = min(args.n_tok, args.kpool);
    const uint b0 = args.n_tok - m;
    for (uint j = 0u; j < m; ++j) {
        const uint b = b0 + j;
        const uint slot = (args.seq_pos0 + b) % args.kpool;
        idx_k_ring[ulong(slot) * ulong(id) + tid] = idx_k_raw_all[ulong(b) * ulong(id) + tid];
    }
}

struct EvonQsaIdxScoreBatchArgs {
    uint seq_pos0;
    uint n_tok;
    uint kpool;
    uint n_top_pool;
    uint n_idx_head;
    uint idx_dim;
    uint score_stride;
    float scale;
};

// Grid: (clamp(max_n_pool / 8, 1, 64), n_tok, 1) x (256, 1, 1)
kernel void kernel_evon_qsa_idx_score_batch(
        constant EvonQsaIdxScoreBatchArgs &args [[buffer(0)]],
        device const float *idx_q_all           [[buffer(1)]],
        device const half  *idx_k_pooled        [[buffer(2)]],
        device float *pool_scores_all           [[buffer(3)]],
        uint2 tg_id  [[threadgroup_position_in_grid]],
        uint2 n_tgs2 [[threadgroups_per_grid]],
        uint2 tid2   [[thread_position_in_threadgroup]],
        uint2 tpg2   [[threads_per_threadgroup]],
        uint sg      [[simdgroup_index_in_threadgroup]],
        uint lane    [[thread_index_in_simdgroup]]) {
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint n_kv = args.seq_pos0 + b + 1u;
    const uint n_pool = n_kv / args.kpool;
    if (n_pool <= args.n_top_pool) return;

    const uint tpg = tpg2.x;
    const uint tid = tid2.x;
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs2.x * n_sg;
    const uint sg_global = tg_id.x * n_sg + sg;
    const uint id = args.idx_dim;
    const uint id4 = id >> 2u;

    device const float *idx_q = idx_q_all + ulong(b) * ulong(args.n_idx_head * id);
    device float *pool_scores = pool_scores_all + ulong(b) * ulong(args.score_stride);

    threadgroup float tg_q[512];
    evq_load_tg(tg_q, idx_q, args.n_idx_head * id, tid, tpg);

    for (uint p = sg_global; p < n_pool; p += total_sg) {
        device const half4 *kp4 = (device const half4 *)(idx_k_pooled + ulong(p) * ulong(id));
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint j = lane; j < id4; j += 32u) {
            const float4 kv = float4(kp4[j]);
            d0 = fma(dot(((threadgroup const float4 *)tg_q)[j], kv), 1.0f, d0);
            d1 = fma(dot(((threadgroup const float4 *)(tg_q + id))[j], kv), 1.0f, d1);
            d2 = fma(dot(((threadgroup const float4 *)(tg_q + 2u * id))[j], kv), 1.0f, d2);
            d3 = fma(dot(((threadgroup const float4 *)(tg_q + 3u * id))[j], kv), 1.0f, d3);
        }
        const float s0 = max(simd_sum(d0), 0.0f);
        const float s1 = max(simd_sum(d1), 0.0f);
        const float s2 = max(simd_sum(d2), 0.0f);
        const float s3 = max(simd_sum(d3), 0.0f);
        if (lane == 0u) {
            pool_scores[p] = (s0 + s1 + s2 + s3) * args.scale;
        }
    }
}

// ===========================================================================
// Stage 2C-4D: True Page-Table Paged-KV QSA Kernels (PAGE_TOKENS = 64)
// Physical head stride is passed in `args.max_ctx` = `total_pages * 64`.
// Logical `sel_idxs` and `dense_sel` remain untouched, so selvec & reduce
// kernels need zero changes.
// ===========================================================================
inline uint evq_paged_pos(device const uint *page_table, uint logical_pos) {
    return (page_table[logical_pos >> 6u] << 6u) | (logical_pos & 63u);
}

inline uint evq_paged_pool(device const uint *page_table, uint logical_pool, uint kpool) {
    const uint tok0 = logical_pool * kpool;
    const uint phys_tok0 = (page_table[tok0 >> 6u] << 6u) | (tok0 & 63u);
    return phys_tok0 / kpool;
}

kernel void kernel_evon_qsa_prep_paged(
        constant EvonQsaPrepArgs &args [[buffer(0)]],
        device const float *q_full_in  [[buffer(1)]],
        device const float *k_in       [[buffer(2)]],
        device const float *v_in       [[buffer(3)]],
        device const float *idx_q_in   [[buffer(4)]],
        device const float *idx_k_ring [[buffer(5)]],
        device const float *q_norm_w   [[buffer(6)]],
        device const float *k_norm_w   [[buffer(7)]],
        device const float *iq_norm_w  [[buffer(8)]],
        device const float *ik_norm_w  [[buffer(9)]],
        device float *q_out            [[buffer(10)]],
        device float *gate_out         [[buffer(11)]],
        device float *idx_q_out        [[buffer(12)]],
        device uchar *kv_k_cache       [[buffer(13)]],
        device uchar *kv_v_cache       [[buffer(14)]],
        device half  *idx_k_pooled     [[buffer(15)]],
        device const uint *page_table  [[buffer(16)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint hd = args.head_dim;
    const uint n_h = args.n_head;
    const uint n_kv = args.n_head_kv;
    const uint n_ih = args.n_idx_head;
    const uint id = args.idx_dim;
    const ulong kv_elem_bytes = (args.kv_mode == 1u) ? 144ul : ulong(hd) * 2ul;

    threadgroup float tg_vec[256];
    threadgroup float4 tg_had[64];
    threadgroup float tg_red[8];
    threadgroup float tg_inv;

    if (tg_id < n_h) {
        const uint h = tg_id;
        const float qv = q_full_in[h * hd * 2u + tid];
        gate_out[h * hd + tid] = q_full_in[h * hd * 2u + hd + tid];
        float sq = simd_sum(qv * qv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(hd) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_vec[tid] = (qv * tg_inv) * q_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        evq_imrope_tg(tg_vec, tid, args.n_rot, args.pos, args.sections, args.rope_freq_base);
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<false>(tg_vec, tg_had, tid);
        }
        q_out[h * hd + tid] = tg_vec[tid];
    } else if (tg_id < n_h + n_kv) {
        const uint kh = tg_id - n_h;
        const float kv = k_in[kh * hd + tid];
        float sq = simd_sum(kv * kv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(hd) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_vec[tid] = (kv * tg_inv) * k_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        evq_imrope_tg(tg_vec, tid, args.n_rot, args.pos, args.sections, args.rope_freq_base);
        const uint phys_pos = evq_paged_pos(page_table, args.seq_pos);
        device uchar *dst = kv_k_cache + (ulong(kh) * ulong(args.max_ctx) + ulong(phys_pos)) * kv_elem_bytes;
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<false>(tg_vec, tg_had, tid);
            evq_q4_0_pack_256(tg_vec, dst, tid);
        } else {
            ((device half *)dst)[tid] = half(tg_vec[tid]);
        }
    } else if (tg_id < n_h + 2u * n_kv) {
        const uint kh = tg_id - (n_h + n_kv);
        tg_vec[tid] = v_in[kh * hd + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint phys_pos = evq_paged_pos(page_table, args.seq_pos);
        device uchar *dst = kv_v_cache + (ulong(kh) * ulong(args.max_ctx) + ulong(phys_pos)) * kv_elem_bytes;
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<false>(tg_vec, tg_had, tid);
            evq_q4_0_pack_256(tg_vec, dst, tid);
        } else {
            ((device half *)dst)[tid] = half(tg_vec[tid]);
        }
    } else if (tg_id < n_h + 2u * n_kv + n_ih) {
        const uint ih = tg_id - (n_h + 2u * n_kv);
        const float qv = (tid < id) ? idx_q_in[ih * id + tid] : 0.0f;
        float sq = simd_sum(qv * qv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(id) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < id) tg_vec[tid] = (qv * tg_inv) * iq_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        evq_imrope_tg(tg_vec, tid, args.n_rot, args.pos, args.sections, args.rope_freq_base);
        if (tid < id) idx_q_out[ih * id + tid] = tg_vec[tid];
    } else {
        if (((args.seq_pos + 1u) % args.kpool) != 0u) return;
        float mv = 0.0f;
        if (tid < id) {
            const float inv_k = 1.0f / float(args.kpool);
            for (uint s = 0u; s < args.kpool; ++s) {
                mv = fma(idx_k_ring[s * id + tid], inv_k, mv);
            }
        }
        float sq = simd_sum(mv * mv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(id) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < id) tg_vec[tid] = (mv * tg_inv) * ik_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int off = int(args.kpool - 1u);
        const int4 first_pos = int4(args.pos.x - off, args.pos.y - off, args.pos.z - off, args.pos.w - off);
        evq_imrope_tg(tg_vec, tid, args.n_rot, first_pos, args.sections, args.rope_freq_base);
        if (tid < id) {
            const uint pool_id = args.seq_pos / args.kpool;
            const uint phys_pool = evq_paged_pool(page_table, pool_id, args.kpool);
            idx_k_pooled[ulong(phys_pool) * ulong(id) + ulong(tid)] = half(tg_vec[tid]);
        }
    }
}

kernel void kernel_evon_qsa_prep_batch_paged(
        constant EvonQsaPrepBatchArgs &args [[buffer(0)]],
        device const float *q_full_all      [[buffer(1)]],
        device const float *k_all           [[buffer(2)]],
        device const float *v_all           [[buffer(3)]],
        device const float *idx_q_raw_all   [[buffer(4)]],
        device const float *idx_k_raw_all   [[buffer(5)]],
        device const float *idx_k_ring      [[buffer(6)]],
        device const float *q_norm_w        [[buffer(7)]],
        device const float *k_norm_w        [[buffer(8)]],
        device const float *iq_norm_w       [[buffer(9)]],
        device const float *ik_norm_w       [[buffer(10)]],
        device float *q_all                 [[buffer(11)]],
        device float *gate_all              [[buffer(12)]],
        device float *idx_q_all             [[buffer(13)]],
        device uchar *kv_k_cache            [[buffer(14)]],
        device uchar *kv_v_cache            [[buffer(15)]],
        device half  *idx_k_pooled          [[buffer(16)]],
        device const uint *page_table       [[buffer(17)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint ht = tg_id.x;
    const uint tid = tid2.x;
    const uint p_b = args.seq_pos0 + b;
    const int4 pos = int4(int(p_b));

    const uint hd = args.head_dim;
    const uint n_h = args.n_head;
    const uint n_kv = args.n_head_kv;
    const uint n_ih = args.n_idx_head;
    const uint id = args.idx_dim;
    const ulong kv_elem_bytes = (args.kv_mode == 1u) ? 144ul : ulong(hd) * 2ul;

    device const float *q_full_in = q_full_all + ulong(b) * ulong(n_h * hd * 2u);
    device const float *k_in      = k_all + ulong(b) * ulong(n_kv * hd);
    device const float *v_in      = v_all + ulong(b) * ulong(n_kv * hd);
    device const float *idx_q_in  = idx_q_raw_all + ulong(b) * ulong(n_ih * id);
    device float *q_out           = q_all + ulong(b) * ulong(n_h * hd);
    device float *gate_out        = gate_all + ulong(b) * ulong(n_h * hd);
    device float *idx_q_out       = idx_q_all + ulong(b) * ulong(n_ih * id);

    threadgroup float tg_vec[256];
    threadgroup float4 tg_had[64];
    threadgroup float tg_red[8];
    threadgroup float tg_inv;

    if (ht < n_h) {
        const uint h = ht;
        const float qv = q_full_in[h * hd * 2u + tid];
        gate_out[h * hd + tid] = q_full_in[h * hd * 2u + hd + tid];
        float sq = simd_sum(qv * qv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(hd) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_vec[tid] = (qv * tg_inv) * q_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        evq_imrope_tg(tg_vec, tid, args.n_rot, pos, args.sections, args.rope_freq_base);
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<false>(tg_vec, tg_had, tid);
        }
        q_out[h * hd + tid] = tg_vec[tid];
    } else if (ht < n_h + n_kv) {
        const uint kh = ht - n_h;
        const float kv = k_in[kh * hd + tid];
        float sq = simd_sum(kv * kv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(hd) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_vec[tid] = (kv * tg_inv) * k_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        evq_imrope_tg(tg_vec, tid, args.n_rot, pos, args.sections, args.rope_freq_base);
        const uint phys_pos = evq_paged_pos(page_table, p_b);
        device uchar *dst = kv_k_cache + (ulong(kh) * ulong(args.max_ctx) + ulong(phys_pos)) * kv_elem_bytes;
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<false>(tg_vec, tg_had, tid);
            evq_q4_0_pack_256(tg_vec, dst, tid);
        } else {
            ((device half *)dst)[tid] = half(tg_vec[tid]);
        }
    } else if (ht < n_h + 2u * n_kv) {
        const uint kh = ht - (n_h + n_kv);
        tg_vec[tid] = v_in[kh * hd + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint phys_pos = evq_paged_pos(page_table, p_b);
        device uchar *dst = kv_v_cache + (ulong(kh) * ulong(args.max_ctx) + ulong(phys_pos)) * kv_elem_bytes;
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<false>(tg_vec, tg_had, tid);
            evq_q4_0_pack_256(tg_vec, dst, tid);
        } else {
            ((device half *)dst)[tid] = half(tg_vec[tid]);
        }
    } else if (ht < n_h + 2u * n_kv + n_ih) {
        const uint ih = ht - (n_h + 2u * n_kv);
        const float qv = (tid < id) ? idx_q_in[ih * id + tid] : 0.0f;
        float sq = simd_sum(qv * qv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(id) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < id) tg_vec[tid] = (qv * tg_inv) * iq_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        evq_imrope_tg(tg_vec, tid, args.n_rot, pos, args.sections, args.rope_freq_base);
        if (tid < id) idx_q_out[ih * id + tid] = tg_vec[tid];
    } else {
        if (((p_b + 1u) % args.kpool) != 0u) return;
        float mv = 0.0f;
        if (tid < id) {
            const float inv_k = 1.0f / float(args.kpool);
            const uint first_u = p_b - (args.kpool - 1u);
            for (uint s = 0u; s < args.kpool; ++s) {
                const uint tok_pos = first_u + s;
                const float kv = (tok_pos >= args.seq_pos0)
                    ? idx_k_raw_all[ulong(tok_pos - args.seq_pos0) * ulong(id) + tid]
                    : idx_k_ring[ulong(tok_pos % args.kpool) * ulong(id) + tid];
                mv = fma(kv, inv_k, mv);
            }
        }
        float sq = simd_sum(mv * mv);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(id) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < id) tg_vec[tid] = (mv * tg_inv) * ik_norm_w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int off = int(args.kpool - 1u);
        const int4 first_pos = int4(pos.x - off, pos.y - off, pos.z - off, pos.w - off);
        evq_imrope_tg(tg_vec, tid, args.n_rot, first_pos, args.sections, args.rope_freq_base);
        if (tid < id) {
            const uint pool_id = p_b / args.kpool;
            const uint phys_pool = evq_paged_pool(page_table, pool_id, args.kpool);
            idx_k_pooled[ulong(phys_pool) * ulong(id) + ulong(tid)] = half(tg_vec[tid]);
        }
    }
}

kernel void kernel_evon_qsa_idx_score_batch_paged(
        constant EvonQsaIdxScoreBatchArgs &args [[buffer(0)]],
        device const float *idx_q_all           [[buffer(1)]],
        device const half  *idx_k_pooled        [[buffer(2)]],
        device float *pool_scores_all           [[buffer(3)]],
        device const uint *page_table           [[buffer(4)]],
        uint2 tg_id  [[threadgroup_position_in_grid]],
        uint2 n_tgs2 [[threadgroups_per_grid]],
        uint2 tid2   [[thread_position_in_threadgroup]],
        uint2 tpg2   [[threads_per_threadgroup]],
        uint sg      [[simdgroup_index_in_threadgroup]],
        uint lane    [[thread_index_in_simdgroup]]) {
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint n_kv = args.seq_pos0 + b + 1u;
    const uint n_pool = n_kv / args.kpool;
    if (n_pool <= args.n_top_pool) return;

    const uint tpg = tpg2.x;
    const uint tid = tid2.x;
    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs2.x * n_sg;
    const uint sg_global = tg_id.x * n_sg + sg;
    const uint id = args.idx_dim;
    const uint id4 = id >> 2u;

    device const float *idx_q = idx_q_all + ulong(b) * ulong(args.n_idx_head * id);
    device float *pool_scores = pool_scores_all + ulong(b) * ulong(args.score_stride);

    threadgroup float tg_q[512];
    evq_load_tg(tg_q, idx_q, args.n_idx_head * id, tid, tpg);

    for (uint p = sg_global; p < n_pool; p += total_sg) {
        const uint phys_p = evq_paged_pool(page_table, p, args.kpool);
        device const half4 *kp4 = (device const half4 *)(idx_k_pooled + ulong(phys_p) * ulong(id));
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint j = lane; j < id4; j += 32u) {
            const float4 kv = float4(kp4[j]);
            d0 = fma(dot(((threadgroup const float4 *)tg_q)[j], kv), 1.0f, d0);
            d1 = fma(dot(((threadgroup const float4 *)(tg_q + id))[j], kv), 1.0f, d1);
            d2 = fma(dot(((threadgroup const float4 *)(tg_q + 2u * id))[j], kv), 1.0f, d2);
            d3 = fma(dot(((threadgroup const float4 *)(tg_q + 3u * id))[j], kv), 1.0f, d3);
        }
        const float s0 = max(simd_sum(d0), 0.0f);
        const float s1 = max(simd_sum(d1), 0.0f);
        const float s2 = max(simd_sum(d2), 0.0f);
        const float s3 = max(simd_sum(d3), 0.0f);
        if (lane == 0u) {
            pool_scores[p] = (s0 + s1 + s2 + s3) * args.scale;
        }
    }
}

kernel void kernel_evon_qsa_gqa_decode_paged(
        constant EvonQsaAttnArgs &args [[buffer(0)]],
        device const float *q_in       [[buffer(1)]],
        device const float *gate_in    [[buffer(2)]],
        device const uchar *kv_k_cache [[buffer(3)]],
        device const uchar *kv_v_cache [[buffer(4)]],
        device const int   *sel_idxs   [[buffer(5)]],
        device float *out_or_part_o    [[buffer(6)]],
        device float *part_ml          [[buffer(7)]],
        device const uint *page_table  [[buffer(8)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint hd = args.head_dim;
    const uint n_splits = args.n_splits;
    const uint h = tg_id / n_splits;
    const uint sp = tg_id % n_splits;
    const uint kh = h / (args.n_head / args.n_head_kv);
    const ulong kv_elem_bytes = (args.kv_mode == 1u) ? 144ul : ulong(hd) * 2ul;

    threadgroup float tg_q[256];
    threadgroup float tg_o[256];
    threadgroup float4 tg_had[64];
    threadgroup float tg_scores[8];
    threadgroup float tg_m;
    threadgroup float tg_l;
    threadgroup float tg_rescale;

    tg_q[tid] = q_in[h * hd + tid];
    float o_acc = 0.0f;
    if (tid == 0u) {
        tg_m = -INFINITY;
        tg_l = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *k_head = kv_k_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;
    device const uchar *v_head = kv_v_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;

    for (uint s_base = sp * 8u; s_base < args.n_sel_padded; s_base += n_splits * 8u) {
        const uint s_idx = s_base + sg;
        const int c = (s_idx < args.n_sel_padded) ? sel_idxs[s_idx] : -1;
        float dot_val = -INFINITY;
        if (c >= 0) {
            const uint pc = evq_paged_pos(page_table, uint(c));
            device const uchar *kc = k_head + ulong(pc) * kv_elem_bytes;
            float acc = 0.0f;
            if (args.kv_mode == 1u) {
                const uint b = lane >> 2u;
                const uint sub = lane & 3u;
                device const uchar *blk = kc + b * 18u;
                const float d = evq_half_load(blk);
                const uchar4 q4 = uchar4(*(device const packed_uchar4 *)(blk + 2u + (sub << 2u)));
                const float4 q_lo = *(threadgroup const float4 *)(tg_q + (b << 5u) + (sub << 2u));
                const float4 q_hi = *(threadgroup const float4 *)(tg_q + (b << 5u) + 16u + (sub << 2u));
                const float4 v_lo = float4(q4 & uchar(0x0Fu)) - 8.0f;
                const float4 v_hi = float4(q4 >> 4u) - 8.0f;
                acc = (dot(q_lo, v_lo) + dot(q_hi, v_hi)) * d;
            } else {
                device const half4 *kh4 = (device const half4 *)kc;
                const float4 q0 = *(threadgroup const float4 *)(tg_q + (lane << 3u));
                const float4 q1 = *(threadgroup const float4 *)(tg_q + (lane << 3u) + 4u);
                acc = dot(q0, float4(kh4[lane << 1u])) + dot(q1, float4(kh4[(lane << 1u) + 1u]));
            }
            dot_val = simd_sum(acc) * args.kq_scale;
        }
        if (lane == 0u) tg_scores[sg] = dot_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float local_max = -INFINITY;
        if (tid == 0u) {
            for (uint i = 0u; i < 8u; ++i) local_max = max(local_max, tg_scores[i]);
            if (local_max > -INFINITY) {
                const float new_m = max(tg_m, local_max);
                const float resc = (tg_m > -INFINITY) ? exp(tg_m - new_m) : 0.0f;
                tg_rescale = resc;
                float l_new = tg_l * resc;
                for (uint i = 0u; i < 8u; ++i) {
                    const float p = (tg_scores[i] > -INFINITY) ? exp(tg_scores[i] - new_m) : 0.0f;
                    tg_scores[i] = p;
                    l_new += p;
                }
                tg_m = new_m;
                tg_l = l_new;
            } else {
                tg_rescale = 1.0f;
                for (uint i = 0u; i < 8u; ++i) tg_scores[i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        o_acc *= tg_rescale;
        for (uint i = 0u; i < 8u; ++i) {
            const float p = tg_scores[i];
            if (p == 0.0f) continue;
            const uint si = s_base + i;
            const int cv = sel_idxs[si];
            const uint pcv = evq_paged_pos(page_table, uint(cv));
            device const uchar *vc = v_head + ulong(pcv) * kv_elem_bytes;
            float vv;
            if (args.kv_mode == 1u) {
                device const uchar *blk = vc + sg * 18u;
                const float d = simd_broadcast((lane == 0u) ? evq_half_load(blk) : 0.0f, 0u);
                const uchar byte = blk[2u + (lane & 15u)];
                const int q = (lane < 16u) ? int(byte & 0x0Fu) : int(byte >> 4u);
                vv = float(q - 8) * d;
            } else {
                vv = float(((device const half *)vc)[tid]);
            }
            o_acc = fma(p, vv, o_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n_splits == 1u) {
        const float inv_l = (tg_l > 0.0f) ? (1.0f / tg_l) : 0.0f;
        tg_o[tid] = o_acc * inv_l;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (args.kv_mode == 1u) {
            evq_hadamard_256_tg<true>(tg_o, tg_had, tid);
        }
        out_or_part_o[h * hd + tid] = tg_o[tid] * evq_sigmoid(gate_in[h * hd + tid]);
    } else {
        const uint p_idx = h * n_splits + sp;
        out_or_part_o[p_idx * hd + tid] = o_acc;
        if (tid == 0u) {
            part_ml[p_idx * 2u + 0u] = tg_m;
            part_ml[p_idx * 2u + 1u] = tg_l;
        }
    }
}

kernel void kernel_evon_qsa_gqa_grouped_paged(
        constant EvonQsaAttnBatchArgs &args [[buffer(0)]],
        device const float *q_all           [[buffer(1)]],
        device const float *gate_all        [[buffer(2)]],
        device const uchar *kv_k_cache      [[buffer(3)]],
        device const uchar *kv_v_cache      [[buffer(4)]],
        device const int   *sel_all         [[buffer(5)]],
        device float *out_or_part_o         [[buffer(6)]],
        device float *part_ml_all           [[buffer(7)]],
        device const uint *page_table       [[buffer(8)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint tid = tid2.x;
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint hd = args.head_dim;
    const uint n_splits = args.n_splits;
    const uint kh = tg_id.x / n_splits;
    const uint sp = tg_id.x % n_splits;
    const uint gqa = args.n_head / args.n_head_kv;
    const ulong kv_elem_bytes = (args.kv_mode == 1u) ? 144ul : ulong(hd) * 2ul;

    const uint n_kv = args.seq_pos0 + b + 1u;
    const uint n_pool = n_kv / args.kpool;
    const bool dense_sel = (n_pool <= args.n_top_pool);
    const uint tail_len = n_kv - n_pool * args.kpool;
    const uint n_sel_raw = min(args.n_top_pool, n_pool) * args.kpool + tail_len;
    const uint n_sel_padded = ((n_sel_raw + 31u) / 32u) * 32u;

    device const float *q_b = q_all + ulong(b) * ulong(args.q_stride);
    device const float *gate_b = gate_all + ulong(b) * ulong(args.q_stride);
    device const int *sel_b = sel_all + ulong(b) * ulong(args.sel_stride);

    threadgroup float tg_q[8u * 256u];
    threadgroup float tg_scores[8u * 8u];
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_resc[8];
    threadgroup float4 tg_had[64];

    const uint h0 = kh * gqa;
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        if (g < gqa) {
            tg_q[g * 256u + tid] = q_b[(h0 + g) * hd + tid];
        }
    }
    float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (tid < 8u) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_resc[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *k_head = kv_k_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;
    device const uchar *v_head = kv_v_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;

    for (uint s_base = sp * 8u; s_base < n_sel_padded; s_base += n_splits * 8u) {
        const uint s_idx = s_base + sg;
        const int c = (s_idx < n_sel_padded) ? (dense_sel ? ((s_idx < n_kv) ? int(s_idx) : -1) : sel_b[s_idx]) : -1;

        if (c >= 0) {
            const uint pc = evq_paged_pos(page_table, uint(c));
            device const uchar *kc = k_head + ulong(pc) * kv_elem_bytes;
            if (args.kv_mode == 1u) {
                const uint qb = lane >> 2u;
                const uint sub = lane & 3u;
                device const uchar *blk = kc + qb * 18u;
                const float d = evq_half_load(blk);
                const uchar4 q4 = uchar4(*(device const packed_uchar4 *)(blk + 2u + (sub << 2u)));
                const float4 v_lo = (float4(q4 & uchar(0x0Fu)) - 8.0f) * d;
                const float4 v_hi = (float4(q4 >> 4u) - 8.0f) * d;
                const uint q_off_lo = (qb << 5u) + (sub << 2u);
                const uint q_off_hi = q_off_lo + 16u;
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    if (g < gqa) {
                        const float4 q_lo = *(threadgroup const float4 *)(tg_q + g * 256u + q_off_lo);
                        const float4 q_hi = *(threadgroup const float4 *)(tg_q + g * 256u + q_off_hi);
                        const float acc = dot(q_lo, v_lo) + dot(q_hi, v_hi);
                        const float dv = simd_sum(acc) * args.kq_scale;
                        if (lane == 0u) tg_scores[g * 8u + sg] = dv;
                    }
                }
            } else {
                device const half4 *kh4 = (device const half4 *)kc;
                const float4 k0 = float4(kh4[lane << 1u]);
                const float4 k1 = float4(kh4[(lane << 1u) + 1u]);
                const uint q_off = lane << 3u;
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    if (g < gqa) {
                        const float4 q0 = *(threadgroup const float4 *)(tg_q + g * 256u + q_off);
                        const float4 q1 = *(threadgroup const float4 *)(tg_q + g * 256u + q_off + 4u);
                        const float dv = simd_sum(dot(q0, k0) + dot(q1, k1)) * args.kq_scale;
                        if (lane == 0u) tg_scores[g * 8u + sg] = dv;
                    }
                }
            }
        } else {
            if (lane == 0u) {
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) tg_scores[g * 8u + sg] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < gqa) {
            const float sc = (lane < 8u) ? tg_scores[sg * 8u + lane] : -INFINITY;
            const float local_max = simd_max(sc);
            if (local_max > -INFINITY) {
                const float old_m = tg_m[sg];
                const float new_m = max(old_m, local_max);
                const float resc = (old_m > -INFINITY) ? exp(old_m - new_m) : 0.0f;
                const float p = (lane < 8u && sc > -INFINITY) ? exp(sc - new_m) : 0.0f;
                const float p_sum = simd_sum(p);
                if (lane < 8u) tg_scores[sg * 8u + lane] = p;
                if (lane == 0u) {
                    tg_resc[sg] = resc;
                    tg_m[sg] = new_m;
                    tg_l[sg] = tg_l[sg] * resc + p_sum;
                }
            } else {
                if (lane < 8u) tg_scores[sg * 8u + lane] = 0.0f;
                if (lane == 0u) tg_resc[sg] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            o_acc[g] *= tg_resc[g];
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float p_max = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                p_max = max(p_max, tg_scores[g * 8u + i]);
            }
            if (p_max == 0.0f) continue;
            const int cv = dense_sel ? int(s_base + i) : sel_b[s_base + i];
            const uint pcv = evq_paged_pos(page_table, uint(cv));
            device const uchar *vc = v_head + ulong(pcv) * kv_elem_bytes;
            float vv;
            if (args.kv_mode == 1u) {
                device const uchar *blk = vc + sg * 18u;
                const float d = simd_broadcast((lane == 0u) ? evq_half_load(blk) : 0.0f, 0u);
                const uchar byte = blk[2u + (lane & 15u)];
                const int q = (lane < 16u) ? int(byte & 0x0Fu) : int(byte >> 4u);
                vv = float(q - 8) * d;
            } else {
                vv = float(((device const half *)vc)[tid]);
            }
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                o_acc[g] = fma(tg_scores[g * 8u + i], vv, o_acc[g]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n_splits == 1u) {
        threadgroup float *tg_o = tg_q;
        for (uint g = 0u; g < gqa; ++g) {
            const uint h = h0 + g;
            const float l_v = tg_l[g];
            const float inv_l = (l_v > 0.0f) ? (1.0f / l_v) : 0.0f;
            tg_o[tid] = o_acc[g] * inv_l;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (args.kv_mode == 1u) {
                evq_hadamard_256_tg<true>(tg_o, tg_had, tid);
            }
            out_or_part_o[ulong(b) * ulong(args.q_stride) + ulong(h) * ulong(hd) + tid] =
                tg_o[tid] * evq_sigmoid(gate_b[ulong(h) * ulong(hd) + tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device float *po_b = out_or_part_o + ulong(b) * ulong(args.part_o_stride);
        device float *ml_b = part_ml_all + ulong(b) * ulong(args.part_ml_stride);
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            if (g < gqa) {
                const uint h = h0 + g;
                const uint p_idx = h * n_splits + sp;
                po_b[ulong(p_idx) * ulong(hd) + tid] = o_acc[g];
                if (tid == 0u) {
                    ml_b[ulong(p_idx) * 2u + 0u] = tg_m[g];
                    ml_b[ulong(p_idx) * 2u + 1u] = tg_l[g];
                }
            }
        }
    }
}

// ===========================================================================
// Stage 2C-4I Workstream A: Batched PLE Gate + Conv1D + Next hc_attn_norm
// Grid: (hc_mult=4, 1, 1) x (256, 1, 1)
// ===========================================================================
struct EvonPleGateConvBatchArgs {
    uint n_tok;
    uint batch_offset;
    uint n_snaps;
    uint n_embd;
    uint hc_mult;
    uint conv_kernel;
    uint ngram_size;
    uint fuse_hc_norm;
    float rms_eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void kernel_evon_ple_gate_conv_batch(
        constant EvonPleGateConvBatchArgs &args [[buffer(0)]],
        device const float *key_batch           [[buffer(1)]],
        device const float *val_batch           [[buffer(2)]],
        device const float *norm_key_w          [[buffer(3)]],
        device const float *norm_query_w        [[buffer(4)]],
        device const float *norm_conv_w         [[buffer(5)]],
        device const uchar *conv1d_f16          [[buffer(6)]],
        device const float *next_hc_norm_w      [[buffer(7)]],
        device float *ple_conv_state            [[buffer(8)]],
        device float *res_hc_batch              [[buffer(9)]],
        device float *xn_batch                  [[buffer(10)]],
        device float *ple_conv_snap             [[buffer(11)]],
        uint s    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint tpg  [[threads_per_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint n_embd = args.n_embd;
    const uint hc_dim = n_embd * args.hc_mult;
    const uint base = s * n_embd;
    const uint n_sg = tpg >> 5u;
    const uint hist = (args.conv_kernel - 1u) * args.ngram_size;

    threadgroup float tg_red[32];
    threadgroup float tg_s[4];

    for (uint b = 0u; b < args.n_tok; ++b) {
        const uint bo = args.batch_offset + b;
        device const float *key_in = key_batch + ulong(bo) * ulong(hc_dim);
        device const float *val_in = val_batch + ulong(bo) * ulong(n_embd);
        device float *res_hc = res_hc_batch + ulong(bo) * ulong(hc_dim) + base;
        device float *xn = xn_batch + ulong(bo) * ulong(hc_dim) + base;

        // 1. RMS stats for key & query streams
        float k_sq = 0.0f, q_sq = 0.0f;
        for (uint j = tid; j < n_embd; j += tpg) {
            const float kv = key_in[base + j];
            const float qv = res_hc[j];
            k_sq = fma(kv, kv, k_sq);
            q_sq = fma(qv, qv, q_sq);
        }
        k_sq = simd_sum(k_sq);
        q_sq = simd_sum(q_sq);
        if (lane == 0u) { tg_red[sg] = k_sq; tg_red[16u + sg] = q_sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tk = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f);
            const float tq = simd_sum(lane < n_sg ? tg_red[16u + lane] : 0.0f);
            if (lane == 0u) {
                tg_s[0] = 1.0f / sqrt(tk / float(n_embd) + args.rms_eps);
                tg_s[1] = 1.0f / sqrt(tq / float(n_embd) + args.rms_eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Dot(key_n, query_n) / sqrt(n_embd) -> signed-sqrt sigmoid gate
        const float inv_k = tg_s[0];
        const float inv_q = tg_s[1];
        float dot_acc = 0.0f;
        for (uint j = tid; j < n_embd; j += tpg) {
            const float kn = (key_in[base + j] * inv_k) * norm_key_w[base + j];
            const float qn = (res_hc[j] * inv_q) * norm_query_w[base + j];
            dot_acc = fma(kn, qn, dot_acc);
        }
        dot_acc = simd_sum(dot_acc);
        if (lane == 0u) tg_red[sg] = dot_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float td = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f) / sqrt(float(n_embd));
            if (lane == 0u) {
                const float sgn = (td > 0.0f) ? 1.0f : ((td < 0.0f) ? -1.0f : 0.0f);
                tg_s[2] = evq_sigmoid(sgn * sqrt(max(fabs(td), 1.0e-6f)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Gated value RMS stat
        const float gate_s = tg_s[2];
        float g_sq = 0.0f;
        for (uint j = tid; j < n_embd; j += tpg) {
            const float gv = val_in[j] * gate_s;
            g_sq = fma(gv, gv, g_sq);
        }
        g_sq = simd_sum(g_sq);
        if (lane == 0u) tg_red[sg] = g_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tg = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_s[3] = 1.0f / sqrt(tg / float(n_embd) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Dilated causal depthwise conv1d + shift state + optional snapshot + res_hc update
        const float inv_g = tg_s[3];
        float r_sq = 0.0f;
        for (uint j = tid; j < n_embd; j += tpg) {
            const uint c = base + j;
            const float gv = val_in[j] * gate_s;
            const float ng = (gv * inv_g) * norm_conv_w[c];

            device const half *wc = (device const half *)(conv1d_f16 + ulong(c) * ulong(args.conv_kernel) * 2ul);
            float acc = 0.0f;
            for (uint k = 0u; k < args.conv_kernel; ++k) {
                const float xk = (k + 1u == args.conv_kernel)
                    ? ng
                    : ple_conv_state[ulong(k * args.ngram_size) * ulong(hc_dim) + ulong(c)];
                acc = fma(float(wc[k]), xk, acc);
            }
            const float conv_out = evq_silu(acc);

            for (uint t = 0u; t + 1u < hist; ++t) {
                ple_conv_state[ulong(t) * ulong(hc_dim) + ulong(c)] =
                    ple_conv_state[ulong(t + 1u) * ulong(hc_dim) + ulong(c)];
            }
            ple_conv_state[ulong(hist - 1u) * ulong(hc_dim) + ulong(c)] = ng;

            if (b < args.n_snaps) {
                for (uint t = 0u; t < hist; ++t) {
                    ple_conv_snap[(ulong(b) * ulong(hist) + ulong(t)) * ulong(hc_dim) + ulong(c)] =
                        ple_conv_state[ulong(t) * ulong(hc_dim) + ulong(c)];
                }
            }

            const float rv = res_hc[j] + gv + conv_out;
            res_hc[j] = rv;
            r_sq = fma(rv, rv, r_sq);
        }
        if (args.fuse_hc_norm != 0u) {
            r_sq = simd_sum(r_sq);
            if (lane == 0u) tg_red[sg] = r_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const float tr = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f);
                if (lane == 0u) tg_s[0] = 1.0f / sqrt(tr / float(n_embd) + args.rms_eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_r = tg_s[0];
            for (uint j = tid; j < n_embd; j += tpg) {
                xn[j] = (res_hc[j] * inv_r) * next_hc_norm_w[base + j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ===========================================================================
// Stage 2C-4I Workstream B: Batched QSA ring update with inline snapshots
// Grid: (1, 1, 1) x (128, 1, 1)
// ===========================================================================
struct EvonQsaRingSnapArgs {
    uint seq_pos0;
    uint n_tok;
    uint kpool;
    uint idx_dim;
    uint n_snaps;
    uint snap_stride_floats;
    uint layer_ring_off_floats;
    uint _pad0;
};

kernel void kernel_evon_qsa_ring_update_snap_batch(
        constant EvonQsaRingSnapArgs &args [[buffer(0)]],
        device const float *idx_k_raw_all  [[buffer(1)]],
        device float *idx_k_ring           [[buffer(2)]],
        device float *idx_k_ring_snap      [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint id = args.idx_dim;
    if (tid >= id) return;
    for (uint b = 0u; b < args.n_tok; ++b) {
        const uint slot = (args.seq_pos0 + b) % args.kpool;
        idx_k_ring[ulong(slot) * ulong(id) + tid] = idx_k_raw_all[ulong(b) * ulong(id) + tid];
        if (b < args.n_snaps) {
            const ulong dst_base = ulong(b) * ulong(args.snap_stride_floats)
                + ulong(args.layer_ring_off_floats);
            for (uint s = 0u; s < args.kpool; ++s) {
                idx_k_ring_snap[dst_base + ulong(s) * ulong(id) + tid] =
                    idx_k_ring[ulong(s) * ulong(id) + tid];
            }
        }
    }
}


// ===========================================================================
// Stage 2C-4J Workstream B: Bit-Exact Tiled QSA idx_score (8 tokens/TG,
// 16 KiB SRAM) & Double-Buffered GQA Grouped v2 (2 barriers/iter vs 3,
// zero V-loop sel_b/page_table reloads)
// ===========================================================================

template <bool PAGED>
inline void evq_idx_score_tiled_body(
        constant EvonQsaIdxScoreBatchArgs &args,
        device const float *idx_q_all,
        device const half  *idx_k_pooled,
        device float *pool_scores_all,
        device const uint *page_table,
        threadgroup float *tg_q,
        uint2 tg_id,
        uint2 n_tgs2,
        uint tid,
        uint tpg,
        uint sg,
        uint lane) {
    const uint b0 = tg_id.y * 8u;
    if (b0 >= args.n_tok) return;
    const uint n_tb = min(8u, args.n_tok - b0);
    const uint id = args.idx_dim;
    const uint nh = args.n_idx_head;
    const uint q_dim = nh * id;

    uint n_pool_tb[8];
    uint max_n_pool = 0u;
    bool any_active = false;
    #pragma unroll
    for (uint tb = 0u; tb < 8u; ++tb) {
        if (tb < n_tb) {
            const uint np = (args.seq_pos0 + b0 + tb + 1u) / args.kpool;
            n_pool_tb[tb] = np;
            if (np > args.n_top_pool) {
                any_active = true;
                max_n_pool = max(max_n_pool, np);
            }
        } else {
            n_pool_tb[tb] = 0u;
        }
    }
    if (!any_active) return;

    const uint total_q = n_tb * q_dim;
    for (uint i = tid; i < total_q; i += tpg) {
        const uint tb = i / q_dim;
        const uint rem = i - tb * q_dim;
        tg_q[tb * 512u + rem] = idx_q_all[ulong(b0 + tb) * ulong(q_dim) + rem];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs2.x * n_sg;
    const uint sg_global = tg_id.x * n_sg + sg;
    const uint id4 = id >> 2u;

    if (id == 128u && nh == 4u) {
        for (uint p = sg_global; p < max_n_pool; p += total_sg) {
            const uint phys_p = PAGED ? evq_paged_pool(page_table, p, args.kpool) : p;
            device const half4 *kp4 = (device const half4 *)(idx_k_pooled + ulong(phys_p) * 128ul);
            const float4 kv = float4(kp4[lane]);
            #pragma unroll
            for (uint tb = 0u; tb < 8u; ++tb) {
                if (tb < n_tb && n_pool_tb[tb] > args.n_top_pool && p < n_pool_tb[tb]) {
                    threadgroup const float4 *qb = (threadgroup const float4 *)(tg_q + tb * 512u);
                    const float d0 = dot(qb[lane], kv);
                    const float d1 = dot(qb[32u + lane], kv);
                    const float d2 = dot(qb[64u + lane], kv);
                    const float d3 = dot(qb[96u + lane], kv);
                    const float s0 = max(simd_sum(d0), 0.0f);
                    const float s1 = max(simd_sum(d1), 0.0f);
                    const float s2 = max(simd_sum(d2), 0.0f);
                    const float s3 = max(simd_sum(d3), 0.0f);
                    if (lane == 0u) {
                        pool_scores_all[ulong(b0 + tb) * ulong(args.score_stride) + p] =
                            (s0 + s1 + s2 + s3) * args.scale;
                    }
                }
            }
        }
    } else {
        for (uint p = sg_global; p < max_n_pool; p += total_sg) {
            const uint phys_p = PAGED ? evq_paged_pool(page_table, p, args.kpool) : p;
            device const half4 *kp4 = (device const half4 *)(idx_k_pooled + ulong(phys_p) * ulong(id));
            float d0[8], d1[8], d2[8], d3[8];
            #pragma unroll
            for (uint tb = 0u; tb < 8u; ++tb) {
                d0[tb] = 0.0f; d1[tb] = 0.0f; d2[tb] = 0.0f; d3[tb] = 0.0f;
            }
            for (uint j = lane; j < id4; j += 32u) {
                const float4 kv = float4(kp4[j]);
                #pragma unroll
                for (uint tb = 0u; tb < 8u; ++tb) {
                    if (tb < n_tb && n_pool_tb[tb] > args.n_top_pool && p < n_pool_tb[tb]) {
                        threadgroup const float *qt = tg_q + tb * 512u;
                        d0[tb] = fma(dot(((threadgroup const float4 *)qt)[j], kv), 1.0f, d0[tb]);
                        d1[tb] = fma(dot(((threadgroup const float4 *)(qt + id))[j], kv), 1.0f, d1[tb]);
                        d2[tb] = fma(dot(((threadgroup const float4 *)(qt + 2u * id))[j], kv), 1.0f, d2[tb]);
                        d3[tb] = fma(dot(((threadgroup const float4 *)(qt + 3u * id))[j], kv), 1.0f, d3[tb]);
                    }
                }
            }
            #pragma unroll
            for (uint tb = 0u; tb < 8u; ++tb) {
                if (tb < n_tb && n_pool_tb[tb] > args.n_top_pool && p < n_pool_tb[tb]) {
                    const float s0 = max(simd_sum(d0[tb]), 0.0f);
                    const float s1 = max(simd_sum(d1[tb]), 0.0f);
                    const float s2 = max(simd_sum(d2[tb]), 0.0f);
                    const float s3 = max(simd_sum(d3[tb]), 0.0f);
                    if (lane == 0u) {
                        pool_scores_all[ulong(b0 + tb) * ulong(args.score_stride) + p] =
                            (s0 + s1 + s2 + s3) * args.scale;
                    }
                }
            }
        }
    }
}

kernel void kernel_evon_qsa_idx_score_tiled(
        constant EvonQsaIdxScoreBatchArgs &args [[buffer(0)]],
        device const float *idx_q_all           [[buffer(1)]],
        device const half  *idx_k_pooled        [[buffer(2)]],
        device float *pool_scores_all           [[buffer(3)]],
        uint2 tg_id  [[threadgroup_position_in_grid]],
        uint2 n_tgs2 [[threadgroups_per_grid]],
        uint2 tid2   [[thread_position_in_threadgroup]],
        uint2 tpg2   [[threads_per_threadgroup]],
        uint sg      [[simdgroup_index_in_threadgroup]],
        uint lane    [[thread_index_in_simdgroup]]) {
    threadgroup float tg_q[8u * 512u]; // 16 KiB SRAM
    evq_idx_score_tiled_body<false>(
        args, idx_q_all, idx_k_pooled, pool_scores_all, nullptr, tg_q,
        tg_id, n_tgs2, tid2.x, tpg2.x, sg, lane);
}

kernel void kernel_evon_qsa_idx_score_tiled_paged(
        constant EvonQsaIdxScoreBatchArgs &args [[buffer(0)]],
        device const float *idx_q_all           [[buffer(1)]],
        device const half  *idx_k_pooled        [[buffer(2)]],
        device float *pool_scores_all           [[buffer(3)]],
        device const uint *page_table           [[buffer(4)]],
        uint2 tg_id  [[threadgroup_position_in_grid]],
        uint2 n_tgs2 [[threadgroups_per_grid]],
        uint2 tid2   [[thread_position_in_threadgroup]],
        uint2 tpg2   [[threads_per_threadgroup]],
        uint sg      [[simdgroup_index_in_threadgroup]],
        uint lane    [[thread_index_in_simdgroup]]) {
    threadgroup float tg_q[8u * 512u]; // 16 KiB SRAM
    evq_idx_score_tiled_body<true>(
        args, idx_q_all, idx_k_pooled, pool_scores_all, page_table, tg_q,
        tg_id, n_tgs2, tid2.x, tpg2.x, sg, lane);
}

// ===========================================================================
// Stage 2C-4W: Exact-FP32 simdgroup_matrix QSA indexer pool scoring
//   Tile: 32 tokens x 16 pools (loads each pooled key ONCE for all 32 tokens!)
//   Grid: (ceil(max_n_pool / 16), 1, 1) x (128, 1, 1) | 14.75 KiB SRAM
// ===========================================================================
template <bool PAGED>
inline void evq_idx_score_mma_body(
        constant EvonQsaIdxScoreBatchArgs &args,
        device const float *idx_q_all,
        device const half  *idx_k_pooled,
        device float *pool_scores_all,
        device const uint *page_table,
        threadgroup float *tg_k,
        threadgroup float *tg_q,
        threadgroup float *tg_acc,
        uint tg_x,
        uint tid,
        uint sg) {
    if (args.idx_dim != 128u || args.n_idx_head != 4u) return;
    const uint max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
    const uint p_base = tg_x * 16u;
    if (p_base >= max_n_pool || max_n_pool <= args.n_top_pool) return;

    // 1. Load 16 pools x 128 dims ONCE into tg_k[16][132] (half4 -> float4)
    const uint kp = tid >> 3u;       // 0..15
    const uint kid = tid & 7u;       // 0..7
    const uint p_idx = p_base + kp;
    const bool valid_p = p_idx < max_n_pool;
    const uint phys_p = (valid_p && PAGED) ? evq_paged_pool(page_table, p_idx, args.kpool) : p_idx;
    device const half4 *kp4 = (device const half4 *)(idx_k_pooled + ulong(phys_p) * 128ul);
    threadgroup float4 *dst_k4 = (threadgroup float4 *)(tg_k + kp * 132u);
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        const uint off4 = kid * 4u + u;
        dst_k4[off4] = valid_p ? float4(kp4[off4]) : float4(0.0f);
    }
    for (uint i = tid; i < 512u; i += 128u) tg_acc[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_r = sg >> 1u;      // 0..1 (16 tokens/SG)
    const uint sg_c = sg & 1u;       // 0..1 (8 pools/SG)
    const uint qb = tid >> 2u;       // 0..31
    const uint qk = (tid & 3u) << 3u; // 0,8,16,24
    const bool valid_b = qb < args.n_tok;

    // 2. For each of 4 indexer heads: [32x128] * [128x16] via simdgroup_matrix
    for (uint h = 0u; h < 4u; ++h) {
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint ks = 0u; ks < 128u; ks += 32u) {
            threadgroup float4 *dq4 = (threadgroup float4 *)(tg_q + qb * 36u + qk);
            if (valid_b) {
                device const float4 *qp4 = (device const float4 *)(idx_q_all + ulong(qb) * 512ul + ulong(h) * 128ul + ks + qk);
                dq4[0] = qp4[0];
                dq4[1] = qp4[1];
            } else {
                dq4[0] = float4(0.0f);
                dq4[1] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<float, 8, 8> mq0, mq1, mk;
                simdgroup_load(mq0, tg_q + (sg_r * 16u + 0u) * 36u + kk, 36u);
                simdgroup_load(mq1, tg_q + (sg_r * 16u + 8u) * 36u + kk, 36u);
                simdgroup_load(mk, tg_k + (sg_c * 8u) * 132u + ks + kk, 132u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, mq0, mk, acc0);
                simdgroup_multiply_accumulate(acc1, mq1, mk, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, tg_q + (sg_r * 16u + 0u) * 16u + sg_c * 8u, 16u);
        simdgroup_store(acc1, tg_q + (sg_r * 16u + 8u) * 16u + sg_c * 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 512u; i += 128u) {
            tg_acc[i] += max(tg_q[i], 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Epilogue: write scaled scores respecting per-token causal n_pool_b
    for (uint i = tid; i < 512u; i += 128u) {
        const uint b = i >> 4u;
        const uint pp = i & 15u;
        const uint p = p_base + pp;
        if (b < args.n_tok) {
            const uint n_pool_b = (args.seq_pos0 + b + 1u) / args.kpool;
            if (n_pool_b > args.n_top_pool && p < n_pool_b) {
                pool_scores_all[ulong(b) * ulong(args.score_stride) + p] = tg_acc[i] * args.scale;
            }
        }
    }
}

kernel void kernel_evon_qsa_idx_score_mma(
        constant EvonQsaIdxScoreBatchArgs &args [[buffer(0)]],
        device const float *idx_q_all           [[buffer(1)]],
        device const half  *idx_k_pooled        [[buffer(2)]],
        device float *pool_scores_all           [[buffer(3)]],
        uint tg_x [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_k[16u * 132u];  // 8.25 KiB
    threadgroup float tg_q[32u * 36u];   // 4.50 KiB
    threadgroup float tg_acc[32u * 16u]; // 2.00 KiB
    evq_idx_score_mma_body<false>(
        args, idx_q_all, idx_k_pooled, pool_scores_all, nullptr,
        tg_k, tg_q, tg_acc, tg_x, tid, sg);
}

kernel void kernel_evon_qsa_idx_score_mma_paged(
        constant EvonQsaIdxScoreBatchArgs &args [[buffer(0)]],
        device const float *idx_q_all           [[buffer(1)]],
        device const half  *idx_k_pooled        [[buffer(2)]],
        device float *pool_scores_all           [[buffer(3)]],
        device const uint *page_table           [[buffer(4)]],
        uint tg_x [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_k[16u * 132u];  // 8.25 KiB
    threadgroup float tg_q[32u * 36u];   // 4.50 KiB
    threadgroup float tg_acc[32u * 16u]; // 2.00 KiB
    evq_idx_score_mma_body<true>(
        args, idx_q_all, idx_k_pooled, pool_scores_all, page_table,
        tg_k, tg_q, tg_acc, tg_x, tid, sg);
}

// Stage 2C-4X: 32x32 exact-FP32 simdgroup_matrix QSA indexer pool scoring
// Cuts idx_q global reads in half vs 32x16 in ONLY 13.0 KiB SRAM (smaller than 14.75 KiB!)
// Grid: (ceil(max_n_pool / 32), 1, 1) x (128, 1, 1)
template <bool PAGED>
inline void evq_idx_score_mma32_body(
        constant EvonQsaIdxScoreBatchArgs &args,
        device const float *idx_q_all,
        device const half  *idx_k_pooled,
        device float *pool_scores_all,
        device const uint *page_table,
        threadgroup float *tg_k,
        threadgroup float *tg_q,
        threadgroup float *tg_acc,
        uint tg_x,
        uint tid,
        uint sg) {
    if (args.idx_dim != 128u || args.n_idx_head != 4u) return;
    const uint max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
    const uint p_base = tg_x * 32u;
    if (p_base >= max_n_pool || max_n_pool <= args.n_top_pool) return;

    const uint kp = tid >> 2u;        // 0..31 pools
    const uint kk8 = (tid & 3u) << 3u; // 0,8,16,24
    const uint p_idx = p_base + kp;
    const bool valid_p = p_idx < max_n_pool;
    const uint phys_p = (valid_p && PAGED) ? evq_paged_pool(page_table, p_idx, args.kpool) : p_idx;
    device const half *k_row = idx_k_pooled + ulong(phys_p) * 128ul;

    const uint qb = tid >> 2u;        // 0..31 tokens
    const uint qk = (tid & 3u) << 3u; // 0,8,16,24
    const bool valid_b = qb < args.n_tok;

    const uint sg_r = sg >> 1u;       // 0..1 (16 tokens/SG)
    const uint sg_c = sg & 1u;        // 0..1 (16 pools/SG)

    for (uint i = tid; i < 1024u; i += 128u) tg_acc[i] = 0.0f;

    for (uint h = 0u; h < 4u; ++h) {
        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint ks = 0u; ks < 128u; ks += 32u) {
            threadgroup float4 *dk4 = (threadgroup float4 *)(tg_k + kp * 36u + kk8);
            if (valid_p) {
                device const half4 *kh4 = (device const half4 *)(k_row + ks + kk8);
                dk4[0] = float4(kh4[0]);
                dk4[1] = float4(kh4[1]);
            } else {
                dk4[0] = float4(0.0f);
                dk4[1] = float4(0.0f);
            }
            threadgroup float4 *dq4 = (threadgroup float4 *)(tg_q + qb * 36u + qk);
            if (valid_b) {
                device const float4 *qp4 = (device const float4 *)(idx_q_all + ulong(qb) * 512ul + ulong(h) * 128ul + ks + qk);
                dq4[0] = qp4[0];
                dq4[1] = qp4[1];
            } else {
                dq4[0] = float4(0.0f);
                dq4[1] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<float, 8, 8> mq0, mq1, mk0, mk1;
                simdgroup_load(mq0, tg_q + (sg_r * 16u + 0u) * 36u + kk, 36u);
                simdgroup_load(mq1, tg_q + (sg_r * 16u + 8u) * 36u + kk, 36u);
                simdgroup_load(mk0, tg_k + (sg_c * 16u + 0u) * 36u + kk, 36u, ulong2(0), true);
                simdgroup_load(mk1, tg_k + (sg_c * 16u + 8u) * 36u + kk, 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc00, mq0, mk0, acc00);
                simdgroup_multiply_accumulate(acc01, mq0, mk1, acc01);
                simdgroup_multiply_accumulate(acc10, mq1, mk0, acc10);
                simdgroup_multiply_accumulate(acc11, mq1, mk1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc00, tg_q + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
        simdgroup_store(acc01, tg_q + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
        simdgroup_store(acc10, tg_q + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
        simdgroup_store(acc11, tg_q + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 1024u; i += 128u) {
            tg_acc[i] += max(tg_q[i], 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 1024u; i += 128u) {
        const uint b = i >> 5u;
        const uint pp = i & 31u;
        const uint p = p_base + pp;
        if (b < args.n_tok) {
            const uint n_pool_b = (args.seq_pos0 + b + 1u) / args.kpool;
            if (n_pool_b > args.n_top_pool && p < n_pool_b) {
                pool_scores_all[ulong(b) * ulong(args.score_stride) + p] = tg_acc[i] * args.scale;
            }
        }
    }
}

kernel void kernel_evon_qsa_idx_score_mma32(
        constant EvonQsaIdxScoreBatchArgs &args [[buffer(0)]],
        device const float *idx_q_all           [[buffer(1)]],
        device const half  *idx_k_pooled        [[buffer(2)]],
        device float *pool_scores_all           [[buffer(3)]],
        uint tg_x [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_k[32u * 36u];   // 4.5 KiB
    threadgroup float tg_q[32u * 36u];   // 4.5 KiB
    threadgroup float tg_acc[32u * 32u]; // 4.0 KiB (total 13.0 KiB)
    evq_idx_score_mma32_body<false>(
        args, idx_q_all, idx_k_pooled, pool_scores_all, nullptr,
        tg_k, tg_q, tg_acc, tg_x, tid, sg);
}

kernel void kernel_evon_qsa_idx_score_mma32_paged(
        constant EvonQsaIdxScoreBatchArgs &args [[buffer(0)]],
        device const float *idx_q_all           [[buffer(1)]],
        device const half  *idx_k_pooled        [[buffer(2)]],
        device float *pool_scores_all           [[buffer(3)]],
        device const uint *page_table           [[buffer(4)]],
        uint tg_x [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_k[32u * 36u];   // 4.5 KiB
    threadgroup float tg_q[32u * 36u];   // 4.5 KiB
    threadgroup float tg_acc[32u * 32u]; // 4.0 KiB (total 13.0 KiB)
    evq_idx_score_mma32_body<true>(
        args, idx_q_all, idx_k_pooled, pool_scores_all, page_table,
        tg_k, tg_q, tg_acc, tg_x, tid, sg);
}

// Stage 2C-5R: Strictly 0.000e0 single-K-load exact-FP32 QSA indexer pool scoring
// Loads 16 pooled keys x 128 dims ONCE across all 4 heads (4x less DRAM traffic vs mma/mma32!)
// in 10.25 KiB SRAM (3 TGs/core on M2 Max). Requires n_tok >= 16 && n_tok % 8 == 0.
// Grid: (ceil(max_n_pool / 16), 1, 1) x (128, 1, 1)
template <bool PAGED>
kernel void kernel_evon_qsa_idx_score_k128_5r_t(
        constant EvonQsaIdxScoreBatchArgs &args [[buffer(0)]],
        device const float *idx_q_all           [[buffer(1)]],
        device const half  *idx_k_pooled        [[buffer(2)]],
        device float *pool_scores_all           [[buffer(3)]],
        device const uint *page_table           [[buffer(4)]],
        uint tg_x [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    if (args.idx_dim != 128u || args.n_idx_head != 4u) return;
    const uint max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
    const uint p_base = tg_x * 16u;
    if (p_base >= max_n_pool || max_n_pool <= args.n_top_pool) return;

    threadgroup float tg_k[16u * 132u];   // 8,448 B
    threadgroup float tg_s[4u * 8u * 16u]; // 2,048 B -> 10,496 B (10.25 KiB, 3 TGs/core)
    threadgroup float *my_s = tg_s + sg * 128u;

    for (uint c = tid; c < 256u; c += 128u) {
        const uint kp = c >> 4u;
        const uint kk = (c & 15u) << 3u;
        const uint p_idx = p_base + kp;
        threadgroup float4 *dk4 = (threadgroup float4 *)(tg_k + kp * 132u + kk);
        if (p_idx < max_n_pool) {
            const uint phys_p = PAGED ? evq_paged_pool(page_table, p_idx, args.kpool) : p_idx;
            device const half4 *kh4 = (device const half4 *)(idx_k_pooled + ulong(phys_p) * 128ul + kk);
            dk4[0] = float4(kh4[0]);
            dk4[1] = float4(kh4[1]);
        } else {
            dk4[0] = float4(0.0f);
            dk4[1] = float4(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b0 = sg * 8u;
    if (b0 >= args.n_tok) return;
    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint h = 0u; h < 4u; ++h) {
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const float *qb = idx_q_all + ulong(b0) * 512ul + ulong(h) * 128ul;
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_matrix<float, 8, 8> mq, mk0, mk1;
            simdgroup_load(mq, qb + kk, 512u);
            simdgroup_load(mk0, tg_k + kk, 132u, ulong2(0), true);
            simdgroup_load(mk1, tg_k + 8u * 132u + kk, 132u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, mq, mk0, acc0);
            simdgroup_multiply_accumulate(acc1, mq, mk1, acc1);
        }
        simdgroup_store(acc0, my_s + 0u, 16u);
        simdgroup_store(acc1, my_s + 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) tot[u] += max(my_s[u * 32u + lane], 0.0f);
        if (h < 3u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        const uint idx = u * 32u + lane;
        const uint b = b0 + (idx >> 4u);
        const uint p = p_base + (idx & 15u);
        if (b < args.n_tok) {
            const uint n_pool_b = (args.seq_pos0 + b + 1u) / args.kpool;
            if (n_pool_b > args.n_top_pool && p < n_pool_b) {
                pool_scores_all[ulong(b) * ulong(args.score_stride) + p] = tot[u] * args.scale;
            }
        }
    }
}
template [[host_name("kernel_evon_qsa_idx_score_k128_5r")]] kernel void kernel_evon_qsa_idx_score_k128_5r_t<false>(
    constant EvonQsaIdxScoreBatchArgs&, device const float*, device const half*, device float*, device const uint*, uint, uint, uint, uint);
template [[host_name("kernel_evon_qsa_idx_score_k128_paged_5r")]] kernel void kernel_evon_qsa_idx_score_k128_5r_t<true>(
    constant EvonQsaIdxScoreBatchArgs&, device const float*, device const half*, device float*, device const uint*, uint, uint, uint, uint);

template <bool PAGED>
inline void evq_gqa_grouped_v2_body(
        constant EvonQsaAttnBatchArgs &args,
        device const float *q_all,
        device const float *gate_all,
        device const uchar *kv_k_cache,
        device const uchar *kv_v_cache,
        device const int   *sel_all,
        device float *out_or_part_o,
        device float *part_ml_all,
        device const uint *page_table,
        threadgroup float *tg_q,
        threadgroup float *tg_scores_flat,
        threadgroup int   *tg_pc_flat,
        threadgroup float *tg_m,
        threadgroup float *tg_l,
        threadgroup float *tg_resc,
        threadgroup float4 *tg_had,
        uint2 tg_id,
        uint tid,
        uint sg,
        uint lane) {
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint hd = args.head_dim;
    const uint n_splits = args.n_splits;
    const uint kh = tg_id.x / n_splits;
    const uint sp = tg_id.x % n_splits;
    const uint gqa = args.n_head / args.n_head_kv;
    const ulong kv_elem_bytes = (args.kv_mode == 1u) ? 144ul : ulong(hd) * 2ul;

    const uint n_kv = args.seq_pos0 + b + 1u;
    const uint n_pool = n_kv / args.kpool;
    const bool dense_sel = (n_pool <= args.n_top_pool);
    const uint tail_len = n_kv - n_pool * args.kpool;
    const uint n_sel_raw = min(args.n_top_pool, n_pool) * args.kpool + tail_len;
    const uint n_sel_padded = ((n_sel_raw + 31u) / 32u) * 32u;

    device const float *q_b = q_all + ulong(b) * ulong(args.q_stride);
    device const float *gate_b = gate_all + ulong(b) * ulong(args.q_stride);
    device const int *sel_b = sel_all + ulong(b) * ulong(args.sel_stride);

    const uint h0 = kh * gqa;
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        if (g < gqa) {
            tg_q[g * 256u + tid] = q_b[(h0 + g) * hd + tid];
        }
    }
    float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (tid < 8u) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_resc[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *k_head = kv_k_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;
    device const uchar *v_head = kv_v_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;

    uint buf = 0u;
    for (uint s_base = sp * 8u; s_base < n_sel_padded; s_base += n_splits * 8u) {
        threadgroup float *tg_scores_b = tg_scores_flat + buf * 64u;
        threadgroup int   *tg_pc_b     = tg_pc_flat + buf * 8u;
        const uint s_idx = s_base + sg;
        const int c = (s_idx < n_sel_padded) ? (dense_sel ? ((s_idx < n_kv) ? int(s_idx) : -1) : sel_b[s_idx]) : -1;
        const int pc = (c >= 0) ? (PAGED ? int(evq_paged_pos(page_table, uint(c))) : c) : -1;
        if (lane == 0u) tg_pc_b[sg] = pc;

        if (pc >= 0) {
            device const uchar *kc = k_head + ulong(uint(pc)) * kv_elem_bytes;
            if (args.kv_mode == 1u) {
                const uint qb = lane >> 2u;
                const uint sub = lane & 3u;
                device const uchar *blk = kc + qb * 18u;
                const float d = evq_half_load(blk);
                const uchar4 q4 = uchar4(*(device const packed_uchar4 *)(blk + 2u + (sub << 2u)));
                const float4 v_lo = (float4(q4 & uchar(0x0Fu)) - 8.0f) * d;
                const float4 v_hi = (float4(q4 >> 4u) - 8.0f) * d;
                const uint q_off_lo = (qb << 5u) + (sub << 2u);
                const uint q_off_hi = q_off_lo + 16u;
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    if (g < gqa) {
                        const float4 q_lo = *(threadgroup const float4 *)(tg_q + g * 256u + q_off_lo);
                        const float4 q_hi = *(threadgroup const float4 *)(tg_q + g * 256u + q_off_hi);
                        const float acc = dot(q_lo, v_lo) + dot(q_hi, v_hi);
                        const float dv = simd_sum(acc) * args.kq_scale;
                        if (lane == 0u) tg_scores_b[g * 8u + sg] = dv;
                    }
                }
            } else {
                device const half4 *kh4 = (device const half4 *)kc;
                const float4 k0 = float4(kh4[lane << 1u]);
                const float4 k1 = float4(kh4[(lane << 1u) + 1u]);
                const uint q_off = lane << 3u;
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    if (g < gqa) {
                        const float4 q0 = *(threadgroup const float4 *)(tg_q + g * 256u + q_off);
                        const float4 q1 = *(threadgroup const float4 *)(tg_q + g * 256u + q_off + 4u);
                        const float dv = simd_sum(dot(q0, k0) + dot(q1, k1)) * args.kq_scale;
                        if (lane == 0u) tg_scores_b[g * 8u + sg] = dv;
                    }
                }
            }
        } else {
            if (lane == 0u) {
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) tg_scores_b[g * 8u + sg] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < gqa) {
            const float sc = (lane < 8u) ? tg_scores_b[sg * 8u + lane] : -INFINITY;
            const float local_max = simd_max(sc);
            if (local_max > -INFINITY) {
                const float old_m = tg_m[sg];
                const float new_m = max(old_m, local_max);
                const float resc = (old_m > -INFINITY) ? exp(old_m - new_m) : 0.0f;
                const float p = (lane < 8u && sc > -INFINITY) ? exp(sc - new_m) : 0.0f;
                const float p_sum = simd_sum(p);
                if (lane < 8u) tg_scores_b[sg * 8u + lane] = p;
                if (lane == 0u) {
                    tg_resc[sg] = resc;
                    tg_m[sg] = new_m;
                    tg_l[sg] = tg_l[sg] * resc + p_sum;
                }
            } else {
                if (lane < 8u) tg_scores_b[sg * 8u + lane] = 0.0f;
                if (lane == 0u) tg_resc[sg] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            o_acc[g] *= tg_resc[g];
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float p_max = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                p_max = max(p_max, tg_scores_b[g * 8u + i]);
            }
            if (p_max == 0.0f) continue;
            const int pcv = tg_pc_b[i];
            device const uchar *vc = v_head + ulong(uint(pcv)) * kv_elem_bytes;
            float vv;
            if (args.kv_mode == 1u) {
                device const uchar *blk = vc + sg * 18u;
                const float d = simd_broadcast((lane == 0u) ? evq_half_load(blk) : 0.0f, 0u);
                const uchar byte = blk[2u + (lane & 15u)];
                const int q = (lane < 16u) ? int(byte & 0x0Fu) : int(byte >> 4u);
                vv = float(q - 8) * d;
            } else {
                vv = float(((device const half *)vc)[tid]);
            }
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                o_acc[g] = fma(tg_scores_b[g * 8u + i], vv, o_acc[g]);
            }
        }
        buf ^= 1u;
    }

    if (n_splits == 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *tg_o = tg_q;
        for (uint g = 0u; g < gqa; ++g) {
            const uint h = h0 + g;
            const float l_v = tg_l[g];
            const float inv_l = (l_v > 0.0f) ? (1.0f / l_v) : 0.0f;
            tg_o[tid] = o_acc[g] * inv_l;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (args.kv_mode == 1u) {
                evq_hadamard_256_tg<true>(tg_o, tg_had, tid);
            }
            out_or_part_o[ulong(b) * ulong(args.q_stride) + ulong(h) * ulong(hd) + tid] =
                tg_o[tid] * evq_sigmoid(gate_b[ulong(h) * ulong(hd) + tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device float *po_b = out_or_part_o + ulong(b) * ulong(args.part_o_stride);
        device float *ml_b = part_ml_all + ulong(b) * ulong(args.part_ml_stride);
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            if (g < gqa) {
                const uint h = h0 + g;
                const uint p_idx = h * n_splits + sp;
                po_b[ulong(p_idx) * ulong(hd) + tid] = o_acc[g];
                if (tid == 0u) {
                    ml_b[ulong(p_idx) * 2u + 0u] = tg_m[g];
                    ml_b[ulong(p_idx) * 2u + 1u] = tg_l[g];
                }
            }
        }
    }
}

kernel void kernel_evon_qsa_gqa_grouped_v2(
        constant EvonQsaAttnBatchArgs &args [[buffer(0)]],
        device const float *q_all           [[buffer(1)]],
        device const float *gate_all        [[buffer(2)]],
        device const uchar *kv_k_cache      [[buffer(3)]],
        device const uchar *kv_v_cache      [[buffer(4)]],
        device const int   *sel_all         [[buffer(5)]],
        device float *out_or_part_o         [[buffer(6)]],
        device float *part_ml_all           [[buffer(7)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    threadgroup float tg_q[8u * 256u];
    threadgroup float tg_scores[2u * 8u * 8u];
    threadgroup int   tg_pc[2u * 8u];
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_resc[8];
    threadgroup float4 tg_had[64];
    evq_gqa_grouped_v2_body<false>(
        args, q_all, gate_all, kv_k_cache, kv_v_cache, sel_all, out_or_part_o, part_ml_all, nullptr,
        tg_q, tg_scores, tg_pc, tg_m, tg_l, tg_resc, tg_had,
        tg_id, tid2.x, sg, lane);
}

kernel void kernel_evon_qsa_gqa_grouped_paged_v2(
        constant EvonQsaAttnBatchArgs &args [[buffer(0)]],
        device const float *q_all           [[buffer(1)]],
        device const float *gate_all        [[buffer(2)]],
        device const uchar *kv_k_cache      [[buffer(3)]],
        device const uchar *kv_v_cache      [[buffer(4)]],
        device const int   *sel_all         [[buffer(5)]],
        device float *out_or_part_o         [[buffer(6)]],
        device float *part_ml_all           [[buffer(7)]],
        device const uint *page_table       [[buffer(8)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    threadgroup float tg_q[8u * 256u];
    threadgroup float tg_scores[2u * 8u * 8u];
    threadgroup int   tg_pc[2u * 8u];
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_resc[8];
    threadgroup float4 tg_had[64];
    evq_gqa_grouped_v2_body<true>(
        args, q_all, gate_all, kv_k_cache, kv_v_cache, sel_all, out_or_part_o, part_ml_all, page_table,
        tg_q, tg_scores, tg_pc, tg_m, tg_l, tg_resc, tg_had,
        tg_id, tid2.x, sg, lane);
}

// ===========================================================================
// Stage 2C-4P: Exact-FP32 Hardware-MMA QSA Grouped GQA (BK=32, linear+paged)
// Drop-in replacement for v2 when n_splits >= 2, head_dim == 256, gqa == 8.
// Uses simdgroup_matrix<float, 8, 8> for BOTH Q*K^T and P*V (4x fewer barriers!).
// Grid: (n_head_kv * n_splits, n_tok, 1) x (128, 1, 1) | ~17.8 KiB SRAM
// ===========================================================================
template <bool PAGED, bool KV_Q4>
inline void evq_gqa_grouped_mma_body(
        constant EvonQsaAttnBatchArgs &args,
        device const float *q_all,
        device const uchar *kv_k_cache,
        device const uchar *kv_v_cache,
        device const int   *sel_all,
        device float *part_o_all,
        device float *part_ml_all,
        device const uint *page_table,
        threadgroup float *tg_q,
        threadgroup float *tg_kv,
        threadgroup float *tg_scores,
        threadgroup int   *tg_pc,
        threadgroup float *tg_m,
        threadgroup float *tg_l,
        threadgroup float *tg_resc,
        threadgroup float *tg_d,
        uint2 tg_id,
        uint tid,
        uint sg,
        uint lane) {
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint hd = args.head_dim; // 256
    const uint n_splits = args.n_splits;
    const uint kh = tg_id.x / n_splits;
    const uint sp = tg_id.x % n_splits;
    const uint gqa = args.n_head / args.n_head_kv; // 8
    const ulong kv_elem_bytes = KV_Q4 ? 144ul : ulong(hd) * 2ul;

    const uint n_kv = args.seq_pos0 + b + 1u;
    const uint n_pool = n_kv / args.kpool;
    const bool dense_sel = (n_pool <= args.n_top_pool);
    const uint tail_len = n_kv - n_pool * args.kpool;
    const uint n_sel_raw = min(args.n_top_pool, n_pool) * args.kpool + tail_len;
    const uint n_sel_padded = ((n_sel_raw + 31u) / 32u) * 32u;

    device const float *q_b = q_all + ulong(b) * ulong(args.q_stride);
    device const int *sel_b = sel_all + ulong(b) * ulong(args.sel_stride);

    const uint h0 = kh * gqa;
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        tg_q[g * 260u + tid] = q_b[(h0 + g) * 256u + tid];
        tg_q[g * 260u + tid + 128u] = q_b[(h0 + g) * 256u + tid + 128u];
    }

    simdgroup_matrix<float, 8, 8> acc_o[8];
    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
        acc_o[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    if (tid < 8u) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_resc[tid] = 0.0f;
    }
    if (tid < 64u) {
        tg_d[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *k_head = kv_k_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;
    device const uchar *v_head = kv_v_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;
    threadgroup float *my_kv = tg_kv + sg * (8u * 68u);

    const uint j = lane >> 2u;    // 0..7 KV pos
    const uint sub = lane & 3u;   // 0..3
    const uint k0_q4 = sub << 2u;
    const uint k1_q4 = 16u + k0_q4;

    for (uint s_base = sp * 32u; s_base < n_sel_padded; s_base += n_splits * 32u) {
        // 1. Load 8 KV positions per simdgroup (32 total)
        if (lane < 8u) {
            const uint s_idx = s_base + sg * 8u + lane;
            const int c = (s_idx < n_sel_padded)
                ? (dense_sel ? ((s_idx < n_kv) ? int(s_idx) : -1) : sel_b[s_idx])
                : -1;
            tg_pc[sg * 8u + lane] = (c >= 0) ? (PAGED ? int(evq_paged_pos(page_table, uint(c))) : c) : -1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Phase 1: Q * K^T = [8 x 256] * [256 x 8] per SG (ZERO threadgroup_barrier!)
        simdgroup_matrix<float, 8, 8> acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const int pc_k = tg_pc[sg * 8u + j];
        device const uchar *k_row = (pc_k >= 0) ? (k_head + ulong(uint(pc_k)) * kv_elem_bytes) : nullptr;
        for (uint qb = 0u; qb < 8u; ++qb) {
            if (k_row != nullptr) {
                if (KV_Q4) {
                    device const uchar *blk = k_row + qb * 18u;
                    const float d = evq_half_load(blk);
                    const uchar4 q4 = uchar4(*(device const packed_uchar4 *)(blk + 2u + k0_q4));
                    const float4 v_lo = (float4(q4 & uchar(0x0Fu)) - 8.0f) * d;
                    const float4 v_hi = (float4(q4 >> 4u) - 8.0f) * d;
                    my_kv[(k0_q4 + 0u) * 9u + j] = v_lo.x;
                    my_kv[(k0_q4 + 1u) * 9u + j] = v_lo.y;
                    my_kv[(k0_q4 + 2u) * 9u + j] = v_lo.z;
                    my_kv[(k0_q4 + 3u) * 9u + j] = v_lo.w;
                    my_kv[(k1_q4 + 0u) * 9u + j] = v_hi.x;
                    my_kv[(k1_q4 + 1u) * 9u + j] = v_hi.y;
                    my_kv[(k1_q4 + 2u) * 9u + j] = v_hi.z;
                    my_kv[(k1_q4 + 3u) * 9u + j] = v_hi.w;
                } else {
                    device const half4 *kh4 = (device const half4 *)k_row + qb * 8u + sub * 2u;
                    const float4 k0 = float4(kh4[0]);
                    const float4 k1 = float4(kh4[1]);
                    const uint k0_off = sub << 3u;
                    my_kv[(k0_off + 0u) * 9u + j] = k0.x;
                    my_kv[(k0_off + 1u) * 9u + j] = k0.y;
                    my_kv[(k0_off + 2u) * 9u + j] = k0.z;
                    my_kv[(k0_off + 3u) * 9u + j] = k0.w;
                    my_kv[(k0_off + 4u) * 9u + j] = k1.x;
                    my_kv[(k0_off + 5u) * 9u + j] = k1.y;
                    my_kv[(k0_off + 6u) * 9u + j] = k1.z;
                    my_kv[(k0_off + 7u) * 9u + j] = k1.w;
                }
            } else {
                if (KV_Q4) {
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        my_kv[(k0_q4 + u) * 9u + j] = 0.0f;
                        my_kv[(k1_q4 + u) * 9u + j] = 0.0f;
                    }
                } else {
                    const uint k0_off = sub << 3u;
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) my_kv[(k0_off + u) * 9u + j] = 0.0f;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mq, mk;
                simdgroup_load(mq, tg_q + (qb * 32u + ks), 260u);
                simdgroup_load(mk, my_kv + ks * 9u, 9u);
                simdgroup_multiply_accumulate(acc_s, mq, mk, acc_s);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc_s, tg_scores + sg * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Phase 2: Online softmax over 32 KV positions (2 heads per SG)
        const int pc_l = tg_pc[lane];
        #pragma unroll
        for (uint hg = 0u; hg < 2u; ++hg) {
            const uint g = sg * 2u + hg;
            const float sc = (pc_l >= 0) ? (tg_scores[g * 32u + lane] * args.kq_scale) : -INFINITY;
            const float local_max = simd_max(sc);
            if (local_max > -INFINITY) {
                const float old_m = tg_m[g];
                const float new_m = max(old_m, local_max);
                const float resc = (old_m > -INFINITY) ? exp(old_m - new_m) : 0.0f;
                const float p = (pc_l >= 0) ? exp(sc - new_m) : 0.0f;
                const float p_sum = simd_sum(p);
                tg_scores[g * 32u + lane] = p;
                if (lane == 0u) {
                    tg_resc[g] = resc;
                    tg_m[g] = new_m;
                    tg_l[g] = tg_l[g] * resc + p_sum;
                }
            } else {
                tg_scores[g * 32u + lane] = 0.0f;
                if (lane == 0u) tg_resc[g] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Phase 3: Rescale acc_o[0..8] + P * V = [8 x 32] * [32 x 64] per SG
        if (s_base > sp * 32u) {
            bool need_resc = false;
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                if (tg_resc[g] != 1.0f) need_resc = true;
            }
            if (need_resc) {
                if (lane < 8u) tg_d[lane * 9u] = tg_resc[lane];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_matrix<float, 8, 8> md;
                simdgroup_load(md, tg_d, 8u);
                #pragma unroll
                for (uint c = 0u; c < 8u; ++c) {
                    simdgroup_matrix<float, 8, 8> tmp;
                    simdgroup_multiply(tmp, md, acc_o[c]);
                    acc_o[c] = tmp;
                }
            }
        }

        for (uint kb = 0u; kb < 4u; ++kb) {
            bool any_valid = false;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                if (tg_pc[kb * 8u + u] >= 0) any_valid = true;
            }
            if (!any_valid) continue;

            const int pc_v = tg_pc[kb * 8u + j];
            if (pc_v >= 0) {
                if (KV_Q4) {
                    device const uchar *vc = v_head + ulong(uint(pc_v)) * 144ul;
                    #pragma unroll
                    for (uint qb_i = 0u; qb_i < 2u; ++qb_i) {
                        device const uchar *blk = vc + (sg * 2u + qb_i) * 18u;
                        const uint col_base = qb_i * 32u;
                        const float d = evq_half_load(blk);
                        const uchar4 q4 = uchar4(*(device const packed_uchar4 *)(blk + 2u + k0_q4));
                        *(threadgroup float4 *)(my_kv + j * 68u + col_base + k0_q4) = (float4(q4 & uchar(0x0Fu)) - 8.0f) * d;
                        *(threadgroup float4 *)(my_kv + j * 68u + col_base + 16u + k0_q4) = (float4(q4 >> 4u) - 8.0f) * d;
                    }
                } else {
                    device const half4 *vh4 = (device const half4 *)(v_head + ulong(uint(pc_v)) * 512ul) + sg * 16u + sub * 4u;
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        *(threadgroup float4 *)(my_kv + j * 68u + sub * 16u + u * 4u) = float4(vh4[u]);
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    *(threadgroup float4 *)(my_kv + j * 68u + sub * 16u + u * 4u) = float4(0.0f);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<float, 8, 8> mp;
            simdgroup_load(mp, tg_scores + kb * 8u, 32u);
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                simdgroup_matrix<float, 8, 8> mv;
                simdgroup_load(mv, my_kv + c * 8u, 68u);
                simdgroup_multiply_accumulate(acc_o[c], mp, mv, acc_o[c]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (s_base + n_splits * 32u < n_sel_padded) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 5. Epilogue: write partial O and (m, l) compatible with kernel_evon_qsa_gqa_reduce_batch
    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
        simdgroup_store(acc_o[c], my_kv + c * 8u, 64u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device float *po_b = part_o_all + ulong(b) * ulong(args.part_o_stride);
    device float *ml_b = part_ml_all + ulong(b) * ulong(args.part_ml_stride);
    for (uint idx = lane; idx < 512u; idx += 32u) {
        const uint g = idx >> 6u;
        const uint col = idx & 63u;
        const uint p_idx = (h0 + g) * n_splits + sp;
        po_b[ulong(p_idx) * 256ul + sg * 64u + col] = my_kv[idx];
    }
    if (sg == 0u && lane < 8u) {
        const uint p_idx = (h0 + lane) * n_splits + sp;
        ml_b[ulong(p_idx) * 2u + 0u] = tg_m[lane];
        ml_b[ulong(p_idx) * 2u + 1u] = tg_l[lane];
    }
}

kernel void kernel_evon_qsa_gqa_grouped_mma(
        constant EvonQsaAttnBatchArgs &args [[buffer(0)]],
        device const float *q_all           [[buffer(1)]],
        device const float *gate_all        [[buffer(2)]],
        device const uchar *kv_k_cache      [[buffer(3)]],
        device const uchar *kv_v_cache      [[buffer(4)]],
        device const int   *sel_all         [[buffer(5)]],
        device float *part_o_all            [[buffer(6)]],
        device float *part_ml_all           [[buffer(7)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    (void)gate_all;
    threadgroup float tg_q[8u * 260u];
    threadgroup float tg_kv[4u * 8u * 68u];
    threadgroup float tg_scores[8u * 32u];
    threadgroup int   tg_pc[32];
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_resc[8];
    threadgroup float tg_d[64];
    if (args.kv_mode == 1u) {
        evq_gqa_grouped_mma_body<false, true>(
            args, q_all, kv_k_cache, kv_v_cache, sel_all, part_o_all, part_ml_all, nullptr,
            tg_q, tg_kv, tg_scores, tg_pc, tg_m, tg_l, tg_resc, tg_d,
            tg_id, tid2.x, sg, lane);
    } else {
        evq_gqa_grouped_mma_body<false, false>(
            args, q_all, kv_k_cache, kv_v_cache, sel_all, part_o_all, part_ml_all, nullptr,
            tg_q, tg_kv, tg_scores, tg_pc, tg_m, tg_l, tg_resc, tg_d,
            tg_id, tid2.x, sg, lane);
    }
}

kernel void kernel_evon_qsa_gqa_grouped_paged_mma(
        constant EvonQsaAttnBatchArgs &args [[buffer(0)]],
        device const float *q_all           [[buffer(1)]],
        device const float *gate_all        [[buffer(2)]],
        device const uchar *kv_k_cache      [[buffer(3)]],
        device const uchar *kv_v_cache      [[buffer(4)]],
        device const int   *sel_all         [[buffer(5)]],
        device float *part_o_all            [[buffer(6)]],
        device float *part_ml_all           [[buffer(7)]],
        device const uint *page_table       [[buffer(8)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    (void)gate_all;
    threadgroup float tg_q[8u * 260u];
    threadgroup float tg_kv[4u * 8u * 68u];
    threadgroup float tg_scores[8u * 32u];
    threadgroup int   tg_pc[32];
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_resc[8];
    threadgroup float tg_d[64];
    if (args.kv_mode == 1u) {
        evq_gqa_grouped_mma_body<true, true>(
            args, q_all, kv_k_cache, kv_v_cache, sel_all, part_o_all, part_ml_all, page_table,
            tg_q, tg_kv, tg_scores, tg_pc, tg_m, tg_l, tg_resc, tg_d,
            tg_id, tid2.x, sg, lane);
    } else {
        evq_gqa_grouped_mma_body<true, false>(
            args, q_all, kv_k_cache, kv_v_cache, sel_all, part_o_all, part_ml_all, page_table,
            tg_q, tg_kv, tg_scores, tg_pc, tg_m, tg_l, tg_resc, tg_d,
            tg_id, tid2.x, sg, lane);
    }
}

// ===========================================================================
// Stage 2C-5Q: Strictly 0.000e0 exact-FP32 QSA grouped GQA Flash-Decoding
//              for HadamardQ4_0 (14.1 KiB SRAM -> 2 TGs/core vs 18.5 KiB 1 TG/core,
//              coalesced row-major float4 K/V + transpose simdgroup_load).
//              Verified 10L B=32 p=4096: prod@8=4.500 -> 4.368 ms (-2.9%),
//              prod@4=4.940 -> 4.420 (-10.5%), prod@2=5.991 -> 4.401 (-26.5%), 0 diff bits.
// ===========================================================================
template <bool PAGED>
kernel void kernel_evon_qsa_gqa_grouped_s14k_5q_t(
        constant EvonQsaAttnBatchArgs &args [[buffer(0)]],
        device const float *q_all           [[buffer(1)]],
        device const float *gate_all        [[buffer(2)]],
        device const uchar *kv_k_cache      [[buffer(3)]],
        device const uchar *kv_v_cache      [[buffer(4)]],
        device const int   *sel_all         [[buffer(5)]],
        device float *part_o_all            [[buffer(6)]],
        device float *part_ml_all           [[buffer(7)]],
        device const uint *page_table       [[buffer(8)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    (void)gate_all;
    const uint tid = tid2.x, b = tg_id.y;
    if (b >= args.n_tok) return;
    threadgroup float tg_q[8u * 260u];       // 8,320 B
    threadgroup float tg_kv[4u * 8u * 36u];  // 4,608 B
    threadgroup float tg_scores[8u * 32u];   // 1,024 B
    threadgroup int   tg_pc[32];             //   128 B
    threadgroup float tg_m[8];               //    32 B
    threadgroup float tg_l[8];               //    32 B
    threadgroup float tg_resc[8];            //    32 B
    threadgroup float tg_d[64];              //   256 B -> TOTAL = 14,432 B (14.1 KiB, 2 TGs/core!)
    threadgroup float *my_kv = tg_kv + sg * (8u * 36u);

    const uint hd = args.head_dim, n_splits = args.n_splits;
    const uint kh = tg_id.x / n_splits, sp = tg_id.x % n_splits;
    const uint gqa = args.n_head / args.n_head_kv, h0 = kh * gqa;
    const ulong kv_elem_bytes = 144ul;
    const uint n_kv = args.seq_pos0 + b + 1u, n_pool = n_kv / args.kpool;
    const bool dense_sel = (n_pool <= args.n_top_pool);
    const uint tail_len = n_kv - n_pool * args.kpool;
    const uint n_sel_padded = ((min(args.n_top_pool, n_pool) * args.kpool + tail_len + 31u) / 32u) * 32u;

    device const float *q_b = q_all + ulong(b) * ulong(args.q_stride);
    device const int *sel_b = sel_all + ulong(b) * ulong(args.sel_stride);
    for (uint i = tid; i < 8u * 256u; i += 128u) {
        const uint g = i >> 8u, d = i & 255u;
        tg_q[g * 260u + d] = q_b[(h0 + g) * hd + d];
    }
    if (tid < 8u) { tg_m[tid] = -INFINITY; tg_l[tid] = 0.0f; tg_resc[tid] = 1.0f; }
    if (tid < 64u) tg_d[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *k_head = kv_k_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;
    device const uchar *v_head = kv_v_cache + ulong(kh) * ulong(args.max_ctx) * kv_elem_bytes;
    simdgroup_matrix<float, 8, 8> acc_o[8];
    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) acc_o[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint j = lane >> 2u, sub = lane & 3u, k0_q4 = sub << 2u;
    for (uint s_base = sp * 32u; s_base < n_sel_padded; s_base += n_splits * 32u) {
        if (lane < 8u) {
            const uint s_idx = s_base + sg * 8u + lane;
            const int c = (s_idx < n_sel_padded)
                ? (dense_sel ? ((s_idx < n_kv) ? int(s_idx) : -1) : sel_b[s_idx])
                : -1;
            tg_pc[sg * 8u + lane] = (c >= 0) ? (PAGED ? int(evq_paged_pos(page_table, uint(c))) : c) : -1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float, 8, 8> acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const int pc_k = tg_pc[sg * 8u + j];
        device const uchar *k_row = (pc_k >= 0) ? (k_head + ulong(uint(pc_k)) * kv_elem_bytes) : nullptr;
        for (uint qb = 0u; qb < 8u; ++qb) {
            threadgroup float4 *dk = (threadgroup float4 *)(my_kv + j * 36u + k0_q4);
            if (k_row != nullptr) {
                device const uchar *blk = k_row + qb * 18u;
                const float d = evq_half_load(blk);
                const uchar4 q4 = uchar4(*(device const packed_uchar4 *)(blk + 2u + k0_q4));
                dk[0] = (float4(q4 & uchar(0x0Fu)) - 8.0f) * d;
                dk[4] = (float4(q4 >> 4u) - 8.0f) * d;
            } else {
                dk[0] = float4(0.0f);
                dk[4] = float4(0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mq, mk;
                simdgroup_load(mq, tg_q + (qb * 32u + ks), 260u);
                simdgroup_load(mk, my_kv + ks, 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc_s, mq, mk, acc_s);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc_s, tg_scores + sg * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int pc_l = tg_pc[lane];
        #pragma unroll
        for (uint hg = 0u; hg < 2u; ++hg) {
            const uint g = sg * 2u + hg;
            const float sc = (pc_l >= 0) ? (tg_scores[g * 32u + lane] * args.kq_scale) : -INFINITY;
            const float local_max = simd_max(sc);
            if (local_max > -INFINITY) {
                const float old_m = tg_m[g], new_m = max(old_m, local_max);
                const float resc = (old_m > -INFINITY) ? exp(old_m - new_m) : 0.0f;
                const float p = (pc_l >= 0) ? exp(sc - new_m) : 0.0f;
                const float p_sum = simd_sum(p);
                tg_scores[g * 32u + lane] = p;
                if (lane == 0u) {
                    tg_resc[g] = resc;
                    tg_m[g] = new_m;
                    tg_l[g] = tg_l[g] * resc + p_sum;
                }
            } else {
                tg_scores[g * 32u + lane] = 0.0f;
                if (lane == 0u) tg_resc[g] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_base > sp * 32u) {
            bool need_resc = false;
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) if (tg_resc[g] != 1.0f) need_resc = true;
            if (need_resc) {
                if (lane < 8u) tg_d[lane * 9u] = tg_resc[lane];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_matrix<float, 8, 8> md;
                simdgroup_load(md, tg_d, 8u);
                #pragma unroll
                for (uint c = 0u; c < 8u; ++c) {
                    simdgroup_matrix<float, 8, 8> tmp;
                    simdgroup_multiply(tmp, md, acc_o[c]);
                    acc_o[c] = tmp;
                }
            }
        }
        for (uint kb = 0u; kb < 4u; ++kb) {
            bool any_valid = false;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) if (tg_pc[kb * 8u + u] >= 0) any_valid = true;
            if (!any_valid) continue;
            simdgroup_matrix<float, 8, 8> mp;
            simdgroup_load(mp, tg_scores + kb * 8u, 32u);
            const int pc_v = tg_pc[kb * 8u + j];
            device const uchar *vc = (pc_v >= 0) ? (v_head + ulong(uint(pc_v)) * 144ul) : nullptr;
            #pragma unroll
            for (uint qb_i = 0u; qb_i < 2u; ++qb_i) {
                threadgroup float4 *dv = (threadgroup float4 *)(my_kv + j * 36u + k0_q4);
                if (vc != nullptr) {
                    device const uchar *blk = vc + (sg * 2u + qb_i) * 18u;
                    const float d = evq_half_load(blk);
                    const uchar4 q4 = uchar4(*(device const packed_uchar4 *)(blk + 2u + k0_q4));
                    dv[0] = (float4(q4 & uchar(0x0Fu)) - 8.0f) * d;
                    dv[4] = (float4(q4 >> 4u) - 8.0f) * d;
                } else {
                    dv[0] = float4(0.0f);
                    dv[4] = float4(0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint cc = 0u; cc < 4u; ++cc) {
                    simdgroup_matrix<float, 8, 8> mv;
                    simdgroup_load(mv, my_kv + cc * 8u, 36u);
                    simdgroup_multiply_accumulate(acc_o[qb_i * 4u + cc], mp, mv, acc_o[qb_i * 4u + cc]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (s_base + n_splits * 32u < n_sel_padded) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    device float *po_b = part_o_all + ulong(b) * ulong(args.part_o_stride);
    device float *ml_b = part_ml_all + ulong(b) * ulong(args.part_ml_stride);
    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        #pragma unroll
        for (uint cc = 0u; cc < 4u; ++cc) simdgroup_store(acc_o[h * 4u + cc], my_kv + cc * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 256u; idx += 32u) {
            const uint g = idx >> 5u, col = idx & 31u;
            po_b[ulong((h0 + g) * n_splits + sp) * 256ul + sg * 64u + h * 32u + col] = my_kv[idx];
        }
        if (h == 0u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0u && lane < 8u) {
        const uint p_idx = (h0 + lane) * n_splits + sp;
        ml_b[ulong(p_idx) * 2u + 0u] = tg_m[lane];
        ml_b[ulong(p_idx) * 2u + 1u] = tg_l[lane];
    }
}

template [[host_name("kernel_evon_qsa_gqa_grouped_s14k_5q")]] kernel void kernel_evon_qsa_gqa_grouped_s14k_5q_t<false>(
        constant EvonQsaAttnBatchArgs&, device const float*, device const float*,
        device const uchar*, device const uchar*, device const int*,
        device float*, device float*, device const uint*, uint2, uint2, uint, uint);
template [[host_name("kernel_evon_qsa_gqa_grouped_paged_s14k_5q")]] kernel void kernel_evon_qsa_gqa_grouped_s14k_5q_t<true>(
        constant EvonQsaAttnBatchArgs&, device const float*, device const float*,
        device const uchar*, device const uchar*, device const int*,
        device float*, device float*, device const uint*, uint2, uint2, uint, uint);

// ===========================================================================
// Stage 2C-5F: 256-bucket (8-bit) radix selvec_1tg (tpg=1024 + float4 loads).
// 2.77-3.97x faster across p=4K..64K, strictly 0 mismatches vs 1tg_fast!
// ===========================================================================
template <uint TPG>
inline void evq_selvec_r256_body(
        constant EvonQsaSelBatchArgs &args,
        device const float *scores_all,
        device int *out_sel_all,
        uint tg_id, uint tid, uint sg, uint lane,
        threadgroup uint *tg_sg_a, threadgroup uint *tg_sg_b,
        threadgroup atomic_uint *tg_hist,
        threadgroup uint &tg_pref, threadgroup uint &tg_rem,
        threadgroup uint &tg_emit_gt, threadgroup uint &tg_emit_eq,
        threadgroup uint &tg_base_gt, threadgroup uint &tg_base_eq) {
    constexpr uint N_SG = TPG / 32u;
    const uint b = tg_id;
    if (b >= args.n_tok) return;
    const uint seq_pos = args.seq_pos0 + b;
    const uint n_kv = seq_pos + 1u;
    const uint n_pool = n_kv / args.kpool;
    const uint n_top = min(args.n_top_pool, n_pool);
    const uint tail_start = n_pool * args.kpool;
    const uint tail_len = n_kv - tail_start;
    const uint n_sel_raw = n_top * args.kpool + tail_len;
    const uint n_sel_padded = ((n_sel_raw + 31u) / 32u) * 32u;

    device int *out_sel = out_sel_all + ulong(b) * ulong(args.sel_stride);
    if (n_pool <= n_top) {
        for (uint i = tid; i < n_sel_padded; i += TPG) out_sel[i] = (i < n_kv) ? int(i) : -1;
        return;
    }

    device const float *scores = scores_all + ulong(b) * ulong(args.score_stride);
    const uint pool_slots = n_top * args.kpool;
    for (uint i = pool_slots + tid; i < n_sel_padded; i += TPG) {
        const uint t_pos = i - pool_slots;
        out_sel[i] = (t_pos < tail_len) ? int(tail_start + t_pos) : -1;
    }

    const uint n_p4 = n_pool >> 2u;
    device const float4 *sc4 = (device const float4 *)scores;
    uint l_min = 0xFFFFFFFFu, l_max = 0u;
    for (uint p4 = tid; p4 < n_p4; p4 += TPG) {
        const float4 v = sc4[p4];
        const uint k0 = evq_score_key(v.x), k1 = evq_score_key(v.y), k2 = evq_score_key(v.z), k3 = evq_score_key(v.w);
        l_min = min(l_min, min(min(k0, k1), min(k2, k3)));
        l_max = max(l_max, max(max(k0, k1), max(k2, k3)));
    }
    const uint tail_p = n_p4 << 2u;
    if (tail_p + tid < n_pool) {
        const uint k = evq_score_key(scores[tail_p + tid]);
        l_min = min(l_min, k); l_max = max(l_max, k);
    }
    l_min = simd_min(l_min); l_max = simd_max(l_max);
    if (lane == 0u) { tg_sg_a[sg] = l_min; tg_sg_b[sg] = l_max; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint gmin = simd_min(lane < N_SG ? tg_sg_a[lane] : 0xFFFFFFFFu);
        const uint gmax = simd_max(lane < N_SG ? tg_sg_b[lane] : 0u);
        if (lane == 0u) { tg_sg_a[0] = gmin; tg_sg_b[0] = gmax; tg_pref = 0u; tg_rem = n_top; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g_min = tg_sg_a[0], g_max = tg_sg_b[0];
    uint thresh = g_min;
    if (g_min != g_max) {
        bool started = false;
        for (int shift = 24; shift >= 0; shift -= 8) {
            const uint byte_mask = 0xFFu << uint(shift);
            if (!started && ((g_min & byte_mask) == (g_max & byte_mask))) {
                if (tid == 0u) tg_pref |= (g_min & byte_mask);
                continue;
            }
            started = true;
            if (tid < 256u) atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint mask_hi = (shift == 24) ? 0u : (0xFFFFFFFFu << uint(shift + 8));
            const uint pref = tg_pref;
            for (uint p4 = tid; p4 < n_p4; p4 += TPG) {
                const float4 v = sc4[p4];
                const uint k0 = evq_score_key(v.x), k1 = evq_score_key(v.y), k2 = evq_score_key(v.z), k3 = evq_score_key(v.w);
                if ((k0 & mask_hi) == pref) atomic_fetch_add_explicit(&tg_hist[(k0 >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
                if ((k1 & mask_hi) == pref) atomic_fetch_add_explicit(&tg_hist[(k1 >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
                if ((k2 & mask_hi) == pref) atomic_fetch_add_explicit(&tg_hist[(k2 >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
                if ((k3 & mask_hi) == pref) atomic_fetch_add_explicit(&tg_hist[(k3 >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
            }
            if (tail_p + tid < n_pool) {
                const uint k = evq_score_key(scores[tail_p + tid]);
                if ((k & mask_hi) == pref) atomic_fetch_add_explicit(&tg_hist[(k >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint rem = tg_rem;
                bool found = false;
                for (int hi = 224; hi >= 0 && !found; hi -= 32) {
                    const uint c = atomic_load_explicit(&tg_hist[uint(hi) + (31u - lane)], memory_order_relaxed);
                    const uint inc = simd_prefix_inclusive_sum(c);
                    const uint grp_tot = simd_sum(c);
                    if (rem <= grp_tot) {
                        const uint m = uint(simd_vote::vote_t(simd_ballot(rem <= inc)));
                        const uint first = ctz(m);
                        const uint prev_sum = simd_shuffle(inc - c, first);
                        const uint next_pref = pref | ((uint(hi) + (31u - first)) << uint(shift));
                        if (lane == 0u) { tg_rem = rem - prev_sum; tg_pref = next_pref; }
                        found = true;
                    }
                    rem -= grp_tot;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        thresh = tg_pref;
    }

    uint cnt_gt = 0u;
    for (uint p4 = tid; p4 < n_p4; p4 += TPG) {
        const float4 v = sc4[p4];
        if (evq_score_key(v.x) > thresh) cnt_gt += 1u;
        if (evq_score_key(v.y) > thresh) cnt_gt += 1u;
        if (evq_score_key(v.z) > thresh) cnt_gt += 1u;
        if (evq_score_key(v.w) > thresh) cnt_gt += 1u;
    }
    if (tail_p + tid < n_pool && evq_score_key(scores[tail_p + tid]) > thresh) cnt_gt += 1u;
    cnt_gt = simd_sum(cnt_gt);
    if (lane == 0u) tg_sg_a[sg] = cnt_gt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint tot = simd_sum(lane < N_SG ? tg_sg_a[lane] : 0u);
        if (lane == 0u) { tg_emit_gt = 0u; tg_emit_eq = tot; tg_sg_b[0] = tot; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_gt = tg_sg_b[0];

    for (uint chunk = 0u; chunk < n_pool; chunk += TPG) {
        if (tg_emit_gt >= total_gt && tg_emit_eq >= n_top) break;
        const uint p = chunk + tid;
        uint m_gt = 0u, m_eq = 0u;
        if (p < n_pool) {
            const uint k = evq_score_key(scores[p]);
            if (k > thresh) m_gt = 1u;
            else if (k == thresh && tg_emit_eq < n_top) m_eq = 1u;
        }
        const uint ex_gt = simd_prefix_exclusive_sum(m_gt), sm_gt = simd_sum(m_gt);
        const uint ex_eq = simd_prefix_exclusive_sum(m_eq), sm_eq = simd_sum(m_eq);
        if (lane == 0u) { tg_sg_a[sg] = sm_gt; tg_sg_b[sg] = sm_eq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { tg_base_gt = tg_emit_gt; tg_base_eq = tg_emit_eq; }
        if (sg == 0u) {
            const uint vg = (lane < N_SG) ? tg_sg_a[lane] : 0u;
            const uint eg = simd_prefix_exclusive_sum(vg), tg_tot = simd_sum(vg);
            if (lane < N_SG) tg_sg_a[lane] = eg;
            if (lane == 0u) tg_emit_gt += tg_tot;
        } else if (sg == 1u) {
            const uint ve = (lane < N_SG) ? tg_sg_b[lane] : 0u;
            const uint ee = simd_prefix_exclusive_sum(ve), te_tot = simd_sum(ve);
            if (lane < N_SG) tg_sg_b[lane] = ee;
            if (lane == 0u) tg_emit_eq += te_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_gt != 0u) {
            const uint slot = tg_base_gt + tg_sg_a[sg] + ex_gt;
            if (slot < n_top) {
                const uint base_tok = p * args.kpool;
                for (uint j = 0u; j < args.kpool; ++j) out_sel[slot * args.kpool + j] = int(base_tok + j);
            }
        } else if (m_eq != 0u) {
            const uint slot = tg_base_eq + tg_sg_b[sg] + ex_eq;
            if (slot < n_top) {
                const uint base_tok = p * args.kpool;
                for (uint j = 0u; j < args.kpool; ++j) out_sel[slot * args.kpool + j] = int(base_tok + j);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_evon_qsa_selvec_top512_1tg_r256_t1024(
        constant EvonQsaSelBatchArgs &args [[buffer(0)]],
        device const float *scores_all     [[buffer(1)]],
        device int *out_sel_all            [[buffer(2)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_sg_a[32]; threadgroup uint tg_sg_b[32]; threadgroup atomic_uint tg_hist[256];
    threadgroup uint tg_pref, tg_rem, tg_emit_gt, tg_emit_eq, tg_base_gt, tg_base_eq;
    evq_selvec_r256_body<1024u>(args, scores_all, out_sel_all, tg_id, tid, sg, lane,
        tg_sg_a, tg_sg_b, tg_hist, tg_pref, tg_rem, tg_emit_gt, tg_emit_eq, tg_base_gt, tg_base_eq);
}

// ===========================================================================
// Stage 2C-5J: Strictly 0.000e0 bit-exact 3-kernel parallel PLE gate+conv
//   Replaces serial grid=(4,1,1) ple_gate_conv_batch (0.928 ms @ B=32) with:
//     K1 ple_prep_2d      : (hc_mult, n_tok, 1) x (256, 1, 1) -> 128 TGs
//     K2 ple_conv_only_32tg: (hc_mult, 8, 1)    x (256, 1, 1) -> 32 TGs, 0 TG barriers, reg-window st[9]
//     K3 ple_hcnorm_2d    : (hc_mult, n_tok, 1) x (256, 1, 1) -> 128 TGs
//   Total @ B=32: 0.928 -> 0.037 ms (25.1x speedup), diff_bits=0 on rhc/xn/state/snap!
//   Note: K1 writes per-(s,bo) scalar (gate_s, inv_g) into key_batch[bo*hc_dim + s*n_embd + 0..1]
//   after steps 1-2 finish reading key_batch (0 extra buffers, disjoint across slots/runs).
// ===========================================================================
kernel void kernel_evon_ple_prep_2d(
        constant EvonPleGateConvBatchArgs &args [[buffer(0)]],
        device float *key_batch                 [[buffer(1)]],
        device const float *val_batch           [[buffer(2)]],
        device const float *norm_key_w          [[buffer(3)]],
        device const float *norm_query_w        [[buffer(4)]],
        device const float *res_hc_batch        [[buffer(5)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint s = tg.x;
    const uint b = tg.y;
    const uint n_embd = args.n_embd;
    const uint hc_dim = n_embd * args.hc_mult;
    const uint base = s * n_embd;
    const uint bo = args.batch_offset + b;
    device float *key_in = key_batch + ulong(bo) * ulong(hc_dim) + base;
    device const float *val_in = val_batch + ulong(bo) * ulong(n_embd);
    device const float *res_hc = res_hc_batch + ulong(bo) * ulong(hc_dim) + base;
    threadgroup float tg_red[16];
    threadgroup float tg_s[4];

    float k_sq = 0.0f, q_sq = 0.0f;
    for (uint j = tid; j < n_embd; j += 256u) {
        const float kv = key_in[j];
        const float qv = res_hc[j];
        k_sq = fma(kv, kv, k_sq);
        q_sq = fma(qv, qv, q_sq);
    }
    k_sq = simd_sum(k_sq);
    q_sq = simd_sum(q_sq);
    if (lane == 0u) { tg_red[sg] = k_sq; tg_red[8u + sg] = q_sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tk = simd_sum(lane < 8u ? tg_red[lane] : 0.0f);
        const float tq = simd_sum(lane < 8u ? tg_red[8u + lane] : 0.0f);
        if (lane == 0u) {
            tg_s[0] = 1.0f / sqrt(tk / float(n_embd) + args.rms_eps);
            tg_s[1] = 1.0f / sqrt(tq / float(n_embd) + args.rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_k = tg_s[0];
    const float inv_q = tg_s[1];
    float dot_acc = 0.0f;
    for (uint j = tid; j < n_embd; j += 256u) {
        const float kn = (key_in[j] * inv_k) * norm_key_w[base + j];
        const float qn = (res_hc[j] * inv_q) * norm_query_w[base + j];
        dot_acc = fma(kn, qn, dot_acc);
    }
    dot_acc = simd_sum(dot_acc);
    if (lane == 0u) tg_red[sg] = dot_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float td = simd_sum(lane < 8u ? tg_red[lane] : 0.0f) / sqrt(float(n_embd));
        if (lane == 0u) {
            const float sgn = (td > 0.0f) ? 1.0f : ((td < 0.0f) ? -1.0f : 0.0f);
            tg_s[2] = evq_sigmoid(sgn * sqrt(max(fabs(td), 1.0e-6f)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gate_s = tg_s[2];
    float g_sq = 0.0f;
    for (uint j = tid; j < n_embd; j += 256u) {
        const float gv = val_in[j] * gate_s;
        g_sq = fma(gv, gv, g_sq);
    }
    g_sq = simd_sum(g_sq);
    if (lane == 0u) tg_red[sg] = g_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tg_val = simd_sum(lane < 8u ? tg_red[lane] : 0.0f);
        if (lane == 0u) {
            key_in[0] = gate_s;
            key_in[1] = 1.0f / sqrt(tg_val / float(n_embd) + args.rms_eps);
        }
    }
}

kernel void kernel_evon_ple_conv_only_32tg(
        constant EvonPleGateConvBatchArgs &args [[buffer(0)]],
        device const float *stats_key           [[buffer(1)]],
        device const float *val_batch           [[buffer(2)]],
        device const float *norm_conv_w         [[buffer(3)]],
        device const uchar *conv1d_f16          [[buffer(4)]],
        device float *ple_conv_state            [[buffer(5)]],
        device float *res_hc_batch              [[buffer(6)]],
        device float *ple_conv_snap             [[buffer(7)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]]) {
    const uint s = tg.x;
    const uint j = tg.y * 256u + tid;
    const uint n_embd = args.n_embd;
    if (j >= n_embd) return;
    const uint hc_dim = n_embd * args.hc_mult;
    const uint base = s * n_embd;
    const uint c = base + j;
    constexpr uint hist = 9u;
    const float ncw = norm_conv_w[c];
    device const half *wp = (device const half *)(conv1d_f16 + ulong(c) * 8ul);
    const float4 wc = float4(float(wp[0]), float(wp[1]), float(wp[2]), float(wp[3]));
    float st[9];
    #pragma unroll
    for (uint t = 0u; t < hist; ++t) {
        st[t] = ple_conv_state[ulong(t) * ulong(hc_dim) + ulong(c)];
    }
    for (uint b = 0u; b < args.n_tok; ++b) {
        const uint bo = args.batch_offset + b;
        const float gate_s = stats_key[ulong(bo) * ulong(hc_dim) + base];
        const float inv_g = stats_key[ulong(bo) * ulong(hc_dim) + base + 1u];
        const float gv = fma(val_batch[ulong(bo) * ulong(n_embd) + j], gate_s, 0.0f);
        const float ng = fma(fma(gv, inv_g, 0.0f), ncw, 0.0f);
        float acc = 0.0f;
        acc = fma(wc.x, st[0], acc);
        acc = fma(wc.y, st[3], acc);
        acc = fma(wc.z, st[6], acc);
        acc = fma(wc.w, ng, acc);
        const float co = evq_silu(acc);
        #pragma unroll
        for (uint t = 0u; t + 1u < hist; ++t) {
            st[t] = st[t + 1u];
        }
        st[hist - 1u] = ng;
        if (b < args.n_snaps) {
            #pragma unroll
            for (uint t = 0u; t < hist; ++t) {
                ple_conv_snap[(ulong(b) * ulong(hist) + ulong(t)) * ulong(hc_dim) + ulong(c)] = st[t];
            }
        }
        const ulong r_idx = ulong(bo) * ulong(hc_dim) + ulong(c);
        const float rg = res_hc_batch[r_idx] + gv;
        res_hc_batch[r_idx] = rg + co;
    }
    #pragma unroll
    for (uint t = 0u; t < hist; ++t) {
        ple_conv_state[ulong(t) * ulong(hc_dim) + ulong(c)] = st[t];
    }
}

kernel void kernel_evon_ple_hcnorm_2d(
        constant EvonPleGateConvBatchArgs &args [[buffer(0)]],
        device const float *next_hc_norm_w      [[buffer(1)]],
        device const float *res_hc_batch        [[buffer(2)]],
        device float *xn_batch                  [[buffer(3)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint s = tg.x;
    const uint b = tg.y;
    const uint n_embd = args.n_embd;
    const uint hc_dim = n_embd * args.hc_mult;
    const uint base = s * n_embd;
    const uint bo = args.batch_offset + b;
    device const float *res_hc = res_hc_batch + ulong(bo) * ulong(hc_dim) + base;
    device float *xn = xn_batch + ulong(bo) * ulong(hc_dim) + base;
    threadgroup float tg_red[8];
    threadgroup float tg_r[1];
    float r_sq = 0.0f;
    for (uint j = tid; j < n_embd; j += 256u) {
        const float rv = res_hc[j];
        r_sq = fma(rv, rv, r_sq);
    }
    r_sq = simd_sum(r_sq);
    if (lane == 0u) tg_red[sg] = r_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tr = simd_sum(lane < 8u ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_r[0] = 1.0f / sqrt(tr / float(n_embd) + args.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_r = tg_r[0];
    for (uint j = tid; j < n_embd; j += 256u) {
        xn[j] = (res_hc[j] * inv_r) * next_hc_norm_w[base + j];
    }
}

