#include <metal_stdlib>
using namespace metal;

// ===========================================================================
// Stage 2C-3B: Unified Multi-Token Batched Kernels (1 <= n_tok <= 8)
//   - Row-major activation layout: [n_tok, stride]
//   - Loads quantized weights ONCE per block across the token batch (B=1..8)
//   - Zero threadgroup staging overflow / zero register spill target (STKL=0)
//   - Covers both Target 40L (Q8_0/Q4_K/Q5_K/BF16/F32) and blk.40 MTP (Q4_K/BF16/F32)
// ===========================================================================

constant int8_t EVB_IQ4_NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline float evb_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float evb_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float evb_half_load(device const uchar *p) {
    return float(*(device const half *)p);
}

inline float evb_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

// ---------------------------------------------------------------------------
// Argument structs (16-byte aligned, matched identically in batch.rs)
// ---------------------------------------------------------------------------
struct EvbTokEmbdArgs {
    uint n_tok;
    uint n_embd;
    uint hc_mult;
    uint fuse_hc_norm;
    float rms_eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct EvbHcNormArgs {
    uint n_tok;
    uint n_embd;
    uint hc_mult;
    uint save_h_out;
    uint skip_norm;
    float rms_eps;
    uint _pad0;
    uint _pad1;
};

struct EvbHcDownArgs {
    uint n_tok;
    uint hc_dim;
    uint n_lo;
    uint hc_mult;
    uint has_inject;
    float inv_hc;
    uint _pad0;
    uint _pad1;
};

struct EvbHcUpArgs {
    uint n_tok;
    uint n_embd;
    uint hc_mult;
    uint hc_lr;
    float inv_hc;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct EvbMmArgs {
    uint n_tok;
    uint k;
    uint n;
    uint _pad;
};

struct EvbGdnConvArgs {
    uint n_tok;
    uint conv_dim;
    uint qkvz_stride;
    uint n_snaps;
    uint snap_stride;
    uint layer_conv_off;
    uint _pad0;
    uint _pad1;
};

struct EvbGdnSsmArgs {
    uint n_tok;
    uint n_k_heads;
    uint n_v_heads;
    uint head_dim;
    uint n_snaps;
    uint snap_stride;
    uint layer_ssm_off;
    float eps;
};

struct EvbGdnEvdnArgs {
    uint n_tok;
    uint qkvz_stride;
    float eps;
    uint _pad;
};

struct EvbRouterShexpArgs {
    uint n_tok;
    uint n_embd;
    uint n_expert;
    uint n_ff_shexp;
};

struct EvbRouteTop8Args {
    uint n_tok;
    uint n_expert;
    uint top_k;
    uint _pad;
};

struct EvbMtpEhArgs {
    uint n_tok;
    uint n_embd;
    uint hc_mult;
    float rms_eps;
};

struct EvbArgmaxArgs {
    uint n_tok;
    uint n_vocab;
    uint _pad0;
    uint _pad1;
};

// ---------------------------------------------------------------------------
// 1. Batched IQ4_NL Token Embedding + 4-Stream HC Init + fused blk.0 norm
//    Grid: (64, n_tok, 1) x (128, 1, 1) -> 1 block/thread? No, 1024-wide norm
//    Use Grid: (1, n_tok, 1) x (256, 1, 1) for exact single-TG reduction!
//    Actually, let's do Grid: (1, n_tok, 1) x (256, 1, 1): 64 blocks / 256 threads.
// ---------------------------------------------------------------------------
kernel void kernel_evon_token_embd_batch(
        constant EvbTokEmbdArgs &args [[buffer(0)]],
        device const uint *token_ids  [[buffer(1)]],
        device const uchar *tok_embd  [[buffer(2)]],
        device const float *hc_norm_w [[buffer(3)]],
        device float *res_hc_out      [[buffer(4)]],
        device float *xn_out          [[buffer(5)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint2 tpg2  [[threads_per_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint tid = tid2.x;
    const uint tpg = tpg2.x;
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint n_embd = args.n_embd;
    const uint nb = n_embd >> 5u;
    const ulong row_bytes = ulong(nb) * 18ul;
    const uint token_id = token_ids[b];
    device const uchar *row = tok_embd + ulong(token_id) * row_bytes;

    threadgroup float tg_emb[2048];
    threadgroup float tg_red[32];
    threadgroup float tg_inv;

    float sum_sq = 0.0f;
    for (uint ib = tid; ib < nb; ib += tpg) {
        device const uchar *blk = row + ulong(ib) * 18ul;
        const float d = evb_half_load(blk);
        const uint base = ib << 5u;
        for (uint j = 0u; j < 16u; ++j) {
            const uchar byte_v = blk[2u + j];
            const float v0 = d * float(EVB_IQ4_NL[byte_v & 0x0Fu]);
            const float v1 = d * float(EVB_IQ4_NL[byte_v >> 4u]);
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
    const uint hc_dim = n_embd * args.hc_mult;
    device float *res_b = res_hc_out + ulong(b) * ulong(hc_dim);
    device float *xn_b = xn_out + ulong(b) * ulong(hc_dim);
    for (uint s = 0u; s < args.hc_mult; ++s) {
        const uint base = s * n_embd;
        for (uint j = tid; j < n_embd; j += tpg) {
            const float v = tg_emb[j];
            res_b[base + j] = v;
            if (args.fuse_hc_norm != 0u) {
                xn_b[base + j] = (v * inv_rms) * hc_norm_w[base + j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Grouped HC RMSNorm & Fused HC_POST + save_h_out + RMSNorm(next)
//    Grid: (hc_mult=4, n_tok, 1) x (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void kernel_evon_hc_norm_batch(
        constant EvbHcNormArgs &args [[buffer(0)]],
        device const float *res_hc   [[buffer(1)]],
        device const float *w_norm   [[buffer(2)]],
        device float *xn_out         [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint2 tpg2  [[threads_per_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint tid = tid2.x;
    const uint tpg = tpg2.x;
    const uint s = tg_id.x;
    const uint b = tg_id.y;
    if (s >= args.hc_mult || b >= args.n_tok) return;
    const uint n_embd = args.n_embd;
    const uint hc_dim = n_embd * args.hc_mult;
    const uint base = s * n_embd;
    device const float *src = res_hc + ulong(b) * ulong(hc_dim) + base;
    device float *dst = xn_out + ulong(b) * ulong(hc_dim) + base;
    const uint n_sg = tpg >> 5u;
    threadgroup float tg_red[32];
    threadgroup float tg_inv;

    float sq = 0.0f;
    for (uint j = tid; j < n_embd; j += tpg) {
        const float v = src[j];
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
        dst[j] = (src[j] * inv_rms) * w_norm[base + j];
    }
}

kernel void kernel_evon_hc_post_norm_batch(
        constant EvbHcNormArgs &args [[buffer(0)]],
        device float *res_hc         [[buffer(1)]],
        device const float *blk_out  [[buffer(2)]],
        device const float *inj      [[buffer(3)]],
        device const float *w_norm   [[buffer(4)]],
        device float *xn_out         [[buffer(5)]],
        device float *h_out          [[buffer(6)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint2 tpg2  [[threads_per_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint tid = tid2.x;
    const uint tpg = tpg2.x;
    const uint s = tg_id.x;
    const uint b = tg_id.y;
    if (s >= args.hc_mult || b >= args.n_tok) return;
    const uint n_embd = args.n_embd;
    const uint hc_dim = n_embd * args.hc_mult;
    const uint base = s * n_embd;
    const float g = inj[ulong(b) * ulong(args.hc_mult) + s];
    device float *res_b = res_hc + ulong(b) * ulong(hc_dim) + base;
    device const float *bo_b = blk_out + ulong(b) * ulong(n_embd);
    device float *h_b = (args.save_h_out != 0u) ? (h_out + ulong(b) * ulong(hc_dim) + base) : res_b;
    const uint n_sg = tpg >> 5u;
    threadgroup float tg_red[32];
    threadgroup float tg_inv;

    float sq = 0.0f;
    for (uint j = tid; j < n_embd; j += tpg) {
        const float v = fma(g, bo_b[j], res_b[j]);
        res_b[j] = v;
        if (args.save_h_out != 0u) h_b[j] = v;
        sq = fma(v, v, sq);
    }
    if (args.skip_norm != 0u) return;

    sq = simd_sum(sq);
    if (lane == 0u) tg_red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum(lane < n_sg ? tg_red[lane] : 0.0f);
        if (lane == 0u) tg_inv = 1.0f / sqrt(tot / float(n_embd) + args.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_inv;
    device float *xn_b = xn_out + ulong(b) * ulong(hc_dim) + base;
    for (uint j = tid; j < n_embd; j += tpg) {
        xn_b[j] = (res_b[j] * inv_rms) * w_norm[base + j];
    }
}

// ---------------------------------------------------------------------------
// 3. Shared low-register Q8_0 / Q4_K / Q5_K / BF16 weight-reusing GEMM helpers
// ---------------------------------------------------------------------------
template <uint BT>
inline void evb_q8_0_row_acc_bt(
        device const uchar *w_row,
        device const float *x,
        uint k,
        uint n_tok,
        uint lane,
        thread float (&acc)[BT]) {
    const uint nb = k >> 5u;
    const uint ix = lane >> 3u;
    const uint il = lane & 7u;
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) acc[b] = 0.0f;

    device const uchar *blk = w_row + ulong(ix) * 34ul;
    const uint x_lane = il << 2u;
    for (uint ib = ix; ib < nb; ib += 4u) {
        const float d = evb_half_load(blk);
        const float4 qw = float4(char4(*(device const packed_char4 *)(blk + 2u + x_lane))) * d;
        blk += 4u * 34u;
        const uint x_off = (ib << 5u) + x_lane;
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) {
            if (b < n_tok) {
                const float4 xv = *(device const float4 *)(x + ulong(b) * ulong(k) + x_off);
                acc[b] = fma(dot(qw, xv), 1.0f, acc[b]);
            }
        }
    }
}

inline void evb_q8_0_row_acc_b8(
        device const uchar *w_row,
        device const float *x,
        uint k,
        uint n_tok,
        uint lane,
        thread float (&acc)[8]) {
    evb_q8_0_row_acc_bt<8u>(w_row, x, k, n_tok, lane, acc);
}

inline void evb_q4_k_block_unpack(
        device const uchar *blk,
        uint sc_lane_off,
        uint qs_lane_off,
        thread float2 &dm,
        thread float4 &d_vec,
        thread float4 &m_vec,
        thread ushort4 &q1,
        thread ushort4 &q2) {
    constexpr ushort kmask1 = 0x3f3fu;
    constexpr ushort kmask2 = 0x0f0fu;
    constexpr ushort kmask3 = 0xc0c0u;
    dm = float2(*(device const half2 *)blk);
    device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
    const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
    const ushort sc16_0 = s0 & kmask1;
    const ushort sc16_1 = s2 & kmask1;
    const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
    const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
    d_vec = float4(
        float(sc16_0 & 0xFFu),
        float(sc16_0 >> 8u) * (1.0f / 16.0f),
        float(sc16_2 & 0xFFu),
        float(sc16_2 >> 8u) * (1.0f / 16.0f));
    m_vec = float4(
        float(sc16_1 & 0xFFu),
        float(sc16_1 >> 8u),
        float(sc16_3 & 0xFFu),
        float(sc16_3 >> 8u));
    q1 = *(device const ushort4 *)(blk + qs_lane_off);
    q2 = *(device const ushort4 *)(blk + qs_lane_off + 64u);
}

inline float evb_q4_k_dot_x(
        device const float *y4,
        float2 dm,
        float4 d_vec,
        float4 m_vec,
        ushort4 q1,
        ushort4 q2) {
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
    const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), float4(q1 & 0x000Fu));
    const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), float4(q1 & 0x0F00u));
    const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), float4(q1 & 0x00F0u));
    const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), float4(q1 & 0xF000u));
    const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), float4(q2 & 0x000Fu));
    const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), float4(q2 & 0x0F00u));
    const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), float4(q2 & 0x00F0u));
    const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), float4(q2 & 0xF000u));
    const float pos = fma(d_vec.x, fma(a11, 1.0f / 256.0f, a10),
                      fma(d_vec.y, fma(a13, 1.0f / 256.0f, a12),
                      fma(d_vec.z, fma(a21, 1.0f / 256.0f, a20),
                          d_vec.w * fma(a23, 1.0f / 256.0f, a22))));
    const float neg = dot(float4(sy0, sy1, sy2, sy3), m_vec);
    return fma(dm.x, pos, -dm.y * neg);
}

template <uint BT>
inline void evb_q4_k_row_acc_bt(
        device const uchar *w_row,
        device const float *x,
        uint k,
        uint n_tok,
        uint lane,
        thread float (&acc)[BT]) {
    const uint nb = k >> 8u;
    const uint ix = lane >> 3u;
    const uint it = lane & 7u;
    const uint iq = it >> 2u;
    const uint ir = it & 3u;
    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qs_lane_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) acc[b] = 0.0f;

    device const uchar *blk = w_row + ulong(ix) * 144ul;
    for (uint ib = ix; ib < nb; ib += 4u) {
        float2 dm;
        float4 d_vec, m_vec;
        ushort4 q1, q2;
        evb_q4_k_block_unpack(blk, sc_lane_off, qs_lane_off, dm, d_vec, m_vec, q1, q2);
        blk += 4u * 144u;
        const float4 w10 = float4(q1 & 0x000Fu);
        const float4 w11 = float4(q1 & 0x0F00u);
        const float4 w12 = float4(q1 & 0x00F0u);
        const float4 w13 = float4(q1 & 0xF000u);
        const float4 w20 = float4(q2 & 0x000Fu);
        const float4 w21 = float4(q2 & 0x0F00u);
        const float4 w22 = float4(q2 & 0x00F0u);
        const float4 w23 = float4(q2 & 0xF000u);
        const uint x_off = (ib << 8u) + y_lane_off;
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) {
            if (b < n_tok) {
                device const float *y4 = x + ulong(b) * ulong(k) + x_off;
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
                const float pos = fma(d_vec.x, fma(a11, 1.0f / 256.0f, a10),
                                  fma(d_vec.y, fma(a13, 1.0f / 256.0f, a12),
                                  fma(d_vec.z, fma(a21, 1.0f / 256.0f, a20),
                                      d_vec.w * fma(a23, 1.0f / 256.0f, a22))));
                const float neg = dot(float4(sy0, sy1, sy2, sy3), m_vec);
                acc[b] = fma(dm.x, pos, fma(-dm.y, neg, acc[b]));
            }
        }
    }
}

inline void evb_q4_k_row_acc_b8(
        device const uchar *w_row,
        device const float *x,
        uint k,
        uint n_tok,
        uint lane,
        thread float (&acc)[8]) {
    evb_q4_k_row_acc_bt<8u>(w_row, x, k, n_tok, lane, acc);
}

// ---------------------------------------------------------------------------
// 4. Batched split-K HC down (Q8_0 target / Q4_K MTP)
//    Grid: (total_n, 1, 1) x (256, 1, 1) -> 1 row/TG, 8 sgs split K
// ---------------------------------------------------------------------------
template <uint BT>
kernel void kernel_evon_hc_down_q8_0_batch_t(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row = tg_id;
    if (row >= total_n) return;
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong row_bytes = ulong(nb) * 34ul;
    const uint ix = lane >> 3u;
    const uint il = lane & 7u;
    const uint x_lane = il << 2u;

    float acc[BT];
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) acc[b] = 0.0f;
    device const uchar *blk = w + ulong(row) * row_bytes + ulong(sg * 4u + ix) * 34ul;
    for (uint ib = sg * 4u + ix; ib < nb; ib += 32u) {
        const float d = evb_half_load(blk);
        const float4 qw = float4(char4(*(device const packed_char4 *)(blk + 2u + x_lane))) * d;
        blk += 32u * 34u;
        const uint x_off = (ib << 5u) + x_lane;
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) {
            if (b < args.n_tok) {
                const float4 xv = *(device const float4 *)(xn + ulong(b) * ulong(k) + x_off);
                acc[b] = fma(dot(qw, xv), 1.0f, acc[b]);
            }
        }
    }
    threadgroup float tg_red[8u * BT];
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        const float s = simd_sum(acc[b]);
        if (lane == 0u) tg_red[sg * BT + b] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) {
            if (b < args.n_tok) {
                const float tot = simd_sum(lane < 8u ? tg_red[lane * BT + b] : 0.0f);
                if (lane == 0u) {
                    const float u = tot * args.inv_hc;
                    if (row < args.n_lo) {
                        lo_out[ulong(b) * ulong(args.n_lo) + row] = evb_silu(u);
                    } else {
                        inj_out[ulong(b) * ulong(args.hc_mult) + (row - args.n_lo)] = 2.0f * evb_sigmoid(u);
                    }
                }
            }
        }
    }
}

template [[host_name("kernel_evon_hc_down_q8_0_batch_b1")]] kernel void kernel_evon_hc_down_q8_0_batch_t<1u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_batch_b2")]] kernel void kernel_evon_hc_down_q8_0_batch_t<2u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_batch_b3")]] kernel void kernel_evon_hc_down_q8_0_batch_t<3u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_batch_b4")]] kernel void kernel_evon_hc_down_q8_0_batch_t<4u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_batch_b8")]] kernel void kernel_evon_hc_down_q8_0_batch_t<8u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint);

// Split-K=4 8x8 hardware MMA HC down (Q8_0, exact FP32, zero threadgroup_barrier in K loop)
// Grid: (ceil(total_n / 8), 1, 1) x (128, 1, 1) | 9 KiB SRAM
kernel void kernel_evon_hc_down_q8_0_mma_b8(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint tg   [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg * 8u;
    if (row_base >= total_n) return;
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup float tg_w[4u * 8u * 32u];   // 4 KiB
    threadgroup float tg_x[4u * 32u * 8u];   // 4 KiB
    threadgroup float tg_out[4u * 8u * 8u];  // 1 KiB (total 9 KiB)

    const uint wr = lane >> 2u;              // 0..7 row
    const uint wc = (lane & 3u) << 3u;       // 0, 8, 16, 24 col
    const uint row = min(row_base + wr, total_n - 1u);
    const bool valid_r = (row_base + wr) < total_n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint x_k = lane >> 2u;             // 0..7
    const uint x_b = (lane & 3u) << 1u;      // 0, 2, 4, 6

    threadgroup float *my_w = tg_w + sg * 256u;
    threadgroup float *my_x = tg_x + sg * 256u;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = sg; ib < nb; ib += 4u) {
        if (valid_r) {
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = evb_half_load(blk);
            const float4 q0 = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
            const float4 q1 = float4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * d;
            threadgroup float4 *dst4 = (threadgroup float4 *)(my_w + wr * 32u + wc);
            dst4[0] = q0;
            dst4[1] = q1;
        } else {
            threadgroup float4 *dst4 = (threadgroup float4 *)(my_w + wr * 32u + wc);
            dst4[0] = float4(0.0f);
            dst4[1] = float4(0.0f);
        }
        const uint k_base = ib << 5u;
        #pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
            const uint bb = x_b + t;
            if (bb < args.n_tok) {
                device const float *xp = xn + ulong(bb) * ulong(k) + k_base + x_k;
                my_x[(x_k +  0u) * 8u + bb] = xp[ 0u];
                my_x[(x_k +  8u) * 8u + bb] = xp[ 8u];
                my_x[(x_k + 16u) * 8u + bb] = xp[16u];
                my_x[(x_k + 24u) * 8u + bb] = xp[24u];
            } else {
                my_x[(x_k +  0u) * 8u + bb] = 0.0f;
                my_x[(x_k +  8u) * 8u + bb] = 0.0f;
                my_x[(x_k + 16u) * 8u + bb] = 0.0f;
                my_x[(x_k + 24u) * 8u + bb] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, my_w + ks, 32u);
            simdgroup_load(mx, my_x + ks * 8u, 8u);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, tg_out + sg * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint rr = tid >> 3u;
        const uint bb = tid & 7u;
        const uint out_r = row_base + rr;
        if (bb < args.n_tok && out_r < total_n) {
            const float tot = tg_out[tid] + tg_out[64u + tid] + tg_out[128u + tid] + tg_out[192u + tid];
            const float u = tot * args.inv_hc;
            if (out_r < args.n_lo) {
                lo_out[ulong(bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            } else {
                inj_out[ulong(bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
            }
        }
    }
}


kernel void kernel_evon_hc_down_q4_k_batch(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row = tg_id.x;
    const uint b0 = tg_id.y * 8u;
    if (row >= total_n || b0 >= args.n_tok) return;
    const uint rem = min(8u, args.n_tok - b0);
    const uint k = args.hc_dim;
    const uint nb = k >> 8u;
    const ulong row_bytes = ulong(nb) * 144ul;
    const uint ix = lane >> 3u;
    const uint it = lane & 7u;
    const uint iq = it >> 2u;
    const uint ir = it & 3u;
    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qs_lane_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint ib_start = sg * 4u + ix;
    if (ib_start < nb) {
        device const uchar *blk = w + ulong(row) * row_bytes + ulong(ib_start) * 144ul;
        for (uint ib = ib_start; ib < nb; ib += 32u) {
            float2 dm;
            float4 d_vec, m_vec;
            ushort4 q1, q2;
            evb_q4_k_block_unpack(blk, sc_lane_off, qs_lane_off, dm, d_vec, m_vec, q1, q2);
            blk += 32u * 144u;
            const uint x_off = (ib << 8u) + y_lane_off;
            for (uint b = 0u; b < rem; ++b) {
                acc[b] += evb_q4_k_dot_x(xn + ulong(b0 + b) * ulong(k) + x_off, dm, d_vec, m_vec, q1, q2);
            }
        }
    }
    threadgroup float tg_red[64];
    for (uint b = 0u; b < rem; ++b) {
        const float s = simd_sum(acc[b]);
        if (lane == 0u) tg_red[sg * 8u + b] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint b = 0u; b < rem; ++b) {
            const float tot = simd_sum(lane < 8u ? tg_red[lane * 8u + b] : 0.0f);
            if (lane == 0u) {
                const float u = tot * args.inv_hc;
                if (row < args.n_lo) {
                    lo_out[ulong(b0 + b) * ulong(args.n_lo) + row] = evb_silu(u);
                } else {
                    inj_out[ulong(b0 + b) * ulong(args.hc_mult) + (row - args.n_lo)] = 2.0f * evb_sigmoid(u);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Batched HC up_mix (Q4_K for layers 0..40, Q8_0 for output_hc)
//    Grid: (ceil(n_embd/4) = 512, 1, 1) x (128, 1, 1) -> 1 dim/sg
// ---------------------------------------------------------------------------
kernel void kernel_evon_hc_up_mix_q4_k_batch(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint i = tg_id * 4u + sg;
    if (i >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;

    const uint it = lane & 7u;
    const uint iq_b = it >> 2u;
    const uint ir_b = it & 3u;
    const uint s = lane >> 3u; // 0..3 stream per quarter-warp
    const uint y_lane_off = (iq_b << 6u) + (ir_b << 3u);
    const uint qs_lane_off = 16u + (iq_b << 5u) + (ir_b << 3u);
    const uint sc_lane_off = 4u + (iq_b << 1u);

    const uint row = s * args.n_embd + i;
    device const uchar *blk = w_up + ulong(row) * 144ul;
    float2 dm;
    float4 d_vec, m_vec;
    ushort4 q1, q2;
    evb_q4_k_block_unpack(blk, sc_lane_off, qs_lane_off, dm, d_vec, m_vec, q1, q2);

    const uint hc_dim = args.n_embd * 4u;
    for (uint b = 0u; b < args.n_tok; ++b) {
        float g_part = evb_q4_k_dot_x(lo + ulong(b) * 256ul + y_lane_off, dm, d_vec, m_vec, q1, q2);
        g_part += simd_shuffle_xor(g_part, 4u);
        g_part += simd_shuffle_xor(g_part, 2u);
        g_part += simd_shuffle_xor(g_part, 1u);
        float contrib = 0.0f;
        if (it == 0u) {
            contrib = xn[ulong(b) * ulong(hc_dim) + row] * evb_sigmoid(g_part);
        }
        const float mixed = simd_sum(contrib);
        if (lane == 0u) {
            mixed_out[ulong(b) * ulong(args.n_embd) + i] = mixed * args.inv_hc;
        }
    }
}

kernel void kernel_evon_output_hc_up_mix_q8_0_batch(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint i = tg_id * 4u + sg;
    if (i >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;

    const uint s = lane >> 3u;
    const uint il = lane & 7u;
    const uint row = s * args.n_embd + i;
    const ulong row_bytes = 8ul * 34ul;
    const uint x_lane = il << 2u;
    const uint hc_dim = args.n_embd * 4u;

    // 8 Q8_0 blocks per 256-dim row; each quarter-warp handles 1 stream sequentially (8 loads)
    device const uchar *w_row = w_up + ulong(row) * row_bytes;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ib = 0u; ib < 8u; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 34ul;
        const float d = evb_half_load(blk);
        const float4 qw = float4(char4(*(device const packed_char4 *)(blk + 2u + x_lane))) * d;
        const uint lo_off = (ib << 5u) + x_lane;
        for (uint b = 0u; b < args.n_tok; ++b) {
            const float4 lv = *(device const float4 *)(lo + ulong(b) * 256ul + lo_off);
            acc[b] = fma(dot(qw, lv), 1.0f, acc[b]);
        }
    }
    for (uint b = 0u; b < args.n_tok; ++b) {
        float g_part = acc[b];
        g_part += simd_shuffle_xor(g_part, 4u);
        g_part += simd_shuffle_xor(g_part, 2u);
        g_part += simd_shuffle_xor(g_part, 1u);
        float contrib = 0.0f;
        if (il == 0u) {
            contrib = xn[ulong(b) * ulong(hc_dim) + row] * evb_sigmoid(g_part);
        }
        const float mixed = simd_sum(contrib);
        if (lane == 0u) {
            mixed_out[ulong(b) * ulong(args.n_embd) + i] = mixed * args.inv_hc;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Batched Linear GEMMs (Q4_K, Q8_0, Q5_K tiled BT=4, BF16)
// ---------------------------------------------------------------------------
template <uint BT>
kernel void kernel_evon_mm_q4_k_f32_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint row = tg_id.x * 4u + sg;
    const uint b0 = tg_id.y * BT;
    if (row >= args.n || b0 >= args.n_tok) return;
    const uint rem = args.n_tok - b0;
    const ulong row_bytes = ulong(args.k >> 8u) * 144ul;
    float acc[BT];
    evb_q4_k_row_acc_bt<BT>(
        w + ulong(row) * row_bytes,
        x + ulong(b0) * ulong(args.k),
        args.k,
        rem,
        lane,
        acc);
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        if (b < rem) {
            const float s = simd_sum(acc[b]);
            if (lane == 0u) y[ulong(b0 + b) * ulong(args.n) + row] = s;
        }
    }
}

template [[host_name("kernel_evon_mm_q4_k_f32_b1")]] kernel void kernel_evon_mm_q4_k_f32_t<1u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_f32_b2")]] kernel void kernel_evon_mm_q4_k_f32_t<2u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_f32_b3")]] kernel void kernel_evon_mm_q4_k_f32_t<3u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_f32_b4")]] kernel void kernel_evon_mm_q4_k_f32_t<4u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);

template <uint BT>
kernel void kernel_evon_mm_q8_0_f32_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint row = tg_id.x * 4u + sg;
    const uint b0 = tg_id.y * BT;
    if (row >= args.n || b0 >= args.n_tok) return;
    const uint rem = min(BT, args.n_tok - b0);
    const ulong row_bytes = ulong(args.k >> 5u) * 34ul;
    float acc[BT];
    evb_q8_0_row_acc_bt<BT>(
        w + ulong(row) * row_bytes,
        x + ulong(b0) * ulong(args.k),
        args.k,
        rem,
        lane,
        acc);
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        if (b < rem) {
            const float s = simd_sum(acc[b]);
            if (lane == 0u) y[ulong(b0 + b) * ulong(args.n) + row] = s;
        }
    }
}

template [[host_name("kernel_evon_mm_q8_0_f32_b1")]] kernel void kernel_evon_mm_q8_0_f32_t<1u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q8_0_f32_b2")]] kernel void kernel_evon_mm_q8_0_f32_t<2u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q8_0_f32_b3")]] kernel void kernel_evon_mm_q8_0_f32_t<3u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q8_0_f32_b8")]] kernel void kernel_evon_mm_q8_0_f32_t<8u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);

// Q5_K tiled BT=1/2/3/4 per y-slice: grid = (ceil(n/4), ceil(n_tok/BT), 1) x (128, 1, 1)
template <uint BT>
kernel void kernel_evon_mm_q5_k_f32_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    constexpr ushort kmask1 = 0x3f3fu;
    constexpr ushort kmask2 = 0x0f0fu;
    constexpr ushort kmask3 = 0xc0c0u;

    const uint row = tg_id.x * 4u + sg;
    const uint b0 = tg_id.y * BT;
    if (row >= args.n || b0 >= args.n_tok) return;
    const uint rem = args.n_tok - b0;

    const uint nb = args.k >> 8u;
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

    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qh_lane_off = 16u + (ir << 3u);
    const uint qs_lane_off = 48u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);

    float acc[BT];
    #pragma unroll
    for (uint bi = 0u; bi < BT; ++bi) acc[bi] = 0.0f;
    device const uchar *blk = w + ulong(row) * row_bytes + ulong(ix) * 176ul;

    for (uint ib = ix; ib < nb; ib += 4u) {
        const float2 dm = float2(*(device const half2 *)blk);
        device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
        const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
        const ushort sc16_0 = s0 & kmask1;
        const ushort sc16_1 = s2 & kmask1;
        const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
        const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
        const float d0 = float(sc16_0 & 0xFFu);
        const float d1 = float(sc16_0 >> 8u);
        const float d2 = float(sc16_2 & 0xFFu);
        const float d3 = float(sc16_2 >> 8u);
        const float m0 = float(sc16_1 & 0xFFu);
        const float m1 = float(sc16_1 >> 8u);
        const float m2 = float(sc16_3 & 0xFFu);
        const float m3 = float(sc16_3 >> 8u);

        const ushort4 q1 = *(device const ushort4 *)(blk + qs_lane_off);
        const ushort4 q2 = *(device const ushort4 *)(blk + qs_lane_off + 64u);
        const uchar4 h0 = *(device const uchar4 *)(blk + qh_lane_off);
        const uchar4 h1 = *(device const uchar4 *)(blk + qh_lane_off + 4u);
        blk += 4u * 176u;

        const float4 w10 = float4(q1 & 0x000Fu);
        const float4 w11 = float4(q1 & 0x0F00u);
        const float4 w12 = float4(q1 & 0x00F0u);
        const float4 w13 = float4(q1 & 0xF000u);
        const float4 w20 = float4(q2 & 0x000Fu);
        const float4 w21 = float4(q2 & 0x0F00u);
        const float4 w22 = float4(q2 & 0x00F0u);
        const float4 w23 = float4(q2 & 0xF000u);

        const float4 h0_f1 = float4(h0 & hm1) * hm1_s;
        const float4 h1_f1 = float4(h1 & hm1) * hm1_s;
        const float4 h0_f2 = float4(h0 & hm2) * hm2_s;
        const float4 h1_f2 = float4(h1 & hm2) * hm2_s;
        const float4 h0_f3 = float4(h0 & hm3) * hm3_s;
        const float4 h1_f3 = float4(h1 & hm3) * hm3_s;
        const float4 h0_f4 = float4(h0 & hm4) * hm4_s;
        const float4 h1_f4 = float4(h1 & hm4) * hm4_s;

        const uint x_off = (ib << 8u) + y_lane_off;
        #pragma unroll
        for (uint bi = 0u; bi < BT; ++bi) {
            if (bi < rem) {
                device const float *y4 = x + ulong(b0 + bi) * ulong(args.k) + x_off;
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

                const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), w10) + dot(yl_a, h0_f1) + dot(yl_b, h1_f1);
                const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), w11) * (1.0f / 256.0f);
                const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), w12) * (1.0f / 16.0f) + dot(yl_c, h0_f2) + dot(yl_d, h1_f2);
                const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), w13) * (1.0f / 4096.0f);
                const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), w20) + dot(yh_a, h0_f3) + dot(yh_b, h1_f3);
                const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), w21) * (1.0f / 256.0f);
                const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), w22) * (1.0f / 16.0f) + dot(yh_c, h0_f4) + dot(yh_d, h1_f4);
                const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), w23) * (1.0f / 4096.0f);

                const float pos = fma(d0, a10 + a11, fma(d1, a12 + a13, fma(d2, a20 + a21, d3 * (a22 + a23))));
                const float neg = fma(sy0, m0, fma(sy1, m1, fma(sy2, m2, sy3 * m3)));
                acc[bi] = fma(dm.x, pos, fma(-dm.y, neg, acc[bi]));
            }
        }
    }
    #pragma unroll
    for (uint bi = 0u; bi < BT; ++bi) {
        if (bi < rem) {
            const float s = simd_sum(acc[bi]);
            if (lane == 0u) y[ulong(b0 + bi) * ulong(args.n) + row] = s;
        }
    }
}

template [[host_name("kernel_evon_mm_q5_k_f32_b1")]] kernel void kernel_evon_mm_q5_k_f32_t<1u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_f32_b2")]] kernel void kernel_evon_mm_q5_k_f32_t<2u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_f32_b3")]] kernel void kernel_evon_mm_q5_k_f32_t<3u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_f32_b4")]] kernel void kernel_evon_mm_q5_k_f32_t<4u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);

kernel void kernel_evon_mm_bf16_f32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint row = tg_id.x * 4u + sg;
    const uint b0 = tg_id.y * 8u;
    if (row >= args.n || b0 >= args.n_tok) return;
    const uint rem = min(8u, args.n_tok - b0);
    const uint k = args.k;
    const uint k4 = k >> 2u;
    device const ushort4 *w_row = (device const ushort4 *)(w + ulong(row) * ulong(k) * 2ul);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint j = lane; j < k4; j += 32u) {
        const ushort4 wb = w_row[j];
        const float4 wf = float4(
            evb_bf16_to_f32(wb.x),
            evb_bf16_to_f32(wb.y),
            evb_bf16_to_f32(wb.z),
            evb_bf16_to_f32(wb.w));
        for (uint b = 0u; b < rem; ++b) {
            const float4 xv = *((device const float4 *)(x + ulong(b0 + b) * ulong(k)) + j);
            acc[b] = fma(dot(wf, xv), 1.0f, acc[b]);
        }
    }
    for (uint b = 0u; b < rem; ++b) {
        const float s = simd_sum(acc[b]);
        if (lane == 0u) y[ulong(b0 + b) * ulong(args.n) + row] = s;
    }
}

// ---------------------------------------------------------------------------
// 7. Batched GDN Conv1D + SSM (register-resident state!) + EVDN
// ---------------------------------------------------------------------------
kernel void kernel_evon_gdn_conv_batch(
        constant EvbGdnConvArgs &args [[buffer(0)]],
        device const float *qkvz      [[buffer(1)]],
        device const float *conv_in   [[buffer(2)]],
        device float *conv_out        [[buffer(3)]],
        device const float *conv_w    [[buffer(4)]],
        device float *qkv_conv_out    [[buffer(5)]],
        device float *conv_snap       [[buffer(6)]],
        uint tid [[thread_position_in_grid]]) {
    const uint c = tid;
    const uint cd = args.conv_dim;
    if (c >= cd) return;
    const float4 w = *(device const float4 *)(conv_w + ulong(c) * 4ul);
    float s0 = conv_in[c];
    float s1 = conv_in[cd + c];
    float s2 = conv_in[2u * cd + c];

    for (uint b = 0u; b < args.n_tok; ++b) {
        const float x3 = qkvz[ulong(b) * ulong(args.qkvz_stride) + c];
        qkv_conv_out[ulong(b) * ulong(cd) + c] = evb_silu(dot(float4(s0, s1, s2, x3), w));
        s0 = s1;
        s1 = s2;
        s2 = x3;
        if (b < args.n_snaps) {
            device float *sp = conv_snap + ulong(b) * ulong(args.snap_stride) + ulong(args.layer_conv_off);
            sp[c] = s0;
            sp[cd + c] = s1;
            sp[2u * cd + c] = s2;
        }
    }
    conv_out[c] = s0;
    conv_out[cd + c] = s1;
    conv_out[2u * cd + c] = s2;
}

kernel void kernel_evon_gdn_ssm_batch(
        constant EvbGdnSsmArgs &args [[buffer(0)]],
        device const float *qkv_conv [[buffer(1)]],
        device const float *ba       [[buffer(2)]],
        device const float *ssm_dt   [[buffer(3)]],
        device const float *ssm_a    [[buffer(4)]],
        device float *state          [[buffer(5)]],
        device float *y_raw_out      [[buffer(6)]],
        device float *y_sq_part_out  [[buffer(7)]],
        device float *ssm_snap       [[buffer(8)]],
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
    const float scale = 1.0f / sqrt(128.0f);

    device float *s_head = state + ulong(h) * 16384ul;
    float4 ls[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = row_start + r * 8u + sg;
        ls[r] = *((device float4 *)(s_head + row * 128u) + lane);
    }

    threadgroup float tg_q[128];
    threadgroup float tg_k[128];
    threadgroup float tg_v[32];
    threadgroup float tg_y[32];
    threadgroup float tg_red[8];
    threadgroup float tg_scalar[4];

    for (uint b = 0u; b < args.n_tok; ++b) {
        device const float *qc_b = qkv_conv + ulong(b) * ulong(conv_dim);
        device const float *ba_b = ba + ulong(b) * ulong(2u * n_v);
        float q_raw = 0.0f, k_raw = 0.0f;
        if (tid < 128u) {
            q_raw = qc_b[kh * D + tid];
            k_raw = qc_b[key_dim + kh * D + tid];
            if (tid >= row_start && tid < row_start + 32u) {
                tg_v[tid - row_start] = qc_b[2u * key_dim + h * D + tid];
            }
        }
        const float q2 = simd_sum(q_raw * q_raw);
        const float k2 = simd_sum(k_raw * k_raw);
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
                tg_scalar[2] = evb_sigmoid(ba_b[h]);
                const float xg = ba_b[n_v + h] + ssm_dt[h];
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

        const float4 k4 = *(threadgroup const float4 *)(tg_k + (lane << 2u));
        const float4 q4 = *(threadgroup const float4 *)(tg_q + (lane << 2u));
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint local_row = r * 8u + sg;
            float4 cur = ls[r] * g_exp;
            const float s_k = simd_sum(dot(cur, k4));
            const float delta = (tg_v[local_row] - s_k) * beta;
            cur = fma(k4, delta, cur);
            ls[r] = cur;
            const float y = simd_sum(dot(cur, q4)) * scale;
            if (lane == 0u) tg_y[local_row] = y;
            if (b < args.n_snaps) {
                const uint row = row_start + local_row;
                device float *sp = ssm_snap + ulong(b) * ulong(args.snap_stride)
                    + ulong(args.layer_ssm_off) + ulong(h) * 16384ul;
                *((device float4 *)(sp + row * 128u) + lane) = cur;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float yv = tg_y[lane];
            y_raw_out[ulong(b) * ulong(val_dim) + h * 128u + row_start + lane] = yv;
            const float ys = simd_sum(yv * yv);
            if (lane == 0u) {
                y_sq_part_out[ulong(b) * ulong(n_v * 4u) + h * 4u + sub] = ys;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = row_start + r * 8u + sg;
        *((device float4 *)(s_head + row * 128u) + lane) = ls[r];
    }
}

kernel void kernel_evon_gdn_evdn_batch(
        constant EvbGdnEvdnArgs &args [[buffer(0)]],
        device const float *y_raw     [[buffer(1)]],
        device const float *y_sq_part [[buffer(2)]],
        device const float *qkvz      [[buffer(3)]],
        device const float *ssm_norm  [[buffer(4)]],
        device float *gdn_out         [[buffer(5)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint tid    [[thread_index_in_threadgroup]]) {
    const uint h = tg_id.x;
    const uint b = tg_id.y;
    if (h >= 32u || b >= args.n_tok || tid >= 128u) return;
    const uint p = b * 128u + h * 4u;
    const float tot = (y_sq_part[p + 0u] + y_sq_part[p + 1u])
                    + (y_sq_part[p + 2u] + y_sq_part[p + 3u]);
    const float inv = 1.0f / sqrt(tot / 128.0f + args.eps);
    const uint j = h * 128u + tid;
    const float z = qkvz[ulong(b) * ulong(args.qkvz_stride) + 8192u + j];
    gdn_out[ulong(b) * 4096ul + j] = (y_raw[ulong(b) * 4096ul + j] * inv) * ssm_norm[tid] * evb_sigmoid(z);
}

// ---------------------------------------------------------------------------
// 8. Batched FFN Router + Shared Expert (Q8_0 target & Q4_K MTP)
//    Grid: (192, 1, 1) x (128, 1, 1) -> 768 sgs:
//      sg 0..255: F32 router (1 row/sg) + sg 0 computes shexp_gate[0..n_tok]
//      sg 256..767: shexp gate+up+SiLU (1 row/sg)
// ---------------------------------------------------------------------------
template <uint BT>
kernel void kernel_evon_ffn_router_shexp_batch_t(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const float *w_router      [[buffer(1)]],
        device const float *w_shexp_gate  [[buffer(2)]],
        device const uchar *wg_shexp      [[buffer(3)]],
        device const uchar *wu_shexp      [[buffer(4)]],
        device const float *x_mixed       [[buffer(5)]],
        device float *router_logits       [[buffer(6)]],
        device float *shexp_gate_out      [[buffer(7)]],
        device float *shexp_mid_out       [[buffer(8)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint sg_g = tg_id.x * 4u + sg;
    const uint b0 = tg_id.y * BT;
    if (b0 >= args.n_tok) return;
    const uint rem = min(BT, args.n_tok - b0);
    const uint k = args.n_embd;
    const uint k4 = k >> 2u;
    device const float *xb = x_mixed + ulong(b0) * ulong(k);

    if (sg_g < args.n_expert) {
        device const float4 *wr = (device const float4 *)(w_router + ulong(sg_g) * ulong(k));
        float acc[BT];
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) acc[b] = 0.0f;
        for (uint j = lane; j < k4; j += 32u) {
            const float4 wv = wr[j];
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < rem) {
                    const float4 xv = *((device const float4 *)(xb + ulong(b) * ulong(k)) + j);
                    acc[b] = fma(dot(wv, xv), 1.0f, acc[b]);
                }
            }
        }
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) {
            if (b < rem) {
                const float s = simd_sum(acc[b]);
                if (lane == 0u) router_logits[ulong(b0 + b) * ulong(args.n_expert) + sg_g] = s;
            }
        }
        if (sg_g == 0u) {
            device const float4 *ws = (device const float4 *)w_shexp_gate;
            float gacc[BT];
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) gacc[b] = 0.0f;
            for (uint j = lane; j < k4; j += 32u) {
                const float4 wv = ws[j];
                #pragma unroll
                for (uint b = 0u; b < BT; ++b) {
                    if (b < rem) {
                        const float4 xv = *((device const float4 *)(xb + ulong(b) * ulong(k)) + j);
                        gacc[b] = fma(dot(wv, xv), 1.0f, gacc[b]);
                    }
                }
            }
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < rem) {
                    const float g = simd_sum(gacc[b]);
                    if (lane == 0u) shexp_gate_out[b0 + b] = evb_sigmoid(g);
                }
            }
        }
    } else {
        const uint row = sg_g - args.n_expert;
        if (row >= args.n_ff_shexp) return;
        const ulong row_bytes = ulong(k >> 5u) * 34ul;
        float ag[BT], au[BT];
        evb_q8_0_row_acc_bt<BT>(wg_shexp + ulong(row) * row_bytes, xb, k, rem, lane, ag);
        evb_q8_0_row_acc_bt<BT>(wu_shexp + ulong(row) * row_bytes, xb, k, rem, lane, au);
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) {
            if (b < rem) {
                const float g = simd_sum(ag[b]);
                const float u = simd_sum(au[b]);
                if (lane == 0u) {
                    shexp_mid_out[ulong(b0 + b) * ulong(args.n_ff_shexp) + row] = evb_silu(g) * u;
                }
            }
        }
    }
}

template [[host_name("kernel_evon_ffn_router_shexp_batch_b1")]] kernel void kernel_evon_ffn_router_shexp_batch_t<1u>(constant EvbRouterShexpArgs&, device const float*, device const float*, device const uchar*, device const uchar*, device const float*, device float*, device float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_ffn_router_shexp_batch_b2")]] kernel void kernel_evon_ffn_router_shexp_batch_t<2u>(constant EvbRouterShexpArgs&, device const float*, device const float*, device const uchar*, device const uchar*, device const float*, device float*, device float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_ffn_router_shexp_batch_b3")]] kernel void kernel_evon_ffn_router_shexp_batch_t<3u>(constant EvbRouterShexpArgs&, device const float*, device const float*, device const uchar*, device const uchar*, device const float*, device float*, device float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_ffn_router_shexp_batch_b8")]] kernel void kernel_evon_ffn_router_shexp_batch_t<8u>(constant EvbRouterShexpArgs&, device const float*, device const float*, device const uchar*, device const uchar*, device const float*, device float*, device float*, device float*, uint2, uint, uint);

template <uint BT>
kernel void kernel_evon_ffn_shexp_down_q8_0_batch_t(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const uchar *wd_shexp      [[buffer(1)]],
        device const float *shexp_mid     [[buffer(2)]],
        device const float *shexp_gate    [[buffer(3)]],
        device float *blk_out             [[buffer(4)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint row = tg_id.x * 4u + sg;
    const uint b0 = tg_id.y * BT;
    if (row >= args.n_embd || b0 >= args.n_tok) return;
    const uint rem = min(BT, args.n_tok - b0);
    const ulong row_bytes = ulong(args.n_ff_shexp >> 5u) * 34ul;
    float acc[BT];
    evb_q8_0_row_acc_bt<BT>(
        wd_shexp + ulong(row) * row_bytes,
        shexp_mid + ulong(b0) * ulong(args.n_ff_shexp),
        args.n_ff_shexp,
        rem,
        lane,
        acc);
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        if (b < rem) {
            const float s = simd_sum(acc[b]);
            if (lane == 0u) {
                blk_out[ulong(b0 + b) * ulong(args.n_embd) + row] = s * shexp_gate[b0 + b];
            }
        }
    }
}

template [[host_name("kernel_evon_ffn_shexp_down_q8_0_batch_b1")]] kernel void kernel_evon_ffn_shexp_down_q8_0_batch_t<1u>(constant EvbRouterShexpArgs&, device const uchar*, device const float*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_ffn_shexp_down_q8_0_batch_b2")]] kernel void kernel_evon_ffn_shexp_down_q8_0_batch_t<2u>(constant EvbRouterShexpArgs&, device const uchar*, device const float*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_ffn_shexp_down_q8_0_batch_b3")]] kernel void kernel_evon_ffn_shexp_down_q8_0_batch_t<3u>(constant EvbRouterShexpArgs&, device const uchar*, device const float*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_ffn_shexp_down_q8_0_batch_b8")]] kernel void kernel_evon_ffn_shexp_down_q8_0_batch_t<8u>(constant EvbRouterShexpArgs&, device const uchar*, device const float*, device const float*, device float*, uint2, uint, uint);

kernel void kernel_evon_ffn_router_shexp_q4_k_batch(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const float *w_router      [[buffer(1)]],
        device const float *w_shexp_gate  [[buffer(2)]],
        device const uchar *wg_shexp      [[buffer(3)]],
        device const uchar *wu_shexp      [[buffer(4)]],
        device const float *x_mixed       [[buffer(5)]],
        device float *router_logits       [[buffer(6)]],
        device float *shexp_gate_out      [[buffer(7)]],
        device float *shexp_mid_out       [[buffer(8)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint sg_g = tg_id.x * 4u + sg;
    const uint b0 = tg_id.y * 8u;
    if (b0 >= args.n_tok) return;
    const uint rem = min(8u, args.n_tok - b0);
    const uint k = args.n_embd;
    const uint k4 = k >> 2u;
    device const float *xb = x_mixed + ulong(b0) * ulong(k);

    if (sg_g < args.n_expert) {
        device const float4 *wr = (device const float4 *)(w_router + ulong(sg_g) * ulong(k));
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint j = lane; j < k4; j += 32u) {
            const float4 wv = wr[j];
            for (uint b = 0u; b < rem; ++b) {
                const float4 xv = *((device const float4 *)(xb + ulong(b) * ulong(k)) + j);
                acc[b] = fma(dot(wv, xv), 1.0f, acc[b]);
            }
        }
        for (uint b = 0u; b < rem; ++b) {
            const float s = simd_sum(acc[b]);
            if (lane == 0u) router_logits[ulong(b0 + b) * ulong(args.n_expert) + sg_g] = s;
        }
        if (sg_g == 0u) {
            device const float4 *ws = (device const float4 *)w_shexp_gate;
            float gacc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint j = lane; j < k4; j += 32u) {
                const float4 wv = ws[j];
                for (uint b = 0u; b < rem; ++b) {
                    const float4 xv = *((device const float4 *)(xb + ulong(b) * ulong(k)) + j);
                    gacc[b] = fma(dot(wv, xv), 1.0f, gacc[b]);
                }
            }
            for (uint b = 0u; b < rem; ++b) {
                const float g = simd_sum(gacc[b]);
                if (lane == 0u) shexp_gate_out[b0 + b] = evb_sigmoid(g);
            }
        }
    } else {
        const uint row = sg_g - args.n_expert;
        if (row >= args.n_ff_shexp) return;
        const ulong row_bytes = ulong(k >> 8u) * 144ul;
        float ag[8], au[8];
        evb_q4_k_row_acc_b8(wg_shexp + ulong(row) * row_bytes, xb, k, rem, lane, ag);
        evb_q4_k_row_acc_b8(wu_shexp + ulong(row) * row_bytes, xb, k, rem, lane, au);
        for (uint b = 0u; b < rem; ++b) {
            const float g = simd_sum(ag[b]);
            const float u = simd_sum(au[b]);
            if (lane == 0u) {
                shexp_mid_out[ulong(b0 + b) * ulong(args.n_ff_shexp) + row] = evb_silu(g) * u;
            }
        }
    }
}

kernel void kernel_evon_ffn_shexp_down_q4_k_batch(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const uchar *wd_shexp      [[buffer(1)]],
        device const float *shexp_mid     [[buffer(2)]],
        device const float *shexp_gate    [[buffer(3)]],
        device float *blk_out             [[buffer(4)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint row = tg_id.x * 4u + sg;
    const uint b0 = tg_id.y * 8u;
    if (row >= args.n_embd || b0 >= args.n_tok) return;
    const uint rem = min(8u, args.n_tok - b0);
    const ulong row_bytes = ulong(args.n_ff_shexp >> 8u) * 144ul;
    float acc[8];
    evb_q4_k_row_acc_b8(
        wd_shexp + ulong(row) * row_bytes,
        shexp_mid + ulong(b0) * ulong(args.n_ff_shexp),
        args.n_ff_shexp,
        rem,
        lane,
        acc);
    for (uint b = 0u; b < rem; ++b) {
        const float s = simd_sum(acc[b]);
        if (lane == 0u) {
            blk_out[ulong(b0 + b) * ulong(args.n_embd) + row] = s * shexp_gate[b0 + b];
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Batched Exact 32-lane Register-Parallel Top-8 Router
//    Grid: (1, n_tok, 1) x (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void kernel_evon_moe_route_top8_batch(
        constant EvbRouteTop8Args &args [[buffer(0)]],
        device const float *logits      [[buffer(1)]],
        device uint *exp_ids_out        [[buffer(2)]],
        device float *exp_w_out         [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint b = tg_id.y;
    if (b >= args.n_tok || sg != 0u) return;

    device const float *lb = logits + ulong(b) * ulong(args.n_expert);
    float p_reg[8];
    float local_max = -INFINITY;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint idx = j * 32u + lane;
        const float v = (idx < args.n_expert) ? lb[idx] : -INFINITY;
        p_reg[j] = v;
        local_max = max(local_max, v);
    }
    const float max_v = simd_max(local_max);

    float local_sum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint idx = j * 32u + lane;
        const float e = (idx < args.n_expert) ? exp(p_reg[j] - max_v) : 0.0f;
        p_reg[j] = e;
        local_sum += e;
    }
    const float inv_sum = 1.0f / simd_sum(local_sum);
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint idx = j * 32u + lane;
        p_reg[j] = (idx < args.n_expert) ? (p_reg[j] * inv_sum) : -2.0f;
    }

    threadgroup uint tg_ids[16];
    threadgroup float tg_w[16];
    float w_sum = 0.0f;
    for (uint k = 0u; k < args.top_k; ++k) {
        float best_p = -1.0f;
        uint best_i = 0xFFFFFFFFu;
        uint best_j = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float p = p_reg[j];
            if (p > best_p) {
                best_p = p;
                best_i = j * 32u + lane;
                best_j = j;
            }
        }
        const float g_max = simd_max(best_p);
        const uint g_idx = simd_min((best_p == g_max) ? best_i : 0xFFFFFFFFu);
        if (best_i == g_idx) p_reg[best_j] = -2.0f;
        if (lane == 0u) {
            tg_ids[k] = g_idx;
            tg_w[k] = g_max;
            w_sum += g_max;
        }
    }
    if (lane == 0u) {
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        for (uint k = 0u; k < args.top_k; ++k) tg_w[k] *= inv_w;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < args.top_k) {
        exp_ids_out[ulong(b) * 16ul + lane] = tg_ids[lane];
        exp_w_out[ulong(b) * 16ul + lane] = tg_w[lane];
    }
}

// ---------------------------------------------------------------------------
// 10. Batched blk.40 MTP eh_norm (FULL-8192 hnorm + enorm)
//     Grid: (2, n_tok, 1) x (256, 1, 1)
//     TG.x=0: IQ4_NL tok_embd -> RMSNorm(enorm) -> eh_buf[b, 0..2048]
//     TG.x=1: FULL-8192 RMSNorm(h_in[b], hnorm) -> eh_buf[b, 2048..10240]
// ---------------------------------------------------------------------------
kernel void kernel_evon_mtp_eh_norm_batch(
        constant EvbMtpEhArgs &args [[buffer(0)]],
        device const uint *token_ids [[buffer(1)]],
        device const uchar *tok_embd [[buffer(2)]],
        device const float *w_enorm  [[buffer(3)]],
        device const float *h_in     [[buffer(4)]],
        device const float *w_hnorm  [[buffer(5)]],
        device float *eh_buf         [[buffer(6)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint2 tid2  [[thread_position_in_threadgroup]],
        uint2 tpg2  [[threads_per_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint tid = tid2.x;
    const uint tpg = tpg2.x;
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint n_embd = args.n_embd;
    const uint hc_dim = n_embd * args.hc_mult;
    const uint eh_stride = n_embd + hc_dim;
    const uint n_sg = tpg >> 5u;
    threadgroup float tg_red[32];
    threadgroup float tg_inv;

    device float *eh_b = eh_buf + ulong(b) * ulong(eh_stride);
    if (tg_id.x == 0u) {
        const uint nb = n_embd >> 5u;
        const ulong row_bytes = ulong(nb) * 18ul;
        device const uchar *row = tok_embd + ulong(token_ids[b]) * row_bytes;
        threadgroup float tg_e[2048];
        float sq = 0.0f;
        for (uint ib = tid; ib < nb; ib += tpg) {
            device const uchar *blk = row + ulong(ib) * 18ul;
            const float d = evb_half_load(blk);
            const uint base = ib << 5u;
            for (uint j = 0u; j < 16u; ++j) {
                const uchar byte_v = blk[2u + j];
                const float v0 = float(EVB_IQ4_NL[byte_v & 0x0Fu]) * d;
                const float v1 = float(EVB_IQ4_NL[byte_v >> 4u]) * d;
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
            eh_b[j] = (tg_e[j] * inv) * w_enorm[j];
        }
    } else {
        device const float *h_b = h_in + ulong(b) * ulong(hc_dim);
        float sq = 0.0f;
        for (uint j = tid; j < hc_dim; j += tpg) {
            const float v = h_b[j];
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
        device float *dst = eh_b + n_embd;
        for (uint j = tid; j < hc_dim; j += tpg) {
            dst[j] = (h_b[j] * inv) * w_hnorm[j];
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Batched blk.40 MTP eh_proj (Q4_K [2048, 4096] -> 4 streams per token)
//     Grid: (512, 1, 1) x (128, 1, 1) -> 1 row/sg, e_norm ONCE across s=0..3!
//     w_eh layout: rows [0..8192) x 4096 cols (first 2048 = e_norm, next 2048 = h_s)
//     WAIT: check MTP eh_proj shape!
//     In kernel_evon_mtp_eh_proj: row = 0..2048, ALL 4 streams share the SAME
//     w_eh row [row, 0..4096]: first half dots e_norm, second half dots h_s!
// ---------------------------------------------------------------------------
kernel void kernel_evon_mtp_eh_proj_batch(
        constant EvbMtpEhArgs &args [[buffer(0)]],
        device const uchar *w_eh    [[buffer(1)]],
        device const float *eh_buf  [[buffer(2)]],
        device float *res_hc_out    [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint row = tg_id.x * 4u + sg;
    const uint b0 = tg_id.y * 8u;
    const uint n_embd = args.n_embd;
    if (row >= n_embd || b0 >= args.n_tok) return;
    const uint rem = min(8u, args.n_tok - b0);
    const uint hc_dim = n_embd * args.hc_mult;
    const uint eh_stride = n_embd + hc_dim;
    const uint nb_half = n_embd >> 8u;
    const uint nb_full = nb_half << 1u;
    const ulong row_bytes = ulong(nb_full) * 144ul;

    const uint ix = lane >> 3u;
    const uint it = lane & 7u;
    const uint iq = it >> 2u;
    const uint ir = it & 3u;
    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qs_lane_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);

    device const uchar *row_ptr = w_eh + ulong(row) * row_bytes;
    float e_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ib = ix; ib < nb_half; ib += 4u) {
        float2 dm;
        float4 d_vec, m_vec;
        ushort4 q1, q2;
        evb_q4_k_block_unpack(row_ptr + ulong(ib) * 144ul, sc_lane_off, qs_lane_off, dm, d_vec, m_vec, q1, q2);
        const uint x_off = (ib << 8u) + y_lane_off;
        for (uint b = 0u; b < rem; ++b) {
            e_acc[b] += evb_q4_k_dot_x(eh_buf + ulong(b0 + b) * ulong(eh_stride) + x_off, dm, d_vec, m_vec, q1, q2);
        }
    }
    float h_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = 0u; b < rem; ++b) {
        const float e_sum = simd_sum(e_acc[b]);
        device const float *h_b = eh_buf + ulong(b0 + b) * ulong(eh_stride) + n_embd;
        h_acc[0] = 0.0f; h_acc[1] = 0.0f; h_acc[2] = 0.0f; h_acc[3] = 0.0f;
        for (uint ib = ix; ib < nb_half; ib += 4u) {
            float2 dm;
            float4 d_vec, m_vec;
            ushort4 q1, q2;
            evb_q4_k_block_unpack(row_ptr + ulong(nb_half + ib) * 144ul, sc_lane_off, qs_lane_off, dm, d_vec, m_vec, q1, q2);
            const uint x_off = (ib << 8u) + y_lane_off;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                h_acc[s] += evb_q4_k_dot_x(h_b + s * n_embd + x_off, dm, d_vec, m_vec, q1, q2);
            }
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const float hs = simd_sum(h_acc[s]);
            if (lane == 0u) {
                res_hc_out[ulong(b0 + b) * ulong(hc_dim) + s * n_embd + row] = e_sum + hs;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 12. Batched GPU Argmax (eliminates 1-3 MB logits memcpy on greedy decode)
//     Grid: (1, n_tok, 1) x (256, 1, 1) | Tie-break: smallest vocab index wins
// ---------------------------------------------------------------------------
kernel void kernel_evon_argmax_f32_batch(
        constant EvbArgmaxArgs &args [[buffer(0)]],
        device const float *logits   [[buffer(1)]],
        device uint *argmax_out      [[buffer(2)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint n = args.n_vocab;
    device const float *lb = logits + ulong(b) * ulong(n);
    const uint tid = sg * 32u + lane;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < n; i += 256u) {
        const float v = lb[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    const float sg_max = simd_max(best_v);
    const uint sg_idx = simd_min((best_v == sg_max) ? best_i : 0xFFFFFFFFu);

    threadgroup float tg_val[8];
    threadgroup uint tg_idx[8];
    if (lane == 0u) {
        tg_val[sg] = sg_max;
        tg_idx[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tv = (lane < 8u) ? tg_val[lane] : -INFINITY;
        const uint ti = (lane < 8u) ? tg_idx[lane] : 0xFFFFFFFFu;
        const float gm = simd_max(tv);
        const uint gi = simd_min((tv == gm) ? ti : 0xFFFFFFFFu);
        if (lane == 0u) {
            argmax_out[b] = gi;
        }
    }
}

// ---------------------------------------------------------------------------
// 13. Optimized Q4_K NR0=2 (B=2, B=3 exact FP32) & MMA kernels (Q4_K/Q5_K B=2..8)
// ---------------------------------------------------------------------------
template <uint BT>
kernel void kernel_evon_mm_q4_k_nr2_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg_id.x * 4u + sg) * 2u;
    if (row0 >= args.n) return;
    const bool has_r1 = (row0 + 1u) < args.n;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;
    const uint ix = lane >> 3u, it = lane & 7u, iq = it >> 2u, ir = it & 3u;
    const uint y_off = (iq << 6u) + (ir << 3u);
    const uint qs_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_off = 4u + (iq << 1u);

    float acc0[BT], acc1[BT];
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    device const uchar *bl0 = w + ulong(row0) * rb + ulong(ix) * 144ul;
    device const uchar *bl1 = w + ulong(has_r1 ? (row0 + 1u) : row0) * rb + ulong(ix) * 144ul;

    for (uint ib = ix; ib < nb; ib += 4u) {
        const uint xo = (ib << 8u) + y_off;
        constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
        const float2 d0 = float2(*(device const half2 *)bl0);
        const float2 d1 = float2(*(device const half2 *)bl1);
        device const ushort *sc0 = (device const ushort *)(bl0 + sc_off);
        device const ushort *sc1 = (device const ushort *)(bl1 + sc_off);
        const ushort s0_0 = sc0[0], s0_2 = sc0[2], s0_4 = sc0[4];
        const ushort s1_0 = sc1[0], s1_2 = sc1[2], s1_4 = sc1[4];

        // First half: dims 0..127 (q10, q11)
        {
            const ushort sc0_a = s0_0 & kmask1, sc0_b = s0_2 & kmask1;
            const ushort sc1_a = s1_0 & kmask1, sc1_b = s1_2 & kmask1;
            const float2 dv0 = float2(float(sc0_a & 0xFFu), float(sc0_a >> 8u) * (1.0f / 16.0f));
            const float2 mv0 = float2(float(sc0_b & 0xFFu), float(sc0_b >> 8u));
            const float2 dv1 = float2(float(sc1_a & 0xFFu), float(sc1_a >> 8u) * (1.0f / 16.0f));
            const float2 mv1 = float2(float(sc1_b & 0xFFu), float(sc1_b >> 8u));
            const ushort4 q10 = *(device const ushort4 *)(bl0 + qs_off);
            const ushort4 q11 = *(device const ushort4 *)(bl1 + qs_off);
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    device const float *y4 = x + ulong(b) * ulong(args.k) + xo;
                    const float4 la = *(device const float4 *)(y4 + 0u);
                    const float4 lb = *(device const float4 *)(y4 + 4u);
                    const float4 lc = *(device const float4 *)(y4 + 32u);
                    const float4 ld = *(device const float4 *)(y4 + 36u);
                    const float sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
                    const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
                    const float4 ye0 = float4(la.x, la.z, lb.x, lb.z), yo0 = float4(la.y, la.w, lb.y, lb.w);
                    const float4 ye1 = float4(lc.x, lc.z, ld.x, ld.z), yo1 = float4(lc.y, lc.w, ld.y, ld.w);
                    const float p0 = fma(dv0.x, fma(dot(yo0, float4(q10 & 0x0F00u)), 1.0f / 256.0f, dot(ye0, float4(q10 & 0x000Fu))),
                                         dv0.y * fma(dot(yo1, float4(q10 & 0xF000u)), 1.0f / 256.0f, dot(ye1, float4(q10 & 0x00F0u))));
                    acc0[b] = fma(d0.x, p0, fma(-d0.y, fma(sy0, mv0.x, sy1 * mv0.y), acc0[b]));
                    if (has_r1) {
                        const float p1 = fma(dv1.x, fma(dot(yo0, float4(q11 & 0x0F00u)), 1.0f / 256.0f, dot(ye0, float4(q11 & 0x000Fu))),
                                             dv1.y * fma(dot(yo1, float4(q11 & 0xF000u)), 1.0f / 256.0f, dot(ye1, float4(q11 & 0x00F0u))));
                        acc1[b] = fma(d1.x, p1, fma(-d1.y, fma(sy0, mv1.x, sy1 * mv1.y), acc1[b]));
                    }
                }
            }
        }
        // Second half: dims 128..255 (q20, q21)
        {
            const ushort sc0_c = ((s0_4 >> 0u) & kmask2) | ((s0_0 & kmask3) >> 2u);
            const ushort sc0_d = ((s0_4 >> 4u) & kmask2) | ((s0_2 & kmask3) >> 2u);
            const ushort sc1_c = ((s1_4 >> 0u) & kmask2) | ((s1_0 & kmask3) >> 2u);
            const ushort sc1_d = ((s1_4 >> 4u) & kmask2) | ((s1_2 & kmask3) >> 2u);
            const float2 dv0 = float2(float(sc0_c & 0xFFu), float(sc0_c >> 8u) * (1.0f / 16.0f));
            const float2 mv0 = float2(float(sc0_d & 0xFFu), float(sc0_d >> 8u));
            const float2 dv1 = float2(float(sc1_c & 0xFFu), float(sc1_c >> 8u) * (1.0f / 16.0f));
            const float2 mv1 = float2(float(sc1_d & 0xFFu), float(sc1_d >> 8u));
            const ushort4 q20 = *(device const ushort4 *)(bl0 + qs_off + 64u);
            const ushort4 q21 = *(device const ushort4 *)(bl1 + qs_off + 64u);
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    device const float *y4 = x + ulong(b) * ulong(args.k) + xo;
                    const float4 ha = *(device const float4 *)(y4 + 128u);
                    const float4 hb = *(device const float4 *)(y4 + 132u);
                    const float4 hc = *(device const float4 *)(y4 + 160u);
                    const float4 hd = *(device const float4 *)(y4 + 164u);
                    const float sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
                    const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);
                    const float4 he0 = float4(ha.x, ha.z, hb.x, hb.z), ho0 = float4(ha.y, ha.w, hb.y, hb.w);
                    const float4 he1 = float4(hc.x, hc.z, hd.x, hd.z), ho1 = float4(hc.y, hc.w, hd.y, hd.w);
                    const float p0 = fma(dv0.x, fma(dot(ho0, float4(q20 & 0x0F00u)), 1.0f / 256.0f, dot(he0, float4(q20 & 0x000Fu))),
                                         dv0.y * fma(dot(ho1, float4(q20 & 0xF000u)), 1.0f / 256.0f, dot(he1, float4(q20 & 0x00F0u))));
                    acc0[b] = fma(d0.x, p0, fma(-d0.y, fma(sy2, mv0.x, sy3 * mv0.y), acc0[b]));
                    if (has_r1) {
                        const float p1 = fma(dv1.x, fma(dot(ho0, float4(q21 & 0x0F00u)), 1.0f / 256.0f, dot(he0, float4(q21 & 0x000Fu))),
                                             dv1.y * fma(dot(ho1, float4(q21 & 0xF000u)), 1.0f / 256.0f, dot(he1, float4(q21 & 0x00F0u))));
                        acc1[b] = fma(d1.x, p1, fma(-d1.y, fma(sy2, mv1.x, sy3 * mv1.y), acc1[b]));
                    }
                }
            }
        }
        bl0 += 4u * 144ul;
        bl1 += 4u * 144ul;
    }
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        if (b < args.n_tok) {
            const float s0 = simd_sum(acc0[b]);
            const float s1 = simd_sum(acc1[b]);
            if (lane == 0u) {
                y[ulong(b) * ulong(args.n) + row0] = s0;
                if (has_r1) y[ulong(b) * ulong(args.n) + row0 + 1u] = s1;
            }
        }
    }
}

// Low-register pre-unpacked Q4_K NR0=1 (B=2, B=3 exact FP32, unpacks weights ONCE across BT tokens!)
// Grid: (ceil(n / 4), 1, 1) x (128, 1, 1)
template <uint BT>
kernel void kernel_evon_mm_q4_k_pre_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint row = tg_id.x * 4u + sg;
    if (row >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;
    const uint ix = lane >> 3u, it = lane & 7u, iq = it >> 2u, ir = it & 3u;
    const uint y_off = (iq << 6u) + (ir << 3u);
    const uint qs_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_off = 4u + (iq << 1u);

    float acc[BT];
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) acc[b] = 0.0f;

    device const uchar *bl = w + ulong(row) * rb + ulong(ix) * 144ul;

    for (uint ib = ix; ib < nb; ib += 4u) {
        const uint xo = (ib << 8u) + y_off;
        constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
        const float2 dm = float2(*(device const half2 *)bl);
        device const ushort *sc = (device const ushort *)(bl + sc_off);
        const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];

        // First half: dims 0..127 (pre-unpacked & pre-scaled ONCE across all BT tokens!)
        {
            const ushort sc_a = s0 & kmask1, sc_b = s2 & kmask1;
            const float sd0 = dm.x * float(sc_a & 0xFFu);
            const float sd1 = dm.x * float(sc_a >> 8u) * (1.0f / 16.0f);
            const float nm0 = -dm.y * float(sc_b & 0xFFu);
            const float nm1 = -dm.y * float(sc_b >> 8u);
            const ushort4 q1 = *(device const ushort4 *)(bl + qs_off);
            const float4 we0 = float4(q1 & 0x000Fu) * sd0;
            const float4 wo0 = float4(q1 & 0x0F00u) * (sd0 * (1.0f / 256.0f));
            const float4 we1 = float4(q1 & 0x00F0u) * sd1;
            const float4 wo1 = float4(q1 & 0xF000u) * (sd1 * (1.0f / 256.0f));
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    device const float *y4 = x + ulong(b) * ulong(args.k) + xo;
                    const float4 la = *(device const float4 *)(y4 + 0u);
                    const float4 lb = *(device const float4 *)(y4 + 4u);
                    const float4 lc = *(device const float4 *)(y4 + 32u);
                    const float4 ld = *(device const float4 *)(y4 + 36u);
                    const float sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
                    const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
                    const float4 ye0 = float4(la.x, la.z, lb.x, lb.z), yo0 = float4(la.y, la.w, lb.y, lb.w);
                    const float4 ye1 = float4(lc.x, lc.z, ld.x, ld.z), yo1 = float4(lc.y, lc.w, ld.y, ld.w);
                    const float pos = (dot(ye0, we0) + dot(yo0, wo0)) + (dot(ye1, we1) + dot(yo1, wo1));
                    acc[b] = fma(sy0, nm0, fma(sy1, nm1, acc[b] + pos));
                }
            }
        }
        // Second half: dims 128..255
        {
            const ushort sc_c = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc_d = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
            const float sd2 = dm.x * float(sc_c & 0xFFu);
            const float sd3 = dm.x * float(sc_c >> 8u) * (1.0f / 16.0f);
            const float nm2 = -dm.y * float(sc_d & 0xFFu);
            const float nm3 = -dm.y * float(sc_d >> 8u);
            const ushort4 q2 = *(device const ushort4 *)(bl + qs_off + 64u);
            const float4 we2 = float4(q2 & 0x000Fu) * sd2;
            const float4 wo2 = float4(q2 & 0x0F00u) * (sd2 * (1.0f / 256.0f));
            const float4 we3 = float4(q2 & 0x00F0u) * sd3;
            const float4 wo3 = float4(q2 & 0xF000u) * (sd3 * (1.0f / 256.0f));
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    device const float *y4 = x + ulong(b) * ulong(args.k) + xo;
                    const float4 ha = *(device const float4 *)(y4 + 128u);
                    const float4 hb = *(device const float4 *)(y4 + 132u);
                    const float4 hc = *(device const float4 *)(y4 + 160u);
                    const float4 hd = *(device const float4 *)(y4 + 164u);
                    const float sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
                    const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);
                    const float4 he0 = float4(ha.x, ha.z, hb.x, hb.z), ho0 = float4(ha.y, ha.w, hb.y, hb.w);
                    const float4 he1 = float4(hc.x, hc.z, hd.x, hd.z), ho1 = float4(hc.y, hc.w, hd.y, hd.w);
                    const float pos = (dot(he0, we2) + dot(ho0, wo2)) + (dot(he1, we3) + dot(ho1, wo3));
                    acc[b] = fma(sy2, nm2, fma(sy3, nm3, acc[b] + pos));
                }
            }
        }
        bl += 4u * 144ul;
    }
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        if (b < args.n_tok) {
            const float s = simd_sum(acc[b]);
            if (lane == 0u) y[ulong(b) * ulong(args.n) + row] = s;
        }
    }
}

template [[host_name("kernel_evon_mm_q4_k_nr2_b1")]] kernel void kernel_evon_mm_q4_k_nr2_t<1u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2_b2")]] kernel void kernel_evon_mm_q4_k_nr2_t<2u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2_b3")]] kernel void kernel_evon_mm_q4_k_nr2_t<3u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2_b4")]] kernel void kernel_evon_mm_q4_k_nr2_t<4u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2_b5")]] kernel void kernel_evon_mm_q4_k_nr2_t<5u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2_b6")]] kernel void kernel_evon_mm_q4_k_nr2_t<6u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2_b7")]] kernel void kernel_evon_mm_q4_k_nr2_t<7u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2_b8")]] kernel void kernel_evon_mm_q4_k_nr2_t<8u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_pre_b2")]] kernel void kernel_evon_mm_q4_k_pre_t<2u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_pre_b3")]] kernel void kernel_evon_mm_q4_k_pre_t<3u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);

// Low-register two-half Q5_K NR0=1 (B=2, B=3 exact FP32, branchless float4 pre-unpack ONCE across BT tokens!)
// Grid: (ceil(n / 4), 1, 1) x (128, 1, 1)
template <uint BT>
kernel void kernel_evon_mm_q5_k_nr2_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    const uint row = tg_id.x * 4u + sg;
    if (row >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;
    const uint ix = lane >> 3u, it = lane & 7u, iq = it >> 2u, ir = it & 3u;

    const uchar hm1 = uchar(1u << (2u * iq));
    const uchar hm2 = uchar(hm1 << 1u);
    const uchar hm3 = uchar(hm1 << 4u);
    const uchar hm4 = uchar(hm2 << 4u);
    const float hm1_s = (iq == 0u) ? 16.0f : 4.0f;
    const float hm2_s = hm1_s * 0.5f;
    const float hm3_s = hm1_s * 0.0625f;
    const float hm4_s = hm2_s * 0.0625f;

    const uint y_off = (iq << 6u) + (ir << 3u);
    const uint qh_off = 16u + (ir << 3u);
    const uint qs_off = 48u + (iq << 5u) + (ir << 3u);
    const uint sc_off = 4u + (iq << 1u);

    float acc[BT];
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) acc[b] = 0.0f;

    device const uchar *bl = w + ulong(row) * rb + ulong(ix) * 176ul;

    for (uint ib = ix; ib < nb; ib += 4u) {
        const uint xo = (ib << 8u) + y_off;
        const float2 dm = float2(*(device const half2 *)bl);
        device const ushort *sc = (device const ushort *)(bl + sc_off);
        const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
        const uchar4 h0 = *(device const uchar4 *)(bl + qh_off);
        const uchar4 h1 = *(device const uchar4 *)(bl + qh_off + 4u);

        // First half: dims 0..127 (branchless pre-scaled float4 ONCE across all BT tokens!)
        {
            const ushort sc_a = s0 & kmask1, sc_b = s2 & kmask1;
            const float sd0 = dm.x * float(sc_a & 0xFFu);
            const float sd1 = dm.x * float(sc_a >> 8u);
            const float nm0 = -dm.y * float(sc_b & 0xFFu);
            const float nm1 = -dm.y * float(sc_b >> 8u);
            const uchar4 q1a = *(device const uchar4 *)(bl + qs_off);
            const uchar4 q1b = *(device const uchar4 *)(bl + qs_off + 4u);
            const float4 wa = (float4(q1a & 0x0Fu) + float4(h0 & hm1) * hm1_s) * sd0;
            const float4 wb = (float4(q1b & 0x0Fu) + float4(h1 & hm1) * hm1_s) * sd0;
            const float4 wc = (float4(q1a >> 4u)   + float4(h0 & hm2) * hm2_s) * sd1;
            const float4 wd = (float4(q1b >> 4u)   + float4(h1 & hm2) * hm2_s) * sd1;
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    device const float *y4 = x + ulong(b) * ulong(args.k) + xo;
                    const float4 la = *(device const float4 *)(y4 + 0u);
                    const float4 lb = *(device const float4 *)(y4 + 4u);
                    const float4 lc = *(device const float4 *)(y4 + 32u);
                    const float4 ld = *(device const float4 *)(y4 + 36u);
                    const float sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
                    const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
                    const float pos = (dot(la, wa) + dot(lb, wb)) + (dot(lc, wc) + dot(ld, wd));
                    acc[b] = fma(sy0, nm0, fma(sy1, nm1, acc[b] + pos));
                }
            }
        }
        // Second half: dims 128..255
        {
            const ushort sc_c = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc_d = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
            const float sd2 = dm.x * float(sc_c & 0xFFu);
            const float sd3 = dm.x * float(sc_c >> 8u);
            const float nm2 = -dm.y * float(sc_d & 0xFFu);
            const float nm3 = -dm.y * float(sc_d >> 8u);
            const uchar4 q2a = *(device const uchar4 *)(bl + qs_off + 64u);
            const uchar4 q2b = *(device const uchar4 *)(bl + qs_off + 68u);
            const float4 wa = (float4(q2a & 0x0Fu) + float4(h0 & hm3) * hm3_s) * sd2;
            const float4 wb = (float4(q2b & 0x0Fu) + float4(h1 & hm3) * hm3_s) * sd2;
            const float4 wc = (float4(q2a >> 4u)   + float4(h0 & hm4) * hm4_s) * sd3;
            const float4 wd = (float4(q2b >> 4u)   + float4(h1 & hm4) * hm4_s) * sd3;
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    device const float *y4 = x + ulong(b) * ulong(args.k) + xo;
                    const float4 ha = *(device const float4 *)(y4 + 128u);
                    const float4 hb = *(device const float4 *)(y4 + 132u);
                    const float4 hc = *(device const float4 *)(y4 + 160u);
                    const float4 hd = *(device const float4 *)(y4 + 164u);
                    const float sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
                    const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);
                    const float pos = (dot(ha, wa) + dot(hb, wb)) + (dot(hc, wc) + dot(hd, wd));
                    acc[b] = fma(sy2, nm2, fma(sy3, nm3, acc[b] + pos));
                }
            }
        }
        bl += 4u * 176ul;
    }
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        if (b < args.n_tok) {
            const float s = simd_sum(acc[b]);
            if (lane == 0u) y[ulong(b) * ulong(args.n) + row] = s;
        }
    }
}

template [[host_name("kernel_evon_mm_q5_k_nr2_b1")]] kernel void kernel_evon_mm_q5_k_nr2_t<1u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_nr2_b2")]] kernel void kernel_evon_mm_q5_k_nr2_t<2u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_nr2_b3")]] kernel void kernel_evon_mm_q5_k_nr2_t<3u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);

// High-bandwidth L1-cached Q5_K B=1 NR0=2 (0 KiB SRAM, matches 313 GB/s evon_q5_k_mv_body<2u>).
// Grid: (ceil(n / 8), 1, 1) x (128, 1, 1)
kernel void kernel_evon_mm_q5_k_l1_nr2_b1(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint NR0 = 2u;
    constexpr ushort kmask1 = 0x3f3fu;
    constexpr ushort kmask2 = 0x0f0fu;
    constexpr ushort kmask3 = 0xc0c0u;

    const uint row0 = (tgpig * 4u + sg) * NR0;
    if (row0 >= args.n) return;

    const uint nb = args.k >> 8u;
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

    float acc[NR0] = {0.0f, 0.0f};

    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qh_lane_off = 16u + (ir << 3u);
    const uint qs_lane_off = 48u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);
    const bool full = (row0 + NR0 <= args.n);
    device const uchar *blk_r[NR0];
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const uint row = (full || row0 + r < args.n) ? (row0 + r) : row0;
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
            if (!full && row0 + r >= args.n) continue;
            device const uchar *blk = blk_r[r];
            blk_r[r] += 704u;
            const float2 dm = float2(*(device const half2 *)blk);
            device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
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
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < args.n) {
            y[row0 + r] = s;
        }
    }
}

// 64x8 Q4_K hardware MMA (exact FP32 inputs & accum, K-tile=32 -> 9 KiB SRAM)
// Unpacks all 8 (d, m) pairs ONCE per 256-block & reuses qp[0..3] per sub-block pair!
// Grid: (ceil(n / 64), 1, 1) x (128, 1, 1)
kernel void kernel_evon_mm_q4_k_mma_b8(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 64u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[64u * 32u]; // 8 KiB
    threadgroup float tg_x[32u * 8u];  // 1 KiB (total 9 KiB)

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 1u;         // 0..63 row
    const uint half_r = tid & 1u;      // 0..1
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    const uint wc = half_r << 4u;      // 0 or 16
    device const uchar *w_row = w + ulong(row) * rb;

    const uint x_k = tid >> 3u;        // 0..15
    const uint x_b = tid & 7u;         // 0..7
    const bool valid_b = x_b < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q_arr[4] = {qp[0], qp[1], qp[2], qp[3]};
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                if (valid_b) {
                    tg_x[x_k * 8u + x_b] = x[ulong(x_b) * ulong(args.k) + k_base + x_k];
                    tg_x[(x_k + 16u) * 8u + x_b] = x[ulong(x_b) * ulong(args.k) + k_base + x_k + 16u];
                } else {
                    tg_x[x_k * 8u + x_b] = 0.0f;
                    tg_x[(x_k + 16u) * 8u + x_b] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 32u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    #pragma unroll
                    for (uint c = 0u; c < 4u; ++c) {
                        dst4[c] = fma(float4((q_arr[c] >> sh) & 15u), d, m);
                    }
                } else {
                    #pragma unroll
                    for (uint c = 0u; c < 4u; ++c) dst4[c] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw0, mw1, mx;
                    simdgroup_load(mx, tg_x + ks * 8u, 8u);
                    simdgroup_load(mw0, tg_w + (sg * 16u) * 32u + ks, 32u);
                    simdgroup_multiply_accumulate(acc0, mw0, mx, acc0);
                    simdgroup_load(mw1, tg_w + (sg * 16u + 8u) * 32u + ks, 32u);
                    simdgroup_multiply_accumulate(acc1, mw1, mx, acc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc0, tg_w + (sg * 16u) * 8u, 8u);
    simdgroup_store(acc1, tg_w + (sg * 16u + 8u) * 8u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 3u, bb = i & 7u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 64x8 Q5_K hardware MMA (exact FP32 inputs & accum, K-tile=32 -> 9 KiB SRAM)
// Grid: (ceil(n / 64), 1, 1) x (128, 1, 1)
kernel void kernel_evon_mm_q5_k_mma_b8(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 64u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup float tg_w[64u * 32u];
    threadgroup float tg_x[32u * 8u];

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 1u;
    const uint half_r = tid & 1u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    const uint wc = half_r << 4u;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint x_k = tid >> 3u;
    const uint x_b = tid & 7u;
    const bool valid_b = x_b < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar4 *qhp = (device const uchar4 *)(blk + 16u + wc);
        const uchar4 qhs[4] = {qhp[0], qhp[1], qhp[2], qhp[3]};

        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint k_base = (ib << 8u) + (sub << 5u);
            if (valid_b) {
                tg_x[x_k * 8u + x_b] = x[ulong(x_b) * ulong(args.k) + k_base + x_k];
                tg_x[(x_k + 16u) * 8u + x_b] = x[ulong(x_b) * ulong(args.k) + k_base + x_k + 16u];
            } else {
                tg_x[x_k * 8u + x_b] = 0.0f;
                tg_x[(x_k + 16u) * 8u + x_b] = 0.0f;
            }
            if (valid_r) {
                uchar s0, m0;
                if (sub < 4u) { s0 = sc[sub] & 63u; m0 = sc[sub + 4u] & 63u; }
                else {
                    s0 = (sc[sub + 4u] & 15u) | ((sc[sub - 4u] >> 6u) << 4u);
                    m0 = (sc[sub + 4u] >> 4u) | ((sc[sub] >> 6u) << 4u);
                }
                const float d = dm.x * float(s0);
                const float m = -dm.y * float(m0);
                const uint sh = (sub & 1u) * 4u;
                const uchar u_mask = uchar(1u << sub);
                device const uchar4 *qp = (device const uchar4 *)(blk + 48u + ((sub >> 1u) << 5u) + wc);
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 32u + wc);
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    const uchar4 qb = qp[c];
                    const uchar4 hb = qhs[c];
                    const float4 qf = float4(((qb >> sh) & 15u) | select(uchar4(0u), uchar4(16u), (hb & u_mask) != uchar4(0u)));
                    dst4[c] = fma(qf, d, m);
                }
            } else {
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 32u + wc);
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) dst4[c] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw0, mw1, mx;
                simdgroup_load(mx, tg_x + ks * 8u, 8u);
                simdgroup_load(mw0, tg_w + (sg * 16u) * 32u + ks, 32u);
                simdgroup_multiply_accumulate(acc0, mw0, mx, acc0);
                simdgroup_load(mw1, tg_w + (sg * 16u + 8u) * 32u + ks, 32u);
                simdgroup_multiply_accumulate(acc1, mw1, mx, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc0, tg_w + (sg * 16u) * 8u, 8u);
    simdgroup_store(acc1, tg_w + (sg * 16u + 8u) * 8u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 3u, bb = i & 7u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 14. Exact-FP32 32-token Hardware MMA Kernels (BATCH_MAX = 32 Prefill!)
//     All <= 8 KiB threadgroup SRAM, zero spills, exact simdgroup_matrix FP32.
// ---------------------------------------------------------------------------

// 32x32 Q4_K hardware MMA: Grid (ceil(n / 32), 1, 1) x (128, 1, 1) | 8 KiB SRAM
kernel void kernel_evon_mm_q4_k_mma_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[32u * 32u]; // 4 KiB
    threadgroup float tg_x[32u * 32u]; // 4 KiB (total 8 KiB)

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;         // 0..31 row
    const uint wc = (tid & 3u) << 3u;  // 0, 8, 16, 24 col
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;         // 0..31 token
    const uint xk = (tid & 3u) << 3u;  // 0, 8, 16, 24
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(xk + 0u) * 32u + xb] = x0.x;
                    tg_x[(xk + 1u) * 32u + xb] = x0.y;
                    tg_x[(xk + 2u) * 32u + xb] = x0.z;
                    tg_x[(xk + 3u) * 32u + xb] = x0.w;
                    tg_x[(xk + 4u) * 32u + xb] = x1.x;
                    tg_x[(xk + 5u) * 32u + xb] = x1.y;
                    tg_x[(xk + 6u) * 32u + xb] = x1.z;
                    tg_x[(xk + 7u) * 32u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 32u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 32u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dst4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx0, mx1, mx2, mx3;
                    simdgroup_load(mw, tg_w + (sg * 8u) * 32u + ks, 32u);
                    simdgroup_load(mx0, tg_x + ks * 32u +  0u, 32u);
                    simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                    simdgroup_load(mx1, tg_x + ks * 32u +  8u, 32u);
                    simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                    simdgroup_load(mx2, tg_x + ks * 32u + 16u, 32u);
                    simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                    simdgroup_load(mx3, tg_x + ks * 32u + 24u, 32u);
                    simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc0, tg_w + (sg * 8u) * 32u +  0u, 32u);
    simdgroup_store(acc1, tg_w + (sg * 8u) * 32u +  8u, 32u);
    simdgroup_store(acc2, tg_w + (sg * 8u) * 32u + 16u, 32u);
    simdgroup_store(acc3, tg_w + (sg * 8u) * 32u + 24u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 32x32 Q5_K hardware MMA: Grid (ceil(n / 32), 1, 1) x (128, 1, 1) | 8 KiB SRAM
kernel void kernel_evon_mm_q5_k_mma_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup float tg_w[32u * 32u]; // 4 KiB
    threadgroup float tg_x[32u * 32u]; // 4 KiB (total 8 KiB)

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;         // 0..31 row
    const uint wc = (tid & 3u) << 3u;  // 0, 8, 16, 24 col
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar4 *qhp = (device const uchar4 *)(blk + 16u + wc);
        const uchar4 qh0 = qhp[0], qh1 = qhp[1];
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 48u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(xk + 0u) * 32u + xb] = x0.x;
                    tg_x[(xk + 1u) * 32u + xb] = x0.y;
                    tg_x[(xk + 2u) * 32u + xb] = x0.z;
                    tg_x[(xk + 3u) * 32u + xb] = x0.w;
                    tg_x[(xk + 4u) * 32u + xb] = x1.x;
                    tg_x[(xk + 5u) * 32u + xb] = x1.y;
                    tg_x[(xk + 6u) * 32u + xb] = x1.z;
                    tg_x[(xk + 7u) * 32u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 32u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 32u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    const uchar u_mask = uchar(1u << sub);
                    const float4 qf0 = float4(((q0 >> sh) & 15u) | select(uchar4(0u), uchar4(16u), (qh0 & u_mask) != uchar4(0u)));
                    const float4 qf1 = float4(((q1 >> sh) & 15u) | select(uchar4(0u), uchar4(16u), (qh1 & u_mask) != uchar4(0u)));
                    dst4[0] = fma(qf0, d, m);
                    dst4[1] = fma(qf1, d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx0, mx1, mx2, mx3;
                    simdgroup_load(mw, tg_w + (sg * 8u) * 32u + ks, 32u);
                    simdgroup_load(mx0, tg_x + ks * 32u +  0u, 32u);
                    simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                    simdgroup_load(mx1, tg_x + ks * 32u +  8u, 32u);
                    simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                    simdgroup_load(mx2, tg_x + ks * 32u + 16u, 32u);
                    simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                    simdgroup_load(mx3, tg_x + ks * 32u + 24u, 32u);
                    simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc0, tg_w + (sg * 8u) * 32u +  0u, 32u);
    simdgroup_store(acc1, tg_w + (sg * 8u) * 32u +  8u, 32u);
    simdgroup_store(acc2, tg_w + (sg * 8u) * 32u + 16u, 32u);
    simdgroup_store(acc3, tg_w + (sg * 8u) * 32u + 24u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 8x32 Q8_0 hardware MMA HC down: Grid (ceil(total_n / 8), 1, 1) x (128, 1, 1) | 5 KiB SRAM
// Each simdgroup owns 8 tokens -> ZERO cross-sg reduction!
kernel void kernel_evon_hc_down_q8_0_mma_b32(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg * 8u;
    if (row_base >= total_n) return;
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup float tg_w[8u * 32u];  // 1 KiB
    threadgroup float tg_x[32u * 32u]; // 4 KiB (total 5 KiB)

    const uint wr = tid >> 3u;         // 0..7
    const uint wc = (tid & 7u) << 2u;  // 0, 4, .., 28
    const bool valid_r = (row_base + wr) < total_n;
    const uint row = min(row_base + wr, total_n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;         // 0..31
    const uint xk = (tid & 3u) << 3u;  // 0, 8, 16, 24
    const bool valid_b = xb < args.n_tok;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0u; ib < nb; ++ib) {
        if (tid < 64u) {
            threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 32u + wc);
            if (valid_r) {
                device const uchar *blk = w_row + ulong(ib) * 34ul;
                const float d = evb_half_load(blk);
                dst4[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
            } else {
                dst4[0] = float4(0.0f);
            }
        }
        const uint k_base = ib << 5u;
        if (valid_b) {
            device const float4 *xp4 = (device const float4 *)(xn + ulong(xb) * ulong(k) + k_base + xk);
            const float4 x0 = xp4[0], x1 = xp4[1];
            tg_x[(xk + 0u) * 32u + xb] = x0.x;
            tg_x[(xk + 1u) * 32u + xb] = x0.y;
            tg_x[(xk + 2u) * 32u + xb] = x0.z;
            tg_x[(xk + 3u) * 32u + xb] = x0.w;
            tg_x[(xk + 4u) * 32u + xb] = x1.x;
            tg_x[(xk + 5u) * 32u + xb] = x1.y;
            tg_x[(xk + 6u) * 32u + xb] = x1.z;
            tg_x[(xk + 7u) * 32u + xb] = x1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 32u + xb] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, tg_w + ks, 32u);
            simdgroup_load(mx, tg_x + ks * 32u + sg * 8u, 32u);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, tg_x + sg * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256u; i += 128u) {
        const uint s_idx = i >> 6u;
        const uint loc = i & 63u;
        const uint rr = loc >> 3u;
        const uint bb = s_idx * 8u + (loc & 7u);
        const uint out_r = row_base + rr;
        if (bb < args.n_tok && out_r < total_n) {
            const float u = tg_x[i] * args.inv_hc;
            if (out_r < args.n_lo) {
                lo_out[ulong(bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            } else {
                inj_out[ulong(bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 15. Stage 2C-3G: b32 Hardware MMA for hc_up_mix, ffn_router_shexp,
//     ffn_shexp_down, plus High-Bandwidth lm_head Q5_K B=1 (NR0=2 + tg_x).
// ---------------------------------------------------------------------------

// 32x32 Q4_K HC up_mix hardware MMA (all 4 streams, exact FP32, 12 KiB SRAM).
// Grid: (ceil(n_embd / 32), 1, 1) x (128, 1, 1)
kernel void kernel_evon_hc_up_mix_q4_k_mma_b32(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;

    threadgroup float tg_w[32u * 32u];   // 4 KiB
    threadgroup float tg_x[32u * 32u];   // 4 KiB
    threadgroup float tg_out[32u * 32u]; // 4 KiB (total 12 KiB)

    for (uint i = tid; i < 1024u; i += 128u) tg_out[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint wr = tid >> 2u;         // 0..31 row
    const uint wc = (tid & 3u) << 3u;  // 0, 8, 16, 24
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);

    const uint xb = tid >> 2u;         // 0..31 token
    const uint xk = (tid & 3u) << 3u;  // 0, 8, 16, 24
    const bool valid_b = xb < args.n_tok;
    const uint hc_dim = args.n_embd * 4u;

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const uchar *blk = w_up + ulong(s * args.n_embd + r_clamped) * 144ul;
        float ds[8], ms[8];
        if (valid_r) {
            const float2 dm = float2(*(device const half2 *)blk);
            device const uchar *sc = blk + 4u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                ds[j] = dm.x * float(sc[j] & 63u);
                ms[j] = -dm.y * float(sc[j + 4u] & 63u);
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                ds[j] = dm.x * float((sc[j + 4u] & 15u) | ((sc[j - 4u] >> 6u) << 4u));
                ms[j] = -dm.y * float((sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = sub << 5u;
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(lo + ulong(xb) * 256ul + k_base + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(xk + 0u) * 32u + xb] = x0.x;
                    tg_x[(xk + 1u) * 32u + xb] = x0.y;
                    tg_x[(xk + 2u) * 32u + xb] = x0.z;
                    tg_x[(xk + 3u) * 32u + xb] = x0.w;
                    tg_x[(xk + 4u) * 32u + xb] = x1.x;
                    tg_x[(xk + 5u) * 32u + xb] = x1.y;
                    tg_x[(xk + 6u) * 32u + xb] = x1.z;
                    tg_x[(xk + 7u) * 32u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 32u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 32u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dst4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx0, mx1, mx2, mx3;
                    simdgroup_load(mw, tg_w + (sg * 8u) * 32u + ks, 32u);
                    simdgroup_load(mx0, tg_x + ks * 32u +  0u, 32u);
                    simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                    simdgroup_load(mx1, tg_x + ks * 32u +  8u, 32u);
                    simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                    simdgroup_load(mx2, tg_x + ks * 32u + 16u, 32u);
                    simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                    simdgroup_load(mx3, tg_x + ks * 32u + 24u, 32u);
                    simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_store(acc0, tg_w + (sg * 8u) * 32u +  0u, 32u);
        simdgroup_store(acc1, tg_w + (sg * 8u) * 32u +  8u, 32u);
        simdgroup_store(acc2, tg_w + (sg * 8u) * 32u + 16u, 32u);
        simdgroup_store(acc3, tg_w + (sg * 8u) * 32u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 1024u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
                const float xv = xn[ulong(bb) * ulong(hc_dim) + s * args.n_embd + row_base + rr];
                tg_out[i] += xv * evb_sigmoid(tg_w[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            mixed_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_out[i] * args.inv_hc;
        }
    }
}

// Combined F32 router + F32 shexp_gate + Q8_0 shexp gate/up/SiLU (b32 hardware MMA).
// Grid: (ceil(n_expert / 16) + ceil(n_ff_shexp / 16), 1, 1) x (128, 1, 1) | 8 KiB SRAM
kernel void kernel_evon_ffn_router_shexp_mma_b32(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const float *w_router      [[buffer(1)]],
        device const float *w_shexp_gate  [[buffer(2)]],
        device const uchar *wg_shexp      [[buffer(3)]],
        device const uchar *wu_shexp      [[buffer(4)]],
        device const float *x_mixed       [[buffer(5)]],
        device float *router_logits       [[buffer(6)]],
        device float *shexp_gate_out      [[buffer(7)]],
        device float *shexp_mid_out       [[buffer(8)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint k = args.n_embd;
    const uint n_exp_tgs = (args.n_expert + 15u) >> 4u;

    threadgroup float tg_x[32u * 32u];  // 4 KiB
    threadgroup float tg_wg[16u * 32u]; // 2 KiB
    threadgroup float tg_wu[16u * 32u]; // 2 KiB (total 8 KiB)

    const uint xb = tid >> 2u;         // 0..31 token
    const uint xk = (tid & 3u) << 3u;  // 0, 8, 16, 24
    const bool valid_b = xb < args.n_tok;

    const uint wr = tid >> 3u;         // 0..15 row
    const uint wc = (tid & 7u) << 2u;  // 0, 4, .., 28

    if (tg < n_exp_tgs) {
        const uint row_base = tg * 16u;
        const bool valid_r = (row_base + wr) < args.n_expert;
        const uint r_clamped = min(row_base + wr, args.n_expert - 1u);
        device const float *w_row = w_router + ulong(r_clamped) * ulong(k);

        // sg 0,1 handle b_off=0 (tokens 0..15), sg 2,3 handle b_off=16 (tokens 16..31)
        const uint b_off = (sg >> 1u) * 16u;
        const uint r_off = (sg & 1u) * 8u;
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        float gate_local = 0.0f;
        const bool do_gate = (tg == 0u);

        for (uint k_base = 0u; k_base < k; k_base += 32u) {
            if (valid_b) {
                device const float4 *xp4 = (device const float4 *)(x_mixed + ulong(xb) * ulong(k) + k_base + xk);
                const float4 x0 = xp4[0], x1 = xp4[1];
                tg_x[(xk + 0u) * 32u + xb] = x0.x;
                tg_x[(xk + 1u) * 32u + xb] = x0.y;
                tg_x[(xk + 2u) * 32u + xb] = x0.z;
                tg_x[(xk + 3u) * 32u + xb] = x0.w;
                tg_x[(xk + 4u) * 32u + xb] = x1.x;
                tg_x[(xk + 5u) * 32u + xb] = x1.y;
                tg_x[(xk + 6u) * 32u + xb] = x1.z;
                tg_x[(xk + 7u) * 32u + xb] = x1.w;
                if (do_gate) {
                    device const float4 *gp4 = (device const float4 *)(w_shexp_gate + k_base + xk);
                    gate_local = fma(dot(gp4[0], x0), 1.0f, fma(dot(gp4[1], x1), 1.0f, gate_local));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 32u + xb] = 0.0f;
            }
            threadgroup float4 *dst4 = (threadgroup float4 *)(tg_wg + wr * 32u + wc);
            if (valid_r) {
                dst4[0] = *(device const float4 *)(w_row + k_base + wc);
            } else {
                dst4[0] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx0, mx1;
                simdgroup_load(mw, tg_wg + r_off * 32u + ks, 32u);
                simdgroup_load(mx0, tg_x + ks * 32u + b_off, 32u);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_load(mx1, tg_x + ks * 32u + b_off + 8u, 32u);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (do_gate) {
            // 4 consecutive lanes share one token `xb = tid >> 2`
            gate_local += simd_shuffle_xor(gate_local, 2u);
            gate_local += simd_shuffle_xor(gate_local, 1u);
            if ((tid & 3u) == 0u && valid_b) {
                shexp_gate_out[xb] = evb_sigmoid(gate_local);
            }
        }
        simdgroup_store(acc0, tg_wg + r_off * 32u + b_off, 32u);
        simdgroup_store(acc1, tg_wg + r_off * 32u + b_off + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 512u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_expert) {
                router_logits[ulong(bb) * ulong(args.n_expert) + row_base + rr] = tg_wg[i];
            }
        }
    } else {
        const uint row_base = (tg - n_exp_tgs) * 16u;
        if (row_base >= args.n_ff_shexp) return;
        const bool valid_r = (row_base + wr) < args.n_ff_shexp;
        const uint r_clamped = min(row_base + wr, args.n_ff_shexp - 1u);
        const uint nb = k >> 5u;
        const ulong rb = ulong(nb) * 34ul;
        device const uchar *wg_row = wg_shexp + ulong(r_clamped) * rb;
        device const uchar *wu_row = wu_shexp + ulong(r_clamped) * rb;

        // sg 0,1 compute gate[rows 0..15, tok 0..31]; sg 2,3 compute up[rows 0..15, tok 0..31]
        const bool is_up = (sg >= 2u);
        const uint r_off = (sg & 1u) * 8u;
        threadgroup float *tg_src = is_up ? tg_wu : tg_wg;
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint ib = 0u; ib < nb; ++ib) {
            const uint k_base = ib << 5u;
            if (valid_b) {
                device const float4 *xp4 = (device const float4 *)(x_mixed + ulong(xb) * ulong(k) + k_base + xk);
                const float4 x0 = xp4[0], x1 = xp4[1];
                tg_x[(xk + 0u) * 32u + xb] = x0.x;
                tg_x[(xk + 1u) * 32u + xb] = x0.y;
                tg_x[(xk + 2u) * 32u + xb] = x0.z;
                tg_x[(xk + 3u) * 32u + xb] = x0.w;
                tg_x[(xk + 4u) * 32u + xb] = x1.x;
                tg_x[(xk + 5u) * 32u + xb] = x1.y;
                tg_x[(xk + 6u) * 32u + xb] = x1.z;
                tg_x[(xk + 7u) * 32u + xb] = x1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 32u + xb] = 0.0f;
            }
            threadgroup float4 *dg4 = (threadgroup float4 *)(tg_wg + wr * 32u + wc);
            threadgroup float4 *du4 = (threadgroup float4 *)(tg_wu + wr * 32u + wc);
            if (valid_r) {
                device const uchar *bg = wg_row + ulong(ib) * 34ul;
                device const uchar *bu = wu_row + ulong(ib) * 34ul;
                dg4[0] = float4(char4(*(device const packed_char4 *)(bg + 2u + wc))) * evb_half_load(bg);
                du4[0] = float4(char4(*(device const packed_char4 *)(bu + 2u + wc))) * evb_half_load(bu);
            } else {
                dg4[0] = float4(0.0f);
                du4[0] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx0, mx1, mx2, mx3;
                simdgroup_load(mw, tg_src + r_off * 32u + ks, 32u);
                simdgroup_load(mx0, tg_x + ks * 32u +  0u, 32u);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_load(mx1, tg_x + ks * 32u +  8u, 32u);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                simdgroup_load(mx2, tg_x + ks * 32u + 16u, 32u);
                simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                simdgroup_load(mx3, tg_x + ks * 32u + 24u, 32u);
                simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, tg_src + r_off * 32u +  0u, 32u);
        simdgroup_store(acc1, tg_src + r_off * 32u +  8u, 32u);
        simdgroup_store(acc2, tg_src + r_off * 32u + 16u, 32u);
        simdgroup_store(acc3, tg_src + r_off * 32u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 512u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_ff_shexp) {
                shexp_mid_out[ulong(bb) * ulong(args.n_ff_shexp) + row_base + rr] =
                    evb_silu(tg_wg[i]) * tg_wu[i];
            }
        }
    }
}

// 32x32 Q8_0 shexp_down hardware MMA scaled by shexp_gate[b].
// Grid: (ceil(n_embd / 32), 1, 1) x (128, 1, 1) | 8 KiB SRAM
kernel void kernel_evon_ffn_shexp_down_q8_0_mma_b32(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const uchar *wd_shexp      [[buffer(1)]],
        device const float *shexp_mid     [[buffer(2)]],
        device const float *shexp_gate    [[buffer(3)]],
        device float *blk_out             [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n_embd) return;
    const uint k = args.n_ff_shexp;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup float tg_w[32u * 32u]; // 4 KiB
    threadgroup float tg_x[32u * 32u]; // 4 KiB (total 8 KiB)

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;         // 0..31 row
    const uint wc = (tid & 3u) << 3u;  // 0, 8, 16, 24
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);
    device const uchar *w_row = wd_shexp + ulong(r_clamped) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        const uint k_base = ib << 5u;
        if (valid_b) {
            device const float4 *xp4 = (device const float4 *)(shexp_mid + ulong(xb) * ulong(k) + k_base + xk);
            const float4 x0 = xp4[0], x1 = xp4[1];
            tg_x[(xk + 0u) * 32u + xb] = x0.x;
            tg_x[(xk + 1u) * 32u + xb] = x0.y;
            tg_x[(xk + 2u) * 32u + xb] = x0.z;
            tg_x[(xk + 3u) * 32u + xb] = x0.w;
            tg_x[(xk + 4u) * 32u + xb] = x1.x;
            tg_x[(xk + 5u) * 32u + xb] = x1.y;
            tg_x[(xk + 6u) * 32u + xb] = x1.z;
            tg_x[(xk + 7u) * 32u + xb] = x1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 32u + xb] = 0.0f;
        }
        threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 32u + wc);
        if (valid_r) {
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = evb_half_load(blk);
            dst4[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
            dst4[1] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc + 4u))) * d;
        } else {
            dst4[0] = float4(0.0f);
            dst4[1] = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx0, mx1, mx2, mx3;
            simdgroup_load(mw, tg_w + (sg * 8u) * 32u + ks, 32u);
            simdgroup_load(mx0, tg_x + ks * 32u +  0u, 32u);
            simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            simdgroup_load(mx1, tg_x + ks * 32u +  8u, 32u);
            simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            simdgroup_load(mx2, tg_x + ks * 32u + 16u, 32u);
            simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
            simdgroup_load(mx3, tg_x + ks * 32u + 24u, 32u);
            simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc0, tg_w + (sg * 8u) * 32u +  0u, 32u);
    simdgroup_store(acc1, tg_w + (sg * 8u) * 32u +  8u, 32u);
    simdgroup_store(acc2, tg_w + (sg * 8u) * 32u + 16u, 32u);
    simdgroup_store(acc3, tg_w + (sg * 8u) * 32u + 24u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            blk_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_w[i] * shexp_gate[bb];
        }
    }
}

// High-bandwidth lm_head Q5_K B=1: tg_x[2048] + NR0=2 rows/simdgroup, uchar4->half4 pre-unpack.
// Grid: (256, 1, 1) x (256, 1, 1) -> 2048 simdgroups total | 8 KiB SRAM
kernel void kernel_evon_lm_head_q5_k_b1(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint n_tgs [[threadgroups_per_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    threadgroup float tg_x[2048];
    const uint k4 = args.k >> 2u;
    device const float4 *x4 = (device const float4 *)x;
    threadgroup float4 *tx4 = (threadgroup float4 *)tg_x;
    for (uint i = tid; i < k4; i += 256u) {
        tx4[i] = x4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;
    const uint ix = lane >> 3u, it = lane & 7u, iq = it >> 2u, ir = it & 3u;

    const uchar hm1 = uchar(1u << (2u * iq));
    const uchar hm2 = uchar(hm1 << 1u);
    const uchar hm3 = uchar(hm1 << 4u);
    const uchar hm4 = uchar(hm2 << 4u);

    const uint y_off = (iq << 6u) + (ir << 3u);
    const uint qh_off = 16u + (ir << 3u);
    const uint qs_off = 48u + (iq << 5u) + (ir << 3u);
    const uint sc_off = 4u + (iq << 1u);

    const uint total_sg = n_tgs * 8u;
    const uint sg_g = tg_id * 8u + sg;

    for (uint row0 = sg_g * 2u; row0 < args.n; row0 += total_sg * 2u) {
        const bool has1 = (row0 + 1u) < args.n;
        device const uchar *bl0 = w + ulong(row0) * rb + ulong(ix) * 176ul;
        device const uchar *bl1 = w + ulong(has1 ? (row0 + 1u) : row0) * rb + ulong(ix) * 176ul;
        float acc0 = 0.0f, acc1 = 0.0f;

        for (uint ib = ix; ib < nb; ib += 4u) {
            threadgroup const float *y4 = tg_x + (ib << 8u) + y_off;
            const float4 la = *(threadgroup const float4 *)(y4 + 0u);
            const float4 lb = *(threadgroup const float4 *)(y4 + 4u);
            const float4 lc = *(threadgroup const float4 *)(y4 + 32u);
            const float4 ld = *(threadgroup const float4 *)(y4 + 36u);
            const float sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
            const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);

            const float4 ha = *(threadgroup const float4 *)(y4 + 128u);
            const float4 hb = *(threadgroup const float4 *)(y4 + 132u);
            const float4 hc = *(threadgroup const float4 *)(y4 + 160u);
            const float4 hd = *(threadgroup const float4 *)(y4 + 164u);
            const float sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
            const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);

            // Row 0
            {
                const float2 dm = float2(*(device const half2 *)bl0);
                device const ushort *sc = (device const ushort *)(bl0 + sc_off);
                const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
                const uchar4 h0 = *(device const uchar4 *)(bl0 + qh_off);
                const uchar4 h1 = *(device const uchar4 *)(bl0 + qh_off + 4u);
                const ushort sc_a = s0 & kmask1, sc_b = s2 & kmask1;
                const ushort sc_c = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
                const ushort sc_d = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
                const uchar4 q1a = *(device const uchar4 *)(bl0 + qs_off);
                const uchar4 q1b = *(device const uchar4 *)(bl0 + qs_off + 4u);
                const half4 wa0 = half4((q1a & 0x0Fu) | select(uchar4(0u), uchar4(16u), (h0 & hm1) != uchar4(0u)));
                const half4 wb0 = half4((q1b & 0x0Fu) | select(uchar4(0u), uchar4(16u), (h1 & hm1) != uchar4(0u)));
                const half4 wc0 = half4((q1a >> 4u)   | select(uchar4(0u), uchar4(16u), (h0 & hm2) != uchar4(0u)));
                const half4 wd0 = half4((q1b >> 4u)   | select(uchar4(0u), uchar4(16u), (h1 & hm2) != uchar4(0u)));
                const float pos0 = fma(float(sc_a & 0xFFu), dot(la, float4(wa0)) + dot(lb, float4(wb0)),
                                       float(sc_a >> 8u) * (dot(lc, float4(wc0)) + dot(ld, float4(wd0))));
                const float neg0 = fma(sy0, float(sc_b & 0xFFu), sy1 * float(sc_b >> 8u));
                acc0 = fma(dm.x, pos0, fma(-dm.y, neg0, acc0));

                const uchar4 q2a = *(device const uchar4 *)(bl0 + qs_off + 64u);
                const uchar4 q2b = *(device const uchar4 *)(bl0 + qs_off + 68u);
                const half4 wa1 = half4((q2a & 0x0Fu) | select(uchar4(0u), uchar4(16u), (h0 & hm3) != uchar4(0u)));
                const half4 wb1 = half4((q2b & 0x0Fu) | select(uchar4(0u), uchar4(16u), (h1 & hm3) != uchar4(0u)));
                const half4 wc1 = half4((q2a >> 4u)   | select(uchar4(0u), uchar4(16u), (h0 & hm4) != uchar4(0u)));
                const half4 wd1 = half4((q2b >> 4u)   | select(uchar4(0u), uchar4(16u), (h1 & hm4) != uchar4(0u)));
                const float pos1 = fma(float(sc_c & 0xFFu), dot(ha, float4(wa1)) + dot(hb, float4(wb1)),
                                       float(sc_c >> 8u) * (dot(hc, float4(wc1)) + dot(hd, float4(wd1))));
                const float neg1 = fma(sy2, float(sc_d & 0xFFu), sy3 * float(sc_d >> 8u));
                acc0 = fma(dm.x, pos1, fma(-dm.y, neg1, acc0));
            }
            // Row 1
            if (has1) {
                const float2 dm = float2(*(device const half2 *)bl1);
                device const ushort *sc = (device const ushort *)(bl1 + sc_off);
                const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
                const uchar4 h0 = *(device const uchar4 *)(bl1 + qh_off);
                const uchar4 h1 = *(device const uchar4 *)(bl1 + qh_off + 4u);
                const ushort sc_a = s0 & kmask1, sc_b = s2 & kmask1;
                const ushort sc_c = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
                const ushort sc_d = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
                const uchar4 q1a = *(device const uchar4 *)(bl1 + qs_off);
                const uchar4 q1b = *(device const uchar4 *)(bl1 + qs_off + 4u);
                const half4 wa0 = half4((q1a & 0x0Fu) | select(uchar4(0u), uchar4(16u), (h0 & hm1) != uchar4(0u)));
                const half4 wb0 = half4((q1b & 0x0Fu) | select(uchar4(0u), uchar4(16u), (h1 & hm1) != uchar4(0u)));
                const half4 wc0 = half4((q1a >> 4u)   | select(uchar4(0u), uchar4(16u), (h0 & hm2) != uchar4(0u)));
                const half4 wd0 = half4((q1b >> 4u)   | select(uchar4(0u), uchar4(16u), (h1 & hm2) != uchar4(0u)));
                const float pos0 = fma(float(sc_a & 0xFFu), dot(la, float4(wa0)) + dot(lb, float4(wb0)),
                                       float(sc_a >> 8u) * (dot(lc, float4(wc0)) + dot(ld, float4(wd0))));
                const float neg0 = fma(sy0, float(sc_b & 0xFFu), sy1 * float(sc_b >> 8u));
                acc1 = fma(dm.x, pos0, fma(-dm.y, neg0, acc1));

                const uchar4 q2a = *(device const uchar4 *)(bl1 + qs_off + 64u);
                const uchar4 q2b = *(device const uchar4 *)(bl1 + qs_off + 68u);
                const half4 wa1 = half4((q2a & 0x0Fu) | select(uchar4(0u), uchar4(16u), (h0 & hm3) != uchar4(0u)));
                const half4 wb1 = half4((q2b & 0x0Fu) | select(uchar4(0u), uchar4(16u), (h1 & hm3) != uchar4(0u)));
                const half4 wc1 = half4((q2a >> 4u)   | select(uchar4(0u), uchar4(16u), (h0 & hm4) != uchar4(0u)));
                const half4 wd1 = half4((q2b >> 4u)   | select(uchar4(0u), uchar4(16u), (h1 & hm4) != uchar4(0u)));
                const float pos1 = fma(float(sc_c & 0xFFu), dot(ha, float4(wa1)) + dot(hb, float4(wb1)),
                                       float(sc_c >> 8u) * (dot(hc, float4(wc1)) + dot(hd, float4(wd1))));
                const float neg1 = fma(sy2, float(sc_d & 0xFFu), sy3 * float(sc_d >> 8u));
                acc1 = fma(dm.x, pos1, fma(-dm.y, neg1, acc1));
            }
            bl0 += 4u * 176ul;
            bl1 += 4u * 176ul;
        }
        const float s0 = simd_sum(acc0);
        const float s1 = simd_sum(acc1);
        if (lane == 0u) {
            y[row0] = s0;
            if (has1) y[row0 + 1u] = s1;
        }
    }
}

// ===========================================================================
// Stage 2C-4E: tg_x-Tiled NR0=2 Q4_K / Q5_K & 4-Row hc_down Q8_0 (B=2, 3, 4)
// Eliminates L1D thrashing of x[BT * k] across thousands of TGs!
// ===========================================================================

// Grid: (ceil(n / 16), 1, 1) x (256, 1, 1) -> 8 sgs x NR0=2 = 16 rows/TG
// Stages 4 Q4_K superblocks (1024 floats) x BT tokens in threadgroup SRAM.
template <uint BT>
kernel void kernel_evon_mm_q4_k_tile_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    const uint row0 = (tg_id * 8u + sg) * 2u;
    const bool valid_r0 = row0 < args.n;
    const bool has_r1 = (row0 + 1u) < args.n;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;
    const uint ix = lane >> 3u, it = lane & 7u, iq = it >> 2u, ir = it & 3u;
    const uint y_off = (iq << 6u) + (ir << 3u);
    const uint qs_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_off = 4u + (iq << 1u);

    threadgroup float tg_x[BT * 1024u];
    float acc0[BT], acc1[BT];
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    const uint safe_r0 = valid_r0 ? row0 : 0u;
    const uint safe_r1 = has_r1 ? (row0 + 1u) : safe_r0;
    device const uchar *bl0 = w + ulong(safe_r0) * rb + ulong(ix) * 144ul;
    device const uchar *bl1 = w + ulong(safe_r1) * rb + ulong(ix) * 144ul;

    for (uint ib_base = 0u; ib_base < nb; ib_base += 4u) {
        const uint k_base = ib_base << 8u;
        const uint k_rem = args.k - k_base;
        const uint tid4 = tid << 2u;
        if (tid4 < k_rem) {
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                *(threadgroup float4 *)(tg_x + b * 1024u + tid4) =
                    (b < args.n_tok)
                        ? *(device const float4 *)(x + ulong(b) * ulong(args.k) + k_base + tid4)
                        : float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ib = ib_base + ix;
        if (valid_r0 && ib < nb) {
            const float2 d0 = float2(*(device const half2 *)bl0);
            const float2 d1 = float2(*(device const half2 *)bl1);
            device const ushort *sc0 = (device const ushort *)(bl0 + sc_off);
            device const ushort *sc1 = (device const ushort *)(bl1 + sc_off);
            const ushort s0_0 = sc0[0], s0_2 = sc0[2], s0_4 = sc0[4];
            const ushort s1_0 = sc1[0], s1_2 = sc1[2], s1_4 = sc1[4];
            const uint xo_tg = (ix << 8u) + y_off;

            // First half: dims 0..127
            {
                const ushort sc0_a = s0_0 & kmask1, sc0_b = s0_2 & kmask1;
                const ushort sc1_a = s1_0 & kmask1, sc1_b = s1_2 & kmask1;
                const float2 dv0 = float2(float(sc0_a & 0xFFu), float(sc0_a >> 8u) * (1.0f / 16.0f));
                const float2 mv0 = float2(float(sc0_b & 0xFFu), float(sc0_b >> 8u));
                const float2 dv1 = float2(float(sc1_a & 0xFFu), float(sc1_a >> 8u) * (1.0f / 16.0f));
                const float2 mv1 = float2(float(sc1_b & 0xFFu), float(sc1_b >> 8u));
                const ushort4 q10 = *(device const ushort4 *)(bl0 + qs_off);
                const ushort4 q11 = *(device const ushort4 *)(bl1 + qs_off);
                #pragma unroll
                for (uint b = 0u; b < BT; ++b) {
                    if (b < args.n_tok) {
                        threadgroup const float *y4 = tg_x + b * 1024u + xo_tg;
                        const float4 la = *(threadgroup const float4 *)(y4 + 0u);
                        const float4 lb = *(threadgroup const float4 *)(y4 + 4u);
                        const float4 lc = *(threadgroup const float4 *)(y4 + 32u);
                        const float4 ld = *(threadgroup const float4 *)(y4 + 36u);
                        const float sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
                        const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
                        const float4 ye0 = float4(la.x, la.z, lb.x, lb.z), yo0 = float4(la.y, la.w, lb.y, lb.w);
                        const float4 ye1 = float4(lc.x, lc.z, ld.x, ld.z), yo1 = float4(lc.y, lc.w, ld.y, ld.w);
                        const float p0 = fma(dv0.x, fma(dot(yo0, float4(q10 & 0x0F00u)), 1.0f / 256.0f, dot(ye0, float4(q10 & 0x000Fu))),
                                             dv0.y * fma(dot(yo1, float4(q10 & 0xF000u)), 1.0f / 256.0f, dot(ye1, float4(q10 & 0x00F0u))));
                        acc0[b] = fma(d0.x, p0, fma(-d0.y, fma(sy0, mv0.x, sy1 * mv0.y), acc0[b]));
                        if (has_r1) {
                            const float p1 = fma(dv1.x, fma(dot(yo0, float4(q11 & 0x0F00u)), 1.0f / 256.0f, dot(ye0, float4(q11 & 0x000Fu))),
                                                 dv1.y * fma(dot(yo1, float4(q11 & 0xF000u)), 1.0f / 256.0f, dot(ye1, float4(q11 & 0x00F0u))));
                            acc1[b] = fma(d1.x, p1, fma(-d1.y, fma(sy0, mv1.x, sy1 * mv1.y), acc1[b]));
                        }
                    }
                }
            }
            // Second half: dims 128..255
            {
                const ushort sc0_c = ((s0_4 >> 0u) & kmask2) | ((s0_0 & kmask3) >> 2u);
                const ushort sc0_d = ((s0_4 >> 4u) & kmask2) | ((s0_2 & kmask3) >> 2u);
                const ushort sc1_c = ((s1_4 >> 0u) & kmask2) | ((s1_0 & kmask3) >> 2u);
                const ushort sc1_d = ((s1_4 >> 4u) & kmask2) | ((s1_2 & kmask3) >> 2u);
                const float2 dv0 = float2(float(sc0_c & 0xFFu), float(sc0_c >> 8u) * (1.0f / 16.0f));
                const float2 mv0 = float2(float(sc0_d & 0xFFu), float(sc0_d >> 8u));
                const float2 dv1 = float2(float(sc1_c & 0xFFu), float(sc1_c >> 8u) * (1.0f / 16.0f));
                const float2 mv1 = float2(float(sc1_d & 0xFFu), float(sc1_d >> 8u));
                const ushort4 q20 = *(device const ushort4 *)(bl0 + qs_off + 64u);
                const ushort4 q21 = *(device const ushort4 *)(bl1 + qs_off + 64u);
                #pragma unroll
                for (uint b = 0u; b < BT; ++b) {
                    if (b < args.n_tok) {
                        threadgroup const float *y4 = tg_x + b * 1024u + xo_tg;
                        const float4 ha = *(threadgroup const float4 *)(y4 + 128u);
                        const float4 hb = *(threadgroup const float4 *)(y4 + 132u);
                        const float4 hc = *(threadgroup const float4 *)(y4 + 160u);
                        const float4 hd = *(threadgroup const float4 *)(y4 + 164u);
                        const float sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
                        const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);
                        const float4 he0 = float4(ha.x, ha.z, hb.x, hb.z), ho0 = float4(ha.y, ha.w, hb.y, hb.w);
                        const float4 he1 = float4(hc.x, hc.z, hd.x, hd.z), ho1 = float4(hc.y, hc.w, hd.y, hd.w);
                        const float p0 = fma(dv0.x, fma(dot(ho0, float4(q20 & 0x0F00u)), 1.0f / 256.0f, dot(he0, float4(q20 & 0x000Fu))),
                                             dv0.y * fma(dot(ho1, float4(q20 & 0xF000u)), 1.0f / 256.0f, dot(he1, float4(q20 & 0x00F0u))));
                        acc0[b] = fma(d0.x, p0, fma(-d0.y, fma(sy2, mv0.x, sy3 * mv0.y), acc0[b]));
                        if (has_r1) {
                            const float p1 = fma(dv1.x, fma(dot(ho0, float4(q21 & 0x0F00u)), 1.0f / 256.0f, dot(he0, float4(q21 & 0x000Fu))),
                                                 dv1.y * fma(dot(ho1, float4(q21 & 0xF000u)), 1.0f / 256.0f, dot(he1, float4(q21 & 0x00F0u))));
                            acc1[b] = fma(d1.x, p1, fma(-d1.y, fma(sy2, mv1.x, sy3 * mv1.y), acc1[b]));
                        }
                    }
                }
            }
        }
        bl0 += 4u * 144ul;
        bl1 += 4u * 144ul;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!valid_r0) return;
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        if (b < args.n_tok) {
            const float s0 = simd_sum(acc0[b]);
            const float s1 = simd_sum(acc1[b]);
            if (lane == 0u) {
                y[ulong(b) * ulong(args.n) + row0] = s0;
                if (has_r1) y[ulong(b) * ulong(args.n) + row0 + 1u] = s1;
            }
        }
    }
}

template [[host_name("kernel_evon_mm_q4_k_tile_b2")]] kernel void kernel_evon_mm_q4_k_tile_t<2u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint, uint, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_tile_b3")]] kernel void kernel_evon_mm_q4_k_tile_t<3u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint, uint, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_tile_b4")]] kernel void kernel_evon_mm_q4_k_tile_t<4u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint, uint, uint, uint);

// Grid: (ceil(n / 16), 1, 1) x (256, 1, 1) -> 8 sgs x NR0=2 = 16 rows/TG
template <uint BT>
kernel void kernel_evon_mm_q5_k_tile_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    const uint row0 = (tg_id * 8u + sg) * 2u;
    const bool valid_r0 = row0 < args.n;
    const bool has_r1 = (row0 + 1u) < args.n;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;
    const uint ix = lane >> 3u, it = lane & 7u, iq = it >> 2u, ir = it & 3u;

    const uchar hm1 = uchar(1u << (2u * iq));
    const uchar hm2 = uchar(hm1 << 1u);
    const uchar hm3 = uchar(hm1 << 4u);
    const uchar hm4 = uchar(hm2 << 4u);
    const float hm1_s = (iq == 0u) ? 16.0f : 4.0f;
    const float hm2_s = hm1_s * 0.5f;
    const float hm3_s = hm1_s * 0.0625f;
    const float hm4_s = hm2_s * 0.0625f;

    const uint y_off = (iq << 6u) + (ir << 3u);
    const uint qh_off = 16u + (ir << 3u);
    const uint qs_off = 48u + (iq << 5u) + (ir << 3u);
    const uint sc_off = 4u + (iq << 1u);

    threadgroup float tg_x[BT * 1024u];
    float acc0[BT], acc1[BT];
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    const uint safe_r0 = valid_r0 ? row0 : 0u;
    const uint safe_r1 = has_r1 ? (row0 + 1u) : safe_r0;
    device const uchar *bl0 = w + ulong(safe_r0) * rb + ulong(ix) * 176ul;
    device const uchar *bl1 = w + ulong(safe_r1) * rb + ulong(ix) * 176ul;

    for (uint ib_base = 0u; ib_base < nb; ib_base += 4u) {
        const uint k_base = ib_base << 8u;
        const uint k_rem = args.k - k_base;
        const uint tid4 = tid << 2u;
        if (tid4 < k_rem) {
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                *(threadgroup float4 *)(tg_x + b * 1024u + tid4) =
                    (b < args.n_tok)
                        ? *(device const float4 *)(x + ulong(b) * ulong(args.k) + k_base + tid4)
                        : float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ib = ib_base + ix;
        if (valid_r0 && ib < nb) {
            const float2 dm0 = float2(*(device const half2 *)bl0);
            const float2 dm1 = float2(*(device const half2 *)bl1);
            device const ushort *sc0 = (device const ushort *)(bl0 + sc_off);
            device const ushort *sc1 = (device const ushort *)(bl1 + sc_off);
            const ushort s0_0 = sc0[0], s0_2 = sc0[2], s0_4 = sc0[4];
            const ushort s1_0 = sc1[0], s1_2 = sc1[2], s1_4 = sc1[4];
            const uchar4 h0_0 = *(device const uchar4 *)(bl0 + qh_off);
            const uchar4 h0_1 = *(device const uchar4 *)(bl0 + qh_off + 4u);
            const uchar4 h1_0 = *(device const uchar4 *)(bl1 + qh_off);
            const uchar4 h1_1 = *(device const uchar4 *)(bl1 + qh_off + 4u);
            const uint xo_tg = (ix << 8u) + y_off;

            // First half: dims 0..127
            {
                const ushort sc0_a = s0_0 & kmask1, sc0_b = s0_2 & kmask1;
                const ushort sc1_a = s1_0 & kmask1, sc1_b = s1_2 & kmask1;
                const uchar4 q10a = *(device const uchar4 *)(bl0 + qs_off);
                const uchar4 q10b = *(device const uchar4 *)(bl0 + qs_off + 4u);
                const float4 wa0 = (float4(q10a & 0x0Fu) + float4(h0_0 & hm1) * hm1_s) * (dm0.x * float(sc0_a & 0xFFu));
                const float4 wb0 = (float4(q10b & 0x0Fu) + float4(h0_1 & hm1) * hm1_s) * (dm0.x * float(sc0_a & 0xFFu));
                const float4 wc0 = (float4(q10a >> 4u)   + float4(h0_0 & hm2) * hm2_s) * (dm0.x * float(sc0_a >> 8u));
                const float4 wd0 = (float4(q10b >> 4u)   + float4(h0_1 & hm2) * hm2_s) * (dm0.x * float(sc0_a >> 8u));
                const float nm0_0 = -dm0.y * float(sc0_b & 0xFFu);
                const float nm0_1 = -dm0.y * float(sc0_b >> 8u);

                float4 wa1 = 0.0f, wb1 = 0.0f, wc1 = 0.0f, wd1 = 0.0f;
                float nm1_0 = 0.0f, nm1_1 = 0.0f;
                if (has_r1) {
                    const uchar4 q11a = *(device const uchar4 *)(bl1 + qs_off);
                    const uchar4 q11b = *(device const uchar4 *)(bl1 + qs_off + 4u);
                    wa1 = (float4(q11a & 0x0Fu) + float4(h1_0 & hm1) * hm1_s) * (dm1.x * float(sc1_a & 0xFFu));
                    wb1 = (float4(q11b & 0x0Fu) + float4(h1_1 & hm1) * hm1_s) * (dm1.x * float(sc1_a & 0xFFu));
                    wc1 = (float4(q11a >> 4u)   + float4(h1_0 & hm2) * hm2_s) * (dm1.x * float(sc1_a >> 8u));
                    wd1 = (float4(q11b >> 4u)   + float4(h1_1 & hm2) * hm2_s) * (dm1.x * float(sc1_a >> 8u));
                    nm1_0 = -dm1.y * float(sc1_b & 0xFFu);
                    nm1_1 = -dm1.y * float(sc1_b >> 8u);
                }
                #pragma unroll
                for (uint b = 0u; b < BT; ++b) {
                    if (b < args.n_tok) {
                        threadgroup const float *y4 = tg_x + b * 1024u + xo_tg;
                        const float4 la = *(threadgroup const float4 *)(y4 + 0u);
                        const float4 lb = *(threadgroup const float4 *)(y4 + 4u);
                        const float4 lc = *(threadgroup const float4 *)(y4 + 32u);
                        const float4 ld = *(threadgroup const float4 *)(y4 + 36u);
                        const float sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
                        const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
                        const float pos0 = (dot(la, wa0) + dot(lb, wb0)) + (dot(lc, wc0) + dot(ld, wd0));
                        acc0[b] = fma(sy0, nm0_0, fma(sy1, nm0_1, acc0[b] + pos0));
                        if (has_r1) {
                            const float pos1 = (dot(la, wa1) + dot(lb, wb1)) + (dot(lc, wc1) + dot(ld, wd1));
                            acc1[b] = fma(sy0, nm1_0, fma(sy1, nm1_1, acc1[b] + pos1));
                        }
                    }
                }
            }
            // Second half: dims 128..255
            {
                const ushort sc0_c = ((s0_4 >> 0u) & kmask2) | ((s0_0 & kmask3) >> 2u);
                const ushort sc0_d = ((s0_4 >> 4u) & kmask2) | ((s0_2 & kmask3) >> 2u);
                const ushort sc1_c = ((s1_4 >> 0u) & kmask2) | ((s1_0 & kmask3) >> 2u);
                const ushort sc1_d = ((s1_4 >> 4u) & kmask2) | ((s1_2 & kmask3) >> 2u);
                const uchar4 q20a = *(device const uchar4 *)(bl0 + qs_off + 64u);
                const uchar4 q20b = *(device const uchar4 *)(bl0 + qs_off + 68u);
                const float4 wa0 = (float4(q20a & 0x0Fu) + float4(h0_0 & hm3) * hm3_s) * (dm0.x * float(sc0_c & 0xFFu));
                const float4 wb0 = (float4(q20b & 0x0Fu) + float4(h0_1 & hm3) * hm3_s) * (dm0.x * float(sc0_c & 0xFFu));
                const float4 wc0 = (float4(q20a >> 4u)   + float4(h0_0 & hm4) * hm4_s) * (dm0.x * float(sc0_c >> 8u));
                const float4 wd0 = (float4(q20b >> 4u)   + float4(h0_1 & hm4) * hm4_s) * (dm0.x * float(sc0_c >> 8u));
                const float nm0_2 = -dm0.y * float(sc0_d & 0xFFu);
                const float nm0_3 = -dm0.y * float(sc0_d >> 8u);

                float4 wa1 = 0.0f, wb1 = 0.0f, wc1 = 0.0f, wd1 = 0.0f;
                float nm1_2 = 0.0f, nm1_3 = 0.0f;
                if (has_r1) {
                    const uchar4 q21a = *(device const uchar4 *)(bl1 + qs_off + 64u);
                    const uchar4 q21b = *(device const uchar4 *)(bl1 + qs_off + 68u);
                    wa1 = (float4(q21a & 0x0Fu) + float4(h1_0 & hm3) * hm3_s) * (dm1.x * float(sc1_c & 0xFFu));
                    wb1 = (float4(q21b & 0x0Fu) + float4(h1_1 & hm3) * hm3_s) * (dm1.x * float(sc1_c & 0xFFu));
                    wc1 = (float4(q21a >> 4u)   + float4(h1_0 & hm4) * hm4_s) * (dm1.x * float(sc1_c >> 8u));
                    wd1 = (float4(q21b >> 4u)   + float4(h1_1 & hm4) * hm4_s) * (dm1.x * float(sc1_c >> 8u));
                    nm1_2 = -dm1.y * float(sc1_d & 0xFFu);
                    nm1_3 = -dm1.y * float(sc1_d >> 8u);
                }
                #pragma unroll
                for (uint b = 0u; b < BT; ++b) {
                    if (b < args.n_tok) {
                        threadgroup const float *y4 = tg_x + b * 1024u + xo_tg;
                        const float4 ha = *(threadgroup const float4 *)(y4 + 128u);
                        const float4 hb = *(threadgroup const float4 *)(y4 + 132u);
                        const float4 hc = *(threadgroup const float4 *)(y4 + 160u);
                        const float4 hd = *(threadgroup const float4 *)(y4 + 164u);
                        const float sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
                        const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);
                        const float pos0 = (dot(ha, wa0) + dot(hb, wb0)) + (dot(hc, wc0) + dot(hd, wd0));
                        acc0[b] = fma(sy2, nm0_2, fma(sy3, nm0_3, acc0[b] + pos0));
                        if (has_r1) {
                            const float pos1 = (dot(ha, wa1) + dot(hb, wb1)) + (dot(hc, wc1) + dot(hd, wd1));
                            acc1[b] = fma(sy2, nm1_2, fma(sy3, nm1_3, acc1[b] + pos1));
                        }
                    }
                }
            }
        }
        bl0 += 4u * 176ul;
        bl1 += 4u * 176ul;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!valid_r0) return;
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        if (b < args.n_tok) {
            const float s0 = simd_sum(acc0[b]);
            const float s1 = simd_sum(acc1[b]);
            if (lane == 0u) {
                y[ulong(b) * ulong(args.n) + row0] = s0;
                if (has_r1) y[ulong(b) * ulong(args.n) + row0 + 1u] = s1;
            }
        }
    }
}

template [[host_name("kernel_evon_mm_q5_k_tile_b2")]] kernel void kernel_evon_mm_q5_k_tile_t<2u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint, uint, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_tile_b3")]] kernel void kernel_evon_mm_q5_k_tile_t<3u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint, uint, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_tile_b4")]] kernel void kernel_evon_mm_q5_k_tile_t<4u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint, uint, uint, uint);

// 4-row/TG split-K Q8_0 HC down with tg_x[BT * 1024] reuse (4x fewer xn reads!).
// Grid: (ceil(total_n / 4), 1, 1) x (256, 1, 1)
template <uint BT>
kernel void kernel_evon_hc_down_q8_0_tile_t(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg_id * 4u;
    if (row_base >= total_n) return;
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong row_bytes = ulong(nb) * 34ul;
    const uint ix = lane >> 3u;
    const uint il = lane & 7u;
    const uint x_lane = il << 2u;

    threadgroup float tg_x[BT * 1024u];
    threadgroup float tg_red[8u * 4u * BT];
    float acc[4][BT];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) acc[r][b] = 0.0f;
    }

    const uint ib_local = sg * 4u + ix;
    for (uint ib_base = 0u; ib_base < nb; ib_base += 32u) {
        const uint k_base = ib_base << 5u;
        const uint tid4 = tid << 2u;
        if (k_base + tid4 < k) {
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                *(threadgroup float4 *)(tg_x + b * 1024u + tid4) =
                    (b < args.n_tok)
                        ? *(device const float4 *)(xn + ulong(b) * ulong(k) + k_base + tid4)
                        : float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ib = ib_base + ib_local;
        if (ib < nb) {
            const uint x_off_tg = (ib_local << 5u) + x_lane;
            float4 xv[BT];
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                xv[b] = *(threadgroup const float4 *)(tg_x + b * 1024u + x_off_tg);
            }
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint row = row_base + r;
                if (row < total_n) {
                    device const uchar *blk = w + ulong(row) * row_bytes + ulong(ib) * 34ul;
                    const float d = evb_half_load(blk);
                    const float4 qw = float4(char4(*(device const packed_char4 *)(blk + 2u + x_lane))) * d;
                    #pragma unroll
                    for (uint b = 0u; b < BT; ++b) {
                        acc[r][b] = fma(dot(qw, xv[b]), 1.0f, acc[r][b]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) {
            const float s = simd_sum(acc[r][b]);
            if (lane == 0u) tg_red[(r * 8u + sg) * BT + b] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 4u) {
        const uint row = row_base + sg;
        if (row < total_n) {
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    const float tot = simd_sum(lane < 8u ? tg_red[(sg * 8u + lane) * BT + b] : 0.0f);
                    if (lane == 0u) {
                        const float u = tot * args.inv_hc;
                        if (row < args.n_lo) {
                            lo_out[ulong(b) * ulong(args.n_lo) + row] = evb_silu(u);
                        } else {
                            inj_out[ulong(b) * ulong(args.hc_mult) + (row - args.n_lo)] = 2.0f * evb_sigmoid(u);
                        }
                    }
                }
            }
        }
    }
}

template [[host_name("kernel_evon_hc_down_q8_0_tile_b2")]] kernel void kernel_evon_hc_down_q8_0_tile_t<2u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_tile_b3")]] kernel void kernel_evon_hc_down_q8_0_tile_t<3u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_tile_b4")]] kernel void kernel_evon_hc_down_q8_0_tile_t<4u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint, uint);

// ===========================================================================
// Stage 2C-4E: Fused GDN Conv1D + Register-Resident SSM (eliminates 30 barriers!)
// Grid: (128, 1, 1) x (256, 1, 1) -> 32 heads x 4 sub-TGs
// ===========================================================================
struct EvbGdnConvSsmArgs {
    uint n_tok;
    uint n_k_heads;
    uint n_v_heads;
    uint head_dim;
    uint qkvz_stride;
    uint n_snaps;
    uint conv_snap_stride;
    uint ssm_snap_stride;
    uint layer_conv_off;
    uint layer_ssm_off;
    float eps;
    uint _pad0;
};

kernel void kernel_evon_gdn_conv_ssm_batch(
        constant EvbGdnConvSsmArgs &args [[buffer(0)]],
        device const float *qkvz         [[buffer(1)]],
        device const float *ba           [[buffer(2)]],
        device const float *conv_in      [[buffer(3)]],
        device float *conv_out           [[buffer(4)]],
        device const float *conv_w       [[buffer(5)]],
        device const float *ssm_dt       [[buffer(6)]],
        device const float *ssm_a        [[buffer(7)]],
        device float *state              [[buffer(8)]],
        device float *y_raw_out          [[buffer(9)]],
        device float *y_sq_part_out      [[buffer(10)]],
        device float *conv_snap          [[buffer(11)]],
        device float *ssm_snap           [[buffer(12)]],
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
    const float scale = 1.0f / sqrt(128.0f);

    // Register-resident 3-tap conv state:
    //   tid < 128:  Q channel `kh * 128 + tid`
    //   tid >= 128: K channel `key_dim + kh * 128 + (tid - 128)`
    //   tid < 32:   V channel `2*key_dim + h*128 + row_start + tid`
    const uint qk_ch = (tid < 128u) ? (kh * D + tid) : (key_dim + kh * D + (tid - 128u));
    const float4 qk_w = *(device const float4 *)(conv_w + ulong(qk_ch) * 4ul);
    float qk_s0 = conv_in[qk_ch];
    float qk_s1 = conv_in[conv_dim + qk_ch];
    float qk_s2 = conv_in[2u * conv_dim + qk_ch];
    const bool write_qk = (sub == 0u && h < n_k);

    uint v_ch = 0u;
    float4 v_w = float4(0.0f);
    float v_s0 = 0.0f, v_s1 = 0.0f, v_s2 = 0.0f;
    if (tid < 32u) {
        v_ch = 2u * key_dim + h * D + row_start + tid;
        v_w = *(device const float4 *)(conv_w + ulong(v_ch) * 4ul);
        v_s0 = conv_in[v_ch];
        v_s1 = conv_in[conv_dim + v_ch];
        v_s2 = conv_in[2u * conv_dim + v_ch];
    }

    device float *s_head = state + ulong(h) * 16384ul;
    float4 ls[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = row_start + r * 8u + sg;
        ls[r] = *((device float4 *)(s_head + row * 128u) + lane);
    }

    threadgroup float tg_q[128];
    threadgroup float tg_k[128];
    threadgroup float tg_v[32];
    threadgroup float tg_y[32];
    threadgroup float tg_red[8];
    threadgroup float tg_scalar[4];

    for (uint b = 0u; b < args.n_tok; ++b) {
        device const float *qz_b = qkvz + ulong(b) * ulong(args.qkvz_stride);
        device const float *ba_b = ba + ulong(b) * ulong(2u * n_v);

        const float qk_x3 = qz_b[qk_ch];
        const float qk_raw = evb_silu(dot(float4(qk_s0, qk_s1, qk_s2, qk_x3), qk_w));
        qk_s0 = qk_s1;
        qk_s1 = qk_s2;
        qk_s2 = qk_x3;
        if (b < args.n_snaps && write_qk) {
            device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
            csp[qk_ch] = qk_s0;
            csp[conv_dim + qk_ch] = qk_s1;
            csp[2u * conv_dim + qk_ch] = qk_s2;
        }
        if (tid < 32u) {
            const float v_x3 = qz_b[v_ch];
            tg_v[tid] = evb_silu(dot(float4(v_s0, v_s1, v_s2, v_x3), v_w));
            v_s0 = v_s1;
            v_s1 = v_s2;
            v_s2 = v_x3;
            if (b < args.n_snaps) {
                device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
                csp[v_ch] = v_s0;
                csp[conv_dim + v_ch] = v_s1;
                csp[2u * conv_dim + v_ch] = v_s2;
            }
        }

        // sg 0..3 hold Q; sg 4..7 hold K -> exact parallel reduction!
        const float qk_sq = simd_sum(qk_raw * qk_raw);
        if (lane == 0u) tg_red[sg] = qk_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tq = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
            const float tk = simd_sum(lane < 4u ? tg_red[4u + lane] : 0.0f);
            if (lane == 0u) {
                tg_scalar[0] = 1.0f / sqrt(tq + args.eps);
                tg_scalar[1] = 1.0f / sqrt(tk + args.eps);
                tg_scalar[2] = evb_sigmoid(ba_b[h]);
                const float xg = ba_b[n_v + h] + ssm_dt[h];
                const float sp = (xg > 20.0f) ? xg : log(1.0f + exp(xg));
                tg_scalar[3] = exp(sp * ssm_a[h]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            tg_q[tid] = qk_raw * tg_scalar[0];
        } else {
            tg_k[tid - 128u] = qk_raw * tg_scalar[1];
        }
        const float beta = tg_scalar[2];
        const float g_exp = tg_scalar[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 k4 = *(threadgroup const float4 *)(tg_k + (lane << 2u));
        const float4 q4 = *(threadgroup const float4 *)(tg_q + (lane << 2u));
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint local_row = r * 8u + sg;
            float4 cur = ls[r] * g_exp;
            const float s_k = simd_sum(dot(cur, k4));
            const float delta = (tg_v[local_row] - s_k) * beta;
            cur = fma(k4, delta, cur);
            ls[r] = cur;
            const float y = simd_sum(dot(cur, q4)) * scale;
            if (lane == 0u) tg_y[local_row] = y;
            if (b < args.n_snaps) {
                const uint row = row_start + local_row;
                device float *sp = ssm_snap + ulong(b) * ulong(args.ssm_snap_stride)
                    + ulong(args.layer_ssm_off) + ulong(h) * 16384ul;
                *((device float4 *)(sp + row * 128u) + lane) = cur;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float yv = tg_y[lane];
            y_raw_out[ulong(b) * ulong(val_dim) + h * 128u + row_start + lane] = yv;
            const float ys = simd_sum(yv * yv);
            if (lane == 0u) {
                y_sq_part_out[ulong(b) * ulong(n_v * 4u) + h * 4u + sub] = ys;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (write_qk) {
        conv_out[qk_ch] = qk_s0;
        conv_out[conv_dim + qk_ch] = qk_s1;
        conv_out[2u * conv_dim + qk_ch] = qk_s2;
    }
    if (tid < 32u) {
        conv_out[v_ch] = v_s0;
        conv_out[conv_dim + v_ch] = v_s1;
        conv_out[2u * conv_dim + v_ch] = v_s2;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = row_start + r * 8u + sg;
        *((device float4 *)(s_head + row * 128u) + lane) = ls[r];
    }
}

// ===========================================================================
// Stage 2C-4F: Fused GDN EVDN + ssm_out Q4_K (B=1, 2, 3)
// Eliminates gdn_evdn_batch dispatch + gdn_out barrier + full gdn_out DRAM round-trip!
// ===========================================================================
struct EvbGdnEvdnSsmOutArgs {
    uint n_tok;
    uint k;
    uint n;
    uint qkvz_stride;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Grid: (ceil(n / 8), 1, 1) x (128, 1, 1) -> 4 sgs x NR0=2 = 8 rows/TG
kernel void kernel_evon_gdn_evdn_ssm_out_q4_k_b1(
        constant EvbGdnEvdnSsmOutArgs &args [[buffer(0)]],
        device const uchar *w               [[buffer(1)]],
        device const float *y_raw           [[buffer(2)]],
        device const float *y_sq_part       [[buffer(3)]],
        device const float *qkvz            [[buffer(4)]],
        device const float *ssm_norm        [[buffer(5)]],
        device float *y                     [[buffer(6)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    threadgroup float tg_inv[32];
    if (tid < 32u) {
        const uint p = tid * 4u;
        const float tot = (y_sq_part[p + 0u] + y_sq_part[p + 1u])
                        + (y_sq_part[p + 2u] + y_sq_part[p + 3u]);
        tg_inv[tid] = 1.0f / sqrt(tot / 128.0f + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = (tg_id * 4u + sg) * 2u;
    if (row0 >= args.n) return;
    const bool has_r1 = (row0 + 1u) < args.n;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;
    const uint ix = lane >> 3u, it = lane & 7u, iq = it >> 2u, ir = it & 3u;
    const uint y_off = (iq << 6u) + (ir << 3u);
    const uint qs_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_off = 4u + (iq << 1u);

    // Exact same 16 ssm_norm lanes apply to both 128-dim heads inside a 256-dim Q4_K superblock!
    const float4 sn_a = *(device const float4 *)(ssm_norm + y_off + 0u);
    const float4 sn_b = *(device const float4 *)(ssm_norm + y_off + 4u);
    const float4 sn_c = *(device const float4 *)(ssm_norm + y_off + 32u);
    const float4 sn_d = *(device const float4 *)(ssm_norm + y_off + 36u);

    float acc0 = 0.0f, acc1 = 0.0f;
    device const uchar *bl0 = w + ulong(row0) * rb + ulong(ix) * 144ul;
    device const uchar *bl1 = w + ulong(has_r1 ? (row0 + 1u) : row0) * rb + ulong(ix) * 144ul;
    device const float *z_base = qkvz + 8192u;

    for (uint ib = ix; ib < nb; ib += 4u) {
        const uint xo = (ib << 8u) + y_off;
        const float inv0 = tg_inv[ib << 1u];
        const float inv1 = tg_inv[(ib << 1u) + 1u];
        const float2 d0 = float2(*(device const half2 *)bl0);
        const float2 d1 = float2(*(device const half2 *)bl1);
        device const ushort *sc0 = (device const ushort *)(bl0 + sc_off);
        device const ushort *sc1 = (device const ushort *)(bl1 + sc_off);
        const ushort s0_0 = sc0[0], s0_2 = sc0[2], s0_4 = sc0[4];
        const ushort s1_0 = sc1[0], s1_2 = sc1[2], s1_4 = sc1[4];

        // First half: dims 0..127 (head ib*2)
        {
            const ushort sc0_a = s0_0 & kmask1, sc0_b = s0_2 & kmask1;
            const ushort sc1_a = s1_0 & kmask1, sc1_b = s1_2 & kmask1;
            const float2 dv0 = float2(float(sc0_a & 0xFFu), float(sc0_a >> 8u) * (1.0f / 16.0f));
            const float2 mv0 = float2(float(sc0_b & 0xFFu), float(sc0_b >> 8u));
            const float2 dv1 = float2(float(sc1_a & 0xFFu), float(sc1_a >> 8u) * (1.0f / 16.0f));
            const float2 mv1 = float2(float(sc1_b & 0xFFu), float(sc1_b >> 8u));
            const ushort4 q10 = *(device const ushort4 *)(bl0 + qs_off);
            const ushort4 q11 = *(device const ushort4 *)(bl1 + qs_off);

            const float4 za = *(device const float4 *)(z_base + xo + 0u);
            const float4 zb = *(device const float4 *)(z_base + xo + 4u);
            const float4 zc = *(device const float4 *)(z_base + xo + 32u);
            const float4 zd = *(device const float4 *)(z_base + xo + 36u);
            const float4 la = (*(device const float4 *)(y_raw + xo + 0u) * inv0) * sn_a * float4(evb_sigmoid(za.x), evb_sigmoid(za.y), evb_sigmoid(za.z), evb_sigmoid(za.w));
            const float4 lb = (*(device const float4 *)(y_raw + xo + 4u) * inv0) * sn_b * float4(evb_sigmoid(zb.x), evb_sigmoid(zb.y), evb_sigmoid(zb.z), evb_sigmoid(zb.w));
            const float4 lc = (*(device const float4 *)(y_raw + xo + 32u) * inv0) * sn_c * float4(evb_sigmoid(zc.x), evb_sigmoid(zc.y), evb_sigmoid(zc.z), evb_sigmoid(zc.w));
            const float4 ld = (*(device const float4 *)(y_raw + xo + 36u) * inv0) * sn_d * float4(evb_sigmoid(zd.x), evb_sigmoid(zd.y), evb_sigmoid(zd.z), evb_sigmoid(zd.w));

            const float sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
            const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
            const float4 ye0 = float4(la.x, la.z, lb.x, lb.z), yo0 = float4(la.y, la.w, lb.y, lb.w);
            const float4 ye1 = float4(lc.x, lc.z, ld.x, ld.z), yo1 = float4(lc.y, lc.w, ld.y, ld.w);
            const float p0 = fma(dv0.x, fma(dot(yo0, float4(q10 & 0x0F00u)), 1.0f / 256.0f, dot(ye0, float4(q10 & 0x000Fu))),
                                 dv0.y * fma(dot(yo1, float4(q10 & 0xF000u)), 1.0f / 256.0f, dot(ye1, float4(q10 & 0x00F0u))));
            acc0 = fma(d0.x, p0, fma(-d0.y, fma(sy0, mv0.x, sy1 * mv0.y), acc0));
            if (has_r1) {
                const float p1 = fma(dv1.x, fma(dot(yo0, float4(q11 & 0x0F00u)), 1.0f / 256.0f, dot(ye0, float4(q11 & 0x000Fu))),
                                     dv1.y * fma(dot(yo1, float4(q11 & 0xF000u)), 1.0f / 256.0f, dot(ye1, float4(q11 & 0x00F0u))));
                acc1 = fma(d1.x, p1, fma(-d1.y, fma(sy0, mv1.x, sy1 * mv1.y), acc1));
            }
        }
        // Second half: dims 128..255 (head ib*2 + 1)
        {
            const ushort sc0_c = ((s0_4 >> 0u) & kmask2) | ((s0_0 & kmask3) >> 2u);
            const ushort sc0_d = ((s0_4 >> 4u) & kmask2) | ((s0_2 & kmask3) >> 2u);
            const ushort sc1_c = ((s1_4 >> 0u) & kmask2) | ((s1_0 & kmask3) >> 2u);
            const ushort sc1_d = ((s1_4 >> 4u) & kmask2) | ((s1_2 & kmask3) >> 2u);
            const float2 dv0 = float2(float(sc0_c & 0xFFu), float(sc0_c >> 8u) * (1.0f / 16.0f));
            const float2 mv0 = float2(float(sc0_d & 0xFFu), float(sc0_d >> 8u));
            const float2 dv1 = float2(float(sc1_c & 0xFFu), float(sc1_c >> 8u) * (1.0f / 16.0f));
            const float2 mv1 = float2(float(sc1_d & 0xFFu), float(sc1_d >> 8u));
            const ushort4 q20 = *(device const ushort4 *)(bl0 + qs_off + 64u);
            const ushort4 q21 = *(device const ushort4 *)(bl1 + qs_off + 64u);

            const float4 za = *(device const float4 *)(z_base + xo + 128u);
            const float4 zb = *(device const float4 *)(z_base + xo + 132u);
            const float4 zc = *(device const float4 *)(z_base + xo + 160u);
            const float4 zd = *(device const float4 *)(z_base + xo + 164u);
            const float4 ha = (*(device const float4 *)(y_raw + xo + 128u) * inv1) * sn_a * float4(evb_sigmoid(za.x), evb_sigmoid(za.y), evb_sigmoid(za.z), evb_sigmoid(za.w));
            const float4 hb = (*(device const float4 *)(y_raw + xo + 132u) * inv1) * sn_b * float4(evb_sigmoid(zb.x), evb_sigmoid(zb.y), evb_sigmoid(zb.z), evb_sigmoid(zb.w));
            const float4 hc = (*(device const float4 *)(y_raw + xo + 160u) * inv1) * sn_c * float4(evb_sigmoid(zc.x), evb_sigmoid(zc.y), evb_sigmoid(zc.z), evb_sigmoid(zc.w));
            const float4 hd = (*(device const float4 *)(y_raw + xo + 164u) * inv1) * sn_d * float4(evb_sigmoid(zd.x), evb_sigmoid(zd.y), evb_sigmoid(zd.z), evb_sigmoid(zd.w));

            const float sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
            const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);
            const float4 he0 = float4(ha.x, ha.z, hb.x, hb.z), ho0 = float4(ha.y, ha.w, hb.y, hb.w);
            const float4 he1 = float4(hc.x, hc.z, hd.x, hd.z), ho1 = float4(hc.y, hc.w, hd.y, hd.w);
            const float p0 = fma(dv0.x, fma(dot(ho0, float4(q20 & 0x0F00u)), 1.0f / 256.0f, dot(he0, float4(q20 & 0x000Fu))),
                                 dv0.y * fma(dot(ho1, float4(q20 & 0xF000u)), 1.0f / 256.0f, dot(he1, float4(q20 & 0x00F0u))));
            acc0 = fma(d0.x, p0, fma(-d0.y, fma(sy2, mv0.x, sy3 * mv0.y), acc0));
            if (has_r1) {
                const float p1 = fma(dv1.x, fma(dot(ho0, float4(q21 & 0x0F00u)), 1.0f / 256.0f, dot(he0, float4(q21 & 0x000Fu))),
                                     dv1.y * fma(dot(ho1, float4(q21 & 0xF000u)), 1.0f / 256.0f, dot(he1, float4(q21 & 0x00F0u))));
                acc1 = fma(d1.x, p1, fma(-d1.y, fma(sy2, mv1.x, sy3 * mv1.y), acc1));
            }
        }
        bl0 += 4u * 144ul;
        bl1 += 4u * 144ul;
    }
    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    if (lane == 0u) {
        y[row0] = s0;
        if (has_r1) y[row0 + 1u] = s1;
    }
}

// Grid: (ceil(n / 4), 1, 1) x (128, 1, 1) -> NR0=1 pre-unpacked Q4_K for B=2, 3
template <uint BT>
kernel void kernel_evon_gdn_evdn_ssm_out_q4_k_t(
        constant EvbGdnEvdnSsmOutArgs &args [[buffer(0)]],
        device const uchar *w               [[buffer(1)]],
        device const float *y_raw           [[buffer(2)]],
        device const float *y_sq_part       [[buffer(3)]],
        device const float *qkvz            [[buffer(4)]],
        device const float *ssm_norm        [[buffer(5)]],
        device float *y                     [[buffer(6)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    threadgroup float tg_inv[BT * 32u];
    if (tid < BT * 32u) {
        const uint b = tid >> 5u;
        const uint h = tid & 31u;
        if (b < args.n_tok) {
            const uint p = b * 128u + h * 4u;
            const float tot = (y_sq_part[p + 0u] + y_sq_part[p + 1u])
                            + (y_sq_part[p + 2u] + y_sq_part[p + 3u]);
            tg_inv[tid] = 1.0f / sqrt(tot / 128.0f + args.eps);
        } else {
            tg_inv[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tg_id * 4u + sg;
    if (row >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;
    const uint ix = lane >> 3u, it = lane & 7u, iq = it >> 2u, ir = it & 3u;
    const uint y_off = (iq << 6u) + (ir << 3u);
    const uint qs_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_off = 4u + (iq << 1u);

    const float4 sn_a = *(device const float4 *)(ssm_norm + y_off + 0u);
    const float4 sn_b = *(device const float4 *)(ssm_norm + y_off + 4u);
    const float4 sn_c = *(device const float4 *)(ssm_norm + y_off + 32u);
    const float4 sn_d = *(device const float4 *)(ssm_norm + y_off + 36u);

    float acc[BT];
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) acc[b] = 0.0f;

    device const uchar *bl = w + ulong(row) * rb + ulong(ix) * 144ul;

    for (uint ib = ix; ib < nb; ib += 4u) {
        const uint xo = (ib << 8u) + y_off;
        const uint h0 = ib << 1u;
        const uint h1 = h0 + 1u;
        const float2 dm = float2(*(device const half2 *)bl);
        device const ushort *sc = (device const ushort *)(bl + sc_off);
        const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];

        // First half: dims 0..127 (head h0)
        {
            const ushort sc_a = s0 & kmask1, sc_b = s2 & kmask1;
            const float sd0 = dm.x * float(sc_a & 0xFFu);
            const float sd1 = dm.x * float(sc_a >> 8u) * (1.0f / 16.0f);
            const float nm0 = -dm.y * float(sc_b & 0xFFu);
            const float nm1 = -dm.y * float(sc_b >> 8u);
            const ushort4 q1 = *(device const ushort4 *)(bl + qs_off);
            const float4 we0 = float4(q1 & 0x000Fu) * sd0;
            const float4 wo0 = float4(q1 & 0x0F00u) * (sd0 * (1.0f / 256.0f));
            const float4 we1 = float4(q1 & 0x00F0u) * sd1;
            const float4 wo1 = float4(q1 & 0xF000u) * (sd1 * (1.0f / 256.0f));
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    const float inv0 = tg_inv[b * 32u + h0];
                    device const float *yr = y_raw + ulong(b) * ulong(args.k) + xo;
                    device const float *zb = qkvz + ulong(b) * ulong(args.qkvz_stride) + 8192ul + xo;
                    const float4 za = *(device const float4 *)(zb + 0u);
                    const float4 zbb = *(device const float4 *)(zb + 4u);
                    const float4 zc = *(device const float4 *)(zb + 32u);
                    const float4 zd = *(device const float4 *)(zb + 36u);
                    const float4 la = (*(device const float4 *)(yr + 0u) * inv0) * sn_a * float4(evb_sigmoid(za.x), evb_sigmoid(za.y), evb_sigmoid(za.z), evb_sigmoid(za.w));
                    const float4 lb = (*(device const float4 *)(yr + 4u) * inv0) * sn_b * float4(evb_sigmoid(zbb.x), evb_sigmoid(zbb.y), evb_sigmoid(zbb.z), evb_sigmoid(zbb.w));
                    const float4 lc = (*(device const float4 *)(yr + 32u) * inv0) * sn_c * float4(evb_sigmoid(zc.x), evb_sigmoid(zc.y), evb_sigmoid(zc.z), evb_sigmoid(zc.w));
                    const float4 ld = (*(device const float4 *)(yr + 36u) * inv0) * sn_d * float4(evb_sigmoid(zd.x), evb_sigmoid(zd.y), evb_sigmoid(zd.z), evb_sigmoid(zd.w));
                    const float sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
                    const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
                    const float4 ye0 = float4(la.x, la.z, lb.x, lb.z), yo0 = float4(la.y, la.w, lb.y, lb.w);
                    const float4 ye1 = float4(lc.x, lc.z, ld.x, ld.z), yo1 = float4(lc.y, lc.w, ld.y, ld.w);
                    const float pos = (dot(ye0, we0) + dot(yo0, wo0)) + (dot(ye1, we1) + dot(yo1, wo1));
                    acc[b] = fma(sy0, nm0, fma(sy1, nm1, acc[b] + pos));
                }
            }
        }
        // Second half: dims 128..255 (head h1)
        {
            const ushort sc_c = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc_d = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
            const float sd2 = dm.x * float(sc_c & 0xFFu);
            const float sd3 = dm.x * float(sc_c >> 8u) * (1.0f / 16.0f);
            const float nm2 = -dm.y * float(sc_d & 0xFFu);
            const float nm3 = -dm.y * float(sc_d >> 8u);
            const ushort4 q2 = *(device const ushort4 *)(bl + qs_off + 64u);
            const float4 we2 = float4(q2 & 0x000Fu) * sd2;
            const float4 wo2 = float4(q2 & 0x0F00u) * (sd2 * (1.0f / 256.0f));
            const float4 we3 = float4(q2 & 0x00F0u) * sd3;
            const float4 wo3 = float4(q2 & 0xF000u) * (sd3 * (1.0f / 256.0f));
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    const float inv1 = tg_inv[b * 32u + h1];
                    device const float *yr = y_raw + ulong(b) * ulong(args.k) + xo;
                    device const float *zb = qkvz + ulong(b) * ulong(args.qkvz_stride) + 8192ul + xo;
                    const float4 za = *(device const float4 *)(zb + 128u);
                    const float4 zbb = *(device const float4 *)(zb + 132u);
                    const float4 zc = *(device const float4 *)(zb + 160u);
                    const float4 zd = *(device const float4 *)(zb + 164u);
                    const float4 ha = (*(device const float4 *)(yr + 128u) * inv1) * sn_a * float4(evb_sigmoid(za.x), evb_sigmoid(za.y), evb_sigmoid(za.z), evb_sigmoid(za.w));
                    const float4 hb = (*(device const float4 *)(yr + 132u) * inv1) * sn_b * float4(evb_sigmoid(zbb.x), evb_sigmoid(zbb.y), evb_sigmoid(zbb.z), evb_sigmoid(zbb.w));
                    const float4 hc = (*(device const float4 *)(yr + 160u) * inv1) * sn_c * float4(evb_sigmoid(zc.x), evb_sigmoid(zc.y), evb_sigmoid(zc.z), evb_sigmoid(zc.w));
                    const float4 hd = (*(device const float4 *)(yr + 164u) * inv1) * sn_d * float4(evb_sigmoid(zd.x), evb_sigmoid(zd.y), evb_sigmoid(zd.z), evb_sigmoid(zd.w));
                    const float sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
                    const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);
                    const float4 he0 = float4(ha.x, ha.z, hb.x, hb.z), ho0 = float4(ha.y, ha.w, hb.y, hb.w);
                    const float4 he1 = float4(hc.x, hc.z, hd.x, hd.z), ho1 = float4(hc.y, hc.w, hd.y, hd.w);
                    const float pos = (dot(he0, we2) + dot(ho0, wo2)) + (dot(he1, we3) + dot(ho1, wo3));
                    acc[b] = fma(sy2, nm2, fma(sy3, nm3, acc[b] + pos));
                }
            }
        }
        bl += 4u * 144ul;
    }
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        if (b < args.n_tok) {
            const float s = simd_sum(acc[b]);
            if (lane == 0u) y[ulong(b) * ulong(args.n) + row] = s;
        }
    }
}

template [[host_name("kernel_evon_gdn_evdn_ssm_out_q4_k_b2")]] kernel void kernel_evon_gdn_evdn_ssm_out_q4_k_t<2u>(constant EvbGdnEvdnSsmOutArgs&, device const uchar*, device const float*, device const float*, device const float*, device const float*, device float*, uint, uint, uint, uint);
template [[host_name("kernel_evon_gdn_evdn_ssm_out_q4_k_b3")]] kernel void kernel_evon_gdn_evdn_ssm_out_q4_k_t<3u>(constant EvbGdnEvdnSsmOutArgs&, device const uchar*, device const float*, device const float*, device const float*, device const float*, device float*, uint, uint, uint, uint);

// ===========================================================================
// Stage 2C-4F: 64x32 Bank-Conflict-Free Hardware-Transpose MMA (B=32)
// Grid: (ceil(n / 64), 1, 1) x (256, 1, 1) -> 4x2 SGs, 16x16 per SG (2x2 accum)
// tg_w[64 * 36] (9.2 KiB) + tg_x[32 * 36] (4.6 KiB) = 13.8 KiB total!
// ===========================================================================
kernel void kernel_evon_mm_q4_k_mma64_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 64u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[64u * 36u];
    threadgroup float tg_x[32u * 36u];

    const uint sg_r = sg >> 1u; // 0..3
    const uint sg_c = sg & 1u;  // 0..1
    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;        // 0..63
    const uint wc = (tid & 3u) << 3u; // 0, 8, 16, 24
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 3u;        // 0..31 token
    const uint xk = (tid & 7u) << 2u; // 0, 4, ..., 28
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                *(threadgroup float4 *)(tg_x + xb * 36u + xk) = valid_b
                    ? *(device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk)
                    : float4(0.0f);
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dst4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
                    simdgroup_load(mw0, tg_w + (sg_r * 16u + 0u) * 36u + ks, 36u);
                    simdgroup_load(mw1, tg_w + (sg_r * 16u + 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, tg_x + (sg_c * 16u + 0u) * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_load(mx1, tg_x + (sg_c * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                    simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                    simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                    simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 36u + sg_c * 16u + 0u, 36u);
    simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 36u + sg_c * 16u + 8u, 36u);
    simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 36u + sg_c * 16u + 0u, 36u);
    simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 36u + sg_c * 16u + 8u, 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[rr * 36u + bb];
        }
    }
}

kernel void kernel_evon_mm_q5_k_mma64_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 64u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup float tg_w[64u * 36u];
    threadgroup float tg_x[32u * 36u];

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;
    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;        // 0..63
    const uint wc = (tid & 3u) << 3u; // 0, 8, 16, 24
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 3u;        // 0..31 token
    const uint xk = (tid & 7u) << 2u; // 0, 4, ..., 28
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar4 *qhp = (device const uchar4 *)(blk + 16u + wc);
        const uchar4 qh0 = qhp[0], qh1 = qhp[1];
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 48u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                *(threadgroup float4 *)(tg_x + xb * 36u + xk) = valid_b
                    ? *(device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk)
                    : float4(0.0f);
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    const uchar u_mask = uchar(1u << sub);
                    const float4 qf0 = float4(((q0 >> sh) & 15u) | select(uchar4(0u), uchar4(16u), (qh0 & u_mask) != uchar4(0u)));
                    const float4 qf1 = float4(((q1 >> sh) & 15u) | select(uchar4(0u), uchar4(16u), (qh1 & u_mask) != uchar4(0u)));
                    dst4[0] = fma(qf0, d, m);
                    dst4[1] = fma(qf1, d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
                    simdgroup_load(mw0, tg_w + (sg_r * 16u + 0u) * 36u + ks, 36u);
                    simdgroup_load(mw1, tg_w + (sg_r * 16u + 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, tg_x + (sg_c * 16u + 0u) * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_load(mx1, tg_x + (sg_c * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                    simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                    simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                    simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 36u + sg_c * 16u + 0u, 36u);
    simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 36u + sg_c * 16u + 8u, 36u);
    simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 36u + sg_c * 16u + 0u, 36u);
    simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 36u + sg_c * 16u + 8u, 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[rr * 36u + bb];
        }
    }
}

kernel void kernel_evon_mm_bf16_mma_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 64u;
    if (row_base >= args.n) return;
    const uint k = args.k;

    threadgroup float tg_w[64u * 36u];
    threadgroup float tg_x[32u * 36u];

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;
    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;        // 0..63
    const uint wc = (tid & 3u) << 3u; // 0, 8, 16, 24
    const bool valid_r = (row_base + wr) < args.n;
    device const ushort4 *w_row = (device const ushort4 *)(w + ulong(min(row_base + wr, args.n - 1u)) * ulong(k) * 2ul);

    const uint xb = tid >> 3u;        // 0..31 token
    const uint xk = (tid & 7u) << 2u; // 0, 4, ..., 28
    const bool valid_b = xb < args.n_tok;

    for (uint k_base = 0u; k_base < k; k_base += 32u) {
        *(threadgroup float4 *)(tg_x + xb * 36u + xk) = valid_b
            ? *(device const float4 *)(x + ulong(xb) * ulong(k) + k_base + xk)
            : float4(0.0f);
        threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
        if (valid_r) {
            const uint j4 = (k_base + wc) >> 2u;
            const ushort4 b0 = w_row[j4 + 0u];
            const ushort4 b1 = w_row[j4 + 1u];
            dst4[0] = float4(evb_bf16_to_f32(b0.x), evb_bf16_to_f32(b0.y), evb_bf16_to_f32(b0.z), evb_bf16_to_f32(b0.w));
            dst4[1] = float4(evb_bf16_to_f32(b1.x), evb_bf16_to_f32(b1.y), evb_bf16_to_f32(b1.z), evb_bf16_to_f32(b1.w));
        } else {
            dst4[0] = float4(0.0f);
            dst4[1] = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
            simdgroup_load(mw0, tg_w + (sg_r * 16u + 0u) * 36u + ks, 36u);
            simdgroup_load(mw1, tg_w + (sg_r * 16u + 8u) * 36u + ks, 36u);
            simdgroup_load(mx0, tg_x + (sg_c * 16u + 0u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mx1, tg_x + (sg_c * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
            simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
            simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
            simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 36u + sg_c * 16u + 0u, 36u);
    simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 36u + sg_c * 16u + 8u, 36u);
    simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 36u + sg_c * 16u + 0u, 36u);
    simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 36u + sg_c * 16u + 8u, 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[rr * 36u + bb];
        }
    }
}

// ===========================================================================
// Stage 2C-4G: Mixed-Precision FP16-Input / FP32-Accum Hardware-Transpose MMA
// Doubles M2 Max simdgroup_matrix throughput & shrinks 64x32 SRAM to 8.0 KiB!
// Plus true NR0=2 L1-cached Q5_K kernels for B=2, B=3.
// ===========================================================================

// 64x32 Q4_K FP16->FP32 MMA: Grid (ceil(n / 64), 1, 1) x (256, 1, 1) | 8.0 KiB SRAM
kernel void kernel_evon_mm_q4_k_mma64_f16_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 64u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup half tg_buf[4096u]; // 8.0 KiB: tg_w[64*40] + tg_x[32*40] (3840 halfs), aliased to float[2048]
    threadgroup half *tg_w = tg_buf;
    threadgroup half *tg_x = tg_buf + 2560u;

    const uint sg_r = sg >> 1u; // 0..3
    const uint sg_c = sg & 1u;  // 0..1
    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;        // 0..63
    const uint wc = (tid & 3u) << 3u; // 0, 8, 16, 24
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 3u;        // 0..31 token
    const uint xk = (tid & 7u) << 2u; // 0, 4, ..., 28
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                *(threadgroup half4 *)(tg_x + xb * 40u + xk) = valid_b
                    ? half4(*(device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk))
                    : half4(0.0h);
                threadgroup half4 *dst4 = (threadgroup half4 *)(tg_w + wr * 40u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = half4(fma(float4((q0 >> sh) & 15u), d, m));
                    dst4[1] = half4(fma(float4((q1 >> sh) & 15u), d, m));
                } else {
                    dst4[0] = half4(0.0h);
                    dst4[1] = half4(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<half, 8, 8> mw0, mw1, mx0, mx1;
                    simdgroup_load(mw0, tg_w + (sg_r * 16u + 0u) * 40u + ks, 40u);
                    simdgroup_load(mw1, tg_w + (sg_r * 16u + 8u) * 40u + ks, 40u);
                    simdgroup_load(mx0, tg_x + (sg_c * 16u + 0u) * 40u + ks, 40u, ulong2(0), true);
                    simdgroup_load(mx1, tg_x + (sg_c * 16u + 8u) * 40u + ks, 40u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                    simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                    simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                    simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup float *tg_out = (threadgroup float *)tg_buf;
    simdgroup_store(acc00, tg_out + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc01, tg_out + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
    simdgroup_store(acc10, tg_out + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc11, tg_out + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_out[i];
        }
    }
}

// 64x32 Q5_K FP16->FP32 MMA: Grid (ceil(n / 64), 1, 1) x (256, 1, 1) | 8.0 KiB SRAM
kernel void kernel_evon_mm_q5_k_mma64_f16_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 64u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup half tg_buf[4096u]; // 8.0 KiB total
    threadgroup half *tg_w = tg_buf;
    threadgroup half *tg_x = tg_buf + 2560u;

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;
    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;        // 0..63
    const uint wc = (tid & 3u) << 3u; // 0, 8, 16, 24
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 3u;        // 0..31 token
    const uint xk = (tid & 7u) << 2u; // 0, 4, ..., 28
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar4 *qhp = (device const uchar4 *)(blk + 16u + wc);
        const uchar4 qh0 = qhp[0], qh1 = qhp[1];
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 48u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                *(threadgroup half4 *)(tg_x + xb * 40u + xk) = valid_b
                    ? half4(*(device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk))
                    : half4(0.0h);
                threadgroup half4 *dst4 = (threadgroup half4 *)(tg_w + wr * 40u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    const uchar u_mask = uchar(1u << sub);
                    const float4 qf0 = float4(((q0 >> sh) & 15u) | select(uchar4(0u), uchar4(16u), (qh0 & u_mask) != uchar4(0u)));
                    const float4 qf1 = float4(((q1 >> sh) & 15u) | select(uchar4(0u), uchar4(16u), (qh1 & u_mask) != uchar4(0u)));
                    dst4[0] = half4(fma(qf0, d, m));
                    dst4[1] = half4(fma(qf1, d, m));
                } else {
                    dst4[0] = half4(0.0h);
                    dst4[1] = half4(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<half, 8, 8> mw0, mw1, mx0, mx1;
                    simdgroup_load(mw0, tg_w + (sg_r * 16u + 0u) * 40u + ks, 40u);
                    simdgroup_load(mw1, tg_w + (sg_r * 16u + 8u) * 40u + ks, 40u);
                    simdgroup_load(mx0, tg_x + (sg_c * 16u + 0u) * 40u + ks, 40u, ulong2(0), true);
                    simdgroup_load(mx1, tg_x + (sg_c * 16u + 8u) * 40u + ks, 40u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                    simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                    simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                    simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup float *tg_out = (threadgroup float *)tg_buf;
    simdgroup_store(acc00, tg_out + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc01, tg_out + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
    simdgroup_store(acc10, tg_out + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc11, tg_out + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_out[i];
        }
    }
}

// 8x32 Q8_0 FP16->FP32 MMA HC down (K-tile=64, 2x fewer barriers!): Grid (ceil(total_n / 8), 1, 1) x (128, 1, 1) | 5.75 KiB SRAM
kernel void kernel_evon_hc_down_q8_0_mma_f16_b32(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg * 8u;
    if (row_base >= total_n) return;
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup half tg_w[8u * 72u];  // 1.125 KiB
    threadgroup half tg_x[32u * 72u]; // 4.5 KiB (total 5.625 KiB)

    const uint wr = tid >> 4u;         // 0..7
    const uint wc = (tid & 15u) << 2u; // 0, 4, ..., 60
    const uint b_loc = wc >> 5u;       // 0 or 1
    const uint wc_in = wc & 31u;       // 0, 4, ..., 28
    const bool valid_r = (row_base + wr) < total_n;
    const uint row = min(row_base + wr, total_n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;         // 0..31
    const uint xk = (tid & 3u) << 4u;  // 0, 16, 32, 48
    const bool valid_b = xb < args.n_tok;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0u; ib < nb; ib += 2u) {
        const uint ib_cur = ib + b_loc;
        threadgroup half4 *dw4 = (threadgroup half4 *)(tg_w + wr * 72u + wc);
        if (valid_r && ib_cur < nb) {
            device const uchar *blk = w_row + ulong(ib_cur) * 34ul;
            const float d = evb_half_load(blk);
            dw4[0] = half4(float4(char4(*(device const packed_char4 *)(blk + 2u + wc_in))) * d);
        } else {
            dw4[0] = half4(0.0h);
        }
        const uint k_base = ib << 5u;
        threadgroup half4 *dx4 = (threadgroup half4 *)(tg_x + xb * 72u + xk);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint k_off = k_base + xk + (j << 2u);
            dx4[j] = (valid_b && k_off < k)
                ? half4(*(device const float4 *)(xn + ulong(xb) * ulong(k) + k_off))
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> mw, mx;
            simdgroup_load(mw, tg_w + ks, 72u);
            simdgroup_load(mx, tg_x + (sg * 8u) * 72u + ks, 72u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *tg_out = (threadgroup float *)tg_x;
    simdgroup_store(acc, tg_out + sg * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256u; i += 128u) {
        const uint s_idx = i >> 6u;
        const uint loc = i & 63u;
        const uint rr = loc >> 3u;
        const uint bb = s_idx * 8u + (loc & 7u);
        const uint out_r = row_base + rr;
        if (bb < args.n_tok && out_r < total_n) {
            const float u = tg_out[i] * args.inv_hc;
            if (out_r < args.n_lo) {
                lo_out[ulong(bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            } else {
                inj_out[ulong(bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
            }
        }
    }
}

// 32x32 Q4_K FP16->FP32 MMA HC up_mix (all 4 streams, 9.0 KiB SRAM).
// Grid: (ceil(n_embd / 32), 1, 1) x (128, 1, 1)
kernel void kernel_evon_hc_up_mix_q4_k_mma_f16_b32(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;

    threadgroup half tg_wx[2560u];   // 5.0 KiB: tg_w[32*40] + tg_x[32*40], aliased to float[1024]
    threadgroup float tg_out[1024u]; // 4.0 KiB (total 9.0 KiB)
    threadgroup half *tg_w = tg_wx;
    threadgroup half *tg_x = tg_wx + 1280u;

    for (uint i = tid; i < 1024u; i += 128u) tg_out[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint wr = tid >> 2u;         // 0..31 row
    const uint wc = (tid & 3u) << 3u;  // 0, 8, 16, 24
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);

    const uint xb = tid >> 2u;         // 0..31 token
    const uint xk = (tid & 3u) << 3u;  // 0, 8, 16, 24
    const bool valid_b = xb < args.n_tok;
    const uint hc_dim = args.n_embd * 4u;

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const uchar *blk = w_up + ulong(s * args.n_embd + r_clamped) * 144ul;
        float ds[8], ms[8];
        if (valid_r) {
            const float2 dm = float2(*(device const half2 *)blk);
            device const uchar *sc = blk + 4u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                ds[j] = dm.x * float(sc[j] & 63u);
                ms[j] = -dm.y * float(sc[j + 4u] & 63u);
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                ds[j] = dm.x * float((sc[j + 4u] & 15u) | ((sc[j - 4u] >> 6u) << 4u));
                ms[j] = -dm.y * float((sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = sub << 5u;
                threadgroup half4 *dx4 = (threadgroup half4 *)(tg_x + xb * 40u + xk);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(lo + ulong(xb) * 256ul + k_base + xk);
                    dx4[0] = half4(xp4[0]);
                    dx4[1] = half4(xp4[1]);
                } else {
                    dx4[0] = half4(0.0h);
                    dx4[1] = half4(0.0h);
                }
                threadgroup half4 *dw4 = (threadgroup half4 *)(tg_w + wr * 40u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dw4[0] = half4(fma(float4((q0 >> sh) & 15u), d, m));
                    dw4[1] = half4(fma(float4((q1 >> sh) & 15u), d, m));
                } else {
                    dw4[0] = half4(0.0h);
                    dw4[1] = half4(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<half, 8, 8> mw, mx0, mx1, mx2, mx3;
                    simdgroup_load(mw, tg_w + (sg * 8u) * 40u + ks, 40u);
                    simdgroup_load(mx0, tg_x +  0u * 40u + ks, 40u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                    simdgroup_load(mx1, tg_x +  8u * 40u + ks, 40u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                    simdgroup_load(mx2, tg_x + 16u * 40u + ks, 40u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                    simdgroup_load(mx3, tg_x + 24u * 40u + ks, 40u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup float *tg_tmp = (threadgroup float *)tg_wx;
        simdgroup_store(acc0, tg_tmp + (sg * 8u) * 32u +  0u, 32u);
        simdgroup_store(acc1, tg_tmp + (sg * 8u) * 32u +  8u, 32u);
        simdgroup_store(acc2, tg_tmp + (sg * 8u) * 32u + 16u, 32u);
        simdgroup_store(acc3, tg_tmp + (sg * 8u) * 32u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 1024u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
                const float xv = xn[ulong(bb) * ulong(hc_dim) + s * args.n_embd + row_base + rr];
                tg_out[i] += xv * evb_sigmoid(tg_tmp[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            mixed_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_out[i] * args.inv_hc;
        }
    }
}

// Combined F32 router + F32 shexp_gate + Q8_0 shexp gate/up/SiLU (FP16->FP32 MMA, 5.0 KiB SRAM).
// Grid: (ceil(n_expert / 16) + ceil(n_ff_shexp / 16), 1, 1) x (128, 1, 1)
kernel void kernel_evon_ffn_router_shexp_mma_f16_b32(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const float *w_router      [[buffer(1)]],
        device const float *w_shexp_gate  [[buffer(2)]],
        device const uchar *wg_shexp      [[buffer(3)]],
        device const uchar *wu_shexp      [[buffer(4)]],
        device const float *x_mixed       [[buffer(5)]],
        device float *router_logits       [[buffer(6)]],
        device float *shexp_gate_out      [[buffer(7)]],
        device float *shexp_mid_out       [[buffer(8)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint k = args.n_embd;
    const uint n_exp_tgs = (args.n_expert + 15u) >> 4u;

    threadgroup half tg_buf[2560u]; // 5.0 KiB: tg_x[32*40] + tg_wg[16*40] + tg_wu[16*40]
    threadgroup half *tg_x = tg_buf;
    threadgroup half *tg_wg = tg_buf + 1280u;
    threadgroup half *tg_wu = tg_buf + 1920u;

    const uint xb = tid >> 2u;         // 0..31 token
    const uint xk = (tid & 3u) << 3u;  // 0, 8, 16, 24
    const bool valid_b = xb < args.n_tok;

    const uint wr = tid >> 3u;         // 0..15 row
    const uint wc = (tid & 7u) << 2u;  // 0, 4, .., 28

    if (tg < n_exp_tgs) {
        const uint row_base = tg * 16u;
        const bool valid_r = (row_base + wr) < args.n_expert;
        const uint r_clamped = min(row_base + wr, args.n_expert - 1u);
        device const float *w_row = w_router + ulong(r_clamped) * ulong(k);

        const uint b_off = (sg >> 1u) * 16u;
        const uint r_off = (sg & 1u) * 8u;
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        float gate_local = 0.0f;
        const bool do_gate = (tg == 0u);

        for (uint k_base = 0u; k_base < k; k_base += 32u) {
            threadgroup half4 *dx4 = (threadgroup half4 *)(tg_x + xb * 40u + xk);
            if (valid_b) {
                device const float4 *xp4 = (device const float4 *)(x_mixed + ulong(xb) * ulong(k) + k_base + xk);
                const float4 x0 = xp4[0], x1 = xp4[1];
                dx4[0] = half4(x0);
                dx4[1] = half4(x1);
                if (do_gate) {
                    device const float4 *gp4 = (device const float4 *)(w_shexp_gate + k_base + xk);
                    gate_local = fma(dot(gp4[0], x0), 1.0f, fma(dot(gp4[1], x1), 1.0f, gate_local));
                }
            } else {
                dx4[0] = half4(0.0h);
                dx4[1] = half4(0.0h);
            }
            threadgroup half4 *dw4 = (threadgroup half4 *)(tg_wg + wr * 40u + wc);
            dw4[0] = valid_r ? half4(*(device const float4 *)(w_row + k_base + wc)) : half4(0.0h);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> mw, mx0, mx1;
                simdgroup_load(mw, tg_wg + r_off * 40u + ks, 40u);
                simdgroup_load(mx0, tg_x + (b_off + 0u) * 40u + ks, 40u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_load(mx1, tg_x + (b_off + 8u) * 40u + ks, 40u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (do_gate) {
            gate_local += simd_shuffle_xor(gate_local, 2u);
            gate_local += simd_shuffle_xor(gate_local, 1u);
            if ((tid & 3u) == 0u && valid_b) {
                shexp_gate_out[xb] = evb_sigmoid(gate_local);
            }
        }
        threadgroup float *tg_out = (threadgroup float *)tg_buf;
        simdgroup_store(acc0, tg_out + r_off * 32u + b_off, 32u);
        simdgroup_store(acc1, tg_out + r_off * 32u + b_off + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 512u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_expert) {
                router_logits[ulong(bb) * ulong(args.n_expert) + row_base + rr] = tg_out[i];
            }
        }
    } else {
        const uint row_base = (tg - n_exp_tgs) * 16u;
        if (row_base >= args.n_ff_shexp) return;
        const bool valid_r = (row_base + wr) < args.n_ff_shexp;
        const uint r_clamped = min(row_base + wr, args.n_ff_shexp - 1u);
        const uint nb = k >> 5u;
        const ulong rb = ulong(nb) * 34ul;
        device const uchar *wg_row = wg_shexp + ulong(r_clamped) * rb;
        device const uchar *wu_row = wu_shexp + ulong(r_clamped) * rb;

        const bool is_up = (sg >= 2u);
        const uint r_off = (sg & 1u) * 8u;
        threadgroup half *tg_src = is_up ? tg_wu : tg_wg;
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint ib = 0u; ib < nb; ++ib) {
            const uint k_base = ib << 5u;
            threadgroup half4 *dx4 = (threadgroup half4 *)(tg_x + xb * 40u + xk);
            if (valid_b) {
                device const float4 *xp4 = (device const float4 *)(x_mixed + ulong(xb) * ulong(k) + k_base + xk);
                dx4[0] = half4(xp4[0]);
                dx4[1] = half4(xp4[1]);
            } else {
                dx4[0] = half4(0.0h);
                dx4[1] = half4(0.0h);
            }
            threadgroup half4 *dg4 = (threadgroup half4 *)(tg_wg + wr * 40u + wc);
            threadgroup half4 *du4 = (threadgroup half4 *)(tg_wu + wr * 40u + wc);
            if (valid_r) {
                device const uchar *bg = wg_row + ulong(ib) * 34ul;
                device const uchar *bu = wu_row + ulong(ib) * 34ul;
                dg4[0] = half4(float4(char4(*(device const packed_char4 *)(bg + 2u + wc))) * evb_half_load(bg));
                du4[0] = half4(float4(char4(*(device const packed_char4 *)(bu + 2u + wc))) * evb_half_load(bu));
            } else {
                dg4[0] = half4(0.0h);
                du4[0] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> mw, mx0, mx1, mx2, mx3;
                simdgroup_load(mw, tg_src + r_off * 40u + ks, 40u);
                simdgroup_load(mx0, tg_x +  0u * 40u + ks, 40u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_load(mx1, tg_x +  8u * 40u + ks, 40u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                simdgroup_load(mx2, tg_x + 16u * 40u + ks, 40u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                simdgroup_load(mx3, tg_x + 24u * 40u + ks, 40u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float *tg_wg_f = (threadgroup float *)tg_buf;
        threadgroup float *tg_wu_f = tg_wg_f + 512u;
        threadgroup float *dst_f = is_up ? tg_wu_f : tg_wg_f;
        simdgroup_store(acc0, dst_f + r_off * 32u +  0u, 32u);
        simdgroup_store(acc1, dst_f + r_off * 32u +  8u, 32u);
        simdgroup_store(acc2, dst_f + r_off * 32u + 16u, 32u);
        simdgroup_store(acc3, dst_f + r_off * 32u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 512u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_ff_shexp) {
                shexp_mid_out[ulong(bb) * ulong(args.n_ff_shexp) + row_base + rr] =
                    evb_silu(tg_wg_f[i]) * tg_wu_f[i];
            }
        }
    }
}

// 32x32 Q8_0 shexp_down FP16->FP32 MMA scaled by shexp_gate[b].
// Grid: (ceil(n_embd / 32), 1, 1) x (128, 1, 1) | 5.0 KiB SRAM
kernel void kernel_evon_ffn_shexp_down_q8_0_mma_f16_b32(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const uchar *wd_shexp      [[buffer(1)]],
        device const float *shexp_mid     [[buffer(2)]],
        device const float *shexp_gate    [[buffer(3)]],
        device float *blk_out             [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n_embd) return;
    const uint k = args.n_ff_shexp;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup half tg_buf[2560u]; // 5.0 KiB: tg_w[32*40] + tg_x[32*40], aliased to float[1024]
    threadgroup half *tg_w = tg_buf;
    threadgroup half *tg_x = tg_buf + 1280u;

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;         // 0..31 row
    const uint wc = (tid & 3u) << 3u;  // 0, 8, 16, 24
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);
    device const uchar *w_row = wd_shexp + ulong(r_clamped) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        const uint k_base = ib << 5u;
        threadgroup half4 *dx4 = (threadgroup half4 *)(tg_x + xb * 40u + xk);
        if (valid_b) {
            device const float4 *xp4 = (device const float4 *)(shexp_mid + ulong(xb) * ulong(k) + k_base + xk);
            dx4[0] = half4(xp4[0]);
            dx4[1] = half4(xp4[1]);
        } else {
            dx4[0] = half4(0.0h);
            dx4[1] = half4(0.0h);
        }
        threadgroup half4 *dw4 = (threadgroup half4 *)(tg_w + wr * 40u + wc);
        if (valid_r) {
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = evb_half_load(blk);
            dw4[0] = half4(float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d);
            dw4[1] = half4(float4(char4(*(device const packed_char4 *)(blk + 2u + wc + 4u))) * d);
        } else {
            dw4[0] = half4(0.0h);
            dw4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> mw, mx0, mx1, mx2, mx3;
            simdgroup_load(mw, tg_w + (sg * 8u) * 40u + ks, 40u);
            simdgroup_load(mx0, tg_x +  0u * 40u + ks, 40u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            simdgroup_load(mx1, tg_x +  8u * 40u + ks, 40u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            simdgroup_load(mx2, tg_x + 16u * 40u + ks, 40u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
            simdgroup_load(mx3, tg_x + 24u * 40u + ks, 40u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *tg_out = (threadgroup float *)tg_buf;
    simdgroup_store(acc0, tg_out + (sg * 8u) * 32u +  0u, 32u);
    simdgroup_store(acc1, tg_out + (sg * 8u) * 32u +  8u, 32u);
    simdgroup_store(acc2, tg_out + (sg * 8u) * 32u + 16u, 32u);
    simdgroup_store(acc3, tg_out + (sg * 8u) * 32u + 24u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            blk_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_out[i] * shexp_gate[bb];
        }
    }
}

// 64x8 Q4_K FP16->FP32 MMA: Grid (ceil(n / 64), 1, 1) x (128, 1, 1) | 5.625 KiB SRAM
kernel void kernel_evon_mm_q4_k_mma_f16_b8(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 64u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup half tg_w[64u * 40u]; // 5.0 KiB
    threadgroup half tg_x[8u * 40u];  // 0.625 KiB (total 5.625 KiB)

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 1u;         // 0..63 row
    const uint wc = (tid & 1u) << 4u;  // 0 or 16
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 3u;         // 0..7 (when tid < 64)
    const uint xk = (tid & 7u) << 2u;  // 0, 4, ..., 28
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q_arr[4] = {qp[0], qp[1], qp[2], qp[3]};
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                if (tid < 64u) {
                    *(threadgroup half4 *)(tg_x + xb * 40u + xk) = valid_b
                        ? half4(*(device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk))
                        : half4(0.0h);
                }
                threadgroup half4 *dw4 = (threadgroup half4 *)(tg_w + wr * 40u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    #pragma unroll
                    for (uint c = 0u; c < 4u; ++c) {
                        dw4[c] = half4(fma(float4((q_arr[c] >> sh) & 15u), d, m));
                    }
                } else {
                    #pragma unroll
                    for (uint c = 0u; c < 4u; ++c) dw4[c] = half4(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<half, 8, 8> mw0, mw1, mx;
                    simdgroup_load(mx, tg_x + ks, 40u, ulong2(0), true);
                    simdgroup_load(mw0, tg_w + (sg * 16u) * 40u + ks, 40u);
                    simdgroup_multiply_accumulate(acc0, mw0, mx, acc0);
                    simdgroup_load(mw1, tg_w + (sg * 16u + 8u) * 40u + ks, 40u);
                    simdgroup_multiply_accumulate(acc1, mw1, mx, acc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup float *tg_out = (threadgroup float *)tg_w;
    simdgroup_store(acc0, tg_out + (sg * 16u) * 8u, 8u);
    simdgroup_store(acc1, tg_out + (sg * 16u + 8u) * 8u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 3u, bb = i & 7u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_out[i];
        }
    }
}

// 64x8 Q5_K FP16->FP32 MMA: Grid (ceil(n / 64), 1, 1) x (128, 1, 1) | 5.625 KiB SRAM
kernel void kernel_evon_mm_q5_k_mma_f16_b8(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 64u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup half tg_w[64u * 40u];
    threadgroup half tg_x[8u * 40u];

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 1u;
    const uint wc = (tid & 1u) << 4u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 3u;
    const uint xk = (tid & 7u) << 2u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar4 *qhp = (device const uchar4 *)(blk + 16u + wc);
        const uchar4 qhs[4] = {qhp[0], qhp[1], qhp[2], qhp[3]};

        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint k_base = (ib << 8u) + (sub << 5u);
            if (tid < 64u) {
                *(threadgroup half4 *)(tg_x + xb * 40u + xk) = valid_b
                    ? half4(*(device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk))
                    : half4(0.0h);
            }
            threadgroup half4 *dw4 = (threadgroup half4 *)(tg_w + wr * 40u + wc);
            if (valid_r) {
                uchar s0, m0;
                if (sub < 4u) { s0 = sc[sub] & 63u; m0 = sc[sub + 4u] & 63u; }
                else {
                    s0 = (sc[sub + 4u] & 15u) | ((sc[sub - 4u] >> 6u) << 4u);
                    m0 = (sc[sub + 4u] >> 4u) | ((sc[sub] >> 6u) << 4u);
                }
                const float d = dm.x * float(s0);
                const float m = -dm.y * float(m0);
                const uint sh = (sub & 1u) * 4u;
                const uchar u_mask = uchar(1u << sub);
                device const uchar4 *qp = (device const uchar4 *)(blk + 48u + ((sub >> 1u) << 5u) + wc);
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    const uchar4 qb = qp[c];
                    const uchar4 hb = qhs[c];
                    const float4 qf = float4(((qb >> sh) & 15u) | select(uchar4(0u), uchar4(16u), (hb & u_mask) != uchar4(0u)));
                    dw4[c] = half4(fma(qf, d, m));
                }
            } else {
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) dw4[c] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> mw0, mw1, mx;
                simdgroup_load(mx, tg_x + ks, 40u, ulong2(0), true);
                simdgroup_load(mw0, tg_w + (sg * 16u) * 40u + ks, 40u);
                simdgroup_multiply_accumulate(acc0, mw0, mx, acc0);
                simdgroup_load(mw1, tg_w + (sg * 16u + 8u) * 40u + ks, 40u);
                simdgroup_multiply_accumulate(acc1, mw1, mx, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup float *tg_out = (threadgroup float *)tg_w;
    simdgroup_store(acc0, tg_out + (sg * 16u) * 8u, 8u);
    simdgroup_store(acc1, tg_out + (sg * 16u + 8u) * 8u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 3u, bb = i & 7u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_out[i];
        }
    }
}

// True NR0=2 L1-cached Q5_K for B=2, B=3 (0 KiB SRAM, loads x[b] ONCE across 2 rows!).
// Grid: (ceil(n / 8), 1, 1) x (128, 1, 1)
template <uint BT>
kernel void kernel_evon_mm_q5_k_l1_nr2_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint NR0 = 2u;
    constexpr ushort kmask1 = 0x3f3fu;
    constexpr ushort kmask2 = 0x0f0fu;
    constexpr ushort kmask3 = 0xc0c0u;

    const uint row0 = (tgpig * 4u + sg) * NR0;
    if (row0 >= args.n) return;
    const bool has_r1 = (row0 + 1u) < args.n;

    const uint nb = args.k >> 8u;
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

    float acc[NR0][BT];
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) acc[r][b] = 0.0f;
    }

    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qh_lane_off = 16u + (ir << 3u);
    const uint qs_lane_off = 48u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);
    device const uchar *bl0 = w + ulong(row0) * row_bytes + ulong(ix) * 176ul;
    device const uchar *bl1 = w + ulong(has_r1 ? (row0 + 1u) : row0) * row_bytes + ulong(ix) * 176ul;

    for (uint ib = ix; ib < nb; ib += 4u) {
        const uint xo = (ib << 8u) + y_lane_off;
        const float2 dm0 = float2(*(device const half2 *)bl0);
        const float2 dm1 = float2(*(device const half2 *)bl1);
        device const ushort *sc0 = (device const ushort *)(bl0 + sc_lane_off);
        device const ushort *sc1 = (device const ushort *)(bl1 + sc_lane_off);
        const ushort s0_0 = sc0[0], s0_2 = sc0[2], s0_4 = sc0[4];
        const ushort s1_0 = sc1[0], s1_2 = sc1[2], s1_4 = sc1[4];
        const uchar4 h0_0 = *(device const uchar4 *)(bl0 + qh_lane_off);
        const uchar4 h0_1 = *(device const uchar4 *)(bl0 + qh_lane_off + 4u);
        const uchar4 h1_0 = *(device const uchar4 *)(bl1 + qh_lane_off);
        const uchar4 h1_1 = *(device const uchar4 *)(bl1 + qh_lane_off + 4u);

        // First half: dims 0..127
        {
            const ushort sc0_a = s0_0 & kmask1, sc0_b = s0_2 & kmask1;
            const ushort sc1_a = s1_0 & kmask1, sc1_b = s1_2 & kmask1;
            const float d0_0 = dm0.x * float(sc0_a & 0xFFu), d0_1 = dm0.x * float(sc0_a >> 8u);
            const float m0_0 = -dm0.y * float(sc0_b & 0xFFu), m0_1 = -dm0.y * float(sc0_b >> 8u);
            const float d1_0 = dm1.x * float(sc1_a & 0xFFu), d1_1 = dm1.x * float(sc1_a >> 8u);
            const float m1_0 = -dm1.y * float(sc1_b & 0xFFu), m1_1 = -dm1.y * float(sc1_b >> 8u);
            const uchar4 q0a = *(device const uchar4 *)(bl0 + qs_lane_off);
            const uchar4 q0b = *(device const uchar4 *)(bl0 + qs_lane_off + 4u);
            const uchar4 q1a = *(device const uchar4 *)(bl1 + qs_lane_off);
            const uchar4 q1b = *(device const uchar4 *)(bl1 + qs_lane_off + 4u);
            const half4 w0a = half4(float4(q0a & 0x0Fu) + float4(h0_0 & hm1) * hm1_s);
            const half4 w0b = half4(float4(q0b & 0x0Fu) + float4(h0_1 & hm1) * hm1_s);
            const half4 w0c = half4(float4(q0a >> 4u)   + float4(h0_0 & hm2) * hm2_s);
            const half4 w0d = half4(float4(q0b >> 4u)   + float4(h0_1 & hm2) * hm2_s);
            const half4 w1a = half4(float4(q1a & 0x0Fu) + float4(h1_0 & hm1) * hm1_s);
            const half4 w1b = half4(float4(q1b & 0x0Fu) + float4(h1_1 & hm1) * hm1_s);
            const half4 w1c = half4(float4(q1a >> 4u)   + float4(h1_0 & hm2) * hm2_s);
            const half4 w1d = half4(float4(q1b >> 4u)   + float4(h1_1 & hm2) * hm2_s);
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    device const float *y4 = x + ulong(b) * ulong(args.k) + xo;
                    const float4 la = *(device const float4 *)(y4 + 0u);
                    const float4 lb = *(device const float4 *)(y4 + 4u);
                    const float4 lc = *(device const float4 *)(y4 + 32u);
                    const float4 ld = *(device const float4 *)(y4 + 36u);
                    const float sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
                    const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
                    const float p0 = fma(d0_0, dot(la, float4(w0a)) + dot(lb, float4(w0b)),
                                         d0_1 * (dot(lc, float4(w0c)) + dot(ld, float4(w0d))));
                    acc[0][b] = fma(sy0, m0_0, fma(sy1, m0_1, acc[0][b] + p0));
                    if (has_r1) {
                        const float p1 = fma(d1_0, dot(la, float4(w1a)) + dot(lb, float4(w1b)),
                                             d1_1 * (dot(lc, float4(w1c)) + dot(ld, float4(w1d))));
                        acc[1][b] = fma(sy0, m1_0, fma(sy1, m1_1, acc[1][b] + p1));
                    }
                }
            }
        }
        // Second half: dims 128..255
        {
            const ushort sc0_c = ((s0_4 >> 0u) & kmask2) | ((s0_0 & kmask3) >> 2u);
            const ushort sc0_d = ((s0_4 >> 4u) & kmask2) | ((s0_2 & kmask3) >> 2u);
            const ushort sc1_c = ((s1_4 >> 0u) & kmask2) | ((s1_0 & kmask3) >> 2u);
            const ushort sc1_d = ((s1_4 >> 4u) & kmask2) | ((s1_2 & kmask3) >> 2u);
            const float d0_2 = dm0.x * float(sc0_c & 0xFFu), d0_3 = dm0.x * float(sc0_c >> 8u);
            const float m0_2 = -dm0.y * float(sc0_d & 0xFFu), m0_3 = -dm0.y * float(sc0_d >> 8u);
            const float d1_2 = dm1.x * float(sc1_c & 0xFFu), d1_3 = dm1.x * float(sc1_c >> 8u);
            const float m1_2 = -dm1.y * float(sc1_d & 0xFFu), m1_3 = -dm1.y * float(sc1_d >> 8u);
            const uchar4 q0a = *(device const uchar4 *)(bl0 + qs_lane_off + 64u);
            const uchar4 q0b = *(device const uchar4 *)(bl0 + qs_lane_off + 68u);
            const uchar4 q1a = *(device const uchar4 *)(bl1 + qs_lane_off + 64u);
            const uchar4 q1b = *(device const uchar4 *)(bl1 + qs_lane_off + 68u);
            const half4 w0a = half4(float4(q0a & 0x0Fu) + float4(h0_0 & hm3) * hm3_s);
            const half4 w0b = half4(float4(q0b & 0x0Fu) + float4(h0_1 & hm3) * hm3_s);
            const half4 w0c = half4(float4(q0a >> 4u)   + float4(h0_0 & hm4) * hm4_s);
            const half4 w0d = half4(float4(q0b >> 4u)   + float4(h0_1 & hm4) * hm4_s);
            const half4 w1a = half4(float4(q1a & 0x0Fu) + float4(h1_0 & hm3) * hm3_s);
            const half4 w1b = half4(float4(q1b & 0x0Fu) + float4(h1_1 & hm3) * hm3_s);
            const half4 w1c = half4(float4(q1a >> 4u)   + float4(h1_0 & hm4) * hm4_s);
            const half4 w1d = half4(float4(q1b >> 4u)   + float4(h1_1 & hm4) * hm4_s);
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    device const float *y4 = x + ulong(b) * ulong(args.k) + xo;
                    const float4 ha = *(device const float4 *)(y4 + 128u);
                    const float4 hb = *(device const float4 *)(y4 + 132u);
                    const float4 hc = *(device const float4 *)(y4 + 160u);
                    const float4 hd = *(device const float4 *)(y4 + 164u);
                    const float sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
                    const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);
                    const float p0 = fma(d0_2, dot(ha, float4(w0a)) + dot(hb, float4(w0b)),
                                         d0_3 * (dot(hc, float4(w0c)) + dot(hd, float4(w0d))));
                    acc[0][b] = fma(sy2, m0_2, fma(sy3, m0_3, acc[0][b] + p0));
                    if (has_r1) {
                        const float p1 = fma(d1_2, dot(ha, float4(w1a)) + dot(hb, float4(w1b)),
                                             d1_3 * (dot(hc, float4(w1c)) + dot(hd, float4(w1d))));
                        acc[1][b] = fma(sy2, m1_2, fma(sy3, m1_3, acc[1][b] + p1));
                    }
                }
            }
        }
        bl0 += 4u * 176ul;
        bl1 += 4u * 176ul;
    }
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        if (b < args.n_tok) {
            const float s0 = simd_sum(acc[0][b]);
            const float s1 = simd_sum(acc[1][b]);
            if (lane == 0u) {
                y[ulong(b) * ulong(args.n) + row0] = s0;
                if (has_r1) y[ulong(b) * ulong(args.n) + row0 + 1u] = s1;
            }
        }
    }
}

template [[host_name("kernel_evon_mm_q5_k_l1_nr2_b2")]] kernel void kernel_evon_mm_q5_k_l1_nr2_t<2u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_l1_nr2_b3")]] kernel void kernel_evon_mm_q5_k_l1_nr2_t<3u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint, uint, uint);

// ===========================================================================
// Stage 2C-4H: Exact-FP32 36-Stride Coalesced float4 + Hardware-Transpose MMA
// Zero FP16 input rounding (100% greedy parity!), eliminates scalar bank-
// conflicting tg_x stores across B=8 & B=32, adds hc_up_mix MMA for B=4..8!
// ===========================================================================

// 64x8 Q4_K exact-FP32 hw-transpose MMA: Grid (ceil(n / 64), 1, 1) x (128, 1, 1) | 10.125 KiB SRAM
kernel void kernel_evon_mm_q4_k_mma_hw_b8(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 64u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[64u * 36u];
    threadgroup float tg_x[8u * 36u];

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 1u;
    const uint wc = (tid & 1u) << 4u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 3u;
    const uint xk = (tid & 7u) << 2u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q_arr[4] = {qp[0], qp[1], qp[2], qp[3]};
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                if (tid < 64u) {
                    *(threadgroup float4 *)(tg_x + xb * 36u + xk) = valid_b
                        ? *(device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk)
                        : float4(0.0f);
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    #pragma unroll
                    for (uint c = 0u; c < 4u; ++c) {
                        dst4[c] = fma(float4((q_arr[c] >> sh) & 15u), d, m);
                    }
                } else {
                    #pragma unroll
                    for (uint c = 0u; c < 4u; ++c) dst4[c] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw0, mw1, mx;
                    simdgroup_load(mx, tg_x + ks, 36u, ulong2(0), true);
                    simdgroup_load(mw0, tg_w + (sg * 16u) * 36u + ks, 36u);
                    simdgroup_multiply_accumulate(acc0, mw0, mx, acc0);
                    simdgroup_load(mw1, tg_w + (sg * 16u + 8u) * 36u + ks, 36u);
                    simdgroup_multiply_accumulate(acc1, mw1, mx, acc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc0, tg_w + (sg * 16u) * 8u, 8u);
    simdgroup_store(acc1, tg_w + (sg * 16u + 8u) * 8u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 3u, bb = i & 7u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 64x8 Q5_K exact-FP32 hw-transpose MMA: Grid (ceil(n / 64), 1, 1) x (128, 1, 1) | 10.125 KiB SRAM
kernel void kernel_evon_mm_q5_k_mma_hw_b8(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 64u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup float tg_w[64u * 36u];
    threadgroup float tg_x[8u * 36u];

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 1u;
    const uint wc = (tid & 1u) << 4u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 3u;
    const uint xk = (tid & 7u) << 2u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar4 *qhp = (device const uchar4 *)(blk + 16u + wc);
        const uchar4 qhs[4] = {qhp[0], qhp[1], qhp[2], qhp[3]};

        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint k_base = (ib << 8u) + (sub << 5u);
            if (tid < 64u) {
                *(threadgroup float4 *)(tg_x + xb * 36u + xk) = valid_b
                    ? *(device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk)
                    : float4(0.0f);
            }
            threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
            if (valid_r) {
                uchar s0, m0;
                if (sub < 4u) { s0 = sc[sub] & 63u; m0 = sc[sub + 4u] & 63u; }
                else {
                    s0 = (sc[sub + 4u] & 15u) | ((sc[sub - 4u] >> 6u) << 4u);
                    m0 = (sc[sub + 4u] >> 4u) | ((sc[sub] >> 6u) << 4u);
                }
                const float d = dm.x * float(s0);
                const float m = -dm.y * float(m0);
                const uint sh = (sub & 1u) * 4u;
                const uchar u_mask = uchar(1u << sub);
                device const uchar4 *qp = (device const uchar4 *)(blk + 48u + ((sub >> 1u) << 5u) + wc);
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    const uchar4 qb = qp[c];
                    const uchar4 hb = qhs[c];
                    const float4 qf = float4(((qb >> sh) & 15u) | select(uchar4(0u), uchar4(16u), (hb & u_mask) != uchar4(0u)));
                    dst4[c] = fma(qf, d, m);
                }
            } else {
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) dst4[c] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw0, mw1, mx;
                simdgroup_load(mx, tg_x + ks, 36u, ulong2(0), true);
                simdgroup_load(mw0, tg_w + (sg * 16u) * 36u + ks, 36u);
                simdgroup_multiply_accumulate(acc0, mw0, mx, acc0);
                simdgroup_load(mw1, tg_w + (sg * 16u + 8u) * 36u + ks, 36u);
                simdgroup_multiply_accumulate(acc1, mw1, mx, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc0, tg_w + (sg * 16u) * 8u, 8u);
    simdgroup_store(acc1, tg_w + (sg * 16u + 8u) * 8u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 3u, bb = i & 7u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 32x32 Q4_K exact-FP32 hw-transpose MMA: Grid (ceil(n / 32), 1, 1) x (128, 1, 1) | 9.0 KiB SRAM
kernel void kernel_evon_mm_q4_k_mma32_hw_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[32u * 36u];
    threadgroup float tg_x[32u * 36u];

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                threadgroup float4 *dx4 = (threadgroup float4 *)(tg_x + xb * 36u + xk);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                    dx4[0] = xp4[0];
                    dx4[1] = xp4[1];
                } else {
                    dx4[0] = float4(0.0f);
                    dx4[1] = float4(0.0f);
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dst4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx0, mx1, mx2, mx3;
                    simdgroup_load(mw, tg_w + (sg * 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, tg_x +  0u * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                    simdgroup_load(mx1, tg_x +  8u * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                    simdgroup_load(mx2, tg_x + 16u * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                    simdgroup_load(mx3, tg_x + 24u * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc0, tg_w + (sg * 8u) * 32u +  0u, 32u);
    simdgroup_store(acc1, tg_w + (sg * 8u) * 32u +  8u, 32u);
    simdgroup_store(acc2, tg_w + (sg * 8u) * 32u + 16u, 32u);
    simdgroup_store(acc3, tg_w + (sg * 8u) * 32u + 24u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 32x32 Q5_K exact-FP32 hw-transpose MMA: Grid (ceil(n / 32), 1, 1) x (128, 1, 1) | 9.0 KiB SRAM
kernel void kernel_evon_mm_q5_k_mma32_hw_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup float tg_w[32u * 36u];
    threadgroup float tg_x[32u * 36u];

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar4 *qhp = (device const uchar4 *)(blk + 16u + wc);
        const uchar4 qh0 = qhp[0], qh1 = qhp[1];
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 48u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                threadgroup float4 *dx4 = (threadgroup float4 *)(tg_x + xb * 36u + xk);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                    dx4[0] = xp4[0];
                    dx4[1] = xp4[1];
                } else {
                    dx4[0] = float4(0.0f);
                    dx4[1] = float4(0.0f);
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    const uchar u_mask = uchar(1u << sub);
                    const float4 qf0 = float4(((q0 >> sh) & 15u) | select(uchar4(0u), uchar4(16u), (qh0 & u_mask) != uchar4(0u)));
                    const float4 qf1 = float4(((q1 >> sh) & 15u) | select(uchar4(0u), uchar4(16u), (qh1 & u_mask) != uchar4(0u)));
                    dst4[0] = fma(qf0, d, m);
                    dst4[1] = fma(qf1, d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx0, mx1, mx2, mx3;
                    simdgroup_load(mw, tg_w + (sg * 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, tg_x +  0u * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                    simdgroup_load(mx1, tg_x +  8u * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                    simdgroup_load(mx2, tg_x + 16u * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                    simdgroup_load(mx3, tg_x + 24u * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc0, tg_w + (sg * 8u) * 32u +  0u, 32u);
    simdgroup_store(acc1, tg_w + (sg * 8u) * 32u +  8u, 32u);
    simdgroup_store(acc2, tg_w + (sg * 8u) * 32u + 16u, 32u);
    simdgroup_store(acc3, tg_w + (sg * 8u) * 32u + 24u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 32x8 Q4_K exact-FP32 hw-transpose MMA HC up_mix for B=4..8! (replaces 1.75ms scalar fallback!)
// Grid: (ceil(n_embd / 32), 1, 1) x (128, 1, 1) | 6.625 KiB SRAM
kernel void kernel_evon_hc_up_mix_q4_k_mma_hw_b8(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;

    threadgroup float tg_w[32u * 36u];
    threadgroup float tg_x[8u * 36u];
    threadgroup float tg_out[32u * 8u];

    for (uint i = tid; i < 256u; i += 128u) tg_out[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);

    const uint xb = tid >> 3u;
    const uint xk = (tid & 7u) << 2u;
    const bool valid_b = xb < args.n_tok;
    const uint hc_dim = args.n_embd * 4u;

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const uchar *blk = w_up + ulong(s * args.n_embd + r_clamped) * 144ul;
        float ds[8], ms[8];
        if (valid_r) {
            const float2 dm = float2(*(device const half2 *)blk);
            device const uchar *sc = blk + 4u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                ds[j] = dm.x * float(sc[j] & 63u);
                ms[j] = -dm.y * float(sc[j + 4u] & 63u);
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                ds[j] = dm.x * float((sc[j + 4u] & 15u) | ((sc[j - 4u] >> 6u) << 4u));
                ms[j] = -dm.y * float((sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = sub << 5u;
                if (tid < 64u) {
                    *(threadgroup float4 *)(tg_x + xb * 36u + xk) = valid_b
                        ? *(device const float4 *)(lo + ulong(xb) * 256ul + k_base + xk)
                        : float4(0.0f);
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dst4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx;
                    simdgroup_load(mw, tg_w + (sg * 8u) * 36u + ks, 36u);
                    simdgroup_load(mx, tg_x + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc, mw, mx, acc);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_store(acc, tg_w + sg * 64u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 256u; i += 128u) {
            const uint rr = i >> 3u;
            const uint bb = i & 7u;
            if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
                const float xv = xn[ulong(bb) * ulong(hc_dim) + s * args.n_embd + row_base + rr];
                tg_out[i] += xv * evb_sigmoid(tg_w[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 256u; i += 128u) {
        const uint rr = i >> 3u;
        const uint bb = i & 7u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            mixed_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_out[i] * args.inv_hc;
        }
    }
}


// 32x32 Q4_K exact-FP32 hw-transpose MMA HC up_mix: Grid (ceil(n_embd / 32), 1, 1) x (128, 1, 1) | 13.0 KiB SRAM
kernel void kernel_evon_hc_up_mix_q4_k_mma_hw_b32(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;

    threadgroup float tg_w[32u * 36u];
    threadgroup float tg_x[32u * 36u];
    threadgroup float tg_out[32u * 32u];

    for (uint i = tid; i < 1024u; i += 128u) tg_out[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;
    const uint hc_dim = args.n_embd * 4u;

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const uchar *blk = w_up + ulong(s * args.n_embd + r_clamped) * 144ul;
        float ds[8], ms[8];
        if (valid_r) {
            const float2 dm = float2(*(device const half2 *)blk);
            device const uchar *sc = blk + 4u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                ds[j] = dm.x * float(sc[j] & 63u);
                ms[j] = -dm.y * float(sc[j + 4u] & 63u);
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                ds[j] = dm.x * float((sc[j + 4u] & 15u) | ((sc[j - 4u] >> 6u) << 4u));
                ms[j] = -dm.y * float((sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = sub << 5u;
                threadgroup float4 *dx4 = (threadgroup float4 *)(tg_x + xb * 36u + xk);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(lo + ulong(xb) * 256ul + k_base + xk);
                    dx4[0] = xp4[0];
                    dx4[1] = xp4[1];
                } else {
                    dx4[0] = float4(0.0f);
                    dx4[1] = float4(0.0f);
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dst4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx0, mx1, mx2, mx3;
                    simdgroup_load(mw, tg_w + (sg * 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, tg_x +  0u * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                    simdgroup_load(mx1, tg_x +  8u * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                    simdgroup_load(mx2, tg_x + 16u * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                    simdgroup_load(mx3, tg_x + 24u * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_store(acc0, tg_w + (sg * 8u) * 32u +  0u, 32u);
        simdgroup_store(acc1, tg_w + (sg * 8u) * 32u +  8u, 32u);
        simdgroup_store(acc2, tg_w + (sg * 8u) * 32u + 16u, 32u);
        simdgroup_store(acc3, tg_w + (sg * 8u) * 32u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 1024u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
                const float xv = xn[ulong(bb) * ulong(hc_dim) + s * args.n_embd + row_base + rr];
                tg_out[i] += xv * evb_sigmoid(tg_w[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            mixed_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_out[i] * args.inv_hc;
        }
    }
}

// 8x8 Q8_0 exact-FP32 hw-transpose MMA HC down (B=4..8): Grid (ceil(total_n / 8), 1, 1) x (128, 1, 1) | 10.0 KiB SRAM
kernel void kernel_evon_hc_down_q8_0_mma_hw_b8(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint tg   [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg * 8u;
    if (row_base >= total_n) return;
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup float tg_w[4u * 8u * 36u];
    threadgroup float tg_x[4u * 8u * 36u];
    threadgroup float tg_out[4u * 8u * 8u];

    const uint wr = lane >> 2u;
    const uint wc = (lane & 3u) << 3u;
    const uint row = min(row_base + wr, total_n - 1u);
    const bool valid_r = (row_base + wr) < total_n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = lane >> 2u;
    const uint xk = (lane & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    threadgroup float *my_w = tg_w + sg * (8u * 36u);
    threadgroup float *my_x = tg_x + sg * (8u * 36u);
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = sg; ib < nb; ib += 4u) {
        threadgroup float4 *dw4 = (threadgroup float4 *)(my_w + wr * 36u + wc);
        if (valid_r) {
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = evb_half_load(blk);
            dw4[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
            dw4[1] = float4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * d;
        } else {
            dw4[0] = float4(0.0f);
            dw4[1] = float4(0.0f);
        }
        const uint k_base = ib << 5u;
        threadgroup float4 *dx4 = (threadgroup float4 *)(my_x + xb * 36u + xk);
        if (valid_b) {
            device const float4 *xp4 = (device const float4 *)(xn + ulong(xb) * ulong(k) + k_base + xk);
            dx4[0] = xp4[0];
            dx4[1] = xp4[1];
        } else {
            dx4[0] = float4(0.0f);
            dx4[1] = float4(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, my_w + ks, 36u);
            simdgroup_load(mx, my_x + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, tg_out + sg * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint rr = tid >> 3u;
        const uint bb = tid & 7u;
        const uint out_r = row_base + rr;
        if (bb < args.n_tok && out_r < total_n) {
            const float tot = tg_out[tid] + tg_out[64u + tid] + tg_out[128u + tid] + tg_out[192u + tid];
            const float u = tot * args.inv_hc;
            if (out_r < args.n_lo) {
                lo_out[ulong(bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            } else {
                inj_out[ulong(bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
            }
        }
    }
}

// 8x32 Q8_0 exact-FP32 hw-transpose MMA HC down (B=32): Grid (ceil(total_n / 8), 1, 1) x (128, 1, 1) | 5.625 KiB SRAM
kernel void kernel_evon_hc_down_q8_0_mma_hw_b32(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg * 8u;
    if (row_base >= total_n) return;
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup float tg_w[8u * 36u];
    threadgroup float tg_x[32u * 36u];

    const uint wr = tid >> 3u;
    const uint wc = (tid & 7u) << 2u;
    const bool valid_r = (row_base + wr) < total_n;
    const uint row = min(row_base + wr, total_n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0u; ib < nb; ++ib) {
        if (tid < 64u) {
            threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
            if (valid_r) {
                device const uchar *blk = w_row + ulong(ib) * 34ul;
                const float d = evb_half_load(blk);
                dst4[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
            } else {
                dst4[0] = float4(0.0f);
            }
        }
        const uint k_base = ib << 5u;
        threadgroup float4 *dx4 = (threadgroup float4 *)(tg_x + xb * 36u + xk);
        if (valid_b) {
            device const float4 *xp4 = (device const float4 *)(xn + ulong(xb) * ulong(k) + k_base + xk);
            dx4[0] = xp4[0];
            dx4[1] = xp4[1];
        } else {
            dx4[0] = float4(0.0f);
            dx4[1] = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, tg_w + ks, 36u);
            simdgroup_load(mx, tg_x + (sg * 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, tg_x + sg * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256u; i += 128u) {
        const uint s_idx = i >> 6u;
        const uint loc = i & 63u;
        const uint rr = loc >> 3u;
        const uint bb = s_idx * 8u + (loc & 7u);
        const uint out_r = row_base + rr;
        if (bb < args.n_tok && out_r < total_n) {
            const float u = tg_x[i] * args.inv_hc;
            if (out_r < args.n_lo) {
                lo_out[ulong(bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            } else {
                inj_out[ulong(bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
            }
        }
    }
}

// Combined F32 router + F32 shexp_gate + Q8_0 shexp gate/up/SiLU (exact-FP32 hw-transpose MMA, 9.0 KiB SRAM).
kernel void kernel_evon_ffn_router_shexp_mma_hw_b32(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const float *w_router      [[buffer(1)]],
        device const float *w_shexp_gate  [[buffer(2)]],
        device const uchar *wg_shexp      [[buffer(3)]],
        device const uchar *wu_shexp      [[buffer(4)]],
        device const float *x_mixed       [[buffer(5)]],
        device float *router_logits       [[buffer(6)]],
        device float *shexp_gate_out      [[buffer(7)]],
        device float *shexp_mid_out       [[buffer(8)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint k = args.n_embd;
    const uint n_exp_tgs = (args.n_expert + 15u) >> 4u;

    threadgroup float tg_x[32u * 36u];
    threadgroup float tg_wg[16u * 36u];
    threadgroup float tg_wu[16u * 36u];

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    const uint wr = tid >> 3u;
    const uint wc = (tid & 7u) << 2u;

    if (tg < n_exp_tgs) {
        const uint row_base = tg * 16u;
        const bool valid_r = (row_base + wr) < args.n_expert;
        const uint r_clamped = min(row_base + wr, args.n_expert - 1u);
        device const float *w_row = w_router + ulong(r_clamped) * ulong(k);

        const uint b_off = (sg >> 1u) * 16u;
        const uint r_off = (sg & 1u) * 8u;
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        float gate_local = 0.0f;
        const bool do_gate = (tg == 0u);

        for (uint k_base = 0u; k_base < k; k_base += 32u) {
            threadgroup float4 *dx4 = (threadgroup float4 *)(tg_x + xb * 36u + xk);
            if (valid_b) {
                device const float4 *xp4 = (device const float4 *)(x_mixed + ulong(xb) * ulong(k) + k_base + xk);
                const float4 x0 = xp4[0], x1 = xp4[1];
                dx4[0] = x0;
                dx4[1] = x1;
                if (do_gate) {
                    device const float4 *gp4 = (device const float4 *)(w_shexp_gate + k_base + xk);
                    gate_local = fma(dot(gp4[0], x0), 1.0f, fma(dot(gp4[1], x1), 1.0f, gate_local));
                }
            } else {
                dx4[0] = float4(0.0f);
                dx4[1] = float4(0.0f);
            }
            threadgroup float4 *dst4 = (threadgroup float4 *)(tg_wg + wr * 36u + wc);
            dst4[0] = valid_r ? *(device const float4 *)(w_row + k_base + wc) : float4(0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx0, mx1;
                simdgroup_load(mw, tg_wg + r_off * 36u + ks, 36u);
                simdgroup_load(mx0, tg_x + (b_off + 0u) * 36u + ks, 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_load(mx1, tg_x + (b_off + 8u) * 36u + ks, 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (do_gate) {
            gate_local += simd_shuffle_xor(gate_local, 2u);
            gate_local += simd_shuffle_xor(gate_local, 1u);
            if ((tid & 3u) == 0u && valid_b) {
                shexp_gate_out[xb] = evb_sigmoid(gate_local);
            }
        }
        simdgroup_store(acc0, tg_wg + r_off * 32u + b_off, 32u);
        simdgroup_store(acc1, tg_wg + r_off * 32u + b_off + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 512u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_expert) {
                router_logits[ulong(bb) * ulong(args.n_expert) + row_base + rr] = tg_wg[i];
            }
        }
    } else {
        const uint row_base = (tg - n_exp_tgs) * 16u;
        if (row_base >= args.n_ff_shexp) return;
        const bool valid_r = (row_base + wr) < args.n_ff_shexp;
        const uint r_clamped = min(row_base + wr, args.n_ff_shexp - 1u);
        const uint nb = k >> 5u;
        const ulong rb = ulong(nb) * 34ul;
        device const uchar *wg_row = wg_shexp + ulong(r_clamped) * rb;
        device const uchar *wu_row = wu_shexp + ulong(r_clamped) * rb;

        const bool is_up = (sg >= 2u);
        const uint r_off = (sg & 1u) * 8u;
        threadgroup float *tg_src = is_up ? tg_wu : tg_wg;
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint ib = 0u; ib < nb; ++ib) {
            const uint k_base = ib << 5u;
            threadgroup float4 *dx4 = (threadgroup float4 *)(tg_x + xb * 36u + xk);
            if (valid_b) {
                device const float4 *xp4 = (device const float4 *)(x_mixed + ulong(xb) * ulong(k) + k_base + xk);
                dx4[0] = xp4[0];
                dx4[1] = xp4[1];
            } else {
                dx4[0] = float4(0.0f);
                dx4[1] = float4(0.0f);
            }
            threadgroup float4 *dg4 = (threadgroup float4 *)(tg_wg + wr * 36u + wc);
            threadgroup float4 *du4 = (threadgroup float4 *)(tg_wu + wr * 36u + wc);
            if (valid_r) {
                device const uchar *bg = wg_row + ulong(ib) * 34ul;
                device const uchar *bu = wu_row + ulong(ib) * 34ul;
                dg4[0] = float4(char4(*(device const packed_char4 *)(bg + 2u + wc))) * evb_half_load(bg);
                du4[0] = float4(char4(*(device const packed_char4 *)(bu + 2u + wc))) * evb_half_load(bu);
            } else {
                dg4[0] = float4(0.0f);
                du4[0] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx0, mx1, mx2, mx3;
                simdgroup_load(mw, tg_src + r_off * 36u + ks, 36u);
                simdgroup_load(mx0, tg_x +  0u * 36u + ks, 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_load(mx1, tg_x +  8u * 36u + ks, 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                simdgroup_load(mx2, tg_x + 16u * 36u + ks, 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
                simdgroup_load(mx3, tg_x + 24u * 36u + ks, 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, tg_src + r_off * 32u +  0u, 32u);
        simdgroup_store(acc1, tg_src + r_off * 32u +  8u, 32u);
        simdgroup_store(acc2, tg_src + r_off * 32u + 16u, 32u);
        simdgroup_store(acc3, tg_src + r_off * 32u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 512u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_ff_shexp) {
                shexp_mid_out[ulong(bb) * ulong(args.n_ff_shexp) + row_base + rr] =
                    evb_silu(tg_wg[i]) * tg_wu[i];
            }
        }
    }
}

// 32x32 Q8_0 shexp_down exact-FP32 hw-transpose MMA scaled by shexp_gate[b].
// Grid: (ceil(n_embd / 32), 1, 1) x (128, 1, 1) | 9.0 KiB SRAM
kernel void kernel_evon_ffn_shexp_down_q8_0_mma_hw_b32(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const uchar *wd_shexp      [[buffer(1)]],
        device const float *shexp_mid     [[buffer(2)]],
        device const float *shexp_gate    [[buffer(3)]],
        device float *blk_out             [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n_embd) return;
    const uint k = args.n_ff_shexp;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup float tg_w[32u * 36u];
    threadgroup float tg_x[32u * 36u];

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);
    device const uchar *w_row = wd_shexp + ulong(r_clamped) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        const uint k_base = ib << 5u;
        threadgroup float4 *dx4 = (threadgroup float4 *)(tg_x + xb * 36u + xk);
        if (valid_b) {
            device const float4 *xp4 = (device const float4 *)(shexp_mid + ulong(xb) * ulong(k) + k_base + xk);
            dx4[0] = xp4[0];
            dx4[1] = xp4[1];
        } else {
            dx4[0] = float4(0.0f);
            dx4[1] = float4(0.0f);
        }
        threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
        if (valid_r) {
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = evb_half_load(blk);
            dst4[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
            dst4[1] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc + 4u))) * d;
        } else {
            dst4[0] = float4(0.0f);
            dst4[1] = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx0, mx1, mx2, mx3;
            simdgroup_load(mw, tg_w + (sg * 8u) * 36u + ks, 36u);
            simdgroup_load(mx0, tg_x +  0u * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            simdgroup_load(mx1, tg_x +  8u * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            simdgroup_load(mx2, tg_x + 16u * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc2, mw, mx2, acc2);
            simdgroup_load(mx3, tg_x + 24u * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc3, mw, mx3, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc0, tg_w + (sg * 8u) * 32u +  0u, 32u);
    simdgroup_store(acc1, tg_w + (sg * 8u) * 32u +  8u, 32u);
    simdgroup_store(acc2, tg_w + (sg * 8u) * 32u + 16u, 32u);
    simdgroup_store(acc3, tg_w + (sg * 8u) * 32u + 24u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            blk_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_w[i] * shexp_gate[bb];
        }
    }
}

// ===========================================================================
// Stage 2C-4I Workstream D: Bank-conflict-free 36-stride non-transposed
// 2x2 exact-FP32 MMA32 & 4x2 exact-FP32 MMA64
// ===========================================================================

// 32x32 Q4_K exact-FP32 2x2 MMA (36-stride non-transposed): Grid(ceil(n/32),1,1) x (128,1,1) | 9.0 KiB SRAM
kernel void kernel_evon_mm_q4_k_mma32_2x2_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[32u * 36u];
    threadgroup float tg_x[32u * 36u];

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = sg >> 1u; // 0..1 (16 rows each)
    const uint sg_c = sg & 1u;  // 0..1 (16 tokens each)

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(xk + 0u) * 36u + xb] = x0.x;
                    tg_x[(xk + 1u) * 36u + xb] = x0.y;
                    tg_x[(xk + 2u) * 36u + xb] = x0.z;
                    tg_x[(xk + 3u) * 36u + xb] = x0.w;
                    tg_x[(xk + 4u) * 36u + xb] = x1.x;
                    tg_x[(xk + 5u) * 36u + xb] = x1.y;
                    tg_x[(xk + 6u) * 36u + xb] = x1.z;
                    tg_x[(xk + 7u) * 36u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 36u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dst4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
                    simdgroup_load(mw0, tg_w + (sg_r * 16u + 0u) * 36u + ks, 36u);
                    simdgroup_load(mw1, tg_w + (sg_r * 16u + 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, tg_x + ks * 36u + sg_c * 16u + 0u, 36u);
                    simdgroup_load(mx1, tg_x + ks * 36u + sg_c * 16u + 8u, 36u);
                    simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                    simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                    simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                    simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
    simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 32x32 Q5_K exact-FP32 2x2 MMA (36-stride non-transposed): Grid(ceil(n/32),1,1) x (128,1,1) | 9.0 KiB SRAM
kernel void kernel_evon_mm_q5_k_mma32_2x2_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup float tg_w[32u * 36u];
    threadgroup float tg_x[32u * 36u];

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar *qh = blk + 16u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 48u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            const uchar4 h0 = *(device const uchar4 *)(qh + wc);
            const uchar4 h1 = *(device const uchar4 *)(qh + wc + 4u);
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(xk + 0u) * 36u + xb] = x0.x;
                    tg_x[(xk + 1u) * 36u + xb] = x0.y;
                    tg_x[(xk + 2u) * 36u + xb] = x0.z;
                    tg_x[(xk + 3u) * 36u + xb] = x0.w;
                    tg_x[(xk + 4u) * 36u + xb] = x1.x;
                    tg_x[(xk + 5u) * 36u + xb] = x1.y;
                    tg_x[(xk + 6u) * 36u + xb] = x1.z;
                    tg_x[(xk + 7u) * 36u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 36u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    const uint mask = 1u << sub;
                    const uint4 w0 = uint4((q0 >> sh) & 15u) | select(uint4(0u), uint4(16u), (uint4(h0) & mask) != 0u);
                    const uint4 w1 = uint4((q1 >> sh) & 15u) | select(uint4(0u), uint4(16u), (uint4(h1) & mask) != 0u);
                    dst4[0] = fma(float4(w0), d, m);
                    dst4[1] = fma(float4(w1), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
                    simdgroup_load(mw0, tg_w + (sg_r * 16u + 0u) * 36u + ks, 36u);
                    simdgroup_load(mw1, tg_w + (sg_r * 16u + 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, tg_x + ks * 36u + sg_c * 16u + 0u, 36u);
                    simdgroup_load(mx1, tg_x + ks * 36u + sg_c * 16u + 8u, 36u);
                    simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                    simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                    simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                    simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
    simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 32x32 Q4_K exact-FP32 2x2 MMA HC up_mix (36-stride non-transposed): Grid(ceil(n_embd/32),1,1) x (128,1,1) | 13.0 KiB SRAM
kernel void kernel_evon_hc_up_mix_q4_k_mma32_2x2_b32(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;

    threadgroup float tg_w[32u * 36u];
    threadgroup float tg_x[32u * 36u];
    threadgroup float tg_out[32u * 32u];

    for (uint i = tid; i < 1024u; i += 128u) tg_out[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;
    const uint hc_dim = args.n_embd * 4u;

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const uchar *blk = w_up + ulong(s * args.n_embd + r_clamped) * 144ul;
        float ds[8], ms[8];
        if (valid_r) {
            const float2 dm = float2(*(device const half2 *)blk);
            device const uchar *sc = blk + 4u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                ds[j] = dm.x * float(sc[j] & 63u);
                ms[j] = -dm.y * float(sc[j + 4u] & 63u);
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                ds[j] = dm.x * float((sc[j + 4u] & 15u) | ((sc[j - 4u] >> 6u) << 4u));
                ms[j] = -dm.y * float((sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = sub << 5u;
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(lo + ulong(xb) * 256ul + k_base + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(xk + 0u) * 36u + xb] = x0.x;
                    tg_x[(xk + 1u) * 36u + xb] = x0.y;
                    tg_x[(xk + 2u) * 36u + xb] = x0.z;
                    tg_x[(xk + 3u) * 36u + xb] = x0.w;
                    tg_x[(xk + 4u) * 36u + xb] = x1.x;
                    tg_x[(xk + 5u) * 36u + xb] = x1.y;
                    tg_x[(xk + 6u) * 36u + xb] = x1.z;
                    tg_x[(xk + 7u) * 36u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 36u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dst4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
                    simdgroup_load(mw0, tg_w + (sg_r * 16u + 0u) * 36u + ks, 36u);
                    simdgroup_load(mw1, tg_w + (sg_r * 16u + 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, tg_x + ks * 36u + sg_c * 16u + 0u, 36u);
                    simdgroup_load(mx1, tg_x + ks * 36u + sg_c * 16u + 8u, 36u);
                    simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                    simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                    simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                    simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
        simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
        simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
        simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 1024u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
                const float xv = xn[ulong(bb) * ulong(hc_dim) + s * args.n_embd + row_base + rr];
                tg_out[i] += xv * evb_sigmoid(tg_w[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            mixed_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_out[i] * args.inv_hc;
        }
    }
}

// 64x32 Q4_K exact-FP32 4x2 MMA (36-stride non-transposed): Grid(ceil(n/64),1,1) x (256,1,1) | 13.5 KiB SRAM
kernel void kernel_evon_mm_q4_k_mma64_nt_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 64u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[64u * 36u];
    threadgroup float tg_x[32u * 36u];

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = sg >> 1u; // 0..3 (16 rows each -> 64 rows)
    const uint sg_c = sg & 1u;  // 0..1 (16 cols each -> 32 cols)

    const uint wr = tid >> 2u;         // 0..63
    const uint wc = (tid & 3u) << 3u;  // 0,8,16,24
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;         // 0..31 when tid < 128
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                if (tid < 128u) {
                    if (valid_b) {
                        device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                        const float4 x0 = xp4[0], x1 = xp4[1];
                        tg_x[(xk + 0u) * 36u + xb] = x0.x;
                        tg_x[(xk + 1u) * 36u + xb] = x0.y;
                        tg_x[(xk + 2u) * 36u + xb] = x0.z;
                        tg_x[(xk + 3u) * 36u + xb] = x0.w;
                        tg_x[(xk + 4u) * 36u + xb] = x1.x;
                        tg_x[(xk + 5u) * 36u + xb] = x1.y;
                        tg_x[(xk + 6u) * 36u + xb] = x1.z;
                        tg_x[(xk + 7u) * 36u + xb] = x1.w;
                    } else {
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 36u + xb] = 0.0f;
                    }
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dst4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
                    simdgroup_load(mw0, tg_w + (sg_r * 16u + 0u) * 36u + ks, 36u);
                    simdgroup_load(mw1, tg_w + (sg_r * 16u + 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, tg_x + ks * 36u + sg_c * 16u + 0u, 36u);
                    simdgroup_load(mx1, tg_x + ks * 36u + sg_c * 16u + 8u, 36u);
                    simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                    simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                    simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                    simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
    simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 2048u; i += 256u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}


// ===========================================================================
// Stage 2C-4J Workstream C: Exact-FP32 NR0=4 B=1 Q5_K (lm_head) & Q4_K
// Grid: (ceil(n / 16), 1, 1) x (128, 1, 1) — halves x activation loads vs NR0=2!
// ===========================================================================

kernel void kernel_evon_mm_q5_k_l1_nr4_b1(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint NR0 = 4u;
    constexpr ushort kmask1 = 0x3f3fu;
    constexpr ushort kmask2 = 0x0f0fu;
    constexpr ushort kmask3 = 0xc0c0u;

    const uint row0 = (tgpig * 4u + sg) * NR0;
    if (row0 >= args.n) return;

    const uint nb = args.k >> 8u;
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

    float acc[NR0] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qh_lane_off = 16u + (ir << 3u);
    const uint qs_lane_off = 48u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);
    const bool full = (row0 + NR0 <= args.n);
    device const uchar *blk_r[NR0];
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const uint row = (full || row0 + r < args.n) ? (row0 + r) : row0;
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
            if (!full && row0 + r >= args.n) continue;
            device const uchar *blk = blk_r[r];
            blk_r[r] += 704u;
            const float2 dm = float2(*(device const half2 *)blk);
            device const ushort *sc = (device const ushort *)(blk + sc_lane_off);
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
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
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < args.n) {
            y[row0 + r] = s;
        }
    }
}

kernel void kernel_evon_mm_q4_k_nr4_b1(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint NR0 = 4u;
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;

    const uint row0 = (tgpig * 4u + sg) * NR0;
    if (row0 >= args.n) return;

    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;
    const uint ix = lane >> 3u, it = lane & 7u, iq = it >> 2u, ir = it & 3u;
    const uint y_off = (iq << 6u) + (ir << 3u);
    const uint qs_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_off = 4u + (iq << 1u);

    float acc[NR0] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool full = (row0 + NR0 <= args.n);
    device const uchar *blk_r[NR0];
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const uint row = (full || row0 + r < args.n) ? (row0 + r) : row0;
        blk_r[r] = w + ulong(row) * rb + ulong(ix) * 144ul;
    }

    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float *y4 = x + (ib << 8u) + y_off;
        const float4 la = *(device const float4 *)(y4 + 0u);
        const float4 lb = *(device const float4 *)(y4 + 4u);
        const float4 lc = *(device const float4 *)(y4 + 32u);
        const float4 ld = *(device const float4 *)(y4 + 36u);
        const float4 ha = *(device const float4 *)(y4 + 128u);
        const float4 hb = *(device const float4 *)(y4 + 132u);
        const float4 hc = *(device const float4 *)(y4 + 160u);
        const float4 hd = *(device const float4 *)(y4 + 164u);

        const float sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
        const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
        const float sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
        const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);

        const float4 ye0 = float4(la.x, la.z, lb.x, lb.z), yo0 = float4(la.y, la.w, lb.y, lb.w);
        const float4 ye1 = float4(lc.x, lc.z, ld.x, ld.z), yo1 = float4(lc.y, lc.w, ld.y, ld.w);
        const float4 he0 = float4(ha.x, ha.z, hb.x, hb.z), ho0 = float4(ha.y, ha.w, hb.y, hb.w);
        const float4 he1 = float4(hc.x, hc.z, hd.x, hd.z), ho1 = float4(hc.y, hc.w, hd.y, hd.w);

        #pragma unroll
        for (uint r = 0u; r < NR0; ++r) {
            if (!full && row0 + r >= args.n) continue;
            device const uchar *bl = blk_r[r];
            blk_r[r] += 576u;
            const float2 d0 = float2(*(device const half2 *)bl);
            device const ushort *sc = (device const ushort *)(bl + sc_off);
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
            const ushort sc_a = s0 & kmask1, sc_b = s2 & kmask1;
            const float2 dv0 = float2(float(sc_a & 0xFFu), float(sc_a >> 8u) * (1.0f / 16.0f));
            const float2 mv0 = float2(float(sc_b & 0xFFu), float(sc_b >> 8u));
            const ushort4 q1 = *(device const ushort4 *)(bl + qs_off);
            const float p0 = fma(dv0.x, fma(dot(yo0, float4(q1 & 0x0F00u)), 1.0f / 256.0f, dot(ye0, float4(q1 & 0x000Fu))),
                                 dv0.y * fma(dot(yo1, float4(q1 & 0xF000u)), 1.0f / 256.0f, dot(ye1, float4(q1 & 0x00F0u))));
            acc[r] = fma(d0.x, p0, fma(-d0.y, fma(sy0, mv0.x, sy1 * mv0.y), acc[r]));

            const ushort sc_c = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc_d = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
            const float2 dv1 = float2(float(sc_c & 0xFFu), float(sc_c >> 8u) * (1.0f / 16.0f));
            const float2 mv1 = float2(float(sc_d & 0xFFu), float(sc_d >> 8u));
            const ushort4 q2 = *(device const ushort4 *)(bl + qs_off + 64u);
            const float p1 = fma(dv1.x, fma(dot(ho0, float4(q2 & 0x0F00u)), 1.0f / 256.0f, dot(he0, float4(q2 & 0x000Fu))),
                                 dv1.y * fma(dot(ho1, float4(q2 & 0xF000u)), 1.0f / 256.0f, dot(he1, float4(q2 & 0x00F0u))));
            acc[r] = fma(d0.x, p1, fma(-d0.y, fma(sy2, mv1.x, sy3 * mv1.y), acc[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < args.n) {
            y[row0 + r] = s;
        }
    }
}


// ===========================================================================
// Stage 2C-4K Workstream A: Bit-Exact 2-Pass Parallel Multi-TG Argmax
// Eliminates single-TG bottleneck over 248,320 logits (0.294 ms -> ~0.025 ms!)
// ===========================================================================

struct EvbArgmaxPartArgs {
    uint n_tok;
    uint n_vocab;
    uint n_parts;
    uint _pad;
};

struct EvbArgmaxPair {
    float val;
    uint idx;
};

// Grid: (n_parts, n_tok, 1) x (256, 1, 1) | Exact smallest-index tie-break
kernel void kernel_evon_argmax_f32_part(
        constant EvbArgmaxPartArgs &args [[buffer(0)]],
        device const float *logits       [[buffer(1)]],
        device EvbArgmaxPair *part_out   [[buffer(2)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint p = tg_id.x;
    const uint b = tg_id.y;
    if (b >= args.n_tok || p >= args.n_parts) return;
    const uint n = args.n_vocab;
    const uint n_parts = args.n_parts;
    device const float *lb = logits + ulong(b) * ulong(n);
    const uint tid = sg * 32u + lane;

    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;

    if ((n & 3u) == 0u) {
        const uint n4 = n >> 2u;
        const uint chunk4 = (n4 + n_parts - 1u) / n_parts;
        const uint i4_0 = p * chunk4;
        const uint i4_1 = min(n4, i4_0 + chunk4);
        device const float4 *lb4 = (device const float4 *)lb;
        for (uint i4 = i4_0 + tid; i4 < i4_1; i4 += 256u) {
            const float4 v4 = lb4[i4];
            const uint base = i4 << 2u;
            if (v4.x > best_v || (v4.x == best_v && base < best_i)) { best_v = v4.x; best_i = base; }
            if (v4.y > best_v || (v4.y == best_v && (base + 1u) < best_i)) { best_v = v4.y; best_i = base + 1u; }
            if (v4.z > best_v || (v4.z == best_v && (base + 2u) < best_i)) { best_v = v4.z; best_i = base + 2u; }
            if (v4.w > best_v || (v4.w == best_v && (base + 3u) < best_i)) { best_v = v4.w; best_i = base + 3u; }
        }
    } else {
        const uint chunk = (n + n_parts - 1u) / n_parts;
        const uint i0 = p * chunk;
        const uint i1 = min(n, i0 + chunk);
        for (uint i = i0 + tid; i < i1; i += 256u) {
            const float v = lb[i];
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
    }

    const float sg_max = simd_max(best_v);
    const uint sg_idx = simd_min((best_v == sg_max) ? best_i : 0xFFFFFFFFu);

    threadgroup float tg_val[8];
    threadgroup uint tg_idx[8];
    if (lane == 0u) {
        tg_val[sg] = sg_max;
        tg_idx[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tv = (lane < 8u) ? tg_val[lane] : -INFINITY;
        const uint ti = (lane < 8u) ? tg_idx[lane] : 0xFFFFFFFFu;
        const float gm = simd_max(tv);
        const uint gi = simd_min((tv == gm) ? ti : 0xFFFFFFFFu);
        if (lane == 0u) {
            part_out[ulong(b) * ulong(n_parts) + p] = EvbArgmaxPair{ gm, gi };
        }
    }
}

// Grid: (1, n_tok, 1) x (64, 1, 1) | Supports n_parts <= 64
kernel void kernel_evon_argmax_f32_reduce(
        constant EvbArgmaxPartArgs &args [[buffer(0)]],
        device const EvbArgmaxPair *part [[buffer(1)]],
        device uint *argmax_out          [[buffer(2)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint tid = sg * 32u + lane;
    float tv = -INFINITY;
    uint ti = 0xFFFFFFFFu;
    if (tid < args.n_parts) {
        const EvbArgmaxPair pr = part[ulong(b) * ulong(args.n_parts) + tid];
        tv = pr.val;
        ti = pr.idx;
    }
    const float sg_max = simd_max(tv);
    const uint sg_idx = simd_min((tv == sg_max) ? ti : 0xFFFFFFFFu);
    threadgroup float tg_val[2];
    threadgroup uint tg_idx[2];
    if (lane == 0u) {
        tg_val[sg] = sg_max;
        tg_idx[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (lane < 2u) ? tg_val[lane] : -INFINITY;
        const uint idx = (lane < 2u) ? tg_idx[lane] : 0xFFFFFFFFu;
        const float gm = simd_max(v);
        const uint gi = simd_min((v == gm) ? idx : 0xFFFFFFFFu);
        if (lane == 0u) {
            argmax_out[b] = gi;
        }
    }
}

// ===========================================================================
// Stage 2C-4K Workstream B: Bit-Exact 1-TG-Per-Head Fused GDN Conv + SSM + EVDN
// Eliminates 30 b2(y_raw, y_sq_part) barriers + 30 evdn dispatches + 4x Q/K conv!
// Grid: (n_v, 1, 1) x (TPG, 1, 1) where TPG in {512, 1024}
// ===========================================================================

template <uint TPG>
kernel void kernel_evon_gdn_conv_ssm_evdn_t(
        constant EvbGdnConvSsmArgs &args [[buffer(0)]],
        device const float *qkvz         [[buffer(1)]],
        device const float *ba           [[buffer(2)]],
        device const float *conv_in      [[buffer(3)]],
        device float *conv_out           [[buffer(4)]],
        device const float *conv_w       [[buffer(5)]],
        device const float *ssm_dt       [[buffer(6)]],
        device const float *ssm_a        [[buffer(7)]],
        device const float *ssm_norm     [[buffer(8)]],
        device float *state              [[buffer(9)]],
        device float *gdn_out            [[buffer(10)]],
        device float *conv_snap          [[buffer(11)]],
        device float *ssm_snap           [[buffer(12)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint N_SG = TPG >> 5u;
    constexpr uint ROWS_PER_SG = 128u / N_SG;

    const uint h = tg_id;
    const uint n_k = args.n_k_heads;
    const uint n_v = args.n_v_heads;
    const uint D = args.head_dim; // 128
    if (h >= n_v || D != 128u) return;

    const uint key_dim = n_k * D;
    const uint val_dim = n_v * D;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint kh = h % n_k;
    const float scale = 1.0f / sqrt(128.0f);

    // tid < 256 handles Q (0..127) and K (128..255) ONCE per head (vs 4x before!)
    uint qk_ch = 0u;
    float4 qk_w = float4(0.0f);
    float qk_s0 = 0.0f, qk_s1 = 0.0f, qk_s2 = 0.0f;
    const bool write_qk = (tid < 256u && h < n_k);
    if (tid < 256u) {
        qk_ch = (tid < 128u) ? (kh * D + tid) : (key_dim + kh * D + (tid - 128u));
        qk_w = *(device const float4 *)(conv_w + ulong(qk_ch) * 4ul);
        qk_s0 = conv_in[qk_ch];
        qk_s1 = conv_in[conv_dim + qk_ch];
        qk_s2 = conv_in[2u * conv_dim + qk_ch];
    }

    // tid < 128 handles ALL 128 V channels for head h
    uint v_ch = 0u;
    float4 v_w = float4(0.0f);
    float v_s0 = 0.0f, v_s1 = 0.0f, v_s2 = 0.0f;
    if (tid < 128u) {
        v_ch = 2u * key_dim + h * D + tid;
        v_w = *(device const float4 *)(conv_w + ulong(v_ch) * 4ul);
        v_s0 = conv_in[v_ch];
        v_s1 = conv_in[conv_dim + v_ch];
        v_s2 = conv_in[2u * conv_dim + v_ch];
    }

    device float *s_head = state + ulong(h) * 16384ul;
    float4 ls[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const uint row = r * N_SG + sg;
        ls[r] = *((device float4 *)(s_head + row * 128u) + lane);
    }

    threadgroup float tg_q[128];
    threadgroup float tg_k[128];
    threadgroup float tg_v[128];
    threadgroup float tg_y[128];
    threadgroup float tg_red[8];
    threadgroup float tg_ysq[4];
    threadgroup float tg_scalar[4];

    for (uint b = 0u; b < args.n_tok; ++b) {
        device const float *qz_b = qkvz + ulong(b) * ulong(args.qkvz_stride);
        device const float *ba_b = ba + ulong(b) * ulong(2u * n_v);

        float qk_raw = 0.0f;
        if (tid < 256u) {
            const float qk_x3 = qz_b[qk_ch];
            qk_raw = evb_silu(dot(float4(qk_s0, qk_s1, qk_s2, qk_x3), qk_w));
            qk_s0 = qk_s1;
            qk_s1 = qk_s2;
            qk_s2 = qk_x3;
            if (b < args.n_snaps && write_qk) {
                device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
                csp[qk_ch] = qk_s0;
                csp[conv_dim + qk_ch] = qk_s1;
                csp[2u * conv_dim + qk_ch] = qk_s2;
            }
            const float qk_sq = simd_sum(qk_raw * qk_raw);
            if (lane == 0u) tg_red[sg] = qk_sq;
        }
        if (tid < 128u) {
            const float v_x3 = qz_b[v_ch];
            tg_v[tid] = evb_silu(dot(float4(v_s0, v_s1, v_s2, v_x3), v_w));
            v_s0 = v_s1;
            v_s1 = v_s2;
            v_s2 = v_x3;
            if (b < args.n_snaps) {
                device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
                csp[v_ch] = v_s0;
                csp[conv_dim + v_ch] = v_s1;
                csp[2u * conv_dim + v_ch] = v_s2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float tq = simd_sum(lane < 4u ? tg_red[lane] : 0.0f);
            const float tk = simd_sum(lane < 4u ? tg_red[4u + lane] : 0.0f);
            if (lane == 0u) {
                tg_scalar[0] = 1.0f / sqrt(tq + args.eps);
                tg_scalar[1] = 1.0f / sqrt(tk + args.eps);
                tg_scalar[2] = evb_sigmoid(ba_b[h]);
                const float xg = ba_b[n_v + h] + ssm_dt[h];
                const float sp = (xg > 20.0f) ? xg : log(1.0f + exp(xg));
                tg_scalar[3] = exp(sp * ssm_a[h]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            tg_q[tid] = qk_raw * tg_scalar[0];
        } else if (tid < 256u) {
            tg_k[tid - 128u] = qk_raw * tg_scalar[1];
        }
        const float beta = tg_scalar[2];
        const float g_exp = tg_scalar[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 k4 = *(threadgroup const float4 *)(tg_k + (lane << 2u));
        const float4 q4 = *(threadgroup const float4 *)(tg_q + (lane << 2u));
        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            const uint row = r * N_SG + sg;
            float4 cur = ls[r] * g_exp;
            const float s_k = simd_sum(dot(cur, k4));
            const float delta = (tg_v[row] - s_k) * beta;
            cur = fma(k4, delta, cur);
            ls[r] = cur;
            const float y = simd_sum(dot(cur, q4)) * scale;
            if (lane == 0u) tg_y[row] = y;
            if (b < args.n_snaps) {
                device float *sp = ssm_snap + ulong(b) * ulong(args.ssm_snap_stride)
                    + ulong(args.layer_ssm_off) + ulong(h) * 16384ul;
                *((device float4 *)(sp + row * 128u) + lane) = cur;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Bit-exact EVDN reduction matching kernel_evon_gdn_evdn_batch (4 chunks of 32!)
        if (sg < 4u) {
            const float yv = tg_y[sg * 32u + lane];
            const float ys = simd_sum(yv * yv);
            if (lane == 0u) tg_ysq[sg] = ys;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            const float tot = (tg_ysq[0] + tg_ysq[1]) + (tg_ysq[2] + tg_ysq[3]);
            const float inv = 1.0f / sqrt(tot / 128.0f + args.eps);
            const uint j = h * 128u + tid;
            const float z = qz_b[8192u + j];
            gdn_out[ulong(b) * 4096ul + j] = (tg_y[tid] * inv) * ssm_norm[tid] * evb_sigmoid(z);
        }
        if (b + 1u < args.n_tok) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (write_qk) {
        conv_out[qk_ch] = qk_s0;
        conv_out[conv_dim + qk_ch] = qk_s1;
        conv_out[2u * conv_dim + qk_ch] = qk_s2;
    }
    if (tid < 128u) {
        conv_out[v_ch] = v_s0;
        conv_out[conv_dim + v_ch] = v_s1;
        conv_out[2u * conv_dim + v_ch] = v_s2;
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const uint row = r * N_SG + sg;
        *((device float4 *)(s_head + row * 128u) + lane) = ls[r];
    }
}

template [[host_name("kernel_evon_gdn_conv_ssm_evdn_t512")]] kernel void kernel_evon_gdn_conv_ssm_evdn_t<512u>(constant EvbGdnConvSsmArgs&, device const float*, device const float*, device const float*, device float*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, device float*, uint, uint, uint, uint);
template [[host_name("kernel_evon_gdn_conv_ssm_evdn_t1024")]] kernel void kernel_evon_gdn_conv_ssm_evdn_t<1024u>(constant EvbGdnConvSsmArgs&, device const float*, device const float*, device const float*, device float*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, device float*, uint, uint, uint, uint);


// ===========================================================================
// Stage 2C-4L: Double-Buffered Coalesced-float4 2x2 MMA32 (B>=9) &
// High-Throughput hc_up_mix Q4_K MMA32 (B=4..8)
// Cuts K-tile threadgroup barriers in HALF (128 -> 65!) & replaces 8 scalar
// strided tg_x stores with 2 coalesced float4 vector stores + hw transpose!
// ===========================================================================

// 32x32 Q4_K double-buffered exact-FP32 2x2 MMA: Grid(ceil(n/32),1,1) x (128,1,1) | 18.0 KiB SRAM
kernel void kernel_evon_mm_q4_k_mma32_2x2_db_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[2u * 32u * 36u];
    threadgroup float tg_x[2u * 32u * 36u];

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    uint buf = 0u;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                threadgroup float *wb = tg_w + buf * (32u * 36u);
                threadgroup float *xb_tg = tg_x + buf * (32u * 36u);
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);

                threadgroup float4 *dx4 = (threadgroup float4 *)(xb_tg + xb * 36u + xk);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                    dx4[0] = xp4[0];
                    dx4[1] = xp4[1];
                } else {
                    dx4[0] = float4(0.0f);
                    dx4[1] = float4(0.0f);
                }

                threadgroup float4 *dw4 = (threadgroup float4 *)(wb + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dw4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dw4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dw4[0] = float4(0.0f);
                    dw4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
                    simdgroup_load(mw0, wb + (sg_r * 16u + 0u) * 36u + ks, 36u);
                    simdgroup_load(mw1, wb + (sg_r * 16u + 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, xb_tg + (sg_c * 16u + 0u) * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_load(mx1, xb_tg + (sg_c * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                    simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                    simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                    simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
                }
                buf ^= 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
    simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 32x32 Q5_K double-buffered exact-FP32 2x2 MMA: Grid(ceil(n/32),1,1) x (128,1,1) | 18.0 KiB SRAM
kernel void kernel_evon_mm_q5_k_mma32_2x2_db_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup float tg_w[2u * 32u * 36u];
    threadgroup float tg_x[2u * 32u * 36u];

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    uint buf = 0u;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar *qh = blk + 16u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 48u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            const uchar4 h0 = *(device const uchar4 *)(qh + wc);
            const uchar4 h1 = *(device const uchar4 *)(qh + wc + 4u);
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                threadgroup float *wb = tg_w + buf * (32u * 36u);
                threadgroup float *xb_tg = tg_x + buf * (32u * 36u);
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);

                threadgroup float4 *dx4 = (threadgroup float4 *)(xb_tg + xb * 36u + xk);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                    dx4[0] = xp4[0];
                    dx4[1] = xp4[1];
                } else {
                    dx4[0] = float4(0.0f);
                    dx4[1] = float4(0.0f);
                }

                threadgroup float4 *dw4 = (threadgroup float4 *)(wb + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    const uint mask = 1u << sub;
                    const uint4 w0 = uint4((q0 >> sh) & 15u) | select(uint4(0u), uint4(16u), (uint4(h0) & mask) != 0u);
                    const uint4 w1 = uint4((q1 >> sh) & 15u) | select(uint4(0u), uint4(16u), (uint4(h1) & mask) != 0u);
                    dw4[0] = fma(float4(w0), d, m);
                    dw4[1] = fma(float4(w1), d, m);
                } else {
                    dw4[0] = float4(0.0f);
                    dw4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
                    simdgroup_load(mw0, wb + (sg_r * 16u + 0u) * 36u + ks, 36u);
                    simdgroup_load(mw1, wb + (sg_r * 16u + 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, xb_tg + (sg_c * 16u + 0u) * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_load(mx1, xb_tg + (sg_c * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                    simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                    simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                    simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
                }
                buf ^= 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
    simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 32x32 Q4_K double-buffered exact-FP32 2x2 MMA HC up_mix: Grid(ceil(n_embd/32),1,1) x (128,1,1) | 22.0 KiB SRAM
kernel void kernel_evon_hc_up_mix_q4_k_mma32_2x2_db_b32(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;

    threadgroup float tg_w[2u * 32u * 36u];
    threadgroup float tg_x[2u * 32u * 36u];
    threadgroup float tg_out[32u * 32u];

    for (uint i = tid; i < 1024u; i += 128u) tg_out[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;
    const uint hc_dim = args.n_embd * 4u;

    uint buf = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const uchar *blk = w_up + ulong(s * args.n_embd + r_clamped) * 144ul;
        float ds[8], ms[8];
        if (valid_r) {
            const float2 dm = float2(*(device const half2 *)blk);
            device const uchar *sc = blk + 4u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                ds[j] = dm.x * float(sc[j] & 63u);
                ms[j] = -dm.y * float(sc[j + 4u] & 63u);
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                ds[j] = dm.x * float((sc[j + 4u] & 15u) | ((sc[j - 4u] >> 6u) << 4u));
                ms[j] = -dm.y * float((sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                threadgroup float *wb = tg_w + buf * (32u * 36u);
                threadgroup float *xb_tg = tg_x + buf * (32u * 36u);
                const uint sub = ch * 2u + nib;
                const uint k_base = sub << 5u;

                threadgroup float4 *dx4 = (threadgroup float4 *)(xb_tg + xb * 36u + xk);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(lo + ulong(xb) * 256ul + k_base + xk);
                    dx4[0] = xp4[0];
                    dx4[1] = xp4[1];
                } else {
                    dx4[0] = float4(0.0f);
                    dx4[1] = float4(0.0f);
                }

                threadgroup float4 *dw4 = (threadgroup float4 *)(wb + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dw4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dw4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dw4[0] = float4(0.0f);
                    dw4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
                    simdgroup_load(mw0, wb + (sg_r * 16u + 0u) * 36u + ks, 36u);
                    simdgroup_load(mw1, wb + (sg_r * 16u + 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, xb_tg + (sg_c * 16u + 0u) * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_load(mx1, xb_tg + (sg_c * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                    simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                    simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                    simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
                }
                buf ^= 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
        simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
        simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
        simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 1024u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
                const float xv = xn[ulong(bb) * ulong(hc_dim) + s * args.n_embd + row_base + rr];
                tg_out[i] += xv * evb_sigmoid(tg_w[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            mixed_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_out[i] * args.inv_hc;
        }
    }
}

// 32x8 Q4_K double-buffered exact-FP32 MMA HC up_mix (B=4..8): Grid(ceil(n_embd/32),1,1) x (128,1,1) | 12.25 KiB SRAM
kernel void kernel_evon_hc_up_mix_q4_k_mma32_b8(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;

    threadgroup float tg_w[2u * 32u * 36u];
    threadgroup float tg_x[2u * 8u * 36u];
    threadgroup float tg_out[32u * 8u];

    for (uint i = tid; i < 256u; i += 128u) tg_out[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = (xb < args.n_tok);
    const uint hc_dim = args.n_embd * 4u;

    uint buf = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const uchar *blk = w_up + ulong(s * args.n_embd + r_clamped) * 144ul;
        float ds[8], ms[8];
        if (valid_r) {
            const float2 dm = float2(*(device const half2 *)blk);
            device const uchar *sc = blk + 4u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                ds[j] = dm.x * float(sc[j] & 63u);
                ms[j] = -dm.y * float(sc[j + 4u] & 63u);
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                ds[j] = dm.x * float((sc[j + 4u] & 15u) | ((sc[j - 4u] >> 6u) << 4u));
                ms[j] = -dm.y * float((sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                threadgroup float *wb = tg_w + buf * (32u * 36u);
                threadgroup float *xb_tg = tg_x + buf * (8u * 36u);
                const uint sub = ch * 2u + nib;
                const uint k_base = sub << 5u;

                if (tid < 32u) {
                    threadgroup float4 *dx4 = (threadgroup float4 *)(xb_tg + xb * 36u + xk);
                    if (valid_b) {
                        device const float4 *xp4 = (device const float4 *)(lo + ulong(xb) * 256ul + k_base + xk);
                        dx4[0] = xp4[0];
                        dx4[1] = xp4[1];
                    } else {
                        dx4[0] = float4(0.0f);
                        dx4[1] = float4(0.0f);
                    }
                }
                threadgroup float4 *dw4 = (threadgroup float4 *)(wb + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dw4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dw4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dw4[0] = float4(0.0f);
                    dw4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx;
                    simdgroup_load(mw, wb + (sg * 8u) * 36u + ks, 36u);
                    simdgroup_load(mx, xb_tg + ks, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc, mw, mx, acc);
                }
                buf ^= 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc, tg_w + (sg * 8u) * 8u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 256u; i += 128u) {
            const uint rr = i >> 3u;
            const uint bb = i & 7u;
            if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
                const float xv = xn[ulong(bb) * ulong(hc_dim) + s * args.n_embd + row_base + rr];
                tg_out[i] += xv * evb_sigmoid(tg_w[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 256u; i += 128u) {
        const uint rr = i >> 3u;
        const uint bb = i & 7u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            mixed_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_out[i] * args.inv_hc;
        }
    }
}

// ===========================================================================
// Stage 2C-4M: Occupancy-Restored Non-Transposed MMA & Bit-Exact BF16 BT=16/32
// ===========================================================================

// 2D split-K=4 8x8 non-transposed MMA HC down (B=9..32):
// Grid (ceil(total_n / 8), ceil(n_tok / 8), 1) x (128, 1, 1) | 9.0 KiB SRAM | 0 TG barrier in K loop
kernel void kernel_evon_hc_down_q8_0_mma_2d_b32(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg.x * 8u;
    const uint b0 = tg.y * 8u;
    if (row_base >= total_n || b0 >= args.n_tok) return;
    const uint rem = min(8u, args.n_tok - b0);
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup float tg_w[4u * 8u * 32u];   // 4 KiB
    threadgroup float tg_x[4u * 32u * 8u];   // 4 KiB
    threadgroup float tg_out[4u * 8u * 8u];  // 1 KiB (total 9 KiB)

    const uint wr = lane >> 2u;              // 0..7 row
    const uint wc = (lane & 3u) << 3u;       // 0, 8, 16, 24 col
    const uint row = min(row_base + wr, total_n - 1u);
    const bool valid_r = (row_base + wr) < total_n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint x_k = lane >> 2u;             // 0..7
    const uint x_b = (lane & 3u) << 1u;      // 0, 2, 4, 6

    threadgroup float *my_w = tg_w + sg * 256u;
    threadgroup float *my_x = tg_x + sg * 256u;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = sg; ib < nb; ib += 4u) {
        threadgroup float4 *dst4 = (threadgroup float4 *)(my_w + wr * 32u + wc);
        if (valid_r) {
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = evb_half_load(blk);
            dst4[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
            dst4[1] = float4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * d;
        } else {
            dst4[0] = float4(0.0f);
            dst4[1] = float4(0.0f);
        }
        const uint k_base = ib << 5u;
        #pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
            const uint bb = x_b + t;
            if (bb < rem) {
                device const float *xp = xn + ulong(b0 + bb) * ulong(k) + k_base + x_k;
                my_x[(x_k +  0u) * 8u + bb] = xp[ 0u];
                my_x[(x_k +  8u) * 8u + bb] = xp[ 8u];
                my_x[(x_k + 16u) * 8u + bb] = xp[16u];
                my_x[(x_k + 24u) * 8u + bb] = xp[24u];
            } else {
                my_x[(x_k +  0u) * 8u + bb] = 0.0f;
                my_x[(x_k +  8u) * 8u + bb] = 0.0f;
                my_x[(x_k + 16u) * 8u + bb] = 0.0f;
                my_x[(x_k + 24u) * 8u + bb] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, my_w + ks, 32u);
            simdgroup_load(mx, my_x + ks * 8u, 8u);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, tg_out + sg * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint rr = tid >> 3u;
        const uint bb = tid & 7u;
        const uint out_r = row_base + rr;
        if (bb < rem && out_r < total_n) {
            const float tot = tg_out[tid] + tg_out[64u + tid] + tg_out[128u + tid] + tg_out[192u + tid];
            const float u = tot * args.inv_hc;
            if (out_r < args.n_lo) {
                lo_out[ulong(b0 + bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            } else {
                inj_out[ulong(b0 + bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
            }
        }
    }
}

// 2D split-K=2 8x16 non-transposed MMA HC down (B=9..32):
// Grid (ceil(total_n / 8), ceil(n_tok / 16), 1) x (128, 1, 1) | 7.0 KiB SRAM
kernel void kernel_evon_hc_down_q8_0_mma16_2d_b32(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg.x * 8u;
    const uint b0 = tg.y * 16u;
    if (row_base >= total_n || b0 >= args.n_tok) return;
    const uint rem = min(16u, args.n_tok - b0);
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup float tg_w[2u * 8u * 32u];    // 2 KiB
    threadgroup float tg_x[2u * 32u * 16u];   // 4 KiB
    threadgroup float tg_out[2u * 8u * 16u];  // 1 KiB (total 7 KiB)

    const uint sg_k = sg >> 1u;              // 0..1 (split K by 2)
    const uint sg_c = sg & 1u;               // 0..1 (8 tokens each)
    const uint ltid = sg_c * 32u + lane;     // 0..63 within split-K pair
    const uint wr = ltid >> 3u;              // 0..7 row
    const uint wc = (ltid & 7u) << 2u;       // 0, 4, ..., 28 col
    const uint row = min(row_base + wr, total_n - 1u);
    const bool valid_r = (row_base + wr) < total_n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint x_k = lane >> 2u;             // 0..7
    const uint x_b = (lane & 3u) << 1u;      // 0, 2, 4, 6
    const uint c_off = sg_c * 8u;

    threadgroup float *my_w = tg_w + sg_k * 256u;
    threadgroup float *my_x = tg_x + sg_k * 512u;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = sg_k; ib < nb; ib += 2u) {
        threadgroup float4 *dst4 = (threadgroup float4 *)(my_w + wr * 32u + wc);
        if (valid_r) {
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = evb_half_load(blk);
            dst4[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
        } else {
            dst4[0] = float4(0.0f);
        }
        const uint k_base = ib << 5u;
        #pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
            const uint bb = c_off + x_b + t;
            if (bb < rem) {
                device const float *xp = xn + ulong(b0 + bb) * ulong(k) + k_base + x_k;
                my_x[(x_k +  0u) * 16u + bb] = xp[ 0u];
                my_x[(x_k +  8u) * 16u + bb] = xp[ 8u];
                my_x[(x_k + 16u) * 16u + bb] = xp[16u];
                my_x[(x_k + 24u) * 16u + bb] = xp[24u];
            } else {
                my_x[(x_k +  0u) * 16u + bb] = 0.0f;
                my_x[(x_k +  8u) * 16u + bb] = 0.0f;
                my_x[(x_k + 16u) * 16u + bb] = 0.0f;
                my_x[(x_k + 24u) * 16u + bb] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, my_w + ks, 32u);
            simdgroup_load(mx, my_x + ks * 16u + c_off, 16u);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, tg_out + sg_k * 128u + c_off, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        const uint rr = tid >> 4u;
        const uint bb = tid & 15u;
        const uint out_r = row_base + rr;
        if (bb < rem && out_r < total_n) {
            const float tot = tg_out[tid] + tg_out[128u + tid];
            const float u = tot * args.inv_hc;
            if (out_r < args.n_lo) {
                lo_out[ulong(b0 + bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            } else {
                inj_out[ulong(b0 + bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
            }
        }
    }
}

// 32x8 Q4_K exact-FP32 non-transposed MMA (B=4..8):
// Grid (ceil(n / 32), 1, 1) x (128, 1, 1) | 6.0 KiB SRAM (64 TGs for gdn_out N=2048)
kernel void kernel_evon_mm_q4_k_mma32_b8(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[32u * 36u];   // 4.5 KiB
    threadgroup float tg_x[32u * 12u];   // 1.5 KiB (total 6.0 KiB)

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;           // 0..31
    const uint wc = (tid & 3u) << 3u;    // 0, 8, 16, 24
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 4u;           // 0..7
    const uint xk = (tid & 15u) << 1u;   // 0, 2, ..., 30
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                if (valid_b) {
                    const float2 xv = *(device const float2 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                    tg_x[(xk + 0u) * 12u + xb] = xv.x;
                    tg_x[(xk + 1u) * 12u + xb] = xv.y;
                } else {
                    tg_x[(xk + 0u) * 12u + xb] = 0.0f;
                    tg_x[(xk + 1u) * 12u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dst4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx;
                    simdgroup_load(mw, tg_w + (sg * 8u) * 36u + ks, 36u);
                    simdgroup_load(mx, tg_x + ks * 12u, 12u);
                    simdgroup_multiply_accumulate(acc, mw, mx, acc);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc, tg_w + (sg * 8u) * 8u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256u; i += 128u) {
        const uint rr = i >> 3u;
        const uint bb = i & 7u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 32x8 Q5_K exact-FP32 non-transposed MMA (B=4..8):
// Grid (ceil(n / 32), 1, 1) x (128, 1, 1) | 6.0 KiB SRAM (64 TGs for qsa_out N=2048)
kernel void kernel_evon_mm_q5_k_mma32_b8(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup float tg_w[32u * 36u];   // 4.5 KiB
    threadgroup float tg_x[32u * 12u];   // 1.5 KiB (total 6.0 KiB)

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 4u;
    const uint xk = (tid & 15u) << 1u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar *qh = blk + 16u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 48u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            const uchar4 h0 = *(device const uchar4 *)(qh + wc);
            const uchar4 h1 = *(device const uchar4 *)(qh + wc + 4u);
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                if (valid_b) {
                    const float2 xv = *(device const float2 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                    tg_x[(xk + 0u) * 12u + xb] = xv.x;
                    tg_x[(xk + 1u) * 12u + xb] = xv.y;
                } else {
                    tg_x[(xk + 0u) * 12u + xb] = 0.0f;
                    tg_x[(xk + 1u) * 12u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    const uint mask = 1u << sub;
                    const uint4 w0 = uint4((q0 >> sh) & 15u) | select(uint4(0u), uint4(16u), (uint4(h0) & mask) != 0u);
                    const uint4 w1 = uint4((q1 >> sh) & 15u) | select(uint4(0u), uint4(16u), (uint4(h1) & mask) != 0u);
                    dst4[0] = fma(float4(w0), d, m);
                    dst4[1] = fma(float4(w1), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx;
                    simdgroup_load(mw, tg_w + (sg * 8u) * 36u + ks, 36u);
                    simdgroup_load(mx, tg_x + ks * 12u, 12u);
                    simdgroup_multiply_accumulate(acc, mw, mx, acc);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc, tg_w + (sg * 8u) * 8u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256u; i += 128u) {
        const uint rr = i >> 3u;
        const uint bb = i & 7u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 100% bit-exact BF16 GEMM template (identical FP32 accumulation order to kernel_evon_mm_bf16_f32!)
template <uint BT>
kernel void kernel_evon_mm_bf16_f32_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint row = tg_id.x * 4u + sg;
    const uint b0 = tg_id.y * BT;
    if (row >= args.n || b0 >= args.n_tok) return;
    const uint rem = min(BT, args.n_tok - b0);
    const uint k = args.k;
    const uint k4 = k >> 2u;
    device const ushort4 *w_row = (device const ushort4 *)(w + ulong(row) * ulong(k) * 2ul);
    float acc[BT];
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) acc[b] = 0.0f;
    for (uint j = lane; j < k4; j += 32u) {
        const ushort4 wb = w_row[j];
        const float4 wf = float4(
            evb_bf16_to_f32(wb.x),
            evb_bf16_to_f32(wb.y),
            evb_bf16_to_f32(wb.z),
            evb_bf16_to_f32(wb.w));
        for (uint b = 0u; b < rem; ++b) {
            const float4 xv = *((device const float4 *)(x + ulong(b0 + b) * ulong(k)) + j);
            acc[b] = fma(dot(wf, xv), 1.0f, acc[b]);
        }
    }
    for (uint b = 0u; b < rem; ++b) {
        const float s = simd_sum(acc[b]);
        if (lane == 0u) y[ulong(b0 + b) * ulong(args.n) + row] = s;
    }
}

template [[host_name("kernel_evon_mm_bf16_f32_b16")]] kernel void kernel_evon_mm_bf16_f32_t<16u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_bf16_f32_b32")]] kernel void kernel_evon_mm_bf16_f32_t<32u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);

// Zero-spill 100% bit-exact BF16 GEMM (exact mm_bf16_f32 K-order, diff_bits=0!):
// 4 simdgroups x 4 rows x 4 tokens = 16 FP32 accumulators (hits M2 Max occupancy sweet spot;
// >16 acc regs triggers 1.9-2.3x register-spill cliff).
// Grid: (ceil(n / 16), ceil(n_tok / 4), 1) x (128, 1, 1)
kernel void kernel_evon_mm_bf16_f32_nr4_bt4(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg_id.x * 4u + sg) * 4u;
    const uint b0 = tg_id.y * 4u;
    if (row0 >= args.n || b0 >= args.n_tok) return;
    const uint rem = min(4u, args.n_tok - b0);
    const uint k4 = args.k >> 2u;
    float acc[4][4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) acc[r][b] = 0.0f;
    }
    for (uint j = lane; j < k4; j += 32u) {
        float4 xv[4];
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            xv[b] = (b < rem) ? *((device const float4 *)(x + ulong(b0 + b) * ulong(args.k)) + j) : float4(0.0f);
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint row = row0 + r;
            if (row < args.n) {
                const ushort4 wb = ((device const ushort4 *)(w + ulong(row) * ulong(args.k) * 2ul))[j];
                const float4 wf = float4(
                    evb_bf16_to_f32(wb.x),
                    evb_bf16_to_f32(wb.y),
                    evb_bf16_to_f32(wb.z),
                    evb_bf16_to_f32(wb.w));
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    if (b < rem) acc[r][b] = fma(dot(wf, xv[b]), 1.0f, acc[r][b]);
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = row0 + r;
        if (row < args.n) {
            for (uint b = 0u; b < rem; ++b) {
                const float s = simd_sum(acc[r][b]);
                if (lane == 0u) y[ulong(b0 + b) * ulong(args.n) + row] = s;
            }
        }
    }
}

// 1-simdgroup 2D split-K=1 8x8 non-transposed MMA HC down (exact mma_hw_b32 K-order!):
// Grid (ceil(total_n / 8), ceil(n_tok / 8), 1) x (32, 1, 1) | 2.0 KiB SRAM | 0 TG barriers!
kernel void kernel_evon_hc_down_q8_0_mma1sg_2d_b32(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg.x * 8u;
    const uint b0 = tg.y * 8u;
    if (row_base >= total_n || b0 >= args.n_tok) return;
    const uint rem = min(8u, args.n_tok - b0);
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup float tg_w[8u * 32u];   // 1.0 KiB
    threadgroup float tg_x[32u * 8u];   // 1.0 KiB (total 2.0 KiB)

    const uint wr = lane >> 2u;         // 0..7
    const uint wc = (lane & 3u) << 3u;  // 0, 8, 16, 24
    const uint row = min(row_base + wr, total_n - 1u);
    const bool valid_r = (row_base + wr) < total_n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint x_k = lane >> 2u;        // 0..7
    const uint x_b = (lane & 3u) << 1u; // 0, 2, 4, 6

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0u; ib < nb; ++ib) {
        threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 32u + wc);
        if (valid_r) {
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = evb_half_load(blk);
            dst4[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
            dst4[1] = float4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * d;
        } else {
            dst4[0] = float4(0.0f);
            dst4[1] = float4(0.0f);
        }
        const uint k_base = ib << 5u;
        #pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
            const uint bb = x_b + t;
            if (bb < rem) {
                device const float *xp = xn + ulong(b0 + bb) * ulong(k) + k_base + x_k;
                tg_x[(x_k +  0u) * 8u + bb] = xp[ 0u];
                tg_x[(x_k +  8u) * 8u + bb] = xp[ 8u];
                tg_x[(x_k + 16u) * 8u + bb] = xp[16u];
                tg_x[(x_k + 24u) * 8u + bb] = xp[24u];
            } else {
                tg_x[(x_k +  0u) * 8u + bb] = 0.0f;
                tg_x[(x_k +  8u) * 8u + bb] = 0.0f;
                tg_x[(x_k + 16u) * 8u + bb] = 0.0f;
                tg_x[(x_k + 24u) * 8u + bb] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, tg_w + ks, 32u);
            simdgroup_load(mx, tg_x + ks * 8u, 8u);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, tg_w, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64u; i += 32u) {
        const uint rr = i >> 3u;
        const uint bb = i & 7u;
        const uint out_r = row_base + rr;
        if (bb < rem && out_r < total_n) {
            const float u = tg_w[i] * args.inv_hc;
            if (out_r < args.n_lo) {
                lo_out[ulong(b0 + bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            } else {
                inj_out[ulong(b0 + bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
            }
        }
    }
}

// 2D 4-row/TG split-K=8 Q8_0 HC down (100% bit-exact to tile_b4 & hc_down_q8_0_b1!):
// Grid (ceil(total_n / 4), ceil(n_tok / 4), 1) x (256, 1, 1) | 16.5 KiB SRAM
kernel void kernel_evon_hc_down_q8_0_tile4_2d_b32(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint tid    [[thread_index_in_threadgroup]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg_id.x * 4u;
    const uint b0 = tg_id.y * 4u;
    if (row_base >= total_n || b0 >= args.n_tok) return;
    const uint rem = min(4u, args.n_tok - b0);
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong row_bytes = ulong(nb) * 34ul;
    const uint ix = lane >> 3u;
    const uint il = lane & 7u;
    const uint x_lane = il << 2u;

    threadgroup float tg_x[4u * 1024u];
    threadgroup float tg_red[8u * 4u * 4u];
    float acc[4][4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) acc[r][b] = 0.0f;
    }

    const uint ib_local = sg * 4u + ix;
    for (uint ib_base = 0u; ib_base < nb; ib_base += 32u) {
        const uint k_base = ib_base << 5u;
        const uint tid4 = tid << 2u;
        if (k_base + tid4 < k) {
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                *(threadgroup float4 *)(tg_x + b * 1024u + tid4) =
                    (b < rem)
                        ? *(device const float4 *)(xn + ulong(b0 + b) * ulong(k) + k_base + tid4)
                        : float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ib = ib_base + ib_local;
        if (ib < nb) {
            const uint x_off_tg = (ib_local << 5u) + x_lane;
            float4 xv[4];
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                xv[b] = *(threadgroup const float4 *)(tg_x + b * 1024u + x_off_tg);
            }
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint row = row_base + r;
                if (row < total_n) {
                    device const uchar *blk = w + ulong(row) * row_bytes + ulong(ib) * 34ul;
                    const float d = evb_half_load(blk);
                    const float4 qw = float4(char4(*(device const packed_char4 *)(blk + 2u + x_lane))) * d;
                    #pragma unroll
                    for (uint b = 0u; b < 4u; ++b) {
                        acc[r][b] = fma(dot(qw, xv[b]), 1.0f, acc[r][b]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            const float s = simd_sum(acc[r][b]);
            if (lane == 0u) tg_red[(r * 8u + sg) * 4u + b] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 4u) {
        const uint row = row_base + sg;
        if (row < total_n) {
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                if (b < rem) {
                    const float tot = simd_sum(lane < 8u ? tg_red[(sg * 8u + lane) * 4u + b] : 0.0f);
                    if (lane == 0u) {
                        const float u = tot * args.inv_hc;
                        if (row < args.n_lo) {
                            lo_out[ulong(b0 + b) * ulong(args.n_lo) + row] = evb_silu(u);
                        } else {
                            inj_out[ulong(b0 + b) * ulong(args.hc_mult) + (row - args.n_lo)] = 2.0f * evb_sigmoid(u);
                        }
                    }
                }
            }
        }
    }
}

// ===========================================================================
// Stage 2C-4N: B=32 Occupancy-Restored Non-Transposed MMA Kernels
// ===========================================================================

// 1A: 2-SG K=64 non-transposed 8x16 MMA HC down (exact ib=0..nb K-order as mma_hw_b32!):
// Grid (ceil(total_n / 8), ceil(n_tok / 16), 1) x (64, 1, 1) | 7.125 KiB SRAM | halves barriers!
kernel void kernel_evon_hc_down_q8_0_mma_2sg_k64_b32(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg.x * 8u;
    const uint b0 = tg.y * 16u;
    if (row_base >= total_n || b0 >= args.n_tok) return;
    const uint rem = min(16u, args.n_tok - b0);
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup float tg_w[8u * 68u];   // 2.125 KiB
    threadgroup float tg_x[64u * 20u];  // 5.0 KiB (total 7.125 KiB)

    const uint wr = tid >> 3u;          // 0..7
    const uint wc = (tid & 7u) << 2u;   // 0,4,..,28
    const bool valid_r = (row_base + wr) < total_n;
    const uint row = min(row_base + wr, total_n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;          // 0..15
    const uint xk = (tid & 3u) << 4u;   // 0,16,32,48
    const bool valid_b = xb < rem;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0u; ib < nb; ib += 2u) {
        threadgroup float4 *dw0 = (threadgroup float4 *)(tg_w + wr * 68u + wc);
        threadgroup float4 *dw1 = (threadgroup float4 *)(tg_w + wr * 68u + 32u + wc);
        if (valid_r) {
            device const uchar *blk0 = w_row + ulong(ib) * 34ul;
            dw0[0] = float4(char4(*(device const packed_char4 *)(blk0 + 2u + wc))) * evb_half_load(blk0);
            if (ib + 1u < nb) {
                device const uchar *blk1 = blk0 + 34ul;
                dw1[0] = float4(char4(*(device const packed_char4 *)(blk1 + 2u + wc))) * evb_half_load(blk1);
            } else {
                dw1[0] = float4(0.0f);
            }
        } else {
            dw0[0] = float4(0.0f);
            dw1[0] = float4(0.0f);
        }
        const uint k_base = ib << 5u;
        if (valid_b && (k_base + xk + 15u) < k) {
            device const float4 *xp4 = (device const float4 *)(xn + ulong(b0 + xb) * ulong(k) + k_base + xk);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const float4 xv = xp4[c];
                const uint base_k = xk + c * 4u;
                tg_x[(base_k + 0u) * 20u + xb] = xv.x;
                tg_x[(base_k + 1u) * 20u + xb] = xv.y;
                tg_x[(base_k + 2u) * 20u + xb] = xv.z;
                tg_x[(base_k + 3u) * 20u + xb] = xv.w;
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                const uint kk = k_base + xk + j;
                tg_x[(xk + j) * 20u + xb] = (valid_b && kk < k) ? xn[ulong(b0 + xb) * ulong(k) + kk] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, tg_w + ks, 68u);
            simdgroup_load(mx, tg_x + ks * 20u + sg * 8u, 20u);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, tg_w + sg * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 128u; i += 64u) {
        const uint s_idx = i >> 6u;
        const uint loc = i & 63u;
        const uint rr = loc >> 3u;
        const uint bb = s_idx * 8u + (loc & 7u);
        const uint out_r = row_base + rr;
        if (bb < rem && out_r < total_n) {
            const float u = tg_w[i] * args.inv_hc;
            if (out_r < args.n_lo) {
                lo_out[ulong(b0 + bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            } else {
                inj_out[ulong(b0 + bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
            }
        }
    }
}

// 1B: Contiguous split-K=4 8x32 non-transposed MMA HC down (132 TGs + tiny reduce!):
// part Grid (ceil(total_n / 8), 4, 1) x (128, 1, 1) | 5.75 KiB SRAM
kernel void kernel_evon_hc_down_q8_0_mma_sk4_part(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *part_out       [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg.x * 8u;
    if (row_base >= total_n) return;
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    const uint chunk = nb >> 2u;
    const uint ib_start = tg.y * chunk;
    const uint ib_end = (tg.y == 3u) ? nb : (ib_start + chunk);

    threadgroup float tg_w[8u * 36u];   // 1.125 KiB
    threadgroup float tg_x[32u * 36u];  // 4.5 KiB (total 5.625 KiB)

    const uint wr = tid >> 3u;
    const uint wc = (tid & 7u) << 2u;
    const bool valid_r = (row_base + wr) < total_n;
    const uint row = min(row_base + wr, total_n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = ib_start; ib < ib_end; ++ib) {
        if (tid < 64u) {
            threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
            if (valid_r) {
                device const uchar *blk = w_row + ulong(ib) * 34ul;
                dst4[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * evb_half_load(blk);
            } else {
                dst4[0] = float4(0.0f);
            }
        }
        const uint k_base = ib << 5u;
        if (valid_b) {
            device const float4 *xp4 = (device const float4 *)(xn + ulong(xb) * ulong(k) + k_base + xk);
            const float4 x0 = xp4[0], x1 = xp4[1];
            tg_x[(xk + 0u) * 36u + xb] = x0.x;
            tg_x[(xk + 1u) * 36u + xb] = x0.y;
            tg_x[(xk + 2u) * 36u + xb] = x0.z;
            tg_x[(xk + 3u) * 36u + xb] = x0.w;
            tg_x[(xk + 4u) * 36u + xb] = x1.x;
            tg_x[(xk + 5u) * 36u + xb] = x1.y;
            tg_x[(xk + 6u) * 36u + xb] = x1.z;
            tg_x[(xk + 7u) * 36u + xb] = x1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 36u + xb] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, tg_w + ks, 36u);
            simdgroup_load(mx, tg_x + ks * 36u + sg * 8u, 36u);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, tg_x + sg * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256u; i += 128u) {
        const uint s_idx = i >> 6u;
        const uint loc = i & 63u;
        const uint rr = loc >> 3u;
        const uint bb = s_idx * 8u + (loc & 7u);
        const uint out_r = row_base + rr;
        if (bb < args.n_tok && out_r < total_n) {
            part_out[(ulong(tg.y) * ulong(total_n) + ulong(out_r)) * 32ul + ulong(bb)] = tg_x[i];
        }
    }
}

// reduce Grid (ceil(total_n / 8), 1, 1) x (256, 1, 1)
kernel void kernel_evon_hc_down_q8_0_mma_sk4_reduce(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const float *part_in  [[buffer(1)]],
        device float *lo_out         [[buffer(2)]],
        device float *inj_out        [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg * 8u;
    const uint rr = tid >> 5u;
    const uint bb = tid & 31u;
    const uint out_r = row_base + rr;
    if (out_r >= total_n || bb >= args.n_tok) return;
    const ulong s = ulong(total_n) * 32ul;
    const ulong idx = ulong(out_r) * 32ul + ulong(bb);
    const float tot = ((part_in[idx] + part_in[s + idx]) + part_in[2ul * s + idx]) + part_in[3ul * s + idx];
    const float u = tot * args.inv_hc;
    if (out_r < args.n_lo) {
        lo_out[ulong(bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
    } else {
        inj_out[ulong(bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
    }
}

// 2A: 8-row/TG non-transposed MMA router+shexp_gu (96 TGs, 100% bit-exact K-order!):
// Grid (ceil(n_expert / 8) + ceil(n_ff_shexp / 8), 1, 1) x (128, 1, 1) | 6.75 KiB SRAM
kernel void kernel_evon_ffn_router_shexp_mma8_b32(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const float *w_router      [[buffer(1)]],
        device const float *w_shexp_gate  [[buffer(2)]],
        device const uchar *wg_shexp      [[buffer(3)]],
        device const uchar *wu_shexp      [[buffer(4)]],
        device const float *x_mixed       [[buffer(5)]],
        device float *router_logits       [[buffer(6)]],
        device float *shexp_gate_out      [[buffer(7)]],
        device float *shexp_mid_out       [[buffer(8)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint k = args.n_embd;
    const uint n_exp_tgs = (args.n_expert + 7u) >> 3u;

    threadgroup float tg_x[32u * 36u];  // 4.5 KiB
    threadgroup float tg_wg[8u * 36u];  // 1.125 KiB
    threadgroup float tg_wu[8u * 36u];  // 1.125 KiB (total 6.75 KiB)

    const uint xb = tid >> 2u;          // 0..31
    const uint xk = (tid & 3u) << 3u;   // 0,8,16,24
    const bool valid_b = xb < args.n_tok;

    const uint wr = tid >> 3u;          // 0..7 when tid < 64
    const uint wc = (tid & 7u) << 2u;   // 0,4,..,28

    if (tg < n_exp_tgs) {
        const uint row_base = tg * 8u;
        const bool valid_r = (row_base + wr) < args.n_expert;
        const uint r_clamped = min(row_base + wr, args.n_expert - 1u);
        device const float *w_row = w_router + ulong(r_clamped) * ulong(k);

        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        float gate_local = 0.0f;
        const bool do_gate = (tg == 0u);

        for (uint k_base = 0u; k_base < k; k_base += 32u) {
            if (valid_b) {
                device const float4 *xp4 = (device const float4 *)(x_mixed + ulong(xb) * ulong(k) + k_base + xk);
                const float4 x0 = xp4[0], x1 = xp4[1];
                tg_x[(xk + 0u) * 36u + xb] = x0.x;
                tg_x[(xk + 1u) * 36u + xb] = x0.y;
                tg_x[(xk + 2u) * 36u + xb] = x0.z;
                tg_x[(xk + 3u) * 36u + xb] = x0.w;
                tg_x[(xk + 4u) * 36u + xb] = x1.x;
                tg_x[(xk + 5u) * 36u + xb] = x1.y;
                tg_x[(xk + 6u) * 36u + xb] = x1.z;
                tg_x[(xk + 7u) * 36u + xb] = x1.w;
                if (do_gate) {
                    device const float4 *gp4 = (device const float4 *)(w_shexp_gate + k_base + xk);
                    gate_local = fma(dot(gp4[0], x0), 1.0f, fma(dot(gp4[1], x1), 1.0f, gate_local));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 36u + xb] = 0.0f;
            }
            if (tid < 64u) {
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_wg + wr * 36u + wc);
                dst4[0] = valid_r ? *(device const float4 *)(w_row + k_base + wc) : float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx;
                simdgroup_load(mw, tg_wg + ks, 36u);
                simdgroup_load(mx, tg_x + ks * 36u + sg * 8u, 36u);
                simdgroup_multiply_accumulate(acc, mw, mx, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (do_gate) {
            gate_local += simd_shuffle_xor(gate_local, 2u);
            gate_local += simd_shuffle_xor(gate_local, 1u);
            if ((tid & 3u) == 0u && valid_b) {
                shexp_gate_out[xb] = evb_sigmoid(gate_local);
            }
        }
        simdgroup_store(acc, tg_wg + sg * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 256u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_expert) {
                router_logits[ulong(bb) * ulong(args.n_expert) + row_base + rr] = tg_wg[i];
            }
        }
    } else {
        const uint row_base = (tg - n_exp_tgs) * 8u;
        if (row_base >= args.n_ff_shexp) return;
        const bool valid_r = (row_base + wr) < args.n_ff_shexp;
        const uint r_clamped = min(row_base + wr, args.n_ff_shexp - 1u);
        const uint nb = k >> 5u;
        const ulong rb = ulong(nb) * 34ul;
        device const uchar *wg_row = wg_shexp + ulong(r_clamped) * rb;
        device const uchar *wu_row = wu_shexp + ulong(r_clamped) * rb;

        const bool is_up = (sg >= 2u);
        const uint b_off = (sg & 1u) * 16u;
        threadgroup float *tg_src = is_up ? tg_wu : tg_wg;
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint ib = 0u; ib < nb; ++ib) {
            const uint k_base = ib << 5u;
            if (valid_b) {
                device const float4 *xp4 = (device const float4 *)(x_mixed + ulong(xb) * ulong(k) + k_base + xk);
                const float4 x0 = xp4[0], x1 = xp4[1];
                tg_x[(xk + 0u) * 36u + xb] = x0.x;
                tg_x[(xk + 1u) * 36u + xb] = x0.y;
                tg_x[(xk + 2u) * 36u + xb] = x0.z;
                tg_x[(xk + 3u) * 36u + xb] = x0.w;
                tg_x[(xk + 4u) * 36u + xb] = x1.x;
                tg_x[(xk + 5u) * 36u + xb] = x1.y;
                tg_x[(xk + 6u) * 36u + xb] = x1.z;
                tg_x[(xk + 7u) * 36u + xb] = x1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 36u + xb] = 0.0f;
            }
            if (tid < 64u) {
                threadgroup float4 *dg4 = (threadgroup float4 *)(tg_wg + wr * 36u + wc);
                threadgroup float4 *du4 = (threadgroup float4 *)(tg_wu + wr * 36u + wc);
                if (valid_r) {
                    device const uchar *bg = wg_row + ulong(ib) * 34ul;
                    device const uchar *bu = wu_row + ulong(ib) * 34ul;
                    dg4[0] = float4(char4(*(device const packed_char4 *)(bg + 2u + wc))) * evb_half_load(bg);
                    du4[0] = float4(char4(*(device const packed_char4 *)(bu + 2u + wc))) * evb_half_load(bu);
                } else {
                    dg4[0] = float4(0.0f);
                    du4[0] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx0, mx1;
                simdgroup_load(mw, tg_src + ks, 36u);
                simdgroup_load(mx0, tg_x + ks * 36u + b_off + 0u, 36u);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_load(mx1, tg_x + ks * 36u + b_off + 8u, 36u);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, tg_src + b_off + 0u, 32u);
        simdgroup_store(acc1, tg_src + b_off + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 256u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_ff_shexp) {
                shexp_mid_out[ulong(bb) * ulong(args.n_ff_shexp) + row_base + rr] =
                    evb_silu(tg_wg[i]) * tg_wu[i];
            }
        }
    }
}

// 2B: 2D 8x16 non-transposed MMA router+shexp_gu (192 TGs at B=32, 64 thr/TG, 4.75 KiB SRAM!):
// Grid (ceil(n_expert / 8) + ceil(n_ff_shexp / 8), ceil(n_tok / 16), 1) x (64, 1, 1)
kernel void kernel_evon_ffn_router_shexp_mma8_2d_b32(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const float *w_router      [[buffer(1)]],
        device const float *w_shexp_gate  [[buffer(2)]],
        device const uchar *wg_shexp      [[buffer(3)]],
        device const uchar *wu_shexp      [[buffer(4)]],
        device const float *x_mixed       [[buffer(5)]],
        device float *router_logits       [[buffer(6)]],
        device float *shexp_gate_out      [[buffer(7)]],
        device float *shexp_mid_out       [[buffer(8)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint k = args.n_embd;
    const uint b0 = tg.y * 16u;
    if (b0 >= args.n_tok) return;
    const uint rem = min(16u, args.n_tok - b0);
    const uint n_exp_tgs = (args.n_expert + 7u) >> 3u;

    threadgroup float tg_x[32u * 20u];  // 2.5 KiB
    threadgroup float tg_wg[8u * 36u];  // 1.125 KiB
    threadgroup float tg_wu[8u * 36u];  // 1.125 KiB (total 4.75 KiB)

    const uint xb = tid >> 2u;          // 0..15
    const uint xk = (tid & 3u) << 3u;   // 0,8,16,24
    const bool valid_b = xb < rem;

    const uint wr = tid >> 3u;          // 0..7
    const uint wc = (tid & 7u) << 2u;   // 0,4,..,28

    if (tg.x < n_exp_tgs) {
        const uint row_base = tg.x * 8u;
        const bool valid_r = (row_base + wr) < args.n_expert;
        const uint r_clamped = min(row_base + wr, args.n_expert - 1u);
        device const float *w_row = w_router + ulong(r_clamped) * ulong(k);

        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        float gate_local = 0.0f;
        const bool do_gate = (tg.x == 0u);

        for (uint k_base = 0u; k_base < k; k_base += 32u) {
            if (valid_b) {
                device const float4 *xp4 = (device const float4 *)(x_mixed + ulong(b0 + xb) * ulong(k) + k_base + xk);
                const float4 x0 = xp4[0], x1 = xp4[1];
                tg_x[(xk + 0u) * 20u + xb] = x0.x;
                tg_x[(xk + 1u) * 20u + xb] = x0.y;
                tg_x[(xk + 2u) * 20u + xb] = x0.z;
                tg_x[(xk + 3u) * 20u + xb] = x0.w;
                tg_x[(xk + 4u) * 20u + xb] = x1.x;
                tg_x[(xk + 5u) * 20u + xb] = x1.y;
                tg_x[(xk + 6u) * 20u + xb] = x1.z;
                tg_x[(xk + 7u) * 20u + xb] = x1.w;
                if (do_gate) {
                    device const float4 *gp4 = (device const float4 *)(w_shexp_gate + k_base + xk);
                    gate_local = fma(dot(gp4[0], x0), 1.0f, fma(dot(gp4[1], x1), 1.0f, gate_local));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 20u + xb] = 0.0f;
            }
            threadgroup float4 *dst4 = (threadgroup float4 *)(tg_wg + wr * 36u + wc);
            dst4[0] = valid_r ? *(device const float4 *)(w_row + k_base + wc) : float4(0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx;
                simdgroup_load(mw, tg_wg + ks, 36u);
                simdgroup_load(mx, tg_x + ks * 20u + sg * 8u, 20u);
                simdgroup_multiply_accumulate(acc, mw, mx, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (do_gate) {
            gate_local += simd_shuffle_xor(gate_local, 2u);
            gate_local += simd_shuffle_xor(gate_local, 1u);
            if ((tid & 3u) == 0u && valid_b) {
                shexp_gate_out[b0 + xb] = evb_sigmoid(gate_local);
            }
        }
        simdgroup_store(acc, tg_wg + sg * 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 128u; i += 64u) {
            const uint rr = i >> 4u;
            const uint bb = i & 15u;
            if (bb < rem && (row_base + rr) < args.n_expert) {
                router_logits[ulong(b0 + bb) * ulong(args.n_expert) + row_base + rr] = tg_wg[i];
            }
        }
    } else {
        const uint row_base = (tg.x - n_exp_tgs) * 8u;
        if (row_base >= args.n_ff_shexp) return;
        const bool valid_r = (row_base + wr) < args.n_ff_shexp;
        const uint r_clamped = min(row_base + wr, args.n_ff_shexp - 1u);
        const uint nb = k >> 5u;
        const ulong rb = ulong(nb) * 34ul;
        device const uchar *wg_row = wg_shexp + ulong(r_clamped) * rb;
        device const uchar *wu_row = wu_shexp + ulong(r_clamped) * rb;

        threadgroup float *tg_src = (sg == 1u) ? tg_wu : tg_wg;
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint ib = 0u; ib < nb; ++ib) {
            const uint k_base = ib << 5u;
            if (valid_b) {
                device const float4 *xp4 = (device const float4 *)(x_mixed + ulong(b0 + xb) * ulong(k) + k_base + xk);
                const float4 x0 = xp4[0], x1 = xp4[1];
                tg_x[(xk + 0u) * 20u + xb] = x0.x;
                tg_x[(xk + 1u) * 20u + xb] = x0.y;
                tg_x[(xk + 2u) * 20u + xb] = x0.z;
                tg_x[(xk + 3u) * 20u + xb] = x0.w;
                tg_x[(xk + 4u) * 20u + xb] = x1.x;
                tg_x[(xk + 5u) * 20u + xb] = x1.y;
                tg_x[(xk + 6u) * 20u + xb] = x1.z;
                tg_x[(xk + 7u) * 20u + xb] = x1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 20u + xb] = 0.0f;
            }
            threadgroup float4 *dg4 = (threadgroup float4 *)(tg_wg + wr * 36u + wc);
            threadgroup float4 *du4 = (threadgroup float4 *)(tg_wu + wr * 36u + wc);
            if (valid_r) {
                device const uchar *bg = wg_row + ulong(ib) * 34ul;
                device const uchar *bu = wu_row + ulong(ib) * 34ul;
                dg4[0] = float4(char4(*(device const packed_char4 *)(bg + 2u + wc))) * evb_half_load(bg);
                du4[0] = float4(char4(*(device const packed_char4 *)(bu + 2u + wc))) * evb_half_load(bu);
            } else {
                dg4[0] = float4(0.0f);
                du4[0] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx0, mx1;
                simdgroup_load(mw, tg_src + ks, 36u);
                simdgroup_load(mx0, tg_x + ks * 20u + 0u, 20u);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_load(mx1, tg_x + ks * 20u + 8u, 20u);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, tg_src + 0u, 16u);
        simdgroup_store(acc1, tg_src + 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 128u; i += 64u) {
            const uint rr = i >> 4u;
            const uint bb = i & 15u;
            if (bb < rem && (row_base + rr) < args.n_ff_shexp) {
                shexp_mid_out[ulong(b0 + bb) * ulong(args.n_ff_shexp) + row_base + rr] =
                    evb_silu(tg_wg[i]) * tg_wu[i];
            }
        }
    }
}

// 3A: 16x32 Q4_K non-transposed MMA (128 TGs for gdn_out N=2048, bit-exact to mma32_2x2!):
// Grid (ceil(n / 16), 1, 1) x (128, 1, 1) | 6.75 KiB SRAM
kernel void kernel_evon_mm_q4_k_mma16_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 16u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[16u * 36u];  // 2.25 KiB
    threadgroup float tg_x[32u * 36u];  // 4.5 KiB (total 6.75 KiB)

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = sg >> 1u;         // 0..1 (8 rows each)
    const uint sg_c = sg & 1u;          // 0..1 (16 tokens each)

    const uint wr = tid >> 3u;          // 0..15
    const uint wc = (tid & 7u) << 2u;   // 0,4,..,28
    const bool valid_r = (row_base + wr) < args.n;
    const uint row = min(row_base + wr, args.n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;          // 0..31
    const uint xk = (tid & 3u) << 3u;   // 0,8,16,24
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            const uchar4 q0 = *(device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(xk + 0u) * 36u + xb] = x0.x;
                    tg_x[(xk + 1u) * 36u + xb] = x0.y;
                    tg_x[(xk + 2u) * 36u + xb] = x0.z;
                    tg_x[(xk + 3u) * 36u + xb] = x0.w;
                    tg_x[(xk + 4u) * 36u + xb] = x1.x;
                    tg_x[(xk + 5u) * 36u + xb] = x1.y;
                    tg_x[(xk + 6u) * 36u + xb] = x1.z;
                    tg_x[(xk + 7u) * 36u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 36u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    dst4[0] = fma(float4((q0 >> (nib * 4u)) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx0, mx1;
                    simdgroup_load(mw, tg_w + (sg_r * 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, tg_x + ks * 36u + sg_c * 16u + 0u, 36u);
                    simdgroup_load(mx1, tg_x + ks * 36u + sg_c * 16u + 8u, 36u);
                    simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                    simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc0, tg_w + (sg_r * 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc1, tg_w + (sg_r * 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 3B: 16x32 Q5_K non-transposed MMA (128 TGs for qsa_out N=2048, bit-exact to mma32_2x2!):
// Grid (ceil(n / 16), 1, 1) x (128, 1, 1) | 6.75 KiB SRAM
kernel void kernel_evon_mm_q5_k_mma16_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 16u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup float tg_w[16u * 36u];
    threadgroup float tg_x[32u * 36u];

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;

    const uint wr = tid >> 3u;
    const uint wc = (tid & 7u) << 2u;
    const bool valid_r = (row_base + wr) < args.n;
    const uint row = min(row_base + wr, args.n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar *qh = blk + 16u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            const uchar4 q0 = *(device const uchar4 *)(blk + 48u + (ch << 5u) + wc);
            const uchar4 h0 = *(device const uchar4 *)(qh + wc);
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = (ib << 8u) + (sub << 5u);
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(xk + 0u) * 36u + xb] = x0.x;
                    tg_x[(xk + 1u) * 36u + xb] = x0.y;
                    tg_x[(xk + 2u) * 36u + xb] = x0.z;
                    tg_x[(xk + 3u) * 36u + xb] = x0.w;
                    tg_x[(xk + 4u) * 36u + xb] = x1.x;
                    tg_x[(xk + 5u) * 36u + xb] = x1.y;
                    tg_x[(xk + 6u) * 36u + xb] = x1.z;
                    tg_x[(xk + 7u) * 36u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 36u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint mask = 1u << sub;
                    const uint4 w0 = uint4((q0 >> (nib * 4u)) & 15u) | select(uint4(0u), uint4(16u), (uint4(h0) & mask) != 0u);
                    dst4[0] = fma(float4(w0), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx0, mx1;
                    simdgroup_load(mw, tg_w + (sg_r * 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, tg_x + ks * 36u + sg_c * 16u + 0u, 36u);
                    simdgroup_load(mx1, tg_x + ks * 36u + sg_c * 16u + 8u, 36u);
                    simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                    simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc0, tg_w + (sg_r * 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc1, tg_w + (sg_r * 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 3C: 16x32 Q4_K non-transposed MMA HC up_mix (128 TGs for N=2048, 8.75 KiB SRAM!):
// Grid (ceil(n_embd / 16), 1, 1) x (128, 1, 1)
kernel void kernel_evon_hc_up_mix_q4_k_mma16_b32(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 16u;
    if (row_base >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;

    threadgroup float tg_w[16u * 36u];   // 2.25 KiB
    threadgroup float tg_x[32u * 36u];   // 4.5 KiB
    threadgroup float tg_out[16u * 32u]; // 2.0 KiB (total 8.75 KiB)

    for (uint i = tid; i < 512u; i += 128u) tg_out[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;

    const uint wr = tid >> 3u;
    const uint wc = (tid & 7u) << 2u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;
    const uint hc_dim = args.n_embd * 4u;

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const uchar *blk = w_up + ulong(s * args.n_embd + r_clamped) * 144ul;
        float ds[8], ms[8];
        if (valid_r) {
            const float2 dm = float2(*(device const half2 *)blk);
            device const uchar *sc = blk + 4u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                ds[j] = dm.x * float(sc[j] & 63u);
                ms[j] = -dm.y * float(sc[j + 4u] & 63u);
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                ds[j] = dm.x * float((sc[j + 4u] & 15u) | ((sc[j - 4u] >> 6u) << 4u));
                ms[j] = -dm.y * float((sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            const uchar4 q0 = *(device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = sub << 5u;
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(lo + ulong(xb) * 256ul + k_base + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(xk + 0u) * 36u + xb] = x0.x;
                    tg_x[(xk + 1u) * 36u + xb] = x0.y;
                    tg_x[(xk + 2u) * 36u + xb] = x0.z;
                    tg_x[(xk + 3u) * 36u + xb] = x0.w;
                    tg_x[(xk + 4u) * 36u + xb] = x1.x;
                    tg_x[(xk + 5u) * 36u + xb] = x1.y;
                    tg_x[(xk + 6u) * 36u + xb] = x1.z;
                    tg_x[(xk + 7u) * 36u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(xk + j) * 36u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    dst4[0] = fma(float4((q0 >> (nib * 4u)) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx0, mx1;
                    simdgroup_load(mw, tg_w + (sg_r * 8u) * 36u + ks, 36u);
                    simdgroup_load(mx0, tg_x + ks * 36u + sg_c * 16u + 0u, 36u);
                    simdgroup_load(mx1, tg_x + ks * 36u + sg_c * 16u + 8u, 36u);
                    simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                    simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_store(acc0, tg_w + (sg_r * 8u) * 32u + sg_c * 16u + 0u, 32u);
        simdgroup_store(acc1, tg_w + (sg_r * 8u) * 32u + sg_c * 16u + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 512u; i += 128u) {
            const uint rr = i >> 5u;
            const uint bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
                const float xv = xn[ulong(bb) * ulong(hc_dim) + s * args.n_embd + row_base + rr];
                tg_out[i] += xv * evb_sigmoid(tg_w[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            mixed_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_out[i] * args.inv_hc;
        }
    }
}

// ===========================================================================
// Stage 2C-4O:
//  1) hc_down B>=9: 2sg_k128 (66 TG exact K-order), 1sg_k64 (132 TG exact
//     K-order, simdgroup_barrier only!), sk2_fused & sk4_fused (132 TG,
//     ZERO threadgroup_barrier inside K-loop, fused reduction!).
//  2) Q4_K / Q5_K K=64 non-transposed MMA (halves barriers 128->64 / 256->128).
//  3) 3-barrier double-buffered gdn_conv_ssm_evdn_v2 (TPG 256/512/1024).
// ===========================================================================

// 1A: 2-SG K=128 non-transposed 8x16 MMA HC down (66 TGs, 128 barriers, exact K-order!)
// Grid (ceil(total_n / 8), ceil(n_tok / 16), 1) x (64, 1, 1) | 14.125 KiB SRAM
kernel void kernel_evon_hc_down_q8_0_mma_2sg_k128_b32(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg.x * 8u;
    const uint b0 = tg.y * 16u;
    if (row_base >= total_n || b0 >= args.n_tok) return;
    const uint rem = min(16u, args.n_tok - b0);
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup float tg_w[8u * 132u];   // 4.125 KiB
    threadgroup float tg_x[128u * 20u];  // 10.0 KiB (total 14.125 KiB)

    const uint wr = tid >> 3u;           // 0..7
    const uint wc = (tid & 7u) << 2u;    // 0,4,..,28
    const bool valid_r = (row_base + wr) < total_n;
    const uint row = min(row_base + wr, total_n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;           // 0..15
    const uint xk = (tid & 3u) << 5u;    // 0,32,64,96
    const bool valid_b = xb < rem;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0u; ib < nb; ib += 4u) {
        #pragma unroll
        for (uint bi = 0u; bi < 4u; ++bi) {
            threadgroup float4 *dw = (threadgroup float4 *)(tg_w + wr * 132u + bi * 32u + wc);
            if (valid_r && (ib + bi) < nb) {
                device const uchar *blk = w_row + ulong(ib + bi) * 34ul;
                dw[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * evb_half_load(blk);
            } else {
                dw[0] = float4(0.0f);
            }
        }
        const uint k_base = ib << 5u;
        if (valid_b && (k_base + xk + 31u) < k) {
            device const float4 *xp4 = (device const float4 *)(xn + ulong(b0 + xb) * ulong(k) + k_base + xk);
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                const float4 xv = xp4[c];
                const uint base_k = xk + c * 4u;
                tg_x[(base_k + 0u) * 20u + xb] = xv.x;
                tg_x[(base_k + 1u) * 20u + xb] = xv.y;
                tg_x[(base_k + 2u) * 20u + xb] = xv.z;
                tg_x[(base_k + 3u) * 20u + xb] = xv.w;
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) {
                const uint kk = k_base + xk + j;
                tg_x[(xk + j) * 20u + xb] = (valid_b && kk < k) ? xn[ulong(b0 + xb) * ulong(k) + kk] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 128u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, tg_w + ks, 132u);
            simdgroup_load(mx, tg_x + ks * 20u + sg * 8u, 20u);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, tg_w + sg * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 128u; i += 64u) {
        const uint s_idx = i >> 6u;
        const uint loc = i & 63u;
        const uint rr = loc >> 3u;
        const uint bb = s_idx * 8u + (loc & 7u);
        const uint out_r = row_base + rr;
        if (bb < rem && out_r < total_n) {
            const float u = tg_w[i] * args.inv_hc;
            if (out_r < args.n_lo) {
                lo_out[ulong(b0 + bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            } else {
                inj_out[ulong(b0 + bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
            }
        }
    }
}

// 1B: 1-SG K=64 non-transposed 8x8 MMA HC down (132 TGs at B=32, ZERO threadgroup_barrier!)
// Grid (ceil(total_n / 8), ceil(n_tok / 8), 1) x (32, 1, 1) | 5.125 KiB SRAM | exact K-order!
kernel void kernel_evon_hc_down_q8_0_mma_1sg_k64_b32(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg.x * 8u;
    const uint b0 = tg.y * 8u;
    if (row_base >= total_n || b0 >= args.n_tok) return;
    const uint rem = min(8u, args.n_tok - b0);
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;

    threadgroup float tg_w[8u * 68u];   // 2.125 KiB
    threadgroup float tg_x[64u * 12u];  // 3.0 KiB (total 5.125 KiB)

    const uint wr = lane >> 2u;         // 0..7
    const uint wc = (lane & 3u) << 3u;  // 0,8,16,24
    const bool valid_r = (row_base + wr) < total_n;
    const uint row = min(row_base + wr, total_n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = lane >> 2u;         // 0..7
    const uint xk = (lane & 3u) << 4u;  // 0,16,32,48
    const bool valid_b = xb < rem;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0u; ib < nb; ib += 2u) {
        threadgroup float4 *dw0 = (threadgroup float4 *)(tg_w + wr * 68u + wc);
        threadgroup float4 *dw1 = (threadgroup float4 *)(tg_w + wr * 68u + 32u + wc);
        if (valid_r) {
            device const uchar *blk0 = w_row + ulong(ib) * 34ul;
            const float d0 = evb_half_load(blk0);
            dw0[0] = float4(char4(*(device const packed_char4 *)(blk0 + 2u + wc))) * d0;
            dw0[1] = float4(char4(*(device const packed_char4 *)(blk0 + 6u + wc))) * d0;
            if (ib + 1u < nb) {
                device const uchar *blk1 = blk0 + 34ul;
                const float d1 = evb_half_load(blk1);
                dw1[0] = float4(char4(*(device const packed_char4 *)(blk1 + 2u + wc))) * d1;
                dw1[1] = float4(char4(*(device const packed_char4 *)(blk1 + 6u + wc))) * d1;
            } else {
                dw1[0] = float4(0.0f);
                dw1[1] = float4(0.0f);
            }
        } else {
            dw0[0] = float4(0.0f); dw0[1] = float4(0.0f);
            dw1[0] = float4(0.0f); dw1[1] = float4(0.0f);
        }
        const uint k_base = ib << 5u;
        if (valid_b && (k_base + xk + 15u) < k) {
            device const float4 *xp4 = (device const float4 *)(xn + ulong(b0 + xb) * ulong(k) + k_base + xk);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const float4 xv = xp4[c];
                const uint bk = xk + c * 4u;
                tg_x[(bk + 0u) * 12u + xb] = xv.x;
                tg_x[(bk + 1u) * 12u + xb] = xv.y;
                tg_x[(bk + 2u) * 12u + xb] = xv.z;
                tg_x[(bk + 3u) * 12u + xb] = xv.w;
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                const uint kk = k_base + xk + j;
                tg_x[(xk + j) * 12u + xb] = (valid_b && kk < k) ? xn[ulong(b0 + xb) * ulong(k) + kk] : 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, tg_w + ks, 68u);
            simdgroup_load(mx, tg_x + ks * 12u, 12u);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, tg_w, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64u; i += 32u) {
        const uint rr = i >> 3u;
        const uint bb = i & 7u;
        const uint out_r = row_base + rr;
        if (bb < rem && out_r < total_n) {
            const float u = tg_w[i] * args.inv_hc;
            if (out_r < args.n_lo) {
                lo_out[ulong(b0 + bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            } else {
                inj_out[ulong(b0 + bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
            }
        }
    }
}

// 1C: Fused Split-K (N_SG in {2, 4}) 8x8 MMA HC down (132 TGs at B=32!)
// ZERO threadgroup_barrier inside K-loop (each SG has private SRAM + simdgroup_barrier!),
// single threadgroup_barrier at the very end to fuse reduction directly into lo_out/inj_out!
template <uint N_SG>
kernel void kernel_evon_hc_down_q8_0_mma_sk_fused_t(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg.x * 8u;
    const uint b0 = tg.y * 8u;
    if (row_base >= total_n || b0 >= args.n_tok) return;
    const uint rem = min(8u, args.n_tok - b0);
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    const uint chunk = nb / N_SG;
    const uint ib_start = sg * chunk;
    const uint ib_end = (sg + 1u == N_SG) ? nb : (ib_start + chunk);

    threadgroup float tg_w[N_SG][8u * 36u];   // 1.125 KiB / SG
    threadgroup float tg_x[N_SG][32u * 12u];  // 1.500 KiB / SG

    const uint wr = lane >> 2u;         // 0..7
    const uint wc = (lane & 3u) << 3u;  // 0,8,16,24
    const bool valid_r = (row_base + wr) < total_n;
    const uint row = min(row_base + wr, total_n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = lane >> 2u;         // 0..7
    const uint xk = (lane & 3u) << 3u;  // 0,8,16,24
    const bool valid_b = xb < rem;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup float *my_w = tg_w[sg];
    threadgroup float *my_x = tg_x[sg];

    for (uint ib = ib_start; ib < ib_end; ++ib) {
        threadgroup float4 *dw = (threadgroup float4 *)(my_w + wr * 36u + wc);
        if (valid_r) {
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = evb_half_load(blk);
            dw[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
            dw[1] = float4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * d;
        } else {
            dw[0] = float4(0.0f);
            dw[1] = float4(0.0f);
        }
        const uint k_base = ib << 5u;
        if (valid_b) {
            device const float4 *xp4 = (device const float4 *)(xn + ulong(b0 + xb) * ulong(k) + k_base + xk);
            const float4 x0 = xp4[0], x1 = xp4[1];
            my_x[(xk + 0u) * 12u + xb] = x0.x;
            my_x[(xk + 1u) * 12u + xb] = x0.y;
            my_x[(xk + 2u) * 12u + xb] = x0.z;
            my_x[(xk + 3u) * 12u + xb] = x0.w;
            my_x[(xk + 4u) * 12u + xb] = x1.x;
            my_x[(xk + 5u) * 12u + xb] = x1.y;
            my_x[(xk + 6u) * 12u + xb] = x1.z;
            my_x[(xk + 7u) * 12u + xb] = x1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) my_x[(xk + j) * 12u + xb] = 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, my_w + ks, 36u);
            simdgroup_load(mx, my_x + ks * 12u, 12u);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, my_x, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint rr = tid >> 3u;
        const uint bb = tid & 7u;
        const uint out_r = row_base + rr;
        if (bb < rem && out_r < total_n) {
            float tot;
            if (N_SG == 2u) {
                tot = tg_x[0][tid] + tg_x[1][tid];
            } else {
                tot = ((tg_x[0][tid] + tg_x[1][tid]) + tg_x[2][tid]) + tg_x[3][tid];
            }
            const float u = tot * args.inv_hc;
            if (out_r < args.n_lo) {
                lo_out[ulong(b0 + bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            } else {
                inj_out[ulong(b0 + bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
            }
        }
    }
}
template [[host_name("kernel_evon_hc_down_q8_0_mma_sk2_fused_b32")]] kernel void kernel_evon_hc_down_q8_0_mma_sk_fused_t<2u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint2, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_mma_sk4_fused_b32")]] kernel void kernel_evon_hc_down_q8_0_mma_sk_fused_t<4u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint2, uint, uint, uint);

// 2A: 32x32 Q4_K K=64 non-transposed 2x2 MMA (halves barriers 128->64, bit-exact K-order!)
// Grid (ceil(n / 32), 1, 1) x (128, 1, 1) | 17.5 KiB SRAM
kernel void kernel_evon_mm_q4_k_mma32_2x2_k64_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[32u * 68u]; // 8.5 KiB
    threadgroup float tg_x[64u * 36u]; // 9.0 KiB (total 17.5 KiB)

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;
    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            const uint k_ch = (ib << 8u) + (ch << 6u);
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint k_off = nib << 5u;
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_ch + k_off + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(k_off + xk + 0u) * 36u + xb] = x0.x;
                    tg_x[(k_off + xk + 1u) * 36u + xb] = x0.y;
                    tg_x[(k_off + xk + 2u) * 36u + xb] = x0.z;
                    tg_x[(k_off + xk + 3u) * 36u + xb] = x0.w;
                    tg_x[(k_off + xk + 4u) * 36u + xb] = x1.x;
                    tg_x[(k_off + xk + 5u) * 36u + xb] = x1.y;
                    tg_x[(k_off + xk + 6u) * 36u + xb] = x1.z;
                    tg_x[(k_off + xk + 7u) * 36u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(k_off + xk + j) * 36u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 68u + k_off + wc);
                if (valid_r) {
                    const uint sub = ch * 2u + nib;
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dst4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
                simdgroup_load(mw0, tg_w + (sg_r * 16u + 0u) * 68u + ks, 68u);
                simdgroup_load(mw1, tg_w + (sg_r * 16u + 8u) * 68u + ks, 68u);
                simdgroup_load(mx0, tg_x + ks * 36u + sg_c * 16u + 0u, 36u);
                simdgroup_load(mx1, tg_x + ks * 36u + sg_c * 16u + 8u, 36u);
                simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
    simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 2B: 32x32 Q5_K K=64 non-transposed 2x2 MMA (halves barriers 128->64, bit-exact K-order!)
kernel void kernel_evon_mm_q5_k_mma32_2x2_k64_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup float tg_w[32u * 68u];
    threadgroup float tg_x[64u * 36u];

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;
    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar *qh = blk + 16u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 48u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            const uchar4 h0 = *(device const uchar4 *)(qh + wc);
            const uchar4 h1 = *(device const uchar4 *)(qh + wc + 4u);
            const uint k_ch = (ib << 8u) + (ch << 6u);
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint k_off = nib << 5u;
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_ch + k_off + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(k_off + xk + 0u) * 36u + xb] = x0.x;
                    tg_x[(k_off + xk + 1u) * 36u + xb] = x0.y;
                    tg_x[(k_off + xk + 2u) * 36u + xb] = x0.z;
                    tg_x[(k_off + xk + 3u) * 36u + xb] = x0.w;
                    tg_x[(k_off + xk + 4u) * 36u + xb] = x1.x;
                    tg_x[(k_off + xk + 5u) * 36u + xb] = x1.y;
                    tg_x[(k_off + xk + 6u) * 36u + xb] = x1.z;
                    tg_x[(k_off + xk + 7u) * 36u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(k_off + xk + j) * 36u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 68u + k_off + wc);
                if (valid_r) {
                    const uint sub = ch * 2u + nib;
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    const uint mask = 1u << sub;
                    const uint4 w0 = uint4((q0 >> sh) & 15u) | select(uint4(0u), uint4(16u), (uint4(h0) & mask) != 0u);
                    const uint4 w1 = uint4((q1 >> sh) & 15u) | select(uint4(0u), uint4(16u), (uint4(h1) & mask) != 0u);
                    dst4[0] = fma(float4(w0), d, m);
                    dst4[1] = fma(float4(w1), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
                simdgroup_load(mw0, tg_w + (sg_r * 16u + 0u) * 68u + ks, 68u);
                simdgroup_load(mw1, tg_w + (sg_r * 16u + 8u) * 68u + ks, 68u);
                simdgroup_load(mx0, tg_x + ks * 36u + sg_c * 16u + 0u, 36u);
                simdgroup_load(mx1, tg_x + ks * 36u + sg_c * 16u + 8u, 36u);
                simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
    simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 2C: 16x32 Q4_K K=64 non-transposed MMA (128 TGs for gdn_out, halves barriers 256->128!)
// Grid (ceil(n / 16), 1, 1) x (128, 1, 1) | 13.25 KiB SRAM
kernel void kernel_evon_mm_q4_k_mma16_k64_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 16u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[16u * 68u]; // 4.25 KiB
    threadgroup float tg_x[64u * 36u]; // 9.0 KiB (total 13.25 KiB)

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;
    const uint wr = tid >> 3u;
    const uint wc = (tid & 7u) << 2u;
    const bool valid_r = (row_base + wr) < args.n;
    const uint row = min(row_base + wr, args.n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            const uchar4 q0 = *(device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uint k_ch = (ib << 8u) + (ch << 6u);
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint k_off = nib << 5u;
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_ch + k_off + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(k_off + xk + 0u) * 36u + xb] = x0.x;
                    tg_x[(k_off + xk + 1u) * 36u + xb] = x0.y;
                    tg_x[(k_off + xk + 2u) * 36u + xb] = x0.z;
                    tg_x[(k_off + xk + 3u) * 36u + xb] = x0.w;
                    tg_x[(k_off + xk + 4u) * 36u + xb] = x1.x;
                    tg_x[(k_off + xk + 5u) * 36u + xb] = x1.y;
                    tg_x[(k_off + xk + 6u) * 36u + xb] = x1.z;
                    tg_x[(k_off + xk + 7u) * 36u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(k_off + xk + j) * 36u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 68u + k_off + wc);
                if (valid_r) {
                    const uint sub = ch * 2u + nib;
                    const float d = ds[sub], m = ms[sub];
                    dst4[0] = fma(float4((q0 >> (nib * 4u)) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx0, mx1;
                simdgroup_load(mw, tg_w + (sg_r * 8u) * 68u + ks, 68u);
                simdgroup_load(mx0, tg_x + ks * 36u + sg_c * 16u + 0u, 36u);
                simdgroup_load(mx1, tg_x + ks * 36u + sg_c * 16u + 8u, 36u);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc0, tg_w + (sg_r * 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc1, tg_w + (sg_r * 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 2D: 16x32 Q5_K K=64 non-transposed MMA (128 TGs for qsa_out, halves barriers 256->128!)
kernel void kernel_evon_mm_q5_k_mma16_k64_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 16u;
    if (row_base >= args.n) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup float tg_w[16u * 68u];
    threadgroup float tg_x[64u * 36u];

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;
    const uint wr = tid >> 3u;
    const uint wc = (tid & 7u) << 2u;
    const bool valid_r = (row_base + wr) < args.n;
    const uint row = min(row_base + wr, args.n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 2u;
    const uint xk = (tid & 3u) << 3u;
    const bool valid_b = xb < args.n_tok;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        device const uchar *sc = blk + 4u;
        device const uchar *qh = blk + 16u;
        float ds[8], ms[8];
        if (valid_r) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                ds[s] = dm.x * float(sc[s] & 63u);
                ms[s] = -dm.y * float(sc[s + 4u] & 63u);
            }
            #pragma unroll
            for (uint s = 4u; s < 8u; ++s) {
                ds[s] = dm.x * float((sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u));
                ms[s] = -dm.y * float((sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            const uchar4 q0 = *(device const uchar4 *)(blk + 48u + (ch << 5u) + wc);
            const uchar4 h0 = *(device const uchar4 *)(qh + wc);
            const uint k_ch = (ib << 8u) + (ch << 6u);
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint k_off = nib << 5u;
                if (valid_b) {
                    device const float4 *xp4 = (device const float4 *)(x + ulong(xb) * ulong(args.k) + k_ch + k_off + xk);
                    const float4 x0 = xp4[0], x1 = xp4[1];
                    tg_x[(k_off + xk + 0u) * 36u + xb] = x0.x;
                    tg_x[(k_off + xk + 1u) * 36u + xb] = x0.y;
                    tg_x[(k_off + xk + 2u) * 36u + xb] = x0.z;
                    tg_x[(k_off + xk + 3u) * 36u + xb] = x0.w;
                    tg_x[(k_off + xk + 4u) * 36u + xb] = x1.x;
                    tg_x[(k_off + xk + 5u) * 36u + xb] = x1.y;
                    tg_x[(k_off + xk + 6u) * 36u + xb] = x1.z;
                    tg_x[(k_off + xk + 7u) * 36u + xb] = x1.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) tg_x[(k_off + xk + j) * 36u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 68u + k_off + wc);
                if (valid_r) {
                    const uint sub = ch * 2u + nib;
                    const float d = ds[sub], m = ms[sub];
                    const uint mask = 1u << sub;
                    const uint4 w0 = uint4((q0 >> (nib * 4u)) & 15u) | select(uint4(0u), uint4(16u), (uint4(h0) & mask) != 0u);
                    dst4[0] = fma(float4(w0), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx0, mx1;
                simdgroup_load(mw, tg_w + (sg_r * 8u) * 68u + ks, 68u);
                simdgroup_load(mx0, tg_x + ks * 36u + sg_c * 16u + 0u, 36u);
                simdgroup_load(mx1, tg_x + ks * 36u + sg_c * 16u + 8u, 36u);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc0, tg_w + (sg_r * 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc1, tg_w + (sg_r * 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 5u;
        const uint bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// 3: Double-buffered 3-barrier fused GDN conv+ssm+evdn (cuts 6->3 barriers/tok!)
// Grid: (n_v, 1, 1) x (TPG, 1, 1) where TPG in {256, 512, 1024} | ~4.2 KiB SRAM
template <uint TPG>
kernel void kernel_evon_gdn_conv_ssm_evdn_v2_t(
        constant EvbGdnConvSsmArgs &args [[buffer(0)]],
        device const float *qkvz         [[buffer(1)]],
        device const float *ba           [[buffer(2)]],
        device const float *conv_in      [[buffer(3)]],
        device float *conv_out           [[buffer(4)]],
        device const float *conv_w       [[buffer(5)]],
        device const float *ssm_dt       [[buffer(6)]],
        device const float *ssm_a        [[buffer(7)]],
        device const float *ssm_norm     [[buffer(8)]],
        device float *state              [[buffer(9)]],
        device float *gdn_out            [[buffer(10)]],
        device float *conv_snap          [[buffer(11)]],
        device float *ssm_snap           [[buffer(12)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint N_SG = TPG >> 5u;
    constexpr uint ROWS_PER_SG = 128u / N_SG;

    const uint h = tg_id;
    const uint n_k = args.n_k_heads;
    const uint n_v = args.n_v_heads;
    const uint D = args.head_dim; // 128
    if (h >= n_v || D != 128u) return;

    const uint key_dim = n_k * D;
    const uint val_dim = n_v * D;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint kh = h % n_k;
    const float scale = 1.0f / sqrt(128.0f);

    uint qk_ch = 0u;
    float4 qk_w = float4(0.0f);
    float qk_s0 = 0.0f, qk_s1 = 0.0f, qk_s2 = 0.0f;
    const bool write_qk = (tid < 256u && h < n_k);
    if (tid < 256u) {
        qk_ch = (tid < 128u) ? (kh * D + tid) : (key_dim + kh * D + (tid - 128u));
        qk_w = *(device const float4 *)(conv_w + ulong(qk_ch) * 4ul);
        qk_s0 = conv_in[qk_ch];
        qk_s1 = conv_in[conv_dim + qk_ch];
        qk_s2 = conv_in[2u * conv_dim + qk_ch];
    }

    uint v_ch = 0u;
    float4 v_w = float4(0.0f);
    float v_s0 = 0.0f, v_s1 = 0.0f, v_s2 = 0.0f;
    if (tid < 128u) {
        v_ch = 2u * key_dim + h * D + tid;
        v_w = *(device const float4 *)(conv_w + ulong(v_ch) * 4ul);
        v_s0 = conv_in[v_ch];
        v_s1 = conv_in[conv_dim + v_ch];
        v_s2 = conv_in[2u * conv_dim + v_ch];
    }

    device float *s_head = state + ulong(h) * 16384ul;
    float4 ls[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const uint row = r * N_SG + sg;
        ls[r] = *((device float4 *)(s_head + row * 128u) + lane);
    }

    threadgroup float tg_q[2][128];
    threadgroup float tg_k[2][128];
    threadgroup float tg_v[2][128];
    threadgroup float tg_y[2][128];
    threadgroup float tg_red[2][8];
    threadgroup float tg_ysq[2][4];
    threadgroup float tg_scalar[2][2];

    for (uint b = 0u; b < args.n_tok; ++b) {
        const uint buf = b & 1u;
        device const float *qz_b = qkvz + ulong(b) * ulong(args.qkvz_stride);
        device const float *ba_b = ba + ulong(b) * ulong(2u * n_v);

        if (tid < 256u) {
            const float qk_x3 = qz_b[qk_ch];
            const float qk_raw = evb_silu(dot(float4(qk_s0, qk_s1, qk_s2, qk_x3), qk_w));
            qk_s0 = qk_s1;
            qk_s1 = qk_s2;
            qk_s2 = qk_x3;
            if (tid < 128u) tg_q[buf][tid] = qk_raw;
            else            tg_k[buf][tid - 128u] = qk_raw;
            if (b < args.n_snaps && write_qk) {
                device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
                csp[qk_ch] = qk_s0;
                csp[conv_dim + qk_ch] = qk_s1;
                csp[2u * conv_dim + qk_ch] = qk_s2;
            }
            const float qk_sq = simd_sum(qk_raw * qk_raw);
            if (lane == 0u) tg_red[buf][sg] = qk_sq;
        }
        if (tid < 128u) {
            const float v_x3 = qz_b[v_ch];
            tg_v[buf][tid] = evb_silu(dot(float4(v_s0, v_s1, v_s2, v_x3), v_w));
            v_s0 = v_s1;
            v_s1 = v_s2;
            v_s2 = v_x3;
            if (b < args.n_snaps) {
                device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
                csp[v_ch] = v_s0;
                csp[conv_dim + v_ch] = v_s1;
                csp[2u * conv_dim + v_ch] = v_s2;
            }
        }
        if (tid == 0u) {
            tg_scalar[buf][0] = evb_sigmoid(ba_b[h]);
            const float xg = ba_b[n_v + h] + ssm_dt[h];
            const float sp = (xg > 20.0f) ? xg : log(1.0f + exp(xg));
            tg_scalar[buf][1] = exp(sp * ssm_a[h]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tq = (tg_red[buf][0] + tg_red[buf][1]) + (tg_red[buf][2] + tg_red[buf][3]);
        const float tk = (tg_red[buf][4] + tg_red[buf][5]) + (tg_red[buf][6] + tg_red[buf][7]);
        const float inv_q = 1.0f / sqrt(tq + args.eps);
        const float inv_k = 1.0f / sqrt(tk + args.eps);
        const float beta = tg_scalar[buf][0];
        const float g_exp = tg_scalar[buf][1];
        const float4 k4 = (*(threadgroup const float4 *)(tg_k[buf] + (lane << 2u))) * inv_k;
        const float4 q4 = (*(threadgroup const float4 *)(tg_q[buf] + (lane << 2u))) * inv_q;

        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            const uint row = r * N_SG + sg;
            float4 cur = ls[r] * g_exp;
            const float s_k = simd_sum(dot(cur, k4));
            const float delta = (tg_v[buf][row] - s_k) * beta;
            cur = fma(k4, delta, cur);
            ls[r] = cur;
            const float y = simd_sum(dot(cur, q4)) * scale;
            if (lane == 0u) tg_y[buf][row] = y;
            if (b < args.n_snaps) {
                device float *sp = ssm_snap + ulong(b) * ulong(args.ssm_snap_stride)
                    + ulong(args.layer_ssm_off) + ulong(h) * 16384ul;
                *((device float4 *)(sp + row * 128u) + lane) = cur;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 4u) {
            const float yv = tg_y[buf][sg * 32u + lane];
            const float ys = simd_sum(yv * yv);
            if (lane == 0u) tg_ysq[buf][sg] = ys;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            const float tot = (tg_ysq[buf][0] + tg_ysq[buf][1]) + (tg_ysq[buf][2] + tg_ysq[buf][3]);
            const float inv = 1.0f / sqrt(tot / 128.0f + args.eps);
            const uint j = h * 128u + tid;
            const float z = qz_b[8192u + j];
            gdn_out[ulong(b) * 4096ul + j] = (tg_y[buf][tid] * inv) * ssm_norm[tid] * evb_sigmoid(z);
        }
    }

    if (write_qk) {
        conv_out[qk_ch] = qk_s0;
        conv_out[conv_dim + qk_ch] = qk_s1;
        conv_out[2u * conv_dim + qk_ch] = qk_s2;
    }
    if (tid < 128u) {
        conv_out[v_ch] = v_s0;
        conv_out[conv_dim + v_ch] = v_s1;
        conv_out[2u * conv_dim + v_ch] = v_s2;
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const uint row = r * N_SG + sg;
        *((device float4 *)(s_head + row * 128u) + lane) = ls[r];
    }
}
template [[host_name("kernel_evon_gdn_conv_ssm_evdn_v2_t256")]] kernel void kernel_evon_gdn_conv_ssm_evdn_v2_t<256u>(constant EvbGdnConvSsmArgs&, device const float*, device const float*, device const float*, device float*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, device float*, uint, uint, uint, uint);
template [[host_name("kernel_evon_gdn_conv_ssm_evdn_v2_t512")]] kernel void kernel_evon_gdn_conv_ssm_evdn_v2_t<512u>(constant EvbGdnConvSsmArgs&, device const float*, device const float*, device const float*, device float*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, device float*, uint, uint, uint, uint);
template [[host_name("kernel_evon_gdn_conv_ssm_evdn_v2_t1024")]] kernel void kernel_evon_gdn_conv_ssm_evdn_v2_t<1024u>(constant EvbGdnConvSsmArgs&, device const float*, device const float*, device const float*, device float*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, device float*, uint, uint, uint, uint);

// ===========================================================================
// Stage 2C-4P: Low-register 3-barrier double-buffered GDN conv+ssm+evdn (v3)
// Reloads conv_w & recomputes qk_ch/v_ch inside the tid<256/128 branches to
// drop ~10 live registers so TPG=512 fits cleanly!
// ===========================================================================
template <uint TPG>
kernel void kernel_evon_gdn_conv_ssm_evdn_v3_t(
        constant EvbGdnConvSsmArgs &args [[buffer(0)]],
        device const float *qkvz         [[buffer(1)]],
        device const float *ba           [[buffer(2)]],
        device const float *conv_in      [[buffer(3)]],
        device float *conv_out           [[buffer(4)]],
        device const float *conv_w       [[buffer(5)]],
        device const float *ssm_dt       [[buffer(6)]],
        device const float *ssm_a        [[buffer(7)]],
        device const float *ssm_norm     [[buffer(8)]],
        device float *state              [[buffer(9)]],
        device float *gdn_out            [[buffer(10)]],
        device float *conv_snap          [[buffer(11)]],
        device float *ssm_snap           [[buffer(12)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint N_SG = TPG >> 5u;
    constexpr uint ROWS_PER_SG = 128u / N_SG;

    const uint h = tg_id;
    const uint n_k = args.n_k_heads;
    const uint n_v = args.n_v_heads;
    const uint D = args.head_dim;
    if (h >= n_v || D != 128u) return;

    const uint key_dim = n_k * D;
    const uint val_dim = n_v * D;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint kh = h % n_k;
    const float scale = 1.0f / sqrt(128.0f);

    float qk_s0 = 0.0f, qk_s1 = 0.0f, qk_s2 = 0.0f;
    if (tid < 256u) {
        const uint qk_ch = (tid < 128u) ? (kh * D + tid) : (key_dim + kh * D + (tid - 128u));
        qk_s0 = conv_in[qk_ch];
        qk_s1 = conv_in[conv_dim + qk_ch];
        qk_s2 = conv_in[2u * conv_dim + qk_ch];
    }

    float v_s0 = 0.0f, v_s1 = 0.0f, v_s2 = 0.0f;
    if (tid < 128u) {
        const uint v_ch = 2u * key_dim + h * D + tid;
        v_s0 = conv_in[v_ch];
        v_s1 = conv_in[conv_dim + v_ch];
        v_s2 = conv_in[2u * conv_dim + v_ch];
    }

    device float *s_head = state + ulong(h) * 16384ul;
    float4 ls[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const uint row = r * N_SG + sg;
        ls[r] = *((device float4 *)(s_head + row * 128u) + lane);
    }

    threadgroup float tg_q[2][128];
    threadgroup float tg_k[2][128];
    threadgroup float tg_v[2][128];
    threadgroup float tg_y[2][128];
    threadgroup float tg_red[2][8];
    threadgroup float tg_ysq[2][4];
    threadgroup float tg_scalar[2][2];

    for (uint b = 0u; b < args.n_tok; ++b) {
        const uint buf = b & 1u;
        device const float *qz_b = qkvz + ulong(b) * ulong(args.qkvz_stride);
        device const float *ba_b = ba + ulong(b) * ulong(2u * n_v);

        if (tid < 256u) {
            const uint qk_ch = (tid < 128u) ? (kh * D + tid) : (key_dim + kh * D + (tid - 128u));
            const float4 qk_w = *(device const float4 *)(conv_w + ulong(qk_ch) * 4ul);
            const float qk_x3 = qz_b[qk_ch];
            const float qk_raw = evb_silu(dot(float4(qk_s0, qk_s1, qk_s2, qk_x3), qk_w));
            qk_s0 = qk_s1;
            qk_s1 = qk_s2;
            qk_s2 = qk_x3;
            if (tid < 128u) tg_q[buf][tid] = qk_raw;
            else            tg_k[buf][tid - 128u] = qk_raw;
            if (b < args.n_snaps && h < n_k) {
                device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
                csp[qk_ch] = qk_s0;
                csp[conv_dim + qk_ch] = qk_s1;
                csp[2u * conv_dim + qk_ch] = qk_s2;
            }
            const float qk_sq = simd_sum(qk_raw * qk_raw);
            if (lane == 0u) tg_red[buf][sg] = qk_sq;
        }
        if (tid < 128u) {
            const uint v_ch = 2u * key_dim + h * D + tid;
            const float4 v_w = *(device const float4 *)(conv_w + ulong(v_ch) * 4ul);
            const float v_x3 = qz_b[v_ch];
            tg_v[buf][tid] = evb_silu(dot(float4(v_s0, v_s1, v_s2, v_x3), v_w));
            v_s0 = v_s1;
            v_s1 = v_s2;
            v_s2 = v_x3;
            if (b < args.n_snaps) {
                device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
                csp[v_ch] = v_s0;
                csp[conv_dim + v_ch] = v_s1;
                csp[2u * conv_dim + v_ch] = v_s2;
            }
        }
        if (tid == 0u) {
            tg_scalar[buf][0] = evb_sigmoid(ba_b[h]);
            const float xg = ba_b[n_v + h] + ssm_dt[h];
            const float sp = (xg > 20.0f) ? xg : log(1.0f + exp(xg));
            tg_scalar[buf][1] = exp(sp * ssm_a[h]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tq = simd_sum((lane < 4u) ? tg_red[buf][lane] : 0.0f);
        const float tk = simd_sum((lane < 4u) ? tg_red[buf][4u + lane] : 0.0f);
        const float inv_q = 1.0f / sqrt(tq + args.eps);
        const float inv_k = 1.0f / sqrt(tk + args.eps);
        const float beta = tg_scalar[buf][0];
        const float g_exp = tg_scalar[buf][1];
        const float4 k4 = (*(threadgroup const float4 *)(tg_k[buf] + (lane << 2u))) * inv_k;
        const float4 q4 = (*(threadgroup const float4 *)(tg_q[buf] + (lane << 2u))) * inv_q;

        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            const uint row = r * N_SG + sg;
            float4 cur = ls[r] * g_exp;
            const float s_k = simd_sum(dot(cur, k4));
            const float delta = (tg_v[buf][row] - s_k) * beta;
            cur = fma(k4, delta, cur);
            ls[r] = cur;
            const float y = simd_sum(dot(cur, q4)) * scale;
            if (lane == 0u) tg_y[buf][row] = y;
            if (b < args.n_snaps) {
                device float *sp = ssm_snap + ulong(b) * ulong(args.ssm_snap_stride)
                    + ulong(args.layer_ssm_off) + ulong(h) * 16384ul;
                *((device float4 *)(sp + row * 128u) + lane) = cur;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 4u) {
            const float yv = tg_y[buf][sg * 32u + lane];
            const float ys = simd_sum(yv * yv);
            if (lane == 0u) tg_ysq[buf][sg] = ys;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            const float tot = (tg_ysq[buf][0] + tg_ysq[buf][1]) + (tg_ysq[buf][2] + tg_ysq[buf][3]);
            const float inv = 1.0f / sqrt(tot / 128.0f + args.eps);
            const uint j = h * 128u + tid;
            const float z = qz_b[8192u + j];
            gdn_out[ulong(b) * 4096ul + j] = (tg_y[buf][tid] * inv) * ssm_norm[tid] * evb_sigmoid(z);
        }
    }

    if (tid < 256u && h < n_k) {
        const uint qk_ch = (tid < 128u) ? (kh * D + tid) : (key_dim + kh * D + (tid - 128u));
        conv_out[qk_ch] = qk_s0;
        conv_out[conv_dim + qk_ch] = qk_s1;
        conv_out[2u * conv_dim + qk_ch] = qk_s2;
    }
    if (tid < 128u) {
        const uint v_ch = 2u * key_dim + h * D + tid;
        conv_out[v_ch] = v_s0;
        conv_out[conv_dim + v_ch] = v_s1;
        conv_out[2u * conv_dim + v_ch] = v_s2;
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const uint row = r * N_SG + sg;
        *((device float4 *)(s_head + row * 128u) + lane) = ls[r];
    }
}
template [[host_name("kernel_evon_gdn_conv_ssm_evdn_v3_t512")]] kernel void kernel_evon_gdn_conv_ssm_evdn_v3_t<512u>(constant EvbGdnConvSsmArgs&, device const float*, device const float*, device const float*, device float*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, device float*, uint, uint, uint, uint);
template [[host_name("kernel_evon_gdn_conv_ssm_evdn_v3_t1024")]] kernel void kernel_evon_gdn_conv_ssm_evdn_v3_t<1024u>(constant EvbGdnConvSsmArgs&, device const float*, device const float*, device const float*, device float*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, device float*, uint, uint, uint, uint);

// ===========================================================================
// Stage 2C-4V: High-occupancy exact-K-order hc_up_mix Q4_K MMA for B=4..8
//   - mma16_b8: 128 TGs x 64 threads (2 SGs, 16x8 tile, 4.25 KiB SRAM)
//   - mma8_b8:  256 TGs x 32 threads (1 SG, 8x8 tile, ZERO tg_bar, 2.875 KiB)
// ===========================================================================
kernel void kernel_evon_hc_up_mix_q4_k_mma16_b8(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 16u;
    if (row_base >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;

    threadgroup float tg_w[16u * 36u];   // 2.25 KiB
    threadgroup float tg_x[32u * 12u];   // 1.50 KiB
    threadgroup float tg_out[16u * 8u];  // 0.50 KiB (total 4.25 KiB)

    tg_out[tid] = 0.0f;
    tg_out[tid + 64u] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint wr = tid >> 2u;         // 0..15
    const uint wc = (tid & 3u) << 3u;  // 0,8,16,24
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);

    const uint xb = tid >> 3u;         // 0..7
    const uint xk = (tid & 7u) << 2u;  // 0,4,..,28
    const bool valid_b = xb < args.n_tok;
    const uint hc_dim = args.n_embd * 4u;

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const uchar *blk = w_up + ulong(s * args.n_embd + r_clamped) * 144ul;
        float ds[8], ms[8];
        if (valid_r) {
            const float2 dm = float2(*(device const half2 *)blk);
            device const uchar *sc = blk + 4u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                ds[j] = dm.x * float(sc[j] & 63u);
                ms[j] = -dm.y * float(sc[j + 4u] & 63u);
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                ds[j] = dm.x * float((sc[j + 4u] & 15u) | ((sc[j - 4u] >> 6u) << 4u));
                ms[j] = -dm.y * float((sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u));
            }
        }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            device const uchar4 *qp = (device const uchar4 *)(blk + 16u + (ch << 5u) + wc);
            const uchar4 q0 = qp[0], q1 = qp[1];
            #pragma unroll
            for (uint nib = 0u; nib < 2u; ++nib) {
                const uint sub = ch * 2u + nib;
                const uint k_base = sub << 5u;
                if (valid_b) {
                    const float4 x0 = *(device const float4 *)(lo + ulong(xb) * 256ul + k_base + xk);
                    tg_x[(xk + 0u) * 12u + xb] = x0.x;
                    tg_x[(xk + 1u) * 12u + xb] = x0.y;
                    tg_x[(xk + 2u) * 12u + xb] = x0.z;
                    tg_x[(xk + 3u) * 12u + xb] = x0.w;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) tg_x[(xk + j) * 12u + xb] = 0.0f;
                }
                threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 36u + wc);
                if (valid_r) {
                    const float d = ds[sub], m = ms[sub];
                    const uint sh = nib * 4u;
                    dst4[0] = fma(float4((q0 >> sh) & 15u), d, m);
                    dst4[1] = fma(float4((q1 >> sh) & 15u), d, m);
                } else {
                    dst4[0] = float4(0.0f);
                    dst4[1] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<float, 8, 8> mw, mx;
                    simdgroup_load(mw, tg_w + (sg * 8u) * 36u + ks, 36u);
                    simdgroup_load(mx, tg_x + ks * 12u, 12u);
                    simdgroup_multiply_accumulate(acc, mw, mx, acc);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_store(acc, tg_w + (sg * 8u) * 8u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 128u; i += 64u) {
            const uint rr = i >> 3u;
            const uint bb = i & 7u;
            if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
                const float xv = xn[ulong(bb) * ulong(hc_dim) + s * args.n_embd + row_base + rr];
                tg_out[i] += xv * evb_sigmoid(tg_w[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 128u; i += 64u) {
        const uint rr = i >> 3u;
        const uint bb = i & 7u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            mixed_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_out[i] * args.inv_hc;
        }
    }
}

// ===========================================================================
// Stage 2C-5A: Exact-IEEE-FP32 Hoisted B=2..8 Kernels
//   1. Q4_K mm_q4_k_nr2h_b2..b8 (pre-unpack & pre-scale weights once across BT)
//   2. Q5_K mm_q5_k_nr2h_b2..b4 (beats mma32_b8 by 1.30x at B=4!)
//   3. Q8_0 hc_down_q8_0_nr2_b2..b8 (NR0=2 halves xn thrash, up to 2.11x at B=5!)
//   4. Q4_K hc_up_mix_q4_k_h_b2..b8 (hoisted weights, beats mma16_b8 even at B=8!)
// ===========================================================================
template <uint BT>
kernel void kernel_evon_mm_q4_k_nr2h_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg_id [[threadgroup_position_in_grid]],
        uint sg     [[simdgroup_index_in_threadgroup]],
        uint lane   [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg_id.x * 4u + sg) * 2u;
    if (row0 >= args.n) return;
    const bool has_r1 = (row0 + 1u) < args.n;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;
    const uint ix = lane >> 3u, it = lane & 7u, iq = it >> 2u, ir = it & 3u;
    const uint y_off = (iq << 6u) + (ir << 3u);
    const uint qs_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_off = 4u + (iq << 1u);

    float acc0[BT], acc1[BT];
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    device const uchar *bl0 = w + ulong(row0) * rb + ulong(ix) * 144ul;
    device const uchar *bl1 = w + ulong(has_r1 ? (row0 + 1u) : row0) * rb + ulong(ix) * 144ul;
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;

    for (uint ib = ix; ib < nb; ib += 4u) {
        const uint xo = (ib << 8u) + y_off;
        const float2 d0 = float2(*(device const half2 *)bl0);
        const float2 d1 = float2(*(device const half2 *)bl1);
        device const ushort *sc0 = (device const ushort *)(bl0 + sc_off);
        device const ushort *sc1 = (device const ushort *)(bl1 + sc_off);
        const ushort s0_0 = sc0[0], s0_2 = sc0[2], s0_4 = sc0[4];
        const ushort s1_0 = sc1[0], s1_2 = sc1[2], s1_4 = sc1[4];

        {
            const ushort sc0_a = s0_0 & kmask1, sc0_b = s0_2 & kmask1;
            const ushort sc1_a = s1_0 & kmask1, sc1_b = s1_2 & kmask1;
            const float2 dv0 = float2(float(sc0_a & 0xFFu), float(sc0_a >> 8u) * (1.0f / 16.0f));
            const float2 mv0 = float2(float(sc0_b & 0xFFu), float(sc0_b >> 8u));
            const float2 dv1 = float2(float(sc1_a & 0xFFu), float(sc1_a >> 8u) * (1.0f / 16.0f));
            const float2 mv1 = float2(float(sc1_b & 0xFFu), float(sc1_b >> 8u));
            const ushort4 q10 = *(device const ushort4 *)(bl0 + qs_off);
            const ushort4 q11 = *(device const ushort4 *)(bl1 + qs_off);
            const float4 q0e0 = float4(q10 & 0x000Fu), q0o0 = float4(q10 & 0x0F00u);
            const float4 q0e1 = float4(q10 & 0x00F0u), q0o1 = float4(q10 & 0xF000u);
            const float4 q1e0 = float4(q11 & 0x000Fu), q1o0 = float4(q11 & 0x0F00u);
            const float4 q1e1 = float4(q11 & 0x00F0u), q1o1 = float4(q11 & 0xF000u);
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    device const float *y4 = x + ulong(b) * ulong(args.k) + xo;
                    const float4 la = *(device const float4 *)(y4 + 0u), lb = *(device const float4 *)(y4 + 4u);
                    const float4 lc = *(device const float4 *)(y4 + 32u), ld = *(device const float4 *)(y4 + 36u);
                    const float sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
                    const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
                    const float4 ye0 = float4(la.x, la.z, lb.x, lb.z), yo0 = float4(la.y, la.w, lb.y, lb.w);
                    const float4 ye1 = float4(lc.x, lc.z, ld.x, ld.z), yo1 = float4(lc.y, lc.w, ld.y, ld.w);
                    const float p0 = fma(dv0.x, fma(dot(yo0, q0o0), 1.0f / 256.0f, dot(ye0, q0e0)),
                                         dv0.y * fma(dot(yo1, q0o1), 1.0f / 256.0f, dot(ye1, q0e1)));
                    acc0[b] = fma(d0.x, p0, fma(-d0.y, fma(sy0, mv0.x, sy1 * mv0.y), acc0[b]));
                    if (has_r1) {
                        const float p1 = fma(dv1.x, fma(dot(yo0, q1o0), 1.0f / 256.0f, dot(ye0, q1e0)),
                                             dv1.y * fma(dot(yo1, q1o1), 1.0f / 256.0f, dot(ye1, q1e1)));
                        acc1[b] = fma(d1.x, p1, fma(-d1.y, fma(sy0, mv1.x, sy1 * mv1.y), acc1[b]));
                    }
                }
            }
        }
        {
            const ushort sc0_c = ((s0_4 >> 0u) & kmask2) | ((s0_0 & kmask3) >> 2u);
            const ushort sc0_d = ((s0_4 >> 4u) & kmask2) | ((s0_2 & kmask3) >> 2u);
            const ushort sc1_c = ((s1_4 >> 0u) & kmask2) | ((s1_0 & kmask3) >> 2u);
            const ushort sc1_d = ((s1_4 >> 4u) & kmask2) | ((s1_2 & kmask3) >> 2u);
            const float2 dv0 = float2(float(sc0_c & 0xFFu), float(sc0_c >> 8u) * (1.0f / 16.0f));
            const float2 mv0 = float2(float(sc0_d & 0xFFu), float(sc0_d >> 8u));
            const float2 dv1 = float2(float(sc1_c & 0xFFu), float(sc1_c >> 8u) * (1.0f / 16.0f));
            const float2 mv1 = float2(float(sc1_d & 0xFFu), float(sc1_d >> 8u));
            const ushort4 q20 = *(device const ushort4 *)(bl0 + qs_off + 64u);
            const ushort4 q21 = *(device const ushort4 *)(bl1 + qs_off + 64u);
            const float4 q0e0 = float4(q20 & 0x000Fu), q0o0 = float4(q20 & 0x0F00u);
            const float4 q0e1 = float4(q20 & 0x00F0u), q0o1 = float4(q20 & 0xF000u);
            const float4 q1e0 = float4(q21 & 0x000Fu), q1o0 = float4(q21 & 0x0F00u);
            const float4 q1e1 = float4(q21 & 0x00F0u), q1o1 = float4(q21 & 0xF000u);
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    device const float *y4 = x + ulong(b) * ulong(args.k) + xo;
                    const float4 ha = *(device const float4 *)(y4 + 128u), hb = *(device const float4 *)(y4 + 132u);
                    const float4 hc = *(device const float4 *)(y4 + 160u), hd = *(device const float4 *)(y4 + 164u);
                    const float sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
                    const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);
                    const float4 he0 = float4(ha.x, ha.z, hb.x, hb.z), ho0 = float4(ha.y, ha.w, hb.y, hb.w);
                    const float4 he1 = float4(hc.x, hc.z, hd.x, hd.z), ho1 = float4(hc.y, hc.w, hd.y, hd.w);
                    const float p0 = fma(dv0.x, fma(dot(ho0, q0o0), 1.0f / 256.0f, dot(he0, q0e0)),
                                         dv0.y * fma(dot(ho1, q0o1), 1.0f / 256.0f, dot(he1, q0e1)));
                    acc0[b] = fma(d0.x, p0, fma(-d0.y, fma(sy2, mv0.x, sy3 * mv0.y), acc0[b]));
                    if (has_r1) {
                        const float p1 = fma(dv1.x, fma(dot(ho0, q1o0), 1.0f / 256.0f, dot(he0, q1e0)),
                                             dv1.y * fma(dot(ho1, q1o1), 1.0f / 256.0f, dot(he1, q1e1)));
                        acc1[b] = fma(d1.x, p1, fma(-d1.y, fma(sy2, mv1.x, sy3 * mv1.y), acc1[b]));
                    }
                }
            }
        }
        bl0 += 4u * 144ul;
        bl1 += 4u * 144ul;
    }
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        if (b < args.n_tok) {
            const float s0 = simd_sum(acc0[b]), s1 = simd_sum(acc1[b]);
            if (lane == 0u) {
                y[ulong(b) * ulong(args.n) + row0] = s0;
                if (has_r1) y[ulong(b) * ulong(args.n) + row0 + 1u] = s1;
            }
        }
    }
}
template [[host_name("kernel_evon_mm_q4_k_nr2h_b2")]] kernel void kernel_evon_mm_q4_k_nr2h_t<2u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2h_b3")]] kernel void kernel_evon_mm_q4_k_nr2h_t<3u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2h_b4")]] kernel void kernel_evon_mm_q4_k_nr2h_t<4u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2h_b5")]] kernel void kernel_evon_mm_q4_k_nr2h_t<5u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2h_b6")]] kernel void kernel_evon_mm_q4_k_nr2h_t<6u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2h_b7")]] kernel void kernel_evon_mm_q4_k_nr2h_t<7u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_nr2h_b8")]] kernel void kernel_evon_mm_q4_k_nr2h_t<8u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint);

template <uint BT>
kernel void kernel_evon_hc_down_q8_0_nr2_t(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row0 = tg_id * 2u;
    if (row0 >= total_n) return;
    const uint k = args.hc_dim, nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    const uint ix = lane >> 3u, il = lane & 7u, x_lane = il << 2u;
    const bool has_r1 = (row0 + 1u) < total_n;
    float acc0[BT], acc1[BT];
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }
    for (uint ib = sg * 4u + ix; ib < nb; ib += 32u) {
        const uint x_off = (ib << 5u) + x_lane;
        device const uchar *b0 = w + ulong(row0) * rb + ulong(ib) * 34ul;
        const float4 qw0 = float4(char4(*(device const packed_char4 *)(b0 + 2u + x_lane))) * evb_half_load(b0);
        float4 qw1 = float4(0.0f);
        if (has_r1) {
            device const uchar *b1 = w + ulong(row0 + 1u) * rb + ulong(ib) * 34ul;
            qw1 = float4(char4(*(device const packed_char4 *)(b1 + 2u + x_lane))) * evb_half_load(b1);
        }
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) {
            if (b < args.n_tok) {
                const float4 xv = *(device const float4 *)(xn + ulong(b) * ulong(k) + x_off);
                acc0[b] = fma(dot(qw0, xv), 1.0f, acc0[b]);
                if (has_r1) acc1[b] = fma(dot(qw1, xv), 1.0f, acc1[b]);
            }
        }
    }
    threadgroup float tg_red[16u * BT];
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        const float s0 = simd_sum(acc0[b]);
        const float s1 = simd_sum(acc1[b]);
        if (lane == 0u) {
            tg_red[sg * BT + b] = s0;
            tg_red[(8u + sg) * BT + b] = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) {
            if (b < args.n_tok) {
                const float t0 = simd_sum(lane < 8u ? tg_red[lane * BT + b] : 0.0f);
                const float t1 = simd_sum(lane < 8u ? tg_red[(8u + lane) * BT + b] : 0.0f);
                if (lane == 0u) {
                    const float u0 = t0 * args.inv_hc;
                    if (row0 < args.n_lo) lo_out[ulong(b) * ulong(args.n_lo) + row0] = evb_silu(u0);
                    else inj_out[ulong(b) * ulong(args.hc_mult) + (row0 - args.n_lo)] = 2.0f * evb_sigmoid(u0);
                    if (has_r1) {
                        const uint r1 = row0 + 1u;
                        const float u1 = t1 * args.inv_hc;
                        if (r1 < args.n_lo) lo_out[ulong(b) * ulong(args.n_lo) + r1] = evb_silu(u1);
                        else inj_out[ulong(b) * ulong(args.hc_mult) + (r1 - args.n_lo)] = 2.0f * evb_sigmoid(u1);
                    }
                }
            }
        }
    }
}
template [[host_name("kernel_evon_hc_down_q8_0_nr2_b2")]] kernel void kernel_evon_hc_down_q8_0_nr2_t<2u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_nr2_b3")]] kernel void kernel_evon_hc_down_q8_0_nr2_t<3u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_nr2_b4")]] kernel void kernel_evon_hc_down_q8_0_nr2_t<4u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_nr2_b5")]] kernel void kernel_evon_hc_down_q8_0_nr2_t<5u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_nr2_b6")]] kernel void kernel_evon_hc_down_q8_0_nr2_t<6u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_nr2_b7")]] kernel void kernel_evon_hc_down_q8_0_nr2_t<7u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_down_q8_0_nr2_b8")]] kernel void kernel_evon_hc_down_q8_0_nr2_t<8u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint, uint, uint);

template <uint BT>
kernel void kernel_evon_hc_up_mix_q4_k_h_t(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint i = tg_id * 4u + sg;
    if (i >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;
    const uint it = lane & 7u, iq_b = it >> 2u, ir_b = it & 3u, s = lane >> 3u;
    const uint y_lane_off = (iq_b << 6u) + (ir_b << 3u);
    const uint qs_lane_off = 16u + (iq_b << 5u) + (ir_b << 3u);
    const uint sc_lane_off = 4u + (iq_b << 1u);
    const uint row = s * args.n_embd + i;
    device const uchar *blk = w_up + ulong(row) * 144ul;
    float2 dm; float4 d_vec, m_vec; ushort4 q1, q2;
    evb_q4_k_block_unpack(blk, sc_lane_off, qs_lane_off, dm, d_vec, m_vec, q1, q2);
    const float4 q10 = float4(q1 & 0x000Fu), q11 = float4(q1 & 0x0F00u);
    const float4 q12 = float4(q1 & 0x00F0u), q13 = float4(q1 & 0xF000u);
    const float4 q20 = float4(q2 & 0x000Fu), q21 = float4(q2 & 0x0F00u);
    const float4 q22 = float4(q2 & 0x00F0u), q23 = float4(q2 & 0xF000u);
    const uint hc_dim = args.n_embd * 4u;
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        if (b < args.n_tok) {
            device const float *y4 = lo + ulong(b) * 256ul + y_lane_off;
            const float4 yl_a = *(device const float4 *)(y4 + 0u), yl_b = *(device const float4 *)(y4 + 4u);
            const float4 yl_c = *(device const float4 *)(y4 + 32u), yl_d = *(device const float4 *)(y4 + 36u);
            const float4 yh_a = *(device const float4 *)(y4 + 128u), yh_b = *(device const float4 *)(y4 + 132u);
            const float4 yh_c = *(device const float4 *)(y4 + 160u), yh_d = *(device const float4 *)(y4 + 164u);
            const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
            const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
            const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
            const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);
            const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), q10);
            const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), q11);
            const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), q12);
            const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), q13);
            const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), q20);
            const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), q21);
            const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), q22);
            const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), q23);
            const float pos = fma(d_vec.x, fma(a11, 1.0f / 256.0f, a10),
                              fma(d_vec.y, fma(a13, 1.0f / 256.0f, a12),
                              fma(d_vec.z, fma(a21, 1.0f / 256.0f, a20),
                                  d_vec.w * fma(a23, 1.0f / 256.0f, a22))));
            const float neg = dot(float4(sy0, sy1, sy2, sy3), m_vec);
            float g_part = fma(dm.x, pos, -dm.y * neg);
            g_part += simd_shuffle_xor(g_part, 4u);
            g_part += simd_shuffle_xor(g_part, 2u);
            g_part += simd_shuffle_xor(g_part, 1u);
            float contrib = (it == 0u) ? (xn[ulong(b) * ulong(hc_dim) + row] * evb_sigmoid(g_part)) : 0.0f;
            const float mixed = simd_sum(contrib);
            if (lane == 0u) mixed_out[ulong(b) * ulong(args.n_embd) + i] = mixed * args.inv_hc;
        }
    }
}
template [[host_name("kernel_evon_hc_up_mix_q4_k_h_b2")]] kernel void kernel_evon_hc_up_mix_q4_k_h_t<2u>(constant EvbHcUpArgs&, device const uchar*, device const float*, device const float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_up_mix_q4_k_h_b3")]] kernel void kernel_evon_hc_up_mix_q4_k_h_t<3u>(constant EvbHcUpArgs&, device const uchar*, device const float*, device const float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_up_mix_q4_k_h_b4")]] kernel void kernel_evon_hc_up_mix_q4_k_h_t<4u>(constant EvbHcUpArgs&, device const uchar*, device const float*, device const float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_up_mix_q4_k_h_b5")]] kernel void kernel_evon_hc_up_mix_q4_k_h_t<5u>(constant EvbHcUpArgs&, device const uchar*, device const float*, device const float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_up_mix_q4_k_h_b6")]] kernel void kernel_evon_hc_up_mix_q4_k_h_t<6u>(constant EvbHcUpArgs&, device const uchar*, device const float*, device const float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_up_mix_q4_k_h_b7")]] kernel void kernel_evon_hc_up_mix_q4_k_h_t<7u>(constant EvbHcUpArgs&, device const uchar*, device const float*, device const float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_up_mix_q4_k_h_b8")]] kernel void kernel_evon_hc_up_mix_q4_k_h_t<8u>(constant EvbHcUpArgs&, device const uchar*, device const float*, device const float*, device float*, uint, uint, uint);

// ===========================================================================
// Stage 2C-5C: Exact-FP32 (0.000e0 bit-exact) Q4_K 32x32 MMA, NO tg_x staging,
// K_CHUNK=64 (direct hardware-transposed device simdgroup_load, 64 vs 128 TG barriers!).
// ===========================================================================
kernel void kernel_evon_mm_q4_k_mma32_nox_k64_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n || args.n_tok < 8u) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[32u * 68u];
    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = sg >> 1u, sg_c = sg & 1u;
    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;
    const uint max_b0 = args.n_tok - 8u;
    device const float *x0_base = x + ulong(min(sg_c * 16u + 0u, max_b0)) * ulong(args.k);
    device const float *x1_base = x + ulong(min(sg_c * 16u + 8u, max_b0)) * ulong(args.k);

    threadgroup float4 *dst0 = (threadgroup float4 *)(tg_w + wr * 68u + wc);
    threadgroup float4 *dst1 = dst0 + 8u;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        const uchar4 sc0 = *(device const uchar4 *)(blk + 4u);
        const uchar4 sc1 = *(device const uchar4 *)(blk + 8u);
        const uchar4 sc2 = *(device const uchar4 *)(blk + 12u);
        float ds[8], ms[8];
        if (valid_r) {
            ds[0] = dm.x * float(sc0.x & 63u); ms[0] = -dm.y * float(sc1.x & 63u);
            ds[1] = dm.x * float(sc0.y & 63u); ms[1] = -dm.y * float(sc1.y & 63u);
            ds[2] = dm.x * float(sc0.z & 63u); ms[2] = -dm.y * float(sc1.z & 63u);
            ds[3] = dm.x * float(sc0.w & 63u); ms[3] = -dm.y * float(sc1.w & 63u);
            ds[4] = dm.x * float((sc2.x & 15u) | ((sc0.x >> 6u) << 4u)); ms[4] = -dm.y * float((sc2.x >> 4u) | ((sc1.x >> 6u) << 4u));
            ds[5] = dm.x * float((sc2.y & 15u) | ((sc0.y >> 6u) << 4u)); ms[5] = -dm.y * float((sc2.y >> 4u) | ((sc1.y >> 6u) << 4u));
            ds[6] = dm.x * float((sc2.z & 15u) | ((sc0.z >> 6u) << 4u)); ms[6] = -dm.y * float((sc2.z >> 4u) | ((sc1.z >> 6u) << 4u));
            ds[7] = dm.x * float((sc2.w & 15u) | ((sc0.w >> 6u) << 4u)); ms[7] = -dm.y * float((sc2.w >> 4u) | ((sc1.w >> 6u) << 4u));
        }
        uint2 qc = valid_r ? *(device const uint2 *)(blk + 16u + wc) : uint2(0u);
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            if (valid_r) {
                const uchar4 q0 = as_type<uchar4>(qc.x), q1 = as_type<uchar4>(qc.y);
                const float d0 = ds[ch * 2u], m0 = ms[ch * 2u];
                const float d1 = ds[ch * 2u + 1u], m1 = ms[ch * 2u + 1u];
                dst0[0] = fma(float4(q0 & 15u), d0, m0);
                dst0[1] = fma(float4(q1 & 15u), d0, m0);
                dst1[0] = fma(float4(q0 >> 4u), d1, m1);
                dst1[1] = fma(float4(q1 >> 4u), d1, m1);
            } else {
                dst0[0] = float4(0.0f); dst0[1] = float4(0.0f);
                dst1[0] = float4(0.0f); dst1[1] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ch < 3u && valid_r) qc = *(device const uint2 *)(blk + 16u + ((ch + 1u) << 5u) + wc);
            const uint k_base = (ib << 8u) + (ch << 6u);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw0, mw1, mx0, mx1;
                simdgroup_load(mw0, tg_w + (sg_r * 16u + 0u) * 68u + ks, 68u);
                simdgroup_load(mw1, tg_w + (sg_r * 16u + 8u) * 68u + ks, 68u);
                simdgroup_load(mx0, x0_base + k_base + ks, ulong(args.k), ulong2(0), true);
                simdgroup_load(mx1, x1_base + k_base + ks, ulong(args.k), ulong2(0), true);
                simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
                simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
                simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
                simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc00, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc01, tg_w + (sg_r * 16u + 0u) * 32u + sg_c * 16u + 8u, 32u);
    simdgroup_store(acc10, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 0u, 32u);
    simdgroup_store(acc11, tg_w + (sg_r * 16u + 8u) * 32u + sg_c * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u, bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n)
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
    }
}

// ===========================================================================
// Stage 2C-5D:
//   GDN conv+SSM+EVDN v4b (t512): decoupled s_k/s_q + precomputed qk_dot
//   + 16-token batched evdn flush (cuts 28/32 tg_ysq barriers, -10.6% @ B=32).
// ===========================================================================
kernel void kernel_evon_gdn_conv_ssm_evdn_v4b_t512(
        constant EvbGdnConvSsmArgs &args [[buffer(0)]],
        device const float *qkvz         [[buffer(1)]],
        device const float *ba           [[buffer(2)]],
        device const float *conv_in      [[buffer(3)]],
        device float *conv_out           [[buffer(4)]],
        device const float *conv_w       [[buffer(5)]],
        device const float *ssm_dt       [[buffer(6)]],
        device const float *ssm_a        [[buffer(7)]],
        device const float *ssm_norm     [[buffer(8)]],
        device float *state              [[buffer(9)]],
        device float *gdn_out            [[buffer(10)]],
        device float *conv_snap          [[buffer(11)]],
        device float *ssm_snap           [[buffer(12)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint N_SG = 16u;
    constexpr uint ROWS_PER_SG = 8u;
    const uint h = tg_id;
    const uint n_k = args.n_k_heads, n_v = args.n_v_heads, D = args.head_dim;
    if (h >= n_v || D != 128u) return;

    const uint key_dim = n_k * D, val_dim = n_v * D, conv_dim = 2u * key_dim + val_dim;
    const uint kh = h % n_k;
    const float scale = 1.0f / sqrt(128.0f);

    float qk_s0 = 0.0f, qk_s1 = 0.0f, qk_s2 = 0.0f;
    if (tid < 256u) {
        const uint qk_ch = (tid < 128u) ? (kh * D + tid) : (key_dim + kh * D + (tid - 128u));
        qk_s0 = conv_in[qk_ch];
        qk_s1 = conv_in[conv_dim + qk_ch];
        qk_s2 = conv_in[2u * conv_dim + qk_ch];
    }
    float v_s0 = 0.0f, v_s1 = 0.0f, v_s2 = 0.0f;
    if (tid < 128u) {
        const uint v_ch = 2u * key_dim + h * D + tid;
        v_s0 = conv_in[v_ch];
        v_s1 = conv_in[conv_dim + v_ch];
        v_s2 = conv_in[2u * conv_dim + v_ch];
    }
    device float *s_head = state + ulong(h) * 16384ul;
    float4 ls[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        ls[r] = *((device float4 *)(s_head + (r * N_SG + sg) * 128u) + lane);
    }

    threadgroup float tg_q[2][128];
    threadgroup float tg_k[2][128];
    threadgroup float tg_v[2][128];
    threadgroup float tg_y[16][128];
    threadgroup float tg_red[2][8];
    threadgroup float tg_ysq[16][4];
    threadgroup float tg_scalar[2][2];

    const uint nt = args.n_tok;
    for (uint b0 = 0u; b0 < nt; b0 += 16u) {
        const uint b_cnt = min(16u, nt - b0);
        for (uint bi = 0u; bi < b_cnt; ++bi) {
            const uint b = b0 + bi, buf = bi & 1u;
            device const float *qz_b = qkvz + ulong(b) * ulong(args.qkvz_stride);
            device const float *ba_b = ba + ulong(b) * ulong(2u * n_v);
            if (tid < 256u) {
                const uint qk_ch = (tid < 128u) ? (kh * D + tid) : (key_dim + kh * D + (tid - 128u));
                const float4 qk_w = *(device const float4 *)(conv_w + ulong(qk_ch) * 4ul);
                const float qk_x3 = qz_b[qk_ch];
                const float qk_raw = evb_silu(dot(float4(qk_s0, qk_s1, qk_s2, qk_x3), qk_w));
                qk_s0 = qk_s1;
                qk_s1 = qk_s2;
                qk_s2 = qk_x3;
                if (tid < 128u) tg_q[buf][tid] = qk_raw;
                else            tg_k[buf][tid - 128u] = qk_raw;
                if (b < args.n_snaps && h < n_k) {
                    device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
                    csp[qk_ch] = qk_s0;
                    csp[conv_dim + qk_ch] = qk_s1;
                    csp[2u * conv_dim + qk_ch] = qk_s2;
                }
                const float qk_sq = simd_sum(qk_raw * qk_raw);
                if (lane == 0u) tg_red[buf][sg] = qk_sq;
            }
            if (tid < 128u) {
                const uint v_ch = 2u * key_dim + h * D + tid;
                const float4 v_w = *(device const float4 *)(conv_w + ulong(v_ch) * 4ul);
                const float v_x3 = qz_b[v_ch];
                tg_v[buf][tid] = evb_silu(dot(float4(v_s0, v_s1, v_s2, v_x3), v_w));
                v_s0 = v_s1;
                v_s1 = v_s2;
                v_s2 = v_x3;
                if (b < args.n_snaps) {
                    device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
                    csp[v_ch] = v_s0;
                    csp[conv_dim + v_ch] = v_s1;
                    csp[2u * conv_dim + v_ch] = v_s2;
                }
            }
            if (tid == 0u) {
                tg_scalar[buf][0] = evb_sigmoid(ba_b[h]);
                const float xg = ba_b[n_v + h] + ssm_dt[h];
                tg_scalar[buf][1] = exp(((xg > 20.0f) ? xg : log(1.0f + exp(xg))) * ssm_a[h]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tq = simd_sum((lane < 4u) ? tg_red[buf][lane] : 0.0f);
            const float tk = simd_sum((lane < 4u) ? tg_red[buf][4u + lane] : 0.0f);
            const float inv_q = 1.0f / sqrt(tq + args.eps);
            const float inv_k = 1.0f / sqrt(tk + args.eps);
            const float beta = tg_scalar[buf][0], g_exp = tg_scalar[buf][1];
            const float4 k4 = (*(threadgroup const float4 *)(tg_k[buf] + (lane << 2u))) * inv_k;
            const float4 q4 = (*(threadgroup const float4 *)(tg_q[buf] + (lane << 2u))) * inv_q;
            #pragma unroll
            for (uint r = 0u; r < ROWS_PER_SG; ++r) {
                const uint row = r * N_SG + sg;
                float4 cur = ls[r] * g_exp;
                const float s_k = simd_sum(dot(cur, k4));
                const float delta = (tg_v[buf][row] - s_k) * beta;
                cur = fma(k4, delta, cur);
                ls[r] = cur;
                const float y = simd_sum(dot(cur, q4)) * scale;
                if (lane == 0u) tg_y[bi][row] = y;
                if (b < args.n_snaps) {
                    device float *sp = ssm_snap + ulong(b) * ulong(args.ssm_snap_stride)
                        + ulong(args.layer_ssm_off) + ulong(h) * 16384ul;
                    *((device float4 *)(sp + row * 128u) + lane) = cur;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint bi = sg >> 2u; bi < b_cnt; bi += 4u) {
            const float yv = tg_y[bi][(sg & 3u) * 32u + lane];
            const float ys = simd_sum(yv * yv);
            if (lane == 0u) tg_ysq[bi][sg & 3u] = ys;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint bi = sg >> 2u; bi < b_cnt; bi += 4u) {
            const uint tid128 = (sg & 3u) * 32u + lane;
            const float tot = (tg_ysq[bi][0] + tg_ysq[bi][1]) + (tg_ysq[bi][2] + tg_ysq[bi][3]);
            const float inv = 1.0f / sqrt(tot / 128.0f + args.eps);
            const uint j = h * 128u + tid128;
            const float z = qkvz[ulong(b0 + bi) * ulong(args.qkvz_stride) + 8192u + j];
            gdn_out[ulong(b0 + bi) * 4096ul + j] = (tg_y[bi][tid128] * inv) * ssm_norm[tid128] * evb_sigmoid(z);
        }
        if (b0 + 16u < nt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 256u && h < n_k) {
        const uint qk_ch = (tid < 128u) ? (kh * D + tid) : (key_dim + kh * D + (tid - 128u));
        conv_out[qk_ch] = qk_s0;
        conv_out[conv_dim + qk_ch] = qk_s1;
        conv_out[2u * conv_dim + qk_ch] = qk_s2;
    }
    if (tid < 128u) {
        const uint v_ch = 2u * key_dim + h * D + tid;
        conv_out[v_ch] = v_s0;
        conv_out[conv_dim + v_ch] = v_s1;
        conv_out[2u * conv_dim + v_ch] = v_s2;
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        *((device float4 *)(s_head + (r * N_SG + sg) * 128u) + lane) = ls[r];
    }
}

// ===========================================================================
// Stage 2C-5F:
//   - Q4_K / Q5_K 32x8_k64 MMA (1 device x load -> 4 MMAs, 0.000e0 bit-exact!)
//     gdn_qkvz: 10.517 -> 8.434 ms (-2.083 ms, 1.25x)
//     qsa_q:     2.553 -> 2.330 ms (-0.223 ms, 1.10x)
//   - HC down q8_0 sg2x2_sk8_b32 (8x16, 8 split-K SGs, 0 TG bar in K loop)
//     B=32: 6.836 -> 3.681 ms (1.86x vs old_2d, lo=1.25e-6)
//   - HC down q8_0 sg8x8_nox_b32 (8x8, 4 split-K SGs, 0.000e0 bit-exact fallback)
// ===========================================================================
kernel void kernel_evon_mm_q4_k_mma32_32x8_k64_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n || args.n_tok < 8u) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;

    threadgroup float tg_w[32u * 68u];
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;
    const uint max_b0 = args.n_tok - 8u;
    device const float *x_base = x + ulong(min(sg * 8u, max_b0)) * ulong(args.k);

    threadgroup float4 *dst0 = (threadgroup float4 *)(tg_w + wr * 68u + wc);
    threadgroup float4 *dst1 = dst0 + 8u;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        const uchar4 sc0 = *(device const uchar4 *)(blk + 4u);
        const uchar4 sc1 = *(device const uchar4 *)(blk + 8u);
        const uchar4 sc2 = *(device const uchar4 *)(blk + 12u);
        float ds[8], ms[8];
        if (valid_r) {
            ds[0] = dm.x * float(sc0.x & 63u); ms[0] = -dm.y * float(sc1.x & 63u);
            ds[1] = dm.x * float(sc0.y & 63u); ms[1] = -dm.y * float(sc1.y & 63u);
            ds[2] = dm.x * float(sc0.z & 63u); ms[2] = -dm.y * float(sc1.z & 63u);
            ds[3] = dm.x * float(sc0.w & 63u); ms[3] = -dm.y * float(sc1.w & 63u);
            ds[4] = dm.x * float((sc2.x & 15u) | ((sc0.x >> 6u) << 4u)); ms[4] = -dm.y * float((sc2.x >> 4u) | ((sc1.x >> 6u) << 4u));
            ds[5] = dm.x * float((sc2.y & 15u) | ((sc0.y >> 6u) << 4u)); ms[5] = -dm.y * float((sc2.y >> 4u) | ((sc1.y >> 6u) << 4u));
            ds[6] = dm.x * float((sc2.z & 15u) | ((sc0.z >> 6u) << 4u)); ms[6] = -dm.y * float((sc2.z >> 4u) | ((sc1.z >> 6u) << 4u));
            ds[7] = dm.x * float((sc2.w & 15u) | ((sc0.w >> 6u) << 4u)); ms[7] = -dm.y * float((sc2.w >> 4u) | ((sc1.w >> 6u) << 4u));
        }
        uint2 qc = valid_r ? *(device const uint2 *)(blk + 16u + wc) : uint2(0u);
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            if (valid_r) {
                const uchar4 q0 = as_type<uchar4>(qc.x), q1 = as_type<uchar4>(qc.y);
                const float d0 = ds[ch * 2u], m0 = ms[ch * 2u];
                const float d1 = ds[ch * 2u + 1u], m1 = ms[ch * 2u + 1u];
                dst0[0] = fma(float4(q0 & 15u), d0, m0);
                dst0[1] = fma(float4(q1 & 15u), d0, m0);
                dst1[0] = fma(float4(q0 >> 4u), d1, m1);
                dst1[1] = fma(float4(q1 >> 4u), d1, m1);
            } else {
                dst0[0] = float4(0.0f); dst0[1] = float4(0.0f);
                dst1[0] = float4(0.0f); dst1[1] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ch < 3u && valid_r) qc = *(device const uint2 *)(blk + 16u + ((ch + 1u) << 5u) + wc);
            const uint k_base = (ib << 8u) + (ch << 6u);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mx, mw0, mw1, mw2, mw3;
                simdgroup_load(mx, x_base + k_base + ks, ulong(args.k), ulong2(0), true);
                simdgroup_load(mw0, tg_w +  0u * 68u + ks, 68u);
                simdgroup_load(mw1, tg_w +  8u * 68u + ks, 68u);
                simdgroup_load(mw2, tg_w + 16u * 68u + ks, 68u);
                simdgroup_load(mw3, tg_w + 24u * 68u + ks, 68u);
                simdgroup_multiply_accumulate(acc0, mw0, mx, acc0);
                simdgroup_multiply_accumulate(acc1, mw1, mx, acc1);
                simdgroup_multiply_accumulate(acc2, mw2, mx, acc2);
                simdgroup_multiply_accumulate(acc3, mw3, mx, acc3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc0, tg_w +  0u * 32u + sg * 8u, 32u);
    simdgroup_store(acc1, tg_w +  8u * 32u + sg * 8u, 32u);
    simdgroup_store(acc2, tg_w + 16u * 32u + sg * 8u, 32u);
    simdgroup_store(acc3, tg_w + 24u * 32u + sg * 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u, bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            const uint sg_id = bb >> 3u;
            const uint x_src = min(sg_id * 8u, max_b0);
            const uint col = sg_id * 8u + (bb - x_src);
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[rr * 32u + col];
        }
    }
}

kernel void kernel_evon_mm_q5_k_mma32_32x8_k64_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n || args.n_tok < 8u) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;

    threadgroup float tg_w[32u * 68u];
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;
    const uint max_b0 = args.n_tok - 8u;
    device const float *x_base = x + ulong(min(sg * 8u, max_b0)) * ulong(args.k);

    threadgroup float4 *dst0 = (threadgroup float4 *)(tg_w + wr * 68u + wc);
    threadgroup float4 *dst1 = dst0 + 8u;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 176ul;
        const float2 dm = float2(*(device const half2 *)blk);
        const uchar4 sc0 = *(device const uchar4 *)(blk + 4u);
        const uchar4 sc1 = *(device const uchar4 *)(blk + 8u);
        const uchar4 sc2 = *(device const uchar4 *)(blk + 12u);
        float ds[8], ms[8];
        if (valid_r) {
            ds[0] = dm.x * float(sc0.x & 63u); ms[0] = -dm.y * float(sc1.x & 63u);
            ds[1] = dm.x * float(sc0.y & 63u); ms[1] = -dm.y * float(sc1.y & 63u);
            ds[2] = dm.x * float(sc0.z & 63u); ms[2] = -dm.y * float(sc1.z & 63u);
            ds[3] = dm.x * float(sc0.w & 63u); ms[3] = -dm.y * float(sc1.w & 63u);
            ds[4] = dm.x * float((sc2.x & 15u) | ((sc0.x >> 6u) << 4u)); ms[4] = -dm.y * float((sc2.x >> 4u) | ((sc1.x >> 6u) << 4u));
            ds[5] = dm.x * float((sc2.y & 15u) | ((sc0.y >> 6u) << 4u)); ms[5] = -dm.y * float((sc2.y >> 4u) | ((sc1.y >> 6u) << 4u));
            ds[6] = dm.x * float((sc2.z & 15u) | ((sc0.z >> 6u) << 4u)); ms[6] = -dm.y * float((sc2.z >> 4u) | ((sc1.z >> 6u) << 4u));
            ds[7] = dm.x * float((sc2.w & 15u) | ((sc0.w >> 6u) << 4u)); ms[7] = -dm.y * float((sc2.w >> 4u) | ((sc1.w >> 6u) << 4u));
        }
        const uint2 hv = valid_r ? *(device const uint2 *)(blk + 16u + wc) : uint2(0u);
        const uchar4 h0 = as_type<uchar4>(hv.x), h1 = as_type<uchar4>(hv.y);
        uint2 qc = valid_r ? *(device const uint2 *)(blk + 48u + wc) : uint2(0u);
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            if (valid_r) {
                const uchar4 q0 = as_type<uchar4>(qc.x), q1 = as_type<uchar4>(qc.y);
                const float d0 = ds[ch * 2u], m0 = ms[ch * 2u];
                const float d1 = ds[ch * 2u + 1u], m1 = ms[ch * 2u + 1u];
                const uint mk0 = 1u << (ch * 2u), mk1 = 1u << (ch * 2u + 1u);
                dst0[0] = fma(float4(uint4(q0 & 15u) | select(uint4(0u), uint4(16u), (uint4(h0) & mk0) != 0u)), d0, m0);
                dst0[1] = fma(float4(uint4(q1 & 15u) | select(uint4(0u), uint4(16u), (uint4(h1) & mk0) != 0u)), d0, m0);
                dst1[0] = fma(float4(uint4(q0 >> 4u) | select(uint4(0u), uint4(16u), (uint4(h0) & mk1) != 0u)), d1, m1);
                dst1[1] = fma(float4(uint4(q1 >> 4u) | select(uint4(0u), uint4(16u), (uint4(h1) & mk1) != 0u)), d1, m1);
            } else {
                dst0[0] = float4(0.0f); dst0[1] = float4(0.0f);
                dst1[0] = float4(0.0f); dst1[1] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ch < 3u && valid_r) qc = *(device const uint2 *)(blk + 48u + ((ch + 1u) << 5u) + wc);
            const uint k_base = (ib << 8u) + (ch << 6u);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mx, mw0, mw1, mw2, mw3;
                simdgroup_load(mx, x_base + k_base + ks, ulong(args.k), ulong2(0), true);
                simdgroup_load(mw0, tg_w +  0u * 68u + ks, 68u);
                simdgroup_load(mw1, tg_w +  8u * 68u + ks, 68u);
                simdgroup_load(mw2, tg_w + 16u * 68u + ks, 68u);
                simdgroup_load(mw3, tg_w + 24u * 68u + ks, 68u);
                simdgroup_multiply_accumulate(acc0, mw0, mx, acc0);
                simdgroup_multiply_accumulate(acc1, mw1, mx, acc1);
                simdgroup_multiply_accumulate(acc2, mw2, mx, acc2);
                simdgroup_multiply_accumulate(acc3, mw3, mx, acc3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc0, tg_w +  0u * 32u + sg * 8u, 32u);
    simdgroup_store(acc1, tg_w +  8u * 32u + sg * 8u, 32u);
    simdgroup_store(acc2, tg_w + 16u * 32u + sg * 8u, 32u);
    simdgroup_store(acc3, tg_w + 24u * 32u + sg * 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint rr = i >> 5u, bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            const uint sg_id = bb >> 3u;
            const uint x_src = min(sg_id * 8u, max_b0);
            const uint col = sg_id * 8u + (bb - x_src);
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[rr * 32u + col];
        }
    }
}

kernel void kernel_evon_hc_down_q8_0_sg2x2_sk8_b32(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg.x * 8u;
    const uint b0 = tg.y * 16u;
    if (row_base >= total_n || b0 >= args.n_tok || args.n_tok < 8u) return;
    const uint rem = min(16u, args.n_tok - b0);
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    threadgroup float tg_w[8u * 8u * 32u];
    threadgroup float tg_out[8u * 8u * 16u];
    threadgroup float *my_w = tg_w + sg * 256u;
    const uint wr = lane >> 2u, wc = (lane & 3u) << 3u;
    const uint row = min(row_base + wr, total_n - 1u);
    const bool valid_r = (row_base + wr) < total_n;
    device const uchar *w_row = w + ulong(row) * rb;
    const uint max_b0 = args.n_tok - 8u;
    device const float *x0 = xn + ulong(min(b0 + 0u, max_b0)) * ulong(k);
    device const float *x1 = xn + ulong(min(b0 + 8u, max_b0)) * ulong(k);
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib = sg; ib < nb; ib += 8u) {
        threadgroup float4 *dst4 = (threadgroup float4 *)(my_w + wr * 32u + wc);
        if (valid_r) {
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = evb_half_load(blk);
            dst4[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
            dst4[1] = float4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * d;
        } else { dst4[0] = float4(0.0f); dst4[1] = float4(0.0f); }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint k_base = ib << 5u;
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx0, mx1;
            simdgroup_load(mw, my_w + ks, 32u);
            simdgroup_load(mx0, x0 + k_base + ks, ulong(k), ulong2(0), true);
            simdgroup_load(mx1, x1 + k_base + ks, ulong(k), ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *my_o = tg_out + sg * 128u;
    simdgroup_store(acc0, my_o + 0u, 16u);
    simdgroup_store(acc1, my_o + 8u, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        const uint rr = tid >> 4u, bb = tid & 15u, out_r = row_base + rr;
        if (bb < rem && out_r < total_n) {
            const uint x_src = (bb < 8u) ? min(b0, max_b0) : min(b0 + 8u, max_b0);
            const uint col = (bb < 8u) ? (b0 + bb - x_src) : (8u + (b0 + bb - x_src));
            const uint src_i = rr * 16u + col;
            float tot = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) tot += tg_out[s * 128u + src_i];
            const float u = tot * args.inv_hc;
            if (out_r < args.n_lo) lo_out[ulong(b0 + bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            else inj_out[ulong(b0 + bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
        }
    }
}

kernel void kernel_evon_hc_down_q8_0_sg8x8_nox_b32(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const float *xn       [[buffer(2)]],
        device float *lo_out         [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg.x * 8u;
    const uint b0 = tg.y * 8u;
    if (row_base >= total_n || b0 >= args.n_tok || args.n_tok < 8u) return;
    const uint rem = min(8u, args.n_tok - b0);
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    threadgroup float tg_w[4u * 8u * 32u];
    threadgroup float tg_out[4u * 8u * 8u];
    threadgroup float *my_w = tg_w + sg * 256u;
    const uint wr = lane >> 2u, wc = (lane & 3u) << 3u;
    const uint row = min(row_base + wr, total_n - 1u);
    const bool valid_r = (row_base + wr) < total_n;
    device const uchar *w_row = w + ulong(row) * rb;
    device const float *x0 = xn + ulong(min(b0, args.n_tok - 8u)) * ulong(k);
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib = sg; ib < nb; ib += 4u) {
        threadgroup float4 *dst4 = (threadgroup float4 *)(my_w + wr * 32u + wc);
        if (valid_r) {
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = evb_half_load(blk);
            dst4[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
            dst4[1] = float4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * d;
        } else { dst4[0] = float4(0.0f); dst4[1] = float4(0.0f); }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint k_base = ib << 5u;
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw, mx;
            simdgroup_load(mw, my_w + ks, 32u);
            simdgroup_load(mx, x0 + k_base + ks, ulong(k), ulong2(0), true);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, tg_out + sg * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint rr = tid >> 3u, bb = tid & 7u, out_r = row_base + rr;
        if (bb < rem && out_r < total_n) {
            const uint x_src = min(b0, args.n_tok - 8u);
            const uint src_i = rr * 8u + (b0 + bb - x_src);
            const float tot = tg_out[src_i] + tg_out[64u + src_i] + tg_out[128u + src_i] + tg_out[192u + src_i];
            const float u = tot * args.inv_hc;
            if (out_r < args.n_lo) lo_out[ulong(b0 + bb) * ulong(args.n_lo) + out_r] = evb_silu(u);
            else inj_out[ulong(b0 + bb) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
        }
    }
}

// ===========================================================================
// Stage 2C-5G (strictly bit-exact 0.000e0 vs production MMA):
//   - Q4_K 16x8_k64 B=8 (128 TGs x 64 threads for N=2048, K=4096)
//   - router+shexp mma8_2d_nox_k64_b32 (exact 0.000e0, zero tg_x staging)
//   - shexp_down q8_0 16x8_2d_k64_b32 (exact 0.000e0, 2D occupancy)
// ===========================================================================
kernel void kernel_evon_mm_q4_k_16x8_k64_b8(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 16u;
    if (row_base >= args.n || args.n_tok != 8u) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;
    threadgroup float tg_w[16u * 68u];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;
    threadgroup float4 *dst0 = (threadgroup float4 *)(tg_w + wr * 68u + wc);
    threadgroup float4 *dst1 = dst0 + 8u;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        const uchar4 sc0 = *(device const uchar4 *)(blk + 4u);
        const uchar4 sc1 = *(device const uchar4 *)(blk + 8u);
        const uchar4 sc2 = *(device const uchar4 *)(blk + 12u);
        float ds[8], ms[8];
        if (valid_r) {
            ds[0] = dm.x * float(sc0.x & 63u); ms[0] = -dm.y * float(sc1.x & 63u);
            ds[1] = dm.x * float(sc0.y & 63u); ms[1] = -dm.y * float(sc1.y & 63u);
            ds[2] = dm.x * float(sc0.z & 63u); ms[2] = -dm.y * float(sc1.z & 63u);
            ds[3] = dm.x * float(sc0.w & 63u); ms[3] = -dm.y * float(sc1.w & 63u);
            ds[4] = dm.x * float((sc2.x & 15u) | ((sc0.x >> 6u) << 4u)); ms[4] = -dm.y * float((sc2.x >> 4u) | ((sc1.x >> 6u) << 4u));
            ds[5] = dm.x * float((sc2.y & 15u) | ((sc0.y >> 6u) << 4u)); ms[5] = -dm.y * float((sc2.y >> 4u) | ((sc1.y >> 6u) << 4u));
            ds[6] = dm.x * float((sc2.z & 15u) | ((sc0.z >> 6u) << 4u)); ms[6] = -dm.y * float((sc2.z >> 4u) | ((sc1.z >> 6u) << 4u));
            ds[7] = dm.x * float((sc2.w & 15u) | ((sc0.w >> 6u) << 4u)); ms[7] = -dm.y * float((sc2.w >> 4u) | ((sc1.w >> 6u) << 4u));
        }
        uint2 qc = valid_r ? *(device const uint2 *)(blk + 16u + wc) : uint2(0u);
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            if (valid_r) {
                const uchar4 q0 = as_type<uchar4>(qc.x), q1 = as_type<uchar4>(qc.y);
                const float d0 = ds[ch * 2u], m0 = ms[ch * 2u];
                const float d1 = ds[ch * 2u + 1u], m1 = ms[ch * 2u + 1u];
                dst0[0] = fma(float4(q0 & 15u), d0, m0);
                dst0[1] = fma(float4(q1 & 15u), d0, m0);
                dst1[0] = fma(float4(q0 >> 4u), d1, m1);
                dst1[1] = fma(float4(q1 >> 4u), d1, m1);
            } else {
                dst0[0] = float4(0.0f); dst0[1] = float4(0.0f);
                dst1[0] = float4(0.0f); dst1[1] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ch < 3u && valid_r) qc = *(device const uint2 *)(blk + 16u + ((ch + 1u) << 5u) + wc);
            const uint k_base = (ib << 8u) + (ch << 6u);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mx, mw;
                simdgroup_load(mx, x + k_base + ks, ulong(args.k), ulong2(0), true);
                simdgroup_load(mw, tg_w + sg * 8u * 68u + ks, 68u);
                simdgroup_multiply_accumulate(acc, mw, mx, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc, tg_w + sg * 8u * 8u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 128u; i += 64u) {
        const uint rr = i >> 3u, bb = i & 7u;
        if ((row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

kernel void kernel_evon_ffn_router_shexp_mma8_2d_nox_k64_b32(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const float *w_router      [[buffer(1)]],
        device const float *w_shexp_gate  [[buffer(2)]],
        device const uchar *wg_shexp      [[buffer(3)]],
        device const uchar *wu_shexp      [[buffer(4)]],
        device const float *x_mixed       [[buffer(5)]],
        device float *router_logits       [[buffer(6)]],
        device float *shexp_gate_out      [[buffer(7)]],
        device float *shexp_mid_out       [[buffer(8)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint k = args.n_embd;
    const uint b0 = tg.y * 16u;
    if (b0 >= args.n_tok) return;
    const uint rem = min(16u, args.n_tok - b0);
    const uint n_exp_tgs = (args.n_expert + 7u) >> 3u;
    const uint max_b0 = args.n_tok - 8u;
    const uint wr = tid >> 3u, wc = (tid & 7u) << 2u;

    if (tg.x < n_exp_tgs) {
        threadgroup float tg_wg[8u * 36u];
        const uint row_base = tg.x * 8u;
        const bool valid_r = (row_base + wr) < args.n_expert;
        device const float *w_row = w_router + ulong(min(row_base + wr, args.n_expert - 1u)) * ulong(k);
        const uint x_src = min(b0 + sg * 8u, max_b0);
        device const float *x_sg = x_mixed + ulong(x_src) * ulong(k);
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        float gate_local = 0.0f;
        const bool do_gate = (tg.x == 0u);
        const uint xb = tid >> 2u, xk = (tid & 3u) << 3u;
        const bool valid_b = xb < rem;
        for (uint k_base = 0u; k_base < k; k_base += 32u) {
            if (do_gate && valid_b) {
                device const float4 *xp4 = (device const float4 *)(x_mixed + ulong(b0 + xb) * ulong(k) + k_base + xk);
                device const float4 *gp4 = (device const float4 *)(w_shexp_gate + k_base + xk);
                gate_local = fma(dot(gp4[0], xp4[0]), 1.0f, fma(dot(gp4[1], xp4[1]), 1.0f, gate_local));
            }
            threadgroup float4 *dst4 = (threadgroup float4 *)(tg_wg + wr * 36u + wc);
            dst4[0] = valid_r ? *(device const float4 *)(w_row + k_base + wc) : float4(0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx;
                simdgroup_load(mw, tg_wg + ks, 36u);
                simdgroup_load(mx, x_sg + k_base + ks, ulong(k), ulong2(0), true);
                simdgroup_multiply_accumulate(acc, mw, mx, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (do_gate) {
            gate_local += simd_shuffle_xor(gate_local, 2u);
            gate_local += simd_shuffle_xor(gate_local, 1u);
            if ((tid & 3u) == 0u && valid_b) shexp_gate_out[b0 + xb] = evb_sigmoid(gate_local);
        }
        simdgroup_store(acc, tg_wg + sg * 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 128u; i += 64u) {
            const uint rr = i >> 4u, bb = i & 15u;
            if (bb < rem && (row_base + rr) < args.n_expert) {
                const uint sg_id = bb >> 3u;
                const uint col = sg_id * 8u + (b0 + bb - min(b0 + sg_id * 8u, max_b0));
                router_logits[ulong(b0 + bb) * ulong(args.n_expert) + row_base + rr] = tg_wg[rr * 16u + col];
            }
        }
    } else {
        threadgroup float tg_wg[8u * 68u];
        threadgroup float tg_wu[8u * 68u];
        const uint row_base = (tg.x - n_exp_tgs) * 8u;
        if (row_base >= args.n_ff_shexp) return;
        const bool valid_r = (row_base + wr) < args.n_ff_shexp;
        const uint nb = k >> 5u;
        const ulong rb = ulong(nb) * 34ul;
        device const uchar *wg_row = wg_shexp + ulong(min(row_base + wr, args.n_ff_shexp - 1u)) * rb;
        device const uchar *wu_row = wu_shexp + ulong(min(row_base + wr, args.n_ff_shexp - 1u)) * rb;
        threadgroup float *tg_src = (sg == 1u) ? tg_wu : tg_wg;
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const float *x0 = x_mixed + ulong(min(b0, max_b0)) * ulong(k);
        device const float *x1 = x_mixed + ulong(min(b0 + 8u, max_b0)) * ulong(k);
        for (uint ib = 0u; ib < nb; ib += 2u) {
            const uint k_base = ib << 5u;
            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                threadgroup float4 *dg4 = (threadgroup float4 *)(tg_wg + wr * 68u + sub * 32u + wc);
                threadgroup float4 *du4 = (threadgroup float4 *)(tg_wu + wr * 68u + sub * 32u + wc);
                if (valid_r) {
                    device const uchar *bg = wg_row + ulong(ib + sub) * 34ul;
                    device const uchar *bu = wu_row + ulong(ib + sub) * 34ul;
                    dg4[0] = float4(char4(*(device const packed_char4 *)(bg + 2u + wc))) * evb_half_load(bg);
                    du4[0] = float4(char4(*(device const packed_char4 *)(bu + 2u + wc))) * evb_half_load(bu);
                } else {
                    dg4[0] = float4(0.0f);
                    du4[0] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx0, mx1;
                simdgroup_load(mw, tg_src + ks, 68u);
                simdgroup_load(mx0, x0 + k_base + ks, ulong(k), ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_load(mx1, x1 + k_base + ks, ulong(k), ulong2(0), true);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, tg_src + 0u, 16u);
        simdgroup_store(acc1, tg_src + 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 128u; i += 64u) {
            const uint rr = i >> 4u, bb = i & 15u;
            if (bb < rem && (row_base + rr) < args.n_ff_shexp) {
                const uint sg_id = bb >> 3u;
                const uint col = sg_id * 8u + (b0 + bb - min(b0 + sg_id * 8u, max_b0));
                const uint si = rr * 16u + col;
                shexp_mid_out[ulong(b0 + bb) * ulong(args.n_ff_shexp) + row_base + rr] =
                    evb_silu(tg_wg[si]) * tg_wu[si];
            }
        }
    }
}

kernel void kernel_evon_ffn_shexp_down_q8_0_16x8_2d_k64_b32(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const uchar *wd_shexp      [[buffer(1)]],
        device const float *shexp_mid     [[buffer(2)]],
        device const float *shexp_gate    [[buffer(3)]],
        device float *blk_out             [[buffer(4)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg.x * 16u, b0 = tg.y * 16u;
    if (row_base >= args.n_embd || b0 >= args.n_tok) return;
    const uint rem = min(16u, args.n_tok - b0);
    const uint k = args.n_ff_shexp, nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    threadgroup float tg_w[16u * 68u];
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    device const uchar *w_row = wd_shexp + ulong(min(row_base + wr, args.n_embd - 1u)) * rb;
    const uint max_b0 = args.n_tok - 8u;
    device const float *x_base = shexp_mid + ulong(min(b0 + sg * 8u, max_b0)) * ulong(k);
    for (uint ib = 0u; ib < nb; ib += 2u) {
        const uint k_base = ib << 5u;
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            threadgroup float4 *dst4 = (threadgroup float4 *)(tg_w + wr * 68u + sub * 32u + wc);
            if (valid_r) {
                device const uchar *blk = w_row + ulong(ib + sub) * 34ul;
                const float d = evb_half_load(blk);
                dst4[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
                dst4[1] = float4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * d;
            } else {
                dst4[0] = float4(0.0f);
                dst4[1] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mx, mw0, mw1;
            simdgroup_load(mx, x_base + k_base + ks, ulong(k), ulong2(0), true);
            simdgroup_load(mw0, tg_w + 0u * 68u + ks, 68u);
            simdgroup_load(mw1, tg_w + 8u * 68u + ks, 68u);
            simdgroup_multiply_accumulate(acc0, mw0, mx, acc0);
            simdgroup_multiply_accumulate(acc1, mw1, mx, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc0, tg_w + 0u * 16u + sg * 8u, 16u);
    simdgroup_store(acc1, tg_w + 8u * 16u + sg * 8u, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256u; i += 64u) {
        const uint rr = i >> 4u, bb = i & 15u;
        if (bb < rem && (row_base + rr) < args.n_embd) {
            const uint sg_id = bb >> 3u;
            const uint col = sg_id * 8u + (b0 + bb - min(b0 + sg_id * 8u, max_b0));
            blk_out[ulong(b0 + bb) * ulong(args.n_embd) + row_base + rr] =
                tg_w[rr * 16u + col] * shexp_gate[b0 + bb];
        }
    }
}

// ===========================================================================
// Stage 2C-5H: GDN v5_pipe12_t512 (exact 0.000e0 bit-exact, n_snaps==0)
//   Hoists conv_w/ssm_dt/ssm_a/ssm_norm and batches 12 tokens of
//   conv1d+silu+qk_sq+sigmoid+exp before 1 TG barrier; zero barriers in
//   the 12-step SSM loop. B=32 30L: 3.871 -> 3.497 ms (-9.7%, 0.000e0).
// ===========================================================================
kernel void kernel_evon_gdn_conv_ssm_evdn_v5_pipe12_t512(
        constant EvbGdnConvSsmArgs &args [[buffer(0)]],
        device const float *qkvz         [[buffer(1)]],
        device const float *ba           [[buffer(2)]],
        device const float *conv_in      [[buffer(3)]],
        device float *conv_out           [[buffer(4)]],
        device const float *conv_w       [[buffer(5)]],
        device const float *ssm_dt       [[buffer(6)]],
        device const float *ssm_a        [[buffer(7)]],
        device const float *ssm_norm     [[buffer(8)]],
        device float *state              [[buffer(9)]],
        device float *gdn_out            [[buffer(10)]],
        device float *conv_snap          [[buffer(11)]],
        device float *ssm_snap           [[buffer(12)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    (void)conv_snap;
    (void)ssm_snap;
    constexpr uint BT = 12u;
    constexpr uint N_SG = 16u, ROWS_PER_SG = 8u;
    const uint h = tg_id, n_k = args.n_k_heads, n_v = args.n_v_heads, D = args.head_dim;
    if (h >= n_v || D != 128u) return;

    const uint key_dim = n_k * D, val_dim = n_v * D, conv_dim = 2u * key_dim + val_dim;
    const uint kh = h % n_k;
    const float scale = 1.0f / sqrt(128.0f);

    float qk_s0 = 0.0f, qk_s1 = 0.0f, qk_s2 = 0.0f;
    float4 qk_w = float4(0.0f);
    uint qk_ch = 0u;
    if (tid < 256u) {
        qk_ch = (tid < 128u) ? (kh * D + tid) : (key_dim + kh * D + (tid - 128u));
        qk_s0 = conv_in[qk_ch];
        qk_s1 = conv_in[conv_dim + qk_ch];
        qk_s2 = conv_in[2u * conv_dim + qk_ch];
        qk_w = *(device const float4 *)(conv_w + ulong(qk_ch) * 4ul);
    }
    float v_s0 = 0.0f, v_s1 = 0.0f, v_s2 = 0.0f;
    float4 v_w = float4(0.0f);
    uint v_ch = 0u;
    if (tid < 128u) {
        v_ch = 2u * key_dim + h * D + tid;
        v_s0 = conv_in[v_ch];
        v_s1 = conv_in[conv_dim + v_ch];
        v_s2 = conv_in[2u * conv_dim + v_ch];
        v_w = *(device const float4 *)(conv_w + ulong(v_ch) * 4ul);
    }
    const float dt_h = (tid == 0u) ? ssm_dt[h] : 0.0f;
    const float a_h = (tid == 0u) ? ssm_a[h] : 0.0f;
    const float sn_val = ssm_norm[(sg & 3u) * 32u + lane];

    device float *s_head = state + ulong(h) * 16384ul;
    float4 ls[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        ls[r] = *((device float4 *)(s_head + (r * N_SG + sg) * 128u) + lane);
    }

    threadgroup float tg_q[BT][128];
    threadgroup float tg_k[BT][128];
    threadgroup float tg_v[BT][128];
    threadgroup float tg_y[BT][128];
    threadgroup float tg_red[BT][8];
    threadgroup float tg_ysq[BT][4];
    threadgroup float tg_sc[BT][2];

    const uint nt = args.n_tok;
    for (uint b0 = 0u; b0 < nt; b0 += BT) {
        const uint b_cnt = min(BT, nt - b0);
        for (uint bi = 0u; bi < b_cnt; ++bi) {
            const uint b = b0 + bi;
            device const float *qz_b = qkvz + ulong(b) * ulong(args.qkvz_stride);
            device const float *ba_b = ba + ulong(b) * ulong(2u * n_v);
            if (tid < 256u) {
                const float x3 = qz_b[qk_ch];
                const float raw = evb_silu(dot(float4(qk_s0, qk_s1, qk_s2, x3), qk_w));
                qk_s0 = qk_s1;
                qk_s1 = qk_s2;
                qk_s2 = x3;
                if (tid < 128u) tg_q[bi][tid] = raw;
                else            tg_k[bi][tid - 128u] = raw;
                const float sq = simd_sum(raw * raw);
                if (lane == 0u) tg_red[bi][sg] = sq;
            }
            if (tid < 128u) {
                const float x3 = qz_b[v_ch];
                tg_v[bi][tid] = evb_silu(dot(float4(v_s0, v_s1, v_s2, x3), v_w));
                v_s0 = v_s1;
                v_s1 = v_s2;
                v_s2 = x3;
            }
            if (tid == 0u) {
                tg_sc[bi][0] = evb_sigmoid(ba_b[h]);
                const float xg = ba_b[n_v + h] + dt_h;
                tg_sc[bi][1] = exp(((xg > 20.0f) ? xg : log(1.0f + exp(xg))) * a_h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint bi = 0u; bi < b_cnt; ++bi) {
            const float tq = simd_sum((lane < 4u) ? tg_red[bi][lane] : 0.0f);
            const float tk = simd_sum((lane < 4u) ? tg_red[bi][4u + lane] : 0.0f);
            const float inv_q = 1.0f / sqrt(tq + args.eps);
            const float inv_k = 1.0f / sqrt(tk + args.eps);
            const float beta = tg_sc[bi][0], g_exp = tg_sc[bi][1];
            const float4 k4 = (*(threadgroup const float4 *)(tg_k[bi] + (lane << 2u))) * inv_k;
            const float4 q4 = (*(threadgroup const float4 *)(tg_q[bi] + (lane << 2u))) * inv_q;
            #pragma unroll
            for (uint r = 0u; r < ROWS_PER_SG; ++r) {
                const uint row = r * N_SG + sg;
                float4 cur = ls[r] * g_exp;
                const float s_k = simd_sum(dot(cur, k4));
                const float delta = (tg_v[bi][row] - s_k) * beta;
                cur = fma(k4, delta, cur);
                ls[r] = cur;
                const float y = simd_sum(dot(cur, q4)) * scale;
                if (lane == 0u) tg_y[bi][row] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint bi = sg >> 2u; bi < b_cnt; bi += 4u) {
            const float yv = tg_y[bi][(sg & 3u) * 32u + lane];
            const float ys = simd_sum(yv * yv);
            if (lane == 0u) tg_ysq[bi][sg & 3u] = ys;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint bi = sg >> 2u; bi < b_cnt; bi += 4u) {
            const uint tid128 = (sg & 3u) * 32u + lane;
            const float tot = (tg_ysq[bi][0] + tg_ysq[bi][1]) + (tg_ysq[bi][2] + tg_ysq[bi][3]);
            const float inv = 1.0f / sqrt(tot / 128.0f + args.eps);
            const uint j = h * 128u + tid128;
            const float z = qkvz[ulong(b0 + bi) * ulong(args.qkvz_stride) + 8192u + j];
            gdn_out[ulong(b0 + bi) * 4096ul + j] = (tg_y[bi][tid128] * inv) * sn_val * evb_sigmoid(z);
        }
        if (b0 + BT < nt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 256u && h < n_k) {
        conv_out[qk_ch] = qk_s0;
        conv_out[conv_dim + qk_ch] = qk_s1;
        conv_out[2u * conv_dim + qk_ch] = qk_s2;
    }
    if (tid < 128u) {
        conv_out[v_ch] = v_s0;
        conv_out[conv_dim + v_ch] = v_s1;
        conv_out[2u * conv_dim + v_ch] = v_s2;
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        *((device float4 *)(s_head + (r * N_SG + sg) * 128u) + lane) = ls[r];
    }
}

// ===========================================================================
// Stage 2C-5J: Strictly 0.000e0 bit-exact B=1 HC up_mix (Q4_K)
//   Grid: (ceil(n_embd / 2) = 1024, 1, 1) x (64, 1, 1) | 1 KiB tg_lo SRAM
//   Hoists lo[256] once per TG + 2 sgs/TG (80L: 0.629 -> 0.602 ms, -4.3%).
// ===========================================================================
kernel void kernel_evon_hc_up_mix_q4_k_b1_s64(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    threadgroup float tg_lo[256];
    ((threadgroup float4 *)tg_lo)[tid] = ((device const float4 *)lo)[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint i = tg_id * 2u + sg;
    if (i >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u) return;

    const uint it = lane & 7u;
    const uint iq_b = it >> 2u;
    const uint ir_b = it & 3u;
    const uint s = lane >> 3u;
    const uint y_lane_off = (iq_b << 6u) + (ir_b << 3u);
    const uint qs_lane_off = 16u + (iq_b << 5u) + (ir_b << 3u);
    const uint sc_lane_off = 4u + (iq_b << 1u);

    const uint row = s * args.n_embd + i;
    device const uchar *blk = w_up + ulong(row) * 144ul;
    float2 dm;
    float4 d_vec, m_vec;
    ushort4 q1, q2;
    evb_q4_k_block_unpack(blk, sc_lane_off, qs_lane_off, dm, d_vec, m_vec, q1, q2);

    threadgroup const float *y4 = tg_lo + y_lane_off;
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
    const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), float4(q1 & 0x000Fu));
    const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), float4(q1 & 0x0F00u));
    const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), float4(q1 & 0x00F0u));
    const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), float4(q1 & 0xF000u));
    const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), float4(q2 & 0x000Fu));
    const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), float4(q2 & 0x0F00u));
    const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), float4(q2 & 0x00F0u));
    const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), float4(q2 & 0xF000u));
    const float pos = fma(d_vec.x, fma(a11, 1.0f / 256.0f, a10),
                      fma(d_vec.y, fma(a13, 1.0f / 256.0f, a12),
                      fma(d_vec.z, fma(a21, 1.0f / 256.0f, a20),
                          d_vec.w * fma(a23, 1.0f / 256.0f, a22))));
    const float neg = dot(float4(sy0, sy1, sy2, sy3), m_vec);
    float g_part = fma(dm.x, pos, -dm.y * neg);
    g_part += simd_shuffle_xor(g_part, 4u);
    g_part += simd_shuffle_xor(g_part, 2u);
    g_part += simd_shuffle_xor(g_part, 1u);
    float contrib = (it == 0u) ? (xn[row] * evb_sigmoid(g_part)) : 0.0f;
    const float mixed = simd_sum(contrib);
    if (lane == 0u) {
        mixed_out[i] = mixed * args.inv_hc;
    }
}

// ===========================================================================
// Stage 2C-5M: GDN v6 BT=16 (tg_v->tg_y reuse cuts SRAM 25%, 32=16+16 -> 2
//              chunks instead of 3, parallel simd_sum inv_q/inv_k prepass).
//              Verified 30L B=32: 3.093 -> 2.937 ms (-5.0%), diff_bits=0.
// ===========================================================================
// Stage 2C-5R: Templated snap support (HAS_SNAPS=true drops hoisted regs so
// max_total_threads_per_threadgroup stays 512; verified 30L nt=6/ns=5: -3.7%, diff_bits=0).
template <bool HAS_SNAPS>
kernel void kernel_evon_gdn_conv_ssm_evdn_v6_bt16_t(
        constant EvbGdnConvSsmArgs &args [[buffer(0)]],
        device const float *qkvz         [[buffer(1)]],
        device const float *ba           [[buffer(2)]],
        device const float *conv_in      [[buffer(3)]],
        device float *conv_out           [[buffer(4)]],
        device const float *conv_w       [[buffer(5)]],
        device const float *ssm_dt       [[buffer(6)]],
        device const float *ssm_a        [[buffer(7)]],
        device const float *ssm_norm     [[buffer(8)]],
        device float *state              [[buffer(9)]],
        device float *gdn_out            [[buffer(10)]],
        device float *conv_snap          [[buffer(11)]],
        device float *ssm_snap           [[buffer(12)]],
        uint tg_id [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint BT = 16u;
    constexpr uint N_SG = 16u, ROWS_PER_SG = 8u;
    const uint h = tg_id, n_k = args.n_k_heads, n_v = args.n_v_heads, D = args.head_dim;
    if (h >= n_v || D != 128u) return;

    const uint key_dim = n_k * D, val_dim = n_v * D, conv_dim = 2u * key_dim + val_dim;
    const uint kh = h % n_k;
    const float scale = 1.0f / sqrt(128.0f);

    float qk_s0 = 0.0f, qk_s1 = 0.0f, qk_s2 = 0.0f;
    float4 qk_w = float4(0.0f);
    uint qk_ch = 0u;
    if (tid < 256u) {
        qk_ch = (tid < 128u) ? (kh * D + tid) : (key_dim + kh * D + (tid - 128u));
        qk_s0 = conv_in[qk_ch];
        qk_s1 = conv_in[conv_dim + qk_ch];
        qk_s2 = conv_in[2u * conv_dim + qk_ch];
        if (!HAS_SNAPS) qk_w = *(device const float4 *)(conv_w + ulong(qk_ch) * 4ul);
    }
    float v_s0 = 0.0f, v_s1 = 0.0f, v_s2 = 0.0f;
    float4 v_w = float4(0.0f);
    uint v_ch = 0u;
    if (tid < 128u) {
        v_ch = 2u * key_dim + h * D + tid;
        v_s0 = conv_in[v_ch];
        v_s1 = conv_in[conv_dim + v_ch];
        v_s2 = conv_in[2u * conv_dim + v_ch];
        if (!HAS_SNAPS) v_w = *(device const float4 *)(conv_w + ulong(v_ch) * 4ul);
    }
    const float dt_h = (!HAS_SNAPS && tid == 0u) ? ssm_dt[h] : 0.0f;
    const float a_h = (!HAS_SNAPS && tid == 0u) ? ssm_a[h] : 0.0f;
    const float sn_val = (!HAS_SNAPS) ? ssm_norm[(sg & 3u) * 32u + lane] : 0.0f;

    device float *s_head = state + ulong(h) * 16384ul;
    float4 ls[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        ls[r] = *((device float4 *)(s_head + (r * N_SG + sg) * 128u) + lane);
    }

    threadgroup float tg_q[BT][128];
    threadgroup float tg_k[BT][128];
    threadgroup float tg_v[BT][128];
    threadgroup float tg_red[BT][8];
    threadgroup float tg_inv[BT][2];
    threadgroup float tg_ysq[BT][4];
    threadgroup float tg_sc[BT][2];

    const uint nt = args.n_tok;
    for (uint b0 = 0u; b0 < nt; b0 += BT) {
        const uint b_cnt = min(BT, nt - b0);
        for (uint bi = 0u; bi < b_cnt; ++bi) {
            const uint b = b0 + bi;
            device const float *qz_b = qkvz + ulong(b) * ulong(args.qkvz_stride);
            device const float *ba_b = ba + ulong(b) * ulong(2u * n_v);
            if (tid < 256u) {
                const float x3 = qz_b[qk_ch];
                const float4 cw = HAS_SNAPS ? *(device const float4 *)(conv_w + ulong(qk_ch) * 4ul) : qk_w;
                const float raw = evb_silu(dot(float4(qk_s0, qk_s1, qk_s2, x3), cw));
                qk_s0 = qk_s1;
                qk_s1 = qk_s2;
                qk_s2 = x3;
                if (tid < 128u) tg_q[bi][tid] = raw;
                else            tg_k[bi][tid - 128u] = raw;
                if (HAS_SNAPS && b < args.n_snaps && h < n_k) {
                    device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
                    csp[qk_ch] = qk_s0;
                    csp[conv_dim + qk_ch] = qk_s1;
                    csp[2u * conv_dim + qk_ch] = qk_s2;
                }
                const float sq = simd_sum(raw * raw);
                if (lane == 0u) tg_red[bi][sg] = sq;
            }
            if (tid < 128u) {
                const float x3 = qz_b[v_ch];
                const float4 vw = HAS_SNAPS ? *(device const float4 *)(conv_w + ulong(v_ch) * 4ul) : v_w;
                tg_v[bi][tid] = evb_silu(dot(float4(v_s0, v_s1, v_s2, x3), vw));
                v_s0 = v_s1;
                v_s1 = v_s2;
                v_s2 = x3;
                if (HAS_SNAPS && b < args.n_snaps) {
                    device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
                    csp[v_ch] = v_s0;
                    csp[conv_dim + v_ch] = v_s1;
                    csp[2u * conv_dim + v_ch] = v_s2;
                }
            }
            if (tid == 0u) {
                tg_sc[bi][0] = evb_sigmoid(ba_b[h]);
                const float dt_v = HAS_SNAPS ? ssm_dt[h] : dt_h;
                const float a_v = HAS_SNAPS ? ssm_a[h] : a_h;
                const float xg = ba_b[n_v + h] + dt_v;
                tg_sc[bi][1] = exp(((xg > 20.0f) ? xg : log(1.0f + exp(xg))) * a_v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < b_cnt) {
            const float tq = simd_sum((lane < 4u) ? tg_red[sg][lane] : 0.0f);
            const float tk = simd_sum((lane < 4u) ? tg_red[sg][4u + lane] : 0.0f);
            if (lane == 0u) {
                tg_inv[sg][0] = 1.0f / sqrt(tq + args.eps);
                tg_inv[sg][1] = 1.0f / sqrt(tk + args.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint bi = 0u; bi < b_cnt; ++bi) {
            const uint b = b0 + bi;
            const float inv_q = tg_inv[bi][0], inv_k = tg_inv[bi][1];
            const float beta = tg_sc[bi][0], g_exp = tg_sc[bi][1];
            const float4 k4 = (*(threadgroup const float4 *)(tg_k[bi] + (lane << 2u))) * inv_k;
            const float4 q4 = (*(threadgroup const float4 *)(tg_q[bi] + (lane << 2u))) * inv_q;
            #pragma unroll
            for (uint r = 0u; r < ROWS_PER_SG; ++r) {
                const uint row = r * N_SG + sg;
                float4 cur = ls[r] * g_exp;
                const float s_k = simd_sum(dot(cur, k4));
                const float delta = (tg_v[bi][row] - s_k) * beta;
                cur = fma(k4, delta, cur);
                ls[r] = cur;
                const float y = simd_sum(dot(cur, q4)) * scale;
                if (lane == 0u) tg_v[bi][row] = y;
                if (HAS_SNAPS && b < args.n_snaps) {
                    device float *sp = ssm_snap + ulong(b) * ulong(args.ssm_snap_stride)
                        + ulong(args.layer_ssm_off) + ulong(h) * 16384ul;
                    *((device float4 *)(sp + row * 128u) + lane) = cur;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint bi = sg >> 2u; bi < b_cnt; bi += 4u) {
            const float yv = tg_v[bi][(sg & 3u) * 32u + lane];
            const float ys = simd_sum(yv * yv);
            if (lane == 0u) tg_ysq[bi][sg & 3u] = ys;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint bi = sg >> 2u; bi < b_cnt; bi += 4u) {
            const uint tid128 = (sg & 3u) * 32u + lane;
            const float tot = (tg_ysq[bi][0] + tg_ysq[bi][1]) + (tg_ysq[bi][2] + tg_ysq[bi][3]);
            const float inv = 1.0f / sqrt(tot / 128.0f + args.eps);
            const uint j = h * 128u + tid128;
            const float z = qkvz[ulong(b0 + bi) * ulong(args.qkvz_stride) + 8192u + j];
            const float sn_v = HAS_SNAPS ? ssm_norm[tid128] : sn_val;
            gdn_out[ulong(b0 + bi) * 4096ul + j] = (tg_v[bi][tid128] * inv) * sn_v * evb_sigmoid(z);
        }
        if (b0 + BT < nt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 256u && h < n_k) {
        conv_out[qk_ch] = qk_s0;
        conv_out[conv_dim + qk_ch] = qk_s1;
        conv_out[2u * conv_dim + qk_ch] = qk_s2;
    }
    if (tid < 128u) {
        conv_out[v_ch] = v_s0;
        conv_out[conv_dim + v_ch] = v_s1;
        conv_out[2u * conv_dim + v_ch] = v_s2;
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        *((device float4 *)(s_head + (r * N_SG + sg) * 128u) + lane) = ls[r];
    }
}
template [[host_name("kernel_evon_gdn_conv_ssm_evdn_v6_bt16_t512")]] kernel void kernel_evon_gdn_conv_ssm_evdn_v6_bt16_t<false>(
    constant EvbGdnConvSsmArgs&, device const float*, device const float*, device const float*, device float*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, device float*, uint, uint, uint, uint);
template [[host_name("kernel_evon_gdn_conv_ssm_evdn_v6_bt16_snap_t512")]] kernel void kernel_evon_gdn_conv_ssm_evdn_v6_bt16_t<true>(
    constant EvbGdnConvSsmArgs&, device const float*, device const float*, device const float*, device float*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, device float*, uint, uint, uint, uint);

// ===========================================================================
// Stage 2C-5N: Strictly 0.000e0 Q4_K 16x8_k128 direct-X (8.45 KiB, 3 TGs/core!)
//              for gdn_out/qsa_out (n<=4096, n_tok>=17) and hc_up_mix (80x).
// ===========================================================================
kernel void kernel_evon_mm_q4_k_16x8_k128_b32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 16u;
    if (row_base >= args.n || args.n_tok < 8u) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 144ul;
    threadgroup float tg_w[16u * 132u];
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint wr = tid >> 3u, wc = (tid & 7u) << 2u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;
    const uint max_b0 = args.n_tok - 8u;
    device const float *x_base = x + ulong(min(sg * 8u, max_b0)) * ulong(args.k);

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * 144ul;
        const float2 dm = float2(*(device const half2 *)blk);
        const uchar4 sc0 = *(device const uchar4 *)(blk + 4u);
        const uchar4 sc1 = *(device const uchar4 *)(blk + 8u);
        const uchar4 sc2 = *(device const uchar4 *)(blk + 12u);
        float ds[8], ms[8];
        if (valid_r) {
            ds[0] = dm.x * float(sc0.x & 63u); ms[0] = -dm.y * float(sc1.x & 63u);
            ds[1] = dm.x * float(sc0.y & 63u); ms[1] = -dm.y * float(sc1.y & 63u);
            ds[2] = dm.x * float(sc0.z & 63u); ms[2] = -dm.y * float(sc1.z & 63u);
            ds[3] = dm.x * float(sc0.w & 63u); ms[3] = -dm.y * float(sc1.w & 63u);
            ds[4] = dm.x * float((sc2.x & 15u) | ((sc0.x >> 6u) << 4u)); ms[4] = -dm.y * float((sc2.x >> 4u) | ((sc1.x >> 6u) << 4u));
            ds[5] = dm.x * float((sc2.y & 15u) | ((sc0.y >> 6u) << 4u)); ms[5] = -dm.y * float((sc2.y >> 4u) | ((sc1.y >> 6u) << 4u));
            ds[6] = dm.x * float((sc2.z & 15u) | ((sc0.z >> 6u) << 4u)); ms[6] = -dm.y * float((sc2.z >> 4u) | ((sc1.z >> 6u) << 4u));
            ds[7] = dm.x * float((sc2.w & 15u) | ((sc0.w >> 6u) << 4u)); ms[7] = -dm.y * float((sc2.w >> 4u) | ((sc1.w >> 6u) << 4u));
        }
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            const uint c0 = h * 2u, c1 = h * 2u + 1u;
            threadgroup float4 *da = (threadgroup float4 *)(tg_w + wr * 132u + wc);
            threadgroup float4 *db = da + 16u;
            if (valid_r) {
                const uchar4 qa = *(device const uchar4 *)(blk + 16u + (c0 << 5u) + wc);
                const uchar4 qb = *(device const uchar4 *)(blk + 16u + (c1 << 5u) + wc);
                da[0] = fma(float4(qa & 15u), ds[c0 * 2u], ms[c0 * 2u]);
                da[8] = fma(float4(qa >> 4u), ds[c0 * 2u + 1u], ms[c0 * 2u + 1u]);
                db[0] = fma(float4(qb & 15u), ds[c1 * 2u], ms[c1 * 2u]);
                db[8] = fma(float4(qb >> 4u), ds[c1 * 2u + 1u], ms[c1 * 2u + 1u]);
            } else {
                da[0] = float4(0.0f); da[8] = float4(0.0f);
                db[0] = float4(0.0f); db[8] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint k_base = (ib << 8u) + (h << 7u);
            #pragma unroll
            for (uint ks = 0u; ks < 128u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mx, mw0, mw1;
                simdgroup_load(mx, x_base + k_base + ks, ulong(args.k), ulong2(0), true);
                simdgroup_load(mw0, tg_w + 0u * 132u + ks, 132u);
                simdgroup_load(mw1, tg_w + 8u * 132u + ks, 132u);
                simdgroup_multiply_accumulate(acc0, mw0, mx, acc0);
                simdgroup_multiply_accumulate(acc1, mw1, mx, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc0, tg_w + 0u * 32u + sg * 8u, 32u);
    simdgroup_store(acc1, tg_w + 8u * 32u + sg * 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 5u, bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            const uint sg_id = bb >> 3u, x_src = min(sg_id * 8u, max_b0), col = sg_id * 8u + (bb - x_src);
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[rr * 32u + col];
        }
    }
}

kernel void kernel_evon_hc_up_mix_q4_k_16x8_k128_b32(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 16u;
    if (row_base >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u || args.n_tok < 8u) return;
    threadgroup float tg_w[16u * 132u];
    threadgroup float tg_out[16u * 32u];
    for (uint i = tid; i < 512u; i += 128u) tg_out[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint wr = tid >> 3u, wc = (tid & 7u) << 2u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);
    const uint max_b0 = args.n_tok - 8u, hc_dim = args.n_embd * 4u;
    device const float *x_base = lo + ulong(min(sg * 8u, max_b0)) * 256ul;

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const uchar *blk = w_up + ulong(s * args.n_embd + r_clamped) * 144ul;
        float ds[8], ms[8];
        if (valid_r) {
            const float2 dm = float2(*(device const half2 *)blk);
            const uchar4 sc0 = *(device const uchar4 *)(blk + 4u);
            const uchar4 sc1 = *(device const uchar4 *)(blk + 8u);
            const uchar4 sc2 = *(device const uchar4 *)(blk + 12u);
            ds[0] = dm.x * float(sc0.x & 63u); ms[0] = -dm.y * float(sc1.x & 63u);
            ds[1] = dm.x * float(sc0.y & 63u); ms[1] = -dm.y * float(sc1.y & 63u);
            ds[2] = dm.x * float(sc0.z & 63u); ms[2] = -dm.y * float(sc1.z & 63u);
            ds[3] = dm.x * float(sc0.w & 63u); ms[3] = -dm.y * float(sc1.w & 63u);
            ds[4] = dm.x * float((sc2.x & 15u) | ((sc0.x >> 6u) << 4u)); ms[4] = -dm.y * float((sc2.x >> 4u) | ((sc1.x >> 6u) << 4u));
            ds[5] = dm.x * float((sc2.y & 15u) | ((sc0.y >> 6u) << 4u)); ms[5] = -dm.y * float((sc2.y >> 4u) | ((sc1.y >> 6u) << 4u));
            ds[6] = dm.x * float((sc2.z & 15u) | ((sc0.z >> 6u) << 4u)); ms[6] = -dm.y * float((sc2.z >> 4u) | ((sc1.z >> 6u) << 4u));
            ds[7] = dm.x * float((sc2.w & 15u) | ((sc0.w >> 6u) << 4u)); ms[7] = -dm.y * float((sc2.w >> 4u) | ((sc1.w >> 6u) << 4u));
        }
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            const uint c0 = h * 2u, c1 = h * 2u + 1u;
            threadgroup float4 *da = (threadgroup float4 *)(tg_w + wr * 132u + wc);
            threadgroup float4 *db = da + 16u;
            if (valid_r) {
                const uchar4 qa = *(device const uchar4 *)(blk + 16u + (c0 << 5u) + wc);
                const uchar4 qb = *(device const uchar4 *)(blk + 16u + (c1 << 5u) + wc);
                da[0] = fma(float4(qa & 15u), ds[c0 * 2u], ms[c0 * 2u]);
                da[8] = fma(float4(qa >> 4u), ds[c0 * 2u + 1u], ms[c0 * 2u + 1u]);
                db[0] = fma(float4(qb & 15u), ds[c1 * 2u], ms[c1 * 2u]);
                db[8] = fma(float4(qb >> 4u), ds[c1 * 2u + 1u], ms[c1 * 2u + 1u]);
            } else {
                da[0] = float4(0.0f); da[8] = float4(0.0f);
                db[0] = float4(0.0f); db[8] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint k_base = h << 7u;
            #pragma unroll
            for (uint ks = 0u; ks < 128u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mx, mw0, mw1;
                simdgroup_load(mx, x_base + k_base + ks, 256ul, ulong2(0), true);
                simdgroup_load(mw0, tg_w + 0u * 132u + ks, 132u);
                simdgroup_load(mw1, tg_w + 8u * 132u + ks, 132u);
                simdgroup_multiply_accumulate(acc0, mw0, mx, acc0);
                simdgroup_multiply_accumulate(acc1, mw1, mx, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, tg_w + 0u * 32u + sg * 8u, 32u);
        simdgroup_store(acc1, tg_w + 8u * 32u + sg * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 512u; i += 128u) {
            const uint rr = i >> 5u, bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
                const uint sg_id = bb >> 3u, x_src = min(sg_id * 8u, max_b0), col = sg_id * 8u + (bb - x_src);
                const float xv = xn[ulong(bb) * ulong(hc_dim) + s * args.n_embd + row_base + rr];
                tg_out[i] += xv * evb_sigmoid(tg_w[rr * 32u + col]);
            }
        }
        if (s < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < 512u; i += 128u) {
        const uint rr = i >> 5u, bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            mixed_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = tg_out[i] * args.inv_hc;
        }
    }
}
