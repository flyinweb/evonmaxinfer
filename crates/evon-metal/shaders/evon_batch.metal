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
        if (lane == 0u) tg_red[0] = 1.0f / sqrt(tot / float(n_embd) + args.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = tg_red[0];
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
template <bool WRITE_F16>
kernel void kernel_evon_hc_norm_batch_t(
        constant EvbHcNormArgs &args [[buffer(0)]],
        device const float *res_hc   [[buffer(1)]],
        device const float *w_norm   [[buffer(2)]],
        device float *xn_out         [[buffer(3)]],
        device half *xn_f16_out      [[buffer(4)]],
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
    device half *dst_h = WRITE_F16 ? (xn_f16_out + ulong(b) * ulong(hc_dim) + base) : nullptr;
    const uint n_sg = tpg >> 5u;
    threadgroup float tg_red[32];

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
        if (lane == 0u) tg_red[0] = 1.0f / sqrt(tot / float(n_embd) + args.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_red[0];
    for (uint j = tid; j < n_embd; j += tpg) {
        const float o = (src[j] * inv_rms) * w_norm[base + j];
        dst[j] = o;
        if (WRITE_F16) dst_h[j] = half(o);
    }
}

template [[host_name("kernel_evon_hc_norm_batch")]] kernel void kernel_evon_hc_norm_batch_t<false>(constant EvbHcNormArgs&, device const float*, device const float*, device float*, device half*, uint2, uint2, uint2, uint, uint);
template [[host_name("kernel_evon_hc_norm_h16_batch")]] kernel void kernel_evon_hc_norm_batch_t<true>(constant EvbHcNormArgs&, device const float*, device const float*, device float*, device half*, uint2, uint2, uint2, uint, uint);

template <bool WRITE_F16>
kernel void kernel_evon_hc_post_norm_batch_t(
        constant EvbHcNormArgs &args [[buffer(0)]],
        device float *res_hc         [[buffer(1)]],
        device const float *blk_out  [[buffer(2)]],
        device const float *inj      [[buffer(3)]],
        device const float *w_norm   [[buffer(4)]],
        device float *xn_out         [[buffer(5)]],
        device float *h_out          [[buffer(6)]],
        device half *xn_f16_out      [[buffer(7)]],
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
        if (lane == 0u) tg_red[0] = 1.0f / sqrt(tot / float(n_embd) + args.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_red[0];
    device float *xn_b = xn_out + ulong(b) * ulong(hc_dim) + base;
    device half *xn_hb = WRITE_F16 ? (xn_f16_out + ulong(b) * ulong(hc_dim) + base) : nullptr;
    for (uint j = tid; j < n_embd; j += tpg) {
        const float o = (res_b[j] * inv_rms) * w_norm[base + j];
        xn_b[j] = o;
        if (WRITE_F16) xn_hb[j] = half(o);
    }
}

template [[host_name("kernel_evon_hc_post_norm_batch")]] kernel void kernel_evon_hc_post_norm_batch_t<false>(constant EvbHcNormArgs&, device float*, device const float*, device const float*, device const float*, device float*, device float*, device half*, uint2, uint2, uint2, uint, uint);
template [[host_name("kernel_evon_hc_post_norm_h16_batch")]] kernel void kernel_evon_hc_post_norm_batch_t<true>(constant EvbHcNormArgs&, device float*, device const float*, device const float*, device const float*, device float*, device float*, device half*, uint2, uint2, uint2, uint, uint);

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

// Split-K=4 8x8 hardware MMA HC down (Q8_0, exact FP32, zero threadgroup_barrier in K loop)
// Grid: (ceil(total_n / 8), 1, 1) x (128, 1, 1) | 9 KiB SRAM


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
    if (args.n_tok == 1u) {
        // v0.1.21 (EXP-031-01c): NR0=2 fast-path for n_tok==1 (halves 32 KiB xn reloads,
        // -22.88% 16/16 wins, diff_bits==0, 0 new PSOs).
        const uint row0 = tg_id.x * 2u;
        if (row0 >= total_n) return;
        const bool has_r1 = (row0 + 1u) < total_n;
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
        float a0 = 0.0f, a1 = 0.0f;
        const uint ib_start = sg * 4u + ix;
        if (ib_start < nb) {
            device const uchar *b0 = w + ulong(row0) * row_bytes + ulong(ib_start) * 144ul;
            device const uchar *b1 = w + ulong(has_r1 ? row0 + 1u : row0) * row_bytes + ulong(ib_start) * 144ul;
            for (uint ib = ib_start; ib < nb; ib += 32u) {
                device const float *y4 = xn + (ib << 8u) + y_lane_off;
                float2 dm;
                float4 d_vec, m_vec;
                ushort4 q1, q2;
                evb_q4_k_block_unpack(b0, sc_lane_off, qs_lane_off, dm, d_vec, m_vec, q1, q2);
                a0 += evb_q4_k_dot_x(y4, dm, d_vec, m_vec, q1, q2);
                if (has_r1) {
                    evb_q4_k_block_unpack(b1, sc_lane_off, qs_lane_off, dm, d_vec, m_vec, q1, q2);
                    a1 += evb_q4_k_dot_x(y4, dm, d_vec, m_vec, q1, q2);
                }
                b0 += 32u * 144ul;
                b1 += 32u * 144ul;
            }
        }
        threadgroup float tg_red1[16];
        const float s0 = simd_sum(a0), s1 = simd_sum(a1);
        if (lane == 0u) {
            tg_red1[sg] = s0;
            tg_red1[8u + sg] = s1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float t0 = simd_sum(lane < 8u ? tg_red1[lane] : 0.0f);
            const float t1 = simd_sum(lane < 8u ? tg_red1[8u + lane] : 0.0f);
            if (lane == 0u) {
                const float u0 = t0 * args.inv_hc;
                if (row0 < args.n_lo) lo_out[row0] = evb_silu(u0);
                else inj_out[row0 - args.n_lo] = 2.0f * evb_sigmoid(u0);
                if (has_r1) {
                    const uint r1 = row0 + 1u;
                    const float u1 = t1 * args.inv_hc;
                    if (r1 < args.n_lo) lo_out[r1] = evb_silu(u1);
                    else inj_out[r1 - args.n_lo] = 2.0f * evb_sigmoid(u1);
                }
            }
        }
        return;
    }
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
    } else if (sg_g == args.n_expert + args.n_ff_shexp) {
        // v0.1.21 (EXP-031-01a): decoupled shexp_gate SG (total_sgs = 769, 193 TGs, diff_bits==0).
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
    } else {
        const uint row = sg_g - args.n_expert;
        if (row >= args.n_ff_shexp) return;
        const uint nb = k >> 5u;
        const ulong row_bytes = ulong(nb) * 34ul;
        const uint ix = lane >> 3u;
        const uint x_lane = (lane & 7u) << 2u;
        float ag[BT], au[BT];
        #pragma unroll
        for (uint b = 0u; b < BT; ++b) {
            ag[b] = 0.0f;
            au[b] = 0.0f;
        }
        device const uchar *bg = wg_shexp + ulong(row) * row_bytes + ulong(ix) * 34ul;
        device const uchar *bu = wu_shexp + ulong(row) * row_bytes + ulong(ix) * 34ul;
        for (uint ib = ix; ib < nb; ib += 4u) {
            const float dg = evb_half_load(bg);
            const float du = evb_half_load(bu);
            const float4 qg = float4(char4(*(device const packed_char4 *)(bg + 2u + x_lane))) * dg;
            const float4 qu = float4(char4(*(device const packed_char4 *)(bu + 2u + x_lane))) * du;
            bg += 4u * 34ul;
            bu += 4u * 34ul;
            const uint xo = (ib << 5u) + x_lane;
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < rem) {
                    const float4 xv = *(device const float4 *)(xb + ulong(b) * ulong(k) + xo);
                    ag[b] = fma(dot(qg, xv), 1.0f, ag[b]);
                    au[b] = fma(dot(qu, xv), 1.0f, au[b]);
                }
            }
        }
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
template [[host_name("kernel_evon_ffn_router_shexp_batch_b4")]] kernel void kernel_evon_ffn_router_shexp_batch_t<4u>(constant EvbRouterShexpArgs&, device const float*, device const float*, device const uchar*, device const uchar*, device const float*, device float*, device float*, device float*, uint2, uint, uint);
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
template [[host_name("kernel_evon_ffn_shexp_down_q8_0_batch_b4")]] kernel void kernel_evon_ffn_shexp_down_q8_0_batch_t<4u>(constant EvbRouterShexpArgs&, device const uchar*, device const float*, device const float*, device float*, uint2, uint, uint);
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
    // v0.1.21 (EXP-031-01b): 1 token per tg_id.y (scalar accumulators, max_tg 448->832),
    // decoupled sg_g == n_expert + n_ff_shexp (193 TGs), single-pass x_mixed, exact FMA order.
    const uint sg_g = tg_id.x * 4u + sg;
    const uint b = tg_id.y;
    if (b >= args.n_tok) return;
    const uint k = args.n_embd;
    const uint k4 = k >> 2u;
    device const float *xb = x_mixed + ulong(b) * ulong(k);

    if (sg_g < args.n_expert) {
        device const float4 *wr = (device const float4 *)(w_router + ulong(sg_g) * ulong(k));
        float acc = 0.0f;
        for (uint j = lane; j < k4; j += 32u) {
            const float4 wv = wr[j];
            const float4 xv = *((device const float4 *)xb + j);
            acc = fma(dot(wv, xv), 1.0f, acc);
        }
        const float s = simd_sum(acc);
        if (lane == 0u) router_logits[ulong(b) * ulong(args.n_expert) + sg_g] = s;
    } else if (sg_g == args.n_expert + args.n_ff_shexp) {
        device const float4 *ws = (device const float4 *)w_shexp_gate;
        float gacc = 0.0f;
        for (uint j = lane; j < k4; j += 32u) {
            const float4 wv = ws[j];
            const float4 xv = *((device const float4 *)xb + j);
            gacc = fma(dot(wv, xv), 1.0f, gacc);
        }
        const float g = simd_sum(gacc);
        if (lane == 0u) shexp_gate_out[b] = evb_sigmoid(g);
    } else {
        const uint row = sg_g - args.n_expert;
        if (row >= args.n_ff_shexp) return;
        const uint nb = k >> 8u;
        const ulong row_bytes = ulong(nb) * 144ul;
        const uint ix = lane >> 3u;
        const uint it = lane & 7u;
        const uint iq = it >> 2u;
        const uint ir = it & 3u;
        const uint y_off = (iq << 6u) + (ir << 3u);
        const uint qs_off = 16u + (iq << 5u) + (ir << 3u);
        const uint sc_off = 4u + (iq << 1u);
        device const uchar *bg = wg_shexp + ulong(row) * row_bytes + ulong(ix) * 144ul;
        device const uchar *bu = wu_shexp + ulong(row) * row_bytes + ulong(ix) * 144ul;
        float ag = 0.0f, au = 0.0f;
        for (uint ib = ix; ib < nb; ib += 4u) {
            device const float *y4 = xb + (ib << 8u) + y_off;
            const float4 yl_a = *(device const float4 *)(y4 + 0u),   yl_b = *(device const float4 *)(y4 + 4u);
            const float4 yl_c = *(device const float4 *)(y4 + 32u),  yl_d = *(device const float4 *)(y4 + 36u);
            const float4 yh_a = *(device const float4 *)(y4 + 128u), yh_b = *(device const float4 *)(y4 + 132u);
            const float4 yh_c = *(device const float4 *)(y4 + 160u), yh_d = *(device const float4 *)(y4 + 164u);
            const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
            const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
            const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
            const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);
            const float4 sy = float4(sy0, sy1, sy2, sy3);
            const float4 y10 = float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), y11 = float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w);
            const float4 y12 = float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), y13 = float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w);
            const float4 y20 = float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), y21 = float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w);
            const float4 y22 = float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), y23 = float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w);
            float2 dm;
            float4 dv, mv;
            ushort4 q1, q2;
            evb_q4_k_block_unpack(bg, sc_off, qs_off, dm, dv, mv, q1, q2);
            const float pg = fma(dv.x, fma(dot(y11, float4(q1 & 0x0F00u)), 1.0f / 256.0f, dot(y10, float4(q1 & 0x000Fu))),
                             fma(dv.y, fma(dot(y13, float4(q1 & 0xF000u)), 1.0f / 256.0f, dot(y12, float4(q1 & 0x00F0u))),
                             fma(dv.z, fma(dot(y21, float4(q2 & 0x0F00u)), 1.0f / 256.0f, dot(y20, float4(q2 & 0x000Fu))),
                                 dv.w * fma(dot(y23, float4(q2 & 0xF000u)), 1.0f / 256.0f, dot(y22, float4(q2 & 0x00F0u))))));
            ag = fma(dm.x, pg, fma(-dm.y, dot(sy, mv), ag));
            evb_q4_k_block_unpack(bu, sc_off, qs_off, dm, dv, mv, q1, q2);
            const float pu = fma(dv.x, fma(dot(y11, float4(q1 & 0x0F00u)), 1.0f / 256.0f, dot(y10, float4(q1 & 0x000Fu))),
                             fma(dv.y, fma(dot(y13, float4(q1 & 0xF000u)), 1.0f / 256.0f, dot(y12, float4(q1 & 0x00F0u))),
                             fma(dv.z, fma(dot(y21, float4(q2 & 0x0F00u)), 1.0f / 256.0f, dot(y20, float4(q2 & 0x000Fu))),
                                 dv.w * fma(dot(y23, float4(q2 & 0xF000u)), 1.0f / 256.0f, dot(y22, float4(q2 & 0x00F0u))))));
            au = fma(dm.x, pu, fma(-dm.y, dot(sy, mv), au));
            bg += 4u * 144ul;
            bu += 4u * 144ul;
        }
        const float g = simd_sum(ag), u = simd_sum(au);
        if (lane == 0u) {
            shexp_mid_out[ulong(b) * ulong(args.n_ff_shexp) + row] = evb_silu(g) * u;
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
    // v0.1.21 (EXP-031-01d): NR0=2 + 1 token per tg_id.y (max_tg 512->768, -36.77% 16/16 wins),
    // exact FMA order matching evb_q4_k_row_acc_bt (diff_bits==0 for all n_tok >= 1).
    const uint row0 = (tg_id.x * 4u + sg) * 2u;
    const uint b = tg_id.y;
    if (row0 >= args.n_embd || b >= args.n_tok) return;
    const bool has_r1 = (row0 + 1u) < args.n_embd;
    const uint nb = args.n_ff_shexp >> 8u;
    const ulong row_bytes = ulong(nb) * 144ul;
    const uint ix = lane >> 3u;
    const uint it = lane & 7u;
    const uint iq = it >> 2u;
    const uint ir = it & 3u;
    const uint y_off = (iq << 6u) + (ir << 3u);
    const uint qs_off = 16u + (iq << 5u) + (ir << 3u);
    const uint sc_off = 4u + (iq << 1u);
    device const float *xb = shexp_mid + ulong(b) * ulong(args.n_ff_shexp);
    device const uchar *b0 = wd_shexp + ulong(row0) * row_bytes + ulong(ix) * 144ul;
    device const uchar *b1 = wd_shexp + ulong(has_r1 ? row0 + 1u : row0) * row_bytes + ulong(ix) * 144ul;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float *y4 = xb + (ib << 8u) + y_off;
        const float4 yl_a = *(device const float4 *)(y4 + 0u),   yl_b = *(device const float4 *)(y4 + 4u);
        const float4 yl_c = *(device const float4 *)(y4 + 32u),  yl_d = *(device const float4 *)(y4 + 36u);
        const float4 yh_a = *(device const float4 *)(y4 + 128u), yh_b = *(device const float4 *)(y4 + 132u);
        const float4 yh_c = *(device const float4 *)(y4 + 160u), yh_d = *(device const float4 *)(y4 + 164u);
        const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
        const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
        const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
        const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);
        const float4 sy = float4(sy0, sy1, sy2, sy3);
        const float4 y10 = float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), y11 = float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w);
        const float4 y12 = float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), y13 = float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w);
        const float4 y20 = float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), y21 = float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w);
        const float4 y22 = float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), y23 = float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w);
        float2 dm;
        float4 dv, mv;
        ushort4 q1, q2;
        evb_q4_k_block_unpack(b0, sc_off, qs_off, dm, dv, mv, q1, q2);
        const float p0 = fma(dv.x, fma(dot(y11, float4(q1 & 0x0F00u)), 1.0f / 256.0f, dot(y10, float4(q1 & 0x000Fu))),
                         fma(dv.y, fma(dot(y13, float4(q1 & 0xF000u)), 1.0f / 256.0f, dot(y12, float4(q1 & 0x00F0u))),
                         fma(dv.z, fma(dot(y21, float4(q2 & 0x0F00u)), 1.0f / 256.0f, dot(y20, float4(q2 & 0x000Fu))),
                             dv.w * fma(dot(y23, float4(q2 & 0xF000u)), 1.0f / 256.0f, dot(y22, float4(q2 & 0x00F0u))))));
        a0 = fma(dm.x, p0, fma(-dm.y, dot(sy, mv), a0));
        if (has_r1) {
            evb_q4_k_block_unpack(b1, sc_off, qs_off, dm, dv, mv, q1, q2);
            const float p1 = fma(dv.x, fma(dot(y11, float4(q1 & 0x0F00u)), 1.0f / 256.0f, dot(y10, float4(q1 & 0x000Fu))),
                             fma(dv.y, fma(dot(y13, float4(q1 & 0xF000u)), 1.0f / 256.0f, dot(y12, float4(q1 & 0x00F0u))),
                             fma(dv.z, fma(dot(y21, float4(q2 & 0x0F00u)), 1.0f / 256.0f, dot(y20, float4(q2 & 0x000Fu))),
                                 dv.w * fma(dot(y23, float4(q2 & 0xF000u)), 1.0f / 256.0f, dot(y22, float4(q2 & 0x00F0u))))));
            a1 = fma(dm.x, p1, fma(-dm.y, dot(sy, mv), a1));
        }
        b0 += 4u * 144ul;
        b1 += 4u * 144ul;
    }
    const float s0 = simd_sum(a0), s1 = simd_sum(a1);
    if (lane == 0u) {
        const float g = shexp_gate[b];
        blk_out[ulong(b) * ulong(args.n_embd) + row0] = s0 * g;
        if (has_r1) blk_out[ulong(b) * ulong(args.n_embd) + row0 + 1u] = s1 * g;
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
            if (lane == 0u) tg_red[0] = 1.0f / sqrt(tot / float(n_embd) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = tg_red[0];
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
            if (lane == 0u) tg_red[0] = 1.0f / sqrt(tot / float(hc_dim) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = tg_red[0];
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

// ---------------------------------------------------------------------------
// 13. Optimized Q4_K NR0=2 (B=2, B=3 exact FP32) & MMA kernels (Q4_K/Q5_K B=2..8)
// ---------------------------------------------------------------------------

// Low-register pre-unpacked Q4_K NR0=1 (B=2, B=3 exact FP32, unpacks weights ONCE across BT tokens!)
// Grid: (ceil(n / 4), 1, 1) x (128, 1, 1)


// Low-register two-half Q5_K NR0=1 (B=2, B=3 exact FP32, branchless float4 pre-unpack ONCE across BT tokens!)
// Grid: (ceil(n / 4), 1, 1) x (128, 1, 1)


// High-bandwidth L1-cached Q5_K B=1 NR0=2 (0 KiB SRAM).
// v0.1.18 u16m: native 16-bit ushort4 qh load + bit-merge into ushort4 q1/q2
// halves dot() calls (16 -> 8), eliminates 8 uchar4->float4 converts + 8 muls
// (max_tg 576->640; 333.7 GB/s = 96.3% ceil M2 Max, 118.7 GB/s M1 Pro).
// Uses the exact single-block pos/neg fma tree matching v0.1.17 B=1 and
// kernel_evon_mm_q5_k_l1_nr2_t<BT> (second-half-first) so B=1 and B=2/3 are
// bit-identical (diff_bits == 0) AND preserve B=1 vs B=4 concurrent parity.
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

    const uint b = 2u * iq;
    const ushort hm1_ev = ushort(1u << b),    hm1_od = ushort(hm1_ev << 8u);
    const ushort hm2_ev = ushort(2u << b),    hm2_od = ushort(hm2_ev << 8u);
    const ushort hm3_ev = ushort(0x10u << b), hm3_od = ushort(hm3_ev << 8u);
    const ushort hm4_ev = ushort(0x20u << b), hm4_od = ushort(hm4_ev << 8u);
    const ushort sh1 = ushort(4u - b);
    const ushort sh2_ev = ushort(7u - b), sh2_od = ushort(5u + b);
    const ushort sh4_ev = ushort(3u - b), sh4_od = ushort(9u + b);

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
            const ushort sc16_0 = s0 & kmask1, sc16_1 = s2 & kmask1;
            const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
            const ushort4 q1  = *(device const ushort4 *)(blk + qs_lane_off);
            const ushort4 q2  = *(device const ushort4 *)(blk + qs_lane_off + 64u);
            const ushort4 h16 = *(device const ushort4 *)(blk + qh_lane_off);
            const float a10 = dot(yl_even, float4((q1 & 0x000Fu) | ((h16 & hm1_ev) << sh1)));
            const float a11 = dot(yl_odd,  float4((q1 & 0x0F00u) | ((h16 & hm1_od) << sh1))) * (1.0f / 256.0f);
            const float a12 = dot(ylh_ev,  float4((q1 & 0x00F0u) | ((h16 & hm2_ev) << sh2_ev))) * (1.0f / 16.0f);
            const float a13 = dot(ylh_od,  float4((q1 >> 12u)    | ((h16 & hm2_od) >> sh2_od)));
            const float a20 = dot(yh_even, float4((q2 & 0x000Fu) | ((h16 & hm3_ev) >> b)));
            const float a21 = dot(yh_odd,  float4((q2 & 0x0F00u) | ((h16 & hm3_od) >> b))) * (1.0f / 256.0f);
            const float a22 = dot(yhh_ev,  float4((q2 & 0x00F0u) | ((h16 & hm4_ev) << sh4_ev))) * (1.0f / 16.0f);
            const float a23 = dot(yhh_od,  float4((q2 >> 12u)    | ((h16 & hm4_od) >> sh4_od)));
            const float pos = fma(float(sc16_0 & 0xFFu), a10 + a11,
                              fma(float(sc16_0 >> 8u),   a12 + a13,
                              fma(float(sc16_2 & 0xFFu), a20 + a21,
                                  float(sc16_2 >> 8u) * (a22 + a23))));
            const float neg = fma(sy0, float(sc16_1 & 0xFFu),
                              fma(sy1, float(sc16_1 >> 8u),
                              fma(sy2, float(sc16_3 & 0xFFu),
                                  sy3 * float(sc16_3 >> 8u))));
            acc[r] = fma(dm.x, pos, fma(-dm.y, neg, acc[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && (full || row0 + r < args.n)) {
            y[row0 + r] = s;
        }
    }
}

// 64x8 Q4_K hardware MMA (exact FP32 inputs & accum, K-tile=32 -> 9 KiB SRAM)
// Unpacks all 8 (d, m) pairs ONCE per 256-block & reuses qp[0..3] per sub-block pair!
// Grid: (ceil(n / 64), 1, 1) x (128, 1, 1)

// 64x8 Q5_K hardware MMA (exact FP32 inputs & accum, K-tile=32 -> 9 KiB SRAM)
// Grid: (ceil(n / 64), 1, 1) x (128, 1, 1)

// ---------------------------------------------------------------------------
// 14. Exact-FP32 32-token Hardware MMA Kernels (BATCH_MAX = 32 Prefill!)
//     All <= 8 KiB threadgroup SRAM, zero spills, exact simdgroup_matrix FP32.
// ---------------------------------------------------------------------------

// 32x32 Q4_K hardware MMA: Grid (ceil(n / 32), 1, 1) x (128, 1, 1) | 8 KiB SRAM

// 32x32 Q5_K hardware MMA: Grid (ceil(n / 32), 1, 1) x (128, 1, 1) | 8 KiB SRAM

// 8x32 Q8_0 hardware MMA HC down: Grid (ceil(total_n / 8), 1, 1) x (128, 1, 1) | 5 KiB SRAM
// Each simdgroup owns 8 tokens -> ZERO cross-sg reduction!

// ---------------------------------------------------------------------------
// 15. Stage 2C-3G: b32 Hardware MMA for hc_up_mix, ffn_router_shexp,
//     ffn_shexp_down, plus High-Bandwidth lm_head Q5_K B=1 (NR0=2 + tg_x).
// ---------------------------------------------------------------------------

// 32x32 Q4_K HC up_mix hardware MMA (all 4 streams, exact FP32, 12 KiB SRAM).
// Grid: (ceil(n_embd / 32), 1, 1) x (128, 1, 1)

// Combined F32 router + F32 shexp_gate + Q8_0 shexp gate/up/SiLU (b32 hardware MMA).
// Grid: (ceil(n_expert / 16) + ceil(n_ff_shexp / 16), 1, 1) x (128, 1, 1) | 8 KiB SRAM
// (v0.1.27: pruned unreachable kernel_evon_ffn_shexp_down_q8_0_mma_b32 — Qwen4 n_ff_shexp=512 % 64 == 0.)

// High-bandwidth lm_head Q5_K B=1: tg_x[2048] + NR0=2 rows/simdgroup, uchar4->half4 pre-unpack.
// Grid: (256, 1, 1) x (256, 1, 1) -> 2048 simdgroups total | 8 KiB SRAM

// ===========================================================================
// Stage 2C-4E: tg_x-Tiled NR0=2 Q4_K / Q5_K & 4-Row hc_down Q8_0 (B=2, 3, 4)
// Eliminates L1D thrashing of x[BT * k] across thousands of TGs!
// ===========================================================================

// Grid: (ceil(n / 16), 1, 1) x (256, 1, 1) -> 8 sgs x NR0=2 = 16 rows/TG
// Stages 4 Q4_K superblocks (1024 floats) x BT tokens in threadgroup SRAM.


// Grid: (ceil(n / 16), 1, 1) x (256, 1, 1) -> 8 sgs x NR0=2 = 16 rows/TG


// 4-row/TG split-K Q8_0 HC down with tg_x[BT * 1024] reuse (4x fewer xn reads!).
// Grid: (ceil(total_n / 4), 1, 1) x (256, 1, 1)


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

// ===========================================================================
// Stage 2C-4F: 64x32 Bank-Conflict-Free Hardware-Transpose MMA (B=32)
// Grid: (ceil(n / 64), 1, 1) x (256, 1, 1) -> 4x2 SGs, 16x16 per SG (2x2 accum)
// tg_w[64 * 36] (9.2 KiB) + tg_x[32 * 36] (4.6 KiB) = 13.8 KiB total!
// ===========================================================================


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

// 64x32 Q5_K FP16->FP32 MMA: Grid (ceil(n / 64), 1, 1) x (256, 1, 1) | 8.0 KiB SRAM

// 8x32 Q8_0 FP16->FP32 MMA HC down (K-tile=64, 2x fewer barriers!): Grid (ceil(total_n / 8), 1, 1) x (128, 1, 1) | 5.75 KiB SRAM

// 32x32 Q4_K FP16->FP32 MMA HC up_mix (all 4 streams, 9.0 KiB SRAM).
// Grid: (ceil(n_embd / 32), 1, 1) x (128, 1, 1)

// Combined F32 router + F32 shexp_gate + Q8_0 shexp gate/up/SiLU (FP16->FP32 MMA, 5.0 KiB SRAM).
// Grid: (ceil(n_expert / 16) + ceil(n_ff_shexp / 16), 1, 1) x (128, 1, 1)

// 32x32 Q8_0 shexp_down FP16->FP32 MMA scaled by shexp_gate[b].
// Grid: (ceil(n_embd / 32), 1, 1) x (128, 1, 1) | 5.0 KiB SRAM

// 64x8 Q4_K FP16->FP32 MMA: Grid (ceil(n / 64), 1, 1) x (128, 1, 1) | 5.625 KiB SRAM

// 64x8 Q5_K FP16->FP32 MMA: Grid (ceil(n / 64), 1, 1) x (128, 1, 1) | 5.625 KiB SRAM

// True NR0=2 L1-cached Q5_K for B=2, B=3 (0 KiB SRAM, loads x[b] ONCE across 2 rows!).
// v0.1.18: u16m + half4 weights (max_tg 576 at B=2, 512 at B=3), second-half-first
// single-block pos/neg fma tree -> bit-exact (diff_bits == 0) to kernel_evon_mm_q5_k_l1_nr2_b1
// and frspec while winning 12/12 on BOTH B=2 (-9.97%) and B=3 (-1.61%) on M2 Max and M1 Pro.
// MUST keep if (t < args.n_tok) guarded to avoid Metal 3.2 unroll-hoisting cliff per LAW-032.
// Grid: (ceil(n / 4), 1, 1) x (64, 1, 1)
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

    const uint row0 = (tgpig * 2u + sg) * NR0;
    if (row0 >= args.n) return;
    const bool has_r1 = (row0 + 1u) < args.n;

    const uint nb = args.k >> 8u;
    const ulong row_bytes = ulong(nb) * 176ul;

    const uint ix = lane >> 3u;
    const uint it = lane & 7u;
    const uint iq = it >> 2u;
    const uint ir = it & 3u;

    const uint bb = 2u * iq;
    const ushort hm1_ev = ushort(1u << bb),    hm1_od = ushort(hm1_ev << 8u);
    const ushort hm2_ev = ushort(2u << bb),    hm2_od = ushort(hm2_ev << 8u);
    const ushort hm3_ev = ushort(0x10u << bb), hm3_od = ushort(hm3_ev << 8u);
    const ushort hm4_ev = ushort(0x20u << bb), hm4_od = ushort(hm4_ev << 8u);
    const ushort sh1 = ushort(4u - bb);
    const ushort sh2_ev = ushort(7u - bb), sh2_od = ushort(5u + bb);
    const ushort sh4_ev = ushort(3u - bb), sh4_od = ushort(9u + bb);

    float acc[NR0][BT];
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        #pragma unroll
        for (uint t = 0u; t < BT; ++t) acc[r][t] = 0.0f;
    }

    const uint y_lane_off = (iq << 6u) + (ir << 3u);
    const uint qh_lane_off = 16u + (ir << 3u);
    const uint qs_lane_off = 48u + (iq << 5u) + (ir << 3u);
    const uint sc_lane_off = 4u + (iq << 1u);
    device const uchar *bl0 = w + ulong(row0) * row_bytes + ulong(ix) * 176ul;
    device const uchar *bl1 = w + ulong(has_r1 ? (row0 + 1u) : row0) * row_bytes + ulong(ix) * 176ul;

    for (uint ib = ix; ib < nb; ib += 4u) {
        const uint xo = (ib << 8u) + y_lane_off;
        // v0.1.20 (FRN-019, M1_reg_split): defer dm0/dm1 load and split (ha,hb)/(hc,hd) & (la,lb)/(lc,ld)
        // live ranges -> lifts B=3 max_tg 512->576 (16/16 wins both chips, -14.02% M2 / -4.72% M1, diff_bits==0).
        device const ushort *sc0 = (device const ushort *)(bl0 + sc_lane_off);
        device const ushort *sc1 = (device const ushort *)(bl1 + sc_lane_off);
        const ushort s0_0 = sc0[0], s0_2 = sc0[2], s0_4 = sc0[4];
        const ushort s1_0 = sc1[0], s1_2 = sc1[2], s1_4 = sc1[4];
        const ushort4 h0 = *(device const ushort4 *)(bl0 + qh_lane_off);
        const ushort4 h1 = *(device const ushort4 *)(bl1 + qh_lane_off);

        float pos1[NR0][BT];
        float neg1[NR0][BT];
        // Second half FIRST so first half completes exact b1 single-block pos/neg fma tree!
        {
            const ushort sc0_c = ((s0_4 >> 0u) & kmask2) | ((s0_0 & kmask3) >> 2u);
            const ushort sc0_d = ((s0_4 >> 4u) & kmask2) | ((s0_2 & kmask3) >> 2u);
            const ushort sc1_c = ((s1_4 >> 0u) & kmask2) | ((s1_0 & kmask3) >> 2u);
            const ushort sc1_d = ((s1_4 >> 4u) & kmask2) | ((s1_2 & kmask3) >> 2u);
            const float d0_4 = float(sc0_c & 0xFFu), d0_5 = float(sc0_c >> 8u);
            const float m0_4 = float(sc0_d & 0xFFu), m0_5 = float(sc0_d >> 8u);
            const float d1_4 = float(sc1_c & 0xFFu), d1_5 = float(sc1_c >> 8u);
            const float m1_4 = float(sc1_d & 0xFFu), m1_5 = float(sc1_d >> 8u);
            const ushort4 q0 = *(device const ushort4 *)(bl0 + qs_lane_off + 64u);
            const ushort4 q1 = *(device const ushort4 *)(bl1 + qs_lane_off + 64u);
            const half4 w0e0 = half4((q0 & 0x000Fu) | ((h0 & hm3_ev) >> bb));
            const half4 w0o0 = half4((q0 & 0x0F00u) | ((h0 & hm3_od) >> bb));
            const half4 w0e1 = half4((q0 & 0x00F0u) | ((h0 & hm4_ev) << sh4_ev));
            const half4 w0o1 = half4((q0 >> 12u)    | ((h0 & hm4_od) >> sh4_od));
            const half4 w1e0 = half4((q1 & 0x000Fu) | ((h1 & hm3_ev) >> bb));
            const half4 w1o0 = half4((q1 & 0x0F00u) | ((h1 & hm3_od) >> bb));
            const half4 w1e1 = half4((q1 & 0x00F0u) | ((h1 & hm4_ev) << sh4_ev));
            const half4 w1o1 = half4((q1 >> 12u)    | ((h1 & hm4_od) >> sh4_od));
            #pragma unroll
            for (uint t = 0u; t < BT; ++t) {
                if (t < args.n_tok) {
                    device const float *y4 = x + ulong(t) * ulong(args.k) + xo;
                    float a0, sy2, a1 = 0.0f;
                    {
                        const float4 ha = *(device const float4 *)(y4 + 128u), hb = *(device const float4 *)(y4 + 132u);
                        const float4 he0 = float4(ha.x, ha.z, hb.x, hb.z), ho0 = float4(ha.y, ha.w, hb.y, hb.w);
                        sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
                        a0 = dot(he0, float4(w0e0)) + dot(ho0, float4(w0o0)) * (1.0f / 256.0f);
                        if (has_r1) a1 = dot(he0, float4(w1e0)) + dot(ho0, float4(w1o0)) * (1.0f / 256.0f);
                    }
                    {
                        const float4 hc = *(device const float4 *)(y4 + 160u), hd = *(device const float4 *)(y4 + 164u);
                        const float4 he1 = float4(hc.x, hc.z, hd.x, hd.z), ho1 = float4(hc.y, hc.w, hd.y, hd.w);
                        const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);
                        pos1[0][t] = fma(d0_4, a0, d0_5 * (dot(he1, float4(w0e1)) * (1.0f / 16.0f) + dot(ho1, float4(w0o1))));
                        neg1[0][t] = fma(sy2, m0_4, sy3 * m0_5);
                        if (has_r1) {
                            pos1[1][t] = fma(d1_4, a1, d1_5 * (dot(he1, float4(w1e1)) * (1.0f / 16.0f) + dot(ho1, float4(w1o1))));
                            neg1[1][t] = fma(sy2, m1_4, sy3 * m1_5);
                        }
                    }
                }
            }
        }
        // First half completes exact b1 fma(dm.x, pos, fma(-dm.y, neg, acc))!
        {
            const ushort sc0_a = s0_0 & kmask1, sc0_b = s0_2 & kmask1;
            const ushort sc1_a = s1_0 & kmask1, sc1_b = s1_2 & kmask1;
            const float d0_0 = float(sc0_a & 0xFFu), d0_1 = float(sc0_a >> 8u);
            const float m0_0 = float(sc0_b & 0xFFu), m0_1 = float(sc0_b >> 8u);
            const float d1_0 = float(sc1_a & 0xFFu), d1_1 = float(sc1_a >> 8u);
            const float m1_0 = float(sc1_b & 0xFFu), m1_1 = float(sc1_b >> 8u);
            const ushort4 q0 = *(device const ushort4 *)(bl0 + qs_lane_off);
            const ushort4 q1 = *(device const ushort4 *)(bl1 + qs_lane_off);
            const half4 w0e0 = half4((q0 & 0x000Fu) | ((h0 & hm1_ev) << sh1));
            const half4 w0o0 = half4((q0 & 0x0F00u) | ((h0 & hm1_od) << sh1));
            const half4 w0e1 = half4((q0 & 0x00F0u) | ((h0 & hm2_ev) << sh2_ev));
            const half4 w0o1 = half4((q0 >> 12u)    | ((h0 & hm2_od) >> sh2_od));
            const half4 w1e0 = half4((q1 & 0x000Fu) | ((h1 & hm1_ev) << sh1));
            const half4 w1o0 = half4((q1 & 0x0F00u) | ((h1 & hm1_od) << sh1));
            const half4 w1e1 = half4((q1 & 0x00F0u) | ((h1 & hm2_ev) << sh2_ev));
            const half4 w1o1 = half4((q1 >> 12u)    | ((h1 & hm2_od) >> sh2_od));
            const float2 dm0 = float2(*(device const half2 *)bl0);
            const float2 dm1 = float2(*(device const half2 *)bl1);
            #pragma unroll
            for (uint t = 0u; t < BT; ++t) {
                if (t < args.n_tok) {
                    device const float *y4 = x + ulong(t) * ulong(args.k) + xo;
                    float a0, sy0, a1 = 0.0f;
                    {
                        const float4 la = *(device const float4 *)(y4 + 0u),  lb = *(device const float4 *)(y4 + 4u);
                        const float4 ye0 = float4(la.x, la.z, lb.x, lb.z), yo0 = float4(la.y, la.w, lb.y, lb.w);
                        sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
                        a0 = dot(ye0, float4(w0e0)) + dot(yo0, float4(w0o0)) * (1.0f / 256.0f);
                        if (has_r1) a1 = dot(ye0, float4(w1e0)) + dot(yo0, float4(w1o0)) * (1.0f / 256.0f);
                    }
                    {
                        const float4 lc = *(device const float4 *)(y4 + 32u), ld = *(device const float4 *)(y4 + 36u);
                        const float4 ye1 = float4(lc.x, lc.z, ld.x, ld.z), yo1 = float4(lc.y, lc.w, ld.y, ld.w);
                        const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
                        const float pos0 = fma(d0_0, a0,
                                           fma(d0_1, dot(ye1, float4(w0e1)) * (1.0f / 16.0f) + dot(yo1, float4(w0o1)), pos1[0][t]));
                        const float neg0 = fma(sy0, m0_0, fma(sy1, m0_1, neg1[0][t]));
                        acc[0][t] = fma(dm0.x, pos0, fma(-dm0.y, neg0, acc[0][t]));
                        if (has_r1) {
                            const float posr = fma(d1_0, a1,
                                               fma(d1_1, dot(ye1, float4(w1e1)) * (1.0f / 16.0f) + dot(yo1, float4(w1o1)), pos1[1][t]));
                            const float negr = fma(sy0, m1_0, fma(sy1, m1_1, neg1[1][t]));
                            acc[1][t] = fma(dm1.x, posr, fma(-dm1.y, negr, acc[1][t]));
                        }
                    }
                }
            }
        }
        bl0 += 4u * 176ul;
        bl1 += 4u * 176ul;
    }
    #pragma unroll
    for (uint t = 0u; t < BT; ++t) {
        if (t < args.n_tok) {
            const float s0 = simd_sum(acc[0][t]);
            const float s1 = simd_sum(acc[1][t]);
            if (lane == 0u) {
                y[ulong(t) * ulong(args.n) + row0] = s0;
                if (has_r1) y[ulong(t) * ulong(args.n) + row0 + 1u] = s1;
            }
        }
    }
}

template [[host_name("kernel_evon_mm_q5_k_l1_nr2_b2")]] kernel void kernel_evon_mm_q5_k_l1_nr2_t<2u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_l1_nr2_b3")]] kernel void kernel_evon_mm_q5_k_l1_nr2_t<3u>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint, uint, uint);

// v0.1.1: Q5_K 32x8 k_chunk=64 b8 (128 threads, 4 SGs, 11.5 KiB SRAM, 64 barriers vs 128).
// Bit-exact (diff_bits == 0) to kernel_evon_mm_q5_k_mma32_b8; wins -14.3..-15.5% on qsa_k/v
// and -12.4..-12.6% on qsa_out at n_tok=4..8 (~0.275 ms saved per 40L verify step).
kernel void kernel_evon_mm_q5_k_32x8_k64_b8(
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

    threadgroup float tg_w[32u * 68u];   // 8.5 KiB
    threadgroup float tg_x[64u * 12u];   // 3.0 KiB (11.5 KiB total)

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = tid >> 4u;
    const uint xk = (tid & 15u) << 2u;
    const bool valid_b = xb < args.n_tok;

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
            const uint k_base = (ib << 8u) + (ch << 6u);
            if (valid_b) {
                const float4 xv = *(device const float4 *)(x + ulong(xb) * ulong(args.k) + k_base + xk);
                tg_x[(xk + 0u) * 12u + xb] = xv.x;
                tg_x[(xk + 1u) * 12u + xb] = xv.y;
                tg_x[(xk + 2u) * 12u + xb] = xv.z;
                tg_x[(xk + 3u) * 12u + xb] = xv.w;
            } else {
                tg_x[(xk + 0u) * 12u + xb] = 0.0f;
                tg_x[(xk + 1u) * 12u + xb] = 0.0f;
                tg_x[(xk + 2u) * 12u + xb] = 0.0f;
                tg_x[(xk + 3u) * 12u + xb] = 0.0f;
            }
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
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx;
                simdgroup_load(mw, tg_w + (sg * 8u) * 68u + ks, 68u);
                simdgroup_load(mx, tg_x + ks * 12u, 12u);
                simdgroup_multiply_accumulate(acc, mw, mx, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc, tg_w + (sg * 8u) * 8u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256u; i += 128u) {
        const uint rr = i >> 3u, bb = i & 7u;
        if (bb < args.n_tok && (row_base + rr) < args.n) {
            y[ulong(bb) * ulong(args.n) + row_base + rr] = tg_w[i];
        }
    }
}

// ===========================================================================
// Stage 2C-4H: Exact-FP32 36-Stride Coalesced float4 + Hardware-Transpose MMA
// Zero FP16 input rounding (100% greedy parity!), eliminates scalar bank-
// conflicting tg_x stores across B=8 & B=32, adds hc_up_mix MMA for B=4..8!
// ===========================================================================

// 64x8 Q4_K exact-FP32 hw-transpose MMA: Grid (ceil(n / 64), 1, 1) x (128, 1, 1) | 10.125 KiB SRAM

// 64x8 Q5_K exact-FP32 hw-transpose MMA: Grid (ceil(n / 64), 1, 1) x (128, 1, 1) | 10.125 KiB SRAM

// 32x32 Q4_K exact-FP32 hw-transpose MMA: Grid (ceil(n / 32), 1, 1) x (128, 1, 1) | 9.0 KiB SRAM

// 32x32 Q5_K exact-FP32 hw-transpose MMA: Grid (ceil(n / 32), 1, 1) x (128, 1, 1) | 9.0 KiB SRAM

// 32x8 Q4_K exact-FP32 hw-transpose MMA HC up_mix for B=4..8! (replaces 1.75ms scalar fallback!)
// Grid: (ceil(n_embd / 32), 1, 1) x (128, 1, 1) | 6.625 KiB SRAM


// 32x32 Q4_K exact-FP32 hw-transpose MMA HC up_mix: Grid (ceil(n_embd / 32), 1, 1) x (128, 1, 1) | 13.0 KiB SRAM

// 8x8 Q8_0 exact-FP32 hw-transpose MMA HC down (B=4..8): Grid (ceil(total_n / 8), 1, 1) x (128, 1, 1) | 10.0 KiB SRAM

// 8x32 Q8_0 exact-FP32 hw-transpose MMA HC down (B=32): Grid (ceil(total_n / 8), 1, 1) x (128, 1, 1) | 5.625 KiB SRAM

// Combined F32 router + F32 shexp_gate + Q8_0 shexp gate/up/SiLU (exact-FP32 hw-transpose MMA, 9.0 KiB SRAM).

// 32x32 Q8_0 shexp_down exact-FP32 hw-transpose MMA scaled by shexp_gate[b].
// Grid: (ceil(n_embd / 32), 1, 1) x (128, 1, 1) | 9.0 KiB SRAM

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

// 32x32 Q4_K exact-FP32 2x2 MMA HC up_mix (36-stride non-transposed): Grid(ceil(n_embd/32),1,1) x (128,1,1) | 13.0 KiB SRAM

// 64x32 Q4_K exact-FP32 4x2 MMA (36-stride non-transposed): Grid(ceil(n/64),1,1) x (256,1,1) | 13.5 KiB SRAM


// ===========================================================================
// Stage 2C-4J Workstream C: Exact-FP32 NR0=4 B=1 Q5_K (lm_head) & Q4_K
// Grid: (ceil(n / 16), 1, 1) x (128, 1, 1) — halves x activation loads vs NR0=2!
// ===========================================================================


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




// ===========================================================================
// Stage 2C-4L: Double-Buffered Coalesced-float4 2x2 MMA32 (B>=9) &
// High-Throughput hc_up_mix Q4_K MMA32 (B=4..8)
// Cuts K-tile threadgroup barriers in HALF (128 -> 65!) & replaces 8 scalar
// strided tg_x stores with 2 coalesced float4 vector stores + hw transpose!
// ===========================================================================

// 32x32 Q4_K double-buffered exact-FP32 2x2 MMA: Grid(ceil(n/32),1,1) x (128,1,1) | 18.0 KiB SRAM

// 32x32 Q5_K double-buffered exact-FP32 2x2 MMA: Grid(ceil(n/32),1,1) x (128,1,1) | 18.0 KiB SRAM

// 32x32 Q4_K double-buffered exact-FP32 2x2 MMA HC up_mix: Grid(ceil(n_embd/32),1,1) x (128,1,1) | 22.0 KiB SRAM

// 32x8 Q4_K double-buffered exact-FP32 MMA HC up_mix (B=4..8): Grid(ceil(n_embd/32),1,1) x (128,1,1) | 12.25 KiB SRAM

// ===========================================================================
// Stage 2C-4M: Occupancy-Restored Non-Transposed MMA & Bit-Exact BF16 BT=16/32
// ===========================================================================

// 2D split-K=4 8x8 non-transposed MMA HC down (B=9..32):
// Grid (ceil(total_n / 8), ceil(n_tok / 8), 1) x (128, 1, 1) | 9.0 KiB SRAM | 0 TG barrier in K loop

// 2D split-K=2 8x16 non-transposed MMA HC down (B=9..32):
// Grid (ceil(total_n / 8), ceil(n_tok / 16), 1) x (128, 1, 1) | 7.0 KiB SRAM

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

// 2D 4-row/TG split-K=8 Q8_0 HC down (100% bit-exact to tile_b4 & hc_down_q8_0_b1!):
// Grid (ceil(total_n / 4), ceil(n_tok / 4), 1) x (256, 1, 1) | 16.5 KiB SRAM

// ===========================================================================
// Stage 2C-4N: B=32 Occupancy-Restored Non-Transposed MMA Kernels
// ===========================================================================

// 1A: 2-SG K=64 non-transposed 8x16 MMA HC down (exact ib=0..nb K-order as mma_hw_b32!):
// Grid (ceil(total_n / 8), ceil(n_tok / 16), 1) x (64, 1, 1) | 7.125 KiB SRAM | halves barriers!

// 1B: Contiguous split-K=4 8x32 non-transposed MMA HC down (132 TGs + tiny reduce!):
// part Grid (ceil(total_n / 8), 4, 1) x (128, 1, 1) | 5.75 KiB SRAM

// reduce Grid (ceil(total_n / 8), 1, 1) x (256, 1, 1)

// 2A: 8-row/TG non-transposed MMA router+shexp_gu (96 TGs, 100% bit-exact K-order!):
// Grid (ceil(n_expert / 8) + ceil(n_ff_shexp / 8), 1, 1) x (128, 1, 1) | 6.75 KiB SRAM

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

// 1B: 1-SG K=64 non-transposed 8x8 MMA HC down (132 TGs at B=32, ZERO threadgroup_barrier!)
// Grid (ceil(total_n / 8), ceil(n_tok / 8), 1) x (32, 1, 1) | 5.125 KiB SRAM | exact K-order!

// 1C: Fused Split-K (N_SG=4 contiguous) 8x8 MMA HC down (132 TGs at B=32!)
// v0.1.26 (EXP-036-03): tg_x stride 12->9 (9.00 KiB SRAM, -1.5 KiB, 3 TG/c, TRUE 1-way 32/32 banks!)
// beats sk4_s12 16/16 on both M2 Max (-0.419 ms, -12.24%) and M1 Pro (-1.067 ms, -10.46%) with diff_bits==0!
// ZERO threadgroup_barrier inside K-loop; single threadgroup_barrier at end fuses reduction directly into lo_out/inj_out.
// v0.1.27 (LAW-049): default path uses BT=16 (<4u, 2u>, 66 TGs @ B=32) to avoid 38c single-wave
// starvation (9.00 KiB SRAM, max_tg=1024).
// v0.1.28 (FRN-036): chip-specialized BT=32 (<4u, 4u>, 66 TGs @ B=64) added strictly for M1Pro14c
// at n_tok >= 33 (diff_bits=0/0, -10.96% / -2.023 ms 16/16; M2Max38c keeps BT=16).
template <uint N_SG, uint BT_TILES>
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
    const uint bt = BT_TILES * 8u;
    const uint b_tile0 = tg.y * bt;
    if (row_base >= total_n || b_tile0 >= args.n_tok) return;
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    const uint chunk = nb / N_SG;
    const uint ib_start = sg * chunk;
    const uint ib_end = (sg + 1u == N_SG) ? nb : (ib_start + chunk);

    threadgroup float tg_w[N_SG][8u * 36u];  // 1.125 KiB / SG
    threadgroup float tg_x[N_SG][32u * 9u];  // 1.125 KiB / SG -> 9.00 KiB total (3 TG/c)

    const uint wr = lane >> 2u;         // 0..7
    const uint wc = (lane & 3u) << 3u;  // 0,8,16,24
    const bool valid_r = (row_base + wr) < total_n;
    const uint row = min(row_base + wr, total_n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;

    const uint xb = lane >> 2u;         // 0..7
    const uint xk = (lane & 3u) << 3u;  // 0,8,16,24

    simdgroup_matrix<float, 8, 8> acc[BT_TILES];
    #pragma unroll
    for (uint t = 0u; t < BT_TILES; ++t) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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
        #pragma unroll
        for (uint t = 0u; t < BT_TILES; ++t) {
            const uint b0 = b_tile0 + t * 8u;
            const bool valid_b = (b0 + xb) < args.n_tok;
            if (valid_b) {
                device const float4 *xp4 = (device const float4 *)(xn + ulong(b0 + xb) * ulong(k) + k_base + xk);
                const float4 x0 = xp4[0], x1 = xp4[1];
                my_x[(xk + 0u) * 9u + xb] = x0.x;
                my_x[(xk + 1u) * 9u + xb] = x0.y;
                my_x[(xk + 2u) * 9u + xb] = x0.z;
                my_x[(xk + 3u) * 9u + xb] = x0.w;
                my_x[(xk + 4u) * 9u + xb] = x1.x;
                my_x[(xk + 5u) * 9u + xb] = x1.y;
                my_x[(xk + 6u) * 9u + xb] = x1.z;
                my_x[(xk + 7u) * 9u + xb] = x1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) my_x[(xk + j) * 9u + xb] = 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mw, mx;
                simdgroup_load(mw, my_w + ks, 36u);
                simdgroup_load(mx, my_x + ks * 9u, 9u);
                simdgroup_multiply_accumulate(acc[t], mw, mx, acc[t]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < BT_TILES; ++t) {
        const uint b0 = b_tile0 + t * 8u;
        if (b0 < args.n_tok) {
            const uint rem = min(8u, args.n_tok - b0);
            simdgroup_store(acc[t], my_x, 8u);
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
            if (t + 1u < BT_TILES) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
template [[host_name("kernel_evon_hc_down_q8_0_mma_sk4_fused_b32")]] kernel void kernel_evon_hc_down_q8_0_mma_sk_fused_t<4u, 2u>(constant EvbHcDownArgs&, device const uchar*, device const float*, device float*, device float*, uint2, uint, uint, uint);

// 2A: 32x32 Q4_K K=64 non-transposed 2x2 MMA (halves barriers 128->64, bit-exact K-order!)
// Grid (ceil(n / 32), 1, 1) x (128, 1, 1) | 17.5 KiB SRAM

// 2B: 32x32 Q5_K K=64 non-transposed 2x2 MMA (halves barriers 128->64, bit-exact K-order!)

// 2C: 16x32 Q4_K K=64 non-transposed MMA (128 TGs for gdn_out, halves barriers 256->128!)
// Grid (ceil(n / 16), 1, 1) x (128, 1, 1) | 13.25 KiB SRAM

// 2D: 16x32 Q5_K K=64 non-transposed MMA (128 TGs for qsa_out, halves barriers 256->128!)

// 3: Double-buffered 3-barrier fused GDN conv+ssm+evdn (cuts 6->3 barriers/tok!)
// Grid: (n_v, 1, 1) x (TPG, 1, 1) where TPG in {256, 512, 1024} | ~4.2 KiB SRAM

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
    constexpr uint SGP = (BT <= 3u) ? 2u : 4u;
    const uint row0 = (tg_id.x * SGP + sg) * 2u;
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
            // v0.1.6: BT<=3 uses bit-exact half4 (32->16 GPRs, 576->704 max_tg, diff_bits==0);
            // BT>=4 keeps exact float4 (integer sc*q FP16 fold broke LAW-010 on 8gram loop).
            using w4_t = conditional_t<(BT <= 3u), half4, float4>;
            const w4_t q0e0 = w4_t(q10 & 0x000Fu), q0o0 = w4_t(q10 & 0x0F00u);
            const w4_t q0e1 = w4_t(q10 & 0x00F0u), q0o1 = w4_t(q10 & 0xF000u);
            const w4_t q1e0 = w4_t(q11 & 0x000Fu), q1o0 = w4_t(q11 & 0x0F00u);
            const w4_t q1e1 = w4_t(q11 & 0x00F0u), q1o1 = w4_t(q11 & 0xF000u);
            // v0.1.20 (M3_reg_split): scope (la,lb)/(lc,ld) on BT==2,6 (lifts B=6 max_tg 448->512,
            // 16/16 wins both chips, -7.57% M2 / -5.15% M1; excludes B=3/4 where split hurts or ties).
            constexpr bool SPLIT_REGS = (BT == 2u || BT == 6u);
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    device const float *y4 = x + ulong(b) * ulong(args.k) + xo;
                    if (SPLIT_REGS) {
                        float a0, sy0, a1 = 0.0f;
                        {
                            const float4 la = *(device const float4 *)(y4 + 0u), lb = *(device const float4 *)(y4 + 4u);
                            sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
                            const float4 ye0 = float4(la.x, la.z, lb.x, lb.z), yo0 = float4(la.y, la.w, lb.y, lb.w);
                            a0 = fma(dot(yo0, float4(q0o0)), 1.0f / 256.0f, dot(ye0, float4(q0e0)));
                            if (has_r1) a1 = fma(dot(yo0, float4(q1o0)), 1.0f / 256.0f, dot(ye0, float4(q1e0)));
                        }
                        {
                            const float4 lc = *(device const float4 *)(y4 + 32u), ld = *(device const float4 *)(y4 + 36u);
                            const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
                            const float4 ye1 = float4(lc.x, lc.z, ld.x, ld.z), yo1 = float4(lc.y, lc.w, ld.y, ld.w);
                            const float p0 = fma(dv0.x, a0, dv0.y * fma(dot(yo1, float4(q0o1)), 1.0f / 256.0f, dot(ye1, float4(q0e1))));
                            acc0[b] = fma(d0.x, p0, fma(-d0.y, fma(sy0, mv0.x, sy1 * mv0.y), acc0[b]));
                            if (has_r1) {
                                const float p1 = fma(dv1.x, a1, dv1.y * fma(dot(yo1, float4(q1o1)), 1.0f / 256.0f, dot(ye1, float4(q1e1))));
                                acc1[b] = fma(d1.x, p1, fma(-d1.y, fma(sy0, mv1.x, sy1 * mv1.y), acc1[b]));
                            }
                        }
                    } else {
                        const float4 la = *(device const float4 *)(y4 + 0u), lb = *(device const float4 *)(y4 + 4u);
                        const float4 lc = *(device const float4 *)(y4 + 32u), ld = *(device const float4 *)(y4 + 36u);
                        const float sy0 = (la.x + la.y) + (la.z + la.w) + (lb.x + lb.y) + (lb.z + lb.w);
                        const float sy1 = (lc.x + lc.y) + (lc.z + lc.w) + (ld.x + ld.y) + (ld.z + ld.w);
                        const float4 ye0 = float4(la.x, la.z, lb.x, lb.z), yo0 = float4(la.y, la.w, lb.y, lb.w);
                        const float4 ye1 = float4(lc.x, lc.z, ld.x, ld.z), yo1 = float4(lc.y, lc.w, ld.y, ld.w);
                        const float p0 = fma(dv0.x, fma(dot(yo0, float4(q0o0)), 1.0f / 256.0f, dot(ye0, float4(q0e0))),
                                             dv0.y * fma(dot(yo1, float4(q0o1)), 1.0f / 256.0f, dot(ye1, float4(q0e1))));
                        acc0[b] = fma(d0.x, p0, fma(-d0.y, fma(sy0, mv0.x, sy1 * mv0.y), acc0[b]));
                        if (has_r1) {
                            const float p1 = fma(dv1.x, fma(dot(yo0, float4(q1o0)), 1.0f / 256.0f, dot(ye0, float4(q1e0))),
                                                 dv1.y * fma(dot(yo1, float4(q1o1)), 1.0f / 256.0f, dot(ye1, float4(q1e1))));
                            acc1[b] = fma(d1.x, p1, fma(-d1.y, fma(sy0, mv1.x, sy1 * mv1.y), acc1[b]));
                        }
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
            using w4_t = conditional_t<(BT <= 3u), half4, float4>;
            const w4_t q0e0 = w4_t(q20 & 0x000Fu), q0o0 = w4_t(q20 & 0x0F00u);
            const w4_t q0e1 = w4_t(q20 & 0x00F0u), q0o1 = w4_t(q20 & 0xF000u);
            const w4_t q1e0 = w4_t(q21 & 0x000Fu), q1o0 = w4_t(q21 & 0x0F00u);
            const w4_t q1e1 = w4_t(q21 & 0x00F0u), q1o1 = w4_t(q21 & 0xF000u);
            constexpr bool SPLIT_REGS = (BT == 2u || BT == 6u);
            #pragma unroll
            for (uint b = 0u; b < BT; ++b) {
                if (b < args.n_tok) {
                    device const float *y4 = x + ulong(b) * ulong(args.k) + xo;
                    if (SPLIT_REGS) {
                        float a0, sy2, a1 = 0.0f;
                        {
                            const float4 ha = *(device const float4 *)(y4 + 128u), hb = *(device const float4 *)(y4 + 132u);
                            sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
                            const float4 he0 = float4(ha.x, ha.z, hb.x, hb.z), ho0 = float4(ha.y, ha.w, hb.y, hb.w);
                            a0 = fma(dot(ho0, float4(q0o0)), 1.0f / 256.0f, dot(he0, float4(q0e0)));
                            if (has_r1) a1 = fma(dot(ho0, float4(q1o0)), 1.0f / 256.0f, dot(he0, float4(q1e0)));
                        }
                        {
                            const float4 hc = *(device const float4 *)(y4 + 160u), hd = *(device const float4 *)(y4 + 164u);
                            const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);
                            const float4 he1 = float4(hc.x, hc.z, hd.x, hd.z), ho1 = float4(hc.y, hc.w, hd.y, hd.w);
                            const float p0 = fma(dv0.x, a0, dv0.y * fma(dot(ho1, float4(q0o1)), 1.0f / 256.0f, dot(he1, float4(q0e1))));
                            acc0[b] = fma(d0.x, p0, fma(-d0.y, fma(sy2, mv0.x, sy3 * mv0.y), acc0[b]));
                            if (has_r1) {
                                const float p1 = fma(dv1.x, a1, dv1.y * fma(dot(ho1, float4(q1o1)), 1.0f / 256.0f, dot(he1, float4(q1e1))));
                                acc1[b] = fma(d1.x, p1, fma(-d1.y, fma(sy2, mv1.x, sy3 * mv1.y), acc1[b]));
                            }
                        }
                    } else {
                        const float4 ha = *(device const float4 *)(y4 + 128u), hb = *(device const float4 *)(y4 + 132u);
                        const float4 hc = *(device const float4 *)(y4 + 160u), hd = *(device const float4 *)(y4 + 164u);
                        const float sy2 = (ha.x + ha.y) + (ha.z + ha.w) + (hb.x + hb.y) + (hb.z + hb.w);
                        const float sy3 = (hc.x + hc.y) + (hc.z + hc.w) + (hd.x + hd.y) + (hd.z + hd.w);
                        const float4 he0 = float4(ha.x, ha.z, hb.x, hb.z), ho0 = float4(ha.y, ha.w, hb.y, hb.w);
                        const float4 he1 = float4(hc.x, hc.z, hd.x, hd.z), ho1 = float4(hc.y, hc.w, hd.y, hd.w);
                        const float p0 = fma(dv0.x, fma(dot(ho0, float4(q0o0)), 1.0f / 256.0f, dot(he0, float4(q0e0))),
                                             dv0.y * fma(dot(ho1, float4(q0o1)), 1.0f / 256.0f, dot(he1, float4(q0e1))));
                        acc0[b] = fma(d0.x, p0, fma(-d0.y, fma(sy2, mv0.x, sy3 * mv0.y), acc0[b]));
                        if (has_r1) {
                            const float p1 = fma(dv1.x, fma(dot(ho0, float4(q1o0)), 1.0f / 256.0f, dot(he0, float4(q1e0))),
                                                 dv1.y * fma(dot(ho1, float4(q1o1)), 1.0f / 256.0f, dot(he1, float4(q1e1))));
                            acc1[b] = fma(d1.x, p1, fma(-d1.y, fma(sy2, mv1.x, sy3 * mv1.y), acc1[b]));
                        }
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
    const uint i = tg_id * 2u + sg;
    if (i >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u || args.n_tok != BT) return;
    const uint it = lane & 7u, iq_b = it >> 2u, ir_b = it & 3u, s = lane >> 3u;
    const uint y_lane_off = (iq_b << 6u) + (ir_b << 3u);
    const uint qs_lane_off = 16u + (iq_b << 5u) + (ir_b << 3u);
    const uint sc_lane_off = 4u + (iq_b << 1u);
    const uint row = s * args.n_embd + i;
    device const uchar *blk = w_up + ulong(row) * 144ul;
    float2 dm; float4 d_vec, m_vec; ushort4 q1, q2;
    evb_q4_k_block_unpack(blk, sc_lane_off, qs_lane_off, dm, d_vec, m_vec, q1, q2);
    // v0.1.6: bit-exact half4 pre-unpack; v0.1.16: tpg=64 (SGP=2) + branchless BT loop (704->768 max_tg, db=0!).
    const half4 q10 = half4(q1 & 0x000Fu), q11 = half4(q1 & 0x0F00u);
    const half4 q12 = half4(q1 & 0x00F0u), q13 = half4(q1 & 0xF000u);
    const half4 q20 = half4(q2 & 0x000Fu), q21 = half4(q2 & 0x0F00u);
    const half4 q22 = half4(q2 & 0x00F0u), q23 = half4(q2 & 0xF000u);
    const uint hc_dim = args.n_embd * 4u;
    #pragma unroll
    for (uint b = 0u; b < BT; ++b) {
        device const float *y4 = lo + ulong(b) * 256ul + y_lane_off;
        const float4 yl_a = *(device const float4 *)(y4 + 0u), yl_b = *(device const float4 *)(y4 + 4u);
        const float4 yl_c = *(device const float4 *)(y4 + 32u), yl_d = *(device const float4 *)(y4 + 36u);
        const float4 yh_a = *(device const float4 *)(y4 + 128u), yh_b = *(device const float4 *)(y4 + 132u);
        const float4 yh_c = *(device const float4 *)(y4 + 160u), yh_d = *(device const float4 *)(y4 + 164u);
        const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
        const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
        const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
        const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);
        const float a10 = dot(float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), float4(q10));
        const float a11 = dot(float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w), float4(q11));
        const float a12 = dot(float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), float4(q12));
        const float a13 = dot(float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w), float4(q13));
        const float a20 = dot(float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), float4(q20));
        const float a21 = dot(float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w), float4(q21));
        const float a22 = dot(float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), float4(q22));
        const float a23 = dot(float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w), float4(q23));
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
template [[host_name("kernel_evon_hc_up_mix_q4_k_h_b2")]] kernel void kernel_evon_hc_up_mix_q4_k_h_t<2u>(constant EvbHcUpArgs&, device const uchar*, device const float*, device const float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_up_mix_q4_k_h_b3")]] kernel void kernel_evon_hc_up_mix_q4_k_h_t<3u>(constant EvbHcUpArgs&, device const uchar*, device const float*, device const float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_up_mix_q4_k_h_b4")]] kernel void kernel_evon_hc_up_mix_q4_k_h_t<4u>(constant EvbHcUpArgs&, device const uchar*, device const float*, device const float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_up_mix_q4_k_h_b5")]] kernel void kernel_evon_hc_up_mix_q4_k_h_t<5u>(constant EvbHcUpArgs&, device const uchar*, device const float*, device const float*, device float*, uint, uint, uint);
template [[host_name("kernel_evon_hc_up_mix_q4_k_h_b6")]] kernel void kernel_evon_hc_up_mix_q4_k_h_t<6u>(constant EvbHcUpArgs&, device const uchar*, device const float*, device const float*, device float*, uint, uint, uint);

// ===========================================================================
// Stage 2C-5C: Exact-FP32 (0.000e0 bit-exact) Q4_K 32x32 MMA, NO tg_x staging,
// K_CHUNK=64 (direct hardware-transposed device simdgroup_load, 64 vs 128 TG barriers!).
// ===========================================================================

// ===========================================================================
// Stage 2C-5F:
//   - Q4_K / Q5_K 32x8_k64 MMA (1 device x load -> 4 MMAs, 0.000e0 bit-exact!)
//     gdn_qkvz: 10.517 -> 8.434 ms (-2.083 ms, 1.25x)
//     qsa_q:     2.553 -> 2.330 ms (-0.223 ms, 1.10x)
//   - HC down q8_0 sk4_pad9_bt16 (8x16, 4 contiguous split-K SGs, 9.00 KiB SRAM, diff_bits==0)
//     (v0.1.27: bt16 eliminates bt32 single-wave TG starvation at B=32 while beating bt8 on B=32/64.)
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

// (v0.1.26: pruned kernel_evon_hc_down_q8_0_sg2x2_sk8_b32 — N_SG=8 strided split-K
//  flipped concurrent Test 2 decode parity 3/3->2/3 on M1 Pro; unified onto bit-exact sk4_8x8_pad9!)


// ===========================================================================
// Stage 2C-5G (strictly bit-exact 0.000e0 vs production MMA):
// ===========================================================================
// (v0.1.5: pruned kernel_evon_mm_q4_k_16x8_k64_b8 — mma32_b8 wins -0.118 ms at B=8 cold-30L!)
// ===========================================================================

// ===========================================================================
// v0.1.2: Lossless Greedy FR-Spec Q5_K Draft lm_head + True-ID Argmax Part
// Contiguous prefix [0..n_base) + 16 KiB extra_ids[0..n_extra) (33 ctrl + prompt/output union).
// Non-persistent 2-pass achieves 283.7-298.3 GB/s (81.9%-86.1% ceil) at 32K..64K!
// ===========================================================================
struct EvbFrSpecArgs {
    uint n_base;
    uint n_extra;
    uint k;
    uint n_parts;
};

// v0.1.18 u16m: native 16-bit ushort4 qh load + bit-merge into ushort4 q1/q2 (8 dots vs 16).
// Grid: (ceil(total / 8), 1, 1) x (128, 1, 1)
kernel void kernel_evon_mm_q5_k_frspec_l1_nr2_b1(
        constant EvbFrSpecArgs &args  [[buffer(0)]],
        device const uchar *w         [[buffer(1)]],
        device const float *x         [[buffer(2)]],
        device const uint *extra_ids  [[buffer(3)]],
        device float *y               [[buffer(4)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint NR0 = 2u;
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    const uint total = args.n_base + args.n_extra;
    const uint row0 = (tgpig * 4u + sg) * NR0;
    if (row0 >= total) return;
    const uint nb = args.k >> 8u;
    const ulong rb = ulong(nb) * 176ul;
    const uint ix = lane >> 3u, it = lane & 7u, iq = it >> 2u, ir = it & 3u;
    const uint b = 2u * iq;
    const ushort hm1_ev = ushort(1u << b),    hm1_od = ushort(hm1_ev << 8u);
    const ushort hm2_ev = ushort(2u << b),    hm2_od = ushort(hm2_ev << 8u);
    const ushort hm3_ev = ushort(0x10u << b), hm3_od = ushort(hm3_ev << 8u);
    const ushort hm4_ev = ushort(0x20u << b), hm4_od = ushort(hm4_ev << 8u);
    const ushort sh1 = ushort(4u - b);
    const ushort sh2_ev = ushort(7u - b), sh2_od = ushort(5u + b);
    const ushort sh4_ev = ushort(3u - b), sh4_od = ushort(9u + b);
    const uint y_off = (iq << 6u) + (ir << 3u), qh_off = 16u + (ir << 3u);
    const uint qs_off = 48u + (iq << 5u) + (ir << 3u), sc_off = 4u + (iq << 1u);
    float acc[NR0] = {0.0f, 0.0f};
    device const uchar *blks[NR0];
    bool valid[NR0];
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const uint ixr = row0 + r;
        valid[r] = ixr < total;
        const uint tr = valid[r] ? (ixr < args.n_base ? ixr : extra_ids[ixr - args.n_base]) : 0u;
        blks[r] = w + ulong(tr) * rb + ulong(ix) * 176ul;
    }
    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float *y4 = x + (ib << 8u) + y_off;
        const float4 yl_a = *(device const float4 *)(y4 + 0u), yl_b = *(device const float4 *)(y4 + 4u);
        const float4 yl_c = *(device const float4 *)(y4 + 32u), yl_d = *(device const float4 *)(y4 + 36u);
        const float4 yh_a = *(device const float4 *)(y4 + 128u), yh_b = *(device const float4 *)(y4 + 132u);
        const float4 yh_c = *(device const float4 *)(y4 + 160u), yh_d = *(device const float4 *)(y4 + 164u);
        const float4 yl_even = float4(yl_a.x, yl_a.z, yl_b.x, yl_b.z), yl_odd = float4(yl_a.y, yl_a.w, yl_b.y, yl_b.w);
        const float4 ylh_ev = float4(yl_c.x, yl_c.z, yl_d.x, yl_d.z), ylh_od = float4(yl_c.y, yl_c.w, yl_d.y, yl_d.w);
        const float4 yh_even = float4(yh_a.x, yh_a.z, yh_b.x, yh_b.z), yh_odd = float4(yh_a.y, yh_a.w, yh_b.y, yh_b.w);
        const float4 yhh_ev = float4(yh_c.x, yh_c.z, yh_d.x, yh_d.z), yhh_od = float4(yh_c.y, yh_c.w, yh_d.y, yh_d.w);
        const float sy0 = (yl_a.x + yl_a.y) + (yl_a.z + yl_a.w) + (yl_b.x + yl_b.y) + (yl_b.z + yl_b.w);
        const float sy1 = (yl_c.x + yl_c.y) + (yl_c.z + yl_c.w) + (yl_d.x + yl_d.y) + (yl_d.z + yl_d.w);
        const float sy2 = (yh_a.x + yh_a.y) + (yh_a.z + yh_a.w) + (yh_b.x + yh_b.y) + (yh_b.z + yh_b.w);
        const float sy3 = (yh_c.x + yh_c.y) + (yh_c.z + yh_c.w) + (yh_d.x + yh_d.y) + (yh_d.z + yh_d.w);
        #pragma unroll
        for (uint r = 0u; r < NR0; ++r) {
            if (!valid[r]) continue;
            device const uchar *blk = blks[r]; blks[r] += 704u;
            const float2 dm = float2(*(device const half2 *)blk);
            device const ushort *sc = (device const ushort *)(blk + sc_off);
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
            const ushort sc16_0 = s0 & kmask1, sc16_1 = s2 & kmask1;
            const ushort sc16_2 = ((s4 >> 0u) & kmask2) | ((s0 & kmask3) >> 2u);
            const ushort sc16_3 = ((s4 >> 4u) & kmask2) | ((s2 & kmask3) >> 2u);
            const ushort4 q1  = *(device const ushort4 *)(blk + qs_off);
            const ushort4 q2  = *(device const ushort4 *)(blk + qs_off + 64u);
            const ushort4 h16 = *(device const ushort4 *)(blk + qh_off);
            const float a10 = dot(yl_even, float4((q1 & 0x000Fu) | ((h16 & hm1_ev) << sh1)));
            const float a11 = dot(yl_odd,  float4((q1 & 0x0F00u) | ((h16 & hm1_od) << sh1))) * (1.0f / 256.0f);
            const float a12 = dot(ylh_ev,  float4((q1 & 0x00F0u) | ((h16 & hm2_ev) << sh2_ev))) * (1.0f / 16.0f);
            const float a13 = dot(ylh_od,  float4((q1 >> 12u)    | ((h16 & hm2_od) >> sh2_od)));
            const float a20 = dot(yh_even, float4((q2 & 0x000Fu) | ((h16 & hm3_ev) >> b)));
            const float a21 = dot(yh_odd,  float4((q2 & 0x0F00u) | ((h16 & hm3_od) >> b))) * (1.0f / 256.0f);
            const float a22 = dot(yhh_ev,  float4((q2 & 0x00F0u) | ((h16 & hm4_ev) << sh4_ev))) * (1.0f / 16.0f);
            const float a23 = dot(yhh_od,  float4((q2 >> 12u)    | ((h16 & hm4_od) >> sh4_od)));
            const float pos = fma(float(sc16_0 & 0xFFu), a10 + a11,
                              fma(float(sc16_0 >> 8u),   a12 + a13,
                              fma(float(sc16_2 & 0xFFu), a20 + a21,
                                  float(sc16_2 >> 8u) * (a22 + a23))));
            const float neg = fma(sy0, float(sc16_1 & 0xFFu),
                              fma(sy1, float(sc16_1 >> 8u),
                              fma(sy2, float(sc16_3 & 0xFFu),
                                  sy3 * float(sc16_3 >> 8u))));
            acc[r] = fma(dm.x, pos, fma(-dm.y, neg, acc[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && valid[r]) y[row0 + r] = s;
    }
}

kernel void kernel_evon_argmax_frspec_part(
        constant EvbFrSpecArgs &args  [[buffer(0)]],
        device const float *y         [[buffer(1)]],
        device const uint *extra_ids  [[buffer(2)]],
        device EvbArgmaxPair *part    [[buffer(3)]],
        uint tg   [[threadgroup_position_in_grid]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total = args.n_base + args.n_extra;
    const uint chunk = (total + args.n_parts - 1u) / args.n_parts;
    const uint i0 = tg * chunk, i1 = min(total, i0 + chunk);
    const uint tid = sg * 32u + lane;
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = i0 + tid; i < i1; i += 128u) {
        const float v = y[i];
        const uint tr = (i < args.n_base) ? i : extra_ids[i - args.n_base];
        if (v > bv || (v == bv && tr < bi)) { bv = v; bi = tr; }
    }
    const float gm0 = simd_max(bv);
    const uint gi0 = simd_min((bv == gm0) ? bi : 0xFFFFFFFFu);
    threadgroup float tv[4];
    threadgroup uint ti[4];
    if (lane == 0u) { tv[sg] = gm0; ti[sg] = gi0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = lane < 4u ? tv[lane] : -INFINITY;
        const uint ix = lane < 4u ? ti[lane] : 0xFFFFFFFFu;
        const float gm = simd_max(v);
        const uint gi = simd_min((v == gm) ? ix : 0xFFFFFFFFu);
        if (lane == 0u) part[tg] = EvbArgmaxPair{ gm, gi };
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

    // v0.1.11: Parallelize conv1d across tid 0..383 (q/k 0..255, v 256..383) & ba on tid 384.
    // Frees v_s0..v_s2 + v_w[4] in tid 0..127 (max_tg 512->576), -7.1% @ B=32 (12/12, diff_bits==0).
    float c_s0 = 0.0f, c_s1 = 0.0f, c_s2 = 0.0f;
    float4 c_w = float4(0.0f);
    uint c_ch = 0u;
    if (tid < 384u) {
        if (tid < 128u)      c_ch = kh * D + tid;
        else if (tid < 256u) c_ch = key_dim + kh * D + (tid - 128u);
        else                 c_ch = 2u * key_dim + h * D + (tid - 256u);
        c_s0 = conv_in[c_ch];
        c_s1 = conv_in[conv_dim + c_ch];
        c_s2 = conv_in[2u * conv_dim + c_ch];
        if (!HAS_SNAPS) c_w = *(device const float4 *)(conv_w + ulong(c_ch) * 4ul);
    }
    const float dt_h = (!HAS_SNAPS && tid == 384u) ? ssm_dt[h] : 0.0f;
    const float a_h = (!HAS_SNAPS && tid == 384u) ? ssm_a[h] : 0.0f;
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
            if (tid < 384u) {
                const float x3 = qz_b[c_ch];
                const float4 cw = HAS_SNAPS ? *(device const float4 *)(conv_w + ulong(c_ch) * 4ul) : c_w;
                const float raw = evb_silu(dot(float4(c_s0, c_s1, c_s2, x3), cw));
                c_s0 = c_s1;
                c_s1 = c_s2;
                c_s2 = x3;
                if (tid < 128u) {
                    tg_q[bi][tid] = raw;
                    const float sq = simd_sum(raw * raw);
                    if (lane == 0u) tg_red[bi][sg] = sq;
                } else if (tid < 256u) {
                    tg_k[bi][tid - 128u] = raw;
                    const float sq = simd_sum(raw * raw);
                    if (lane == 0u) tg_red[bi][sg] = sq;
                } else {
                    tg_v[bi][tid - 256u] = raw;
                }
                if (HAS_SNAPS && b < args.n_snaps && (tid >= 256u || h < n_k)) {
                    device float *csp = conv_snap + ulong(b) * ulong(args.conv_snap_stride) + ulong(args.layer_conv_off);
                    csp[c_ch] = c_s0;
                    csp[conv_dim + c_ch] = c_s1;
                    csp[2u * conv_dim + c_ch] = c_s2;
                }
            } else if (tid == 384u) {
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

    if (tid < 384u && (tid >= 256u || h < n_k)) {
        conv_out[c_ch] = c_s0;
        conv_out[conv_dim + c_ch] = c_s1;
        conv_out[2u * conv_dim + c_ch] = c_s2;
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
// Stage 2C-5N: Upgraded in-place to 32x8_k64_reg in v0.1.3 (8.7 KiB = 3 TGs/core, NO tg_out, -22.0% cold-80L, diff_bits==0!)
kernel void kernel_evon_hc_up_mix_q4_k_32x8_k64_reg_b32(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    const uint row_base = tg * 32u;
    if (row_base >= args.n_embd || args.hc_mult != 4u || args.hc_lr != 256u || args.n_tok < 8u) return;
    threadgroup float tg_w[32u * 68u];
    float acc_out[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);
    const uint max_b0 = args.n_tok - 8u, hc_dim = args.n_embd * 4u;
    device const float *x_base = lo + ulong(min(sg * 8u, max_b0)) * 256ul;
    threadgroup float4 *dst0 = (threadgroup float4 *)(tg_w + wr * 68u + wc);
    threadgroup float4 *dst1 = dst0 + 8u;

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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
        uint2 qc = valid_r ? *(device const uint2 *)(blk + 16u + wc) : uint2(0u);
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            if (valid_r) {
                const uchar4 q0 = as_type<uchar4>(qc.x), q1 = as_type<uchar4>(qc.y);
                dst0[0] = fma(float4(q0 & 15u), ds[ch * 2u], ms[ch * 2u]);
                dst0[1] = fma(float4(q1 & 15u), ds[ch * 2u], ms[ch * 2u]);
                dst1[0] = fma(float4(q0 >> 4u), ds[ch * 2u + 1u], ms[ch * 2u + 1u]);
                dst1[1] = fma(float4(q1 >> 4u), ds[ch * 2u + 1u], ms[ch * 2u + 1u]);
            } else {
                dst0[0] = float4(0.0f); dst0[1] = float4(0.0f);
                dst1[0] = float4(0.0f); dst1[1] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ch < 3u && valid_r) qc = *(device const uint2 *)(blk + 16u + ((ch + 1u) << 5u) + wc);
            const uint k_base = ch << 6u;
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mx, mw0, mw1, mw2, mw3;
                simdgroup_load(mx, x_base + k_base + ks, 256ul, ulong2(0), true);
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
        simdgroup_store(acc0, tg_w +  0u * 32u + sg * 8u, 32u);
        simdgroup_store(acc1, tg_w +  8u * 32u + sg * 8u, 32u);
        simdgroup_store(acc2, tg_w + 16u * 32u + sg * 8u, 32u);
        simdgroup_store(acc3, tg_w + 24u * 32u + sg * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint i = j * 128u + tid;
            const uint rr = i >> 5u, bb = i & 31u;
            if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
                const uint sg_id = bb >> 3u, x_src = min(sg_id * 8u, max_b0), col = sg_id * 8u + (bb - x_src);
                const float xv = xn[ulong(bb) * ulong(hc_dim) + s * args.n_embd + row_base + rr];
                acc_out[j] += xv * evb_sigmoid(tg_w[rr * 32u + col]);
            }
        }
        if (s < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint i = j * 128u + tid;
        const uint rr = i >> 5u, bb = i & 31u;
        if (bb < args.n_tok && (row_base + rr) < args.n_embd) {
            mixed_out[ulong(bb) * ulong(args.n_embd) + row_base + rr] = acc_out[j] * args.inv_hc;
        }
    }
}

// ===========================================================================
// v0.1.27 (EXP-037-01, FRN-031): 4-SG x 2 stripes B=64 Dense Q4_K / Q5_K / hc_up
// (tpg=128, tg_w[32*68] = 8.50 KiB, 8 accs/SG, diff_bits==0 vs 2x B=32!).
// Stage-1 16/16 dual-host wins (beat 8-SG on ALL 5 ops on BOTH chips).
// ===========================================================================
template <bool IS_Q5K>
kernel void kernel_evon_mm_k_mma32_32x8_k64_b64_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const float *x    [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint row_base = tg.x * 32u;
    const uint b_base = tg.y * 64u;
    if (row_base >= args.n || b_base >= args.n_tok || args.n_tok < 33u) return;
    const uint nb = args.k >> 8u;
    const ulong bb_sz = IS_Q5K ? 176ul : 144ul;
    const ulong rb = ulong(nb) * bb_sz;
    const uint q_off = IS_Q5K ? 48u : 16u;

    threadgroup float tg_w[32u * 68u]; // 8,704 B (8.50 KiB)
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> bcc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> bcc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> bcc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> bcc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;
    const uint max_b0 = args.n_tok - 8u;
    const uint b_end = min(b_base + 64u, args.n_tok);
    const uint b_id0 = sg, b_id1 = sg + 4u;
    const uint xs0 = min(b_base + b_id0 * 8u, max_b0);
    const uint xs1 = min(b_base + b_id1 * 8u, max_b0);
    device const float *x_base0 = x + ulong(xs0) * ulong(args.k);
    device const float *x_base1 = x + ulong(xs1) * ulong(args.k);

    threadgroup float4 *dst0 = (threadgroup float4 *)(tg_w + wr * 68u + wc);
    threadgroup float4 *dst1 = dst0 + 8u;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * bb_sz;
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
        uint2 hv = uint2(0u);
        if (IS_Q5K && valid_r) hv = *(device const uint2 *)(blk + 16u + wc);
        const uchar4 h0 = as_type<uchar4>(hv.x), h1 = as_type<uchar4>(hv.y);
        uint2 qc = valid_r ? *(device const uint2 *)(blk + q_off + wc) : uint2(0u);
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            if (valid_r) {
                const uchar4 q0 = as_type<uchar4>(qc.x), q1 = as_type<uchar4>(qc.y);
                const float d0 = ds[ch * 2u], m0 = ms[ch * 2u];
                const float d1 = ds[ch * 2u + 1u], m1 = ms[ch * 2u + 1u];
                if (IS_Q5K) {
                    const uint mk0 = 1u << (ch * 2u), mk1 = 1u << (ch * 2u + 1u);
                    dst0[0] = fma(float4(uint4(q0 & 15u) | select(uint4(0u), uint4(16u), (uint4(h0) & mk0) != 0u)), d0, m0);
                    dst0[1] = fma(float4(uint4(q1 & 15u) | select(uint4(0u), uint4(16u), (uint4(h1) & mk0) != 0u)), d0, m0);
                    dst1[0] = fma(float4(uint4(q0 >> 4u) | select(uint4(0u), uint4(16u), (uint4(h0) & mk1) != 0u)), d1, m1);
                    dst1[1] = fma(float4(uint4(q1 >> 4u) | select(uint4(0u), uint4(16u), (uint4(h1) & mk1) != 0u)), d1, m1);
                } else {
                    dst0[0] = fma(float4(q0 & 15u), d0, m0);
                    dst0[1] = fma(float4(q1 & 15u), d0, m0);
                    dst1[0] = fma(float4(q0 >> 4u), d1, m1);
                    dst1[1] = fma(float4(q1 >> 4u), d1, m1);
                }
            } else {
                dst0[0] = float4(0.0f); dst0[1] = float4(0.0f);
                dst1[0] = float4(0.0f); dst1[1] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ch < 3u && valid_r) qc = *(device const uint2 *)(blk + q_off + ((ch + 1u) << 5u) + wc);
            const uint k_base = (ib << 8u) + (ch << 6u);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mx0, mx1, mw0, mw1, mw2, mw3;
                simdgroup_load(mx0, x_base0 + k_base + ks, ulong(args.k), ulong2(0), true);
                simdgroup_load(mx1, x_base1 + k_base + ks, ulong(args.k), ulong2(0), true);
                simdgroup_load(mw0, tg_w +  0u * 68u + ks, 68u);
                simdgroup_load(mw1, tg_w +  8u * 68u + ks, 68u);
                simdgroup_load(mw2, tg_w + 16u * 68u + ks, 68u);
                simdgroup_load(mw3, tg_w + 24u * 68u + ks, 68u);
                simdgroup_multiply_accumulate(acc0, mw0, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw1, mx0, acc1);
                simdgroup_multiply_accumulate(acc2, mw2, mx0, acc2);
                simdgroup_multiply_accumulate(acc3, mw3, mx0, acc3);
                simdgroup_multiply_accumulate(bcc0, mw0, mx1, bcc0);
                simdgroup_multiply_accumulate(bcc1, mw1, mx1, bcc1);
                simdgroup_multiply_accumulate(bcc2, mw2, mx1, bcc2);
                simdgroup_multiply_accumulate(bcc3, mw3, mx1, bcc3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // v0.1.29 (LAW-027): direct thread_elements() epilogue — zero epilogue barriers / stores.
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    const uint a_b0 = xs0 + sg_c, a_b1 = a_b0 + 1u;
    const uint b_b0 = xs1 + sg_c, b_b1 = b_b0 + 1u;
    const bool a_ok0 = (a_b0 >= b_base + b_id0 * 8u) && (a_b0 < b_end);
    const bool a_ok1 = (a_b1 >= b_base + b_id0 * 8u) && (a_b1 < b_end);
    const bool b_ok0 = (b_b0 >= b_base + b_id1 * 8u) && (b_b0 < b_end);
    const bool b_ok1 = (b_b1 >= b_base + b_id1 * 8u) && (b_b1 < b_end);
    const uint gr0 = row_base +  0u + sg_r;
    const uint gr1 = row_base +  8u + sg_r;
    const uint gr2 = row_base + 16u + sg_r;
    const uint gr3 = row_base + 24u + sg_r;
    if (gr0 < args.n) {
        const auto t0 = acc0.thread_elements();
        if (a_ok0) y[ulong(a_b0) * ulong(args.n) + gr0] = t0[0];
        if (a_ok1) y[ulong(a_b1) * ulong(args.n) + gr0] = t0[1];
        const auto u0 = bcc0.thread_elements();
        if (b_ok0) y[ulong(b_b0) * ulong(args.n) + gr0] = u0[0];
        if (b_ok1) y[ulong(b_b1) * ulong(args.n) + gr0] = u0[1];
    }
    if (gr1 < args.n) {
        const auto t1 = acc1.thread_elements();
        if (a_ok0) y[ulong(a_b0) * ulong(args.n) + gr1] = t1[0];
        if (a_ok1) y[ulong(a_b1) * ulong(args.n) + gr1] = t1[1];
        const auto u1 = bcc1.thread_elements();
        if (b_ok0) y[ulong(b_b0) * ulong(args.n) + gr1] = u1[0];
        if (b_ok1) y[ulong(b_b1) * ulong(args.n) + gr1] = u1[1];
    }
    if (gr2 < args.n) {
        const auto t2 = acc2.thread_elements();
        if (a_ok0) y[ulong(a_b0) * ulong(args.n) + gr2] = t2[0];
        if (a_ok1) y[ulong(a_b1) * ulong(args.n) + gr2] = t2[1];
        const auto u2 = bcc2.thread_elements();
        if (b_ok0) y[ulong(b_b0) * ulong(args.n) + gr2] = u2[0];
        if (b_ok1) y[ulong(b_b1) * ulong(args.n) + gr2] = u2[1];
    }
    if (gr3 < args.n) {
        const auto t3 = acc3.thread_elements();
        if (a_ok0) y[ulong(a_b0) * ulong(args.n) + gr3] = t3[0];
        if (a_ok1) y[ulong(a_b1) * ulong(args.n) + gr3] = t3[1];
        const auto u3 = bcc3.thread_elements();
        if (b_ok0) y[ulong(b_b0) * ulong(args.n) + gr3] = u3[0];
        if (b_ok1) y[ulong(b_b1) * ulong(args.n) + gr3] = u3[1];
    }
}
template [[host_name("kernel_evon_mm_q4_k_mma32_32x8_k64_b64")]] kernel void kernel_evon_mm_k_mma32_32x8_k64_b64_t<false>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_mma32_32x8_k64_b64")]] kernel void kernel_evon_mm_k_mma32_32x8_k64_b64_t<true>(constant EvbMmArgs&, device const uchar*, device const float*, device float*, uint2, uint, uint, uint);

kernel void kernel_evon_hc_up_mix_q4_k_32x8_k64_reg_b64(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const float *lo     [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint row_base = tg.x * 32u;
    const uint b_base = tg.y * 64u;
    if (row_base >= args.n_embd || b_base >= args.n_tok || args.hc_mult != 4u || args.hc_lr != 256u || args.n_tok < 33u) return;
    threadgroup float tg_w[32u * 68u]; // 8,704 B (8.50 KiB)
    // v0.1.29 (LAW-027): direct register accumulation — eliminates 560 barriers & 2,560 simdgroup_stores across 80L (640 barriers / 3,200 stores combined with mm_k_mma32).
    float acc_out[2][4][2];
    #pragma unroll
    for (uint s_i = 0u; s_i < 2u; ++s_i)
        #pragma unroll
        for (uint rm = 0u; rm < 4u; ++rm) { acc_out[s_i][rm][0] = 0.0f; acc_out[s_i][rm][1] = 0.0f; }
    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);
    const uint max_b0 = args.n_tok - 8u, hc_dim = args.n_embd * 4u;
    const uint b_end = min(b_base + 64u, args.n_tok);
    const uint b_id0 = sg, b_id1 = sg + 4u;
    const uint xs0 = min(b_base + b_id0 * 8u, max_b0);
    const uint xs1 = min(b_base + b_id1 * 8u, max_b0);
    device const float *x_base0 = lo + ulong(xs0) * 256ul;
    device const float *x_base1 = lo + ulong(xs1) * 256ul;
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    const uint a_b0 = xs0 + sg_c, a_b1 = a_b0 + 1u;
    const uint b_b0 = xs1 + sg_c, b_b1 = b_b0 + 1u;
    const bool a_ok0 = (a_b0 >= b_base + b_id0 * 8u) && (a_b0 < b_end);
    const bool a_ok1 = (a_b1 >= b_base + b_id0 * 8u) && (a_b1 < b_end);
    const bool b_ok0 = (b_b0 >= b_base + b_id1 * 8u) && (b_b0 < b_end);
    const bool b_ok1 = (b_b1 >= b_base + b_id1 * 8u) && (b_b1 < b_end);
    threadgroup float4 *dst0 = (threadgroup float4 *)(tg_w + wr * 68u + wc);
    threadgroup float4 *dst1 = dst0 + 8u;

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc[2][4];
        #pragma unroll
        for (uint s_i = 0u; s_i < 2u; ++s_i)
            #pragma unroll
            for (uint rm = 0u; rm < 4u; ++rm)
                acc[s_i][rm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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
        uint2 qc = valid_r ? *(device const uint2 *)(blk + 16u + wc) : uint2(0u);
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            if (valid_r) {
                const uchar4 q0 = as_type<uchar4>(qc.x), q1 = as_type<uchar4>(qc.y);
                dst0[0] = fma(float4(q0 & 15u), ds[ch * 2u], ms[ch * 2u]);
                dst0[1] = fma(float4(q1 & 15u), ds[ch * 2u], ms[ch * 2u]);
                dst1[0] = fma(float4(q0 >> 4u), ds[ch * 2u + 1u], ms[ch * 2u + 1u]);
                dst1[1] = fma(float4(q1 >> 4u), ds[ch * 2u + 1u], ms[ch * 2u + 1u]);
            } else {
                dst0[0] = float4(0.0f); dst0[1] = float4(0.0f);
                dst1[0] = float4(0.0f); dst1[1] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ch < 3u && valid_r) qc = *(device const uint2 *)(blk + 16u + ((ch + 1u) << 5u) + wc);
            const uint k_base = ch << 6u;
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<float, 8, 8> mx0, mx1, mw0, mw1, mw2, mw3;
                simdgroup_load(mx0, x_base0 + k_base + ks, 256ul, ulong2(0), true);
                simdgroup_load(mx1, x_base1 + k_base + ks, 256ul, ulong2(0), true);
                simdgroup_load(mw0, tg_w +  0u * 68u + ks, 68u);
                simdgroup_load(mw1, tg_w +  8u * 68u + ks, 68u);
                simdgroup_load(mw2, tg_w + 16u * 68u + ks, 68u);
                simdgroup_load(mw3, tg_w + 24u * 68u + ks, 68u);
                simdgroup_multiply_accumulate(acc[0][0], mw0, mx0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], mw1, mx0, acc[0][1]);
                simdgroup_multiply_accumulate(acc[0][2], mw2, mx0, acc[0][2]);
                simdgroup_multiply_accumulate(acc[0][3], mw3, mx0, acc[0][3]);
                simdgroup_multiply_accumulate(acc[1][0], mw0, mx1, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], mw1, mx1, acc[1][1]);
                simdgroup_multiply_accumulate(acc[1][2], mw2, mx1, acc[1][2]);
                simdgroup_multiply_accumulate(acc[1][3], mw3, mx1, acc[1][3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint rm = 0u; rm < 4u; ++rm) {
            const uint gr = row_base + rm * 8u + sg_r;
            if (gr < args.n_embd) {
                const auto t0 = acc[0][rm].thread_elements();
                if (a_ok0) acc_out[0][rm][0] += xn[ulong(a_b0) * ulong(hc_dim) + s * args.n_embd + gr] * evb_sigmoid(t0[0]);
                if (a_ok1) acc_out[0][rm][1] += xn[ulong(a_b1) * ulong(hc_dim) + s * args.n_embd + gr] * evb_sigmoid(t0[1]);
                const auto u0 = acc[1][rm].thread_elements();
                if (b_ok0) acc_out[1][rm][0] += xn[ulong(b_b0) * ulong(hc_dim) + s * args.n_embd + gr] * evb_sigmoid(u0[0]);
                if (b_ok1) acc_out[1][rm][1] += xn[ulong(b_b1) * ulong(hc_dim) + s * args.n_embd + gr] * evb_sigmoid(u0[1]);
            }
        }
    }
    #pragma unroll
    for (uint rm = 0u; rm < 4u; ++rm) {
        const uint gr = row_base + rm * 8u + sg_r;
        if (gr < args.n_embd) {
            if (a_ok0) mixed_out[ulong(a_b0) * ulong(args.n_embd) + gr] = acc_out[0][rm][0] * args.inv_hc;
            if (a_ok1) mixed_out[ulong(a_b1) * ulong(args.n_embd) + gr] = acc_out[0][rm][1] * args.inv_hc;
            if (b_ok0) mixed_out[ulong(b_b0) * ulong(args.n_embd) + gr] = acc_out[1][rm][0] * args.inv_hc;
            if (b_ok1) mixed_out[ulong(b_b1) * ulong(args.n_embd) + gr] = acc_out[1][rm][1] * args.inv_hc;
        }
    }
}

// v0.1.29 (FRN-037, LAW-027): 32x64 4sg2 direct-X Q8_0 shexp_down (8.50 KiB, gy=1, diff_bits==0 vs 16x8_2d_b32).
kernel void kernel_evon_ffn_shexp_down_q8_0_32x64_k64_b64(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const uchar *wd_shexp      [[buffer(1)]],
        device const float *shexp_mid     [[buffer(2)]],
        device const float *shexp_gate    [[buffer(3)]],
        device float *blk_out             [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint row_base = tg.x * 32u;
    const uint b_base = tg.y * 64u;
    if (row_base >= args.n_embd || b_base >= args.n_tok || args.n_tok < 33u) return;
    const uint k = args.n_ff_shexp, nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    const uint max_b0 = args.n_tok - 8u;
    const uint b_end = min(b_base + 64u, args.n_tok);
    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    device const uchar *w_row = wd_shexp + ulong(min(row_base + wr, args.n_embd - 1u)) * rb;
    threadgroup float tg_w[32u * 68u]; // 8,704 B (8.50 KiB)
    const uint sg_m = sg >> 1u, sg_n = sg & 1u;
    simdgroup_matrix<float, 8, 8> acc0[4], acc1[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        acc0[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint ib = 0u; ib < nb; ib += 2u) {
        const uint k_base = ib << 5u;
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            threadgroup float4 *df = (threadgroup float4 *)(tg_w + wr * 68u + sub * 32u + wc);
            if (valid_r) {
                device const uchar *blk = w_row + ulong(ib + sub) * 34ul;
                const float d = evb_half_load(blk);
                df[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
                df[1] = float4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * d;
            } else {
                df[0] = float4(0.0f);
                df[1] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw0, mw1;
            simdgroup_load(mw0, tg_w + (sg_m * 16u + 0u) * 68u + ks, 68u);
            simdgroup_load(mw1, tg_w + (sg_m * 16u + 8u) * 68u + ks, 68u);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                device const float *xb = shexp_mid + ulong(min(b_base + (sg_n * 4u + c) * 8u, max_b0)) * ulong(k);
                simdgroup_matrix<float, 8, 8> mx;
                simdgroup_load(mx, xb + k_base + ks, ulong(k), ulong2(0), true);
                simdgroup_multiply_accumulate(acc0[c], mw0, mx, acc0[c]);
                simdgroup_multiply_accumulate(acc1[c], mw1, mx, acc1[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    const uint gr0 = row_base + sg_m * 16u + sg_r;
    const uint gr1 = gr0 + 8u;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint b_id = sg_n * 4u + c;
        const uint xs = min(b_base + b_id * 8u, max_b0);
        const uint b0_o = xs + sg_c, b1_o = b0_o + 1u;
        const bool ok0 = (b0_o >= b_base + b_id * 8u) && (b0_o < b_end);
        const bool ok1 = (b1_o >= b_base + b_id * 8u) && (b1_o < b_end);
        const float g0 = ok0 ? shexp_gate[b0_o] : 0.0f;
        const float g1 = ok1 ? shexp_gate[b1_o] : 0.0f;
        if (gr0 < args.n_embd) {
            const auto t0 = acc0[c].thread_elements();
            if (ok0) blk_out[ulong(b0_o) * ulong(args.n_embd) + gr0] = t0[0] * g0;
            if (ok1) blk_out[ulong(b1_o) * ulong(args.n_embd) + gr0] = t0[1] * g1;
        }
        if (gr1 < args.n_embd) {
            const auto t1 = acc1[c].thread_elements();
            if (ok0) blk_out[ulong(b0_o) * ulong(args.n_embd) + gr1] = t1[0] * g0;
            if (ok1) blk_out[ulong(b1_o) * ulong(args.n_embd) + gr1] = t1[1] * g1;
        }
    }
}

// v0.1.28 (FRN-036): chip-specialized BT=32 (<4u, 4u>, 9.00 KiB SRAM, max_tg=832) for M1Pro14c B>=33
// (v0.1.31 LAW-057: also enabled on M2Max38c for n_tok >= 65 -> 132 TGs, -1.599 ms / -10.69%, 0 new PSOs).
template [[host_name("kernel_evon_hc_down_q8_0_mma_sk4_bt32_b64")]]
kernel void kernel_evon_hc_down_q8_0_mma_sk_fused_t<4u, 4u>(
    constant EvbHcDownArgs&, device const uchar*, device const float*,
    device float*, device float*, uint2, uint, uint, uint);

// v0.1.31 (FRN-042, LAW-057): Direct-X hc_down Q8_0 BT=16 for M2Max38c (n_tok = 9..=64).
// Eliminates tg_x (9.00 -> 4.50 KiB SRAM, max_tg=1024), cuts SG-private barriers 4->2/ib,
// and reuses tg_w[4][8*36] for contiguous N_SG=4 split-K epilogue (diff_bits == 0).
kernel void kernel_evon_hc_down_q8_0_dx_bt16(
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
    constexpr uint BT_TILES = 2u;
    const uint bt = BT_TILES * 8u;
    const uint b_tile0 = tg.y * bt;
    if (row_base >= total_n || b_tile0 >= args.n_tok || args.n_tok < 9u) return;
    const uint k = args.hc_dim;
    const uint nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    const uint chunk = nb / 4u;
    const uint ib_start = sg * chunk;
    const uint ib_end = (sg == 3u) ? nb : (ib_start + chunk);
    const uint max_b0 = args.n_tok - 8u;
    const uint b_end = min(b_tile0 + bt, args.n_tok);

    threadgroup float tg_w[4u][8u * 36u]; // 4,608 B = 4.50 KiB (reused for epilogue reduction)

    const uint wr = lane >> 2u;         // 0..7
    const uint wc = (lane & 3u) << 3u;  // 0,8,16,24
    const bool valid_r = (row_base + wr) < total_n;
    const uint row = min(row_base + wr, total_n - 1u);
    device const uchar *w_row = w + ulong(row) * rb;
    threadgroup float *my_w = tg_w[sg];
    threadgroup float4 *dw = (threadgroup float4 *)(my_w + wr * 36u + wc);

    simdgroup_matrix<float, 8, 8> acc[BT_TILES];
    #pragma unroll
    for (uint t = 0u; t < BT_TILES; ++t) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = ib_start; ib < ib_end; ++ib) {
        if (valid_r) {
            device const uchar *blk = w_row + ulong(ib) * 34ul;
            const float d = evb_half_load(blk);
            dw[0] = float4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * d;
            dw[1] = float4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * d;
        } else {
            dw[0] = float4(0.0f);
            dw[1] = float4(0.0f);
        }
        // SG-private tg_w[sg] slice only (4 -> 2 barriers/ib vs tg_x baseline).
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint k_base = ib << 5u;
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<float, 8, 8> mw;
            simdgroup_load(mw, my_w + ks, 36u);
            #pragma unroll
            for (uint t = 0u; t < BT_TILES; ++t) {
                const uint xs = min(b_tile0 + t * 8u, max_b0);
                simdgroup_matrix<float, 8, 8> mx;
                simdgroup_load(mx, xn + ulong(xs) * ulong(k) + k_base + ks, ulong(k), ulong2(0), true);
                simdgroup_multiply_accumulate(acc[t], mw, mx, acc[t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint t = 0u; t < BT_TILES; ++t) {
        const uint b0 = b_tile0 + t * 8u;
        if (b0 < b_end) {
            const uint xs = min(b0, max_b0);
            simdgroup_store(acc[t], my_w, 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                const uint rr = tid >> 3u;
                const uint bb = tid & 7u;
                const uint out_r = row_base + rr;
                const uint out_b = xs + bb;
                if (out_b >= b0 && out_b < b_end && out_r < total_n) {
                    const float tot = ((tg_w[0][tid] + tg_w[1][tid]) + tg_w[2][tid]) + tg_w[3][tid];
                    const float u = tot * args.inv_hc;
                    if (out_r < args.n_lo) {
                        lo_out[ulong(out_b) * ulong(args.n_lo) + out_r] = evb_silu(u);
                    } else {
                        inj_out[ulong(out_b) * ulong(args.hc_mult) + (out_r - args.n_lo)] = 2.0f * evb_sigmoid(u);
                    }
                }
            }
            if (t + 1u < BT_TILES) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ===========================================================================
// v0.1.36 Stage-3c/3k (FRN-050): Direct-X half8x8 -> float8x8 dense Q4_K/Q5_K
//   - 32x64  (tpg=128, 4.25 KiB, 4x1 SGs, S_CNT=2)
//   - 32x128 (tpg=128, 4.25 KiB, 4x1 SGs, S_CNT=4, 2x weight reuse)
//   - 64x128 (tpg=256, 8.50 KiB, 2N x 4B SGs, S_CNT=4, 2x weight & 2x x reuse)
//   - Reads pre-cast device const half *x directly from L1 (zero tg_x SRAM).
// ===========================================================================
template <bool IS_Q5K, uint N_TILE, uint BT>
kernel void kernel_evon_mm_k_h16_tiled_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const half *x     [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint S_CNT = BT / 32u;
    const uint row_base = tg.x * N_TILE;
    const uint b_base = tg.y * BT;
    if (row_base >= args.n || b_base >= args.n_tok || args.n_tok < 8u) return;
    const uint k = args.k;
    const uint nb = k >> 8u;
    const ulong bb_sz = IS_Q5K ? 176ul : 144ul;
    const ulong rb = ulong(nb) * bb_sz;
    const uint q_off = IS_Q5K ? 48u : 16u;

    threadgroup half tg_w[N_TILE * 68u]; // 4.25 KiB (N=32) or 8.50 KiB (N=64)
    simdgroup_matrix<float, 8, 8> acc[S_CNT][4];
    #pragma unroll
    for (uint s_i = 0u; s_i < S_CNT; ++s_i)
        #pragma unroll
        for (uint rm = 0u; rm < 4u; ++rm)
            acc[s_i][rm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const uint sg_n = (N_TILE == 64u) ? (sg >> 2u) : 0u;
    const uint sg_b = sg & 3u;
    const uint n_off = sg_n * 32u;
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;
    const uint max_b0 = args.n_tok - 8u;
    const uint b_end = min(b_base + BT, args.n_tok);
    uint xs[S_CNT];
    device const half *x_base[S_CNT];
    #pragma unroll
    for (uint s_i = 0u; s_i < S_CNT; ++s_i) {
        const uint b_id = sg_b + s_i * 4u;
        xs[s_i] = min(b_base + b_id * 8u, max_b0);
        x_base[s_i] = x + ulong(xs[s_i]) * ulong(k);
    }

    threadgroup half4 *dst0 = (threadgroup half4 *)(tg_w + wr * 68u + wc);
    threadgroup half4 *dst1 = dst0 + 8u;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * bb_sz;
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
        uint2 hv = (IS_Q5K && valid_r) ? *(device const uint2 *)(blk + 16u + wc) : uint2(0u);
        const uchar4 h0 = as_type<uchar4>(hv.x), h1 = as_type<uchar4>(hv.y);
        uint2 qc = valid_r ? *(device const uint2 *)(blk + q_off + wc) : uint2(0u);
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            if (valid_r) {
                const uchar4 q0 = as_type<uchar4>(qc.x), q1 = as_type<uchar4>(qc.y);
                const half d0h = half(ds[ch * 2u]), m0h = half(ms[ch * 2u]);
                const half d1h = half(ds[ch * 2u + 1u]), m1h = half(ms[ch * 2u + 1u]);
                if (IS_Q5K) {
                    const uint mk0 = 1u << (ch * 2u), mk1 = 1u << (ch * 2u + 1u);
                    dst0[0] = fma(half4(uint4(q0 & 15u) | select(uint4(0u), uint4(16u), (uint4(h0) & mk0) != 0u)), d0h, m0h);
                    dst0[1] = fma(half4(uint4(q1 & 15u) | select(uint4(0u), uint4(16u), (uint4(h1) & mk0) != 0u)), d0h, m0h);
                    dst1[0] = fma(half4(uint4(q0 >> 4u) | select(uint4(0u), uint4(16u), (uint4(h0) & mk1) != 0u)), d1h, m1h);
                    dst1[1] = fma(half4(uint4(q1 >> 4u) | select(uint4(0u), uint4(16u), (uint4(h1) & mk1) != 0u)), d1h, m1h);
                } else {
                    dst0[0] = fma(half4(q0 & 15u), d0h, m0h);
                    dst0[1] = fma(half4(q1 & 15u), d0h, m0h);
                    dst1[0] = fma(half4(q0 >> 4u), d1h, m1h);
                    dst1[1] = fma(half4(q1 >> 4u), d1h, m1h);
                }
            } else {
                dst0[0] = half4(0.0h); dst0[1] = half4(0.0h);
                dst1[0] = half4(0.0h); dst1[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ch < 3u && valid_r) qc = *(device const uint2 *)(blk + q_off + ((ch + 1u) << 5u) + wc);
            const uint k_base = (ib << 8u) + (ch << 6u);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> mw0, mw1, mw2, mw3;
                simdgroup_load(mw0, tg_w + (n_off +  0u) * 68u + ks, 68u);
                simdgroup_load(mw1, tg_w + (n_off +  8u) * 68u + ks, 68u);
                simdgroup_load(mw2, tg_w + (n_off + 16u) * 68u + ks, 68u);
                simdgroup_load(mw3, tg_w + (n_off + 24u) * 68u + ks, 68u);
                #pragma unroll
                for (uint s_i = 0u; s_i < S_CNT; ++s_i) {
                    simdgroup_matrix<half, 8, 8> mx;
                    simdgroup_load(mx, x_base[s_i] + k_base + ks, ulong(k), ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[s_i][0], mw0, mx, acc[s_i][0]);
                    simdgroup_multiply_accumulate(acc[s_i][1], mw1, mx, acc[s_i][1]);
                    simdgroup_multiply_accumulate(acc[s_i][2], mw2, mx, acc[s_i][2]);
                    simdgroup_multiply_accumulate(acc[s_i][3], mw3, mx, acc[s_i][3]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    #pragma unroll
    for (uint s_i = 0u; s_i < S_CNT; ++s_i) {
        const uint b_id = sg_b + s_i * 4u;
        const uint b0 = xs[s_i] + sg_c, b1 = b0 + 1u;
        const bool ok0 = (b0 >= b_base + b_id * 8u) && (b0 < b_end);
        const bool ok1 = (b1 >= b_base + b_id * 8u) && (b1 < b_end);
        #pragma unroll
        for (uint rm = 0u; rm < 4u; ++rm) {
            const uint gr = row_base + n_off + rm * 8u + sg_r;
            if (gr < args.n) {
                const auto t = acc[s_i][rm].thread_elements();
                if (ok0) y[ulong(b0) * ulong(args.n) + gr] = t[0];
                if (ok1) y[ulong(b1) * ulong(args.n) + gr] = t[1];
            }
        }
    }
}
template [[host_name("kernel_evon_mm_q4_k_h16_32x64")]]  kernel void kernel_evon_mm_k_h16_tiled_t<false, 32u, 64u>(constant EvbMmArgs&, device const uchar*, device const half*, device float*, uint2, uint, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_h16_32x64")]]  kernel void kernel_evon_mm_k_h16_tiled_t<true,  32u, 64u>(constant EvbMmArgs&, device const uchar*, device const half*, device float*, uint2, uint, uint, uint);
template [[host_name("kernel_evon_mm_q4_k_h16_32x128")]] kernel void kernel_evon_mm_k_h16_tiled_t<false, 32u, 128u>(constant EvbMmArgs&, device const uchar*, device const half*, device float*, uint2, uint, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_h16_32x128")]] kernel void kernel_evon_mm_k_h16_tiled_t<true,  32u, 128u>(constant EvbMmArgs&, device const uchar*, device const half*, device float*, uint2, uint, uint, uint);

kernel void kernel_evon_mm_q8_0_h16_32x64(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const half *x     [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint row_base = tg.x * 32u;
    const uint b_base = tg.y * 64u;
    if (row_base >= args.n || b_base >= args.n_tok || args.n_tok < 8u) return;
    const uint k = args.k, nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    threadgroup half tg_w[32u * 68u]; // 4.25 KiB
    simdgroup_matrix<float, 8, 8> acc[2][4];
    #pragma unroll
    for (uint s_i = 0u; s_i < 2u; ++s_i)
        #pragma unroll
        for (uint rm = 0u; rm < 4u; ++rm)
            acc[s_i][rm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(min(row_base + wr, args.n - 1u)) * rb;
    const uint max_b0 = args.n_tok - 8u;
    const uint b_end = min(b_base + 64u, args.n_tok);
    uint xs[2];
    device const half *x_base[2];
    #pragma unroll
    for (uint s_i = 0u; s_i < 2u; ++s_i) {
        const uint b_id = sg + s_i * 4u;
        xs[s_i] = min(b_base + b_id * 8u, max_b0);
        x_base[s_i] = x + ulong(xs[s_i]) * ulong(k);
    }

    for (uint ib = 0u; ib < nb; ib += 2u) {
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            threadgroup half4 *df = (threadgroup half4 *)(tg_w + wr * 68u + sub * 32u + wc);
            if (valid_r) {
                device const uchar *blk = w_row + ulong(ib + sub) * 34ul;
                const half dh = half(evb_half_load(blk));
                df[0] = half4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * dh;
                df[1] = half4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * dh;
            } else {
                df[0] = half4(0.0h); df[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k_base = ib << 5u;
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> mw0, mw1, mw2, mw3;
            simdgroup_load(mw0, tg_w +  0u * 68u + ks, 68u);
            simdgroup_load(mw1, tg_w +  8u * 68u + ks, 68u);
            simdgroup_load(mw2, tg_w + 16u * 68u + ks, 68u);
            simdgroup_load(mw3, tg_w + 24u * 68u + ks, 68u);
            #pragma unroll
            for (uint s_i = 0u; s_i < 2u; ++s_i) {
                simdgroup_matrix<half, 8, 8> mx;
                simdgroup_load(mx, x_base[s_i] + k_base + ks, ulong(k), ulong2(0), true);
                simdgroup_multiply_accumulate(acc[s_i][0], mw0, mx, acc[s_i][0]);
                simdgroup_multiply_accumulate(acc[s_i][1], mw1, mx, acc[s_i][1]);
                simdgroup_multiply_accumulate(acc[s_i][2], mw2, mx, acc[s_i][2]);
                simdgroup_multiply_accumulate(acc[s_i][3], mw3, mx, acc[s_i][3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    #pragma unroll
    for (uint s_i = 0u; s_i < 2u; ++s_i) {
        const uint b_id = sg + s_i * 4u;
        const uint b0 = xs[s_i] + sg_c, b1 = b0 + 1u;
        const bool ok0 = (b0 >= b_base + b_id * 8u) && (b0 < b_end);
        const bool ok1 = (b1 >= b_base + b_id * 8u) && (b1 < b_end);
        #pragma unroll
        for (uint rm = 0u; rm < 4u; ++rm) {
            const uint gr = row_base + rm * 8u + sg_r;
            if (gr < args.n) {
                const auto t = acc[s_i][rm].thread_elements();
                if (ok0) y[ulong(b0) * ulong(args.n) + gr] = t[0];
                if (ok1) y[ulong(b1) * ulong(args.n) + gr] = t[1];
            }
        }
    }
}

kernel void kernel_evon_hc_down_q8_0_h16_32x64(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const half *xn_f16    [[buffer(2)]],
        device half *lo_f16_out      [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg.x * 32u;
    const uint b_base = tg.y * 64u;
    if (row_base >= total_n || b_base >= args.n_tok || args.n_tok < 8u) return;
    const uint k = args.hc_dim, nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    threadgroup half tg_w[32u * 68u]; // 4.25 KiB
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> bcc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> bcc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> bcc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> bcc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < total_n;
    device const uchar *w_row = w + ulong(min(row_base + wr, total_n - 1u)) * rb;
    const uint max_b0 = args.n_tok - 8u;
    const uint b_end = min(b_base + 64u, args.n_tok);
    const uint b_id0 = sg, b_id1 = sg + 4u;
    const uint xs0 = min(b_base + b_id0 * 8u, max_b0);
    const uint xs1 = min(b_base + b_id1 * 8u, max_b0);
    device const half *x_base0 = xn_f16 + ulong(xs0) * ulong(k);
    device const half *x_base1 = xn_f16 + ulong(xs1) * ulong(k);

    for (uint ib = 0u; ib < nb; ib += 2u) {
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            threadgroup half4 *df = (threadgroup half4 *)(tg_w + wr * 68u + sub * 32u + wc);
            if (valid_r) {
                device const uchar *blk = w_row + ulong(ib + sub) * 34ul;
                const half dh = half(evb_half_load(blk));
                df[0] = half4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * dh;
                df[1] = half4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * dh;
            } else {
                df[0] = half4(0.0h); df[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k_base = ib << 5u;
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> mx0, mx1, mw0, mw1, mw2, mw3;
            simdgroup_load(mx0, x_base0 + k_base + ks, ulong(k), ulong2(0), true);
            simdgroup_load(mx1, x_base1 + k_base + ks, ulong(k), ulong2(0), true);
            simdgroup_load(mw0, tg_w +  0u * 68u + ks, 68u);
            simdgroup_load(mw1, tg_w +  8u * 68u + ks, 68u);
            simdgroup_load(mw2, tg_w + 16u * 68u + ks, 68u);
            simdgroup_load(mw3, tg_w + 24u * 68u + ks, 68u);
            simdgroup_multiply_accumulate(acc0, mw0, mx0, acc0);
            simdgroup_multiply_accumulate(acc1, mw1, mx0, acc1);
            simdgroup_multiply_accumulate(acc2, mw2, mx0, acc2);
            simdgroup_multiply_accumulate(acc3, mw3, mx0, acc3);
            simdgroup_multiply_accumulate(bcc0, mw0, mx1, bcc0);
            simdgroup_multiply_accumulate(bcc1, mw1, mx1, bcc1);
            simdgroup_multiply_accumulate(bcc2, mw2, mx1, bcc2);
            simdgroup_multiply_accumulate(bcc3, mw3, mx1, bcc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    const uint a_b0 = xs0 + sg_c, a_b1 = a_b0 + 1u;
    const uint b_b0 = xs1 + sg_c, b_b1 = b_b0 + 1u;
    const bool a_ok0 = (a_b0 >= b_base + b_id0 * 8u) && (a_b0 < b_end);
    const bool a_ok1 = (a_b1 >= b_base + b_id0 * 8u) && (a_b1 < b_end);
    const bool b_ok0 = (b_b0 >= b_base + b_id1 * 8u) && (b_b0 < b_end);
    const bool b_ok1 = (b_b1 >= b_base + b_id1 * 8u) && (b_b1 < b_end);
    simdgroup_matrix<float, 8, 8> ac[4] = {acc0, acc1, acc2, acc3};
    simdgroup_matrix<float, 8, 8> bc[4] = {bcc0, bcc1, bcc2, bcc3};
    #pragma unroll
    for (uint rm = 0u; rm < 4u; ++rm) {
        const uint gr = row_base + rm * 8u + sg_r;
        if (gr < total_n) {
            const auto t = ac[rm].thread_elements();
            const auto u = bc[rm].thread_elements();
            if (gr < args.n_lo) {
                if (a_ok0) lo_f16_out[ulong(a_b0) * ulong(args.n_lo) + gr] = half(evb_silu(t[0] * args.inv_hc));
                if (a_ok1) lo_f16_out[ulong(a_b1) * ulong(args.n_lo) + gr] = half(evb_silu(t[1] * args.inv_hc));
                if (b_ok0) lo_f16_out[ulong(b_b0) * ulong(args.n_lo) + gr] = half(evb_silu(u[0] * args.inv_hc));
                if (b_ok1) lo_f16_out[ulong(b_b1) * ulong(args.n_lo) + gr] = half(evb_silu(u[1] * args.inv_hc));
            } else {
                const uint ir = gr - args.n_lo;
                if (a_ok0) inj_out[ulong(a_b0) * ulong(args.hc_mult) + ir] = 2.0f * evb_sigmoid(t[0] * args.inv_hc);
                if (a_ok1) inj_out[ulong(a_b1) * ulong(args.hc_mult) + ir] = 2.0f * evb_sigmoid(t[1] * args.inv_hc);
                if (b_ok0) inj_out[ulong(b_b0) * ulong(args.hc_mult) + ir] = 2.0f * evb_sigmoid(u[0] * args.inv_hc);
                if (b_ok1) inj_out[ulong(b_b1) * ulong(args.hc_mult) + ir] = 2.0f * evb_sigmoid(u[1] * args.inv_hc);
            }
        }
    }
}

// v0.1.38 (FRN-052): TG-SRAM tg_x variant (12.75 KiB) for n_tok >= 512 (-3.3..-4.3% M1 Pro, -2.0..-3.8% M2 Max, diff_bits==0).
kernel void kernel_evon_hc_down_q8_0_h16_tgx_32x64(
        constant EvbHcDownArgs &args [[buffer(0)]],
        device const uchar *w        [[buffer(1)]],
        device const half *xn_f16    [[buffer(2)]],
        device half *lo_f16_out      [[buffer(3)]],
        device float *inj_out        [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total_n = args.n_lo + (args.has_inject != 0u ? args.hc_mult : 0u);
    const uint row_base = tg.x * 32u, b_base = tg.y * 64u;
    if (row_base >= total_n || b_base >= args.n_tok || args.n_tok < 8u) return;
    const uint k = args.hc_dim, nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    threadgroup half tg_w[32u * 68u]; // 4.25 KiB
    threadgroup half tg_x[64u * 68u]; // 8.50 KiB -> 12.75 KiB
    simdgroup_matrix<float, 8, 8> acc0[4], acc1[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc0[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < total_n;
    device const uchar *w_row = w + ulong(min(row_base + wr, total_n - 1u)) * rb;
    const uint gb0 = min(b_base + wr, args.n_tok - 1u);
    const uint gb1 = min(b_base + wr + 32u, args.n_tok - 1u);
    device const half *xr0 = xn_f16 + ulong(gb0) * ulong(k) + wc;
    device const half *xr1 = xn_f16 + ulong(gb1) * ulong(k) + wc;
    threadgroup uint4 *tx0a = (threadgroup uint4 *)(tg_x + wr * 68u + wc);
    threadgroup uint4 *tx0b = (threadgroup uint4 *)(tg_x + wr * 68u + wc + 32u);
    threadgroup uint4 *tx1a = (threadgroup uint4 *)(tg_x + (wr + 32u) * 68u + wc);
    threadgroup uint4 *tx1b = (threadgroup uint4 *)(tg_x + (wr + 32u) * 68u + wc + 32u);
    for (uint ib = 0u; ib < nb; ib += 2u) {
        const uint k_base = ib << 5u;
        *tx0a = *(device const uint4 *)(xr0 + k_base);
        *tx0b = *(device const uint4 *)(xr0 + k_base + 32u);
        *tx1a = *(device const uint4 *)(xr1 + k_base);
        *tx1b = *(device const uint4 *)(xr1 + k_base + 32u);
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            threadgroup half4 *df = (threadgroup half4 *)(tg_w + wr * 68u + sub * 32u + wc);
            if (valid_r) {
                device const uchar *blk = w_row + ulong(ib + sub) * 34ul;
                const half dh = half(evb_half_load(blk));
                df[0] = half4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * dh;
                df[1] = half4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * dh;
            } else { df[0] = half4(0.0h); df[1] = half4(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> mx0, mx1, mw[4];
            simdgroup_load(mx0, tg_x + sg * 8u * 68u + ks, 68u, ulong2(0), true);
            simdgroup_load(mx1, tg_x + (sg + 4u) * 8u * 68u + ks, 68u, ulong2(0), true);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(mw[i], tg_w + i * 8u * 68u + ks, 68u);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_multiply_accumulate(acc0[i], mw[i], mx0, acc0[i]);
                simdgroup_multiply_accumulate(acc1[i], mw[i], mx1, acc1[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint b_end = min(b_base + 64u, args.n_tok);
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    const uint a_b0 = b_base + sg * 8u + sg_c, a_b1 = a_b0 + 1u;
    const uint b_b0 = b_base + (sg + 4u) * 8u + sg_c, b_b1 = b_b0 + 1u;
    #pragma unroll
    for (uint rm = 0u; rm < 4u; ++rm) {
        const uint gr = row_base + rm * 8u + sg_r;
        if (gr < total_n) {
            const auto t = acc0[rm].thread_elements();
            const auto u = acc1[rm].thread_elements();
            if (gr < args.n_lo) {
                if (a_b0 < b_end) lo_f16_out[ulong(a_b0) * ulong(args.n_lo) + gr] = half(evb_silu(t[0] * args.inv_hc));
                if (a_b1 < b_end) lo_f16_out[ulong(a_b1) * ulong(args.n_lo) + gr] = half(evb_silu(t[1] * args.inv_hc));
                if (b_b0 < b_end) lo_f16_out[ulong(b_b0) * ulong(args.n_lo) + gr] = half(evb_silu(u[0] * args.inv_hc));
                if (b_b1 < b_end) lo_f16_out[ulong(b_b1) * ulong(args.n_lo) + gr] = half(evb_silu(u[1] * args.inv_hc));
            } else {
                const uint ir = gr - args.n_lo;
                if (a_b0 < b_end) inj_out[ulong(a_b0) * ulong(args.hc_mult) + ir] = 2.0f * evb_sigmoid(t[0] * args.inv_hc);
                if (a_b1 < b_end) inj_out[ulong(a_b1) * ulong(args.hc_mult) + ir] = 2.0f * evb_sigmoid(t[1] * args.inv_hc);
                if (b_b0 < b_end) inj_out[ulong(b_b0) * ulong(args.hc_mult) + ir] = 2.0f * evb_sigmoid(u[0] * args.inv_hc);
                if (b_b1 < b_end) inj_out[ulong(b_b1) * ulong(args.hc_mult) + ir] = 2.0f * evb_sigmoid(u[1] * args.inv_hc);
            }
        }
    }
}

// v0.1.38 (FRN-052): Upgraded in-place to TG-SRAM tg_x (12.75 KiB, -12..-18.5% across B=256..2048 on both hosts, diff_bits==0).
kernel void kernel_evon_hc_up_mix_q4_k_h16_32x64(
        constant EvbHcUpArgs &args [[buffer(0)]],
        device const uchar *w_up   [[buffer(1)]],
        device const half *lo_f16  [[buffer(2)]],
        device const float *xn     [[buffer(3)]],
        device float *mixed_out    [[buffer(4)]],
        device half *mixed_f16_out [[buffer(5)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint row_base = tg.x * 32u, b_base = tg.y * 64u;
    if (row_base >= args.n_embd || b_base >= args.n_tok || args.hc_mult != 4u || args.hc_lr != 256u || args.n_tok < 8u) return;
    threadgroup half tg_w[32u * 68u]; // 4.25 KiB
    threadgroup half tg_x[64u * 68u]; // 8.50 KiB -> 12.75 KiB
    float acc_out[2][4][2];
    #pragma unroll
    for (uint s_i = 0u; s_i < 2u; ++s_i)
        #pragma unroll
        for (uint rm = 0u; rm < 4u; ++rm) { acc_out[s_i][rm][0] = 0.0f; acc_out[s_i][rm][1] = 0.0f; }

    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    const uint r_clamped = min(row_base + wr, args.n_embd - 1u);
    const uint hc_dim = args.n_embd * 4u, b_end = min(b_base + 64u, args.n_tok);
    const uint gb0 = min(b_base + wr, args.n_tok - 1u), gb1 = min(b_base + wr + 32u, args.n_tok - 1u);
    device const half *xr0 = lo_f16 + ulong(gb0) * 256ul + wc;
    device const half *xr1 = lo_f16 + ulong(gb1) * 256ul + wc;
    threadgroup uint4 *tx0a = (threadgroup uint4 *)(tg_x + wr * 68u + wc);
    threadgroup uint4 *tx0b = (threadgroup uint4 *)(tg_x + wr * 68u + wc + 32u);
    threadgroup uint4 *tx1a = (threadgroup uint4 *)(tg_x + (wr + 32u) * 68u + wc);
    threadgroup uint4 *tx1b = (threadgroup uint4 *)(tg_x + (wr + 32u) * 68u + wc + 32u);
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    const uint a_b0 = b_base + sg * 8u + sg_c, a_b1 = a_b0 + 1u;
    const uint b_b0 = b_base + (sg + 4u) * 8u + sg_c, b_b1 = b_b0 + 1u;
    threadgroup half4 *dst0 = (threadgroup half4 *)(tg_w + wr * 68u + wc);
    threadgroup half4 *dst1 = dst0 + 8u;

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<float, 8, 8> acc[2][4];
        #pragma unroll
        for (uint s_i = 0u; s_i < 2u; ++s_i)
            #pragma unroll
            for (uint rm = 0u; rm < 4u; ++rm)
                acc[s_i][rm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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
        uint2 qc = valid_r ? *(device const uint2 *)(blk + 16u + wc) : uint2(0u);
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            const uint k_base = ch << 6u;
            *tx0a = *(device const uint4 *)(xr0 + k_base);
            *tx0b = *(device const uint4 *)(xr0 + k_base + 32u);
            *tx1a = *(device const uint4 *)(xr1 + k_base);
            *tx1b = *(device const uint4 *)(xr1 + k_base + 32u);
            if (valid_r) {
                const uchar4 q0 = as_type<uchar4>(qc.x), q1 = as_type<uchar4>(qc.y);
                const half d0h = half(ds[ch * 2u]), m0h = half(ms[ch * 2u]);
                const half d1h = half(ds[ch * 2u + 1u]), m1h = half(ms[ch * 2u + 1u]);
                dst0[0] = fma(half4(q0 & 15u), d0h, m0h);
                dst0[1] = fma(half4(q1 & 15u), d0h, m0h);
                dst1[0] = fma(half4(q0 >> 4u), d1h, m1h);
                dst1[1] = fma(half4(q1 >> 4u), d1h, m1h);
            } else {
                dst0[0] = half4(0.0h); dst0[1] = half4(0.0h);
                dst1[0] = half4(0.0h); dst1[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ch < 3u && valid_r) qc = *(device const uint2 *)(blk + 16u + ((ch + 1u) << 5u) + wc);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> mx0, mx1, mw[4];
                simdgroup_load(mx0, tg_x + sg * 8u * 68u + ks, 68u, ulong2(0), true);
                simdgroup_load(mx1, tg_x + (sg + 4u) * 8u * 68u + ks, 68u, ulong2(0), true);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(mw[i], tg_w + i * 8u * 68u + ks, 68u);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    simdgroup_multiply_accumulate(acc[0][i], mw[i], mx0, acc[0][i]);
                    simdgroup_multiply_accumulate(acc[1][i], mw[i], mx1, acc[1][i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint rm = 0u; rm < 4u; ++rm) {
            const uint gr = row_base + rm * 8u + sg_r;
            if (gr < args.n_embd) {
                const auto t0 = acc[0][rm].thread_elements();
                if (a_b0 < b_end) acc_out[0][rm][0] += xn[ulong(a_b0) * ulong(hc_dim) + s * args.n_embd + gr] * evb_sigmoid(t0[0]);
                if (a_b1 < b_end) acc_out[0][rm][1] += xn[ulong(a_b1) * ulong(hc_dim) + s * args.n_embd + gr] * evb_sigmoid(t0[1]);
                const auto u0 = acc[1][rm].thread_elements();
                if (b_b0 < b_end) acc_out[1][rm][0] += xn[ulong(b_b0) * ulong(hc_dim) + s * args.n_embd + gr] * evb_sigmoid(u0[0]);
                if (b_b1 < b_end) acc_out[1][rm][1] += xn[ulong(b_b1) * ulong(hc_dim) + s * args.n_embd + gr] * evb_sigmoid(u0[1]);
            }
        }
    }
    #pragma unroll
    for (uint rm = 0u; rm < 4u; ++rm) {
        const uint gr = row_base + rm * 8u + sg_r;
        if (gr < args.n_embd) {
            if (a_b0 < b_end) { const float v = acc_out[0][rm][0] * args.inv_hc; mixed_out[ulong(a_b0) * ulong(args.n_embd) + gr] = v; mixed_f16_out[ulong(a_b0) * ulong(args.n_embd) + gr] = half(v); }
            if (a_b1 < b_end) { const float v = acc_out[0][rm][1] * args.inv_hc; mixed_out[ulong(a_b1) * ulong(args.n_embd) + gr] = v; mixed_f16_out[ulong(a_b1) * ulong(args.n_embd) + gr] = half(v); }
            if (b_b0 < b_end) { const float v = acc_out[1][rm][0] * args.inv_hc; mixed_out[ulong(b_b0) * ulong(args.n_embd) + gr] = v; mixed_f16_out[ulong(b_b0) * ulong(args.n_embd) + gr] = half(v); }
            if (b_b1 < b_end) { const float v = acc_out[1][rm][1] * args.inv_hc; mixed_out[ulong(b_b1) * ulong(args.n_embd) + gr] = v; mixed_f16_out[ulong(b_b1) * ulong(args.n_embd) + gr] = half(v); }
        }
    }
}

kernel void kernel_evon_ffn_router_shexp_h16_32x64(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const float *w_router      [[buffer(1)]],
        device const float *w_shexp_gate  [[buffer(2)]],
        device const uchar *wg_shexp      [[buffer(3)]],
        device const uchar *wu_shexp      [[buffer(4)]],
        device const half *x_mixed_f16    [[buffer(5)]],
        device float *router_logits       [[buffer(6)]],
        device float *shexp_gate_out      [[buffer(7)]],
        device half *shexp_mid_f16_out    [[buffer(8)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint k = args.n_embd;
    const uint b_base = tg.y * 64u;
    if (b_base >= args.n_tok || args.n_tok < 8u) return;
    const uint max_b0 = args.n_tok - 8u;
    const uint b_end = min(b_base + 64u, args.n_tok);
    const uint n_exp_tgs = (args.n_expert + 31u) >> 5u;

    threadgroup half tg_w[32u * 68u]; // 4.25 KiB
    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const uint b_id0 = sg, b_id1 = sg + 4u;
    const uint xs0 = min(b_base + b_id0 * 8u, max_b0);
    const uint xs1 = min(b_base + b_id1 * 8u, max_b0);
    device const half *x_base0 = x_mixed_f16 + ulong(xs0) * ulong(k);
    device const half *x_base1 = x_mixed_f16 + ulong(xs1) * ulong(k);
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    const uint a_b0 = xs0 + sg_c, a_b1 = a_b0 + 1u;
    const uint b_b0 = xs1 + sg_c, b_b1 = b_b0 + 1u;
    const bool a_ok0 = (a_b0 >= b_base + b_id0 * 8u) && (a_b0 < b_end);
    const bool a_ok1 = (a_b1 >= b_base + b_id0 * 8u) && (a_b1 < b_end);
    const bool b_ok0 = (b_b0 >= b_base + b_id1 * 8u) && (b_b0 < b_end);
    const bool b_ok1 = (b_b1 >= b_base + b_id1 * 8u) && (b_b1 < b_end);

    if (tg.x < n_exp_tgs) {
        const uint row_base = tg.x * 32u;
        const bool valid_r = (row_base + wr) < args.n_expert;
        device const float *w_row = w_router + ulong(min(row_base + wr, args.n_expert - 1u)) * ulong(k);
        const bool do_gate = (tg.x == 0u);
        float gate_local = 0.0f;
        const uint g_b = tid >> 1u, g_k0 = (tid & 1u) << 5u;

        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> bcc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> bcc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> bcc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> bcc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k_base = 0u; k_base < k; k_base += 64u) {
            threadgroup half4 *dw = (threadgroup half4 *)(tg_w + wr * 68u + wc);
            if (valid_r) {
                device const float4 *wp4 = (device const float4 *)(w_row + k_base + wc);
                dw[0] = half4(wp4[0]); dw[1] = half4(wp4[1]);
                device const float4 *wp4b = (device const float4 *)(w_row + k_base + 32u + wc);
                dw[8] = half4(wp4b[0]); dw[9] = half4(wp4b[1]);
            } else {
                dw[0] = half4(0.0h); dw[1] = half4(0.0h);
                dw[8] = half4(0.0h); dw[9] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (do_gate && (b_base + g_b) < b_end) {
                device const float4 *gp4 = (device const float4 *)(w_shexp_gate + k_base + g_k0);
                device const half4 *xp4 = (device const half4 *)(x_mixed_f16 + ulong(b_base + g_b) * ulong(k) + k_base + g_k0);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    gate_local = fma(dot(gp4[j], float4(xp4[j])), 1.0f, gate_local);
                }
            }
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> mx0, mx1, mw0, mw1, mw2, mw3;
                simdgroup_load(mx0, x_base0 + k_base + ks, ulong(k), ulong2(0), true);
                simdgroup_load(mx1, x_base1 + k_base + ks, ulong(k), ulong2(0), true);
                simdgroup_load(mw0, tg_w +  0u * 68u + ks, 68u);
                simdgroup_load(mw1, tg_w +  8u * 68u + ks, 68u);
                simdgroup_load(mw2, tg_w + 16u * 68u + ks, 68u);
                simdgroup_load(mw3, tg_w + 24u * 68u + ks, 68u);
                simdgroup_multiply_accumulate(acc0, mw0, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw1, mx0, acc1);
                simdgroup_multiply_accumulate(acc2, mw2, mx0, acc2);
                simdgroup_multiply_accumulate(acc3, mw3, mx0, acc3);
                simdgroup_multiply_accumulate(bcc0, mw0, mx1, bcc0);
                simdgroup_multiply_accumulate(bcc1, mw1, mx1, bcc1);
                simdgroup_multiply_accumulate(bcc2, mw2, mx1, bcc2);
                simdgroup_multiply_accumulate(bcc3, mw3, mx1, bcc3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (do_gate) {
            gate_local += simd_shuffle_xor(gate_local, 1u);
            if ((tid & 1u) == 0u && (b_base + g_b) < b_end) {
                shexp_gate_out[b_base + g_b] = evb_sigmoid(gate_local);
            }
        }
        simdgroup_matrix<float, 8, 8> ac[4] = {acc0, acc1, acc2, acc3};
        simdgroup_matrix<float, 8, 8> bc[4] = {bcc0, bcc1, bcc2, bcc3};
        #pragma unroll
        for (uint rm = 0u; rm < 4u; ++rm) {
            const uint gr = row_base + rm * 8u + sg_r;
            if (gr < args.n_expert) {
                const auto t = ac[rm].thread_elements(); const auto u = bc[rm].thread_elements();
                if (a_ok0) router_logits[ulong(a_b0) * ulong(args.n_expert) + gr] = t[0];
                if (a_ok1) router_logits[ulong(a_b1) * ulong(args.n_expert) + gr] = t[1];
                if (b_ok0) router_logits[ulong(b_b0) * ulong(args.n_expert) + gr] = u[0];
                if (b_ok1) router_logits[ulong(b_b1) * ulong(args.n_expert) + gr] = u[1];
            }
        }
    } else {
        const uint row_base = (tg.x - n_exp_tgs) * 32u;
        if (row_base >= args.n_ff_shexp) return;
        const uint nb = k >> 5u;
        const ulong rb = ulong(nb) * 34ul;
        const bool valid_r = (row_base + wr) < args.n_ff_shexp;
        const uint r_clamped = min(row_base + wr, args.n_ff_shexp - 1u);
        device const uchar *wg_row = wg_shexp + ulong(r_clamped) * rb;
        device const uchar *wu_row = wu_shexp + ulong(r_clamped) * rb;

        simdgroup_matrix<float, 8, 8> g[2][4], u[2][4];
        #pragma unroll
        for (uint si = 0u; si < 2u; ++si)
            #pragma unroll
            for (uint rm = 0u; rm < 4u; ++rm) {
                g[si][rm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                u[si][rm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        for (uint ib = 0u; ib < nb; ib += 2u) {
            const uint k_base = ib << 5u;
            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                threadgroup half4 *df = (threadgroup half4 *)(tg_w + wr * 68u + sub * 32u + wc);
                if (valid_r) {
                    device const uchar *blk = wg_row + ulong(ib + sub) * 34ul;
                    const half dh = half(evb_half_load(blk));
                    df[0] = half4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * dh;
                    df[1] = half4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * dh;
                } else { df[0] = half4(0.0h); df[1] = half4(0.0h); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> mx0, mx1, mw0, mw1, mw2, mw3;
                simdgroup_load(mx0, x_base0 + k_base + ks, ulong(k), ulong2(0), true);
                simdgroup_load(mx1, x_base1 + k_base + ks, ulong(k), ulong2(0), true);
                simdgroup_load(mw0, tg_w +  0u * 68u + ks, 68u);
                simdgroup_load(mw1, tg_w +  8u * 68u + ks, 68u);
                simdgroup_load(mw2, tg_w + 16u * 68u + ks, 68u);
                simdgroup_load(mw3, tg_w + 24u * 68u + ks, 68u);
                simdgroup_multiply_accumulate(g[0][0], mw0, mx0, g[0][0]);
                simdgroup_multiply_accumulate(g[0][1], mw1, mx0, g[0][1]);
                simdgroup_multiply_accumulate(g[0][2], mw2, mx0, g[0][2]);
                simdgroup_multiply_accumulate(g[0][3], mw3, mx0, g[0][3]);
                simdgroup_multiply_accumulate(g[1][0], mw0, mx1, g[1][0]);
                simdgroup_multiply_accumulate(g[1][1], mw1, mx1, g[1][1]);
                simdgroup_multiply_accumulate(g[1][2], mw2, mx1, g[1][2]);
                simdgroup_multiply_accumulate(g[1][3], mw3, mx1, g[1][3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                threadgroup half4 *df = (threadgroup half4 *)(tg_w + wr * 68u + sub * 32u + wc);
                if (valid_r) {
                    device const uchar *blk = wu_row + ulong(ib + sub) * 34ul;
                    const half dh = half(evb_half_load(blk));
                    df[0] = half4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * dh;
                    df[1] = half4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * dh;
                } else { df[0] = half4(0.0h); df[1] = half4(0.0h); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> mx0, mx1, mw0, mw1, mw2, mw3;
                simdgroup_load(mx0, x_base0 + k_base + ks, ulong(k), ulong2(0), true);
                simdgroup_load(mx1, x_base1 + k_base + ks, ulong(k), ulong2(0), true);
                simdgroup_load(mw0, tg_w +  0u * 68u + ks, 68u);
                simdgroup_load(mw1, tg_w +  8u * 68u + ks, 68u);
                simdgroup_load(mw2, tg_w + 16u * 68u + ks, 68u);
                simdgroup_load(mw3, tg_w + 24u * 68u + ks, 68u);
                simdgroup_multiply_accumulate(u[0][0], mw0, mx0, u[0][0]);
                simdgroup_multiply_accumulate(u[0][1], mw1, mx0, u[0][1]);
                simdgroup_multiply_accumulate(u[0][2], mw2, mx0, u[0][2]);
                simdgroup_multiply_accumulate(u[0][3], mw3, mx0, u[0][3]);
                simdgroup_multiply_accumulate(u[1][0], mw0, mx1, u[1][0]);
                simdgroup_multiply_accumulate(u[1][1], mw1, mx1, u[1][1]);
                simdgroup_multiply_accumulate(u[1][2], mw2, mx1, u[1][2]);
                simdgroup_multiply_accumulate(u[1][3], mw3, mx1, u[1][3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint rm = 0u; rm < 4u; ++rm) {
            const uint gr = row_base + rm * 8u + sg_r;
            if (gr < args.n_ff_shexp) {
                const auto tg0 = g[0][rm].thread_elements(), tu0 = u[0][rm].thread_elements();
                const auto tg1 = g[1][rm].thread_elements(), tu1 = u[1][rm].thread_elements();
                if (a_ok0) shexp_mid_f16_out[ulong(a_b0) * ulong(args.n_ff_shexp) + gr] = half(evb_silu(tg0[0]) * tu0[0]);
                if (a_ok1) shexp_mid_f16_out[ulong(a_b1) * ulong(args.n_ff_shexp) + gr] = half(evb_silu(tg0[1]) * tu0[1]);
                if (b_ok0) shexp_mid_f16_out[ulong(b_b0) * ulong(args.n_ff_shexp) + gr] = half(evb_silu(tg1[0]) * tu1[0]);
                if (b_ok1) shexp_mid_f16_out[ulong(b_b1) * ulong(args.n_ff_shexp) + gr] = half(evb_silu(tg1[1]) * tu1[1]);
            }
        }
    }
}

kernel void kernel_evon_ffn_shexp_dn_q8_0_h16_32x64(
        constant EvbRouterShexpArgs &args [[buffer(0)]],
        device const uchar *wd_shexp      [[buffer(1)]],
        device const half *shexp_mid_f16  [[buffer(2)]],
        device const float *shexp_gate    [[buffer(3)]],
        device float *blk_out             [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint row_base = tg.x * 32u;
    const uint b_base = tg.y * 64u;
    if (row_base >= args.n_embd || b_base >= args.n_tok || args.n_tok < 8u) return;
    const uint k = args.n_ff_shexp, nb = k >> 5u;
    const ulong rb = ulong(nb) * 34ul;
    threadgroup half tg_w[32u * 68u]; // 4.25 KiB
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> bcc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> bcc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> bcc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> bcc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const bool valid_r = (row_base + wr) < args.n_embd;
    device const uchar *w_row = wd_shexp + ulong(min(row_base + wr, args.n_embd - 1u)) * rb;
    const uint max_b0 = args.n_tok - 8u;
    const uint b_end = min(b_base + 64u, args.n_tok);
    const uint b_id0 = sg, b_id1 = sg + 4u;
    const uint xs0 = min(b_base + b_id0 * 8u, max_b0);
    const uint xs1 = min(b_base + b_id1 * 8u, max_b0);
    device const half *x_base0 = shexp_mid_f16 + ulong(xs0) * ulong(k);
    device const half *x_base1 = shexp_mid_f16 + ulong(xs1) * ulong(k);

    for (uint ib = 0u; ib < nb; ib += 2u) {
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            threadgroup half4 *df = (threadgroup half4 *)(tg_w + wr * 68u + sub * 32u + wc);
            if (valid_r) {
                device const uchar *blk = w_row + ulong(ib + sub) * 34ul;
                const half dh = half(evb_half_load(blk));
                df[0] = half4(char4(*(device const packed_char4 *)(blk + 2u + wc))) * dh;
                df[1] = half4(char4(*(device const packed_char4 *)(blk + 6u + wc))) * dh;
            } else {
                df[0] = half4(0.0h); df[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k_base = ib << 5u;
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> mx0, mx1, mw0, mw1, mw2, mw3;
            simdgroup_load(mx0, x_base0 + k_base + ks, ulong(k), ulong2(0), true);
            simdgroup_load(mx1, x_base1 + k_base + ks, ulong(k), ulong2(0), true);
            simdgroup_load(mw0, tg_w +  0u * 68u + ks, 68u);
            simdgroup_load(mw1, tg_w +  8u * 68u + ks, 68u);
            simdgroup_load(mw2, tg_w + 16u * 68u + ks, 68u);
            simdgroup_load(mw3, tg_w + 24u * 68u + ks, 68u);
            simdgroup_multiply_accumulate(acc0, mw0, mx0, acc0);
            simdgroup_multiply_accumulate(acc1, mw1, mx0, acc1);
            simdgroup_multiply_accumulate(acc2, mw2, mx0, acc2);
            simdgroup_multiply_accumulate(acc3, mw3, mx0, acc3);
            simdgroup_multiply_accumulate(bcc0, mw0, mx1, bcc0);
            simdgroup_multiply_accumulate(bcc1, mw1, mx1, bcc1);
            simdgroup_multiply_accumulate(bcc2, mw2, mx1, bcc2);
            simdgroup_multiply_accumulate(bcc3, mw3, mx1, bcc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    const uint a_b0 = xs0 + sg_c, a_b1 = a_b0 + 1u;
    const uint b_b0 = xs1 + sg_c, b_b1 = b_b0 + 1u;
    const bool a_ok0 = (a_b0 >= b_base + b_id0 * 8u) && (a_b0 < b_end);
    const bool a_ok1 = (a_b1 >= b_base + b_id0 * 8u) && (a_b1 < b_end);
    const bool b_ok0 = (b_b0 >= b_base + b_id1 * 8u) && (b_b0 < b_end);
    const bool b_ok1 = (b_b1 >= b_base + b_id1 * 8u) && (b_b1 < b_end);
    const float ag0 = a_ok0 ? shexp_gate[a_b0] : 0.0f;
    const float ag1 = a_ok1 ? shexp_gate[a_b1] : 0.0f;
    const float bg0 = b_ok0 ? shexp_gate[b_b0] : 0.0f;
    const float bg1 = b_ok1 ? shexp_gate[b_b1] : 0.0f;
    simdgroup_matrix<float, 8, 8> ac[4] = {acc0, acc1, acc2, acc3};
    simdgroup_matrix<float, 8, 8> bc[4] = {bcc0, bcc1, bcc2, bcc3};
    #pragma unroll
    for (uint rm = 0u; rm < 4u; ++rm) {
        const uint gr = row_base + rm * 8u + sg_r;
        if (gr < args.n_embd) {
            const auto t = ac[rm].thread_elements(); const auto u = bc[rm].thread_elements();
            if (a_ok0) blk_out[ulong(a_b0) * ulong(args.n_embd) + gr] = t[0] * ag0;
            if (a_ok1) blk_out[ulong(a_b1) * ulong(args.n_embd) + gr] = t[1] * ag1;
            if (b_ok0) blk_out[ulong(b_b0) * ulong(args.n_embd) + gr] = u[0] * bg0;
            if (b_ok1) blk_out[ulong(b_b1) * ulong(args.n_embd) + gr] = u[1] * bg1;
        }
    }
}

// Stage-3h: Zero-spill tpg=256, BT=128, grid.z=hc_mult half8x8->float8x8 MTP eh_proj
// (each TG computes one HC stream s=tg.z into a single acc[2][4], 4.25 KiB TG SRAM).
kernel void kernel_evon_mtp_eh_proj_h16_32x128(
        constant EvbMtpEhArgs &args [[buffer(0)]],
        device const uchar *w_eh    [[buffer(1)]],
        device const half *eh_f16   [[buffer(2)]],
        device float *res_hc_out    [[buffer(3)]],
        uint3 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint n_embd = args.n_embd;
    const uint s = tg.z;
    const uint row_base = tg.x * 32u;
    const uint b_base = tg.y * 128u;
    if (row_base >= n_embd || b_base >= args.n_tok || s >= args.hc_mult || args.n_tok < 8u) return;
    const uint hc_dim = n_embd * args.hc_mult;
    const uint eh_stride = n_embd + hc_dim;
    const uint nb_half = n_embd >> 8u;
    const uint nb_full = nb_half << 1u;
    const ulong rb = ulong(nb_full) * 144ul;

    threadgroup half tg_w[32u * 68u]; // 4,352 B (4.25 KiB)
    simdgroup_matrix<float, 8, 8> acc[2][4];
    #pragma unroll
    for (uint s_i = 0u; s_i < 2u; ++s_i)
        #pragma unroll
        for (uint rm = 0u; rm < 4u; ++rm)
            acc[s_i][rm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 3u, half_hi = (tid >> 2u) & 1u, wc = (tid & 3u) << 3u;
    const uint row = min(row_base + wr, n_embd - 1u);
    const bool valid_r = (row_base + wr) < n_embd;
    device const uchar *w_row = w_eh + ulong(row) * rb;
    const uint max_b0 = args.n_tok - 8u;
    const uint b_end = min(b_base + 128u, args.n_tok);
    uint xs[2];
    device const half *x_base[2];
    #pragma unroll
    for (uint s_i = 0u; s_i < 2u; ++s_i) {
        const uint b_id = sg + s_i * 8u;
        xs[s_i] = min(b_base + b_id * 8u, max_b0);
        x_base[s_i] = eh_f16 + ulong(xs[s_i]) * ulong(eh_stride);
    }

    threadgroup half4 *dst = (threadgroup half4 *)(tg_w + wr * 68u + half_hi * 32u + wc);

    for (uint ib = 0u; ib < nb_full; ++ib) {
        const uint x_stream_off = (ib < nb_half) ? 0u : ((1u + s) * n_embd);
        const uint k_off = ((ib < nb_half) ? ib : (ib - nb_half)) << 8u;
        device const uchar *blk = w_row + ulong(ib) * 144ul;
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
        uint2 qc = valid_r ? *(device const uint2 *)(blk + 16u + wc) : uint2(0u);
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            if (valid_r) {
                const uchar4 q0 = as_type<uchar4>(qc.x), q1 = as_type<uchar4>(qc.y);
                const half dh = half(ds[ch * 2u + half_hi]), mh = half(ms[ch * 2u + half_hi]);
                const uchar4 n0 = (half_hi == 0u) ? (q0 & 15u) : (q0 >> 4u);
                const uchar4 n1 = (half_hi == 0u) ? (q1 & 15u) : (q1 >> 4u);
                dst[0] = fma(half4(n0), dh, mh);
                dst[1] = fma(half4(n1), dh, mh);
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ch < 3u && valid_r) qc = *(device const uint2 *)(blk + 16u + ((ch + 1u) << 5u) + wc);
            const uint k_base = x_stream_off + k_off + (ch << 6u);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> mw0, mw1, mw2, mw3;
                simdgroup_load(mw0, tg_w +  0u * 68u + ks, 68u);
                simdgroup_load(mw1, tg_w +  8u * 68u + ks, 68u);
                simdgroup_load(mw2, tg_w + 16u * 68u + ks, 68u);
                simdgroup_load(mw3, tg_w + 24u * 68u + ks, 68u);
                #pragma unroll
                for (uint s_i = 0u; s_i < 2u; ++s_i) {
                    simdgroup_matrix<half, 8, 8> mx;
                    simdgroup_load(mx, x_base[s_i] + k_base + ks, ulong(eh_stride), ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[s_i][0], mw0, mx, acc[s_i][0]);
                    simdgroup_multiply_accumulate(acc[s_i][1], mw1, mx, acc[s_i][1]);
                    simdgroup_multiply_accumulate(acc[s_i][2], mw2, mx, acc[s_i][2]);
                    simdgroup_multiply_accumulate(acc[s_i][3], mw3, mx, acc[s_i][3]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    #pragma unroll
    for (uint s_i = 0u; s_i < 2u; ++s_i) {
        const uint b_id = sg + s_i * 8u;
        const uint b0 = xs[s_i] + sg_c, b1 = b0 + 1u;
        const bool ok0 = (b0 >= b_base + b_id * 8u) && (b0 < b_end);
        const bool ok1 = (b1 >= b_base + b_id * 8u) && (b1 < b_end);
        #pragma unroll
        for (uint rm = 0u; rm < 4u; ++rm) {
            const uint gr = row_base + rm * 8u + sg_r;
            if (gr < n_embd) {
                const auto t = acc[s_i][rm].thread_elements();
                if (ok0) res_hc_out[ulong(b0) * ulong(hc_dim) + ulong(s * n_embd + gr)] = t[0];
                if (ok1) res_hc_out[ulong(b1) * ulong(hc_dim) + ulong(s * n_embd + gr)] = t[1];
            }
        }
    }
}

// ===========================================================================
// v0.1.37 (FRN-051): Dequant-Once F16 Weight Panel + TG-SRAM 64x64_s8_k32 GEMM
//   - Exact diff_bits == 0 vs kernel_evon_mm_k_h16_tiled_t<IS_Q5K, 32, 128>
//   - 10,240 B TG SRAM, max_tg=1024 (256 threads = 2x4 SGs, 8 float8x8 accs/SG)
//   - Stage-1c gdn_qkvz B=2048: 9.87 TFLOPS M2 Max (97.3% peak) / 3.41 TFLOPS M1 Pro (89.5% peak)
// ===========================================================================
template <bool IS_Q5K>
kernel void kernel_evon_deq_k_f16_t(
        constant uint2 &kn    [[buffer(0)]],
        device const uchar *w [[buffer(1)]],
        device half *out      [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint k = kn.x, n = kn.y, nb = k >> 8u;
    const uint ib = gid.x >> 5u;
    const uint lane = gid.x & 31u;
    const uint row = gid.y;
    if (row >= n || ib >= nb) return;
    const ulong bb_sz = IS_Q5K ? 176ul : 144ul;
    const uint q_off = IS_Q5K ? 48u : 16u;
    device const uchar *blk = w + (ulong(row) * ulong(nb) + ulong(ib)) * bb_sz;
    const float2 dm = float2(*(device const half2 *)blk);
    const uchar4 sc0 = *(device const uchar4 *)(blk + 4u);
    const uchar4 sc1 = *(device const uchar4 *)(blk + 8u);
    const uchar4 sc2 = *(device const uchar4 *)(blk + 12u);
    const uint ch = lane >> 3u;
    const uint wc = (lane & 7u) << 2u;
    float d0, m0, d1, m1;
    if (ch == 0u)      { d0 = dm.x*float(sc0.x&63u); m0 = -dm.y*float(sc1.x&63u); d1 = dm.x*float(sc0.y&63u); m1 = -dm.y*float(sc1.y&63u); }
    else if (ch == 1u) { d0 = dm.x*float(sc0.z&63u); m0 = -dm.y*float(sc1.z&63u); d1 = dm.x*float(sc0.w&63u); m1 = -dm.y*float(sc1.w&63u); }
    else if (ch == 2u) { d0 = dm.x*float((sc2.x&15u)|((sc0.x>>6u)<<4u)); m0 = -dm.y*float((sc2.x>>4u)|((sc1.x>>6u)<<4u)); d1 = dm.x*float((sc2.y&15u)|((sc0.y>>6u)<<4u)); m1 = -dm.y*float((sc2.y>>4u)|((sc1.y>>6u)<<4u)); }
    else               { d0 = dm.x*float((sc2.z&15u)|((sc0.z>>6u)<<4u)); m0 = -dm.y*float((sc2.z>>4u)|((sc1.z>>6u)<<4u)); d1 = dm.x*float((sc2.w&15u)|((sc0.w>>6u)<<4u)); m1 = -dm.y*float((sc2.w>>4u)|((sc1.w>>6u)<<4u)); }
    const half d0h = half(d0), m0h = half(m0), d1h = half(d1), m1h = half(m1);
    const uchar4 q0 = *(device const uchar4 *)(blk + q_off + (ch << 5u) + wc);
    half4 v0, v1;
    if (IS_Q5K) {
        const uchar4 h0 = *(device const uchar4 *)(blk + 16u + wc);
        const uint mk0 = 1u << (ch * 2u), mk1 = 1u << (ch * 2u + 1u);
        v0 = fma(half4(uint4(q0 & 15u) | select(uint4(0u), uint4(16u), (uint4(h0) & mk0) != 0u)), d0h, m0h);
        v1 = fma(half4(uint4(q0 >> 4u) | select(uint4(0u), uint4(16u), (uint4(h0) & mk1) != 0u)), d1h, m1h);
    } else {
        v0 = fma(half4(q0 & 15u), d0h, m0h);
        v1 = fma(half4(q0 >> 4u), d1h, m1h);
    }
    const ulong o_base = ulong(row) * ulong(k) + ulong((ib << 8u) + (ch << 6u) + wc);
    *(device half4 *)(out + o_base) = v0;
    *(device half4 *)(out + o_base + 32ul) = v1;
}
template [[host_name("kernel_evon_deq_q4_k_f16")]] kernel void kernel_evon_deq_k_f16_t<false>(constant uint2&, device const uchar*, device half*, uint2);
template [[host_name("kernel_evon_deq_q5_k_f16")]] kernel void kernel_evon_deq_k_f16_t<true>(constant uint2&, device const uchar*, device half*, uint2);

kernel void kernel_evon_mm_f16_sram_64x64_s8_k32(
        constant EvbMmArgs &args [[buffer(0)]],
        device const half *w_f16 [[buffer(1)]],
        device const half *x_f16 [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint STR = 40u; // 32 + 8 halfs padding (16B-aligned uint4 loads)
    threadgroup half tg_w[64u * STR]; // 5,120 B
    threadgroup half tg_x[64u * STR]; // 5,120 B -> 10,240 B total
    const uint row_base = tg.x * 64u, b_base = tg.y * 64u;
    if (row_base >= args.n || b_base >= args.n_tok) return;
    const uint k = args.k;
    const uint sg_n = sg >> 2u; // 0..1 (32 rows each)
    const uint sg_m = sg & 3u;  // 0..3 (16 toks each)
    simdgroup_matrix<float, 8, 8> acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint lr = tid >> 2u;        // 0..63
    const uint lc8 = (tid & 3u) << 3u; // 0,8,16,24
    const uint gr_ld = min(row_base + lr, args.n - 1u);
    const uint gb_ld = min(b_base + lr, args.n_tok - 1u);
    device const half *wp = w_f16 + ulong(gr_ld) * ulong(k) + lc8;
    device const half *xp = x_f16 + ulong(gb_ld) * ulong(k) + lc8;
    threadgroup uint4 *tw = (threadgroup uint4 *)(tg_w + lr * STR + lc8);
    threadgroup uint4 *tx = (threadgroup uint4 *)(tg_x + lr * STR + lc8);

    for (uint kk = 0u; kk < k; kk += 32u) {
        *tw = *(device const uint4 *)(wp + kk);
        *tx = *(device const uint4 *)(xp + kk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint u = 0u; u < 32u; u += 8u) {
            simdgroup_matrix<half, 8, 8> mw[4], mx[2];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                simdgroup_load(mw[i], tg_w + (sg_n * 4u + i) * 8u * STR + u, STR, ulong2(0), false);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_load(mx[j], tg_x + (sg_m * 2u + j) * 8u * STR + u, STR, ulong2(0), true);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mw[i], mx[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint gr = row_base + (sg_n * 4u + i) * 8u + sg_r;
        if (gr >= args.n) continue;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const uint b0 = b_base + (sg_m * 2u + j) * 8u + sg_c, b1 = b0 + 1u;
            const auto t = acc[i][j].thread_elements();
            if (b0 < args.n_tok) y[ulong(b0) * ulong(args.n) + gr] = t[0];
            if (b1 < args.n_tok) y[ulong(b1) * ulong(args.n) + gr] = t[1];
        }
    }
}

// v0.1.37 Step 2: Zero-panel in-kernel TG-SRAM 64x64_s8_k64 dense Q4_K/Q5_K GEMM
//   - 0 B extra VRAM, 0 extra launches, 0 RAW/WAR panel barriers
//   - 256 threads = 64 rows x 4 (dequant w -> tg_w) AND 64 toks x 4 x 2 uint4 (stage x -> tg_x)
//   - 8 SGs = 2 sg_n x 4 sg_m -> 8 float8x8 accs/SG (acc[4][2])
//   - SRAM: tg_w[64*68] (8,704 B) + tg_x[64*72] (9,216 B) = 17,920 B (17.5 KiB)
//   - Exact diff_bits == 0 vs kernel_evon_mm_k_h16_tiled_t<IS_Q5K, 32, 128>
template <bool IS_Q5K>
kernel void kernel_evon_mm_k_h16_sram_64x64_s8_t(
        constant EvbMmArgs &args [[buffer(0)]],
        device const uchar *w    [[buffer(1)]],
        device const half *x     [[buffer(2)]],
        device float *y          [[buffer(3)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint STR_W = 68u;
    constexpr uint STR_X = 72u;
    const uint row_base = tg.x * 64u;
    const uint b_base = tg.y * 64u;
    if (row_base >= args.n || b_base >= args.n_tok) return;
    const uint k = args.k;
    const uint nb = k >> 8u;
    const ulong bb_sz = IS_Q5K ? 176ul : 144ul;
    const ulong rb = ulong(nb) * bb_sz;
    const uint q_off = IS_Q5K ? 48u : 16u;

    threadgroup half tg_w[64u * STR_W]; // 8,704 B
    threadgroup half tg_x[64u * STR_X]; // 9,216 B -> 17,920 B total
    simdgroup_matrix<float, 8, 8> acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wr = tid >> 2u, wc = (tid & 3u) << 3u;
    const uint sg_n = sg >> 2u; // 0..1 (32 rows each)
    const uint sg_m = sg & 3u;  // 0..3 (16 toks each)
    const uint row = min(row_base + wr, args.n - 1u);
    const bool valid_r = (row_base + wr) < args.n;
    device const uchar *w_row = w + ulong(row) * rb;
    const uint gb = min(b_base + wr, args.n_tok - 1u);
    device const half *x_row = x + ulong(gb) * ulong(k) + wc;

    threadgroup half4 *dst0 = (threadgroup half4 *)(tg_w + wr * STR_W + wc);
    threadgroup half4 *dst1 = dst0 + 8u;
    threadgroup uint4 *tx0 = (threadgroup uint4 *)(tg_x + wr * STR_X + wc);
    threadgroup uint4 *tx1 = (threadgroup uint4 *)(tg_x + wr * STR_X + wc + 32u);

    for (uint ib = 0u; ib < nb; ++ib) {
        device const uchar *blk = w_row + ulong(ib) * bb_sz;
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
        uint2 hv = (IS_Q5K && valid_r) ? *(device const uint2 *)(blk + 16u + wc) : uint2(0u);
        const uchar4 h0 = as_type<uchar4>(hv.x), h1 = as_type<uchar4>(hv.y);
        uint2 qc = valid_r ? *(device const uint2 *)(blk + q_off + wc) : uint2(0u);
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            const uint k_base = (ib << 8u) + (ch << 6u);
            *tx0 = *(device const uint4 *)(x_row + k_base);
            *tx1 = *(device const uint4 *)(x_row + k_base + 32u);
            if (valid_r) {
                const uchar4 q0 = as_type<uchar4>(qc.x), q1 = as_type<uchar4>(qc.y);
                const half d0h = half(ds[ch * 2u]), m0h = half(ms[ch * 2u]);
                const half d1h = half(ds[ch * 2u + 1u]), m1h = half(ms[ch * 2u + 1u]);
                if (IS_Q5K) {
                    const uint mk0 = 1u << (ch * 2u), mk1 = 1u << (ch * 2u + 1u);
                    dst0[0] = fma(half4(uint4(q0 & 15u) | select(uint4(0u), uint4(16u), (uint4(h0) & mk0) != 0u)), d0h, m0h);
                    dst0[1] = fma(half4(uint4(q1 & 15u) | select(uint4(0u), uint4(16u), (uint4(h1) & mk0) != 0u)), d0h, m0h);
                    dst1[0] = fma(half4(uint4(q0 >> 4u) | select(uint4(0u), uint4(16u), (uint4(h0) & mk1) != 0u)), d1h, m1h);
                    dst1[1] = fma(half4(uint4(q1 >> 4u) | select(uint4(0u), uint4(16u), (uint4(h1) & mk1) != 0u)), d1h, m1h);
                } else {
                    dst0[0] = fma(half4(q0 & 15u), d0h, m0h);
                    dst0[1] = fma(half4(q1 & 15u), d0h, m0h);
                    dst1[0] = fma(half4(q0 >> 4u), d1h, m1h);
                    dst1[1] = fma(half4(q1 >> 4u), d1h, m1h);
                }
            } else {
                dst0[0] = half4(0.0h); dst0[1] = half4(0.0h);
                dst1[0] = half4(0.0h); dst1[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ch < 3u && valid_r) qc = *(device const uint2 *)(blk + q_off + ((ch + 1u) << 5u) + wc);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> mw[4], mx[2];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i)
                    simdgroup_load(mw[i], tg_w + (sg_n * 4u + i) * 8u * STR_W + ks, STR_W, ulong2(0), false);
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_load(mx[j], tg_x + (sg_m * 2u + j) * 8u * STR_X + ks, STR_X, ulong2(0), true);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], mw[i], mx[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint gr = row_base + (sg_n * 4u + i) * 8u + sg_r;
        if (gr >= args.n) continue;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const uint b0 = b_base + (sg_m * 2u + j) * 8u + sg_c, b1 = b0 + 1u;
            const auto t = acc[i][j].thread_elements();
            if (b0 < args.n_tok) y[ulong(b0) * ulong(args.n) + gr] = t[0];
            if (b1 < args.n_tok) y[ulong(b1) * ulong(args.n) + gr] = t[1];
        }
    }
}
template [[host_name("kernel_evon_mm_q4_k_h16_sram_64x64_s8")]] kernel void kernel_evon_mm_k_h16_sram_64x64_s8_t<false>(constant EvbMmArgs&, device const uchar*, device const half*, device float*, uint2, uint, uint, uint);
template [[host_name("kernel_evon_mm_q5_k_h16_sram_64x64_s8")]] kernel void kernel_evon_mm_k_h16_sram_64x64_s8_t<true>(constant EvbMmArgs&, device const uchar*, device const half*, device float*, uint2, uint, uint, uint);

// ===========================================================================
// v0.1.39 (FRN-053): Strided F16-Panel GEMM for blk.40 MTP KV-Sync
//   - mode=0: zero-init -> FP32 y_out (e_norm half of 5-GEMM eh_proj)
//   - mode=1: pre-loop acc seed from y_init -> FP32 y_out (4x h_s, diff_bits==0 vs 32x128)
//   - mode=2: zero-init -> half(silu(v * 0.25f)) (256x8192 blk.40 hc_attn_down -> lo_f16)
//   - 10,240 B TG SRAM, max_tg=896 on M2 Max / M1 Pro (256 threads = 2x4 SGs)
// ===========================================================================
struct EvbEhF16Args {
    uint n_tok;
    uint k;
    uint n;
    uint w_stride;
    uint w_col_off;
    uint x_stride;
    uint x_col_off;
    uint y_stride;
    uint y_col_off;
    uint mode;
};

kernel void kernel_evon_eh_f16_ws_64x64_k32(
        constant EvbEhF16Args &args [[buffer(0)]],
        device const half *w        [[buffer(1)]],
        device const half *x        [[buffer(2)]],
        device const float *y_init  [[buffer(3)]],
        device float *y_out         [[buffer(4)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg    [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint STR = 40u;
    const uint row_base = tg.x * 64u, b_base = tg.y * 64u;
    if (row_base >= args.n || b_base >= args.n_tok) return;
    const uint K = args.k, N = args.n, WS = args.w_stride, XS = args.x_stride, YS = args.y_stride;
    const uint sg_n = sg >> 2u;
    const uint sg_m = sg & 3u;

    threadgroup half tg_w[64u * STR];
    threadgroup half tg_x[64u * STR];

    simdgroup_matrix<float, 8, 8> acc[4][2];
    if (args.mode == 1u) {
        threadgroup float *my_o = ((threadgroup float *)tg_w) + sg * 64u;
        const uint b_end = min(b_base + 64u, args.n_tok);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint rb0 = row_base + (sg_n * 4u + i) * 8u;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint bb0 = b_base + (sg_m * 2u + j) * 8u;
                for (uint idx = lane; idx < 64u; idx += 32u) {
                    const uint r = idx >> 3u, c = idx & 7u;
                    const uint gb = bb0 + c, gr = rb0 + r;
                    my_o[idx] = (gb < b_end && gr < N) ? y_init[ulong(gb) * ulong(N) + gr] : 0.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(acc[i][j], my_o, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint lr = tid >> 2u;
    const uint lc8 = (tid & 3u) << 3u;
    const uint r_gl = min(row_base + lr, N - 1u);
    const uint b_gl = min(b_base + lr, args.n_tok - 1u);
    const bool vr = (row_base + lr) < N;
    const bool vb = (b_base + lr) < args.n_tok;
    device const half *wp = w + ulong(r_gl) * ulong(WS) + ulong(args.w_col_off + lc8);
    device const half *xp = x + ulong(b_gl) * ulong(XS) + ulong(args.x_col_off + lc8);
    threadgroup uint4 *tw = (threadgroup uint4 *)(tg_w + lr * STR + lc8);
    threadgroup uint4 *tx = (threadgroup uint4 *)(tg_x + lr * STR + lc8);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        *tw = vr ? *(device const uint4 *)(wp + k0) : uint4(0u);
        *tx = vb ? *(device const uint4 *)(xp + k0) : uint4(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> mw[4], mx[2];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                simdgroup_load(mw[i], tg_w + (sg_n * 4u + i) * 8u * STR + ks, STR, ulong2(0), false);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_load(mx[j], tg_x + (sg_m * 2u + j) * 8u * STR + ks, STR, ulong2(0), true);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_multiply_accumulate(acc[i][0], mw[i], mx[0], acc[i][0]);
                simdgroup_multiply_accumulate(acc[i][1], mw[i], mx[1], acc[i][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint sg_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint sg_c = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
    if (args.mode == 2u) {
        device half *yh = (device half *)y_out;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint gr = row_base + (sg_n * 4u + i) * 8u + sg_r;
            if (gr >= N) continue;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint b0 = b_base + (sg_m * 2u + j) * 8u + sg_c, b1 = b0 + 1u;
                const auto t = acc[i][j].thread_elements();
                if (b0 < args.n_tok) yh[ulong(b0) * ulong(YS) + args.y_col_off + gr] = half(evb_silu(t[0] * 0.25f));
                if (b1 < args.n_tok) yh[ulong(b1) * ulong(YS) + args.y_col_off + gr] = half(evb_silu(t[1] * 0.25f));
            }
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint gr = row_base + (sg_n * 4u + i) * 8u + sg_r;
            if (gr >= N) continue;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint b0 = b_base + (sg_m * 2u + j) * 8u + sg_c, b1 = b0 + 1u;
                const auto t = acc[i][j].thread_elements();
                if (b0 < args.n_tok) y_out[ulong(b0) * ulong(YS) + args.y_col_off + gr] = t[0];
                if (b1 < args.n_tok) y_out[ulong(b1) * ulong(YS) + args.y_col_off + gr] = t[1];
            }
        }
    }
}
