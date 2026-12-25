
// ===========================================================================
// Spill-Free Single-Layer Persistent Dense Core + Top-8 Router (Stage 2B-2.5)
// Keeps Stage 2B-1.5's exact rMAX<=79 budget (STKL=0, STKS=0!) by keeping the
// register-heavy IQ1/IQ2 MoE kernels in dedicated adjacent dispatches inside
// the same Metal CommandBuffer / ComputeCommandEncoder.
// ===========================================================================

constant uint OFF_MOE_MID     = 38400u; // 4096 floats (8 experts * 512)
constant uint OFF_MOE_EXP_IDS = 42496u; //   16 u32s (8 used)
constant uint OFF_MOE_EXP_W   = 42512u; //   16 floats (8 used)

struct EvonPersistentMoeLayerDesc {
    uint is_recr;
    uint gdn_slot;
    ulong hc_attn_down_off;       // Q8_0 [8192, 260]
    ulong hc_attn_up_off;         // Q4_K [256, 8192]
    ulong hc_attn_norm_off;       // F32  [8192]
    ulong hc_ffn_down_off;        // Q8_0 [8192, 260]
    ulong hc_ffn_up_off;          // Q4_K [256, 8192]
    ulong hc_ffn_norm_off;        // F32  [8192]
    ulong attn_qkv_gate_off;      // Q4_K [2048, 12288] (if is_recr)
    ulong ssm_beta_alpha_off;     // Q8_0 [2048, 64]    (if is_recr)
    ulong ssm_conv1d_off;         // F32  [4, 8192]     (if is_recr)
    ulong ssm_dt_off;             // F32  [32]          (if is_recr)
    ulong ssm_a_off;              // F32  [32]          (if is_recr)
    ulong ssm_norm_off;           // F32  [128]         (if is_recr)
    ulong ssm_out_off;            // Q4_K [4096, 2048]  (if is_recr)
    ulong ffn_gate_inp_off;       // F32  [2048, 256]
    ulong ffn_gate_inp_shexp_off; // F32  [2048]
    ulong ffn_gate_shexp_off;     // Q8_0 [2048, 512]
    ulong ffn_up_shexp_off;       // Q8_0 [2048, 512]
    ulong ffn_down_shexp_off;     // Q8_0 [512, 2048]
    ulong ffn_gate_exps_off;      // [2048, 512, 256]
    ulong ffn_up_exps_off;        // [2048, 512, 256]
    ulong ffn_down_exps_off;      // [512, 2048, 256]
    ulong moe_gate_exp_bytes;
    ulong moe_down_exp_bytes;
    uint moe_gate_dtype;          // 16=IQ2_XXS, 19=IQ1_S, 29=IQ1_M
    uint moe_down_dtype;          // 16=IQ2_XXS, 17=IQ2_XS
    uint n_ff_exp;                // 512
    uint _pad_moe;
};

struct EvonPersistentLayerStepArgs {
    uint layer_idx;
    uint n_tgs;
    uint n_expert;
    uint top_k;
    uint do_prev_ffn_hc_post; // 1 for il > 0 (or finalization)
    uint finalize_only;       // 1 after last layer's moe_down_merge
    float rms_eps;
    uint phase_mode;          // 0=FULL_LAYER, 1=ATTN_PRE_ONLY, 2=ATTN_POST_AND_FFN
};

[[max_total_threads_per_threadgroup(640)]]
kernel void kernel_evon_persistent_layer_pre_moe(
        constant EvonPersistentLayerStepArgs &args     [[buffer(0)]],
        device const EvonPersistentMoeLayerDesc *descs [[buffer(1)]],
        device const uchar *weights                    [[buffer(2)]],
        coherent(device) device float *scratch         [[buffer(3)]],
        device const float *conv_in                    [[buffer(4)]],
        device float *conv_out                         [[buffer(5)]],
        device float *ssm_state                        [[buffer(6)]],
        device atomic_uint *bar_state                  [[buffer(7)]],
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

    const uint n_sg = tpg >> 5u;
    const uint total_sg = n_tgs * n_sg;
    const uint sg_global = tg_id * n_sg + sg;
    const float eps = args.rms_eps;

    threadgroup float tg_x[4096];
    threadgroup float *tg_q      = tg_x +   0u;
    threadgroup float *tg_k      = tg_x + 128u;
    threadgroup float *tg_v      = tg_x + 256u;
    threadgroup float *tg_y      = tg_x + 384u;
    threadgroup float *tg_red    = tg_x + 512u;
    threadgroup float *tg_scalar = tg_x + 544u;

    device const EvonPersistentMoeLayerDesc &d = descs[args.layer_idx];

    // 0. Fuse previous layer's FFN HC_POST (+ current layer's hc_attn_norm) at dispatch head
    if (args.do_prev_ffn_hc_post != 0u && args.phase_mode != 2u) {
        if (tg_id < 4u) {
            const uint base = tg_id * 2048u;
            const float inj_s = (scratch + OFF_INJ)[tg_id];
            coherent(device) device float4 *rr4 = (coherent(device) device float4 *)((scratch + OFF_RES_HC) + base);
            coherent(device) device const float4 *b4 = (coherent(device) device const float4 *)(scratch + OFF_BLK_OUT);

            if (args.finalize_only != 0u) {
                for (uint i = tid; i < 512u; i += tpg) {
                    rr4[i] = fma(b4[i], inj_s, rr4[i]);
                }
            } else {
                device const float4 *wr4 = (device const float4 *)((device const float *)(weights + d.hc_attn_norm_off) + base);
                coherent(device) device float4 *yr4 = (coherent(device) device float4 *)((scratch + OFF_XN) + base);
                float sum_sq = 0.0f;
                for (uint i = tid; i < 512u; i += tpg) {
                    const float4 v = fma(b4[i], inj_s, rr4[i]);
                    rr4[i] = v;
                    sum_sq = fma(dot(v, v), 1.0f, sum_sq);
                }
                sum_sq = simd_sum(sum_sq);
                if (lane == 0u) tg_red[sg] = sum_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total_sq = (sg == 0u) ? simd_sum(lane < n_sg ? tg_red[lane] : 0.0f) : 0.0f;
                if (tid == 0u) tg_scalar[0] = 1.0f / sqrt(total_sq / 2048.0f + eps);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float inv_rms = tg_scalar[0];
                for (uint i = tid; i < 512u; i += tpg) {
                    yr4[i] = (rr4[i] * inv_rms) * wr4[i];
                }
            }
        }
        if (args.finalize_only != 0u) return;
        evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);
    }

    // 1. Attn HC down (Q8_0 [8192, 260] + EVHC) & 2. Attn HC up_mix (Q4_K [256, 8192])
    if (args.phase_mode != 2u) {
        evp_hc_down_tg_coop(weights + d.hc_attn_down_off, scratch + OFF_XN, scratch + OFF_LO, scratch + OFF_INJ,
                            tg_x, tg_id, n_tgs, tid, tpg, sg, n_sg, lane);
        evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

        evp_load_tg(tg_x, scratch + OFF_LO, 256u, tid, tpg);
        evp_hc_up_mix(weights + d.hc_attn_up_off, tg_x, scratch + OFF_XN, scratch + OFF_MIXED, sg_global, total_sg, lane);
        if (args.phase_mode == 1u) {
            if (tg_id == 0u && tid == 0u) {
                atomic_store_explicit(bar_sense, 0u, memory_order_relaxed);
            }
            return;
        }
        evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);
    }

    // 3. DeltaNet linear attention (is_recr == 1) OR QSA Attn HC_POST + hc_ffn_norm (phase_mode == 2)
    if (args.phase_mode == 2u) {
        if (tg_id < 4u) {
            const uint base = tg_id * 2048u;
            const float inj_s = (scratch + OFF_INJ)[tg_id];
            coherent(device) device float4 *rr4 = (coherent(device) device float4 *)((scratch + OFF_RES_HC) + base);
            coherent(device) device const float4 *b4 = (coherent(device) device const float4 *)(scratch + OFF_BLK_OUT);
            device const float4 *wr4 = (device const float4 *)((device const float *)(weights + d.hc_ffn_norm_off) + base);
            coherent(device) device float4 *yr4 = (coherent(device) device float4 *)((scratch + OFF_XN) + base);

            float sum_sq = 0.0f;
            for (uint i = tid; i < 512u; i += tpg) {
                const float4 v = fma(b4[i], inj_s, rr4[i]);
                rr4[i] = v;
                sum_sq = fma(dot(v, v), 1.0f, sum_sq);
            }
            sum_sq = simd_sum(sum_sq);
            if (lane == 0u) tg_red[sg] = sum_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total_sq = (sg == 0u) ? simd_sum(lane < n_sg ? tg_red[lane] : 0.0f) : 0.0f;
            if (tid == 0u) tg_scalar[0] = 1.0f / sqrt(total_sq / 2048.0f + eps);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = tg_scalar[0];
            for (uint i = tid; i < 512u; i += tpg) {
                yr4[i] = (rr4[i] * inv_rms) * wr4[i];
            }
        }
        evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);
    } else if (d.is_recr != 0u) {
        evp_load_tg(tg_x, scratch + OFF_MIXED, 2048u, tid, tpg);
        device const uchar *w_qkv = weights + d.attn_qkv_gate_off;
        for (uint row0 = sg_global * 4u; row0 < 12288u; row0 += total_sg * 4u) {
            float acc[4];
            evp_q4_k_row_dot<4u>(w_qkv, tg_x, 2048u, 12288u, row0, lane, acc);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u && row0 + r < 12288u) (scratch + OFF_QKVZ)[row0 + r] = s;
            }
        }
        if (sg_global * 4u < 64u) {
            const uint row0 = sg_global * 4u;
            float acc[4];
            evp_q8_0_row_dot<4u>(weights + d.ssm_beta_alpha_off, tg_x, 2048u, 64u, row0, lane, acc);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u && row0 + r < 64u) (scratch + OFF_BA)[row0 + r] = s;
            }
        }
        evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

        device const float *conv_w = (device const float *)(weights + d.ssm_conv1d_off);
        device const float *ssm_dt = (device const float *)(weights + d.ssm_dt_off);
        device const float *ssm_a  = (device const float *)(weights + d.ssm_a_off);
        device const float *ssm_n  = (device const float *)(weights + d.ssm_norm_off);
        const ulong cv_base = ulong(d.gdn_slot) * 3ul * 8192ul;
        const ulong st_base = ulong(d.gdn_slot) * 32ul * 16384ul;
        device const float *c_in  = conv_in + cv_base;
        device float       *c_out = conv_out + cv_base;
        device float       *st    = ssm_state + st_base;
        coherent(device) device float *qkvz    = scratch + OFF_QKVZ;
        coherent(device) device float *ba      = scratch + OFF_BA;
        coherent(device) device float *gdn_out = scratch + OFF_GDN_OUT;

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

        evp_load_tg(tg_x, scratch + OFF_GDN_OUT, 4096u, tid, tpg);
        device const uchar *w_sout = weights + d.ssm_out_off;
        for (uint row0 = sg_global * 4u; row0 < 2048u; row0 += total_sg * 4u) {
            float acc[4];
            evp_q4_k_row_dot<4u>(w_sout, tg_x, 4096u, 2048u, row0, lane, acc);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u && row0 + r < 2048u) (scratch + OFF_BLK_OUT)[row0 + r] = s;
            }
        }
        evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

        if (tg_id < 4u) {
            const uint base = tg_id * 2048u;
            const float inj_s = (scratch + OFF_INJ)[tg_id];
            coherent(device) device float4 *rr4 = (coherent(device) device float4 *)((scratch + OFF_RES_HC) + base);
            coherent(device) device const float4 *b4 = (coherent(device) device const float4 *)(scratch + OFF_BLK_OUT);
            device const float4 *wr4 = (device const float4 *)((device const float *)(weights + d.hc_ffn_norm_off) + base);
            coherent(device) device float4 *yr4 = (coherent(device) device float4 *)((scratch + OFF_XN) + base);

            float sum_sq = 0.0f;
            for (uint i = tid; i < 512u; i += tpg) {
                const float4 v = fma(b4[i], inj_s, rr4[i]);
                rr4[i] = v;
                sum_sq = fma(dot(v, v), 1.0f, sum_sq);
            }
            sum_sq = simd_sum(sum_sq);
            if (lane == 0u) tg_red[sg] = sum_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total_sq = (sg == 0u) ? simd_sum(lane < n_sg ? tg_red[lane] : 0.0f) : 0.0f;
            if (tid == 0u) tg_scalar[0] = 1.0f / sqrt(total_sq / 2048.0f + eps);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = tg_scalar[0];
            for (uint i = tid; i < 512u; i += tpg) {
                yr4[i] = (rr4[i] * inv_rms) * wr4[i];
            }
        }
        evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);
    }

    // 4. FFN HC down -> up_mix
    evp_hc_down_tg_coop(weights + d.hc_ffn_down_off, scratch + OFF_XN, scratch + OFF_LO, scratch + OFF_INJ,
                        tg_x, tg_id, n_tgs, tid, tpg, sg, n_sg, lane);
    evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

    evp_load_tg(tg_x, scratch + OFF_LO, 256u, tid, tpg);
    evp_hc_up_mix(weights + d.hc_ffn_up_off, tg_x, scratch + OFF_XN, scratch + OFF_MIXED, sg_global, total_sg, lane);
    evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

    // 5. Concurrent F32 router [2048, 256] + shexp_gate + Q8_0 shexp gate/up/SiLU
    evp_load_tg(tg_x, scratch + OFF_MIXED, 2048u, tid, tpg);
    device const float *w_r = (device const float *)(weights + d.ffn_gate_inp_off);
    threadgroup const float4 *x4 = (threadgroup const float4 *)tg_x;
    device const uchar *wg_sh = weights + d.ffn_gate_shexp_off;
    device const uchar *wu_sh = weights + d.ffn_up_shexp_off;
    if (total_sg == 640u) {
        if (sg_global < 128u) {
            const uint row0 = sg_global * 2u;
            device const float4 *wr0 = (device const float4 *)(w_r + ulong(row0) * 2048ul);
            device const float4 *wr1 = (device const float4 *)(w_r + ulong(row0 + 1u) * 2048ul);
            float a0 = 0.0f, a1 = 0.0f;
            for (uint j = lane; j < 512u; j += 32u) {
                const float4 xv = x4[j];
                a0 = fma(dot(wr0[j], xv), 1.0f, a0);
                a1 = fma(dot(wr1[j], xv), 1.0f, a1);
            }
            const float s0 = simd_sum(a0);
            const float s1 = simd_sum(a1);
            if (lane == 0u) {
                (scratch + OFF_ROUTER_LOGIT)[row0] = s0;
                (scratch + OFF_ROUTER_LOGIT)[row0 + 1u] = s1;
            }
            if (sg_global == 0u) {
                device const float4 *ws4 = (device const float4 *)(weights + d.ffn_gate_inp_shexp_off);
                float acc = 0.0f;
                for (uint j = lane; j < 512u; j += 32u) acc += dot(ws4[j], x4[j]);
                const float s = simd_sum(acc);
                if (lane == 0u) (scratch + OFF_SHEXP_GATE)[0] = evp_sigmoid(s);
            }
        } else {
            const uint row = sg_global - 128u;
            float ag[1], au[1];
            evp_q8_0_row_dot<1u>(wg_sh, tg_x, 2048u, 512u, row, lane, ag);
            evp_q8_0_row_dot<1u>(wu_sh, tg_x, 2048u, 512u, row, lane, au);
            const float g = simd_sum(ag[0]);
            const float u = simd_sum(au[0]);
            if (lane == 0u) (scratch + OFF_SHEXP_MID)[row] = evp_silu(g) * u;
        }
    } else {
        for (uint row = sg_global; row < args.n_expert; row += total_sg) {
            device const float4 *wr4 = (device const float4 *)(w_r + ulong(row) * 2048ul);
            float acc = 0.0f;
            for (uint j = lane; j < 512u; j += 32u) acc = fma(dot(wr4[j], x4[j]), 1.0f, acc);
            const float s = simd_sum(acc);
            if (lane == 0u) (scratch + OFF_ROUTER_LOGIT)[row] = s;
        }
        if (sg_global == 0u) {
            device const float4 *ws4 = (device const float4 *)(weights + d.ffn_gate_inp_shexp_off);
            float acc = 0.0f;
            for (uint j = lane; j < 512u; j += 32u) acc += dot(ws4[j], x4[j]);
            const float s = simd_sum(acc);
            if (lane == 0u) (scratch + OFF_SHEXP_GATE)[0] = evp_sigmoid(s);
        }
        for (uint row0 = sg_global * 2u; row0 < 512u; row0 += total_sg * 2u) {
            float ag[2], au[2];
            evp_q8_0_row_dot<2u>(wg_sh, tg_x, 2048u, 512u, row0, lane, ag);
            evp_q8_0_row_dot<2u>(wu_sh, tg_x, 2048u, 512u, row0, lane, au);
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const float g = simd_sum(ag[r]);
                const float u = simd_sum(au[r]);
                if (lane == 0u && row0 + r < 512u) (scratch + OFF_SHEXP_MID)[row0 + r] = evp_silu(g) * u;
            }
        }
    }
    evon_grid_barrier(bar_count, bar_sense, n_tgs, tid, local_sense);

    // 6. Fuse Top-8 routing (tg_id==0, sg==0) BEFORE loading tg_x[0..511] for shexp_down,
    //    resetting bar_sense=0 cleanly (no subsequent grid barrier in this dispatch!).
    if (tg_id == 0u && sg == 0u) {
        threadgroup uint tg_ids[16];
        threadgroup float tg_w[16];
        eviq_route_top8_sg0(
            (device const float *)(scratch + OFF_ROUTER_LOGIT),
            args.n_expert,
            args.top_k,
            lane,
            tg_x + 2048u,
            tg_ids,
            tg_w);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < args.top_k) {
            ((coherent(device) device uint *)(scratch + OFF_MOE_EXP_IDS))[lane] = tg_ids[lane];
            (scratch + OFF_MOE_EXP_W)[lane] = tg_w[lane];
        }
        if (lane == 0u) {
            atomic_store_explicit(bar_sense, 0u, memory_order_relaxed);
        }
    }

    evp_load_tg(tg_x, scratch + OFF_SHEXP_MID, 512u, tid, tpg);
    device const uchar *wd_sh = weights + d.ffn_down_shexp_off;
    const float sg_val = (scratch + OFF_SHEXP_GATE)[0];
    for (uint row0 = sg_global * 4u; row0 < 2048u; row0 += total_sg * 4u) {
        float acc[4];
        evp_q8_0_row_dot<4u>(wd_sh, tg_x, 512u, 2048u, row0, lane, acc);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u && row0 + r < 2048u) (scratch + OFF_BLK_OUT)[row0 + r] = s * sg_val;
        }
    }
}
