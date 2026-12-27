//! Stage 2C-3E: Exact per-phase GPU time & bandwidth profiler across all 40 layers
//! for `B=1`, `B=2`, `B=3`, and `B=8` (plus unique MoE expert overlap stats).

#[cfg(target_os = "macos")]
fn main() {
    use std::collections::HashSet;
    use std::path::PathBuf;

    use evon_core::{DType, QsaKvMode};
    use evon_gguf::{GgufFile, Qwen4GgufMeta};
    use evon_metal::batch::{
        qsa_grouped_n_splits, EvbGdnConvArgs, EvbGdnConvSsmArgs, EvbGdnEvdnArgs,
        EvbGdnEvdnSsmOutArgs, EvbGdnSsmArgs, EvbHcDownArgs, EvbHcNormArgs, EvbHcUpArgs, EvbMmArgs,
        EvbRouteTop8Args, EvbRouterShexpArgs,
    };
    use evon_metal::{
        command_buffer_gpu_seconds, BatchLogitsMode, EvonMetalContext, ModelHeadOffsets,
        MoeDownMergeArgs, MoeGateUpArgs, MoeGateUpP1dArgs, MoeGateUpRoutedArgs, MoeGroupSortArgs,
        PersistentMoeLayerDesc, PleGateConvArgs, PleLayerOffsets, PleProjArgs, QsaAttnBatchArgs,
        QsaLayerOffsets, QsaSelArgs, QsaSelBatchArgs, Qwen4BatchScratch, Qwen4MetalState,
    };
    use metal::{MTLDispatchType, MTLSize};
    use serde_json::json;

    fn map_moe_dtype(dt: DType) -> u32 {
        match dt {
            DType::Iq2Xxs => 16,
            DType::Iq2Xs => 17,
            DType::Iq1S => 19,
            DType::Iq1M => 29,
            DType::Q4K => 12,
            other => panic!("unsupported MoE dtype {other:?}"),
        }
    }

    let model_dir = PathBuf::from(
        std::env::var("EVON_MODEL_DIR").expect("set EVON_MODEL_DIR to iq1-research-v1 directory"),
    );
    let max_ctx: usize = 82_944;
    let s1 = GgufFile::open(model_dir.join("evon-00001-of-00002.gguf")).expect("open shard1");
    let meta = Qwen4GgufMeta::from_gguf(&s1).expect("meta");
    let ctx = EvonMetalContext::new().expect("metal ctx");
    let zview = ctx.map_zero_copy(s1.as_bytes()).expect("map shard1");
    let weights = zview.single_buffer().expect("single buf");

    let off_of = |name: &str| -> (u64, DType, u64) {
        let info = s1
            .tensor(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        let off = s1.tensor_file_offset(info).expect("file off");
        let len = s1.tensor_byte_len(info).expect("len");
        let (_buf, boff) = zview.resolve(off, len).expect("resolve");
        (boff, info.dtype, len as u64)
    };

    let mut layer_descs = Vec::with_capacity(meta.n_layers);
    let mut qsa_layers = Vec::with_capacity(meta.n_qsa_layers());
    let mut gdn_slot = 0u32;
    let mut qsa_slot = 0usize;

    // Accumulate exact static weight byte totals across 40 layers
    let mut bytes_hc_down = 0u64;
    let mut bytes_hc_up = 0u64;
    let mut bytes_gdn_qkvz = 0u64;
    let mut bytes_gdn_ba = 0u64;
    let mut bytes_gdn_out = 0u64;
    let mut bytes_qsa_qkv = 0u64;
    let mut bytes_qsa_idx = 0u64;
    let mut bytes_qsa_out = 0u64;
    let mut bytes_router_shexp_gu = 0u64;
    let mut bytes_shexp_down = 0u64;
    let mut bytes_moe_gate_1exp_sum = 0u64;
    let mut bytes_moe_down_1exp_sum = 0u64;

    for il in 0..meta.n_layers {
        let p = |suf: &str| format!("blk.{il}.{suf}");
        let is_recr = meta.recurrent_layers[il];
        let (hc_ad, _, l_ad) = off_of(&p("hc_attn_down_inject.weight"));
        let (hc_au, _, l_au) = off_of(&p("hc_attn_up.weight"));
        let (hc_an, _, _) = off_of(&p("hc_attn_norm.weight"));
        let (hc_fd, _, l_fd) = off_of(&p("hc_ffn_down_inject.weight"));
        let (hc_fu, _, l_fu) = off_of(&p("hc_ffn_up.weight"));
        let (hc_fn, _, _) = off_of(&p("hc_ffn_norm.weight"));
        bytes_hc_down += l_ad + l_fd;
        bytes_hc_up += l_au + l_fu;

        let (qkv_off, ba_off, cv_off, dt_off, a_off, sn_off, so_off, cur_gdn) = if is_recr {
            let s = gdn_slot;
            gdn_slot += 1;
            let (qo, _, lqo) = off_of(&p("attn_qkv_gate.weight"));
            let (bo, _, lbo) = off_of(&p("ssm_beta_alpha.weight"));
            let (cvo, _, _) = off_of(&p("ssm_conv1d.weight"));
            let (dto, _, _) = off_of(&p("ssm_dt.bias"));
            let (ao, _, _) = off_of(&p("ssm_a"));
            let (sno, _, _) = off_of(&p("ssm_norm.weight"));
            let (soo, _, lsoo) = off_of(&p("ssm_out.weight"));
            bytes_gdn_qkvz += lqo;
            bytes_gdn_ba += lbo;
            bytes_gdn_out += lsoo;
            (qo, bo, cvo, dto, ao, sno, soo, s)
        } else {
            let qs = qsa_slot;
            qsa_slot += 1;
            let (qo, _, lq) = off_of(&p("attn_q.weight"));
            let (ko, _, lk) = off_of(&p("attn_k.weight"));
            let (vo, _, lv) = off_of(&p("attn_v.weight"));
            let (oo, _, lo) = off_of(&p("attn_output.weight"));
            let (iqo, _, liq) = off_of(&p("indexer.q_proj.weight"));
            let (iko, _, lik) = off_of(&p("indexer.k_proj.weight"));
            bytes_qsa_qkv += lq + lk + lv;
            bytes_qsa_idx += liq + lik;
            bytes_qsa_out += lo;
            qsa_layers.push(QsaLayerOffsets {
                layer_idx: il,
                qsa_slot: qs,
                attn_q_off: qo,
                attn_k_off: ko,
                attn_v_off: vo,
                attn_out_off: oo,
                q_norm_off: off_of(&p("attn_q_norm.weight")).0,
                k_norm_off: off_of(&p("attn_k_norm.weight")).0,
                idx_q_off: iqo,
                idx_k_off: iko,
                idx_q_norm_off: off_of(&p("indexer.q_norm.weight")).0,
                idx_k_norm_off: off_of(&p("indexer.k_norm.weight")).0,
            });
            (0, 0, 0, 0, 0, 0, 0, 0)
        };

        let (ri, _, lri) = off_of(&p("ffn_gate_inp.weight"));
        let (sg, _, lsg) = off_of(&p("ffn_gate_inp_shexp.weight"));
        let (wg, _, lwg) = off_of(&p("ffn_gate_shexp.weight"));
        let (wu, _, lwu) = off_of(&p("ffn_up_shexp.weight"));
        let (wd, _, lwd) = off_of(&p("ffn_down_shexp.weight"));
        bytes_router_shexp_gu += lri + lsg + lwg + lwu;
        bytes_shexp_down += lwd;

        let (ge_off, ge_dt, lge) = off_of(&p("ffn_gate_exps.weight"));
        let (ue_off, _, _) = off_of(&p("ffn_up_exps.weight"));
        let (de_off, de_dt, lde) = off_of(&p("ffn_down_exps.weight"));
        bytes_moe_gate_1exp_sum += lge / (meta.n_expert as u64);
        bytes_moe_down_1exp_sum += lde / (meta.n_expert as u64);

        layer_descs.push(PersistentMoeLayerDesc {
            is_recr: u32::from(is_recr),
            gdn_slot: cur_gdn,
            hc_attn_down_off: hc_ad,
            hc_attn_up_off: hc_au,
            hc_attn_norm_off: hc_an,
            hc_ffn_down_off: hc_fd,
            hc_ffn_up_off: hc_fu,
            hc_ffn_norm_off: hc_fn,
            attn_qkv_gate_off: qkv_off,
            ssm_beta_alpha_off: ba_off,
            ssm_conv1d_off: cv_off,
            ssm_dt_off: dt_off,
            ssm_a_off: a_off,
            ssm_norm_off: sn_off,
            ssm_out_off: so_off,
            ffn_gate_inp_off: ri,
            ffn_gate_inp_shexp_off: sg,
            ffn_gate_shexp_off: wg,
            ffn_up_shexp_off: wu,
            ffn_down_shexp_off: wd,
            ffn_gate_exps_off: ge_off,
            ffn_up_exps_off: ue_off,
            ffn_down_exps_off: de_off,
            moe_gate_exp_bytes: lge / (meta.n_expert as u64),
            moe_down_exp_bytes: lde / (meta.n_expert as u64),
            moe_gate_dtype: map_moe_dtype(ge_dt),
            moe_down_dtype: map_moe_dtype(de_dt),
            n_ff_exp: meta.n_ff_exp as u32,
            _pad_moe: 0,
        });
    }

    let ple_offsets = meta.ple_layers.first().map(|&il| {
        let p = |suf: &str| format!("blk.{il}.{suf}");
        PleLayerOffsets {
            layer_idx: il,
            key_off: off_of(&p("ple_key.weight")).0,
            value_off: off_of(&p("ple_value.weight")).0,
            norm_key_off: off_of(&p("ple_norm_key.weight")).0,
            norm_query_off: off_of(&p("ple_norm_query.weight")).0,
            norm_conv_off: off_of(&p("ple_norm_conv.weight")).0,
            conv1d_off: off_of(&p("ple_conv1d.weight")).0,
        }
    });

    let (_, _, l_ohd) = off_of("output_hc_down.weight");
    let (_, _, l_ohu) = off_of("output_hc_up.weight");
    let (_, _, l_ow) = off_of("output.weight");
    let bytes_head = l_ohd + l_ohu + l_ow;

    let head = ModelHeadOffsets {
        token_embd_off: off_of("token_embd.weight").0,
        output_hc_norm_off: off_of("output_hc_norm.weight").0,
        output_hc_down_off: off_of("output_hc_down.weight").0,
        output_hc_up_off: off_of("output_hc_up.weight").0,
        output_weight_off: off_of("output.weight").0,
    };

    // Inspect dtypes of key projections
    println!(
        "=== Layer Weight Byte Breakdown (40L) ===\n\
         hc_down:          {:7.2} MB ({:?})\n\
         hc_up:            {:7.2} MB ({:?})\n\
         gdn_qkvz (30L):   {:7.2} MB ({:?})\n\
         gdn_ba (30L):     {:7.2} MB ({:?})\n\
         gdn_out (30L):    {:7.2} MB ({:?})\n\
         qsa_qkv (10L):    {:7.2} MB ({:?})\n\
         qsa_idx (10L):    {:7.2} MB ({:?})\n\
         qsa_out (10L):    {:7.2} MB ({:?})\n\
         router+shexp_gu:  {:7.2} MB ({:?})\n\
         shexp_down:       {:7.2} MB ({:?})\n\
         moe_gu (1 exp):   {:7.2} MB ({:?} x2 per exp -> {:7.2} MB @ 8 exp)\n\
         moe_dn (1 exp):   {:7.2} MB ({:?} -> {:7.2} MB @ 8 exp)\n\
         head (hc+lm):     {:7.2} MB ({:?})\n\
         TOTAL B=1 active: {:7.2} MB",
        bytes_hc_down as f64 / 1e6,
        s1.tensor("blk.0.hc_attn_down_inject.weight").unwrap().dtype,
        bytes_hc_up as f64 / 1e6,
        s1.tensor("blk.0.hc_attn_up.weight").unwrap().dtype,
        bytes_gdn_qkvz as f64 / 1e6,
        s1.tensor("blk.0.attn_qkv_gate.weight").unwrap().dtype,
        bytes_gdn_ba as f64 / 1e6,
        s1.tensor("blk.0.ssm_beta_alpha.weight").unwrap().dtype,
        bytes_gdn_out as f64 / 1e6,
        s1.tensor("blk.0.ssm_out.weight").unwrap().dtype,
        bytes_qsa_qkv as f64 / 1e6,
        s1.tensor("blk.3.attn_q.weight").unwrap().dtype,
        bytes_qsa_idx as f64 / 1e6,
        s1.tensor("blk.3.indexer.q_proj.weight").unwrap().dtype,
        bytes_qsa_out as f64 / 1e6,
        s1.tensor("blk.3.attn_output.weight").unwrap().dtype,
        bytes_router_shexp_gu as f64 / 1e6,
        s1.tensor("blk.0.ffn_gate_shexp.weight").unwrap().dtype,
        bytes_shexp_down as f64 / 1e6,
        s1.tensor("blk.0.ffn_down_shexp.weight").unwrap().dtype,
        (bytes_moe_gate_1exp_sum * 2) as f64 / 1e6,
        s1.tensor("blk.0.ffn_gate_exps.weight").unwrap().dtype,
        (bytes_moe_gate_1exp_sum * 2 * 8) as f64 / 1e6,
        bytes_moe_down_1exp_sum as f64 / 1e6,
        s1.tensor("blk.0.ffn_down_exps.weight").unwrap().dtype,
        (bytes_moe_down_1exp_sum * 8) as f64 / 1e6,
        bytes_head as f64 / 1e6,
        s1.tensor("output.weight").unwrap().dtype,
        (bytes_hc_down
            + bytes_hc_up
            + bytes_gdn_qkvz
            + bytes_gdn_ba
            + bytes_gdn_out
            + bytes_qsa_qkv
            + bytes_qsa_idx
            + bytes_qsa_out
            + bytes_router_shexp_gu
            + bytes_shexp_down
            + bytes_moe_gate_1exp_sum * 2 * 8
            + bytes_moe_down_1exp_sum * 8
            + bytes_head) as f64
            / 1e6
    );

    let mut state = Qwen4MetalState::new(
        ctx.device(),
        &layer_descs,
        meta.n_gdn_layers(),
        meta.n_qsa_layers(),
        max_ctx,
        QsaKvMode::HadamardQ4_0,
        meta.n_vocab,
    );
    let batch = Qwen4BatchScratch::new(
        ctx.device(),
        meta.n_gdn_layers(),
        meta.n_qsa_layers(),
        max_ctx,
        meta.n_vocab,
    );
    let toks: Vec<u32> = (0..32u32).map(|i| 100 + i * 37).collect();
    batch.write_token_ids(&toks);

    // Populate diverse expert IDs across all 32 batch slots
    unsafe {
        let ep = batch.exp_ids.contents().cast::<u32>();
        let wp = batch.exp_w.contents().cast::<f32>();
        let mut seen = HashSet::new();
        for b in 0..32usize {
            for e in 0..8usize {
                let id = ((b * 7 + e * 31 + (b / 2)) % 256) as u32;
                *ep.add(b * 16 + e) = id;
                *wp.add(b * 16 + e) = 0.125;
                if b < 8 {
                    seen.insert(id);
                }
            }
        }
        println!("Synthetic B=8 expert IDs unique count: {}/64", seen.len());
    }

    let bt = ctx.batch();
    let qsa_ple = ctx.qsa_ple();
    let moe = ctx.moe();
    let rms_eps = meta.rms_eps;
    let kpool = meta.indexer_kpool as u32;
    let top_k_budget = meta.indexer_top_k as u32;
    let n_expert = meta.n_expert as u32;
    let top_k_exp = meta.n_expert_used as u32;

    fn bench_cb<F: FnMut(&metal::ComputeCommandEncoderRef)>(
        ctx: &EvonMetalContext,
        iters: usize,
        mut encode: F,
    ) -> f64 {
        let mut ts = Vec::with_capacity(iters);
        for it in 0..(iters + 3) {
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
            encode(enc);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            if it >= 3 {
                ts.push(command_buffer_gpu_seconds(cb) * 1e3);
            }
        }
        ts.sort_by(|a, b| a.total_cmp(b));
        ts[ts.len() / 2]
    }

    let use_serial = std::env::var("EVON_SERIAL").as_deref() == Ok("1");
    let use_fused_b1 = std::env::var("EVON_FUSED_B1").as_deref() == Ok("1");
    let dispatch_ty = if use_serial {
        MTLDispatchType::Serial
    } else {
        MTLDispatchType::Concurrent
    };
    println!(
        "=== Profiler config: dispatch={:?} skip_barriers={} fused_b1={} ===",
        dispatch_ty, use_serial, use_fused_b1
    );

    let mut report = serde_json::Map::new();
    let mut real_exp_ids_b32: Option<Vec<u32>> = None;
    let mut real_logits_b32: Option<Vec<f32>> = None;
    let mut real_exp_ids_b8: Option<Vec<u32>> = None;
    let mut real_logits_b8: Option<Vec<f32>> = None;
    let only_ab_4j = std::env::var("EVON_AB_4J").as_deref() == Ok("1");
    for (n_tok, seq_pos, logits_mode) in [
        (1usize, 64u32, BatchLogitsMode::LastOnly),
        (2, 64, BatchLogitsMode::All),
        (3, 64, BatchLogitsMode::All),
        (8, 64, BatchLogitsMode::None),
        (8, 4096, BatchLogitsMode::None),
        (32, 64, BatchLogitsMode::None),
        (32, 4096, BatchLogitsMode::None),
    ] {
        let nt = n_tok as u32;
        let full_ms = {
            let mut ts = Vec::with_capacity(10);
            for it in 0..13 {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(dispatch_ty);
                state.encode_full_40l_forward_batch_ex(
                    &ctx,
                    enc,
                    &batch,
                    &weights,
                    &layer_descs,
                    &qsa_layers,
                    ple_offsets.as_ref(),
                    &head,
                    n_tok,
                    seq_pos,
                    meta.rope_sections,
                    meta.rope_freq_base,
                    top_k_budget,
                    kpool,
                    n_expert,
                    top_k_exp,
                    rms_eps,
                    if n_tok <= 3 { n_tok - 1 } else { 0 },
                    logits_mode,
                    0,
                    use_serial,
                    use_fused_b1,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                if it >= 3 {
                    ts.push(command_buffer_gpu_seconds(cb) * 1e3);
                }
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            ts[ts.len() / 2]
        };

        // Capture REAL prompt routing right after full forward (before synthetic overwrite!)
        if n_tok == 32 && seq_pos == 64 {
            unsafe {
                let ep =
                    std::slice::from_raw_parts(batch.exp_ids.contents().cast::<u32>(), 32 * 16);
                let lp = std::slice::from_raw_parts(
                    batch.router_logits.contents().cast::<f32>(),
                    32 * (n_expert as usize),
                );
                real_exp_ids_b32 = Some(ep.to_vec());
                real_logits_b32 = Some(lp.to_vec());
            }
        } else if n_tok == 8 && seq_pos == 64 {
            unsafe {
                let ep = std::slice::from_raw_parts(batch.exp_ids.contents().cast::<u32>(), 8 * 16);
                let lp = std::slice::from_raw_parts(
                    batch.router_logits.contents().cast::<f32>(),
                    8 * (n_expert as usize),
                );
                real_exp_ids_b8 = Some(ep.to_vec());
                real_logits_b8 = Some(lp.to_vec());
            }
        }

        // Re-populate synthetic diverse exp_ids (since full forward overwrote them)
        unsafe {
            let ep = batch.exp_ids.contents().cast::<u32>();
            let wp = batch.exp_w.contents().cast::<f32>();
            for b in 0..8usize {
                for e in 0..8usize {
                    *ep.add(b * 16 + e) = ((b * 7 + e * 31 + (b / 2)) % 256) as u32;
                    *wp.add(b * 16 + e) = 0.125;
                }
            }
        }

        let hc_post_norm_ms = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                bt.encode_hc_post_norm_batch(
                    enc,
                    &EvbHcNormArgs {
                        n_tok: nt,
                        n_embd: 2048,
                        hc_mult: 4,
                        save_h_out: 0,
                        skip_norm: 0,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (&batch.res_hc, 0),
                    (&batch.blk_out, 0),
                    (&batch.inj, 0),
                    (&weights, desc.hc_attn_norm_off),
                    (&batch.xn, 0),
                    (&batch.res_hc, 0),
                );
                bt.encode_hc_post_norm_batch(
                    enc,
                    &EvbHcNormArgs {
                        n_tok: nt,
                        n_embd: 2048,
                        hc_mult: 4,
                        save_h_out: 0,
                        skip_norm: 0,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (&batch.res_hc, 0),
                    (&batch.blk_out, 0),
                    (&batch.inj, 0),
                    (&weights, desc.hc_ffn_norm_off),
                    (&batch.xn, 0),
                    (&batch.res_hc, 0),
                );
            }
        });

        let hc_down_ms = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                bt.encode_hc_down_batch(
                    enc,
                    false,
                    &EvbHcDownArgs {
                        n_tok: nt,
                        hc_dim: 8192,
                        n_lo: 256,
                        hc_mult: 4,
                        has_inject: 1,
                        inv_hc: 0.25,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (&weights, desc.hc_attn_down_off),
                    (&batch.xn, 0),
                    (&batch.lo, 0),
                    (&batch.inj, 0),
                );
                bt.encode_hc_down_batch(
                    enc,
                    false,
                    &EvbHcDownArgs {
                        n_tok: nt,
                        hc_dim: 8192,
                        n_lo: 256,
                        hc_mult: 4,
                        has_inject: 1,
                        inv_hc: 0.25,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (&weights, desc.hc_ffn_down_off),
                    (&batch.xn, 0),
                    (&batch.lo, 0),
                    (&batch.inj, 0),
                );
            }
        });

        let hc_up_ms = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                bt.encode_hc_up_mix_batch(
                    enc,
                    false,
                    &EvbHcUpArgs {
                        n_tok: nt,
                        n_embd: 2048,
                        hc_mult: 4,
                        hc_lr: 256,
                        inv_hc: 0.25,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                    (&weights, desc.hc_attn_up_off),
                    (&batch.lo, 0),
                    (&batch.xn, 0),
                    (&batch.mixed, 0),
                );
                bt.encode_hc_up_mix_batch(
                    enc,
                    false,
                    &EvbHcUpArgs {
                        n_tok: nt,
                        n_embd: 2048,
                        hc_mult: 4,
                        hc_lr: 256,
                        inv_hc: 0.25,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                    (&weights, desc.hc_ffn_up_off),
                    (&batch.lo, 0),
                    (&batch.xn, 0),
                    (&batch.mixed, 0),
                );
            }
        });

        let gdn_qkvz_ba_ms = bench_cb(&ctx, 10, |enc| {
            for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                if nt <= 3 {
                    bt.encode_mm(
                        enc,
                        &bt.mm_q8_0_f32,
                        false,
                        nt,
                        2048,
                        64,
                        (&weights, desc.ssm_beta_alpha_off),
                        (&batch.mixed, 0),
                        (&batch.ba, 0),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q4_k_f32,
                        false,
                        nt,
                        2048,
                        12_288,
                        (&weights, desc.attn_qkv_gate_off),
                        (&batch.mixed, 0),
                        (&batch.qkvz, 0),
                    );
                } else {
                    bt.encode_mm(
                        enc,
                        &bt.mm_q4_k_f32,
                        false,
                        nt,
                        2048,
                        12_288,
                        (&weights, desc.attn_qkv_gate_off),
                        (&batch.mixed, 0),
                        (&batch.qkvz, 0),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q8_0_f32,
                        false,
                        nt,
                        2048,
                        64,
                        (&weights, desc.ssm_beta_alpha_off),
                        (&batch.mixed, 0),
                        (&batch.ba, 0),
                    );
                }
            }
        });

        let gdn_out_ms = bench_cb(&ctx, 10, |enc| {
            for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                bt.encode_mm(
                    enc,
                    &bt.mm_q4_k_f32,
                    false,
                    nt,
                    4096,
                    2048,
                    (&weights, desc.ssm_out_off),
                    (&batch.gdn_out, 0),
                    (&batch.blk_out, 0),
                );
            }
        });

        let gdn_recur_ms = bench_cb(&ctx, 10, |enc| {
            let conv_snap_stride = (batch.n_gdn * 3 * 8192) as u32;
            let ssm_snap_stride = (batch.n_gdn * 32 * 16_384) as u32;
            for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                let cv_bytes = u64::from(desc.gdn_slot * 3 * 8192) * 4;
                let st_bytes = u64::from(desc.gdn_slot * 32 * 16_384) * 4;
                bt.encode_gdn_conv_ssm_evdn_batch(
                    enc,
                    nt <= 3,
                    &EvbGdnConvSsmArgs {
                        n_tok: nt,
                        n_k_heads: 16,
                        n_v_heads: 32,
                        head_dim: 128,
                        qkvz_stride: 12_288,
                        n_snaps: 0,
                        conv_snap_stride,
                        ssm_snap_stride,
                        layer_conv_off: desc.gdn_slot * 3 * 8192,
                        layer_ssm_off: desc.gdn_slot * 32 * 16_384,
                        eps: rms_eps,
                        _pad0: 0,
                    },
                    (&batch.qkvz, 0),
                    (&batch.ba, 0),
                    (&state.conv_a, cv_bytes),
                    (&state.conv_b, cv_bytes),
                    (&weights, desc.ssm_conv1d_off),
                    (&weights, desc.ssm_dt_off),
                    (&weights, desc.ssm_a_off),
                    (&weights, desc.ssm_norm_off),
                    (&state.ssm_state, st_bytes),
                    (&batch.gdn_out, 0),
                    (&batch.conv_snap, 0),
                    (&batch.ssm_snap, 0),
                );
            }
        });

        let qsa_qkv_ms = bench_cb(&ctx, 10, |enc| {
            for q in &qsa_layers {
                bt.encode_mm(
                    enc,
                    &bt.mm_q5_k_f32,
                    true,
                    nt,
                    2048,
                    8192,
                    (&weights, q.attn_q_off),
                    (&batch.mixed, 0),
                    (&batch.q_full, 0),
                );
                bt.encode_mm(
                    enc,
                    &bt.mm_q5_k_f32,
                    true,
                    nt,
                    2048,
                    512,
                    (&weights, q.attn_k_off),
                    (&batch.mixed, 0),
                    (&batch.k, 0),
                );
                bt.encode_mm(
                    enc,
                    &bt.mm_q5_k_f32,
                    true,
                    nt,
                    2048,
                    512,
                    (&weights, q.attn_v_off),
                    (&batch.mixed, 0),
                    (&batch.v, 0),
                );
            }
        });

        let qsa_idx_ms = bench_cb(&ctx, 10, |enc| {
            for q in &qsa_layers {
                bt.encode_mm(
                    enc,
                    &bt.mm_bf16_f32,
                    false,
                    nt,
                    2048,
                    512,
                    (&weights, q.idx_q_off),
                    (&batch.mixed, 0),
                    (&batch.idx_q_raw, 0),
                );
                bt.encode_mm(
                    enc,
                    &bt.mm_bf16_f32,
                    false,
                    nt,
                    2048,
                    128,
                    (&weights, q.idx_k_off),
                    (&batch.mixed, 0),
                    (&batch.idx_k_raw, 0),
                );
            }
        });

        let qsa_out_ms = bench_cb(&ctx, 10, |enc| {
            for q in &qsa_layers {
                bt.encode_mm(
                    enc,
                    &bt.mm_q5_k_f32,
                    true,
                    nt,
                    4096,
                    2048,
                    (&weights, q.attn_out_off),
                    (&batch.attn_gated, 0),
                    (&batch.blk_out, 0),
                );
            }
        });

        let qsa_core_ms = bench_cb(&ctx, 10, |enc| {
            let kv_layer_bytes = 2u64 * (max_ctx as u64) * state.kv_elem_bytes;
            let ring_layer_bytes = (4 * 128 * 4) as u64;
            let pooled_layer_bytes = (batch.n_pools_max * 128 * 2) as u64;
            let n_top_pool = top_k_budget / kpool;
            for q in &qsa_layers {
                let qs = q.qsa_slot as u64;
                let prep_args = evon_metal::QsaPrepBatchArgs {
                    seq_pos0: seq_pos,
                    n_tok: nt,
                    max_ctx: max_ctx as u32,
                    n_head: 16,
                    n_head_kv: 2,
                    head_dim: 256,
                    n_idx_head: 4,
                    idx_dim: 128,
                    kpool,
                    n_rot: 64,
                    kv_mode: QsaKvMode::HadamardQ4_0 as u32,
                    rope_freq_base: meta.rope_freq_base,
                    rms_eps,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                    sections: meta.rope_sections,
                };
                qsa_ple.encode_qsa_prep_batch(
                    enc,
                    &prep_args,
                    (&batch.q_full, 0),
                    (&batch.k, 0),
                    (&batch.v, 0),
                    (&batch.idx_q_raw, 0),
                    (&batch.idx_k_raw, 0),
                    (&state.idx_k_ring, qs * ring_layer_bytes),
                    (&weights, q.q_norm_off),
                    (&weights, q.k_norm_off),
                    (&weights, q.idx_q_norm_off),
                    (&weights, q.idx_k_norm_off),
                    (&batch.q, 0),
                    (&batch.gate, 0),
                    (&batch.idx_q, 0),
                    (&state.kv_k, qs * kv_layer_bytes),
                    (&state.kv_v, qs * kv_layer_bytes),
                    (&state.idx_k_pooled, qs * pooled_layer_bytes),
                );
                qsa_ple.encode_qsa_ring_update_batch(
                    enc,
                    &prep_args,
                    (&batch.idx_k_raw, 0),
                    (&state.idx_k_ring, qs * ring_layer_bytes),
                );
                let max_n_pool_idx = (seq_pos + nt) / kpool;
                if max_n_pool_idx > n_top_pool {
                    let score_args = evon_metal::QsaIdxScoreBatchArgs {
                        seq_pos0: seq_pos,
                        n_tok: nt,
                        kpool,
                        n_top_pool,
                        n_idx_head: 4,
                        idx_dim: 128,
                        score_stride: batch.n_pools_max as u32,
                        scale: 1.0 / 128.0f32.sqrt(),
                    };
                    if nt >= 16 && max_n_pool_idx >= 3072 {
                        qsa_ple.encode_qsa_idx_score_mma32(
                            enc,
                            &score_args,
                            (&batch.idx_q, 0),
                            (&state.idx_k_pooled, qs * pooled_layer_bytes),
                            (&batch.idx_scores, 0),
                        );
                    } else if nt >= 16 {
                        qsa_ple.encode_qsa_idx_score_mma(
                            enc,
                            &score_args,
                            (&batch.idx_q, 0),
                            (&state.idx_k_pooled, qs * pooled_layer_bytes),
                            (&batch.idx_scores, 0),
                        );
                    } else {
                        qsa_ple.encode_qsa_idx_score_batch(
                            enc,
                            &score_args,
                            (&batch.idx_q, 0),
                            (&state.idx_k_pooled, qs * pooled_layer_bytes),
                            (&batch.idx_scores, 0),
                        );
                    }
                }
                let n_kv_0 = seq_pos + 1;
                let n_pool_0 = n_kv_0 / kpool;
                if n_tok == 1 && n_pool_0 > 2048 {
                    let tail_0 = n_kv_0 - n_pool_0 * kpool;
                    let n_sel_padded =
                        (n_top_pool.min(n_pool_0) * kpool + tail_0).div_ceil(32) * 32;
                    qsa_ple.encode_qsa_selvec(
                        enc,
                        &QsaSelArgs {
                            seq_pos,
                            kpool,
                            n_top_pool,
                            n_sel_padded,
                        },
                        (&batch.idx_scores, 0),
                        (&batch.sel_idxs, 0),
                        (&batch.sel_state, 0),
                    );
                } else {
                    qsa_ple.encode_qsa_selvec_1tg(
                        enc,
                        &QsaSelBatchArgs {
                            seq_pos0: seq_pos,
                            kpool,
                            n_top_pool,
                            n_tok: nt,
                            score_stride: batch.n_pools_max as u32,
                            sel_stride: 2080,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&batch.idx_scores, 0),
                        (&batch.sel_idxs, 0),
                    );
                }
                let max_n_kv = seq_pos + nt;
                let max_n_pool = max_n_kv / kpool;
                let max_tail = max_n_kv - max_n_pool * kpool;
                let max_n_sel = (n_top_pool.min(max_n_pool) * kpool + max_tail).div_ceil(32) * 32;
                let n_splits = qsa_grouped_n_splits(n_tok, max_n_sel);
                let attn_args = QsaAttnBatchArgs {
                    max_ctx: max_ctx as u32,
                    n_head: 16,
                    n_head_kv: 2,
                    head_dim: 256,
                    seq_pos0: seq_pos,
                    kpool,
                    n_top_pool,
                    n_tok: nt,
                    n_splits,
                    kv_mode: QsaKvMode::HadamardQ4_0 as u32,
                    kq_scale: 1.0 / 16.0,
                    q_stride: 4096,
                    sel_stride: 2080,
                    part_o_stride: 65_536,
                    part_ml_stride: 512,
                    _pad0: 0,
                };
                if max_n_sel > 512 {
                    qsa_ple.encode_qsa_gqa_grouped_mma(
                        enc,
                        &attn_args,
                        (&batch.q, 0),
                        (&batch.gate, 0),
                        (&state.kv_k, qs * kv_layer_bytes),
                        (&state.kv_v, qs * kv_layer_bytes),
                        (&batch.sel_idxs, 0),
                        (&batch.part_o, 0),
                        (&batch.part_ml, 0),
                        (&batch.attn_gated, 0),
                    );
                } else {
                    qsa_ple.encode_qsa_gqa_grouped_v2(
                        enc,
                        &attn_args,
                        (&batch.q, 0),
                        (&batch.gate, 0),
                        (&state.kv_k, qs * kv_layer_bytes),
                        (&state.kv_v, qs * kv_layer_bytes),
                        (&batch.sel_idxs, 0),
                        (&batch.part_o, 0),
                        (&batch.part_ml, 0),
                        (&batch.attn_gated, 0),
                    );
                }
            }
        });

        let ple_ms = if let Some(p) = &ple_offsets {
            let desc = &layer_descs[p.layer_idx];
            bench_cb(&ctx, 10, |enc| {
                bt.encode_mm_bf16_scalar(
                    enc,
                    nt,
                    2048,
                    8192,
                    (&weights, p.key_off),
                    (&batch.ple_emb, 0),
                    (&batch.q_full, 0),
                );
                bt.encode_mm_bf16_scalar(
                    enc,
                    nt,
                    2048,
                    2048,
                    (&weights, p.value_off),
                    (&batch.ple_emb, 0),
                    (&batch.mixed, 0),
                );
                enc.memory_barrier_with_resources(&[&batch.q_full, &batch.mixed]);
                qsa_ple.encode_ple_gate_conv_batch(
                    enc,
                    &evon_metal::PleGateConvBatchArgs {
                        n_tok: nt,
                        batch_offset: 0,
                        n_snaps: if nt <= 3 { nt - 1 } else { 0 },
                        n_embd: 2048,
                        hc_mult: 4,
                        conv_kernel: 4,
                        ngram_size: 3,
                        fuse_hc_norm: 1,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                    (&batch.q_full, 0),
                    (&batch.mixed, 0),
                    (&weights, p.norm_key_off),
                    (&weights, p.norm_query_off),
                    (&weights, p.norm_conv_off),
                    (&weights, p.conv1d_off),
                    (&weights, desc.hc_attn_norm_off),
                    (&state.ple_conv_state, 0),
                    (&batch.res_hc, 0),
                    (&batch.xn, 0),
                    (&batch.ple_conv_snap, 0),
                );
            })
        } else {
            0.0
        };

        let router_shexp_ms = bench_cb(&ctx, 10, |enc| {
            let rs_args = EvbRouterShexpArgs {
                n_tok: nt,
                n_embd: 2048,
                n_expert,
                n_ff_shexp: 512,
            };
            for desc in &layer_descs {
                bt.encode_ffn_router_shexp_batch(
                    enc,
                    false,
                    &rs_args,
                    (&weights, desc.ffn_gate_inp_off),
                    (&weights, desc.ffn_gate_inp_shexp_off),
                    (&weights, desc.ffn_gate_shexp_off),
                    (&weights, desc.ffn_up_shexp_off),
                    (&batch.mixed, 0),
                    (&batch.router_logits, 0),
                    (&batch.shexp_gate, 0),
                    (&batch.shexp_mid, 0),
                );
                bt.encode_moe_route_top8_batch(
                    enc,
                    &EvbRouteTop8Args {
                        n_tok: nt,
                        n_expert,
                        top_k: top_k_exp,
                        _pad: 0,
                    },
                    (&batch.router_logits, 0),
                    (&batch.exp_ids, 0),
                    (&batch.exp_w, 0),
                );
                bt.encode_ffn_shexp_down_batch(
                    enc,
                    false,
                    &rs_args,
                    (&weights, desc.ffn_down_shexp_off),
                    (&batch.shexp_mid, 0),
                    (&batch.shexp_gate, 0),
                    (&batch.blk_out, 0),
                );
            }
        });

        let moe_gu_ms = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                if nt <= 8 {
                    let (gu_var, gu_ng) = match nt {
                        1 => ("t256", 64u64),
                        2 => ("t256", 32u64),
                        3 => ("t256", 64u64),
                        4 => ("r32", 32u64),
                        _ => ("base", 128u64),
                    };
                    let gu_rargs = MoeGateUpRoutedArgs {
                        k: 2048,
                        n_ff: desc.n_ff_exp,
                        top_k: top_k_exp,
                        dtype: desc.moe_gate_dtype,
                        n_expert,
                        _pad0: 0,
                        expert_bytes: desc.moe_gate_exp_bytes,
                    };
                    if let Some((b_var, b_ng)) =
                        evon_metal::moe::iq1_b01_gu_cfg(nt as usize, desc.moe_gate_dtype)
                    {
                        moe.encode_gate_up_silu_routed_iq1_b01_batch(
                            enc,
                            b_var,
                            &gu_rargs,
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.router_logits, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            b_ng,
                        );
                    } else if let Some((a_var, a_ng)) =
                        evon_metal::moe::iq2_algsgn_gu_cfg(nt as usize, desc.moe_gate_dtype)
                    {
                        moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                            enc,
                            a_var,
                            &gu_rargs,
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.router_logits, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            a_ng,
                        );
                    } else {
                        moe.encode_gate_up_silu_routed_t64_ex_batch(
                            enc,
                            gu_var,
                            &gu_rargs,
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.router_logits, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            gu_ng,
                        );
                    }
                } else {
                    let gu_args = MoeGateUpArgs {
                        k: 2048,
                        n_ff: desc.n_ff_exp,
                        top_k: top_k_exp,
                        dtype: desc.moe_gate_dtype,
                        expert_bytes: desc.moe_gate_exp_bytes,
                    };
                    if let Some((b_var, b_ng)) =
                        evon_metal::moe::iq1_b01_gu_cfg(nt as usize, desc.moe_gate_dtype)
                    {
                        moe.encode_gate_up_silu_iq1_b01_batch(
                            enc,
                            b_var,
                            &gu_args,
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            b_ng,
                        );
                    } else if let Some((a_var, a_ng)) =
                        evon_metal::moe::iq2_algsgn_gu_cfg(nt as usize, desc.moe_gate_dtype)
                    {
                        moe.encode_gate_up_silu_iq2_algsgn_batch(
                            enc,
                            a_var,
                            &gu_args,
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            a_ng,
                        );
                    } else {
                        moe.encode_gate_up_silu_t64_ex_batch(
                            enc,
                            "r32",
                            &gu_args,
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            64,
                        );
                    }
                }
            }
        });

        let moe_dn_ms = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                let dn_args = MoeDownMergeArgs {
                    k: desc.n_ff_exp,
                    n: 2048,
                    top_k: top_k_exp,
                    dtype: desc.moe_down_dtype,
                    has_shexp: 1,
                    _pad: 0,
                    expert_bytes: desc.moe_down_exp_bytes,
                };
                let dn_ng = evon_metal::moe::moe_dn_ng_dt(nt as usize, desc.moe_down_dtype);
                if let Some((a_var, a_ng)) =
                    evon_metal::moe::iq2_algsgn_dn_cfg(nt as usize, desc.moe_down_dtype)
                {
                    moe.encode_down_merge_algsgn_batch(
                        enc,
                        a_var,
                        &dn_args,
                        (&weights, desc.ffn_down_exps_off),
                        (&batch.moe_mid, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                        nt,
                        a_ng,
                    );
                } else if nt <= 4 {
                    moe.encode_down_merge_batch(
                        enc,
                        &dn_args,
                        (&weights, desc.ffn_down_exps_off),
                        (&batch.moe_mid, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                        nt,
                        dn_ng,
                        128,
                    );
                } else {
                    moe.encode_down_merge_r32_batch(
                        enc,
                        &dn_args,
                        (&weights, desc.ffn_down_exps_off),
                        (&batch.moe_mid, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                        nt,
                        dn_ng,
                    );
                }
            }
        });

        let head_ms = if logits_mode == BatchLogitsMode::None {
            0.0
        } else {
            let h_nt = if logits_mode == BatchLogitsMode::LastOnly {
                1u32
            } else {
                nt
            };
            bench_cb(&ctx, 10, |enc| {
                bt.encode_hc_down_batch(
                    enc,
                    false,
                    &EvbHcDownArgs {
                        n_tok: h_nt,
                        hc_dim: 8192,
                        n_lo: 256,
                        hc_mult: 4,
                        has_inject: 0,
                        inv_hc: 0.25,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (&weights, head.output_hc_down_off),
                    (&batch.xn, 0),
                    (&batch.lo, 0),
                    (&batch.inj, 0),
                );
                bt.encode_hc_up_mix_batch(
                    enc,
                    true,
                    &EvbHcUpArgs {
                        n_tok: h_nt,
                        n_embd: 2048,
                        hc_mult: 4,
                        hc_lr: 256,
                        inv_hc: 0.25,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                    (&weights, head.output_hc_up_off),
                    (&batch.lo, 0),
                    (&batch.xn, 0),
                    (&batch.mixed, 0),
                );
                bt.encode_mm(
                    enc,
                    &bt.mm_q5_k_f32,
                    true,
                    h_nt,
                    2048,
                    meta.n_vocab as u32,
                    (&weights, head.output_weight_off),
                    (&batch.mixed, 0),
                    (&batch.logits_batch, 0),
                );
                bt.encode_argmax_fast_batch(
                    enc,
                    h_nt,
                    meta.n_vocab as u32,
                    (&batch.logits_batch, 0),
                    (&batch.argmax_part, 0),
                    (&batch.argmax_out, 0),
                );
            })
        };

        let sum_ms = hc_post_norm_ms
            + hc_down_ms
            + hc_up_ms
            + gdn_qkvz_ba_ms
            + gdn_out_ms
            + gdn_recur_ms
            + qsa_qkv_ms
            + qsa_idx_ms
            + qsa_out_ms
            + qsa_core_ms
            + ple_ms
            + router_shexp_ms
            + moe_gu_ms
            + moe_dn_ms
            + head_ms;
        let overhead_ms = full_ms - sum_ms;

        let tag = format!("b{n_tok}_p{seq_pos}");
        let bw = |bytes: u64, ms: f64| -> f64 {
            if ms > 0.0 {
                (bytes as f64) / (ms * 1e6)
            } else {
                0.0
            }
        };
        println!(
            "\n=== [{tag}] full={full_ms:.3} ms ({:.1} tok/s) | sum={sum_ms:.3} ms | barrier/gap={overhead_ms:+.3} ms ===",
            (n_tok as f64) * 1000.0 / full_ms
        );
        let rows: Vec<(&str, f64, u64)> = vec![
            ("hc_post_norm (80x)", hc_post_norm_ms, 0),
            ("hc_down (80x Q8_0)", hc_down_ms, bytes_hc_down),
            ("hc_up_mix (80x Q4_K)", hc_up_ms, bytes_hc_up),
            (
                "gdn_qkvz+ba (30x)",
                gdn_qkvz_ba_ms,
                bytes_gdn_qkvz + bytes_gdn_ba,
            ),
            ("gdn_out (30x Q4_K)", gdn_out_ms, bytes_gdn_out),
            ("gdn_recur (30x)", gdn_recur_ms, 0),
            ("qsa_qkv (10x Q5_K)", qsa_qkv_ms, bytes_qsa_qkv),
            ("qsa_idx (10x BF16)", qsa_idx_ms, bytes_qsa_idx),
            ("qsa_out (10x Q5_K)", qsa_out_ms, bytes_qsa_out),
            ("qsa_core (10x)", qsa_core_ms, 0),
            ("ple (1x)", ple_ms, 0),
            (
                "router+shexp (40x)",
                router_shexp_ms,
                bytes_router_shexp_gu + bytes_shexp_down,
            ),
            (
                "moe_gu (40x IQ1_S)",
                moe_gu_ms,
                bytes_moe_gate_1exp_sum * 2 * 8 * (n_tok as u64),
            ),
            (
                "moe_dn (40x IQ2_XS)",
                moe_dn_ms,
                bytes_moe_down_1exp_sum * 8 * (n_tok as u64),
            ),
            ("head (hc+lm+argmax)", head_ms, bytes_head),
        ];
        let mut obj = serde_json::Map::new();
        for (name, ms, b) in &rows {
            let pct = 100.0 * ms / full_ms;
            let gbs = bw(*b, *ms);
            if *b > 0 {
                println!(
                    "  {name:22} {:6.3} ms ({:4.1}%) | {:6.1} GB/s ({:4.1}% ceil)",
                    ms,
                    pct,
                    gbs,
                    100.0 * gbs / 321.3
                );
            } else {
                println!("  {name:22} {:6.3} ms ({:4.1}%)", ms, pct);
            }
            obj.insert((*name).into(), json!({"ms": ms, "pct": pct, "gbs": gbs}));
        }
        obj.insert("full_ms".into(), json!(full_ms));
        obj.insert("sum_ms".into(), json!(sum_ms));
        obj.insert("gap_ms".into(), json!(overhead_ms));
        obj.insert("tok_s".into(), json!((n_tok as f64) * 1000.0 / full_ms));
        report.insert(tag, serde_json::Value::Object(obj));
    }

    let out_path = std::env::var("EVON_PROFILE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("experiments/data/wave10_stage2c3e_profile.json"));
    std::fs::create_dir_all(out_path.parent().unwrap()).expect("mkdir");
    std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap()).expect("write");
    println!("\nWrote {}", out_path.display());

    if only_ab_4j {
        let bw = |bytes: u64, ms: f64| -> f64 { (bytes as f64) / (ms * 1e6) };
        let mut ab_json = serde_json::Map::new();
        println!("\n=== Stage 2C-4J A/B 1: Fused route+group_sort & grp2_nr4/nr8 vs direct ===");
        let mut ab1 = serde_json::Map::new();
        let copy_routing = |ids: &[u32], logits: &[f32]| unsafe {
            let ep = batch.exp_ids.contents().cast::<u32>();
            let lp = batch.router_logits.contents().cast::<f32>();
            std::ptr::copy_nonoverlapping(ids.as_ptr(), ep, ids.len());
            std::ptr::copy_nonoverlapping(logits.as_ptr(), lp, logits.len());
        };
        let mut synth_ids_32 = vec![0u32; 32 * 16];
        let mut synth_logits_32 = vec![-10.0f32; 32 * (n_expert as usize)];
        for b in 0..32usize {
            for e in 0..8usize {
                let eid = ((b * 7 + e * 31 + (b / 2)) % 256) as u32;
                synth_ids_32[b * 16 + e] = eid;
                synth_logits_32[b * (n_expert as usize) + eid as usize] = 5.0 - (e as f32) * 0.1;
            }
        }
        let cases: Vec<(&str, u32, &[u32], &[f32])> = vec![
            (
                "b32_real",
                32,
                real_exp_ids_b32.as_deref().unwrap_or(&synth_ids_32),
                real_logits_b32.as_deref().unwrap_or(&synth_logits_32),
            ),
            ("b32_synth", 32, &synth_ids_32, &synth_logits_32),
            (
                "b8_real",
                8,
                real_exp_ids_b8
                    .as_deref()
                    .unwrap_or(&synth_ids_32[..8 * 16]),
                real_logits_b8
                    .as_deref()
                    .unwrap_or(&synth_logits_32[..8 * (n_expert as usize)]),
            ),
        ];
        for (cname, nt, ids, logits) in cases {
            copy_routing(ids, logits);
            // Compute unique experts & frequency histogram from REAL routed ids (via GPU router)
            let cb0 = ctx.queue().new_command_buffer();
            let enc0 = cb0.new_compute_command_encoder();
            moe.encode_route_and_group_sort_batch(
                enc0,
                &evon_metal::MoeRouteGroupArgs {
                    n_tok: nt,
                    top_k: top_k_exp,
                    n_expert,
                    _pad: 0,
                },
                (&batch.router_logits, 0),
                (&batch.exp_ids, 0),
                (&batch.exp_w, 0),
                (&batch.moe_grp, 0),
            );
            enc0.end_encoding();
            cb0.commit();
            cb0.wait_until_completed();
            let (n_act, c1, c2, c3, c4p) = unsafe {
                let mg = std::slice::from_raw_parts(batch.moe_grp.contents().cast::<u32>(), 1280);
                let mut h = (0u32, 0u32, 0u32, 0u32);
                for &c in &mg[..n_expert as usize] {
                    match c {
                        0 => {}
                        1 => h.0 += 1,
                        2 => h.1 += 1,
                        3 => h.2 += 1,
                        _ => h.3 += 1,
                    }
                }
                (mg[768], h.0, h.1, h.2, h.3)
            };
            let total_pairs = nt * top_k_exp;
            let ideal_bytes = layer_descs
                .iter()
                .map(|d| d.moe_gate_exp_bytes * 2 * u64::from(n_act))
                .sum::<u64>();
            let full_bytes = layer_descs
                .iter()
                .map(|d| d.moe_gate_exp_bytes * 2 * u64::from(total_pairs))
                .sum::<u64>();
            println!(
                "  [{cname}] n_active={n_act}/256 (pairs={total_pairs}, reuse={:.2}x) hist: cnt1={c1} cnt2={c2} cnt3={c3} cnt4+={c4p}",
                total_pairs as f64 / (n_act.max(1) as f64)
            );
            let mut cobj = serde_json::Map::new();
            cobj.insert("n_active".into(), json!(n_act));
            cobj.insert("pairs".into(), json!(total_pairs));
            cobj.insert("hist".into(), json!([c1, c2, c3, c4p]));

            let rt_sep_ms = bench_cb(&ctx, 10, |enc| {
                for _ in 0..40 {
                    bt.encode_moe_route_top8_batch(
                        enc,
                        &EvbRouteTop8Args {
                            n_tok: nt,
                            n_expert,
                            top_k: top_k_exp,
                            _pad: 0,
                        },
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                    );
                }
            });
            let rt_fused_ms = bench_cb(&ctx, 10, |enc| {
                for _ in 0..40 {
                    moe.encode_route_and_group_sort_batch(
                        enc,
                        &evon_metal::MoeRouteGroupArgs {
                            n_tok: nt,
                            top_k: top_k_exp,
                            n_expert,
                            _pad: 0,
                        },
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.moe_grp, 0),
                    );
                }
            });
            println!("    route_40L: sep={rt_sep_ms:.3}ms | fused_route+sort={rt_fused_ms:.3}ms");
            cobj.insert("route_sep_ms".into(), json!(rt_sep_ms));
            cobj.insert("route_fused_sort_ms".into(), json!(rt_fused_ms));

            let dir_ms = bench_cb(&ctx, 8, |enc| {
                for desc in &layer_descs {
                    let ga = MoeGateUpArgs {
                        k: 2048,
                        n_ff: desc.n_ff_exp,
                        top_k: top_k_exp,
                        dtype: desc.moe_gate_dtype,
                        expert_bytes: desc.moe_gate_exp_bytes,
                    };
                    if nt <= 8 {
                        moe.encode_gate_up_silu_routed_nr_batch(
                            enc,
                            8,
                            false,
                            &MoeGateUpRoutedArgs {
                                k: 2048,
                                n_ff: desc.n_ff_exp,
                                top_k: top_k_exp,
                                dtype: desc.moe_gate_dtype,
                                n_expert,
                                _pad0: 0,
                                expert_bytes: desc.moe_gate_exp_bytes,
                            },
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.router_logits, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            32,
                            256,
                        );
                    } else {
                        let gu_nr = if desc.moe_gate_dtype == 29 {
                            8u32
                        } else {
                            4u32
                        };
                        moe.encode_gate_up_silu_nr_batch(
                            enc,
                            gu_nr,
                            false,
                            &ga,
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            128,
                            128,
                        );
                    }
                }
            });
            let dir_nr8_ms = if nt > 8 {
                bench_cb(&ctx, 8, |enc| {
                    for desc in &layer_descs {
                        moe.encode_gate_up_silu_nr_batch(
                            enc,
                            8,
                            false,
                            &MoeGateUpArgs {
                                k: 2048,
                                n_ff: desc.n_ff_exp,
                                top_k: top_k_exp,
                                dtype: desc.moe_gate_dtype,
                                expert_bytes: desc.moe_gate_exp_bytes,
                            },
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            128,
                            128,
                        );
                    }
                })
            } else {
                dir_ms
            };
            let dir_tot = if nt <= 8 { dir_ms } else { dir_ms + rt_sep_ms };
            println!(
                "    baseline direct (with route): {dir_tot:.3}ms (gu={dir_ms:.3}ms, eff_bw={:.1} GB/s, nr8_gu={dir_nr8_ms:.3}ms)",
                bw(full_bytes, dir_ms)
            );
            cobj.insert("dir_gu_ms".into(), json!(dir_ms));
            cobj.insert("dir_nr8_gu_ms".into(), json!(dir_nr8_ms));
            cobj.insert("dir_tot_ms".into(), json!(dir_tot));

            let mut sweep = Vec::new();
            let mut best_ms = f64::INFINITY;
            let mut best_cfg = String::new();
            for nr0 in [4u32, 8u32] {
                for &ng in &[38u64, 76u64, 114u64, 152u64, 228u64] {
                    for &tpg in &[128u64, 256u64] {
                        let gu_ms = bench_cb(&ctx, 6, |enc| {
                            for desc in &layer_descs {
                                moe.encode_gate_up_silu_grp2_batch(
                                    enc,
                                    nr0,
                                    &MoeGateUpArgs {
                                        k: 2048,
                                        n_ff: desc.n_ff_exp,
                                        top_k: top_k_exp,
                                        dtype: desc.moe_gate_dtype,
                                        expert_bytes: desc.moe_gate_exp_bytes,
                                    },
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.moe_grp, 0),
                                    (&batch.moe_mid, 0),
                                    ng,
                                    tpg,
                                );
                            }
                        });
                        let tot = gu_ms + rt_fused_ms;
                        if tot < best_ms {
                            best_ms = tot;
                            best_cfg = format!("grp2_nr{nr0} {ng}x{tpg}");
                        }
                        sweep.push(json!({
                            "nr0": nr0, "ng": ng, "tpg": tpg,
                            "gu_ms": gu_ms, "tot_ms": tot,
                            "unique_gbs": bw(ideal_bytes, gu_ms),
                            "equiv_gbs": bw(full_bytes, gu_ms),
                        }));
                    }
                }
            }
            println!(
                "    BEST {best_cfg}: tot={best_ms:.3}ms (vs base {dir_tot:.3}ms, delta={:+.3}ms / {:+.1}%)",
                best_ms - dir_tot,
                100.0 * (best_ms - dir_tot) / dir_tot
            );
            cobj.insert("best_cfg".into(), json!(best_cfg));
            cobj.insert("best_tot_ms".into(), json!(best_ms));
            cobj.insert("sweep".into(), json!(sweep));
            ab1.insert(cname.into(), json!(cobj));
        }
        ab_json.insert("ab1_moe_grp2".into(), json!(ab1));

        println!("\n=== Stage 2C-4J A/B 2: QSA idx_score tiled & gqa_grouped v2 + n_splits ===");
        let mut ab2 = serde_json::Map::new();
        let kv_layer_bytes = 2u64 * (max_ctx as u64) * state.kv_elem_bytes;
        let pooled_layer_bytes = (batch.n_pools_max * 128 * 2) as u64;
        let max_part_o_floats = (batch.part_o.length() / 4) as usize;
        let max_part_ml_floats = (batch.part_ml.length() / 4) as usize;
        // Identity page table for paged comparison
        let n_pages = max_ctx / 64;
        let pt_vec: Vec<u32> = (0..n_pages as u32).collect();
        let b_pt = ctx.device().new_buffer_with_data(
            pt_vec.as_ptr().cast(),
            (pt_vec.len() * 4) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        for &(nt, sp0) in &[(32u32, 4096u32), (32, 32768), (1, 32768), (8, 4096)] {
            let tag = format!("b{nt}_p{sp0}");
            let n_top_pool = top_k_budget / kpool;
            let ia = evon_metal::QsaIdxScoreBatchArgs {
                seq_pos0: sp0,
                n_tok: nt,
                kpool,
                n_top_pool,
                n_idx_head: 4,
                idx_dim: 128,
                score_stride: batch.n_pools_max as u32,
                scale: 1.0 / (128.0f32).sqrt(),
            };
            let idx_old = bench_cb(&ctx, 10, |enc| {
                for q in &qsa_layers {
                    let qs = q.qsa_slot as u64;
                    qsa_ple.encode_qsa_idx_score_batch(
                        enc,
                        &ia,
                        (&batch.idx_q, 0),
                        (&state.idx_k_pooled, qs * pooled_layer_bytes),
                        (&batch.idx_scores, 0),
                    );
                }
            });
            let idx_til = bench_cb(&ctx, 10, |enc| {
                for q in &qsa_layers {
                    let qs = q.qsa_slot as u64;
                    qsa_ple.encode_qsa_idx_score_tiled(
                        enc,
                        &ia,
                        (&batch.idx_q, 0),
                        (&state.idx_k_pooled, qs * pooled_layer_bytes),
                        (&batch.idx_scores, 0),
                    );
                }
            });
            let idx_pold = bench_cb(&ctx, 10, |enc| {
                for q in &qsa_layers {
                    let qs = q.qsa_slot as u64;
                    qsa_ple.encode_qsa_idx_score_batch_paged(
                        enc,
                        &ia,
                        (&batch.idx_q, 0),
                        (&state.idx_k_pooled, qs * pooled_layer_bytes),
                        (&batch.idx_scores, 0),
                        (&b_pt, 0),
                    );
                }
            });
            let idx_ptil = bench_cb(&ctx, 10, |enc| {
                for q in &qsa_layers {
                    let qs = q.qsa_slot as u64;
                    qsa_ple.encode_qsa_idx_score_tiled_paged(
                        enc,
                        &ia,
                        (&batch.idx_q, 0),
                        (&state.idx_k_pooled, qs * pooled_layer_bytes),
                        (&batch.idx_scores, 0),
                        (&b_pt, 0),
                    );
                }
            });
            let sel_ms = bench_cb(&ctx, 10, |enc| {
                for _ in &qsa_layers {
                    qsa_ple.encode_qsa_selvec_1tg(
                        enc,
                        &QsaSelBatchArgs {
                            seq_pos0: sp0,
                            n_tok: nt,
                            kpool,
                            n_top_pool,
                            score_stride: batch.n_pools_max as u32,
                            sel_stride: 2080,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&batch.idx_scores, 0),
                        (&batch.sel_idxs, 0),
                    );
                }
            });
            println!(
                "  [{tag}] idx_score: lin {idx_old:.3}->{idx_til:.3}ms | pag {idx_pold:.3}->{idx_ptil:.3}ms | selvec_1tg={sel_ms:.3}ms"
            );
            let mut gqa_rows = Vec::new();
            for &ns in &[1u32, 2u32, 4u32, 8u32, 16u32] {
                let po_s = 16u32 * ns * 256u32;
                let pml_s = 16u32 * ns * 2u32;
                if (nt as usize) * (po_s as usize) > max_part_o_floats
                    || (nt as usize) * (pml_s as usize) > max_part_ml_floats
                {
                    continue;
                }
                let aa = QsaAttnBatchArgs {
                    seq_pos0: sp0,
                    n_tok: nt,
                    max_ctx: max_ctx as u32,
                    n_head: 16,
                    n_head_kv: 2,
                    head_dim: 256,
                    kpool,
                    n_top_pool,
                    n_splits: ns,
                    kv_mode: QsaKvMode::HadamardQ4_0 as u32,
                    q_stride: 4096,
                    sel_stride: 2080,
                    part_o_stride: po_s,
                    part_ml_stride: pml_s,
                    kq_scale: 1.0 / 16.0,
                    _pad0: 0,
                };
                let g_old = bench_cb(&ctx, 10, |enc| {
                    for q in &qsa_layers {
                        let qs = q.qsa_slot as u64;
                        qsa_ple.encode_qsa_gqa_grouped(
                            enc,
                            &aa,
                            (&batch.q, 0),
                            (&batch.gate, 0),
                            (&state.kv_k, qs * kv_layer_bytes),
                            (&state.kv_v, qs * kv_layer_bytes),
                            (&batch.sel_idxs, 0),
                            (&batch.part_o, 0),
                            (&batch.part_ml, 0),
                            (&batch.attn_gated, 0),
                        );
                    }
                });
                let g_v2 = bench_cb(&ctx, 10, |enc| {
                    for q in &qsa_layers {
                        let qs = q.qsa_slot as u64;
                        qsa_ple.encode_qsa_gqa_grouped_v2(
                            enc,
                            &aa,
                            (&batch.q, 0),
                            (&batch.gate, 0),
                            (&state.kv_k, qs * kv_layer_bytes),
                            (&state.kv_v, qs * kv_layer_bytes),
                            (&batch.sel_idxs, 0),
                            (&batch.part_o, 0),
                            (&batch.part_ml, 0),
                            (&batch.attn_gated, 0),
                        );
                    }
                });
                let gp_old = bench_cb(&ctx, 10, |enc| {
                    for q in &qsa_layers {
                        let qs = q.qsa_slot as u64;
                        qsa_ple.encode_qsa_gqa_grouped_paged(
                            enc,
                            &aa,
                            (&batch.q, 0),
                            (&batch.gate, 0),
                            (&state.kv_k, qs * kv_layer_bytes),
                            (&state.kv_v, qs * kv_layer_bytes),
                            (&batch.sel_idxs, 0),
                            (&batch.part_o, 0),
                            (&batch.part_ml, 0),
                            (&batch.attn_gated, 0),
                            (&b_pt, 0),
                        );
                    }
                });
                let gp_v2 = bench_cb(&ctx, 10, |enc| {
                    for q in &qsa_layers {
                        let qs = q.qsa_slot as u64;
                        qsa_ple.encode_qsa_gqa_grouped_paged_v2(
                            enc,
                            &aa,
                            (&batch.q, 0),
                            (&batch.gate, 0),
                            (&state.kv_k, qs * kv_layer_bytes),
                            (&state.kv_v, qs * kv_layer_bytes),
                            (&batch.sel_idxs, 0),
                            (&batch.part_o, 0),
                            (&batch.part_ml, 0),
                            (&batch.attn_gated, 0),
                            (&b_pt, 0),
                        );
                    }
                });
                println!(
                    "    gqa ns={ns:2}: lin {g_old:.3}->{g_v2:.3}ms | pag {gp_old:.3}->{gp_v2:.3}ms"
                );
                gqa_rows.push(json!({
                    "n_splits": ns, "lin_old": g_old, "lin_v2": g_v2,
                    "pag_old": gp_old, "pag_v2": gp_v2
                }));
            }
            ab2.insert(
                tag,
                json!({
                    "idx_lin_old": idx_old, "idx_lin_tiled": idx_til,
                    "idx_pag_old": idx_pold, "idx_pag_tiled": idx_ptil,
                    "selvec_1tg": sel_ms, "gqa": gqa_rows
                }),
            );
        }
        ab_json.insert("ab2_qsa".into(), json!(ab2));

        println!("\n=== Stage 2C-4J A/B 3: B=1 head breakdown & NR0=4 Q5_K/Q4_K ===");
        let nv = meta.n_vocab as u32;
        let b1_hc_dn = bench_cb(&ctx, 20, |enc| {
            bt.encode_hc_down_batch(
                enc,
                false,
                &EvbHcDownArgs {
                    n_tok: 1,
                    hc_dim: 8192,
                    n_lo: 256,
                    hc_mult: 4,
                    has_inject: 0,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&weights, head.output_hc_down_off),
                (&batch.xn, 0),
                (&batch.lo, 0),
                (&batch.inj, 0),
            );
        });
        let b1_hc_up = bench_cb(&ctx, 20, |enc| {
            bt.encode_hc_up_mix_batch(
                enc,
                true,
                &EvbHcUpArgs {
                    n_tok: 1,
                    n_embd: 2048,
                    hc_mult: 4,
                    hc_lr: 256,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
                (&weights, head.output_hc_up_off),
                (&batch.lo, 0),
                (&batch.xn, 0),
                (&batch.mixed, 0),
            );
        });
        let lm_args = EvbMmArgs {
            n_tok: 1,
            k: 2048,
            n: nv,
            _pad: 0,
        };
        let b1_lm_nr2 = bench_cb(&ctx, 20, |enc| {
            enc.set_compute_pipeline_state(&bt.mm_q5_k_b1);
            enc.set_bytes(0, 16, (&lm_args as *const EvbMmArgs).cast());
            enc.set_buffer(1, Some(&weights), head.output_weight_off);
            enc.set_buffer(2, Some(&batch.mixed), 0);
            enc.set_buffer(3, Some(&batch.logits_batch), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(nv.div_ceil(8)), 1, 1),
                MTLSize::new(128, 1, 1),
            );
        });
        let b1_lm_nr4 = bench_cb(&ctx, 20, |enc| {
            enc.set_compute_pipeline_state(&bt.mm_q5_k_l1_nr4_b1);
            enc.set_bytes(0, 16, (&lm_args as *const EvbMmArgs).cast());
            enc.set_buffer(1, Some(&weights), head.output_weight_off);
            enc.set_buffer(2, Some(&batch.mixed), 0);
            enc.set_buffer(3, Some(&batch.logits_batch), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(nv.div_ceil(16)), 1, 1),
                MTLSize::new(128, 1, 1),
            );
        });
        let b1_argmax = bench_cb(&ctx, 20, |enc| {
            bt.encode_argmax_batch(enc, 1, nv, (&batch.logits_batch, 0), (&batch.argmax_out, 0));
        });
        let gdn_a = EvbMmArgs {
            n_tok: 1,
            k: 2048,
            n: 12_288,
            _pad: 0,
        };
        let b1_gdn_nr2 = bench_cb(&ctx, 20, |enc| {
            for d in layer_descs.iter().filter(|d| d.is_recr != 0) {
                enc.set_compute_pipeline_state(&bt.mm_q4_k_b1);
                enc.set_bytes(0, 16, (&gdn_a as *const EvbMmArgs).cast());
                enc.set_buffer(1, Some(&weights), d.attn_qkv_gate_off);
                enc.set_buffer(2, Some(&batch.mixed), 0);
                enc.set_buffer(3, Some(&batch.qkvz), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(12_288u64.div_ceil(8), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        });
        let b1_gdn_nr4 = bench_cb(&ctx, 20, |enc| {
            for d in layer_descs.iter().filter(|d| d.is_recr != 0) {
                enc.set_compute_pipeline_state(&bt.mm_q4_k_nr4_b1);
                enc.set_bytes(0, 16, (&gdn_a as *const EvbMmArgs).cast());
                enc.set_buffer(1, Some(&weights), d.attn_qkv_gate_off);
                enc.set_buffer(2, Some(&batch.mixed), 0);
                enc.set_buffer(3, Some(&batch.qkvz), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(12_288u64.div_ceil(16), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        });
        let qq_a = EvbMmArgs {
            n_tok: 1,
            k: 2048,
            n: 8192,
            _pad: 0,
        };
        let b1_qq_nr2 = bench_cb(&ctx, 20, |enc| {
            for q in &qsa_layers {
                enc.set_compute_pipeline_state(&bt.mm_q5_k_b1);
                enc.set_bytes(0, 16, (&qq_a as *const EvbMmArgs).cast());
                enc.set_buffer(1, Some(&weights), q.attn_q_off);
                enc.set_buffer(2, Some(&batch.mixed), 0);
                enc.set_buffer(3, Some(&batch.q_full), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(8192u64.div_ceil(8), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        });
        let b1_qq_nr4 = bench_cb(&ctx, 20, |enc| {
            for q in &qsa_layers {
                enc.set_compute_pipeline_state(&bt.mm_q5_k_l1_nr4_b1);
                enc.set_bytes(0, 16, (&qq_a as *const EvbMmArgs).cast());
                enc.set_buffer(1, Some(&weights), q.attn_q_off);
                enc.set_buffer(2, Some(&batch.mixed), 0);
                enc.set_buffer(3, Some(&batch.q_full), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(8192u64.div_ceil(16), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        });
        let lm_bytes = (nv as u64) * 8 * 176;
        println!("  head B=1: hc_dn={b1_hc_dn:.4}ms hc_up={b1_hc_up:.4}ms argmax={b1_argmax:.4}ms");
        println!(
            "  lm_head Q5_K B=1: nr2={b1_lm_nr2:.4}ms ({:.1} GB/s) | nr4={b1_lm_nr4:.4}ms ({:.1} GB/s)",
            bw(lm_bytes, b1_lm_nr2),
            bw(lm_bytes, b1_lm_nr4)
        );
        println!("  gdn_qkvz Q4_K B=1 (30L): nr2={b1_gdn_nr2:.4}ms | nr4={b1_gdn_nr4:.4}ms");
        println!("  qsa_q    Q5_K B=1 (10L): nr2={b1_qq_nr2:.4}ms | nr4={b1_qq_nr4:.4}ms");
        ab_json.insert(
            "ab3_b1_nr4".into(),
            json!({
                "hc_dn_ms": b1_hc_dn, "hc_up_ms": b1_hc_up, "argmax_ms": b1_argmax,
                "lm_nr2_ms": b1_lm_nr2, "lm_nr4_ms": b1_lm_nr4,
                "gdn_nr2_ms": b1_gdn_nr2, "gdn_nr4_ms": b1_gdn_nr4,
                "qq_nr2_ms": b1_qq_nr2, "qq_nr4_ms": b1_qq_nr4,
            }),
        );
        if let Ok(p) = std::env::var("EVON_AB_4J_OUT") {
            let pp = PathBuf::from(p);
            if let Some(par) = pp.parent() {
                std::fs::create_dir_all(par).ok();
            }
            std::fs::write(&pp, serde_json::to_string_pretty(&ab_json).unwrap()).ok();
            println!("Wrote {}", pp.display());
        }
        return;
    }
    if std::env::var("EVON_AB_4K").as_deref() == Ok("1") {
        let bw = |bytes: u64, ms: f64| -> f64 { (bytes as f64) / (ms * 1e6) };
        let mut ab_json = serde_json::Map::new();
        let nv = meta.n_vocab as u32;

        println!("\n=== Stage 2C-4K A/B 1: Parallel 2-Pass Argmax vs Single-TG ===");
        let mut ab1 = serde_json::Map::new();
        for &nt in &[1u32, 2u32, 3u32, 8u32, 32u32] {
            let old_ms = bench_cb(&ctx, 15, |enc| {
                bt.encode_argmax_batch(
                    enc,
                    nt,
                    nv,
                    (&batch.logits_batch, 0),
                    (&batch.argmax_out, 0),
                );
            });
            let new_ms = bench_cb(&ctx, 15, |enc| {
                bt.encode_argmax_fast_batch(
                    enc,
                    nt,
                    nv,
                    (&batch.logits_batch, 0),
                    (&batch.argmax_part, 0),
                    (&batch.argmax_out, 0),
                );
            });
            println!(
                "  argmax B={nt:2}: single={old_ms:.4}ms | fast2p={new_ms:.4}ms (speedup={:.2}x)",
                old_ms / new_ms
            );
            ab1.insert(
                format!("b{nt}"),
                json!({"single_ms": old_ms, "fast_ms": new_ms}),
            );
        }
        ab_json.insert("ab1_argmax".into(), json!(ab1));

        println!("\n=== Stage 2C-4K A/B 2: Fused gdn_conv_ssm_evdn (t512/t1024) vs split ===");
        let mut ab2 = serde_json::Map::new();
        let ssm_lb = (32 * 16_384 * 4) as u64;
        let conv_lb = (3 * 8192 * 4) as u64;
        for &nt in &[1u32, 2u32, 3u32, 8u32, 32u32] {
            let split_ms = bench_cb(&ctx, 10, |enc| {
                for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                    let gs = desc.gdn_slot as u64;
                    bt.encode_gdn_conv_ssm_batch(
                        enc,
                        &EvbGdnConvSsmArgs {
                            n_tok: nt,
                            n_k_heads: 16,
                            n_v_heads: 32,
                            head_dim: 128,
                            qkvz_stride: 12_288,
                            n_snaps: 0,
                            conv_snap_stride: 0,
                            ssm_snap_stride: 0,
                            layer_conv_off: 0,
                            layer_ssm_off: 0,
                            eps: rms_eps,
                            _pad0: 0,
                        },
                        (&batch.qkvz, 0),
                        (&batch.ba, 0),
                        (&state.conv_a, gs * conv_lb),
                        (&state.conv_b, gs * conv_lb),
                        (&weights, desc.ssm_conv1d_off),
                        (&weights, desc.ssm_dt_off),
                        (&weights, desc.ssm_a_off),
                        (&state.ssm_state, gs * ssm_lb),
                        (&batch.gdn_out, 0),
                        (&batch.y_sq_part, 0),
                        (&batch.conv_snap, 0),
                        (&batch.ssm_snap, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.gdn_out, &batch.y_sq_part]);
                    bt.encode_gdn_evdn_batch(
                        enc,
                        &EvbGdnEvdnArgs {
                            n_tok: nt,
                            qkvz_stride: 12_288,
                            eps: rms_eps,
                            _pad: 0,
                        },
                        (&batch.gdn_out, 0),
                        (&batch.y_sq_part, 0),
                        (&batch.qkvz, 0),
                        (&weights, desc.ssm_norm_off),
                        (&batch.gdn_out, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.gdn_out]);
                }
            });
            let t512_ms = bench_cb(&ctx, 10, |enc| {
                for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                    let gs = desc.gdn_slot as u64;
                    bt.encode_gdn_conv_ssm_evdn_batch(
                        enc,
                        false,
                        &EvbGdnConvSsmArgs {
                            n_tok: nt,
                            n_k_heads: 16,
                            n_v_heads: 32,
                            head_dim: 128,
                            qkvz_stride: 12_288,
                            n_snaps: 0,
                            conv_snap_stride: 0,
                            ssm_snap_stride: 0,
                            layer_conv_off: 0,
                            layer_ssm_off: 0,
                            eps: rms_eps,
                            _pad0: 0,
                        },
                        (&batch.qkvz, 0),
                        (&batch.ba, 0),
                        (&state.conv_a, gs * conv_lb),
                        (&state.conv_b, gs * conv_lb),
                        (&weights, desc.ssm_conv1d_off),
                        (&weights, desc.ssm_dt_off),
                        (&weights, desc.ssm_a_off),
                        (&weights, desc.ssm_norm_off),
                        (&state.ssm_state, gs * ssm_lb),
                        (&batch.gdn_out, 0),
                        (&batch.conv_snap, 0),
                        (&batch.ssm_snap, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.gdn_out]);
                }
            });
            let t1024_ms = bench_cb(&ctx, 10, |enc| {
                for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                    let gs = desc.gdn_slot as u64;
                    bt.encode_gdn_conv_ssm_evdn_batch(
                        enc,
                        true,
                        &EvbGdnConvSsmArgs {
                            n_tok: nt,
                            n_k_heads: 16,
                            n_v_heads: 32,
                            head_dim: 128,
                            qkvz_stride: 12_288,
                            n_snaps: 0,
                            conv_snap_stride: 0,
                            ssm_snap_stride: 0,
                            layer_conv_off: 0,
                            layer_ssm_off: 0,
                            eps: rms_eps,
                            _pad0: 0,
                        },
                        (&batch.qkvz, 0),
                        (&batch.ba, 0),
                        (&state.conv_a, gs * conv_lb),
                        (&state.conv_b, gs * conv_lb),
                        (&weights, desc.ssm_conv1d_off),
                        (&weights, desc.ssm_dt_off),
                        (&weights, desc.ssm_a_off),
                        (&weights, desc.ssm_norm_off),
                        (&state.ssm_state, gs * ssm_lb),
                        (&batch.gdn_out, 0),
                        (&batch.conv_snap, 0),
                        (&batch.ssm_snap, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.gdn_out]);
                }
            });
            println!("  gdn_30L B={nt:2}: split={split_ms:.3}ms | t512={t512_ms:.3}ms | t1024={t1024_ms:.3}ms");
            ab2.insert(
                format!("b{nt}"),
                json!({"split_ms": split_ms, "t512_ms": t512_ms, "t1024_ms": t1024_ms}),
            );
        }
        ab_json.insert("ab2_gdn_evdn".into(), json!(ab2));

        println!(
            "\n=== Stage 2C-4K A/B 3: MoE GU C1 (direct/routed grid) vs C2 (grp3 flat-tile) ==="
        );
        let mut ab3 = serde_json::Map::new();
        let copy_routing = |ids: &[u32], logits: &[f32]| unsafe {
            let ep = batch.exp_ids.contents().cast::<u32>();
            let lp = batch.router_logits.contents().cast::<f32>();
            std::ptr::copy_nonoverlapping(ids.as_ptr(), ep, ids.len());
            std::ptr::copy_nonoverlapping(logits.as_ptr(), lp, logits.len());
        };
        let mut synth_ids_32 = vec![0u32; 32 * 16];
        let mut synth_logits_32 = vec![-10.0f32; 32 * (n_expert as usize)];
        for b in 0..32usize {
            for e in 0..8usize {
                let eid = ((b * 7 + e * 31 + (b / 2)) % 256) as u32;
                synth_ids_32[b * 16 + e] = eid;
                synth_logits_32[b * (n_expert as usize) + eid as usize] = 5.0 - (e as f32) * 0.1;
            }
        }
        let cases: Vec<(&str, u32, &[u32], &[f32])> = vec![
            (
                "b32_real",
                32,
                real_exp_ids_b32.as_deref().unwrap_or(&synth_ids_32),
                real_logits_b32.as_deref().unwrap_or(&synth_logits_32),
            ),
            ("b32_synth", 32, &synth_ids_32, &synth_logits_32),
            (
                "b8_real",
                8,
                real_exp_ids_b8
                    .as_deref()
                    .unwrap_or(&synth_ids_32[..8 * 16]),
                real_logits_b8
                    .as_deref()
                    .unwrap_or(&synth_logits_32[..8 * (n_expert as usize)]),
            ),
        ];
        for (cname, nt, ids, logits) in cases {
            copy_routing(ids, logits);
            let cb0 = ctx.queue().new_command_buffer();
            let enc0 = cb0.new_compute_command_encoder();
            moe.encode_route_and_tile_sort_batch(
                enc0,
                &evon_metal::MoeRouteGroupArgs {
                    n_tok: nt,
                    top_k: top_k_exp,
                    n_expert,
                    _pad: 0,
                },
                (&batch.router_logits, 0),
                (&batch.exp_ids, 0),
                (&batch.exp_w, 0),
                (&batch.moe_grp, 0),
            );
            enc0.end_encoding();
            cb0.commit();
            cb0.wait_until_completed();
            let (n_act, n_tiles) = unsafe {
                let mg = std::slice::from_raw_parts(batch.moe_grp.contents().cast::<u32>(), 2048);
                (mg[768], mg[769])
            };
            let rt_sep = bench_cb(&ctx, 10, |enc| {
                for _ in 0..40 {
                    bt.encode_moe_route_top8_batch(
                        enc,
                        &EvbRouteTop8Args {
                            n_tok: nt,
                            n_expert,
                            top_k: top_k_exp,
                            _pad: 0,
                        },
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.exp_ids]);
                }
            });
            let rt_til = bench_cb(&ctx, 10, |enc| {
                for _ in 0..40 {
                    moe.encode_route_and_tile_sort_batch(
                        enc,
                        &evon_metal::MoeRouteGroupArgs {
                            n_tok: nt,
                            top_k: top_k_exp,
                            n_expert,
                            _pad: 0,
                        },
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.moe_grp, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.moe_grp]);
                }
            });
            let full_bytes: u64 = layer_descs
                .iter()
                .map(|d| d.moe_gate_exp_bytes * 2 * u64::from(nt * top_k_exp))
                .sum();
            let uniq_bytes: u64 = layer_descs
                .iter()
                .map(|d| d.moe_gate_exp_bytes * 2 * u64::from(n_act))
                .sum();

            let mut best_dir = (f64::INFINITY, String::new());
            let mut best_rtd = (f64::INFINITY, String::new());
            for nr0 in [4u32, 8u32] {
                for &ng in &[4u64, 8u64, 16u64, 32u64, 64u64, 128u64] {
                    for &tpg in &[128u64, 256u64] {
                        let dms = bench_cb(&ctx, 5, |enc| {
                            for desc in &layer_descs {
                                moe.encode_gate_up_silu_nr_batch(
                                    enc,
                                    nr0,
                                    false,
                                    &MoeGateUpArgs {
                                        k: 2048,
                                        n_ff: desc.n_ff_exp,
                                        top_k: top_k_exp,
                                        dtype: desc.moe_gate_dtype,
                                        expert_bytes: desc.moe_gate_exp_bytes,
                                    },
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.exp_ids, 0),
                                    (&batch.moe_mid, 0),
                                    nt,
                                    ng,
                                    tpg,
                                );
                            }
                        }) + rt_sep;
                        if dms < best_dir.0 {
                            best_dir = (dms, format!("direct_nr{nr0} {ng}x{tpg}"));
                        }
                        let rms = bench_cb(&ctx, 5, |enc| {
                            for desc in &layer_descs {
                                moe.encode_gate_up_silu_routed_nr_batch(
                                    enc,
                                    nr0,
                                    false,
                                    &MoeGateUpRoutedArgs {
                                        k: 2048,
                                        n_ff: desc.n_ff_exp,
                                        top_k: top_k_exp,
                                        dtype: desc.moe_gate_dtype,
                                        n_expert,
                                        _pad0: 0,
                                        expert_bytes: desc.moe_gate_exp_bytes,
                                    },
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.router_logits, 0),
                                    (&batch.exp_ids, 0),
                                    (&batch.exp_w, 0),
                                    (&batch.moe_mid, 0),
                                    nt,
                                    ng,
                                    tpg,
                                );
                            }
                        });
                        if rms < best_rtd.0 {
                            best_rtd = (rms, format!("routed_nr{nr0} {ng}x{tpg}"));
                        }
                    }
                }
            }
            let mut best_g3 = (f64::INFINITY, String::new());
            for nr0 in [4u32, 8u32] {
                for &ng in &[38u64, 76u64, 114u64, 152u64, 228u64] {
                    for &tpg in &[128u64, 256u64] {
                        let gms = bench_cb(&ctx, 5, |enc| {
                            for desc in &layer_descs {
                                moe.encode_gate_up_silu_grp3_batch(
                                    enc,
                                    nr0,
                                    &MoeGateUpArgs {
                                        k: 2048,
                                        n_ff: desc.n_ff_exp,
                                        top_k: top_k_exp,
                                        dtype: desc.moe_gate_dtype,
                                        expert_bytes: desc.moe_gate_exp_bytes,
                                    },
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.moe_grp, 0),
                                    (&batch.moe_mid, 0),
                                    ng,
                                    tpg,
                                );
                            }
                        }) + rt_til;
                        if gms < best_g3.0 {
                            best_g3 = (gms, format!("grp3_nr{nr0} {ng}x{tpg}"));
                        }
                    }
                }
            }
            println!(
                "  [{cname}] n_act={n_act} n_tiles={n_tiles} | rt_sep={rt_sep:.3} rt_til={rt_til:.3}"
            );
            println!(
                "    BEST C1 direct: {} = {:.3}ms (equiv {:.1} GB/s)",
                best_dir.1,
                best_dir.0,
                bw(full_bytes, best_dir.0)
            );
            println!(
                "    BEST C1 routed: {} = {:.3}ms (equiv {:.1} GB/s)",
                best_rtd.1,
                best_rtd.0,
                bw(full_bytes, best_rtd.0)
            );
            println!(
                "    BEST C2 grp3  : {} = {:.3}ms (uniq {:.1} / equiv {:.1} GB/s)",
                best_g3.1,
                best_g3.0,
                bw(uniq_bytes, best_g3.0),
                bw(full_bytes, best_g3.0)
            );
            // Per-dtype breakdown on b32_real (direct 128x128 vs routed 16x128 vs grp3 152x128)
            let mut dt_obj = serde_json::Map::new();
            if cname == "b32_real" {
                for &(dt_id, dname) in &[(16u32, "IQ2_XXS"), (19u32, "IQ1_S"), (29u32, "IQ1_M")] {
                    let cnt_l = layer_descs
                        .iter()
                        .filter(|d| d.moe_gate_dtype == dt_id)
                        .count();
                    if cnt_l == 0 {
                        continue;
                    }
                    let d_ms = bench_cb(&ctx, 6, |enc| {
                        for desc in layer_descs.iter().filter(|d| d.moe_gate_dtype == dt_id) {
                            moe.encode_gate_up_silu_nr_batch(
                                enc,
                                4,
                                false,
                                &MoeGateUpArgs {
                                    k: 2048,
                                    n_ff: desc.n_ff_exp,
                                    top_k: top_k_exp,
                                    dtype: dt_id,
                                    expert_bytes: desc.moe_gate_exp_bytes,
                                },
                                (&weights, desc.ffn_gate_exps_off),
                                (&weights, desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                (&batch.exp_ids, 0),
                                (&batch.moe_mid, 0),
                                nt,
                                128,
                                128,
                            );
                        }
                    });
                    let r_ms = bench_cb(&ctx, 6, |enc| {
                        for desc in layer_descs.iter().filter(|d| d.moe_gate_dtype == dt_id) {
                            moe.encode_gate_up_silu_routed_nr_batch(
                                enc,
                                4,
                                false,
                                &MoeGateUpRoutedArgs {
                                    k: 2048,
                                    n_ff: desc.n_ff_exp,
                                    top_k: top_k_exp,
                                    dtype: dt_id,
                                    n_expert,
                                    _pad0: 0,
                                    expert_bytes: desc.moe_gate_exp_bytes,
                                },
                                (&weights, desc.ffn_gate_exps_off),
                                (&weights, desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                (&batch.router_logits, 0),
                                (&batch.exp_ids, 0),
                                (&batch.exp_w, 0),
                                (&batch.moe_mid, 0),
                                nt,
                                16,
                                128,
                            );
                        }
                    });
                    let g4_ms = bench_cb(&ctx, 6, |enc| {
                        for desc in layer_descs.iter().filter(|d| d.moe_gate_dtype == dt_id) {
                            moe.encode_gate_up_silu_grp3_batch(
                                enc,
                                4,
                                &MoeGateUpArgs {
                                    k: 2048,
                                    n_ff: desc.n_ff_exp,
                                    top_k: top_k_exp,
                                    dtype: dt_id,
                                    expert_bytes: desc.moe_gate_exp_bytes,
                                },
                                (&weights, desc.ffn_gate_exps_off),
                                (&weights, desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                (&batch.moe_grp, 0),
                                (&batch.moe_mid, 0),
                                152,
                                128,
                            );
                        }
                    });
                    let g8_ms = bench_cb(&ctx, 6, |enc| {
                        for desc in layer_descs.iter().filter(|d| d.moe_gate_dtype == dt_id) {
                            moe.encode_gate_up_silu_grp3_batch(
                                enc,
                                8,
                                &MoeGateUpArgs {
                                    k: 2048,
                                    n_ff: desc.n_ff_exp,
                                    top_k: top_k_exp,
                                    dtype: dt_id,
                                    expert_bytes: desc.moe_gate_exp_bytes,
                                },
                                (&weights, desc.ffn_gate_exps_off),
                                (&weights, desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                (&batch.moe_grp, 0),
                                (&batch.moe_mid, 0),
                                152,
                                128,
                            );
                        }
                    });
                    println!("    [{dname} {cnt_l:2}L] dir4_128={d_ms:.3}ms | rtd4_16={r_ms:.3}ms | grp3_nr4={g4_ms:.3}ms | grp3_nr8={g8_ms:.3}ms");
                    dt_obj.insert(dname.into(), json!({"layers": cnt_l, "dir4": d_ms, "rtd4_16": r_ms, "grp3_nr4": g4_ms, "grp3_nr8": g8_ms}));
                }
            }
            ab3.insert(
                cname.into(),
                json!({
                    "n_active": n_act, "n_tiles": n_tiles, "rt_sep": rt_sep, "rt_til": rt_til,
                    "best_dir": {"cfg": best_dir.1, "ms": best_dir.0},
                    "best_rtd": {"cfg": best_rtd.1, "ms": best_rtd.0},
                    "best_grp3": {"cfg": best_g3.1, "ms": best_g3.0},
                    "per_dtype": dt_obj,
                }),
            );
        }
        ab_json.insert("ab3_moe".into(), json!(ab3));
        if let Ok(p) = std::env::var("EVON_AB_4K_OUT") {
            let pp = PathBuf::from(p);
            if let Some(par) = pp.parent() {
                std::fs::create_dir_all(par).ok();
            }
            std::fs::write(&pp, serde_json::to_string_pretty(&ab_json).unwrap()).ok();
            println!("Wrote {}", pp.display());
        }
        return;
    }
    if std::env::var("EVON_AB_4L").as_deref() == Ok("1") {
        let mut ab = serde_json::Map::new();
        println!("\n=== Stage 2C-4L A/B 1: B=32 db MMA32 vs 2x2 MMA32 ===");
        let mut ab1 = serde_json::Map::new();
        let mm_run = |pso: &metal::ComputePipelineState,
                      nt: u32,
                      k: u32,
                      n: u32,
                      iters: usize,
                      is_recr: Option<bool>,
                      field: &str| {
            let args = EvbMmArgs {
                n_tok: nt,
                k,
                n,
                _pad: 0,
            };
            bench_cb(&ctx, iters, |enc| {
                for (i, d) in layer_descs.iter().enumerate() {
                    if let Some(r) = is_recr {
                        if (d.is_recr != 0) != r {
                            continue;
                        }
                    }
                    let (w_off, x_buf, y_buf) = match field {
                        "gdn_qkvz" => (d.attn_qkv_gate_off, &batch.mixed, &batch.qkvz),
                        "gdn_out" => (d.ssm_out_off, &batch.gdn_out, &batch.blk_out),
                        "qsa_qkv" => {
                            let q = qsa_layers.iter().find(|q| q.layer_idx == i).unwrap();
                            (q.attn_q_off, &batch.mixed, &batch.q_full)
                        }
                        "qsa_out" => {
                            let q = qsa_layers.iter().find(|q| q.layer_idx == i).unwrap();
                            (q.attn_out_off, &batch.attn_gated, &batch.blk_out)
                        }
                        _ => unreachable!(),
                    };
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(0, 16, (&args as *const EvbMmArgs).cast());
                    enc.set_buffer(1, Some(&weights), w_off);
                    enc.set_buffer(2, Some(x_buf), 0);
                    enc.set_buffer(3, Some(y_buf), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(u64::from(n.div_ceil(32)), 1, 1),
                        MTLSize::new(128, 1, 1),
                    );
                }
            })
        };
        for (nm, p_old, p_new, k, n, r) in [
            (
                "gdn_qkvz",
                &bt.mm_q4_k_mma32_2x2_b32,
                &bt.mm_q4_k_mma32_2x2_db_b32,
                2048u32,
                12_288u32,
                Some(true),
            ),
            (
                "gdn_out",
                &bt.mm_q4_k_mma32_2x2_b32,
                &bt.mm_q4_k_mma32_2x2_db_b32,
                4096,
                2048,
                Some(true),
            ),
            (
                "qsa_qkv",
                &bt.mm_q5_k_mma32_2x2_b32,
                &bt.mm_q5_k_mma32_2x2_db_b32,
                2048,
                8192,
                Some(false),
            ),
            (
                "qsa_out",
                &bt.mm_q5_k_mma32_2x2_b32,
                &bt.mm_q5_k_mma32_2x2_db_b32,
                4096,
                2048,
                Some(false),
            ),
        ] {
            let mo = mm_run(p_old, 32, k, n, 12, r, nm);
            let mn = mm_run(p_new, 32, k, n, 12, r, nm);
            println!(
                "  B=32 {nm:10}: 2x2={mo:.3}ms | db={mn:.3}ms ({:+.1}%)",
                100.0 * (mn - mo) / mo
            );
            ab1.insert(nm.into(), json!({"old_ms": mo, "db_ms": mn}));
        }
        let up_run = |pso: &metal::ComputePipelineState, nt: u32, iters: usize| {
            let ua = EvbHcUpArgs {
                n_tok: nt,
                n_embd: 2048,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            bench_cb(&ctx, iters, |enc| {
                for d in &layer_descs {
                    for w_off in [d.hc_attn_up_off, d.hc_ffn_up_off] {
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            std::mem::size_of::<EvbHcUpArgs>() as u64,
                            (&ua as *const EvbHcUpArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&weights), w_off);
                        enc.set_buffer(2, Some(&batch.lo), 0);
                        enc.set_buffer(3, Some(&batch.xn), 0);
                        enc.set_buffer(4, Some(&batch.mixed), 0);
                        enc.dispatch_thread_groups(
                            MTLSize::new(2048u64.div_ceil(32), 1, 1),
                            MTLSize::new(128, 1, 1),
                        );
                    }
                }
            })
        };
        let u_old = up_run(&bt.hc_up_mix_q4_k_mma32_2x2_b32, 32, 12);
        let u_new = up_run(&bt.hc_up_mix_q4_k_mma32_2x2_db_b32, 32, 12);
        println!(
            "  B=32 hc_up_mix : 2x2={u_old:.3}ms | db={u_new:.3}ms ({:+.1}%)",
            100.0 * (u_new - u_old) / u_old
        );
        ab1.insert("hc_up_mix".into(), json!({"old_ms": u_old, "db_ms": u_new}));
        ab.insert("ab1_b32_db".into(), json!(ab1));

        println!("\n=== Stage 2C-4L A/B 2: B=4 & B=8 hc_up_mix & router+shexp MMA ===");
        let mut ab2 = serde_json::Map::new();
        for &nt in &[4u32, 8u32] {
            let u_sc = bench_cb(&ctx, 12, |enc| {
                let ua = EvbHcUpArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    hc_lr: 256,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                for d in &layer_descs {
                    for w_off in [d.hc_attn_up_off, d.hc_ffn_up_off] {
                        bt.encode_hc_up_mix_batch(
                            enc,
                            false,
                            &ua,
                            (&weights, w_off),
                            (&batch.lo, 0),
                            (&batch.xn, 0),
                            (&batch.mixed, 0),
                        );
                    }
                }
            });
            let u_b8 = up_run(&bt.hc_up_mix_q4_k_mma32_b8, nt, 12);
            let u_db = up_run(&bt.hc_up_mix_q4_k_mma32_2x2_db_b32, nt, 12);
            let rs_sc = bench_cb(&ctx, 12, |enc| {
                let ra = EvbRouterShexpArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    n_expert,
                    n_ff_shexp: 512,
                };
                for d in &layer_descs {
                    bt.encode_ffn_router_shexp_batch(
                        enc,
                        false,
                        &ra,
                        (&weights, d.ffn_gate_inp_off),
                        (&weights, d.ffn_gate_inp_shexp_off),
                        (&weights, d.ffn_gate_shexp_off),
                        (&weights, d.ffn_up_shexp_off),
                        (&batch.mixed, 0),
                        (&batch.router_logits, 0),
                        (&batch.shexp_gate, 0),
                        (&batch.shexp_mid, 0),
                    );
                }
            });
            let rs_mm = bench_cb(&ctx, 12, |enc| {
                let ra = EvbRouterShexpArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    n_expert,
                    n_ff_shexp: 512,
                };
                for d in &layer_descs {
                    enc.set_compute_pipeline_state(&bt.ffn_router_shexp_mma_b32);
                    enc.set_bytes(0, 16, (&ra as *const EvbRouterShexpArgs).cast());
                    enc.set_buffer(1, Some(&weights), d.ffn_gate_inp_off);
                    enc.set_buffer(2, Some(&weights), d.ffn_gate_inp_shexp_off);
                    enc.set_buffer(3, Some(&weights), d.ffn_gate_shexp_off);
                    enc.set_buffer(4, Some(&weights), d.ffn_up_shexp_off);
                    enc.set_buffer(5, Some(&batch.mixed), 0);
                    enc.set_buffer(6, Some(&batch.router_logits), 0);
                    enc.set_buffer(7, Some(&batch.shexp_gate), 0);
                    enc.set_buffer(8, Some(&batch.shexp_mid), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(u64::from(n_expert.div_ceil(16) + 512u32.div_ceil(16)), 1, 1),
                        MTLSize::new(128, 1, 1),
                    );
                }
            });
            let sd_sc = bench_cb(&ctx, 12, |enc| {
                let ra = EvbRouterShexpArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    n_expert,
                    n_ff_shexp: 512,
                };
                for d in &layer_descs {
                    bt.encode_ffn_shexp_down_batch(
                        enc,
                        false,
                        &ra,
                        (&weights, d.ffn_down_shexp_off),
                        (&batch.shexp_mid, 0),
                        (&batch.shexp_gate, 0),
                        (&batch.blk_out, 0),
                    );
                }
            });
            let sd_mm = bench_cb(&ctx, 12, |enc| {
                let ra = EvbRouterShexpArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    n_expert,
                    n_ff_shexp: 512,
                };
                for d in &layer_descs {
                    enc.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_mma_b32);
                    enc.set_bytes(0, 16, (&ra as *const EvbRouterShexpArgs).cast());
                    enc.set_buffer(1, Some(&weights), d.ffn_down_shexp_off);
                    enc.set_buffer(2, Some(&batch.shexp_mid), 0);
                    enc.set_buffer(3, Some(&batch.shexp_gate), 0);
                    enc.set_buffer(4, Some(&batch.blk_out), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(2048u64.div_ceil(32), 1, 1),
                        MTLSize::new(128, 1, 1),
                    );
                }
            });
            println!("  B={nt} hc_up_mix : scalar={u_sc:.3}ms | mma32_b8={u_b8:.3}ms | db_b32={u_db:.3}ms");
            println!("  B={nt} router+sh : scalar={rs_sc:.3}ms | mma_b32={rs_mm:.3}ms");
            println!("  B={nt} shexp_dn  : scalar={sd_sc:.3}ms | mma_b32={sd_mm:.3}ms");
            ab2.insert(format!("b{nt}"), json!({"hc_up_sc": u_sc, "hc_up_b8": u_b8, "hc_up_db": u_db, "rs_sc": rs_sc, "rs_mm": rs_mm, "sd_sc": sd_sc, "sd_mm": sd_mm}));
        }
        ab.insert("ab2_b4_b8".into(), json!(ab2));

        println!("\n=== Stage 2C-4L A/B 3: PLE B=32 BF16 scalar vs mma_b32 ===");
        if let Some(ref p) = ple_offsets {
            let desc = &layer_descs[p.layer_idx];
            let p_sc = bench_cb(&ctx, 12, |enc| {
                bt.encode_mm_bf16_scalar(
                    enc,
                    32,
                    2048,
                    8192,
                    (&weights, p.key_off),
                    (&batch.ple_emb, 0),
                    (&batch.q_full, 0),
                );
                bt.encode_mm_bf16_scalar(
                    enc,
                    32,
                    2048,
                    2048,
                    (&weights, p.value_off),
                    (&batch.ple_emb, 0),
                    (&batch.mixed, 0),
                );
                enc.memory_barrier_with_resources(&[&batch.q_full, &batch.mixed]);
                qsa_ple.encode_ple_gate_conv_batch(
                    enc,
                    &evon_metal::PleGateConvBatchArgs {
                        n_tok: 32,
                        batch_offset: 0,
                        n_snaps: 0,
                        n_embd: 2048,
                        hc_mult: 4,
                        conv_kernel: 4,
                        ngram_size: 3,
                        fuse_hc_norm: 1,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                    (&batch.q_full, 0),
                    (&batch.mixed, 0),
                    (&weights, p.norm_key_off),
                    (&weights, p.norm_query_off),
                    (&weights, p.norm_conv_off),
                    (&weights, p.conv1d_off),
                    (&weights, desc.hc_attn_norm_off),
                    (&state.ple_conv_state, 0),
                    (&batch.res_hc, 0),
                    (&batch.xn, 0),
                    (&batch.ple_conv_snap, 0),
                );
            });
            let p_mm = bench_cb(&ctx, 12, |enc| {
                bt.encode_mm(
                    enc,
                    &bt.mm_bf16_f32,
                    false,
                    32,
                    2048,
                    8192,
                    (&weights, p.key_off),
                    (&batch.ple_emb, 0),
                    (&batch.q_full, 0),
                );
                bt.encode_mm(
                    enc,
                    &bt.mm_bf16_f32,
                    false,
                    32,
                    2048,
                    2048,
                    (&weights, p.value_off),
                    (&batch.ple_emb, 0),
                    (&batch.mixed, 0),
                );
                enc.memory_barrier_with_resources(&[&batch.q_full, &batch.mixed]);
                qsa_ple.encode_ple_gate_conv_batch(
                    enc,
                    &evon_metal::PleGateConvBatchArgs {
                        n_tok: 32,
                        batch_offset: 0,
                        n_snaps: 0,
                        n_embd: 2048,
                        hc_mult: 4,
                        conv_kernel: 4,
                        ngram_size: 3,
                        fuse_hc_norm: 1,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                    (&batch.q_full, 0),
                    (&batch.mixed, 0),
                    (&weights, p.norm_key_off),
                    (&weights, p.norm_query_off),
                    (&weights, p.norm_conv_off),
                    (&weights, p.conv1d_off),
                    (&weights, desc.hc_attn_norm_off),
                    (&state.ple_conv_state, 0),
                    (&batch.res_hc, 0),
                    (&batch.xn, 0),
                    (&batch.ple_conv_snap, 0),
                );
            });
            println!(
                "  B=32 PLE: scalar={p_sc:.3}ms | mma_b32={p_mm:.3}ms ({:+.1}%)",
                100.0 * (p_mm - p_sc) / p_sc
            );
            ab.insert(
                "ab3_ple_b32".into(),
                json!({"scalar_ms": p_sc, "mma_ms": p_mm}),
            );
        }

        println!("\n=== Stage 2C-4L A/B 4: moe_dn grid sweep ===");
        let mut ab4 = serde_json::Map::new();
        for &nt in &[1u32, 2u32, 3u32, 8u32, 32u32] {
            let mut row = serde_json::Map::new();
            print!("  moe_dn B={nt:2}: ");
            for &ng in &[16u64, 32u64, 38u64, 64u64, 76u64, 128u64] {
                let ms = bench_cb(&ctx, 10, |enc| {
                    for d in &layer_descs {
                        moe.encode_down_merge_batch(
                            enc,
                            &MoeDownMergeArgs {
                                k: d.n_ff_exp,
                                n: 2048,
                                top_k: top_k_exp,
                                dtype: d.moe_down_dtype,
                                has_shexp: 1,
                                _pad: 0,
                                expert_bytes: d.moe_down_exp_bytes,
                            },
                            (&weights, d.ffn_down_exps_off),
                            (&batch.moe_mid, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.blk_out, 0),
                            (&batch.blk_out, 0),
                            nt,
                            ng,
                            128,
                        );
                    }
                });
                print!("{ng}={ms:.3} ");
                row.insert(format!("{ng}"), json!(ms));
            }
            println!();
            ab4.insert(format!("b{nt}"), json!(row));
        }
        ab.insert("ab4_moe_dn".into(), json!(ab4));
        if let Ok(p) = std::env::var("EVON_AB_4L_OUT") {
            let pp = PathBuf::from(p);
            if let Some(par) = pp.parent() {
                std::fs::create_dir_all(par).ok();
            }
            std::fs::write(&pp, serde_json::to_string_pretty(&ab).unwrap()).ok();
            println!("Wrote {}", pp.display());
        }
        return;
    }
    if std::env::var("EVON_GAP_AUDIT").as_deref() == Ok("1") {
        println!("\n=== Stage 2C-4M Gap/Barrier Serialization Audit (nobar vs per-layer bar) ===");
        let mut audit = serde_json::Map::new();
        for (n_tok, seq_pos, logits_mode) in [
            (1usize, 64u32, BatchLogitsMode::LastOnly),
            (3, 64, BatchLogitsMode::All),
            (8, 64, BatchLogitsMode::None),
            (32, 64, BatchLogitsMode::None),
        ] {
            let nt = n_tok as u32;
            let tag = format!("b{n_tok}_p{seq_pos}");
            let full_ms = report
                .get(&tag)
                .and_then(|v| v.get("full_ms"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);

            if n_tok == 32 {
                if let (Some(ids), Some(lg)) = (&real_exp_ids_b32, &real_logits_b32) {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            ids.as_ptr(),
                            batch.exp_ids.contents().cast::<u32>(),
                            ids.len(),
                        );
                        std::ptr::copy_nonoverlapping(
                            lg.as_ptr(),
                            batch.router_logits.contents().cast::<f32>(),
                            lg.len(),
                        );
                    }
                }
            } else if n_tok == 8 {
                if let (Some(ids), Some(lg)) = (&real_exp_ids_b8, &real_logits_b8) {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            ids.as_ptr(),
                            batch.exp_ids.contents().cast::<u32>(),
                            ids.len(),
                        );
                        std::ptr::copy_nonoverlapping(
                            lg.as_ptr(),
                            batch.router_logits.contents().cast::<f32>(),
                            lg.len(),
                        );
                    }
                }
            }

            let mut cats: Vec<(&'static str, f64, f64)> = Vec::new();
            let mut push_cat = |name: &'static str, nb: f64, br: f64| {
                cats.push((name, nb, br));
            };

            // 1. hc_post_norm (80x)
            let f_hc_post = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                for desc in &layer_descs {
                    bt.encode_hc_post_norm_batch(
                        enc,
                        &EvbHcNormArgs {
                            n_tok: nt,
                            n_embd: 2048,
                            hc_mult: 4,
                            save_h_out: 0,
                            skip_norm: 0,
                            rms_eps,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&batch.res_hc, 0),
                        (&batch.blk_out, 0),
                        (&batch.inj, 0),
                        (&weights, desc.hc_attn_norm_off),
                        (&batch.xn, 0),
                        (&batch.res_hc, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.res_hc, &batch.xn]);
                    }
                    bt.encode_hc_post_norm_batch(
                        enc,
                        &EvbHcNormArgs {
                            n_tok: nt,
                            n_embd: 2048,
                            hc_mult: 4,
                            save_h_out: 0,
                            skip_norm: 0,
                            rms_eps,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&batch.res_hc, 0),
                        (&batch.blk_out, 0),
                        (&batch.inj, 0),
                        (&weights, desc.hc_ffn_norm_off),
                        (&batch.xn, 0),
                        (&batch.res_hc, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.res_hc, &batch.xn]);
                    }
                }
            };
            push_cat(
                "hc_post_norm (80x)",
                bench_cb(&ctx, 10, |e| f_hc_post(e, false)),
                bench_cb(&ctx, 10, |e| f_hc_post(e, true)),
            );

            // 2. hc_down (80x)
            let f_hc_down = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                for desc in &layer_descs {
                    bt.encode_hc_down_sk4_batch(
                        enc,
                        false,
                        &EvbHcDownArgs {
                            n_tok: nt,
                            hc_dim: 8192,
                            n_lo: 256,
                            hc_mult: 4,
                            has_inject: 1,
                            inv_hc: 0.25,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&weights, desc.hc_attn_down_off),
                        (&batch.xn, 0),
                        (&batch.hc_down_part, 0),
                        (&batch.lo, 0),
                        (&batch.inj, 0),
                        !with_bar,
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.lo]);
                    }
                    bt.encode_hc_down_sk4_batch(
                        enc,
                        false,
                        &EvbHcDownArgs {
                            n_tok: nt,
                            hc_dim: 8192,
                            n_lo: 256,
                            hc_mult: 4,
                            has_inject: 1,
                            inv_hc: 0.25,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&weights, desc.hc_ffn_down_off),
                        (&batch.xn, 0),
                        (&batch.hc_down_part, 0),
                        (&batch.lo, 0),
                        (&batch.inj, 0),
                        !with_bar,
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.lo]);
                    }
                }
            };
            push_cat(
                "hc_down (80x Q8_0)",
                bench_cb(&ctx, 10, |e| f_hc_down(e, false)),
                bench_cb(&ctx, 10, |e| f_hc_down(e, true)),
            );

            // 3. hc_up_mix (80x)
            let f_hc_up = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                for desc in &layer_descs {
                    bt.encode_hc_up_mix_batch(
                        enc,
                        false,
                        &EvbHcUpArgs {
                            n_tok: nt,
                            n_embd: 2048,
                            hc_mult: 4,
                            hc_lr: 256,
                            inv_hc: 0.25,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                        (&weights, desc.hc_attn_up_off),
                        (&batch.lo, 0),
                        (&batch.xn, 0),
                        (&batch.mixed, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.mixed]);
                    }
                    bt.encode_hc_up_mix_batch(
                        enc,
                        false,
                        &EvbHcUpArgs {
                            n_tok: nt,
                            n_embd: 2048,
                            hc_mult: 4,
                            hc_lr: 256,
                            inv_hc: 0.25,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                        (&weights, desc.hc_ffn_up_off),
                        (&batch.lo, 0),
                        (&batch.xn, 0),
                        (&batch.mixed, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.mixed]);
                    }
                }
            };
            push_cat(
                "hc_up_mix (80x Q4_K)",
                bench_cb(&ctx, 10, |e| f_hc_up(e, false)),
                bench_cb(&ctx, 10, |e| f_hc_up(e, true)),
            );

            // 4. gdn_qkvz+ba (30x)
            let f_gdn_qkvz = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                    bt.encode_mm(
                        enc,
                        &bt.mm_q4_k_f32,
                        false,
                        nt,
                        2048,
                        12_288,
                        (&weights, desc.attn_qkv_gate_off),
                        (&batch.mixed, 0),
                        (&batch.qkvz, 0),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q8_0_f32,
                        false,
                        nt,
                        2048,
                        64,
                        (&weights, desc.ssm_beta_alpha_off),
                        (&batch.mixed, 0),
                        (&batch.ba, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.qkvz, &batch.ba]);
                    }
                }
            };
            push_cat(
                "gdn_qkvz+ba (30x)",
                bench_cb(&ctx, 10, |e| f_gdn_qkvz(e, false)),
                bench_cb(&ctx, 10, |e| f_gdn_qkvz(e, true)),
            );

            // 5. gdn_out (30x)
            let f_gdn_out = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                    bt.encode_mm(
                        enc,
                        &bt.mm_q4_k_f32,
                        false,
                        nt,
                        4096,
                        2048,
                        (&weights, desc.ssm_out_off),
                        (&batch.gdn_out, 0),
                        (&batch.blk_out, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.blk_out]);
                    }
                }
            };
            push_cat(
                "gdn_out (30x Q4_K)",
                bench_cb(&ctx, 10, |e| f_gdn_out(e, false)),
                bench_cb(&ctx, 10, |e| f_gdn_out(e, true)),
            );

            // 6. gdn_recur (30x)
            let conv_snap_stride = (batch.n_gdn * 3 * 8192) as u32;
            let ssm_snap_stride = (batch.n_gdn * 32 * 16_384) as u32;
            let f_gdn_recur = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                    let cv_bytes = u64::from(desc.gdn_slot * 3 * 8192) * 4;
                    let st_bytes = u64::from(desc.gdn_slot * 32 * 16_384) * 4;
                    bt.encode_gdn_conv_ssm_evdn_batch(
                        enc,
                        nt <= 3,
                        &EvbGdnConvSsmArgs {
                            n_tok: nt,
                            n_k_heads: 16,
                            n_v_heads: 32,
                            head_dim: 128,
                            qkvz_stride: 12_288,
                            n_snaps: 0,
                            conv_snap_stride,
                            ssm_snap_stride,
                            layer_conv_off: desc.gdn_slot * 3 * 8192,
                            layer_ssm_off: desc.gdn_slot * 32 * 16_384,
                            eps: rms_eps,
                            _pad0: 0,
                        },
                        (&batch.qkvz, 0),
                        (&batch.ba, 0),
                        (&state.conv_a, cv_bytes),
                        (&state.conv_b, cv_bytes),
                        (&weights, desc.ssm_conv1d_off),
                        (&weights, desc.ssm_dt_off),
                        (&weights, desc.ssm_a_off),
                        (&weights, desc.ssm_norm_off),
                        (&state.ssm_state, st_bytes),
                        (&batch.gdn_out, 0),
                        (&batch.conv_snap, 0),
                        (&batch.ssm_snap, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.gdn_out]);
                    }
                }
            };
            push_cat(
                "gdn_recur (30x)",
                bench_cb(&ctx, 10, |e| f_gdn_recur(e, false)),
                bench_cb(&ctx, 10, |e| f_gdn_recur(e, true)),
            );

            // 7. qsa_qkv + qsa_idx (10x)
            let f_qsa_qkv = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                for q in &qsa_layers {
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        nt,
                        2048,
                        8192,
                        (&weights, q.attn_q_off),
                        (&batch.mixed, 0),
                        (&batch.q_full, 0),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        nt,
                        2048,
                        512,
                        (&weights, q.attn_k_off),
                        (&batch.mixed, 0),
                        (&batch.k, 0),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        nt,
                        2048,
                        512,
                        (&weights, q.attn_v_off),
                        (&batch.mixed, 0),
                        (&batch.v, 0),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_bf16_f32,
                        false,
                        nt,
                        2048,
                        512,
                        (&weights, q.idx_q_off),
                        (&batch.mixed, 0),
                        (&batch.idx_q_raw, 0),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_bf16_f32,
                        false,
                        nt,
                        2048,
                        128,
                        (&weights, q.idx_k_off),
                        (&batch.mixed, 0),
                        (&batch.idx_k_raw, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[
                            &batch.q_full,
                            &batch.k,
                            &batch.v,
                            &batch.idx_q_raw,
                            &batch.idx_k_raw,
                        ]);
                    }
                }
            };
            push_cat(
                "qsa_qkv+idx (10x)",
                bench_cb(&ctx, 10, |e| f_qsa_qkv(e, false)),
                bench_cb(&ctx, 10, |e| f_qsa_qkv(e, true)),
            );

            // 8. qsa_out (10x)
            let f_qsa_out = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                for q in &qsa_layers {
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        nt,
                        4096,
                        2048,
                        (&weights, q.attn_out_off),
                        (&batch.attn_gated, 0),
                        (&batch.blk_out, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.blk_out]);
                    }
                }
            };
            push_cat(
                "qsa_out (10x Q5_K)",
                bench_cb(&ctx, 10, |e| f_qsa_out(e, false)),
                bench_cb(&ctx, 10, |e| f_qsa_out(e, true)),
            );

            // 9. qsa_core (10x) with real internal barriers
            let kv_layer_bytes = 2u64 * (max_ctx as u64) * state.kv_elem_bytes;
            let ring_layer_bytes = (4 * 128 * 4) as u64;
            let pooled_layer_bytes = (batch.n_pools_max * 128 * 2) as u64;
            let n_top_pool = top_k_budget / kpool;
            let f_qsa_core = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                for q in &qsa_layers {
                    let qs = q.qsa_slot as u64;
                    let prep_args = evon_metal::QsaPrepBatchArgs {
                        seq_pos0: seq_pos,
                        n_tok: nt,
                        max_ctx: max_ctx as u32,
                        n_head: 16,
                        n_head_kv: 2,
                        head_dim: 256,
                        n_idx_head: 4,
                        idx_dim: 128,
                        kpool,
                        n_rot: 64,
                        kv_mode: QsaKvMode::HadamardQ4_0 as u32,
                        rope_freq_base: meta.rope_freq_base,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                        sections: meta.rope_sections,
                    };
                    qsa_ple.encode_qsa_prep_batch(
                        enc,
                        &prep_args,
                        (&batch.q_full, 0),
                        (&batch.k, 0),
                        (&batch.v, 0),
                        (&batch.idx_q_raw, 0),
                        (&batch.idx_k_raw, 0),
                        (&state.idx_k_ring, qs * ring_layer_bytes),
                        (&weights, q.q_norm_off),
                        (&weights, q.k_norm_off),
                        (&weights, q.idx_q_norm_off),
                        (&weights, q.idx_k_norm_off),
                        (&batch.q, 0),
                        (&batch.gate, 0),
                        (&batch.idx_q, 0),
                        (&state.kv_k, qs * kv_layer_bytes),
                        (&state.kv_v, qs * kv_layer_bytes),
                        (&state.idx_k_pooled, qs * pooled_layer_bytes),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[
                            &state.kv_k,
                            &state.kv_v,
                            &state.idx_k_pooled,
                            &batch.q,
                            &batch.gate,
                            &batch.idx_q,
                        ]);
                    }
                    qsa_ple.encode_qsa_ring_update_batch(
                        enc,
                        &prep_args,
                        (&batch.idx_k_raw, 0),
                        (&state.idx_k_ring, qs * ring_layer_bytes),
                    );
                    let max_n_kv = seq_pos + nt;
                    let max_n_pool = max_n_kv / kpool;
                    let max_tail = max_n_kv - max_n_pool * kpool;
                    let max_n_sel =
                        (n_top_pool.min(max_n_pool) * kpool + max_tail).div_ceil(32) * 32;
                    let use_b1 = n_tok == 1 && max_n_sel <= 256;
                    if use_b1 {
                        qsa_ple.encode_qsa_selvec_1tg(
                            enc,
                            &QsaSelBatchArgs {
                                seq_pos0: seq_pos,
                                kpool,
                                n_top_pool,
                                n_tok: nt,
                                score_stride: batch.n_pools_max as u32,
                                sel_stride: 2080,
                                _pad0: 0,
                                _pad1: 0,
                            },
                            (&batch.idx_scores, 0),
                            (&batch.sel_idxs, 0),
                        );
                        if with_bar {
                            enc.memory_barrier_with_resources(&[&batch.sel_idxs]);
                        }
                        qsa_ple.encode_qsa_gqa(
                            enc,
                            &evon_metal::QsaAttnArgs {
                                max_ctx: max_ctx as u32,
                                n_head: 16,
                                n_head_kv: 2,
                                head_dim: 256,
                                n_sel_padded: max_n_sel,
                                n_splits: if max_n_sel > 128 { 4 } else { 1 },
                                kv_mode: QsaKvMode::HadamardQ4_0 as u32,
                                kq_scale: 1.0 / 16.0,
                            },
                            (&batch.q, 0),
                            (&batch.gate, 0),
                            (&state.kv_k, qs * kv_layer_bytes),
                            (&state.kv_v, qs * kv_layer_bytes),
                            (&batch.sel_idxs, 0),
                            (&batch.part_o, 0),
                            (&batch.part_ml, 0),
                            (&batch.attn_gated, 0),
                        );
                    } else {
                        qsa_ple.encode_qsa_gqa_grouped_v2(
                            enc,
                            &QsaAttnBatchArgs {
                                max_ctx: max_ctx as u32,
                                n_head: 16,
                                n_head_kv: 2,
                                head_dim: 256,
                                seq_pos0: seq_pos,
                                kpool,
                                n_top_pool,
                                n_tok: nt,
                                n_splits: qsa_grouped_n_splits(n_tok, max_n_sel),
                                kv_mode: QsaKvMode::HadamardQ4_0 as u32,
                                kq_scale: 1.0 / 16.0,
                                q_stride: 4096,
                                sel_stride: 2080,
                                part_o_stride: 65_536,
                                part_ml_stride: 512,
                                _pad0: 0,
                            },
                            (&batch.q, 0),
                            (&batch.gate, 0),
                            (&state.kv_k, qs * kv_layer_bytes),
                            (&state.kv_v, qs * kv_layer_bytes),
                            (&batch.sel_idxs, 0),
                            (&batch.part_o, 0),
                            (&batch.part_ml, 0),
                            (&batch.attn_gated, 0),
                        );
                    }
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.attn_gated]);
                    }
                }
            };
            push_cat(
                "qsa_core (10x)",
                bench_cb(&ctx, 10, |e| f_qsa_core(e, false)),
                bench_cb(&ctx, 10, |e| f_qsa_core(e, true)),
            );

            // 10. ple (1x)
            if let Some(p) = &ple_offsets {
                let desc = &layer_descs[p.layer_idx];
                let f_ple = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                    bt.encode_mm_bf16_scalar(
                        enc,
                        nt,
                        2048,
                        8192,
                        (&weights, p.key_off),
                        (&batch.ple_emb, 0),
                        (&batch.q_full, 0),
                    );
                    bt.encode_mm_bf16_scalar(
                        enc,
                        nt,
                        2048,
                        2048,
                        (&weights, p.value_off),
                        (&batch.ple_emb, 0),
                        (&batch.mixed, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.q_full, &batch.mixed]);
                    qsa_ple.encode_ple_gate_conv_batch(
                        enc,
                        &evon_metal::PleGateConvBatchArgs {
                            n_tok: nt,
                            batch_offset: 0,
                            n_snaps: 0,
                            n_embd: 2048,
                            hc_mult: 4,
                            conv_kernel: 4,
                            ngram_size: 3,
                            fuse_hc_norm: 1,
                            rms_eps,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                        (&batch.q_full, 0),
                        (&batch.mixed, 0),
                        (&weights, p.norm_key_off),
                        (&weights, p.norm_query_off),
                        (&weights, p.norm_conv_off),
                        (&weights, p.conv1d_off),
                        (&weights, desc.hc_attn_norm_off),
                        (&state.ple_conv_state, 0),
                        (&batch.res_hc, 0),
                        (&batch.xn, 0),
                        (&batch.ple_conv_snap, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.res_hc, &batch.xn]);
                    }
                };
                push_cat(
                    "ple (1x)",
                    bench_cb(&ctx, 10, |e| f_ple(e, false)),
                    bench_cb(&ctx, 10, |e| f_ple(e, true)),
                );
            }

            // 11. router+shexp_gu (40x)
            let rs_args = EvbRouterShexpArgs {
                n_tok: nt,
                n_embd: 2048,
                n_expert,
                n_ff_shexp: 512,
            };
            let f_rs = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                for desc in &layer_descs {
                    bt.encode_ffn_router_shexp_batch(
                        enc,
                        false,
                        &rs_args,
                        (&weights, desc.ffn_gate_inp_off),
                        (&weights, desc.ffn_gate_inp_shexp_off),
                        (&weights, desc.ffn_gate_shexp_off),
                        (&weights, desc.ffn_up_shexp_off),
                        (&batch.mixed, 0),
                        (&batch.router_logits, 0),
                        (&batch.shexp_gate, 0),
                        (&batch.shexp_mid, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[
                            &batch.router_logits,
                            &batch.shexp_gate,
                            &batch.shexp_mid,
                        ]);
                    }
                }
            };
            push_cat(
                "router+shexp_gu (40x)",
                bench_cb(&ctx, 10, |e| f_rs(e, false)),
                bench_cb(&ctx, 10, |e| f_rs(e, true)),
            );

            // 12. route+shexp_dn+moe_gu (40x)
            let f_moe_gu = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                for desc in &layer_descs {
                    if nt <= 8 {
                        bt.encode_ffn_shexp_down_batch(
                            enc,
                            false,
                            &rs_args,
                            (&weights, desc.ffn_down_shexp_off),
                            (&batch.shexp_mid, 0),
                            (&batch.shexp_gate, 0),
                            (&batch.blk_out, 0),
                        );
                        let (gu_nr, gu_ng, gu_tpg) = match (nt, desc.moe_gate_dtype) {
                            (1, _) => (8u32, 64u64, 128u64),
                            (3, 19 | 29) => (8, 32, 128),
                            (3, _) => (4, 32, 128),
                            _ => (8, 32, 256),
                        };
                        moe.encode_gate_up_silu_routed_nr_batch(
                            enc,
                            gu_nr,
                            false,
                            &MoeGateUpRoutedArgs {
                                k: 2048,
                                n_ff: desc.n_ff_exp,
                                top_k: top_k_exp,
                                dtype: desc.moe_gate_dtype,
                                n_expert,
                                _pad0: 0,
                                expert_bytes: desc.moe_gate_exp_bytes,
                            },
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.router_logits, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            gu_ng,
                            gu_tpg,
                        );
                        if with_bar {
                            enc.memory_barrier_with_resources(&[
                                &batch.moe_mid,
                                &batch.exp_ids,
                                &batch.exp_w,
                                &batch.blk_out,
                            ]);
                        }
                    } else {
                        bt.encode_moe_route_top8_batch(
                            enc,
                            &EvbRouteTop8Args {
                                n_tok: nt,
                                n_expert,
                                top_k: top_k_exp,
                                _pad: 0,
                            },
                            (&batch.router_logits, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                        );
                        bt.encode_ffn_shexp_down_batch(
                            enc,
                            false,
                            &rs_args,
                            (&weights, desc.ffn_down_shexp_off),
                            (&batch.shexp_mid, 0),
                            (&batch.shexp_gate, 0),
                            (&batch.blk_out, 0),
                        );
                        if with_bar {
                            enc.memory_barrier_with_resources(&[&batch.exp_ids]);
                        }
                        let gu_nr = if desc.moe_gate_dtype == 29 { 8 } else { 4 };
                        moe.encode_gate_up_silu_nr_batch(
                            enc,
                            gu_nr,
                            false,
                            &MoeGateUpArgs {
                                k: 2048,
                                n_ff: desc.n_ff_exp,
                                top_k: top_k_exp,
                                dtype: desc.moe_gate_dtype,
                                expert_bytes: desc.moe_gate_exp_bytes,
                            },
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            128,
                            128,
                        );
                        if with_bar {
                            enc.memory_barrier_with_resources(&[
                                &batch.moe_mid,
                                &batch.exp_w,
                                &batch.blk_out,
                            ]);
                        }
                    }
                }
            };
            push_cat(
                "shexp_dn+moe_gu (40x)",
                bench_cb(&ctx, 10, |e| f_moe_gu(e, false)),
                bench_cb(&ctx, 10, |e| f_moe_gu(e, true)),
            );

            // 13. moe_dn (40x)
            let dn_ng = if nt == 1 { 64u64 } else { 32u64 };
            let f_moe_dn = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                for desc in &layer_descs {
                    moe.encode_down_merge_batch(
                        enc,
                        &MoeDownMergeArgs {
                            k: desc.n_ff_exp,
                            n: 2048,
                            top_k: top_k_exp,
                            dtype: desc.moe_down_dtype,
                            has_shexp: 1,
                            _pad: 0,
                            expert_bytes: desc.moe_down_exp_bytes,
                        },
                        (&weights, desc.ffn_down_exps_off),
                        (&batch.moe_mid, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                        nt,
                        dn_ng,
                        128,
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.blk_out]);
                    }
                }
            };
            push_cat(
                "moe_dn (40x IQ2_XS)",
                bench_cb(&ctx, 10, |e| f_moe_dn(e, false)),
                bench_cb(&ctx, 10, |e| f_moe_dn(e, true)),
            );

            // 14. head (1x)
            if logits_mode != BatchLogitsMode::None {
                let h_nt = if logits_mode == BatchLogitsMode::LastOnly {
                    1u32
                } else {
                    nt
                };
                let f_head = |enc: &metal::ComputeCommandEncoderRef, with_bar: bool| {
                    bt.encode_hc_down_batch(
                        enc,
                        false,
                        &EvbHcDownArgs {
                            n_tok: h_nt,
                            hc_dim: 8192,
                            n_lo: 256,
                            hc_mult: 4,
                            has_inject: 0,
                            inv_hc: 0.25,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&weights, head.output_hc_down_off),
                        (&batch.xn, 0),
                        (&batch.lo, 0),
                        (&batch.inj, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.lo]);
                    }
                    bt.encode_hc_up_mix_batch(
                        enc,
                        true,
                        &EvbHcUpArgs {
                            n_tok: h_nt,
                            n_embd: 2048,
                            hc_mult: 4,
                            hc_lr: 256,
                            inv_hc: 0.25,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                        (&weights, head.output_hc_up_off),
                        (&batch.lo, 0),
                        (&batch.xn, 0),
                        (&batch.mixed, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.mixed]);
                    }
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        h_nt,
                        2048,
                        meta.n_vocab as u32,
                        (&weights, head.output_weight_off),
                        (&batch.mixed, 0),
                        (&batch.logits_batch, 0),
                    );
                    if with_bar {
                        enc.memory_barrier_with_resources(&[&batch.logits_batch]);
                    }
                    bt.encode_argmax_fast_batch(
                        enc,
                        h_nt,
                        meta.n_vocab as u32,
                        (&batch.logits_batch, 0),
                        (&batch.argmax_part, 0),
                        (&batch.argmax_out, 0),
                    );
                };
                push_cat(
                    "head (hc+lm+argmax)",
                    bench_cb(&ctx, 10, |e| f_head(e, false)),
                    bench_cb(&ctx, 10, |e| f_head(e, true)),
                );
            }

            let sum_nb: f64 = cats.iter().map(|c| c.1).sum();
            let sum_br: f64 = cats.iter().map(|c| c.2).sum();
            let mut obj = serde_json::Map::new();
            println!(
                "\n[{tag}] full={full_ms:.3} ms | sum_nobar={sum_nb:.3} | sum_bar={sum_br:.3} | total_bar_delta={:+.3} | residual={:+.3}",
                sum_br - sum_nb,
                full_ms - sum_br
            );
            cats.sort_by(|a, b| (b.2 - b.1).total_cmp(&(a.2 - a.1)));
            for (name, nb, br) in &cats {
                let d = br - nb;
                println!("  {name:22} nobar={nb:6.3}  bar={br:6.3}  delta={d:+6.3} ms");
                obj.insert(
                    (*name).into(),
                    json!({"nobar_ms": nb, "bar_ms": br, "delta_ms": d}),
                );
            }
            obj.insert("full_ms".into(), json!(full_ms));
            obj.insert("sum_nobar_ms".into(), json!(sum_nb));
            obj.insert("sum_bar_ms".into(), json!(sum_br));
            obj.insert("residual_ms".into(), json!(full_ms - sum_br));
            audit.insert(tag, serde_json::Value::Object(obj));
        }
        if let Ok(p) = std::env::var("EVON_GAP_AUDIT_OUT") {
            let pp = PathBuf::from(p);
            if let Some(par) = pp.parent() {
                std::fs::create_dir_all(par).ok();
            }
            std::fs::write(&pp, serde_json::to_string_pretty(&audit).unwrap()).ok();
            println!("Wrote {}", pp.display());
        }
        return;
    }
    if std::env::var("EVON_AB_4M").as_deref() == Ok("1") {
        use std::mem;
        let mut ab = serde_json::Map::new();
        println!("\n=== Stage 2C-4M Per-Layer-Barrier A/B Sweeps ===");

        // A/B 1: hc_down (80x) WITH per-layer barrier
        println!("\n--- A/B 1: hc_down (80x) WITH per-layer barrier ---");
        let mut ab1 = serde_json::Map::new();
        let hc_down_args = |nt: u32| EvbHcDownArgs {
            n_tok: nt,
            hc_dim: 8192,
            n_lo: 256,
            hc_mult: 4,
            has_inject: 1,
            inv_hc: 0.25,
            _pad0: 0,
            _pad1: 0,
        };
        let run_hcd = |name: &str,
                       pso: &metal::ComputePipelineState,
                       nt: u32,
                       gx: u64,
                       gy: u64,
                       tpg: u64|
         -> f64 {
            let a = hc_down_args(nt);
            let ms = bench_cb(&ctx, 10, |enc| {
                for desc in &layer_descs {
                    for off in [desc.hc_attn_down_off, desc.hc_ffn_down_off] {
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbHcDownArgs>() as u64,
                            (&a as *const EvbHcDownArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&weights), off);
                        enc.set_buffer(2, Some(&batch.xn), 0);
                        enc.set_buffer(3, Some(&batch.lo), 0);
                        enc.set_buffer(4, Some(&batch.inj), 0);
                        enc.dispatch_thread_groups(
                            MTLSize::new(gx, gy, 1),
                            MTLSize::new(tpg, 1, 1),
                        );
                        enc.memory_barrier_with_resources(&[&batch.lo, &batch.inj]);
                    }
                }
            });
            print!("{name}={ms:.3} ");
            ms
        };
        {
            let mut r = serde_json::Map::new();
            print!("  B=32: ");
            r.insert(
                "mma_hw_b32".into(),
                json!(run_hcd(
                    "mma_hw_b32(33TG)",
                    &bt.hc_down_q8_0_mma_hw_b32,
                    32,
                    33,
                    1,
                    128
                )),
            );
            r.insert(
                "mma_b32".into(),
                json!(run_hcd(
                    "mma_b32(33TG)",
                    &bt.hc_down_q8_0_b32,
                    32,
                    33,
                    1,
                    128
                )),
            );
            r.insert(
                "mma16_2d".into(),
                json!(run_hcd(
                    "mma16_2d(66TG)",
                    &bt.hc_down_q8_0_mma16_2d_b32,
                    32,
                    33,
                    2,
                    128
                )),
            );
            r.insert(
                "mma_2d".into(),
                json!(run_hcd(
                    "mma_2d(132TG)",
                    &bt.hc_down_q8_0_mma_2d_b32,
                    32,
                    33,
                    4,
                    128
                )),
            );
            r.insert(
                "mma1sg_2d".into(),
                json!(run_hcd(
                    "mma1sg_2d(132TG)",
                    &bt.hc_down_q8_0_mma1sg_2d_b32,
                    32,
                    33,
                    4,
                    32
                )),
            );
            r.insert(
                "tile4_2d".into(),
                json!(run_hcd(
                    "tile4_2d(520TG)",
                    &bt.hc_down_q8_0_tile4_2d_b32,
                    32,
                    65,
                    8,
                    256
                )),
            );
            println!();
            ab1.insert("b32".into(), json!(r));
        }
        for nt in [4u32, 8u32] {
            let mut r = serde_json::Map::new();
            print!("  B={nt:2}: ");
            r.insert(
                "mma_b8".into(),
                json!(run_hcd("mma_b8(33TG)", &bt.hc_down_q8_0_b8, nt, 33, 1, 128)),
            );
            r.insert(
                "mma_hw_b8".into(),
                json!(run_hcd(
                    "mma_hw_b8(33TG)",
                    &bt.hc_down_q8_0_mma_hw_b8,
                    nt,
                    33,
                    1,
                    128
                )),
            );
            r.insert(
                "tile4_2d".into(),
                json!(run_hcd(
                    "tile4_2d(65xgy)",
                    &bt.hc_down_q8_0_tile4_2d_b32,
                    nt,
                    65,
                    u64::from(nt.div_ceil(4)),
                    256
                )),
            );
            if nt == 4 {
                r.insert(
                    "tile_b4".into(),
                    json!(run_hcd(
                        "tile_b4(65TG)",
                        &bt.hc_down_q8_0_tile_b4,
                        nt,
                        65,
                        1,
                        256
                    )),
                );
            }
            println!();
            ab1.insert(format!("b{nt}"), json!(r));
        }
        ab.insert("ab1_hc_down".into(), json!(ab1));

        // A/B 2: mm_q4_k & mm_q5_k B=4, B=8 WITH per-layer barrier
        println!("\n--- A/B 2: mm_q4_k / mm_q5_k (B=4, B=8) WITH per-layer barrier ---");
        let mut ab2 = serde_json::Map::new();
        let run_mm = |name: &str,
                      pso: &metal::ComputePipelineState,
                      nt: u32,
                      k: u32,
                      n: u32,
                      gx: u64,
                      is_gdn: bool,
                      is_qkvz: bool|
         -> f64 {
            let a = EvbMmArgs {
                n_tok: nt,
                k,
                n,
                _pad: 0,
            };
            let ms = bench_cb(&ctx, 10, |enc| {
                if is_gdn {
                    for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                        let (w_off, x_buf, y_buf) = if is_qkvz {
                            (desc.attn_qkv_gate_off, &batch.mixed, &batch.qkvz)
                        } else {
                            (desc.ssm_out_off, &batch.gdn_out, &batch.blk_out)
                        };
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbMmArgs>() as u64,
                            (&a as *const EvbMmArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&weights), w_off);
                        enc.set_buffer(2, Some(x_buf), 0);
                        enc.set_buffer(3, Some(y_buf), 0);
                        enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(128, 1, 1));
                        enc.memory_barrier_with_resources(&[y_buf]);
                    }
                } else {
                    for q in &qsa_layers {
                        let (w_off, x_buf, y_buf) = if is_qkvz {
                            (q.attn_q_off, &batch.mixed, &batch.q_full)
                        } else {
                            (q.attn_out_off, &batch.attn_gated, &batch.blk_out)
                        };
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbMmArgs>() as u64,
                            (&a as *const EvbMmArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&weights), w_off);
                        enc.set_buffer(2, Some(x_buf), 0);
                        enc.set_buffer(3, Some(y_buf), 0);
                        enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(128, 1, 1));
                        enc.memory_barrier_with_resources(&[y_buf]);
                    }
                }
            });
            print!("{name}={ms:.3} ");
            ms
        };
        for nt in [4u32, 8u32] {
            let mut r = serde_json::Map::new();
            print!("  gdn_out  B={nt}: ");
            r.insert(
                "gdn_out_hw".into(),
                json!(run_mm(
                    "hw(32TG)",
                    &bt.mm_q4_k_mma_hw_b8,
                    nt,
                    4096,
                    2048,
                    32,
                    true,
                    false
                )),
            );
            r.insert(
                "gdn_out_mma".into(),
                json!(run_mm(
                    "mma(32TG)",
                    &bt.mm_q4_k_mma_b8,
                    nt,
                    4096,
                    2048,
                    32,
                    true,
                    false
                )),
            );
            r.insert(
                "gdn_out_m32".into(),
                json!(run_mm(
                    "m32(64TG)",
                    &bt.mm_q4_k_mma32_b8,
                    nt,
                    4096,
                    2048,
                    64,
                    true,
                    false
                )),
            );
            println!();
            print!("  gdn_qkvz B={nt}: ");
            r.insert(
                "gdn_qkvz_hw".into(),
                json!(run_mm(
                    "hw(192TG)",
                    &bt.mm_q4_k_mma_hw_b8,
                    nt,
                    2048,
                    12_288,
                    192,
                    true,
                    true
                )),
            );
            r.insert(
                "gdn_qkvz_mma".into(),
                json!(run_mm(
                    "mma(192TG)",
                    &bt.mm_q4_k_mma_b8,
                    nt,
                    2048,
                    12_288,
                    192,
                    true,
                    true
                )),
            );
            r.insert(
                "gdn_qkvz_m32".into(),
                json!(run_mm(
                    "m32(384TG)",
                    &bt.mm_q4_k_mma32_b8,
                    nt,
                    2048,
                    12_288,
                    384,
                    true,
                    true
                )),
            );
            println!();
            print!("  qsa_out  B={nt}: ");
            r.insert(
                "qsa_out_mma".into(),
                json!(run_mm(
                    "mma(32TG)",
                    &bt.mm_q5_k_mma_b8,
                    nt,
                    4096,
                    2048,
                    32,
                    false,
                    false
                )),
            );
            r.insert(
                "qsa_out_hw".into(),
                json!(run_mm(
                    "hw(32TG)",
                    &bt.mm_q5_k_mma_hw_b8,
                    nt,
                    4096,
                    2048,
                    32,
                    false,
                    false
                )),
            );
            r.insert(
                "qsa_out_m32".into(),
                json!(run_mm(
                    "m32(64TG)",
                    &bt.mm_q5_k_mma32_b8,
                    nt,
                    4096,
                    2048,
                    64,
                    false,
                    false
                )),
            );
            println!();
            print!("  qsa_q    B={nt}: ");
            r.insert(
                "qsa_q_mma".into(),
                json!(run_mm(
                    "mma(128TG)",
                    &bt.mm_q5_k_mma_b8,
                    nt,
                    2048,
                    8192,
                    128,
                    false,
                    true
                )),
            );
            r.insert(
                "qsa_q_hw".into(),
                json!(run_mm(
                    "hw(128TG)",
                    &bt.mm_q5_k_mma_hw_b8,
                    nt,
                    2048,
                    8192,
                    128,
                    false,
                    true
                )),
            );
            r.insert(
                "qsa_q_m32".into(),
                json!(run_mm(
                    "m32(256TG)",
                    &bt.mm_q5_k_mma32_b8,
                    nt,
                    2048,
                    8192,
                    256,
                    false,
                    true
                )),
            );
            println!();
            ab2.insert(format!("b{nt}"), json!(r));
        }
        ab.insert("ab2_mm_b8".into(), json!(ab2));

        // A/B 3: B=32 (real routing) FFN barrier/overlap/grid + B=8 routed_nr8 grid
        println!("\n--- A/B 3: FFN B=32 & B=8 (REAL routing) WITH per-layer barrier ---");
        let mut ab3 = serde_json::Map::new();
        if let (Some(ids), Some(lg)) = (&real_exp_ids_b32, &real_logits_b32) {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ids.as_ptr(),
                    batch.exp_ids.contents().cast::<u32>(),
                    ids.len(),
                );
                std::ptr::copy_nonoverlapping(
                    lg.as_ptr(),
                    batch.router_logits.contents().cast::<f32>(),
                    lg.len(),
                );
            }
        }
        {
            let rs_args = EvbRouterShexpArgs {
                n_tok: 32,
                n_embd: 2048,
                n_expert,
                n_ff_shexp: 512,
            };
            let mut r = serde_json::Map::new();
            print!("  B=32 real: ");
            let base_ms = bench_cb(&ctx, 10, |enc| {
                for desc in &layer_descs {
                    bt.encode_moe_route_top8_batch(
                        enc,
                        &EvbRouteTop8Args {
                            n_tok: 32,
                            n_expert,
                            top_k: top_k_exp,
                            _pad: 0,
                        },
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                    );
                    bt.encode_ffn_shexp_down_batch(
                        enc,
                        false,
                        &rs_args,
                        (&weights, desc.ffn_down_shexp_off),
                        (&batch.shexp_mid, 0),
                        (&batch.shexp_gate, 0),
                        (&batch.blk_out, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.exp_ids]);
                    let gu_nr = if desc.moe_gate_dtype == 29 { 8 } else { 4 };
                    moe.encode_gate_up_silu_nr_batch(
                        enc,
                        gu_nr,
                        false,
                        &MoeGateUpArgs {
                            k: 2048,
                            n_ff: desc.n_ff_exp,
                            top_k: top_k_exp,
                            dtype: desc.moe_gate_dtype,
                            expert_bytes: desc.moe_gate_exp_bytes,
                        },
                        (&weights, desc.ffn_gate_exps_off),
                        (&weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.exp_ids, 0),
                        (&batch.moe_mid, 0),
                        32,
                        128,
                        128,
                    );
                    enc.memory_barrier_with_resources(&[
                        &batch.moe_mid,
                        &batch.exp_w,
                        &batch.blk_out,
                    ]);
                }
            });
            print!("base(128)={base_ms:.3} ");
            r.insert("base_128".into(), json!(base_ms));

            let ovl_ms = bench_cb(&ctx, 10, |enc| {
                for desc in &layer_descs {
                    bt.encode_moe_route_top8_batch(
                        enc,
                        &EvbRouteTop8Args {
                            n_tok: 32,
                            n_expert,
                            top_k: top_k_exp,
                            _pad: 0,
                        },
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.exp_ids]);
                    bt.encode_ffn_shexp_down_batch(
                        enc,
                        false,
                        &rs_args,
                        (&weights, desc.ffn_down_shexp_off),
                        (&batch.shexp_mid, 0),
                        (&batch.shexp_gate, 0),
                        (&batch.blk_out, 0),
                    );
                    let gu_nr = if desc.moe_gate_dtype == 29 { 8 } else { 4 };
                    moe.encode_gate_up_silu_nr_batch(
                        enc,
                        gu_nr,
                        false,
                        &MoeGateUpArgs {
                            k: 2048,
                            n_ff: desc.n_ff_exp,
                            top_k: top_k_exp,
                            dtype: desc.moe_gate_dtype,
                            expert_bytes: desc.moe_gate_exp_bytes,
                        },
                        (&weights, desc.ffn_gate_exps_off),
                        (&weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.exp_ids, 0),
                        (&batch.moe_mid, 0),
                        32,
                        128,
                        128,
                    );
                    enc.memory_barrier_with_resources(&[
                        &batch.moe_mid,
                        &batch.exp_w,
                        &batch.blk_out,
                    ]);
                }
            });
            print!("ovl(128)={ovl_ms:.3} ");
            r.insert("ovl_128".into(), json!(ovl_ms));

            for ng in [32u64, 64u64] {
                let d_ms = bench_cb(&ctx, 10, |enc| {
                    for desc in &layer_descs {
                        bt.encode_moe_route_top8_batch(
                            enc,
                            &EvbRouteTop8Args {
                                n_tok: 32,
                                n_expert,
                                top_k: top_k_exp,
                                _pad: 0,
                            },
                            (&batch.router_logits, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                        );
                        enc.memory_barrier_with_resources(&[&batch.exp_ids]);
                        bt.encode_ffn_shexp_down_batch(
                            enc,
                            false,
                            &rs_args,
                            (&weights, desc.ffn_down_shexp_off),
                            (&batch.shexp_mid, 0),
                            (&batch.shexp_gate, 0),
                            (&batch.blk_out, 0),
                        );
                        let gu_nr = if desc.moe_gate_dtype == 29 { 8 } else { 4 };
                        moe.encode_gate_up_silu_nr_batch(
                            enc,
                            gu_nr,
                            false,
                            &MoeGateUpArgs {
                                k: 2048,
                                n_ff: desc.n_ff_exp,
                                top_k: top_k_exp,
                                dtype: desc.moe_gate_dtype,
                                expert_bytes: desc.moe_gate_exp_bytes,
                            },
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            32,
                            ng,
                            128,
                        );
                        enc.memory_barrier_with_resources(&[
                            &batch.moe_mid,
                            &batch.exp_w,
                            &batch.blk_out,
                        ]);
                    }
                });
                print!("ovl({ng})={d_ms:.3} ");
                r.insert(format!("ovl_{ng}"), json!(d_ms));
            }
            for ng in [16u64, 32u64, 64u64, 128u64] {
                let r_ms = bench_cb(&ctx, 10, |enc| {
                    for desc in &layer_descs {
                        bt.encode_ffn_shexp_down_batch(
                            enc,
                            false,
                            &rs_args,
                            (&weights, desc.ffn_down_shexp_off),
                            (&batch.shexp_mid, 0),
                            (&batch.shexp_gate, 0),
                            (&batch.blk_out, 0),
                        );
                        let gu_nr = if desc.moe_gate_dtype == 29 { 8 } else { 4 };
                        moe.encode_gate_up_silu_routed_nr_batch(
                            enc,
                            gu_nr,
                            false,
                            &MoeGateUpRoutedArgs {
                                k: 2048,
                                n_ff: desc.n_ff_exp,
                                top_k: top_k_exp,
                                dtype: desc.moe_gate_dtype,
                                n_expert,
                                _pad0: 0,
                                expert_bytes: desc.moe_gate_exp_bytes,
                            },
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.router_logits, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.moe_mid, 0),
                            32,
                            ng,
                            128,
                        );
                        enc.memory_barrier_with_resources(&[
                            &batch.moe_mid,
                            &batch.exp_ids,
                            &batch.exp_w,
                            &batch.blk_out,
                        ]);
                    }
                });
                print!("rt({ng})={r_ms:.3} ");
                r.insert(format!("routed_{ng}"), json!(r_ms));
            }
            println!();
            ab3.insert("b32_real".into(), json!(r));
        }
        if let (Some(ids), Some(lg)) = (&real_exp_ids_b8, &real_logits_b8) {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ids.as_ptr(),
                    batch.exp_ids.contents().cast::<u32>(),
                    ids.len(),
                );
                std::ptr::copy_nonoverlapping(
                    lg.as_ptr(),
                    batch.router_logits.contents().cast::<f32>(),
                    lg.len(),
                );
            }
        }
        {
            let mut r = serde_json::Map::new();
            print!("  B=8  real: ");
            for (ng, tpg) in [(16u64, 256u64), (32, 128), (32, 256), (64, 128)] {
                let ms = bench_cb(&ctx, 10, |enc| {
                    for desc in &layer_descs {
                        moe.encode_gate_up_silu_routed_nr_batch(
                            enc,
                            8,
                            false,
                            &MoeGateUpRoutedArgs {
                                k: 2048,
                                n_ff: desc.n_ff_exp,
                                top_k: top_k_exp,
                                dtype: desc.moe_gate_dtype,
                                n_expert,
                                _pad0: 0,
                                expert_bytes: desc.moe_gate_exp_bytes,
                            },
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.router_logits, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.moe_mid, 0),
                            8,
                            ng,
                            tpg,
                        );
                        enc.memory_barrier_with_resources(&[
                            &batch.moe_mid,
                            &batch.exp_ids,
                            &batch.exp_w,
                        ]);
                    }
                });
                print!("{ng}x{tpg}={ms:.3} ");
                r.insert(format!("{ng}x{tpg}"), json!(ms));
            }
            println!();
            ab3.insert("b8_real".into(), json!(r));
        }
        ab.insert("ab3_ffn".into(), json!(ab3));

        // A/B 4: Bit-exact PLE BF16 (w_key + w_val) BT=8/16/32
        println!("\n--- A/B 4: Bit-exact PLE BF16 (w_key+w_val) ---");
        let mut ab4 = serde_json::Map::new();
        if let Some(p) = &ple_offsets {
            for nt in [16u32, 32u32] {
                let mut r = serde_json::Map::new();
                print!("  B={nt:2}: ");
                for (nm, pso, bt_sz) in [
                    ("bt8", &bt.mm_bf16_f32, 8u32),
                    ("bt16", &bt.mm_bf16_f32_b16, 16u32),
                    ("bt32", &bt.mm_bf16_f32_b32, 32u32),
                ] {
                    let ms = bench_cb(&ctx, 10, |enc| {
                        let ak = EvbMmArgs {
                            n_tok: nt,
                            k: 2048,
                            n: 8192,
                            _pad: 0,
                        };
                        let av = EvbMmArgs {
                            n_tok: nt,
                            k: 2048,
                            n: 2048,
                            _pad: 0,
                        };
                        let gy = u64::from(nt.div_ceil(bt_sz));
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbMmArgs>() as u64,
                            (&ak as *const EvbMmArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&weights), p.key_off);
                        enc.set_buffer(2, Some(&batch.ple_emb), 0);
                        enc.set_buffer(3, Some(&batch.q_full), 0);
                        enc.dispatch_thread_groups(
                            MTLSize::new(8192u64.div_ceil(4), gy, 1),
                            MTLSize::new(128, 1, 1),
                        );
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbMmArgs>() as u64,
                            (&av as *const EvbMmArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&weights), p.value_off);
                        enc.set_buffer(2, Some(&batch.ple_emb), 0);
                        enc.set_buffer(3, Some(&batch.mixed), 0);
                        enc.dispatch_thread_groups(
                            MTLSize::new(2048u64.div_ceil(4), gy, 1),
                            MTLSize::new(128, 1, 1),
                        );
                        enc.memory_barrier_with_resources(&[&batch.q_full, &batch.mixed]);
                    });
                    print!("{nm}={ms:.3} ");
                    r.insert(nm.into(), json!(ms));
                }
                println!();
                ab4.insert(format!("b{nt}"), json!(r));
            }
        }
        ab.insert("ab4_ple_bf16".into(), json!(ab4));

        // A/B 5: hc_up_mix (80x) WITH per-layer barrier (B=4, B=8, B=32)
        println!("\n--- A/B 5: hc_up_mix (80x) WITH per-layer barrier ---");
        let mut ab5 = serde_json::Map::new();
        for nt in [4u32, 8u32, 32u32] {
            let mut r = serde_json::Map::new();
            let ua = EvbHcUpArgs {
                n_tok: nt,
                n_embd: 2048,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            print!("  B={nt:2}: ");
            let cands: Vec<(&str, &metal::ComputePipelineState, u64)> = if nt <= 8 {
                vec![
                    ("scalar(512TG)", &bt.hc_up_mix_q4_k_batch, 512),
                    ("mma32_b8(64TG)", &bt.hc_up_mix_q4_k_mma32_b8, 64),
                ]
            } else {
                vec![
                    ("mma32_2x2(64TG)", &bt.hc_up_mix_q4_k_mma32_2x2_b32, 64),
                    ("mma_hw(64TG)", &bt.hc_up_mix_q4_k_mma_hw_b32, 64),
                    ("mma_b32(64TG)", &bt.hc_up_mix_q4_k_mma_b32, 64),
                ]
            };
            for (nm, pso, gx) in cands {
                let ms = bench_cb(&ctx, 10, |enc| {
                    for desc in &layer_descs {
                        for off in [desc.hc_attn_up_off, desc.hc_ffn_up_off] {
                            enc.set_compute_pipeline_state(pso);
                            enc.set_bytes(
                                0,
                                mem::size_of::<EvbHcUpArgs>() as u64,
                                (&ua as *const EvbHcUpArgs).cast(),
                            );
                            enc.set_buffer(1, Some(&weights), off);
                            enc.set_buffer(2, Some(&batch.lo), 0);
                            enc.set_buffer(3, Some(&batch.xn), 0);
                            enc.set_buffer(4, Some(&batch.mixed), 0);
                            enc.dispatch_thread_groups(
                                MTLSize::new(gx, 1, 1),
                                MTLSize::new(128, 1, 1),
                            );
                            enc.memory_barrier_with_resources(&[&batch.mixed]);
                        }
                    }
                });
                print!("{nm}={ms:.3} ");
                r.insert(nm.into(), json!(ms));
            }
            println!();
            ab5.insert(format!("b{nt}"), json!(r));
        }
        ab.insert("ab5_hc_up".into(), json!(ab5));

        if let Ok(p) = std::env::var("EVON_AB_4M_OUT") {
            let pp = PathBuf::from(p);
            if let Some(par) = pp.parent() {
                std::fs::create_dir_all(par).ok();
            }
            std::fs::write(&pp, serde_json::to_string_pretty(&ab).unwrap()).ok();
            println!("Wrote {}", pp.display());
        }
        return;
    }
    if std::env::var("EVON_AB_4N").as_deref() == Ok("1") {
        use std::mem;
        let mut ab = serde_json::Map::new();
        println!("\n=== Stage 2C-4N Per-Layer-Barrier A/B Sweeps (B=32) ===");

        // A/B 1: hc_down (80x) B=32
        println!("\n--- A/B 1: hc_down (80x) B=32 WITH per-layer barrier ---");
        let a_hcd = EvbHcDownArgs {
            n_tok: 32,
            hc_dim: 8192,
            n_lo: 256,
            hc_mult: 4,
            has_inject: 1,
            inv_hc: 0.25,
            _pad0: 0,
            _pad1: 0,
        };
        let mut ab1 = serde_json::Map::new();
        print!("  B=32: ");
        for (nm, pso, gx, gy, tpg) in [
            (
                "mma_hw_b32(33TG)",
                &bt.hc_down_q8_0_mma_hw_b32,
                33u64,
                1u64,
                128u64,
            ),
            (
                "mma_2sg_k64(66TG)",
                &bt.hc_down_q8_0_mma_2sg_k64_b32,
                33,
                2,
                64,
            ),
            ("tile4_2d(520TG)", &bt.hc_down_q8_0_tile4_2d_b32, 65, 8, 256),
        ] {
            let ms = bench_cb(&ctx, 10, |enc| {
                for desc in &layer_descs {
                    for off in [desc.hc_attn_down_off, desc.hc_ffn_down_off] {
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbHcDownArgs>() as u64,
                            (&a_hcd as *const EvbHcDownArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&weights), off);
                        enc.set_buffer(2, Some(&batch.xn), 0);
                        enc.set_buffer(3, Some(&batch.lo), 0);
                        enc.set_buffer(4, Some(&batch.inj), 0);
                        enc.dispatch_thread_groups(
                            MTLSize::new(gx, gy, 1),
                            MTLSize::new(tpg, 1, 1),
                        );
                        enc.memory_barrier_with_resources(&[&batch.lo, &batch.inj]);
                    }
                }
            });
            print!("{nm}={ms:.3} ");
            ab1.insert(nm.into(), json!(ms));
        }
        let sk4_ms = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                for off in [desc.hc_attn_down_off, desc.hc_ffn_down_off] {
                    enc.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_sk4_part);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbHcDownArgs>() as u64,
                        (&a_hcd as *const EvbHcDownArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&weights), off);
                    enc.set_buffer(2, Some(&batch.xn), 0);
                    enc.set_buffer(3, Some(&batch.hc_down_part), 0);
                    enc.dispatch_thread_groups(MTLSize::new(33, 4, 1), MTLSize::new(128, 1, 1));
                    enc.memory_barrier_with_resources(&[&batch.hc_down_part]);
                    enc.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_sk4_reduce);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbHcDownArgs>() as u64,
                        (&a_hcd as *const EvbHcDownArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&batch.hc_down_part), 0);
                    enc.set_buffer(2, Some(&batch.lo), 0);
                    enc.set_buffer(3, Some(&batch.inj), 0);
                    enc.dispatch_thread_groups(MTLSize::new(33, 1, 1), MTLSize::new(256, 1, 1));
                    enc.memory_barrier_with_resources(&[&batch.lo, &batch.inj]);
                }
            }
        });
        println!("mma_sk4_2p(132TG)={sk4_ms:.3}");
        ab1.insert("mma_sk4_2p".into(), json!(sk4_ms));
        ab.insert("ab1_hc_down".into(), json!(ab1));

        // A/B 2: router+shexp_gu (40x) B=32
        println!("\n--- A/B 2: router+shexp_gu (40x) B=32 WITH per-layer barrier ---");
        let rs_args = EvbRouterShexpArgs {
            n_tok: 32,
            n_embd: 2048,
            n_expert,
            n_ff_shexp: 512,
        };
        let mut ab2 = serde_json::Map::new();
        print!("  B=32: ");
        for (nm, pso, gx, gy, tpg) in [
            (
                "mma_b32(48TG)",
                &bt.ffn_router_shexp_mma_b32,
                48u64,
                1u64,
                128u64,
            ),
            ("mma8(96TG)", &bt.ffn_router_shexp_mma8_b32, 96, 1, 128),
            (
                "mma8_2d(192TG)",
                &bt.ffn_router_shexp_mma8_2d_b32,
                96,
                2,
                64,
            ),
        ] {
            let ms = bench_cb(&ctx, 10, |enc| {
                for desc in &layer_descs {
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbRouterShexpArgs>() as u64,
                        (&rs_args as *const EvbRouterShexpArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&weights), desc.ffn_gate_inp_off);
                    enc.set_buffer(2, Some(&weights), desc.ffn_gate_inp_shexp_off);
                    enc.set_buffer(3, Some(&weights), desc.ffn_gate_shexp_off);
                    enc.set_buffer(4, Some(&weights), desc.ffn_up_shexp_off);
                    enc.set_buffer(5, Some(&batch.mixed), 0);
                    enc.set_buffer(6, Some(&batch.router_logits), 0);
                    enc.set_buffer(7, Some(&batch.shexp_gate), 0);
                    enc.set_buffer(8, Some(&batch.shexp_mid), 0);
                    enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(tpg, 1, 1));
                    enc.memory_barrier_with_resources(&[
                        &batch.router_logits,
                        &batch.shexp_gate,
                        &batch.shexp_mid,
                    ]);
                }
            });
            print!("{nm}={ms:.3} ");
            ab2.insert(nm.into(), json!(ms));
        }
        println!();
        ab.insert("ab2_router_shexp".into(), json!(ab2));

        // A/B 3: gdn_out / gdn_qkvz / qsa_out / qsa_q (B=32) mma32_2x2 vs mma16
        println!("\n--- A/B 3: Q4_K / Q5_K B=32 mma32_2x2 vs mma16 WITH per-layer barrier ---");
        let mut ab3 = serde_json::Map::new();
        for (label, k, n, is_gdn, is_qkvz, p32, p16) in [
            (
                "gdn_out(30x)",
                4096u32,
                2048u32,
                true,
                false,
                &bt.mm_q4_k_mma32_2x2_b32,
                &bt.mm_q4_k_mma16_b32,
            ),
            (
                "gdn_qkvz(30x)",
                2048,
                12_288,
                true,
                true,
                &bt.mm_q4_k_mma32_2x2_b32,
                &bt.mm_q4_k_mma16_b32,
            ),
            (
                "qsa_out(10x)",
                4096,
                2048,
                false,
                false,
                &bt.mm_q5_k_mma32_2x2_b32,
                &bt.mm_q5_k_mma16_b32,
            ),
            (
                "qsa_q(10x)",
                2048,
                8192,
                false,
                true,
                &bt.mm_q5_k_mma32_2x2_b32,
                &bt.mm_q5_k_mma16_b32,
            ),
        ] {
            let a = EvbMmArgs {
                n_tok: 32,
                k,
                n,
                _pad: 0,
            };
            print!("  {label:14}: ");
            let mut r = serde_json::Map::new();
            for (nm, pso, gx) in [
                ("mma32_2x2", p32, u64::from(n.div_ceil(32))),
                ("mma16", p16, u64::from(n.div_ceil(16))),
            ] {
                let ms = bench_cb(&ctx, 10, |enc| {
                    if is_gdn {
                        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                            let (wo, xb, yb) = if is_qkvz {
                                (desc.attn_qkv_gate_off, &batch.mixed, &batch.qkvz)
                            } else {
                                (desc.ssm_out_off, &batch.gdn_out, &batch.blk_out)
                            };
                            enc.set_compute_pipeline_state(pso);
                            enc.set_bytes(
                                0,
                                mem::size_of::<EvbMmArgs>() as u64,
                                (&a as *const EvbMmArgs).cast(),
                            );
                            enc.set_buffer(1, Some(&weights), wo);
                            enc.set_buffer(2, Some(xb), 0);
                            enc.set_buffer(3, Some(yb), 0);
                            enc.dispatch_thread_groups(
                                MTLSize::new(gx, 1, 1),
                                MTLSize::new(128, 1, 1),
                            );
                            enc.memory_barrier_with_resources(&[yb]);
                        }
                    } else {
                        for q in &qsa_layers {
                            let (wo, xb, yb) = if is_qkvz {
                                (q.attn_q_off, &batch.mixed, &batch.q_full)
                            } else {
                                (q.attn_out_off, &batch.attn_gated, &batch.blk_out)
                            };
                            enc.set_compute_pipeline_state(pso);
                            enc.set_bytes(
                                0,
                                mem::size_of::<EvbMmArgs>() as u64,
                                (&a as *const EvbMmArgs).cast(),
                            );
                            enc.set_buffer(1, Some(&weights), wo);
                            enc.set_buffer(2, Some(xb), 0);
                            enc.set_buffer(3, Some(yb), 0);
                            enc.dispatch_thread_groups(
                                MTLSize::new(gx, 1, 1),
                                MTLSize::new(128, 1, 1),
                            );
                            enc.memory_barrier_with_resources(&[yb]);
                        }
                    }
                });
                print!("{nm}({gx}TG)={ms:.3} ");
                r.insert(nm.into(), json!(ms));
            }
            println!();
            ab3.insert(label.into(), json!(r));
        }
        ab.insert("ab3_mm_b32".into(), json!(ab3));

        // A/B 4: hc_up_mix (80x) B=32 mma32_2x2 vs mma16
        println!("\n--- A/B 4: hc_up_mix (80x) B=32 WITH per-layer barrier ---");
        let ua = EvbHcUpArgs {
            n_tok: 32,
            n_embd: 2048,
            hc_mult: 4,
            hc_lr: 256,
            inv_hc: 0.25,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let mut ab4 = serde_json::Map::new();
        print!("  B=32: ");
        for (nm, pso, gx) in [
            ("mma32_2x2(64TG)", &bt.hc_up_mix_q4_k_mma32_2x2_b32, 64u64),
            ("mma16(128TG)", &bt.hc_up_mix_q4_k_mma16_b32, 128u64),
        ] {
            let ms = bench_cb(&ctx, 10, |enc| {
                for desc in &layer_descs {
                    for off in [desc.hc_attn_up_off, desc.hc_ffn_up_off] {
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbHcUpArgs>() as u64,
                            (&ua as *const EvbHcUpArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&weights), off);
                        enc.set_buffer(2, Some(&batch.lo), 0);
                        enc.set_buffer(3, Some(&batch.xn), 0);
                        enc.set_buffer(4, Some(&batch.mixed), 0);
                        enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(128, 1, 1));
                        enc.memory_barrier_with_resources(&[&batch.mixed]);
                    }
                }
            });
            print!("{nm}={ms:.3} ");
            ab4.insert(nm.into(), json!(ms));
        }
        println!();
        ab.insert("ab4_hc_up".into(), json!(ab4));

        if let Ok(p) = std::env::var("EVON_AB_4N_OUT") {
            let pp = PathBuf::from(p);
            if let Some(par) = pp.parent() {
                std::fs::create_dir_all(par).ok();
            }
            std::fs::write(&pp, serde_json::to_string_pretty(&ab).unwrap()).ok();
            println!("Wrote {}", pp.display());
        }
        return;
    }
    if std::env::var("EVON_AB_4O").as_deref() == Ok("1") {
        use std::mem;
        println!("\n=== Stage 2C-4O Per-Layer-Barrier A/B Sweeps ===");
        let (mut c16, mut c19, mut c29, mut d16, mut d17) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        for d in &layer_descs {
            match d.moe_gate_dtype {
                16 => c16 += 1,
                19 => c19 += 1,
                29 => c29 += 1,
                _ => {}
            }
            match d.moe_down_dtype {
                16 => d16 += 1,
                17 => d17 += 1,
                _ => {}
            }
        }
        println!("Layer dtypes: gu(IQ2_XXS={c16}, IQ1_S={c19}, IQ1_M={c29}) dn(IQ2_XXS={d16}, IQ2_XS={d17})");

        // A/B 1: moe_gu (40x) across B = 1, 2, 3, 8, 32 (nr4/nr8 vs t64, gu_ng sweep)
        println!("\n--- A/B 1: moe_gu (40x) WITH per-layer barrier ---");
        for nt in [1u32, 2, 3, 8, 32] {
            println!("  [B={nt}]");
            for (tag, filter_dt) in [("ALL", 0u32), ("IQ1_S", 19), ("IQ1_M", 29), ("IQ2_XXS", 16)] {
                if tag != "ALL" && nt != 1 && nt != 8 && nt != 32 {
                    continue;
                }
                let mut line = format!("    {tag:7}: ");
                let run_nr = |nr_override: Option<u32>, gu_ng: u64| {
                    bench_cb(&ctx, 5, |enc| {
                        for desc in layer_descs
                            .iter()
                            .filter(|d| filter_dt == 0 || d.moe_gate_dtype == filter_dt)
                        {
                            if nt <= 8 {
                                let nr = nr_override.unwrap_or(match (nt, desc.moe_gate_dtype) {
                                    (1, _) => 8u32,
                                    (2, 19) => 8,
                                    (2, _) => 4,
                                    (3, 19 | 29) => 8,
                                    (3, _) => 4,
                                    _ => 8,
                                });
                                moe.encode_gate_up_silu_routed_nr_batch(
                                    enc,
                                    nr,
                                    false,
                                    &MoeGateUpRoutedArgs {
                                        k: 2048,
                                        n_ff: desc.n_ff_exp,
                                        top_k: top_k_exp,
                                        dtype: desc.moe_gate_dtype,
                                        n_expert,
                                        _pad0: 0,
                                        expert_bytes: desc.moe_gate_exp_bytes,
                                    },
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.router_logits, 0),
                                    (&batch.exp_ids, 0),
                                    (&batch.exp_w, 0),
                                    (&batch.moe_mid, 0),
                                    nt,
                                    gu_ng,
                                    128,
                                );
                            } else {
                                let nr = nr_override.unwrap_or(if desc.moe_gate_dtype == 29 {
                                    8
                                } else {
                                    4
                                });
                                moe.encode_gate_up_silu_nr_batch(
                                    enc,
                                    nr,
                                    false,
                                    &MoeGateUpArgs {
                                        k: 2048,
                                        n_ff: desc.n_ff_exp,
                                        top_k: top_k_exp,
                                        dtype: desc.moe_gate_dtype,
                                        expert_bytes: desc.moe_gate_exp_bytes,
                                    },
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.exp_ids, 0),
                                    (&batch.moe_mid, 0),
                                    nt,
                                    gu_ng,
                                    128,
                                );
                            }
                            enc.memory_barrier_with_resources(&[&batch.moe_mid]);
                        }
                    })
                };
                let run_t64 = |gu_ng: u64| {
                    bench_cb(&ctx, 5, |enc| {
                        for desc in layer_descs
                            .iter()
                            .filter(|d| filter_dt == 0 || d.moe_gate_dtype == filter_dt)
                        {
                            if nt <= 8 {
                                moe.encode_gate_up_silu_routed_t64_batch(
                                    enc,
                                    &MoeGateUpRoutedArgs {
                                        k: 2048,
                                        n_ff: desc.n_ff_exp,
                                        top_k: top_k_exp,
                                        dtype: desc.moe_gate_dtype,
                                        n_expert,
                                        _pad0: 0,
                                        expert_bytes: desc.moe_gate_exp_bytes,
                                    },
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.router_logits, 0),
                                    (&batch.exp_ids, 0),
                                    (&batch.exp_w, 0),
                                    (&batch.moe_mid, 0),
                                    nt,
                                    gu_ng,
                                );
                            } else {
                                moe.encode_gate_up_silu_t64_batch(
                                    enc,
                                    &MoeGateUpArgs {
                                        k: 2048,
                                        n_ff: desc.n_ff_exp,
                                        top_k: top_k_exp,
                                        dtype: desc.moe_gate_dtype,
                                        expert_bytes: desc.moe_gate_exp_bytes,
                                    },
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.exp_ids, 0),
                                    (&batch.moe_mid, 0),
                                    nt,
                                    gu_ng,
                                );
                            }
                            enc.memory_barrier_with_resources(&[&batch.moe_mid]);
                        }
                    })
                };
                line.push_str(&format!("cur64={:.3} ", run_nr(None, 64)));
                for ng in [8u64, 16, 32] {
                    line.push_str(&format!("nr4_{ng}={:.3} ", run_nr(Some(4), ng)));
                }
                for ng in [8u64, 16, 32, 64] {
                    line.push_str(&format!("nr8_{ng}={:.3} ", run_nr(Some(8), ng)));
                }
                for ng in [4u64, 8, 16, 32, 64] {
                    line.push_str(&format!("t64_{ng}={:.3} ", run_t64(ng)));
                }
                println!("{line}");
            }
        }

        // A/B 2: moe_dn (40x) across B = 1, 8, 32 (r16 vs r32)
        println!("\n--- A/B 2: moe_dn (40x) WITH per-layer barrier ---");
        for nt in [1u32, 8, 32] {
            let mut line = format!("  B={nt:2}: ");
            for ng in [8u64, 16, 32, 64] {
                let m16 = bench_cb(&ctx, 5, |enc| {
                    for desc in &layer_descs {
                        moe.encode_down_merge_batch(
                            enc,
                            &MoeDownMergeArgs {
                                k: desc.n_ff_exp,
                                n: 2048,
                                top_k: top_k_exp,
                                dtype: desc.moe_down_dtype,
                                has_shexp: 1,
                                _pad: 0,
                                expert_bytes: desc.moe_down_exp_bytes,
                            },
                            (&weights, desc.ffn_down_exps_off),
                            (&batch.moe_mid, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.blk_out, 0),
                            (&batch.blk_out, 0),
                            nt,
                            ng,
                            128,
                        );
                        enc.memory_barrier_with_resources(&[&batch.blk_out]);
                    }
                });
                let m32 = bench_cb(&ctx, 5, |enc| {
                    for desc in &layer_descs {
                        moe.encode_down_merge_r32_batch(
                            enc,
                            &MoeDownMergeArgs {
                                k: desc.n_ff_exp,
                                n: 2048,
                                top_k: top_k_exp,
                                dtype: desc.moe_down_dtype,
                                has_shexp: 1,
                                _pad: 0,
                                expert_bytes: desc.moe_down_exp_bytes,
                            },
                            (&weights, desc.ffn_down_exps_off),
                            (&batch.moe_mid, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.blk_out, 0),
                            (&batch.blk_out, 0),
                            nt,
                            ng,
                        );
                        enc.memory_barrier_with_resources(&[&batch.blk_out]);
                    }
                });
                line.push_str(&format!("r16_{ng}={m16:.3}/r32_{ng}={m32:.3} "));
            }
            println!("{line}");
        }

        // A/B 3: hc_down (80x Q8_0) B=16, B=32
        println!("\n--- A/B 3: hc_down (80x) WITH per-layer barrier ---");
        for nt in [16u32, 32] {
            let a_hcd = EvbHcDownArgs {
                n_tok: nt,
                hc_dim: 8192,
                n_lo: 256,
                hc_mult: 4,
                has_inject: 1,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
            };
            let mut line = format!("  B={nt:2}: ");
            for (nm, pso, gx, gy, tpg) in [
                (
                    "2sg_k64",
                    &bt.hc_down_q8_0_mma_2sg_k64_b32,
                    33u64,
                    u64::from(nt.div_ceil(16)),
                    64u64,
                ),
                (
                    "2sg_k128",
                    &bt.hc_down_q8_0_mma_2sg_k128_b32,
                    33,
                    u64::from(nt.div_ceil(16)),
                    64,
                ),
                (
                    "1sg_k64",
                    &bt.hc_down_q8_0_mma_1sg_k64_b32,
                    33,
                    u64::from(nt.div_ceil(8)),
                    32,
                ),
                (
                    "sk2_fused",
                    &bt.hc_down_q8_0_mma_sk2_fused_b32,
                    33,
                    u64::from(nt.div_ceil(8)),
                    64,
                ),
                (
                    "sk4_fused",
                    &bt.hc_down_q8_0_mma_sk4_fused_b32,
                    33,
                    u64::from(nt.div_ceil(8)),
                    128,
                ),
            ] {
                let ms = bench_cb(&ctx, 10, |enc| {
                    for desc in &layer_descs {
                        for off in [desc.hc_attn_down_off, desc.hc_ffn_down_off] {
                            enc.set_compute_pipeline_state(pso);
                            enc.set_bytes(
                                0,
                                mem::size_of::<EvbHcDownArgs>() as u64,
                                (&a_hcd as *const EvbHcDownArgs).cast(),
                            );
                            enc.set_buffer(1, Some(&weights), off);
                            enc.set_buffer(2, Some(&batch.xn), 0);
                            enc.set_buffer(3, Some(&batch.lo), 0);
                            enc.set_buffer(4, Some(&batch.inj), 0);
                            enc.dispatch_thread_groups(
                                MTLSize::new(gx, gy, 1),
                                MTLSize::new(tpg, 1, 1),
                            );
                            enc.memory_barrier_with_resources(&[&batch.lo, &batch.inj]);
                        }
                    }
                });
                line.push_str(&format!("{nm}({}TG)={ms:.3} ", gx * gy));
            }
            println!("{line}");
        }

        // A/B 4: qsa_core (10x) at p4096 across B=1, 8, 32 and n_splits sweep
        println!("\n--- A/B 4: qsa_core (10x) p4096 breakdown + n_splits sweep ---");
        let kv_layer_bytes = 2u64 * (max_ctx as u64) * state.kv_elem_bytes;
        let pooled_layer_bytes = (batch.n_pools_max * 128 * 2) as u64;
        let n_top_pool = top_k_budget / kpool;
        for nt in [1u32, 8, 32] {
            let seq_pos = 4096u32;
            let max_n_kv = seq_pos + nt;
            let max_n_pool = max_n_kv / kpool;
            let max_tail = max_n_kv - max_n_pool * kpool;
            let max_n_sel = (n_top_pool.min(max_n_pool) * kpool + max_tail).div_ceil(32) * 32;
            let score_ms = bench_cb(&ctx, 10, |enc| {
                for q in &qsa_layers {
                    let qs = q.qsa_slot as u64;
                    qsa_ple.encode_qsa_idx_score_batch(
                        enc,
                        &evon_metal::QsaIdxScoreBatchArgs {
                            seq_pos0: seq_pos,
                            kpool,
                            n_tok: nt,
                            n_idx_head: 4,
                            idx_dim: 128,
                            score_stride: batch.n_pools_max as u32,
                            n_top_pool,
                            scale: 1.0 / (128.0f32).sqrt(),
                        },
                        (&batch.idx_q, 0),
                        (&state.idx_k_pooled, qs * pooled_layer_bytes),
                        (&batch.idx_scores, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.idx_scores]);
                }
            });
            let sel_ms = bench_cb(&ctx, 10, |enc| {
                for _q in &qsa_layers {
                    qsa_ple.encode_qsa_selvec_1tg(
                        enc,
                        &QsaSelBatchArgs {
                            seq_pos0: seq_pos,
                            kpool,
                            n_top_pool,
                            n_tok: nt,
                            score_stride: batch.n_pools_max as u32,
                            sel_stride: 2080,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&batch.idx_scores, 0),
                        (&batch.sel_idxs, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.sel_idxs]);
                }
            });
            let mut line =
                format!("  B={nt:2} max_n_sel={max_n_sel}: idx={score_ms:.3} sel={sel_ms:.3} ");
            for n_splits in [1u32, 2, 4, 8, 16] {
                let gqa_ms = bench_cb(&ctx, 10, |enc| {
                    for q in &qsa_layers {
                        let qs = q.qsa_slot as u64;
                        qsa_ple.encode_qsa_gqa_grouped_v2(
                            enc,
                            &QsaAttnBatchArgs {
                                max_ctx: max_ctx as u32,
                                n_head: 16,
                                n_head_kv: 2,
                                head_dim: 256,
                                seq_pos0: seq_pos,
                                kpool,
                                n_top_pool,
                                n_tok: nt,
                                n_splits,
                                kv_mode: QsaKvMode::HadamardQ4_0 as u32,
                                kq_scale: 1.0 / 16.0,
                                q_stride: 4096,
                                sel_stride: 2080,
                                part_o_stride: 65_536,
                                part_ml_stride: 512,
                                _pad0: 0,
                            },
                            (&batch.q, 0),
                            (&batch.gate, 0),
                            (&state.kv_k, qs * kv_layer_bytes),
                            (&state.kv_v, qs * kv_layer_bytes),
                            (&batch.sel_idxs, 0),
                            (&batch.part_o, 0),
                            (&batch.part_ml, 0),
                            (&batch.attn_gated, 0),
                        );
                        enc.memory_barrier_with_resources(&[&batch.attn_gated]);
                    }
                });
                line.push_str(&format!("sp{n_splits}={gqa_ms:.3} "));
            }
            println!("{line}");
        }

        // A/B 5: K=64 MMA Q4_K/Q5_K (B=32)
        println!("\n--- A/B 5: Q4_K / Q5_K B=32 K=32 vs K=64 WITH per-layer barrier ---");
        for (label, k, n, is_gdn, is_qkvz, p32, p32k, p16, p16k) in [
            (
                "gdn_qkvz(30x)",
                2048u32,
                12_288u32,
                true,
                true,
                &bt.mm_q4_k_mma32_2x2_b32,
                &bt.mm_q4_k_mma32_2x2_k64_b32,
                &bt.mm_q4_k_mma16_b32,
                &bt.mm_q4_k_mma16_k64_b32,
            ),
            (
                "qsa_q(10x)",
                2048,
                8192,
                false,
                true,
                &bt.mm_q5_k_mma32_2x2_b32,
                &bt.mm_q5_k_mma32_2x2_k64_b32,
                &bt.mm_q5_k_mma16_b32,
                &bt.mm_q5_k_mma16_k64_b32,
            ),
            (
                "gdn_out(30x)",
                4096,
                2048,
                true,
                false,
                &bt.mm_q4_k_mma32_2x2_b32,
                &bt.mm_q4_k_mma32_2x2_k64_b32,
                &bt.mm_q4_k_mma16_b32,
                &bt.mm_q4_k_mma16_k64_b32,
            ),
            (
                "qsa_out(10x)",
                4096,
                2048,
                false,
                false,
                &bt.mm_q5_k_mma32_2x2_b32,
                &bt.mm_q5_k_mma32_2x2_k64_b32,
                &bt.mm_q5_k_mma16_b32,
                &bt.mm_q5_k_mma16_k64_b32,
            ),
        ] {
            let a = EvbMmArgs {
                n_tok: 32,
                k,
                n,
                _pad: 0,
            };
            let mut line = format!("  {label:14}: ");
            for (nm, pso, gx) in [
                ("m32_k32", p32, u64::from(n.div_ceil(32))),
                ("m32_k64", p32k, u64::from(n.div_ceil(32))),
                ("m16_k32", p16, u64::from(n.div_ceil(16))),
                ("m16_k64", p16k, u64::from(n.div_ceil(16))),
            ] {
                let ms = bench_cb(&ctx, 10, |enc| {
                    if is_gdn {
                        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                            let (wo, xb, yb) = if is_qkvz {
                                (desc.attn_qkv_gate_off, &batch.mixed, &batch.qkvz)
                            } else {
                                (desc.ssm_out_off, &batch.gdn_out, &batch.blk_out)
                            };
                            enc.set_compute_pipeline_state(pso);
                            enc.set_bytes(
                                0,
                                mem::size_of::<EvbMmArgs>() as u64,
                                (&a as *const EvbMmArgs).cast(),
                            );
                            enc.set_buffer(1, Some(&weights), wo);
                            enc.set_buffer(2, Some(xb), 0);
                            enc.set_buffer(3, Some(yb), 0);
                            enc.dispatch_thread_groups(
                                MTLSize::new(gx, 1, 1),
                                MTLSize::new(128, 1, 1),
                            );
                            enc.memory_barrier_with_resources(&[yb]);
                        }
                    } else {
                        for q in &qsa_layers {
                            let (wo, xb, yb) = if is_qkvz {
                                (q.attn_q_off, &batch.mixed, &batch.q_full)
                            } else {
                                (q.attn_out_off, &batch.attn_gated, &batch.blk_out)
                            };
                            enc.set_compute_pipeline_state(pso);
                            enc.set_bytes(
                                0,
                                mem::size_of::<EvbMmArgs>() as u64,
                                (&a as *const EvbMmArgs).cast(),
                            );
                            enc.set_buffer(1, Some(&weights), wo);
                            enc.set_buffer(2, Some(xb), 0);
                            enc.set_buffer(3, Some(yb), 0);
                            enc.dispatch_thread_groups(
                                MTLSize::new(gx, 1, 1),
                                MTLSize::new(128, 1, 1),
                            );
                            enc.memory_barrier_with_resources(&[yb]);
                        }
                    }
                });
                line.push_str(&format!("{nm}={ms:.3} "));
            }
            println!("{line}");
        }

        // A/B 6: gdn_recur (30x) v1_t512 vs v2_t256 across B=2, 3, 8, 32
        println!("\n--- A/B 6: gdn_recur (30x) WITH per-layer barrier ---");
        println!(
            "  max_tpg: v1_t512={} v1_t1024={} v2_t256={} v2_t512={} v2_t1024={}",
            bt.gdn_conv_ssm_evdn_t512
                .max_total_threads_per_threadgroup(),
            bt.gdn_conv_ssm_evdn_t1024
                .max_total_threads_per_threadgroup(),
            bt.gdn_conv_ssm_evdn_v2_t256
                .max_total_threads_per_threadgroup(),
            bt.gdn_conv_ssm_evdn_v2_t512
                .max_total_threads_per_threadgroup(),
            bt.gdn_conv_ssm_evdn_v2_t1024
                .max_total_threads_per_threadgroup(),
        );
        let conv_layer_bytes = (3 * 8192 * 4) as u64;
        let ssm_layer_bytes = (32 * 16_384 * 4) as u64;
        for nt in [2u32, 3, 8, 32] {
            let ga = EvbGdnConvSsmArgs {
                n_tok: nt,
                n_k_heads: 16,
                n_v_heads: 32,
                head_dim: 128,
                qkvz_stride: 12_288,
                n_snaps: 0,
                conv_snap_stride: 0,
                ssm_snap_stride: 0,
                layer_conv_off: 0,
                layer_ssm_off: 0,
                eps: rms_eps,
                _pad0: 0,
            };
            let mut line = format!("  B={nt:2}: ");
            for (nm, pso, tpg) in [
                ("v1_t512", &bt.gdn_conv_ssm_evdn_t512, 512u64),
                ("v2_t256", &bt.gdn_conv_ssm_evdn_v2_t256, 256u64),
            ] {
                let ms = bench_cb(&ctx, 10, |enc| {
                    for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                        let gs = desc.gdn_slot as u64;
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbGdnConvSsmArgs>() as u64,
                            (&ga as *const EvbGdnConvSsmArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&batch.qkvz), 0);
                        enc.set_buffer(2, Some(&batch.ba), 0);
                        enc.set_buffer(3, Some(&state.conv_a), gs * conv_layer_bytes);
                        enc.set_buffer(4, Some(&state.conv_b), gs * conv_layer_bytes);
                        enc.set_buffer(5, Some(&weights), desc.ssm_conv1d_off);
                        enc.set_buffer(6, Some(&weights), desc.ssm_dt_off);
                        enc.set_buffer(7, Some(&weights), desc.ssm_a_off);
                        enc.set_buffer(8, Some(&weights), desc.ssm_norm_off);
                        enc.set_buffer(9, Some(&state.ssm_state), gs * ssm_layer_bytes);
                        enc.set_buffer(10, Some(&batch.gdn_out), 0);
                        enc.set_buffer(11, Some(&batch.conv_snap), 0);
                        enc.set_buffer(12, Some(&batch.ssm_snap), 0);
                        enc.dispatch_thread_groups(MTLSize::new(32, 1, 1), MTLSize::new(tpg, 1, 1));
                        enc.memory_barrier_with_resources(&[&batch.gdn_out]);
                    }
                });
                line.push_str(&format!("{nm}={ms:.3} "));
            }
            println!("{line}");
        }
        return;
    }
    if std::env::var("EVON_AB_4P").as_deref() == Ok("1") {
        use std::mem;
        println!("\n=== Stage 2C-4P Per-Layer-Barrier A/B Sweeps ===");

        // A/B 1: qsa_core (10x) v2 vs MMA across p64 & p4096, B=1, 8, 32
        println!("\n--- A/B 1: qsa_gqa_grouped v2 vs MMA WITH per-layer barrier ---");
        let kv_layer_bytes = 2u64 * (max_ctx as u64) * state.kv_elem_bytes;
        let n_top_pool = top_k_budget / kpool;
        for seq_pos in [64u32, 4096u32] {
            for nt in [1u32, 8u32, 32u32] {
                let max_n_kv = seq_pos + nt;
                let max_n_pool = max_n_kv / kpool;
                let max_tail = max_n_kv - max_n_pool * kpool;
                let max_n_sel = (n_top_pool.min(max_n_pool) * kpool + max_tail).div_ceil(32) * 32;
                let mut line = format!("  p={seq_pos:4} B={nt:2} sel={max_n_sel:4}: ");
                for n_splits in [2u32, 4, 8, 16] {
                    let aa = QsaAttnBatchArgs {
                        max_ctx: max_ctx as u32,
                        n_head: 16,
                        n_head_kv: 2,
                        head_dim: 256,
                        seq_pos0: seq_pos,
                        kpool,
                        n_top_pool,
                        n_tok: nt,
                        n_splits,
                        kv_mode: QsaKvMode::HadamardQ4_0 as u32,
                        kq_scale: 1.0 / 16.0,
                        q_stride: 4096,
                        sel_stride: 2080,
                        part_o_stride: 65_536,
                        part_ml_stride: 512,
                        _pad0: 0,
                    };
                    let mv2 = bench_cb(&ctx, 10, |enc| {
                        for q in &qsa_layers {
                            let qs = q.qsa_slot as u64;
                            qsa_ple.encode_qsa_gqa_grouped_v2(
                                enc,
                                &aa,
                                (&batch.q, 0),
                                (&batch.gate, 0),
                                (&state.kv_k, qs * kv_layer_bytes),
                                (&state.kv_v, qs * kv_layer_bytes),
                                (&batch.sel_idxs, 0),
                                (&batch.part_o, 0),
                                (&batch.part_ml, 0),
                                (&batch.attn_gated, 0),
                            );
                            enc.memory_barrier_with_resources(&[&batch.attn_gated]);
                        }
                    });
                    let mmma = bench_cb(&ctx, 10, |enc| {
                        for q in &qsa_layers {
                            let qs = q.qsa_slot as u64;
                            qsa_ple.encode_qsa_gqa_grouped_mma(
                                enc,
                                &aa,
                                (&batch.q, 0),
                                (&batch.gate, 0),
                                (&state.kv_k, qs * kv_layer_bytes),
                                (&state.kv_v, qs * kv_layer_bytes),
                                (&batch.sel_idxs, 0),
                                (&batch.part_o, 0),
                                (&batch.part_ml, 0),
                                (&batch.attn_gated, 0),
                            );
                            enc.memory_barrier_with_resources(&[&batch.attn_gated]);
                        }
                    });
                    line.push_str(&format!("sp{n_splits}={mv2:.3}/{mmma:.3} "));
                }
                println!("{line}");
            }
        }

        // A/B 2: moe_gu (40x) t64 variants across B = 1, 2, 3, 4, 8, 32
        println!("\n--- A/B 2: moe_gu (40x) t64 / r32 / sel / t256 WITH per-layer barrier ---");
        for nt in [1u32, 2, 3, 4, 8, 32] {
            let mut line = format!("  B={nt:2}: ");
            let run_v = |variant: &str, gu_ng: u64| {
                bench_cb(&ctx, 5, |enc| {
                    for desc in &layer_descs {
                        if nt <= 8 {
                            moe.encode_gate_up_silu_routed_t64_ex_batch(
                                enc,
                                variant,
                                &MoeGateUpRoutedArgs {
                                    k: 2048,
                                    n_ff: desc.n_ff_exp,
                                    top_k: top_k_exp,
                                    dtype: desc.moe_gate_dtype,
                                    n_expert,
                                    _pad0: 0,
                                    expert_bytes: desc.moe_gate_exp_bytes,
                                },
                                (&weights, desc.ffn_gate_exps_off),
                                (&weights, desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                (&batch.router_logits, 0),
                                (&batch.exp_ids, 0),
                                (&batch.exp_w, 0),
                                (&batch.moe_mid, 0),
                                nt,
                                gu_ng,
                            );
                        } else {
                            moe.encode_gate_up_silu_t64_ex_batch(
                                enc,
                                variant,
                                &MoeGateUpArgs {
                                    k: 2048,
                                    n_ff: desc.n_ff_exp,
                                    top_k: top_k_exp,
                                    dtype: desc.moe_gate_dtype,
                                    expert_bytes: desc.moe_gate_exp_bytes,
                                },
                                (&weights, desc.ffn_gate_exps_off),
                                (&weights, desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                (&batch.exp_ids, 0),
                                (&batch.moe_mid, 0),
                                nt,
                                gu_ng,
                            );
                        }
                        enc.memory_barrier_with_resources(&[&batch.moe_mid]);
                    }
                })
            };
            for ng in [32u64, 64, 128] {
                line.push_str(&format!("b_{ng}={:.3} ", run_v("base", ng)));
            }
            for ng in [32u64, 64, 128] {
                line.push_str(&format!("r32_{ng}={:.3} ", run_v("r32", ng)));
            }
            for ng in [64u64, 128] {
                line.push_str(&format!("sel_{ng}={:.3} ", run_v("sel", ng)));
            }
            for ng in [16u64, 32, 64, 128] {
                line.push_str(&format!("t256_{ng}={:.3} ", run_v("t256", ng)));
            }
            println!("{line}");
        }

        // A/B 3: moe_dn (40x) r16 vs r32 across dn_ng=32,64,128
        println!("\n--- A/B 3: moe_dn (40x) r16 vs r32 WITH per-layer barrier ---");
        for nt in [1u32, 2, 3, 4, 8, 32] {
            let mut line = format!("  B={nt:2}: ");
            for ng in [32u64, 64, 128] {
                let m16 = bench_cb(&ctx, 5, |enc| {
                    for desc in &layer_descs {
                        moe.encode_down_merge_batch(
                            enc,
                            &MoeDownMergeArgs {
                                k: desc.n_ff_exp,
                                n: 2048,
                                top_k: top_k_exp,
                                dtype: desc.moe_down_dtype,
                                has_shexp: 1,
                                _pad: 0,
                                expert_bytes: desc.moe_down_exp_bytes,
                            },
                            (&weights, desc.ffn_down_exps_off),
                            (&batch.moe_mid, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.blk_out, 0),
                            (&batch.blk_out, 0),
                            nt,
                            ng,
                            128,
                        );
                        enc.memory_barrier_with_resources(&[&batch.blk_out]);
                    }
                });
                let m32 = bench_cb(&ctx, 5, |enc| {
                    for desc in &layer_descs {
                        moe.encode_down_merge_r32_batch(
                            enc,
                            &MoeDownMergeArgs {
                                k: desc.n_ff_exp,
                                n: 2048,
                                top_k: top_k_exp,
                                dtype: desc.moe_down_dtype,
                                has_shexp: 1,
                                _pad: 0,
                                expert_bytes: desc.moe_down_exp_bytes,
                            },
                            (&weights, desc.ffn_down_exps_off),
                            (&batch.moe_mid, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.blk_out, 0),
                            (&batch.blk_out, 0),
                            nt,
                            ng,
                        );
                        enc.memory_barrier_with_resources(&[&batch.blk_out]);
                    }
                });
                line.push_str(&format!("r16_{ng}={m16:.3}/r32_{ng}={m32:.3} "));
            }
            println!("{line}");
        }

        // A/B 4: gdn_recur (30x) v1_t512 vs v3_t512
        println!("\n--- A/B 4: gdn_recur (30x) v1_t512 vs v3_t512 WITH per-layer barrier ---");
        println!(
            "  max_tpg: v1_t512={} v3_t512={} v3_t1024={}",
            bt.gdn_conv_ssm_evdn_t512
                .max_total_threads_per_threadgroup(),
            bt.gdn_conv_ssm_evdn_v3_t512
                .max_total_threads_per_threadgroup(),
            bt.gdn_conv_ssm_evdn_v3_t1024
                .max_total_threads_per_threadgroup(),
        );
        let conv_layer_bytes = (3 * 8192 * 4) as u64;
        let ssm_layer_bytes = (32 * 16_384 * 4) as u64;
        for nt in [2u32, 3, 4, 8, 32] {
            let ga = EvbGdnConvSsmArgs {
                n_tok: nt,
                n_k_heads: 16,
                n_v_heads: 32,
                head_dim: 128,
                qkvz_stride: 12_288,
                n_snaps: 0,
                conv_snap_stride: 0,
                ssm_snap_stride: 0,
                layer_conv_off: 0,
                layer_ssm_off: 0,
                eps: rms_eps,
                _pad0: 0,
            };
            let mut line = format!("  B={nt:2}: ");
            for (nm, pso) in [
                ("v1_t512", &bt.gdn_conv_ssm_evdn_t512),
                ("v3_t512", &bt.gdn_conv_ssm_evdn_v3_t512),
            ] {
                let ms = bench_cb(&ctx, 10, |enc| {
                    for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                        let gs = desc.gdn_slot as u64;
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbGdnConvSsmArgs>() as u64,
                            (&ga as *const EvbGdnConvSsmArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&batch.qkvz), 0);
                        enc.set_buffer(2, Some(&batch.ba), 0);
                        enc.set_buffer(3, Some(&state.conv_a), gs * conv_layer_bytes);
                        enc.set_buffer(4, Some(&state.conv_b), gs * conv_layer_bytes);
                        enc.set_buffer(5, Some(&weights), desc.ssm_conv1d_off);
                        enc.set_buffer(6, Some(&weights), desc.ssm_dt_off);
                        enc.set_buffer(7, Some(&weights), desc.ssm_a_off);
                        enc.set_buffer(8, Some(&weights), desc.ssm_norm_off);
                        enc.set_buffer(9, Some(&state.ssm_state), gs * ssm_layer_bytes);
                        enc.set_buffer(10, Some(&batch.gdn_out), 0);
                        enc.set_buffer(11, Some(&batch.conv_snap), 0);
                        enc.set_buffer(12, Some(&batch.ssm_snap), 0);
                        enc.dispatch_thread_groups(MTLSize::new(32, 1, 1), MTLSize::new(512, 1, 1));
                        enc.memory_barrier_with_resources(&[&batch.gdn_out]);
                    }
                });
                line.push_str(&format!("{nm}={ms:.3} "));
            }
            println!("{line}");
        }

        // A/B 5: hc_down (80x) B=2,3,4 occupancy sweep
        println!("\n--- A/B 5: hc_down (80x) B=2,3,4 WITH per-layer barrier ---");
        for nt in [2u32, 3, 4] {
            let a_hcd = EvbHcDownArgs {
                n_tok: nt,
                hc_dim: 8192,
                n_lo: 256,
                hc_mult: 4,
                has_inject: 1,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
            };
            let mut line = format!("  B={nt}: ");
            let cands: Vec<(&str, &metal::ComputePipelineState, u64, u64)> = match nt {
                2 => vec![
                    ("tile_b2(65)", &bt.hc_down_q8_0_tile_b2, 65, 1),
                    ("b2(260)", &bt.hc_down_q8_0_b2, 260, 1),
                    ("tile4_2d(65)", &bt.hc_down_q8_0_tile4_2d_b32, 65, 1),
                ],
                3 => vec![
                    ("tile_b3(65)", &bt.hc_down_q8_0_tile_b3, 65, 1),
                    ("b3(260)", &bt.hc_down_q8_0_b3, 260, 1),
                    ("tile4_2d(65)", &bt.hc_down_q8_0_tile4_2d_b32, 65, 1),
                ],
                _ => vec![
                    ("tile_b4(65)", &bt.hc_down_q8_0_tile_b4, 65, 1),
                    ("tile4_2d(65)", &bt.hc_down_q8_0_tile4_2d_b32, 65, 1),
                ],
            };
            for (nm, pso, gx, gy) in cands {
                let ms = bench_cb(&ctx, 10, |enc| {
                    for desc in &layer_descs {
                        for off in [desc.hc_attn_down_off, desc.hc_ffn_down_off] {
                            enc.set_compute_pipeline_state(pso);
                            enc.set_bytes(
                                0,
                                mem::size_of::<EvbHcDownArgs>() as u64,
                                (&a_hcd as *const EvbHcDownArgs).cast(),
                            );
                            enc.set_buffer(1, Some(&weights), off);
                            enc.set_buffer(2, Some(&batch.xn), 0);
                            enc.set_buffer(3, Some(&batch.lo), 0);
                            enc.set_buffer(4, Some(&batch.inj), 0);
                            enc.dispatch_thread_groups(
                                MTLSize::new(gx, gy, 1),
                                MTLSize::new(256, 1, 1),
                            );
                            enc.memory_barrier_with_resources(&[&batch.lo, &batch.inj]);
                        }
                    }
                });
                line.push_str(&format!("{nm}={ms:.3} "));
            }
            println!("{line}");
        }
        return;
    }
    if std::env::var("EVON_AB_4T").as_deref() == Ok("1") {
        println!(
            "\n=== Stage 2C-4T 4 KiB 2-bit IQ1S_GRID_B01 + shexp_dn Order + moe_dn Wave Sweeps ==="
        );

        println!("\n--- A/B 1: moe_gu IQ1_S (16L) & IQ1_M (8L) cur vs tg_b01 vs const_b01 vs tg_b01_exact ---");
        for (dname, dt_id) in [("IQ1_S", 19u32), ("IQ1_M", 29u32)] {
            let layers: Vec<_> = layer_descs
                .iter()
                .filter(|d| d.moe_gate_dtype == dt_id)
                .collect();
            println!("\n[{dname} ({}L)]", layers.len());
            for nt in [1u32, 2, 3, 4, 8, 32] {
                let (cur_var, cur_ng) =
                    evon_metal::moe::iq1_const_gu_cfg(nt as usize, dt_id).unwrap();
                let cur_ms = bench_cb(&ctx, 10, |enc| {
                    for desc in &layers {
                        moe.encode_gate_up_silu_t64_const_batch(
                            enc,
                            cur_var,
                            &MoeGateUpArgs {
                                k: 2048,
                                n_ff: desc.n_ff_exp,
                                top_k: top_k_exp,
                                dtype: desc.moe_gate_dtype,
                                expert_bytes: desc.moe_gate_exp_bytes,
                            },
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            cur_ng,
                        );
                        enc.memory_barrier_with_resources(&[&batch.moe_mid]);
                    }
                });
                let mut best = (cur_ms, format!("cur_{cur_var}_{cur_ng}"));
                println!("  B={nt:2} cur({cur_var}_{cur_ng})={cur_ms:.3} ms:");
                for mn in ["tg_b01", "const_b01", "tg_b01_exact"] {
                    let mut line = format!("    {mn:13}:");
                    for vn in ["t256", "r16", "r32", "t64"] {
                        for ng in [32u64, 64, 128] {
                            let v = format!("{mn}_{vn}");
                            let ms = bench_cb(&ctx, 10, |enc| {
                                for desc in &layers {
                                    moe.encode_gate_up_silu_iq1_b01_batch(
                                        enc,
                                        &v,
                                        &MoeGateUpArgs {
                                            k: 2048,
                                            n_ff: desc.n_ff_exp,
                                            top_k: top_k_exp,
                                            dtype: desc.moe_gate_dtype,
                                            expert_bytes: desc.moe_gate_exp_bytes,
                                        },
                                        (&weights, desc.ffn_gate_exps_off),
                                        (&weights, desc.ffn_up_exps_off),
                                        (&batch.mixed, 0),
                                        (&batch.exp_ids, 0),
                                        (&batch.moe_mid, 0),
                                        nt,
                                        ng,
                                    );
                                    enc.memory_barrier_with_resources(&[&batch.moe_mid]);
                                }
                            });
                            if ms < best.0 {
                                best = (ms, format!("{v}_{ng}"));
                            }
                            if ng == 64 || (vn == "t64" && ng == 128) || (vn == "r16" && ng == 128)
                            {
                                line.push_str(&format!(" {vn}_{ng}={ms:.3}"));
                            }
                        }
                    }
                    println!("{line}");
                }
                println!(
                    "    --> BEST={} ({:.3}, {:+.3})",
                    best.1,
                    best.0,
                    best.0 - cur_ms
                );
            }
        }

        println!("\n--- A/B 2: shexp_dn + moe_gu (40L) launch order ---");
        for nt in [1u32, 2, 3, 4, 8, 32] {
            let run_pair = |shexp_first: bool| {
                bench_cb(&ctx, 10, |enc| {
                    for desc in &layer_descs {
                        let rs_args = EvbRouterShexpArgs {
                            n_tok: nt,
                            n_embd: 2048,
                            n_expert,
                            n_ff_shexp: 512,
                        };
                        let gu_args = MoeGateUpArgs {
                            k: 2048,
                            n_ff: desc.n_ff_exp,
                            top_k: top_k_exp,
                            dtype: desc.moe_gate_dtype,
                            expert_bytes: desc.moe_gate_exp_bytes,
                        };
                        let encode_s = |e: &metal::ComputeCommandEncoderRef| {
                            bt.encode_ffn_shexp_down_batch(
                                e,
                                false,
                                &rs_args,
                                (&weights, desc.ffn_down_shexp_off),
                                (&batch.shexp_mid, 0),
                                (&batch.shexp_gate, 0),
                                (&batch.blk_out, 0),
                            );
                        };
                        let encode_g = |e: &metal::ComputeCommandEncoderRef| {
                            if let Some((cv, cn)) =
                                evon_metal::moe::iq1_const_gu_cfg(nt as usize, desc.moe_gate_dtype)
                            {
                                moe.encode_gate_up_silu_t64_const_batch(
                                    e,
                                    cv,
                                    &gu_args,
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.exp_ids, 0),
                                    (&batch.moe_mid, 0),
                                    nt,
                                    cn,
                                );
                            } else if let Some((av, an)) =
                                evon_metal::moe::iq2_algsgn_gu_cfg(nt as usize, desc.moe_gate_dtype)
                            {
                                moe.encode_gate_up_silu_iq2_algsgn_batch(
                                    e,
                                    av,
                                    &gu_args,
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.exp_ids, 0),
                                    (&batch.moe_mid, 0),
                                    nt,
                                    an,
                                );
                            } else {
                                moe.encode_gate_up_silu_t64_ex_batch(
                                    e,
                                    "t256",
                                    &gu_args,
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.exp_ids, 0),
                                    (&batch.moe_mid, 0),
                                    nt,
                                    32,
                                );
                            }
                        };
                        if shexp_first {
                            encode_s(enc);
                            encode_g(enc);
                        } else {
                            encode_g(enc);
                            encode_s(enc);
                        }
                        enc.memory_barrier_with_resources(&[&batch.moe_mid, &batch.blk_out]);
                    }
                })
            };
            let sf = run_pair(true);
            let gf = run_pair(false);
            println!(
                "  B={nt:2} shexp->gu={sf:.3} | gu->shexp={gf:.3} (delta={:+.3})",
                gf - sf
            );
        }

        println!("\n--- A/B 3: moe_dn (40L) dn_ng wave-quantization sweep ---");
        for nt in [1u32, 2, 3, 4, 8, 32] {
            let mut line = format!("  B={nt:2}:");
            for ng in [32u64, 38, 48, 64, 76, 96, 128] {
                let ms = bench_cb(&ctx, 10, |enc| {
                    for desc in &layer_descs {
                        let da = MoeDownMergeArgs {
                            k: desc.n_ff_exp,
                            n: 2048,
                            top_k: top_k_exp,
                            dtype: desc.moe_down_dtype,
                            has_shexp: 1,
                            _pad: 0,
                            expert_bytes: desc.moe_down_exp_bytes,
                        };
                        if let Some((av, _)) =
                            evon_metal::moe::iq2_algsgn_dn_cfg(nt as usize, desc.moe_down_dtype)
                        {
                            moe.encode_down_merge_algsgn_batch(
                                enc,
                                av,
                                &da,
                                (&weights, desc.ffn_down_exps_off),
                                (&batch.moe_mid, 0),
                                (&batch.exp_ids, 0),
                                (&batch.exp_w, 0),
                                (&batch.blk_out, 0),
                                (&batch.blk_out, 0),
                                nt,
                                ng,
                            );
                        } else if nt <= 4 {
                            moe.encode_down_merge_batch(
                                enc,
                                &da,
                                (&weights, desc.ffn_down_exps_off),
                                (&batch.moe_mid, 0),
                                (&batch.exp_ids, 0),
                                (&batch.exp_w, 0),
                                (&batch.blk_out, 0),
                                (&batch.blk_out, 0),
                                nt,
                                ng,
                                128,
                            );
                        } else {
                            moe.encode_down_merge_r32_batch(
                                enc,
                                &da,
                                (&weights, desc.ffn_down_exps_off),
                                (&batch.moe_mid, 0),
                                (&batch.exp_ids, 0),
                                (&batch.exp_w, 0),
                                (&batch.blk_out, 0),
                                (&batch.blk_out, 0),
                                nt,
                                ng,
                            );
                        }
                        enc.memory_barrier_with_resources(&[&batch.blk_out]);
                    }
                });
                line.push_str(&format!(" ng{ng:3}={ms:.3}"));
            }
            println!("{line}");
        }
        return;
    }
    if std::env::var("EVON_AB_4S").as_deref() == Ok("1") {
        println!("\n=== Stage 2C-4S Zero-SRAM Algebraic KSIGNS + gdn_qkvz+ba Sweeps (B=1..32) ===");

        println!("\n--- A/B 1: moe_gu IQ2_XXS (16L) tg vs h4_algsgn vs u64_algsgn ---");
        {
            let layers: Vec<_> = layer_descs
                .iter()
                .filter(|d| d.moe_gate_dtype == 16)
                .collect();
            for nt in [1u32, 2, 3, 4, 8, 32] {
                let (cur_var, cur_ng) = match nt {
                    1 => ("t256", 64u64),
                    2 => ("t256", 32u64),
                    3 => ("t256", 64u64),
                    4 => ("r32", 32u64),
                    8 => ("base", 128u64),
                    _ => ("r32", 64u64),
                };
                let cur_ms = bench_cb(&ctx, 10, |enc| {
                    for desc in &layers {
                        moe.encode_gate_up_silu_t64_ex_batch(
                            enc,
                            cur_var,
                            &MoeGateUpArgs {
                                k: 2048,
                                n_ff: desc.n_ff_exp,
                                top_k: top_k_exp,
                                dtype: desc.moe_gate_dtype,
                                expert_bytes: desc.moe_gate_exp_bytes,
                            },
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            cur_ng,
                        );
                        enc.memory_barrier_with_resources(&[&batch.moe_mid]);
                    }
                });
                let mut best = (cur_ms, format!("tg_{cur_var}_{cur_ng}"));
                println!("  B={nt:2} tg({cur_var}_{cur_ng})={cur_ms:.3} ms:");
                for fam in ["h4", "u64"] {
                    let mut line = format!("    {fam:4}:");
                    for var in ["t256", "r16", "r32", "t64"] {
                        for ng in [32u64, 64, 128] {
                            let v = format!("{fam}_{var}");
                            let ms = bench_cb(&ctx, 10, |enc| {
                                for desc in &layers {
                                    moe.encode_gate_up_silu_iq2_algsgn_batch(
                                        enc,
                                        &v,
                                        &MoeGateUpArgs {
                                            k: 2048,
                                            n_ff: desc.n_ff_exp,
                                            top_k: top_k_exp,
                                            dtype: desc.moe_gate_dtype,
                                            expert_bytes: desc.moe_gate_exp_bytes,
                                        },
                                        (&weights, desc.ffn_gate_exps_off),
                                        (&weights, desc.ffn_up_exps_off),
                                        (&batch.mixed, 0),
                                        (&batch.exp_ids, 0),
                                        (&batch.moe_mid, 0),
                                        nt,
                                        ng,
                                    );
                                    enc.memory_barrier_with_resources(&[&batch.moe_mid]);
                                }
                            });
                            if ms < best.0 {
                                best = (ms, format!("{v}_{ng}"));
                            }
                            if ng == 64
                                || (var == "t64" && ng == 128)
                                || (var == "t256" && ng == 32)
                            {
                                line.push_str(&format!(" {var}_{ng}={ms:.3}"));
                            }
                        }
                    }
                    println!("{line}");
                }
                println!(
                    "    --> BEST={} ({:.3}, {:+.3})",
                    best.1,
                    best.0,
                    best.0 - cur_ms
                );
            }
        }

        println!(
            "\n--- A/B 2: moe_dn IQ2_XXS (32L) & IQ2_XS (8L) tg vs h4_algsgn vs u64_algsgn ---"
        );
        for (dname, dt_id) in [("IQ2_XXS", 16u32), ("IQ2_XS", 17u32)] {
            let layers: Vec<_> = layer_descs
                .iter()
                .filter(|d| d.moe_down_dtype == dt_id)
                .collect();
            if layers.is_empty() {
                continue;
            }
            println!("\n[dn {dname} ({}L)]", layers.len());
            for nt in [1u32, 2, 3, 4, 8, 32] {
                let cur_ms = bench_cb(&ctx, 10, |enc| {
                    for desc in &layers {
                        let args = MoeDownMergeArgs {
                            k: desc.n_ff_exp,
                            n: 2048,
                            top_k: top_k_exp,
                            dtype: desc.moe_down_dtype,
                            has_shexp: 1,
                            _pad: 0,
                            expert_bytes: desc.moe_down_exp_bytes,
                        };
                        if nt <= 4 {
                            moe.encode_down_merge_batch(
                                enc,
                                &args,
                                (&weights, desc.ffn_down_exps_off),
                                (&batch.moe_mid, 0),
                                (&batch.exp_ids, 0),
                                (&batch.exp_w, 0),
                                (&batch.blk_out, 0),
                                (&batch.blk_out, 0),
                                nt,
                                128,
                                128,
                            );
                        } else {
                            moe.encode_down_merge_r32_batch(
                                enc,
                                &args,
                                (&weights, desc.ffn_down_exps_off),
                                (&batch.moe_mid, 0),
                                (&batch.exp_ids, 0),
                                (&batch.exp_w, 0),
                                (&batch.blk_out, 0),
                                (&batch.blk_out, 0),
                                nt,
                                64,
                            );
                        }
                        enc.memory_barrier_with_resources(&[&batch.blk_out]);
                    }
                });
                let mut best = (cur_ms, "tg_cur".to_string());
                println!("  B={nt:2} tg_cur={cur_ms:.3} ms:");
                for fam in ["h4", "u64"] {
                    let mut line = format!("    {fam:4}:");
                    for var in ["r16", "r32", "r64"] {
                        for ng in [32u64, 64, 128] {
                            if var == "r64" && ng == 128 {
                                continue;
                            }
                            let v = format!("{fam}_{var}");
                            let ms = bench_cb(&ctx, 10, |enc| {
                                for desc in &layers {
                                    let args = MoeDownMergeArgs {
                                        k: desc.n_ff_exp,
                                        n: 2048,
                                        top_k: top_k_exp,
                                        dtype: desc.moe_down_dtype,
                                        has_shexp: 1,
                                        _pad: 0,
                                        expert_bytes: desc.moe_down_exp_bytes,
                                    };
                                    moe.encode_down_merge_algsgn_batch(
                                        enc,
                                        &v,
                                        &args,
                                        (&weights, desc.ffn_down_exps_off),
                                        (&batch.moe_mid, 0),
                                        (&batch.exp_ids, 0),
                                        (&batch.exp_w, 0),
                                        (&batch.blk_out, 0),
                                        (&batch.blk_out, 0),
                                        nt,
                                        ng,
                                    );
                                    enc.memory_barrier_with_resources(&[&batch.blk_out]);
                                }
                            });
                            if ms < best.0 {
                                best = (ms, format!("{v}_{ng}"));
                            }
                            if ng == 64 || (var == "r16" && ng == 128) || (var == "r64" && ng == 32)
                            {
                                line.push_str(&format!(" {var}_{ng}={ms:.3}"));
                            }
                        }
                    }
                    println!("{line}");
                }
                println!(
                    "    --> BEST={} ({:.3}, {:+.3})",
                    best.1,
                    best.0,
                    best.0 - cur_ms
                );
            }
        }

        println!("\n--- A/B 3: gdn_qkvz+ba (30L) dispatch order & Q4_K MMA variant ---");
        let gdn_layers: Vec<_> = layer_descs.iter().filter(|d| d.is_recr != 0).collect();
        for nt in [1u32, 2, 3, 4, 8, 32] {
            let ms_qb = bench_cb(&ctx, 10, |enc| {
                for desc in &gdn_layers {
                    bt.encode_mm(
                        enc,
                        &bt.mm_q4_k_f32,
                        false,
                        nt,
                        2048,
                        12_288,
                        (&weights, desc.attn_qkv_gate_off),
                        (&batch.mixed, 0),
                        (&batch.qkvz, 0),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q8_0_f32,
                        false,
                        nt,
                        2048,
                        64,
                        (&weights, desc.ssm_beta_alpha_off),
                        (&batch.mixed, 0),
                        (&batch.ba, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.qkvz, &batch.ba]);
                }
            });
            let ms_bq = bench_cb(&ctx, 10, |enc| {
                for desc in &gdn_layers {
                    bt.encode_mm(
                        enc,
                        &bt.mm_q8_0_f32,
                        false,
                        nt,
                        2048,
                        64,
                        (&weights, desc.ssm_beta_alpha_off),
                        (&batch.mixed, 0),
                        (&batch.ba, 0),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q4_k_f32,
                        false,
                        nt,
                        2048,
                        12_288,
                        (&weights, desc.attn_qkv_gate_off),
                        (&batch.mixed, 0),
                        (&batch.qkvz, 0),
                    );
                    enc.memory_barrier_with_resources(&[&batch.qkvz, &batch.ba]);
                }
            });
            println!(
                "  B={nt:2} qkvz->ba={ms_qb:.3} | ba->qkvz={ms_bq:.3} (delta={:+.3})",
                ms_bq - ms_qb
            );
        }
        return;
    }
    if std::env::var("EVON_AB_4R").as_deref() == Ok("1") {
        println!(
            "\n=== Stage 2C-4R Metal `constant` IQ1 + IQ2_XXS/XS Per-Dtype Sweeps (B=1..32) ==="
        );

        println!("\n--- A/B 1: moe_gu IQ1_S (16L) & IQ1_M (8L) tg vs const ---");
        for (dname, dt_id) in [("IQ1_S", 19u32), ("IQ1_M", 29u32)] {
            let layers: Vec<_> = layer_descs
                .iter()
                .filter(|d| d.moe_gate_dtype == dt_id)
                .collect();
            println!("\n[{dname} ({}L)]", layers.len());
            for nt in [1u32, 2, 3, 4, 8, 32] {
                let (cur_var, cur_ng) = match nt {
                    1 => ("t256", 64u64),
                    2 => ("t256", 32u64),
                    3 => ("t256", 64u64),
                    4 => ("r32", 32u64),
                    8 => ("base", 128u64),
                    _ => ("r32", 64u64),
                };
                let cur_ms = bench_cb(&ctx, 10, |enc| {
                    for desc in &layers {
                        moe.encode_gate_up_silu_t64_ex_batch(
                            enc,
                            cur_var,
                            &MoeGateUpArgs {
                                k: 2048,
                                n_ff: desc.n_ff_exp,
                                top_k: top_k_exp,
                                dtype: desc.moe_gate_dtype,
                                expert_bytes: desc.moe_gate_exp_bytes,
                            },
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            cur_ng,
                        );
                        enc.memory_barrier_with_resources(&[&batch.moe_mid]);
                    }
                });
                let mut best = (cur_ms, format!("tg_{cur_var}_{cur_ng}"));
                let mut line = format!("  B={nt:2} tg={cur_ms:.3} |");
                for var in ["t256", "r16", "r32", "t64"] {
                    for ng in [32u64, 64, 128] {
                        let ms = bench_cb(&ctx, 10, |enc| {
                            for desc in &layers {
                                moe.encode_gate_up_silu_t64_const_batch(
                                    enc,
                                    var,
                                    &MoeGateUpArgs {
                                        k: 2048,
                                        n_ff: desc.n_ff_exp,
                                        top_k: top_k_exp,
                                        dtype: desc.moe_gate_dtype,
                                        expert_bytes: desc.moe_gate_exp_bytes,
                                    },
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.exp_ids, 0),
                                    (&batch.moe_mid, 0),
                                    nt,
                                    ng,
                                );
                                enc.memory_barrier_with_resources(&[&batch.moe_mid]);
                            }
                        });
                        if ms < best.0 {
                            best = (ms, format!("c_{var}_{ng}"));
                        }
                        if ng == 64 || (var == "t64" && ng == 128) || (var == "t256" && ng == 32) {
                            line.push_str(&format!(" {var}_{ng}={ms:.3}"));
                        }
                    }
                }
                println!(
                    "{line}  --> BEST={} ({:.3}, {:+.3})",
                    best.1,
                    best.0,
                    best.0 - cur_ms
                );
            }
        }

        return;
    }
    if std::env::var("EVON_SKIP_SWEEPS").as_deref() == Ok("1") {
        return;
    }

    // Quick MoE occupancy sweep for Step 1 (B=1 and B=8)
    for nt in [1u32, 8u32] {
        print!("MoE GU sweep B={nt}: ");
        for (ng, tp) in [(32u64, 512u64), (64, 256), (128, 128)] {
            let ms = bench_cb(&ctx, 10, |enc| {
                for desc in &layer_descs {
                    moe.encode_gate_up_silu_batch(
                        enc,
                        &MoeGateUpArgs {
                            k: 2048,
                            n_ff: desc.n_ff_exp,
                            top_k: top_k_exp,
                            dtype: desc.moe_gate_dtype,
                            expert_bytes: desc.moe_gate_exp_bytes,
                        },
                        (&weights, desc.ffn_gate_exps_off),
                        (&weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.exp_ids, 0),
                        (&batch.moe_mid, 0),
                        nt,
                        ng,
                        tp,
                    );
                }
            });
            print!("({ng}x{tp})={ms:.3}ms  ");
        }
        println!();
        print!("MoE DN sweep B={nt}: ");
        for (ng, tp) in [(64u64, 256u64), (128, 128), (32, 512)] {
            let ms = bench_cb(&ctx, 10, |enc| {
                for desc in &layer_descs {
                    moe.encode_down_merge_batch(
                        enc,
                        &MoeDownMergeArgs {
                            k: desc.n_ff_exp,
                            n: 2048,
                            top_k: top_k_exp,
                            dtype: desc.moe_down_dtype,
                            has_shexp: 1,
                            _pad: 0,
                            expert_bytes: desc.moe_down_exp_bytes,
                        },
                        (&weights, desc.ffn_down_exps_off),
                        (&batch.moe_mid, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                        nt,
                        ng,
                        tp,
                    );
                }
            });
            print!("({ng}x{tp})={ms:.3}ms  ");
        }
        println!();
    }

    // === Stage 2C-4E A/B microbenchmarks ===
    println!("\n=== Stage 2C-4E A/B: IQ1 tg_lut vs const-cache LUT (40L routed) ===");
    for nt in [1u32, 2u32, 3u32, 8u32] {
        let (gu_ng, gu_tpg) = if nt == 1 { (128u64, 128u64) } else { (64, 256) };
        let ms_tg = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                moe.encode_gate_up_silu_routed_batch(
                    enc,
                    &MoeGateUpRoutedArgs {
                        k: 2048,
                        n_ff: desc.n_ff_exp,
                        top_k: top_k_exp,
                        dtype: desc.moe_gate_dtype,
                        n_expert,
                        _pad0: 0,
                        expert_bytes: desc.moe_gate_exp_bytes,
                    },
                    (&weights, desc.ffn_gate_exps_off),
                    (&weights, desc.ffn_up_exps_off),
                    (&batch.mixed, 0),
                    (&batch.router_logits, 0),
                    (&batch.exp_ids, 0),
                    (&batch.exp_w, 0),
                    (&batch.moe_mid, 0),
                    nt,
                    gu_ng,
                    gu_tpg,
                );
            }
        });
        let ms_cst = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                let args = MoeGateUpRoutedArgs {
                    k: 2048,
                    n_ff: desc.n_ff_exp,
                    top_k: top_k_exp,
                    dtype: desc.moe_gate_dtype,
                    n_expert,
                    _pad0: 0,
                    expert_bytes: desc.moe_gate_exp_bytes,
                };
                if matches!(desc.moe_gate_dtype, 19 | 29) {
                    moe.encode_gate_up_silu_const_batch(
                        enc,
                        &args,
                        (&weights, desc.ffn_gate_exps_off),
                        (&weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.moe_mid, 0),
                        nt,
                        gu_ng,
                        gu_tpg,
                    );
                } else {
                    moe.encode_gate_up_silu_routed_batch(
                        enc,
                        &args,
                        (&weights, desc.ffn_gate_exps_off),
                        (&weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.moe_mid, 0),
                        nt,
                        gu_ng,
                        gu_tpg,
                    );
                }
            }
        });
        println!("  B={nt}: tg_lut={ms_tg:.3}ms | const_lut={ms_cst:.3}ms");
    }

    println!("\n=== Stage 2C-4E A/B: B=2,3,4 tiled GEMMs & hc_down vs old ===");
    for nt in [2u32, 3u32, 4u32] {
        // gdn_qkvz (30x Q4_K 2048->12288)
        let mm_args = EvbMmArgs {
            n_tok: nt,
            k: 2048,
            n: 12_288,
            _pad: 0,
        };
        let (old_q4_pso, old_q4_gx) = match nt {
            2 => (&bt.mm_q4_k_nr2_b2, 12_288u64.div_ceil(4)),
            3 => (&bt.mm_q4_k_nr2_b3, 12_288u64.div_ceil(4)),
            _ => (&bt.mm_q4_k_mma_b8, 12_288u64.div_ceil(64)),
        };
        let q4_old = bench_cb(&ctx, 10, |enc| {
            for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                enc.set_compute_pipeline_state(old_q4_pso);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbMmArgs>() as u64,
                    (&mm_args as *const EvbMmArgs).cast(),
                );
                enc.set_buffer(1, Some(&weights), desc.attn_qkv_gate_off);
                enc.set_buffer(2, Some(&batch.mixed), 0);
                enc.set_buffer(3, Some(&batch.qkvz), 0);
                enc.dispatch_thread_groups(MTLSize::new(old_q4_gx, 1, 1), MTLSize::new(128, 1, 1));
            }
        });
        let q4_new = bench_cb(&ctx, 10, |enc| {
            for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                bt.encode_mm(
                    enc,
                    &bt.mm_q4_k_f32,
                    false,
                    nt,
                    2048,
                    12_288,
                    (&weights, desc.attn_qkv_gate_off),
                    (&batch.mixed, 0),
                    (&batch.qkvz, 0),
                );
            }
        });
        // head (1x Q5_K 2048->248320)
        let hm_args = EvbMmArgs {
            n_tok: nt,
            k: 2048,
            n: 248_320,
            _pad: 0,
        };
        let (old_q5_pso, old_q5_gx) = match nt {
            2 => (&bt.mm_q5_k_nr2_b2, 248_320u64.div_ceil(4)),
            3 => (&bt.mm_q5_k_nr2_b3, 248_320u64.div_ceil(4)),
            _ => (&bt.mm_q5_k_mma_b8, 248_320u64.div_ceil(64)),
        };
        let q5_old = bench_cb(&ctx, 10, |enc| {
            enc.set_compute_pipeline_state(old_q5_pso);
            enc.set_bytes(
                0,
                std::mem::size_of::<EvbMmArgs>() as u64,
                (&hm_args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(&weights), head.output_weight_off);
            enc.set_buffer(2, Some(&batch.mixed), 0);
            enc.set_buffer(3, Some(&batch.logits_batch), 0);
            enc.dispatch_thread_groups(MTLSize::new(old_q5_gx, 1, 1), MTLSize::new(128, 1, 1));
        });
        let q5_new = bench_cb(&ctx, 10, |enc| {
            bt.encode_mm(
                enc,
                &bt.mm_q5_k_f32,
                true,
                nt,
                2048,
                248_320,
                (&weights, head.output_weight_off),
                (&batch.mixed, 0),
                (&batch.logits_batch, 0),
            );
        });
        // hc_down (80x Q8_0 8192->260)
        let hc_args = EvbHcDownArgs {
            n_tok: nt,
            hc_dim: 8192,
            n_lo: 256,
            hc_mult: 4,
            has_inject: 1,
            inv_hc: 0.25,
            _pad0: 0,
            _pad1: 0,
        };
        let (old_hc_pso, old_hc_gx, old_hc_tpg) = match nt {
            2 => (&bt.hc_down_q8_0_b2, 260u64, 256u64),
            3 => (&bt.hc_down_q8_0_b3, 260u64, 256u64),
            _ => (&bt.hc_down_q8_0_b8, 260u64.div_ceil(8), 128u64),
        };
        let hc_old = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                for &off in &[desc.hc_attn_down_off, desc.hc_ffn_down_off] {
                    enc.set_compute_pipeline_state(old_hc_pso);
                    enc.set_bytes(
                        0,
                        std::mem::size_of::<EvbHcDownArgs>() as u64,
                        (&hc_args as *const EvbHcDownArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&weights), off);
                    enc.set_buffer(2, Some(&batch.xn), 0);
                    enc.set_buffer(3, Some(&batch.lo), 0);
                    enc.set_buffer(4, Some(&batch.inj), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(old_hc_gx, 1, 1),
                        MTLSize::new(old_hc_tpg, 1, 1),
                    );
                }
            }
        });
        let hc_new = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                for &off in &[desc.hc_attn_down_off, desc.hc_ffn_down_off] {
                    bt.encode_hc_down_batch(
                        enc,
                        false,
                        &hc_args,
                        (&weights, off),
                        (&batch.xn, 0),
                        (&batch.lo, 0),
                        (&batch.inj, 0),
                    );
                }
            }
        });
        println!(
            "  B={nt}: Q4_K old={q4_old:.3}ms tile={q4_new:.3}ms | Q5_K head old={q5_old:.3}ms tile={q5_new:.3}ms | hc_down old={hc_old:.3}ms tile={hc_new:.3}ms"
        );
    }

    println!("\n=== Stage 2C-4E A/B: B=32 MoE GU grouped vs direct ===");
    let nt32 = 32u32;
    let direct_32 = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            moe.encode_gate_up_silu_batch(
                enc,
                &MoeGateUpArgs {
                    k: 2048,
                    n_ff: desc.n_ff_exp,
                    top_k: top_k_exp,
                    dtype: desc.moe_gate_dtype,
                    expert_bytes: desc.moe_gate_exp_bytes,
                },
                (&weights, desc.ffn_gate_exps_off),
                (&weights, desc.ffn_up_exps_off),
                (&batch.mixed, 0),
                (&batch.exp_ids, 0),
                (&batch.moe_mid, 0),
                nt32,
                32,
                512,
            );
        }
    });
    print!("  B=32: direct(32x512)={direct_32:.3}ms");
    for (ng, tp) in [(64u64, 128u64), (128, 128), (128, 256), (256, 128)] {
        let g_ms = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                moe.encode_moe_group_sort(
                    enc,
                    &MoeGroupSortArgs {
                        n_tok: nt32,
                        top_k: top_k_exp,
                        n_expert,
                        _pad: 0,
                    },
                    (&batch.exp_ids, 0),
                    (&batch.moe_grp, 0),
                );
                enc.memory_barrier_with_resources(&[&batch.moe_grp]);
                moe.encode_gate_up_silu_grouped_batch(
                    enc,
                    &MoeGateUpArgs {
                        k: 2048,
                        n_ff: desc.n_ff_exp,
                        top_k: top_k_exp,
                        dtype: desc.moe_gate_dtype,
                        expert_bytes: desc.moe_gate_exp_bytes,
                    },
                    (&weights, desc.ffn_gate_exps_off),
                    (&weights, desc.ffn_up_exps_off),
                    (&batch.mixed, 0),
                    (&batch.moe_grp, 0),
                    (&batch.moe_mid, 0),
                    ng,
                    tp,
                );
            }
        });
        print!(" | grp({ng}x{tp})={g_ms:.3}ms");
    }
    println!();

    println!("\n=== Stage 2C-4E A/B: GDN conv+ssm fused vs split (30L) ===");
    let conv_snap_stride = (batch.n_gdn * 3 * 8192) as u32;
    let ssm_snap_stride = (batch.n_gdn * 32 * 16_384) as u32;
    for nt in [1u32, 2u32, 3u32, 8u32, 32u32] {
        let split_ms = bench_cb(&ctx, 10, |enc| {
            for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                let cv_bytes = u64::from(desc.gdn_slot * 3 * 8192) * 4;
                let st_bytes = u64::from(desc.gdn_slot * 32 * 16_384) * 4;
                bt.encode_gdn_conv_batch(
                    enc,
                    &EvbGdnConvArgs {
                        n_tok: nt,
                        conv_dim: 8192,
                        qkvz_stride: 12_288,
                        n_snaps: 0,
                        snap_stride: conv_snap_stride,
                        layer_conv_off: desc.gdn_slot * 3 * 8192,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (&batch.qkvz, 0),
                    (&state.conv_a, cv_bytes),
                    (&state.conv_b, cv_bytes),
                    (&weights, desc.ssm_conv1d_off),
                    (&batch.qkv_conv, 0),
                    (&batch.conv_snap, 0),
                );
                enc.memory_barrier_with_resources(&[&batch.qkv_conv]);
                bt.encode_gdn_ssm_batch(
                    enc,
                    &EvbGdnSsmArgs {
                        n_tok: nt,
                        n_k_heads: 16,
                        n_v_heads: 32,
                        head_dim: 128,
                        n_snaps: 0,
                        snap_stride: ssm_snap_stride,
                        layer_ssm_off: desc.gdn_slot * 32 * 16_384,
                        eps: rms_eps,
                    },
                    (&batch.qkv_conv, 0),
                    (&batch.ba, 0),
                    (&weights, desc.ssm_dt_off),
                    (&weights, desc.ssm_a_off),
                    (&state.ssm_state, st_bytes),
                    (&batch.gdn_out, 0),
                    (&batch.y_sq_part, 0),
                    (&batch.ssm_snap, 0),
                );
            }
        });
        let fused_ms = bench_cb(&ctx, 10, |enc| {
            for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                let cv_bytes = u64::from(desc.gdn_slot * 3 * 8192) * 4;
                let st_bytes = u64::from(desc.gdn_slot * 32 * 16_384) * 4;
                bt.encode_gdn_conv_ssm_batch(
                    enc,
                    &EvbGdnConvSsmArgs {
                        n_tok: nt,
                        n_k_heads: 16,
                        n_v_heads: 32,
                        head_dim: 128,
                        qkvz_stride: 12_288,
                        n_snaps: 0,
                        conv_snap_stride,
                        ssm_snap_stride,
                        layer_conv_off: desc.gdn_slot * 3 * 8192,
                        layer_ssm_off: desc.gdn_slot * 32 * 16_384,
                        eps: rms_eps,
                        _pad0: 0,
                    },
                    (&batch.qkvz, 0),
                    (&batch.ba, 0),
                    (&state.conv_a, cv_bytes),
                    (&state.conv_b, cv_bytes),
                    (&weights, desc.ssm_conv1d_off),
                    (&weights, desc.ssm_dt_off),
                    (&weights, desc.ssm_a_off),
                    (&state.ssm_state, st_bytes),
                    (&batch.gdn_out, 0),
                    (&batch.y_sq_part, 0),
                    (&batch.conv_snap, 0),
                    (&batch.ssm_snap, 0),
                );
            }
        });
        println!("  B={nt}: split={split_ms:.3}ms | fused={fused_ms:.3}ms");
    }

    // === Stage 2C-4F A/B microbenchmarks ===
    println!("\n=== Stage 2C-4F A/B: gdn_evdn_ssm_out_q4_k vs split (30L) ===");
    for nt in [1u32, 2u32, 3u32] {
        let split_ms = bench_cb(&ctx, 10, |enc| {
            for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                bt.encode_gdn_evdn_batch(
                    enc,
                    &EvbGdnEvdnArgs {
                        n_tok: nt,
                        qkvz_stride: 12_288,
                        eps: rms_eps,
                        _pad: 0,
                    },
                    (&batch.gdn_out, 0),
                    (&batch.y_sq_part, 0),
                    (&batch.qkvz, 0),
                    (&weights, desc.ssm_norm_off),
                    (&batch.gdn_out, 0),
                );
                enc.memory_barrier_with_resources(&[&batch.gdn_out]);
                bt.encode_mm(
                    enc,
                    &bt.mm_q4_k_f32,
                    false,
                    nt,
                    4096,
                    2048,
                    (&weights, desc.ssm_out_off),
                    (&batch.gdn_out, 0),
                    (&batch.blk_out, 0),
                );
            }
        });
        let fused_ms = bench_cb(&ctx, 10, |enc| {
            for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                bt.encode_gdn_evdn_ssm_out_q4_k(
                    enc,
                    &EvbGdnEvdnSsmOutArgs {
                        n_tok: nt,
                        k: 4096,
                        n: 2048,
                        qkvz_stride: 12_288,
                        eps: rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                    (&weights, desc.ssm_out_off),
                    (&batch.gdn_out, 0),
                    (&batch.y_sq_part, 0),
                    (&batch.qkvz, 0),
                    (&weights, desc.ssm_norm_off),
                    (&batch.blk_out, 0),
                );
            }
        });
        println!("  B={nt}: split={split_ms:.3}ms | fused={fused_ms:.3}ms");
    }

    println!("\n=== Stage 2C-4F A/B: B=32 MMA64 hw-transpose vs old MMA32 ===");
    let nt32 = 32u32;
    let q4_old = bench_cb(&ctx, 10, |enc| {
        let a = EvbMmArgs {
            n_tok: nt32,
            k: 2048,
            n: 12_288,
            _pad: 0,
        };
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            enc.set_compute_pipeline_state(&bt.mm_q4_k_mma_b32);
            enc.set_bytes(
                0,
                std::mem::size_of::<EvbMmArgs>() as u64,
                (&a as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(&weights), desc.attn_qkv_gate_off);
            enc.set_buffer(2, Some(&batch.mixed), 0);
            enc.set_buffer(3, Some(&batch.qkvz), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(12_288u64.div_ceil(32), 1, 1),
                MTLSize::new(128, 1, 1),
            );
        }
    });
    let q4_new = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            bt.encode_mm(
                enc,
                &bt.mm_q4_k_f32,
                false,
                nt32,
                2048,
                12_288,
                (&weights, desc.attn_qkv_gate_off),
                (&batch.mixed, 0),
                (&batch.qkvz, 0),
            );
        }
    });
    let q5_old = bench_cb(&ctx, 10, |enc| {
        let a = EvbMmArgs {
            n_tok: nt32,
            k: 2048,
            n: 8192,
            _pad: 0,
        };
        for q in &qsa_layers {
            enc.set_compute_pipeline_state(&bt.mm_q5_k_mma_b32);
            enc.set_bytes(
                0,
                std::mem::size_of::<EvbMmArgs>() as u64,
                (&a as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(&weights), q.attn_q_off);
            enc.set_buffer(2, Some(&batch.mixed), 0);
            enc.set_buffer(3, Some(&batch.q_full), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(8192u64.div_ceil(32), 1, 1),
                MTLSize::new(128, 1, 1),
            );
        }
    });
    let q5_new = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            bt.encode_mm(
                enc,
                &bt.mm_q5_k_f32,
                true,
                nt32,
                2048,
                8192,
                (&weights, q.attn_q_off),
                (&batch.mixed, 0),
                (&batch.q_full, 0),
            );
        }
    });
    let bf_old = bench_cb(&ctx, 10, |enc| {
        let a = EvbMmArgs {
            n_tok: nt32,
            k: 2048,
            n: 512,
            _pad: 0,
        };
        for q in &qsa_layers {
            enc.set_compute_pipeline_state(&bt.mm_bf16_f32);
            enc.set_bytes(
                0,
                std::mem::size_of::<EvbMmArgs>() as u64,
                (&a as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(&weights), q.idx_q_off);
            enc.set_buffer(2, Some(&batch.mixed), 0);
            enc.set_buffer(3, Some(&batch.idx_q_raw), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(512u64.div_ceil(4), 32u64.div_ceil(8), 1),
                MTLSize::new(128, 1, 1),
            );
        }
    });
    let bf_new = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            bt.encode_mm(
                enc,
                &bt.mm_bf16_f32,
                false,
                nt32,
                2048,
                512,
                (&weights, q.idx_q_off),
                (&batch.mixed, 0),
                (&batch.idx_q_raw, 0),
            );
        }
    });
    println!("  Q4_K gdn_qkvz (30x): old={q4_old:.3}ms | mma64={q4_new:.3}ms");
    println!("  Q5_K qsa_q    (10x): old={q5_old:.3}ms | mma64={q5_new:.3}ms");
    println!("  BF16 idx_q    (10x): old={bf_old:.3}ms | mma64={bf_new:.3}ms");

    println!("\n=== Stage 2C-4F A/B: MoE DN 16-row single-barrier n_tgs sweep (tpg=128) ===");
    for nt in [1u32, 8u32, 32u32] {
        print!("  B={nt}: ");
        for ng in [32u64, 64u64, 128u64] {
            let ms = bench_cb(&ctx, 10, |enc| {
                for desc in &layer_descs {
                    moe.encode_down_merge_batch(
                        enc,
                        &MoeDownMergeArgs {
                            k: desc.n_ff_exp,
                            n: 2048,
                            top_k: top_k_exp,
                            dtype: desc.moe_down_dtype,
                            has_shexp: 1,
                            _pad: 0,
                            expert_bytes: desc.moe_down_exp_bytes,
                        },
                        (&weights, desc.ffn_down_exps_off),
                        (&batch.moe_mid, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                        nt,
                        ng,
                        128,
                    );
                }
            });
            print!("({ng}x128)={ms:.3}ms  ");
        }
        println!();
    }

    println!("\n=== Stage 2C-4F A/B: QSA n_splits & selvec at p4096 ===");
    let n_top_pool = top_k_budget / kpool;
    let kv_layer_bytes = 2u64 * (state.max_ctx as u64) * state.kv_elem_bytes;
    for sp in [1u32, 16u32] {
        let ms = bench_cb(&ctx, 10, |enc| {
            for q in &qsa_layers {
                let qs = q.qsa_slot as u64;
                qsa_ple.encode_qsa_gqa_grouped(
                    enc,
                    &QsaAttnBatchArgs {
                        max_ctx: state.max_ctx as u32,
                        n_head: 16,
                        n_head_kv: 2,
                        head_dim: 256,
                        seq_pos0: 4096,
                        kpool,
                        n_top_pool,
                        n_tok: 32,
                        n_splits: sp,
                        kv_mode: state.kv_mode as u32,
                        kq_scale: 1.0 / 16.0,
                        q_stride: 4096,
                        sel_stride: 2080,
                        part_o_stride: 65_536,
                        part_ml_stride: 512,
                        _pad0: 0,
                    },
                    (&batch.q, 0),
                    (&batch.gate, 0),
                    (&state.kv_k, qs * kv_layer_bytes),
                    (&state.kv_v, qs * kv_layer_bytes),
                    (&batch.sel_idxs, 0),
                    (&batch.part_o, 0),
                    (&batch.part_ml, 0),
                    (&batch.attn_gated, 0),
                );
            }
        });
        println!(
            "  b32_p4096 gqa_grouped n_splits={sp:2}: {ms:.3}ms (helper={})",
            qsa_grouped_n_splits(32, 2080)
        );
    }
    let sel_1tg = bench_cb(&ctx, 10, |enc| {
        for _ in &qsa_layers {
            qsa_ple.encode_qsa_selvec_1tg(
                enc,
                &QsaSelBatchArgs {
                    seq_pos0: 4096,
                    kpool,
                    n_top_pool,
                    n_tok: 1,
                    score_stride: batch.n_pools_max as u32,
                    sel_stride: 2080,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&batch.idx_scores, 0),
                (&batch.sel_idxs, 0),
            );
        }
    });
    let sel_32tg = bench_cb(&ctx, 10, |enc| {
        for _ in &qsa_layers {
            qsa_ple.encode_qsa_selvec(
                enc,
                &QsaSelArgs {
                    seq_pos: 4096,
                    kpool,
                    n_top_pool,
                    n_sel_padded: 2080,
                },
                (&batch.idx_scores, 0),
                (&batch.sel_idxs, 0),
                (&batch.sel_state, 0),
            );
            enc.memory_barrier_with_resources(&[&batch.sel_state, &batch.sel_idxs]);
        }
    });
    println!("  b1_p4096 selvec (10x): 1tg={sel_1tg:.3}ms | 32tg={sel_32tg:.3}ms");

    // === Stage 2C-4G A/B microbenchmarks ===
    println!("\n=== Stage 2C-4G A/B 1: FP16->FP32 hw-transpose MMA vs FP32 MMA ===");
    let run_mm = |enc: &metal::ComputeCommandEncoderRef,
                  pso: &metal::ComputePipelineState,
                  nt: u32,
                  k: u32,
                  n: u32,
                  w_off: u64,
                  x_buf: &metal::Buffer,
                  y_buf: &metal::Buffer,
                  gx: u64,
                  tpg: u64| {
        let a = EvbMmArgs {
            n_tok: nt,
            k,
            n,
            _pad: 0,
        };
        enc.set_compute_pipeline_state(pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<EvbMmArgs>() as u64,
            (&a as *const EvbMmArgs).cast(),
        );
        enc.set_buffer(1, Some(&weights), w_off);
        enc.set_buffer(2, Some(x_buf), 0);
        enc.set_buffer(3, Some(y_buf), 0);
        enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(tpg, 1, 1));
    };
    let gdn_qkvz_f32 = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma_b32,
                32,
                2048,
                12_288,
                desc.attn_qkv_gate_off,
                &batch.mixed,
                &batch.qkvz,
                12_288u64.div_ceil(32),
                128,
            );
        }
    });
    let gdn_qkvz_f16 = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma64_f16_b32,
                32,
                2048,
                12_288,
                desc.attn_qkv_gate_off,
                &batch.mixed,
                &batch.qkvz,
                12_288u64.div_ceil(64),
                256,
            );
        }
    });
    let gdn_out_f32 = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma_b32,
                32,
                4096,
                2048,
                desc.ssm_out_off,
                &batch.gdn_out,
                &batch.blk_out,
                2048u64.div_ceil(32),
                128,
            );
        }
    });
    let gdn_out_f16 = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma64_f16_b32,
                32,
                4096,
                2048,
                desc.ssm_out_off,
                &batch.gdn_out,
                &batch.blk_out,
                2048u64.div_ceil(64),
                256,
            );
        }
    });
    let qsa_q_f32 = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            run_mm(
                enc,
                &bt.mm_q5_k_mma_b32,
                32,
                2048,
                8192,
                q.attn_q_off,
                &batch.mixed,
                &batch.q_full,
                8192u64.div_ceil(32),
                128,
            );
        }
    });
    let qsa_q_f16 = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            run_mm(
                enc,
                &bt.mm_q5_k_mma64_f16_b32,
                32,
                2048,
                8192,
                q.attn_q_off,
                &batch.mixed,
                &batch.q_full,
                8192u64.div_ceil(64),
                256,
            );
        }
    });
    let qsa_out_f32 = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            run_mm(
                enc,
                &bt.mm_q5_k_mma_b32,
                32,
                4096,
                2048,
                q.attn_out_off,
                &batch.attn_gated,
                &batch.blk_out,
                2048u64.div_ceil(32),
                128,
            );
        }
    });
    let qsa_out_f16 = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            run_mm(
                enc,
                &bt.mm_q5_k_mma64_f16_b32,
                32,
                4096,
                2048,
                q.attn_out_off,
                &batch.attn_gated,
                &batch.blk_out,
                2048u64.div_ceil(64),
                256,
            );
        }
    });
    let hc_dn_args = EvbHcDownArgs {
        n_tok: 32,
        hc_dim: 8192,
        n_lo: 256,
        hc_mult: 4,
        has_inject: 1,
        inv_hc: 0.25,
        _pad0: 0,
        _pad1: 0,
    };
    let hc_dn_f32 = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            for &off in &[desc.hc_attn_down_off, desc.hc_ffn_down_off] {
                enc.set_compute_pipeline_state(&bt.hc_down_q8_0_b32);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbHcDownArgs>() as u64,
                    (&hc_dn_args as *const EvbHcDownArgs).cast(),
                );
                enc.set_buffer(1, Some(&weights), off);
                enc.set_buffer(2, Some(&batch.xn), 0);
                enc.set_buffer(3, Some(&batch.lo), 0);
                enc.set_buffer(4, Some(&batch.inj), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(260u64.div_ceil(8), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }
    });
    let hc_dn_f16 = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            for &off in &[desc.hc_attn_down_off, desc.hc_ffn_down_off] {
                enc.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_f16_b32);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbHcDownArgs>() as u64,
                    (&hc_dn_args as *const EvbHcDownArgs).cast(),
                );
                enc.set_buffer(1, Some(&weights), off);
                enc.set_buffer(2, Some(&batch.xn), 0);
                enc.set_buffer(3, Some(&batch.lo), 0);
                enc.set_buffer(4, Some(&batch.inj), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(260u64.div_ceil(8), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }
    });
    let hc_up_args = EvbHcUpArgs {
        n_tok: 32,
        n_embd: 2048,
        hc_mult: 4,
        hc_lr: 256,
        inv_hc: 0.25,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let hc_up_f32 = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            for &off in &[desc.hc_attn_up_off, desc.hc_ffn_up_off] {
                enc.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma_b32);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbHcUpArgs>() as u64,
                    (&hc_up_args as *const EvbHcUpArgs).cast(),
                );
                enc.set_buffer(1, Some(&weights), off);
                enc.set_buffer(2, Some(&batch.lo), 0);
                enc.set_buffer(3, Some(&batch.xn), 0);
                enc.set_buffer(4, Some(&batch.mixed), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(2048u64.div_ceil(32), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }
    });
    let hc_up_f16 = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            for &off in &[desc.hc_attn_up_off, desc.hc_ffn_up_off] {
                enc.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma_f16_b32);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbHcUpArgs>() as u64,
                    (&hc_up_args as *const EvbHcUpArgs).cast(),
                );
                enc.set_buffer(1, Some(&weights), off);
                enc.set_buffer(2, Some(&batch.lo), 0);
                enc.set_buffer(3, Some(&batch.xn), 0);
                enc.set_buffer(4, Some(&batch.mixed), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(2048u64.div_ceil(32), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }
    });
    let rs_args32 = EvbRouterShexpArgs {
        n_tok: 32,
        n_embd: 2048,
        n_expert,
        n_ff_shexp: 512,
    };
    let rs_gx = u64::from(n_expert.div_ceil(16) + 512u32.div_ceil(16));
    let rs_f32 = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            enc.set_compute_pipeline_state(&bt.ffn_router_shexp_mma_b32);
            enc.set_bytes(
                0,
                std::mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&rs_args32 as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(&weights), desc.ffn_gate_inp_off);
            enc.set_buffer(2, Some(&weights), desc.ffn_gate_inp_shexp_off);
            enc.set_buffer(3, Some(&weights), desc.ffn_gate_shexp_off);
            enc.set_buffer(4, Some(&weights), desc.ffn_up_shexp_off);
            enc.set_buffer(5, Some(&batch.mixed), 0);
            enc.set_buffer(6, Some(&batch.router_logits), 0);
            enc.set_buffer(7, Some(&batch.shexp_gate), 0);
            enc.set_buffer(8, Some(&batch.shexp_mid), 0);
            enc.dispatch_thread_groups(MTLSize::new(rs_gx, 1, 1), MTLSize::new(128, 1, 1));
        }
    });
    let rs_f16 = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            enc.set_compute_pipeline_state(&bt.ffn_router_shexp_mma_f16_b32);
            enc.set_bytes(
                0,
                std::mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&rs_args32 as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(&weights), desc.ffn_gate_inp_off);
            enc.set_buffer(2, Some(&weights), desc.ffn_gate_inp_shexp_off);
            enc.set_buffer(3, Some(&weights), desc.ffn_gate_shexp_off);
            enc.set_buffer(4, Some(&weights), desc.ffn_up_shexp_off);
            enc.set_buffer(5, Some(&batch.mixed), 0);
            enc.set_buffer(6, Some(&batch.router_logits), 0);
            enc.set_buffer(7, Some(&batch.shexp_gate), 0);
            enc.set_buffer(8, Some(&batch.shexp_mid), 0);
            enc.dispatch_thread_groups(MTLSize::new(rs_gx, 1, 1), MTLSize::new(128, 1, 1));
        }
    });
    let sd_f32 = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            enc.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_mma_b32);
            enc.set_bytes(
                0,
                std::mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&rs_args32 as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(&weights), desc.ffn_down_shexp_off);
            enc.set_buffer(2, Some(&batch.shexp_mid), 0);
            enc.set_buffer(3, Some(&batch.shexp_gate), 0);
            enc.set_buffer(4, Some(&batch.blk_out), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(2048u64.div_ceil(32), 1, 1),
                MTLSize::new(128, 1, 1),
            );
        }
    });
    let sd_f16 = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            enc.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_mma_f16_b32);
            enc.set_bytes(
                0,
                std::mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&rs_args32 as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(&weights), desc.ffn_down_shexp_off);
            enc.set_buffer(2, Some(&batch.shexp_mid), 0);
            enc.set_buffer(3, Some(&batch.shexp_gate), 0);
            enc.set_buffer(4, Some(&batch.blk_out), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(2048u64.div_ceil(32), 1, 1),
                MTLSize::new(128, 1, 1),
            );
        }
    });
    let b8_q4_f32 = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma_b8,
                8,
                2048,
                12_288,
                desc.attn_qkv_gate_off,
                &batch.mixed,
                &batch.qkvz,
                12_288u64.div_ceil(64),
                128,
            );
        }
    });
    let b8_q4_f16 = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma_f16_b8,
                8,
                2048,
                12_288,
                desc.attn_qkv_gate_off,
                &batch.mixed,
                &batch.qkvz,
                12_288u64.div_ceil(64),
                128,
            );
        }
    });
    let b8_q5_f32 = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            run_mm(
                enc,
                &bt.mm_q5_k_mma_b8,
                8,
                2048,
                8192,
                q.attn_q_off,
                &batch.mixed,
                &batch.q_full,
                8192u64.div_ceil(64),
                128,
            );
        }
    });
    let b8_q5_f16 = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            run_mm(
                enc,
                &bt.mm_q5_k_mma_f16_b8,
                8,
                2048,
                8192,
                q.attn_q_off,
                &batch.mixed,
                &batch.q_full,
                8192u64.div_ceil(64),
                128,
            );
        }
    });
    println!("  B=32 gdn_qkvz (30x Q4_K): f32={gdn_qkvz_f32:.3}ms | f16={gdn_qkvz_f16:.3}ms");
    println!("  B=32 gdn_out  (30x Q4_K): f32={gdn_out_f32:.3}ms | f16={gdn_out_f16:.3}ms");
    println!("  B=32 qsa_q    (10x Q5_K): f32={qsa_q_f32:.3}ms | f16={qsa_q_f16:.3}ms");
    println!("  B=32 qsa_out  (10x Q5_K): f32={qsa_out_f32:.3}ms | f16={qsa_out_f16:.3}ms");
    println!("  B=32 hc_down  (80x Q8_0): f32={hc_dn_f32:.3}ms | f16={hc_dn_f16:.3}ms");
    println!("  B=32 hc_up    (80x Q4_K): f32={hc_up_f32:.3}ms | f16={hc_up_f16:.3}ms");
    println!("  B=32 router+sh(40x Q8_0): f32={rs_f32:.3}ms | f16={rs_f16:.3}ms");
    println!("  B=32 shexp_dn (40x Q8_0): f32={sd_f32:.3}ms | f16={sd_f16:.3}ms");
    println!("  B=8  gdn_qkvz (30x Q4_K): f32={b8_q4_f32:.3}ms | f16={b8_q4_f16:.3}ms");
    println!("  B=8  qsa_q    (10x Q5_K): f32={b8_q5_f32:.3}ms | f16={b8_q5_f16:.3}ms");

    println!("\n=== Stage 2C-4G A/B 2: MoE GU per-dtype breakdown & 1D persistent sweep ===");
    for &nt in &[1u32, 8u32, 32u32] {
        let (old_ng, old_tpg) = match nt {
            1 => (128u64, 128u64),
            8 => (64, 256),
            _ => (32, 512),
        };
        let mut by_dt = [0.0f64; 3];
        for (idx, &dt) in [16u32, 19u32, 29u32].iter().enumerate() {
            by_dt[idx] = bench_cb(&ctx, 10, |enc| {
                for desc in layer_descs.iter().filter(|d| d.moe_gate_dtype == dt) {
                    moe.encode_gate_up_silu_batch(
                        enc,
                        &MoeGateUpArgs {
                            k: 2048,
                            n_ff: desc.n_ff_exp,
                            top_k: top_k_exp,
                            dtype: dt,
                            expert_bytes: desc.moe_gate_exp_bytes,
                        },
                        (&weights, desc.ffn_gate_exps_off),
                        (&weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.exp_ids, 0),
                        (&batch.moe_mid, 0),
                        nt,
                        old_ng,
                        old_tpg,
                    );
                }
            });
        }
        let b_dt = |dt: u32| -> u64 {
            layer_descs
                .iter()
                .filter(|d| d.moe_gate_dtype == dt)
                .map(|d| d.moe_gate_exp_bytes * 2 * 8 * u64::from(nt))
                .sum()
        };
        println!(
            "  B={nt:2} old2D({old_ng}x{old_tpg}): IQ2_XXS(16L)={:.3}ms({:.1}GB/s) IQ1_S(16L)={:.3}ms({:.1}GB/s) IQ1_M(8L)={:.3}ms({:.1}GB/s) sum={:.3}ms",
            by_dt[0], (b_dt(16) as f64) / (by_dt[0] * 1e6),
            by_dt[1], (b_dt(19) as f64) / (by_dt[1] * 1e6),
            by_dt[2], (b_dt(29) as f64) / (by_dt[2] * 1e6),
            by_dt[0] + by_dt[1] + by_dt[2],
        );
    }
    for &nt in &[1u32, 2u32, 3u32, 8u32, 32u32] {
        let (old_ng, old_tpg) = match nt {
            1 => (128u64, 128u64),
            2..=8 => (64, 256),
            _ => (32, 512),
        };
        let old_ms = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                moe.encode_gate_up_silu_batch(
                    enc,
                    &MoeGateUpArgs {
                        k: 2048,
                        n_ff: desc.n_ff_exp,
                        top_k: top_k_exp,
                        dtype: desc.moe_gate_dtype,
                        expert_bytes: desc.moe_gate_exp_bytes,
                    },
                    (&weights, desc.ffn_gate_exps_off),
                    (&weights, desc.ffn_up_exps_off),
                    (&batch.mixed, 0),
                    (&batch.exp_ids, 0),
                    (&batch.moe_mid, 0),
                    nt,
                    old_ng,
                    old_tpg,
                );
            }
        });
        print!("  B={nt:2}: old2D={old_ms:.3}ms");
        for &use_h4 in &[false, true] {
            let tag = if use_h4 { "h4" } else { "f32" };
            let mut best = (f64::INFINITY, 0u64, 0u64);
            for &(ng, tpg) in &[
                (76u64, 128u64),
                (114, 128),
                (152, 128),
                (190, 128),
                (228, 128),
                (152, 256),
            ] {
                let ms = bench_cb(&ctx, 8, |enc| {
                    for desc in &layer_descs {
                        moe.encode_gate_up_silu_p1d_batch(
                            enc,
                            desc.moe_gate_dtype,
                            use_h4,
                            &MoeGateUpP1dArgs {
                                k: 2048,
                                n_ff: desc.n_ff_exp,
                                top_k: top_k_exp,
                                n_tok: nt,
                                expert_bytes: desc.moe_gate_exp_bytes,
                            },
                            (&weights, desc.ffn_gate_exps_off),
                            (&weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            ng,
                            tpg,
                        );
                    }
                });
                if ms < best.0 {
                    best = (ms, ng, tpg);
                }
            }
            print!(" | p1d_{tag}({}x{})={:.3}ms", best.1, best.2, best.0);
        }
        println!();
    }

    println!("\n=== Stage 2C-4G A/B 3: B=2,3 True NR0=2 Q4_K & Q5_K ===");
    for &nt in &[2u32, 3u32] {
        let (q4_old, q4_new, q5_old, q5_new) = if nt == 2 {
            (
                &bt.mm_q4_k_nr2_b2,
                &bt.mm_q4_k_nr2_true_b2,
                &bt.mm_q5_k_nr2_b2,
                &bt.mm_q5_k_l1_nr2_b2,
            )
        } else {
            (
                &bt.mm_q4_k_nr2_b3,
                &bt.mm_q4_k_nr2_true_b3,
                &bt.mm_q5_k_nr2_b3,
                &bt.mm_q5_k_l1_nr2_b3,
            )
        };
        let q4_o = bench_cb(&ctx, 10, |enc| {
            for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                run_mm(
                    enc,
                    q4_old,
                    nt,
                    2048,
                    12_288,
                    desc.attn_qkv_gate_off,
                    &batch.mixed,
                    &batch.qkvz,
                    12_288u64.div_ceil(4),
                    128,
                );
            }
        });
        let q4_n = bench_cb(&ctx, 10, |enc| {
            for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
                run_mm(
                    enc,
                    q4_new,
                    nt,
                    2048,
                    12_288,
                    desc.attn_qkv_gate_off,
                    &batch.mixed,
                    &batch.qkvz,
                    12_288u64.div_ceil(8),
                    128,
                );
            }
        });
        let q5_o = bench_cb(&ctx, 10, |enc| {
            run_mm(
                enc,
                q5_old,
                nt,
                2048,
                meta.n_vocab as u32,
                head.output_weight_off,
                &batch.mixed,
                &batch.logits_batch,
                (meta.n_vocab as u64).div_ceil(4),
                128,
            );
        });
        let q5_n = bench_cb(&ctx, 10, |enc| {
            run_mm(
                enc,
                q5_new,
                nt,
                2048,
                meta.n_vocab as u32,
                head.output_weight_off,
                &batch.mixed,
                &batch.logits_batch,
                (meta.n_vocab as u64).div_ceil(8),
                128,
            );
        });
        println!("  B={nt}: gdn_qkvz Q4_K old={q4_o:.3}ms nr2={q4_n:.3}ms | lm_head Q5_K old={q5_o:.3}ms nr2={q5_n:.3}ms");
    }

    // === Stage 2C-4H A/B microbenchmarks ===
    println!("\n=== Stage 2C-4H A/B 1: MoE GU NR0=2 vs NR0=4 vs NR0=8 vs NR0=8_sel ===");
    for &nt in &[1u32, 2u32, 3u32, 8u32, 32u32] {
        let is_routed = nt <= 8;
        let (old_ng, old_tpg) = match nt {
            1 => (128u64, 128u64),
            2..=8 => (64, 256),
            _ => (32, 512),
        };
        if matches!(nt, 1 | 8 | 32) {
            for &(nr0, use_sel, tag) in &[
                (4u32, false, "nr4"),
                (8, false, "nr8"),
                (8, true, "nr8_sel"),
            ] {
                let (ng, tpg) = match nt {
                    1 => (64u64, 128u64),
                    8 => (32, 128),
                    _ => (32, 128),
                };
                let mut by_dt = [0.0f64; 3];
                for (idx, &dt) in [16u32, 19u32, 29u32].iter().enumerate() {
                    if use_sel && dt == 16 {
                        by_dt[idx] = -1.0;
                        continue;
                    }
                    by_dt[idx] = bench_cb(&ctx, 10, |enc| {
                        for desc in layer_descs.iter().filter(|d| d.moe_gate_dtype == dt) {
                            if is_routed {
                                moe.encode_gate_up_silu_routed_nr_batch(
                                    enc,
                                    nr0,
                                    use_sel,
                                    &MoeGateUpRoutedArgs {
                                        k: 2048,
                                        n_ff: desc.n_ff_exp,
                                        top_k: top_k_exp,
                                        dtype: dt,
                                        n_expert,
                                        _pad0: 0,
                                        expert_bytes: desc.moe_gate_exp_bytes,
                                    },
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.router_logits, 0),
                                    (&batch.exp_ids, 0),
                                    (&batch.exp_w, 0),
                                    (&batch.moe_mid, 0),
                                    nt,
                                    ng,
                                    tpg,
                                );
                            } else {
                                moe.encode_gate_up_silu_nr_batch(
                                    enc,
                                    nr0,
                                    use_sel,
                                    &MoeGateUpArgs {
                                        k: 2048,
                                        n_ff: desc.n_ff_exp,
                                        top_k: top_k_exp,
                                        dtype: dt,
                                        expert_bytes: desc.moe_gate_exp_bytes,
                                    },
                                    (&weights, desc.ffn_gate_exps_off),
                                    (&weights, desc.ffn_up_exps_off),
                                    (&batch.mixed, 0),
                                    (&batch.exp_ids, 0),
                                    (&batch.moe_mid, 0),
                                    nt,
                                    ng,
                                    tpg,
                                );
                            }
                        }
                    });
                }
                let b_dt = |dt: u32| -> u64 {
                    layer_descs
                        .iter()
                        .filter(|d| d.moe_gate_dtype == dt)
                        .map(|d| d.moe_gate_exp_bytes * 2 * 8 * u64::from(nt))
                        .sum()
                };
                if !use_sel {
                    println!(
                        "  B={nt:2} {tag:7}({ng}x{tpg}): IQ2_XXS={:.3}ms({:.1}GB/s) IQ1_S={:.3}ms({:.1}GB/s) IQ1_M={:.3}ms({:.1}GB/s) sum={:.3}ms",
                        by_dt[0], (b_dt(16) as f64) / (by_dt[0] * 1e6),
                        by_dt[1], (b_dt(19) as f64) / (by_dt[1] * 1e6),
                        by_dt[2], (b_dt(29) as f64) / (by_dt[2] * 1e6),
                        by_dt[0] + by_dt[1] + by_dt[2],
                    );
                } else {
                    println!(
                        "  B={nt:2} {tag:7}({ng}x{tpg}): IQ1_S={:.3}ms({:.1}GB/s) IQ1_M={:.3}ms({:.1}GB/s)",
                        by_dt[1], (b_dt(19) as f64) / (by_dt[1] * 1e6),
                        by_dt[2], (b_dt(29) as f64) / (by_dt[2] * 1e6),
                    );
                }
            }
        }
        let old_ms = bench_cb(&ctx, 10, |enc| {
            for desc in &layer_descs {
                if is_routed {
                    moe.encode_gate_up_silu_routed_batch(
                        enc,
                        &MoeGateUpRoutedArgs {
                            k: 2048,
                            n_ff: desc.n_ff_exp,
                            top_k: top_k_exp,
                            dtype: desc.moe_gate_dtype,
                            n_expert,
                            _pad0: 0,
                            expert_bytes: desc.moe_gate_exp_bytes,
                        },
                        (&weights, desc.ffn_gate_exps_off),
                        (&weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.moe_mid, 0),
                        nt,
                        old_ng,
                        old_tpg,
                    );
                } else {
                    moe.encode_gate_up_silu_batch(
                        enc,
                        &MoeGateUpArgs {
                            k: 2048,
                            n_ff: desc.n_ff_exp,
                            top_k: top_k_exp,
                            dtype: desc.moe_gate_dtype,
                            expert_bytes: desc.moe_gate_exp_bytes,
                        },
                        (&weights, desc.ffn_gate_exps_off),
                        (&weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.exp_ids, 0),
                        (&batch.moe_mid, 0),
                        nt,
                        old_ng,
                        old_tpg,
                    );
                }
            }
        });
        print!("  SWEEP B={nt:2}: old({old_ng}x{old_tpg})={old_ms:.3}ms");
        for &(nr0, use_sel, tag) in &[(4u32, false, "nr4"), (8, false, "nr8"), (8, true, "nr8s")] {
            let mut best = (f64::INFINITY, 0u64, 0u64);
            for &(ng, tpg) in &[
                (16u64, 128u64),
                (32, 128),
                (64, 128),
                (128, 128),
                (32, 256),
                (64, 256),
            ] {
                let ms = bench_cb(&ctx, 8, |enc| {
                    for desc in &layer_descs {
                        let sel = use_sel && matches!(desc.moe_gate_dtype, 19 | 29);
                        if is_routed {
                            moe.encode_gate_up_silu_routed_nr_batch(
                                enc,
                                nr0,
                                sel,
                                &MoeGateUpRoutedArgs {
                                    k: 2048,
                                    n_ff: desc.n_ff_exp,
                                    top_k: top_k_exp,
                                    dtype: desc.moe_gate_dtype,
                                    n_expert,
                                    _pad0: 0,
                                    expert_bytes: desc.moe_gate_exp_bytes,
                                },
                                (&weights, desc.ffn_gate_exps_off),
                                (&weights, desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                (&batch.router_logits, 0),
                                (&batch.exp_ids, 0),
                                (&batch.exp_w, 0),
                                (&batch.moe_mid, 0),
                                nt,
                                ng,
                                tpg,
                            );
                        } else {
                            moe.encode_gate_up_silu_nr_batch(
                                enc,
                                nr0,
                                sel,
                                &MoeGateUpArgs {
                                    k: 2048,
                                    n_ff: desc.n_ff_exp,
                                    top_k: top_k_exp,
                                    dtype: desc.moe_gate_dtype,
                                    expert_bytes: desc.moe_gate_exp_bytes,
                                },
                                (&weights, desc.ffn_gate_exps_off),
                                (&weights, desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                (&batch.exp_ids, 0),
                                (&batch.moe_mid, 0),
                                nt,
                                ng,
                                tpg,
                            );
                        }
                    }
                });
                if ms < best.0 {
                    best = (ms, ng, tpg);
                }
            }
            print!(" | {tag}({}x{})={:.3}ms", best.1, best.2, best.0);
        }
        println!();
    }

    println!("\n=== Stage 2C-4H A/B 2: Exact-FP32 36-stride hw-transpose MMA ===");
    let b8_q4_o = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma_b8,
                8,
                2048,
                12_288,
                desc.attn_qkv_gate_off,
                &batch.mixed,
                &batch.qkvz,
                12_288u64.div_ceil(64),
                128,
            );
        }
    });
    let b8_q4_n = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma_hw_b8,
                8,
                2048,
                12_288,
                desc.attn_qkv_gate_off,
                &batch.mixed,
                &batch.qkvz,
                12_288u64.div_ceil(64),
                128,
            );
        }
    });
    let b8_go_o = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma_b8,
                8,
                4096,
                2048,
                desc.ssm_out_off,
                &batch.gdn_out,
                &batch.blk_out,
                2048u64.div_ceil(64),
                128,
            );
        }
    });
    let b8_go_n = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma_hw_b8,
                8,
                4096,
                2048,
                desc.ssm_out_off,
                &batch.gdn_out,
                &batch.blk_out,
                2048u64.div_ceil(64),
                128,
            );
        }
    });
    let b8_q5_o = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            run_mm(
                enc,
                &bt.mm_q5_k_mma_b8,
                8,
                2048,
                8192,
                q.attn_q_off,
                &batch.mixed,
                &batch.q_full,
                8192u64.div_ceil(64),
                128,
            );
        }
    });
    let b8_q5_n = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            run_mm(
                enc,
                &bt.mm_q5_k_mma_hw_b8,
                8,
                2048,
                8192,
                q.attn_q_off,
                &batch.mixed,
                &batch.q_full,
                8192u64.div_ceil(64),
                128,
            );
        }
    });
    let b8_up_a = EvbHcUpArgs {
        n_tok: 8,
        n_embd: 2048,
        hc_mult: 4,
        hc_lr: 256,
        inv_hc: 0.25,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let b8_up_o = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            for &off in &[desc.hc_attn_up_off, desc.hc_ffn_up_off] {
                enc.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_batch);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbHcUpArgs>() as u64,
                    (&b8_up_a as *const EvbHcUpArgs).cast(),
                );
                enc.set_buffer(1, Some(&weights), off);
                enc.set_buffer(2, Some(&batch.lo), 0);
                enc.set_buffer(3, Some(&batch.xn), 0);
                enc.set_buffer(4, Some(&batch.mixed), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(2048u64.div_ceil(4), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }
    });
    let b8_up_n = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            for &off in &[desc.hc_attn_up_off, desc.hc_ffn_up_off] {
                enc.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma_hw_b8);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbHcUpArgs>() as u64,
                    (&b8_up_a as *const EvbHcUpArgs).cast(),
                );
                enc.set_buffer(1, Some(&weights), off);
                enc.set_buffer(2, Some(&batch.lo), 0);
                enc.set_buffer(3, Some(&batch.xn), 0);
                enc.set_buffer(4, Some(&batch.mixed), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(2048u64.div_ceil(32), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }
    });
    let b8_dn_a = EvbHcDownArgs {
        n_tok: 8,
        hc_dim: 8192,
        n_lo: 256,
        hc_mult: 4,
        has_inject: 1,
        inv_hc: 0.25,
        _pad0: 0,
        _pad1: 0,
    };
    let b8_dn_o = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            for &off in &[desc.hc_attn_down_off, desc.hc_ffn_down_off] {
                enc.set_compute_pipeline_state(&bt.hc_down_q8_0_b8);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbHcDownArgs>() as u64,
                    (&b8_dn_a as *const EvbHcDownArgs).cast(),
                );
                enc.set_buffer(1, Some(&weights), off);
                enc.set_buffer(2, Some(&batch.xn), 0);
                enc.set_buffer(3, Some(&batch.lo), 0);
                enc.set_buffer(4, Some(&batch.inj), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(260u64.div_ceil(8), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }
    });
    let b8_dn_n = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            for &off in &[desc.hc_attn_down_off, desc.hc_ffn_down_off] {
                enc.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_hw_b8);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbHcDownArgs>() as u64,
                    (&b8_dn_a as *const EvbHcDownArgs).cast(),
                );
                enc.set_buffer(1, Some(&weights), off);
                enc.set_buffer(2, Some(&batch.xn), 0);
                enc.set_buffer(3, Some(&batch.lo), 0);
                enc.set_buffer(4, Some(&batch.inj), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(260u64.div_ceil(8), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }
    });
    let b32_q4_n = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma32_hw_b32,
                32,
                2048,
                12_288,
                desc.attn_qkv_gate_off,
                &batch.mixed,
                &batch.qkvz,
                12_288u64.div_ceil(32),
                128,
            );
        }
    });
    let b32_go_n = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma32_hw_b32,
                32,
                4096,
                2048,
                desc.ssm_out_off,
                &batch.gdn_out,
                &batch.blk_out,
                2048u64.div_ceil(32),
                128,
            );
        }
    });
    let b32_q5_n = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            run_mm(
                enc,
                &bt.mm_q5_k_mma32_hw_b32,
                32,
                2048,
                8192,
                q.attn_q_off,
                &batch.mixed,
                &batch.q_full,
                8192u64.div_ceil(32),
                128,
            );
        }
    });
    let b32_qo_n = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            run_mm(
                enc,
                &bt.mm_q5_k_mma32_hw_b32,
                32,
                4096,
                2048,
                q.attn_out_off,
                &batch.attn_gated,
                &batch.blk_out,
                2048u64.div_ceil(32),
                128,
            );
        }
    });
    let b32_dn_n = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            for &off in &[desc.hc_attn_down_off, desc.hc_ffn_down_off] {
                enc.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_hw_b32);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbHcDownArgs>() as u64,
                    (&hc_dn_args as *const EvbHcDownArgs).cast(),
                );
                enc.set_buffer(1, Some(&weights), off);
                enc.set_buffer(2, Some(&batch.xn), 0);
                enc.set_buffer(3, Some(&batch.lo), 0);
                enc.set_buffer(4, Some(&batch.inj), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(260u64.div_ceil(8), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }
    });
    let b32_up_n = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            for &off in &[desc.hc_attn_up_off, desc.hc_ffn_up_off] {
                enc.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma_hw_b32);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbHcUpArgs>() as u64,
                    (&hc_up_args as *const EvbHcUpArgs).cast(),
                );
                enc.set_buffer(1, Some(&weights), off);
                enc.set_buffer(2, Some(&batch.lo), 0);
                enc.set_buffer(3, Some(&batch.xn), 0);
                enc.set_buffer(4, Some(&batch.mixed), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(2048u64.div_ceil(32), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }
    });
    let b32_rs_n = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            enc.set_compute_pipeline_state(&bt.ffn_router_shexp_mma_hw_b32);
            enc.set_bytes(
                0,
                std::mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&rs_args32 as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(&weights), desc.ffn_gate_inp_off);
            enc.set_buffer(2, Some(&weights), desc.ffn_gate_inp_shexp_off);
            enc.set_buffer(3, Some(&weights), desc.ffn_gate_shexp_off);
            enc.set_buffer(4, Some(&weights), desc.ffn_up_shexp_off);
            enc.set_buffer(5, Some(&batch.mixed), 0);
            enc.set_buffer(6, Some(&batch.router_logits), 0);
            enc.set_buffer(7, Some(&batch.shexp_gate), 0);
            enc.set_buffer(8, Some(&batch.shexp_mid), 0);
            enc.dispatch_thread_groups(MTLSize::new(rs_gx, 1, 1), MTLSize::new(128, 1, 1));
        }
    });
    let b32_sd_n = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            enc.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_mma_hw_b32);
            enc.set_bytes(
                0,
                std::mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&rs_args32 as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(&weights), desc.ffn_down_shexp_off);
            enc.set_buffer(2, Some(&batch.shexp_mid), 0);
            enc.set_buffer(3, Some(&batch.shexp_gate), 0);
            enc.set_buffer(4, Some(&batch.blk_out), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(2048u64.div_ceil(32), 1, 1),
                MTLSize::new(128, 1, 1),
            );
        }
    });
    println!("  B=8  gdn_qkvz (30x Q4_K): old={b8_q4_o:.3}ms | hw={b8_q4_n:.3}ms");
    println!("  B=8  gdn_out  (30x Q4_K): old={b8_go_o:.3}ms | hw={b8_go_n:.3}ms");
    println!("  B=8  qsa_q    (10x Q5_K): old={b8_q5_o:.3}ms | hw={b8_q5_n:.3}ms");
    println!("  B=8  hc_up    (80x Q4_K): old={b8_up_o:.3}ms | hw={b8_up_n:.3}ms");
    println!("  B=8  hc_down  (80x Q8_0): old={b8_dn_o:.3}ms | hw={b8_dn_n:.3}ms");
    println!("  B=32 gdn_qkvz (30x Q4_K): old={gdn_qkvz_f32:.3}ms | hw={b32_q4_n:.3}ms");
    println!("  B=32 gdn_out  (30x Q4_K): old={gdn_out_f32:.3}ms | hw={b32_go_n:.3}ms");
    println!("  B=32 qsa_q    (10x Q5_K): old={qsa_q_f32:.3}ms | hw={b32_q5_n:.3}ms");
    println!("  B=32 qsa_out  (10x Q5_K): old={qsa_out_f32:.3}ms | hw={b32_qo_n:.3}ms");
    println!("  B=32 hc_down  (80x Q8_0): old={hc_dn_f32:.3}ms | hw={b32_dn_n:.3}ms");
    println!("  B=32 hc_up    (80x Q4_K): old={hc_up_f32:.3}ms | hw={b32_up_n:.3}ms");
    println!("  B=32 router+sh(40x Q8_0): old={rs_f32:.3}ms | hw={b32_rs_n:.3}ms");
    println!("  B=32 shexp_dn (40x Q8_0): old={sd_f32:.3}ms | hw={b32_sd_n:.3}ms");

    // === Stage 2C-4I A/B microbenchmarks ===
    println!("\n=== Stage 2C-4I A/B 1: MoE GU IQ1 tg_lut vs const_h4 (NR0=4/8) & B=32 routed vs direct ===");
    for &nt in &[1u32, 2u32, 3u32, 8u32, 32u32] {
        let is_routed = nt <= 8;
        let (ng, tpg) = match nt {
            1 => (64u64, 128u64),
            2 => (64, 128),
            3 => (32, 128),
            8 => (32, 256),
            _ => (128, 128),
        };
        let b_dt = |dt: u32| -> u64 {
            layer_descs
                .iter()
                .filter(|d| d.moe_gate_dtype == dt)
                .map(|d| d.moe_gate_exp_bytes * 2 * 8 * u64::from(nt))
                .sum()
        };
        for &(nr0, tag) in &[(4u32, "nr4"), (8, "nr8")] {
            for &use_h4 in &[false, true] {
                let mut by_dt = [0.0f64; 2];
                for (idx, &dt) in [19u32, 29u32].iter().enumerate() {
                    by_dt[idx] = bench_cb(&ctx, 10, |enc| {
                        for desc in layer_descs.iter().filter(|d| d.moe_gate_dtype == dt) {
                            if is_routed {
                                let ra = MoeGateUpRoutedArgs {
                                    k: 2048,
                                    n_ff: desc.n_ff_exp,
                                    top_k: top_k_exp,
                                    dtype: dt,
                                    n_expert,
                                    _pad0: 0,
                                    expert_bytes: desc.moe_gate_exp_bytes,
                                };
                                if use_h4 {
                                    moe.encode_gate_up_silu_routed_nr_h4_batch(
                                        enc,
                                        nr0,
                                        &ra,
                                        (&weights, desc.ffn_gate_exps_off),
                                        (&weights, desc.ffn_up_exps_off),
                                        (&batch.mixed, 0),
                                        (&batch.router_logits, 0),
                                        (&batch.exp_ids, 0),
                                        (&batch.exp_w, 0),
                                        (&batch.moe_mid, 0),
                                        nt,
                                        ng,
                                        tpg,
                                    );
                                } else {
                                    moe.encode_gate_up_silu_routed_nr_batch(
                                        enc,
                                        nr0,
                                        false,
                                        &ra,
                                        (&weights, desc.ffn_gate_exps_off),
                                        (&weights, desc.ffn_up_exps_off),
                                        (&batch.mixed, 0),
                                        (&batch.router_logits, 0),
                                        (&batch.exp_ids, 0),
                                        (&batch.exp_w, 0),
                                        (&batch.moe_mid, 0),
                                        nt,
                                        ng,
                                        tpg,
                                    );
                                }
                            } else {
                                let ga = MoeGateUpArgs {
                                    k: 2048,
                                    n_ff: desc.n_ff_exp,
                                    top_k: top_k_exp,
                                    dtype: dt,
                                    expert_bytes: desc.moe_gate_exp_bytes,
                                };
                                if use_h4 {
                                    moe.encode_gate_up_silu_nr_h4_batch(
                                        enc,
                                        nr0,
                                        &ga,
                                        (&weights, desc.ffn_gate_exps_off),
                                        (&weights, desc.ffn_up_exps_off),
                                        (&batch.mixed, 0),
                                        (&batch.exp_ids, 0),
                                        (&batch.moe_mid, 0),
                                        nt,
                                        ng,
                                        tpg,
                                    );
                                } else {
                                    moe.encode_gate_up_silu_nr_batch(
                                        enc,
                                        nr0,
                                        false,
                                        &ga,
                                        (&weights, desc.ffn_gate_exps_off),
                                        (&weights, desc.ffn_up_exps_off),
                                        (&batch.mixed, 0),
                                        (&batch.exp_ids, 0),
                                        (&batch.moe_mid, 0),
                                        nt,
                                        ng,
                                        tpg,
                                    );
                                }
                            }
                        }
                    });
                }
                let kind = if use_h4 { "h4" } else { "tg" };
                println!(
                    "  B={nt:2} {tag}_{kind}({ng}x{tpg}): IQ1_S={:.3}ms({:.1}GB/s) IQ1_M={:.3}ms({:.1}GB/s)",
                    by_dt[0], (b_dt(19) as f64) / (by_dt[0] * 1e6),
                    by_dt[1], (b_dt(29) as f64) / (by_dt[1] * 1e6),
                );
            }
        }
    }
    // B=32 full 40L sweep: direct nr4 vs routed nr4 (tg & h4) vs direct nr8
    let b32_dir_nr4_tg = bench_cb(&ctx, 8, |enc| {
        for desc in &layer_descs {
            moe.encode_gate_up_silu_nr_batch(
                enc,
                4,
                false,
                &MoeGateUpArgs {
                    k: 2048,
                    n_ff: desc.n_ff_exp,
                    top_k: top_k_exp,
                    dtype: desc.moe_gate_dtype,
                    expert_bytes: desc.moe_gate_exp_bytes,
                },
                (&weights, desc.ffn_gate_exps_off),
                (&weights, desc.ffn_up_exps_off),
                (&batch.mixed, 0),
                (&batch.exp_ids, 0),
                (&batch.moe_mid, 0),
                32,
                128,
                128,
            );
        }
    });
    let b32_dir_nr4_h4 = bench_cb(&ctx, 8, |enc| {
        for desc in &layer_descs {
            moe.encode_gate_up_silu_nr_h4_batch(
                enc,
                4,
                &MoeGateUpArgs {
                    k: 2048,
                    n_ff: desc.n_ff_exp,
                    top_k: top_k_exp,
                    dtype: desc.moe_gate_dtype,
                    expert_bytes: desc.moe_gate_exp_bytes,
                },
                (&weights, desc.ffn_gate_exps_off),
                (&weights, desc.ffn_up_exps_off),
                (&batch.mixed, 0),
                (&batch.exp_ids, 0),
                (&batch.moe_mid, 0),
                32,
                128,
                128,
            );
        }
    });
    let b32_rtd_nr4_h4 = bench_cb(&ctx, 8, |enc| {
        for desc in &layer_descs {
            moe.encode_gate_up_silu_routed_nr_h4_batch(
                enc,
                4,
                &MoeGateUpRoutedArgs {
                    k: 2048,
                    n_ff: desc.n_ff_exp,
                    top_k: top_k_exp,
                    dtype: desc.moe_gate_dtype,
                    n_expert,
                    _pad0: 0,
                    expert_bytes: desc.moe_gate_exp_bytes,
                },
                (&weights, desc.ffn_gate_exps_off),
                (&weights, desc.ffn_up_exps_off),
                (&batch.mixed, 0),
                (&batch.router_logits, 0),
                (&batch.exp_ids, 0),
                (&batch.exp_w, 0),
                (&batch.moe_mid, 0),
                32,
                128,
                128,
            );
        }
    });
    println!("  B=32 40L: dir_nr4_tg={b32_dir_nr4_tg:.3}ms | dir_nr4_h4={b32_dir_nr4_h4:.3}ms | rtd_nr4_h4={b32_rtd_nr4_h4:.3}ms");
    // Quick (ng, tpg) sweep on h4 for B=1,8,32 IQ1_S(16L)
    for &nt in &[1u32, 8u32, 32u32] {
        let mut best_s = (f64::INFINITY, 0u64, 0u64, 0u32);
        for &nr0 in &[4u32, 8u32] {
            for &(ng, tpg) in &[
                (16u64, 128u64),
                (32, 128),
                (64, 128),
                (128, 128),
                (32, 256),
                (64, 256),
            ] {
                let ms = bench_cb(&ctx, 6, |enc| {
                    for desc in layer_descs.iter().filter(|d| d.moe_gate_dtype == 19) {
                        if nt <= 8 {
                            moe.encode_gate_up_silu_routed_nr_h4_batch(
                                enc,
                                nr0,
                                &MoeGateUpRoutedArgs {
                                    k: 2048,
                                    n_ff: desc.n_ff_exp,
                                    top_k: top_k_exp,
                                    dtype: 19,
                                    n_expert,
                                    _pad0: 0,
                                    expert_bytes: desc.moe_gate_exp_bytes,
                                },
                                (&weights, desc.ffn_gate_exps_off),
                                (&weights, desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                (&batch.router_logits, 0),
                                (&batch.exp_ids, 0),
                                (&batch.exp_w, 0),
                                (&batch.moe_mid, 0),
                                nt,
                                ng,
                                tpg,
                            );
                        } else {
                            moe.encode_gate_up_silu_nr_h4_batch(
                                enc,
                                nr0,
                                &MoeGateUpArgs {
                                    k: 2048,
                                    n_ff: desc.n_ff_exp,
                                    top_k: top_k_exp,
                                    dtype: 19,
                                    expert_bytes: desc.moe_gate_exp_bytes,
                                },
                                (&weights, desc.ffn_gate_exps_off),
                                (&weights, desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                (&batch.exp_ids, 0),
                                (&batch.moe_mid, 0),
                                nt,
                                ng,
                                tpg,
                            );
                        }
                    }
                });
                if ms < best_s.0 {
                    best_s = (ms, ng, tpg, nr0);
                }
            }
        }
        println!(
            "  IQ1_S h4 best B={nt:2}: nr{}({}x{}) = {:.3}ms",
            best_s.3, best_s.1, best_s.2, best_s.0
        );
    }

    println!("\n=== Stage 2C-4I A/B 2: B=32 Exact-FP32 36-stride non-transposed 2x2 MMA32 & 4x2 MMA64 ===");
    let q4_2x2 = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma32_2x2_b32,
                32,
                2048,
                12_288,
                desc.attn_qkv_gate_off,
                &batch.mixed,
                &batch.qkvz,
                12_288u64.div_ceil(32),
                128,
            );
        }
    });
    let q4_m64 = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma64_nt_b32,
                32,
                2048,
                12_288,
                desc.attn_qkv_gate_off,
                &batch.mixed,
                &batch.qkvz,
                12_288u64.div_ceil(64),
                256,
            );
        }
    });
    let go_2x2 = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma32_2x2_b32,
                32,
                4096,
                2048,
                desc.ssm_out_off,
                &batch.gdn_out,
                &batch.blk_out,
                2048u64.div_ceil(32),
                128,
            );
        }
    });
    let go_m64 = bench_cb(&ctx, 10, |enc| {
        for desc in layer_descs.iter().filter(|d| d.is_recr != 0) {
            run_mm(
                enc,
                &bt.mm_q4_k_mma64_nt_b32,
                32,
                4096,
                2048,
                desc.ssm_out_off,
                &batch.gdn_out,
                &batch.blk_out,
                2048u64.div_ceil(64),
                256,
            );
        }
    });
    let q5_2x2 = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            run_mm(
                enc,
                &bt.mm_q5_k_mma32_2x2_b32,
                32,
                2048,
                8192,
                q.attn_q_off,
                &batch.mixed,
                &batch.q_full,
                8192u64.div_ceil(32),
                128,
            );
        }
    });
    let qo_2x2 = bench_cb(&ctx, 10, |enc| {
        for q in &qsa_layers {
            run_mm(
                enc,
                &bt.mm_q5_k_mma32_2x2_b32,
                32,
                4096,
                2048,
                q.attn_out_off,
                &batch.attn_gated,
                &batch.blk_out,
                2048u64.div_ceil(32),
                128,
            );
        }
    });
    let up_2x2 = bench_cb(&ctx, 10, |enc| {
        for desc in &layer_descs {
            for &off in &[desc.hc_attn_up_off, desc.hc_ffn_up_off] {
                enc.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma32_2x2_b32);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbHcUpArgs>() as u64,
                    (&hc_up_args as *const EvbHcUpArgs).cast(),
                );
                enc.set_buffer(1, Some(&weights), off);
                enc.set_buffer(2, Some(&batch.lo), 0);
                enc.set_buffer(3, Some(&batch.xn), 0);
                enc.set_buffer(4, Some(&batch.mixed), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(2048u64.div_ceil(32), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }
    });
    println!("  B=32 gdn_qkvz (30x Q4_K): old={gdn_qkvz_f32:.3}ms | 2x2={q4_2x2:.3}ms | mma64_nt={q4_m64:.3}ms");
    println!("  B=32 gdn_out  (30x Q4_K): old={gdn_out_f32:.3}ms | 2x2={go_2x2:.3}ms | mma64_nt={go_m64:.3}ms");
    println!("  B=32 qsa_q    (10x Q5_K): old={qsa_q_f32:.3}ms | 2x2={q5_2x2:.3}ms");
    println!("  B=32 qsa_out  (10x Q5_K): old={qsa_out_f32:.3}ms | 2x2={qo_2x2:.3}ms");
    println!("  B=32 hc_up    (80x Q4_K): old={hc_up_f32:.3}ms | 2x2={up_2x2:.3}ms");

    println!("\n=== Stage 2C-4I A/B 3: Batched PLE & Batched QSA n_snaps (with real barriers) ===");
    if let Some(p) = &ple_offsets {
        let desc = &layer_descs[p.layer_idx];
        for &nt in &[1u32, 2u32, 3u32, 8u32, 32u32] {
            let old_ple = bench_cb(&ctx, 10, |enc| {
                for b in 0..(nt as usize) {
                    let boff = (b * 8192 * 4) as u64;
                    let poff = (b * 2048 * 4) as u64;
                    qsa_ple.encode_copy_f32(enc, (&batch.res_hc, boff), (&state.scratch, 0), 8192);
                    qsa_ple.encode_copy_f32(
                        enc,
                        (&batch.ple_emb, poff),
                        (&state.ple_emb_buf, 0),
                        2048,
                    );
                    enc.memory_barrier_with_resources(&[&state.scratch, &state.ple_emb_buf]);
                    qsa_ple.encode_ple_proj(
                        enc,
                        &PleProjArgs {
                            n_embd: 2048,
                            hc_mult: 4,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&weights, p.key_off),
                        (&weights, p.value_off),
                        (&state.ple_emb_buf, 0),
                        (&state.ple_key_buf, 0),
                        (&state.ple_val_buf, 0),
                    );
                    enc.memory_barrier_with_resources(&[&state.ple_key_buf, &state.ple_val_buf]);
                    qsa_ple.encode_ple_gate_conv(
                        enc,
                        &PleGateConvArgs {
                            n_embd: 2048,
                            hc_mult: 4,
                            conv_kernel: 4,
                            ngram_size: 3,
                            fuse_hc_norm: 1,
                            rms_eps,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&state.ple_key_buf, 0),
                        (&state.ple_val_buf, 0),
                        (&weights, p.norm_key_off),
                        (&weights, p.norm_query_off),
                        (&weights, p.norm_conv_off),
                        (&weights, p.conv1d_off),
                        (&weights, desc.hc_attn_norm_off),
                        (&state.ple_conv_state, 0),
                        (&state.scratch, 0),
                    );
                    enc.memory_barrier_with_resources(&[&state.scratch, &state.ple_conv_state]);
                    qsa_ple.encode_copy_f32(enc, (&state.scratch, 0), (&batch.res_hc, boff), 8192);
                    qsa_ple.encode_copy_f32(
                        enc,
                        (&state.scratch, 8192 * 4),
                        (&batch.xn, boff),
                        8192,
                    );
                    enc.memory_barrier_with_resources(&[&batch.res_hc, &batch.xn]);
                }
            });
            let new_ple = bench_cb(&ctx, 10, |enc| {
                bt.encode_mm(
                    enc,
                    &bt.mm_bf16_f32,
                    false,
                    nt,
                    2048,
                    8192,
                    (&weights, p.key_off),
                    (&batch.ple_emb, 0),
                    (&batch.q_full, 0),
                );
                bt.encode_mm(
                    enc,
                    &bt.mm_bf16_f32,
                    false,
                    nt,
                    2048,
                    2048,
                    (&weights, p.value_off),
                    (&batch.ple_emb, 0),
                    (&batch.mixed, 0),
                );
                enc.memory_barrier_with_resources(&[&batch.q_full, &batch.mixed]);
                qsa_ple.encode_ple_gate_conv_batch(
                    enc,
                    &evon_metal::PleGateConvBatchArgs {
                        n_tok: nt,
                        batch_offset: 0,
                        n_snaps: if nt <= 3 { nt - 1 } else { 0 },
                        n_embd: 2048,
                        hc_mult: 4,
                        conv_kernel: 4,
                        ngram_size: 3,
                        fuse_hc_norm: 1,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                    (&batch.q_full, 0),
                    (&batch.mixed, 0),
                    (&weights, p.norm_key_off),
                    (&weights, p.norm_query_off),
                    (&weights, p.norm_conv_off),
                    (&weights, p.conv1d_off),
                    (&weights, desc.hc_attn_norm_off),
                    (&state.ple_conv_state, 0),
                    (&batch.res_hc, 0),
                    (&batch.xn, 0),
                    (&batch.ple_conv_snap, 0),
                );
                enc.memory_barrier_with_resources(&[&batch.res_hc, &batch.xn]);
            });
            println!("  PLE B={nt:2}: serial={old_ple:.3}ms | batched={new_ple:.3}ms");
        }
    }
    let kv_lb = 2u64 * (max_ctx as u64) * state.kv_elem_bytes;
    let ring_lb = (4 * 128 * 4) as u64;
    let pool_lb = (batch.n_pools_max * 128 * 2) as u64;
    let ring_snap_stride = (batch.n_qsa as u64) * ring_lb;
    for &nt in &[2u32, 3u32] {
        let n_snaps = nt - 1;
        let old_qp = bench_cb(&ctx, 10, |enc| {
            for q in &qsa_layers {
                let qs = q.qsa_slot as u64;
                for b in 0..(nt as usize) {
                    let p_b = 64u32 + b as u32;
                    let slot = (p_b % kpool) as u64;
                    qsa_ple.encode_copy_f32(
                        enc,
                        (&batch.idx_k_raw, (b * 128 * 4) as u64),
                        (&state.idx_k_ring, qs * ring_lb + slot * 128 * 4),
                        128,
                    );
                    enc.memory_barrier_with_resources(&[&state.idx_k_ring]);
                    if (b as u32) < n_snaps {
                        qsa_ple.encode_copy_f32(
                            enc,
                            (&state.idx_k_ring, qs * ring_lb),
                            (
                                &batch.idx_k_ring_snap,
                                (b as u64) * ring_snap_stride + qs * ring_lb,
                            ),
                            4 * 128,
                        );
                    }
                    qsa_ple.encode_qsa_prep(
                        enc,
                        &evon_metal::QsaPrepArgs {
                            seq_pos: p_b,
                            max_ctx: max_ctx as u32,
                            n_head: 16,
                            n_head_kv: 2,
                            head_dim: 256,
                            n_idx_head: 4,
                            idx_dim: 128,
                            kpool,
                            n_rot: 64,
                            kv_mode: QsaKvMode::HadamardQ4_0 as u32,
                            rope_freq_base: meta.rope_freq_base,
                            rms_eps,
                            pos: [p_b as i32; 4],
                            sections: meta.rope_sections,
                        },
                        (&batch.q_full, (b * 8192 * 4) as u64),
                        (&batch.k, (b * 512 * 4) as u64),
                        (&batch.v, (b * 512 * 4) as u64),
                        (&batch.idx_q_raw, (b * 512 * 4) as u64),
                        (&state.idx_k_ring, qs * ring_lb),
                        (&weights, q.q_norm_off),
                        (&weights, q.k_norm_off),
                        (&weights, q.idx_q_norm_off),
                        (&weights, q.idx_k_norm_off),
                        (&batch.q, (b * 4096 * 4) as u64),
                        (&batch.gate, (b * 4096 * 4) as u64),
                        (&batch.idx_q, (b * 512 * 4) as u64),
                        (&state.kv_k, qs * kv_lb),
                        (&state.kv_v, qs * kv_lb),
                        (&state.idx_k_pooled, qs * pool_lb),
                    );
                    enc.memory_barrier_with_resources(&[
                        &state.kv_k,
                        &state.kv_v,
                        &state.idx_k_pooled,
                        &batch.q,
                        &batch.gate,
                        &batch.idx_q,
                    ]);
                }
            }
        });
        let new_qp = bench_cb(&ctx, 10, |enc| {
            for q in &qsa_layers {
                let qs = q.qsa_slot as u64;
                qsa_ple.encode_qsa_prep_batch(
                    enc,
                    &evon_metal::QsaPrepBatchArgs {
                        seq_pos0: 64,
                        n_tok: nt,
                        max_ctx: max_ctx as u32,
                        n_head: 16,
                        n_head_kv: 2,
                        head_dim: 256,
                        n_idx_head: 4,
                        idx_dim: 128,
                        kpool,
                        n_rot: 64,
                        kv_mode: QsaKvMode::HadamardQ4_0 as u32,
                        rope_freq_base: meta.rope_freq_base,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                        sections: meta.rope_sections,
                    },
                    (&batch.q_full, 0),
                    (&batch.k, 0),
                    (&batch.v, 0),
                    (&batch.idx_q_raw, 0),
                    (&batch.idx_k_raw, 0),
                    (&state.idx_k_ring, qs * ring_lb),
                    (&weights, q.q_norm_off),
                    (&weights, q.k_norm_off),
                    (&weights, q.idx_q_norm_off),
                    (&weights, q.idx_k_norm_off),
                    (&batch.q, 0),
                    (&batch.gate, 0),
                    (&batch.idx_q, 0),
                    (&state.kv_k, qs * kv_lb),
                    (&state.kv_v, qs * kv_lb),
                    (&state.idx_k_pooled, qs * pool_lb),
                );
                enc.memory_barrier_with_resources(&[
                    &state.kv_k,
                    &state.kv_v,
                    &state.idx_k_pooled,
                    &batch.q,
                    &batch.gate,
                    &batch.idx_q,
                ]);
                qsa_ple.encode_qsa_ring_update_snap_batch(
                    enc,
                    &evon_metal::QsaRingSnapArgs {
                        seq_pos0: 64,
                        n_tok: nt,
                        kpool,
                        idx_dim: 128,
                        n_snaps,
                        snap_stride_floats: (ring_snap_stride / 4) as u32,
                        layer_ring_off_floats: (qs * ring_lb / 4) as u32,
                        _pad0: 0,
                    },
                    (&batch.idx_k_raw, 0),
                    (&state.idx_k_ring, qs * ring_lb),
                    (&batch.idx_k_ring_snap, 0),
                );
            }
        });
        println!("  QSA prep (10L, n_snaps={n_snaps}) B={nt}: serial={old_qp:.3}ms | batched={new_qp:.3}ms");
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("profile_stage2c3e requires macOS Apple Silicon");
}
