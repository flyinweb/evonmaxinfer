//! Micro-profiler for Stage 2C-2.5 (Option B): exact per-phase bandwidth breakdown
//! of Qwen4-35B-A3B's 30L GDN `pre_moe`, 10L QSA HC, dispatch overhead, and MoE grid sweeps.
//!
//! Usage:
//!   EVON_MODEL_DIR=/path/to/iq1-research-v1 \
//!     cargo run --release -p evon-metal --example profile_gdn_bw --offline

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("profile_gdn_bw requires macOS Apple Silicon (Metal).");
}

#[cfg(target_os = "macos")]
fn main() {
    use std::path::PathBuf;

    use evon_core::{DType, QsaKvMode};
    use evon_gguf::{GgufFile, Qwen4GgufMeta};
    use evon_metal::{
        command_buffer_gpu_seconds, moe::PHASE_ATTN_POST_AND_FFN, moe::PHASE_ATTN_PRE_ONLY,
        moe::PHASE_FULL_LAYER, moe_scratch_layout, EvonMetalContext, MoeDownMergeArgs,
        MoeGateUpArgs, PersistentLayerStepArgs, PersistentMoeLayerDesc, Qwen4MetalState,
        RouterShexpArgs,
    };
    use metal::{ComputeCommandEncoderRef, MTLDispatchType};

    const M1_MAX_CEIL: f64 = 321.3;
    const WARMUP: usize = 3;
    const ITERS: usize = 10;

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    }

    let model_dir = std::env::var("EVON_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            eprintln!("Error: set EVON_MODEL_DIR");
            std::process::exit(2);
        });

    let s1 = GgufFile::open(model_dir.join("evon-00001-of-00002.gguf")).expect("open shard 1");
    let meta = Qwen4GgufMeta::from_gguf(&s1).expect("parse meta");
    let ctx = EvonMetalContext::new().expect("init Metal");
    let zview = ctx.map_zero_copy(s1.as_bytes()).expect("zero-copy shard 1");

    let mut weights_buf_opt: Option<&metal::BufferRef> = None;
    let mut off_of = |name: &str| -> (u64, DType, u64) {
        let info = s1
            .tensor(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        let off = s1.tensor_file_offset(info).expect("off");
        let len = s1.tensor_byte_len(info).expect("len");
        let (buf, boff) = zview.resolve(off, len).expect("resolve");
        if let Some(sb) = weights_buf_opt {
            assert_eq!(sb.contents(), buf.contents());
        } else {
            weights_buf_opt = Some(buf);
        }
        (boff, info.dtype, len as u64)
    };

    let mut layer_descs = Vec::with_capacity(meta.n_layers);
    let mut gdn_slot = 0u32;
    let mut gdn_indices = Vec::new();
    let mut qsa_indices = Vec::new();

    for il in 0..meta.n_layers {
        let p = |suf: &str| format!("blk.{il}.{suf}");
        let is_recr = meta.recurrent_layers[il];
        let (hc_ad, _, _) = off_of(&p("hc_attn_down_inject.weight"));
        let (hc_au, _, _) = off_of(&p("hc_attn_up.weight"));
        let (hc_an, _, _) = off_of(&p("hc_attn_norm.weight"));
        let (hc_fd, _, _) = off_of(&p("hc_ffn_down_inject.weight"));
        let (hc_fu, _, _) = off_of(&p("hc_ffn_up.weight"));
        let (hc_fn, _, _) = off_of(&p("hc_ffn_norm.weight"));

        let (qkv_off, ba_off, cv_off, dt_off, a_off, sn_off, so_off, cur_gdn_slot) = if is_recr {
            let s = gdn_slot;
            gdn_slot += 1;
            gdn_indices.push(il);
            (
                off_of(&p("attn_qkv_gate.weight")).0,
                off_of(&p("ssm_beta_alpha.weight")).0,
                off_of(&p("ssm_conv1d.weight")).0,
                off_of(&p("ssm_dt.bias")).0,
                off_of(&p("ssm_a")).0,
                off_of(&p("ssm_norm.weight")).0,
                off_of(&p("ssm_out.weight")).0,
                s,
            )
        } else {
            qsa_indices.push(il);
            (0, 0, 0, 0, 0, 0, 0, 0)
        };

        let (r_off, _, _) = off_of(&p("ffn_gate_inp.weight"));
        let (sg_off, _, _) = off_of(&p("ffn_gate_inp_shexp.weight"));
        let (gs_off, _, _) = off_of(&p("ffn_gate_shexp.weight"));
        let (us_off, _, _) = off_of(&p("ffn_up_shexp.weight"));
        let (ds_off, _, _) = off_of(&p("ffn_down_shexp.weight"));
        let (ge_off, ge_dt, lge) = off_of(&p("ffn_gate_exps.weight"));
        let (ue_off, _, _) = off_of(&p("ffn_up_exps.weight"));
        let (de_off, de_dt, lde) = off_of(&p("ffn_down_exps.weight"));

        let map_dt = |dt: DType| match dt {
            DType::Iq2Xxs => 16u32,
            DType::Iq2Xs => 17,
            DType::Iq1S => 19,
            DType::Iq1M => 29,
            DType::Q4K => 12,
            other => panic!("unexpected dtype {other:?}"),
        };

        layer_descs.push(PersistentMoeLayerDesc {
            is_recr: u32::from(is_recr),
            gdn_slot: cur_gdn_slot,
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
            ffn_gate_inp_off: r_off,
            ffn_gate_inp_shexp_off: sg_off,
            ffn_gate_shexp_off: gs_off,
            ffn_up_shexp_off: us_off,
            ffn_down_shexp_off: ds_off,
            ffn_gate_exps_off: ge_off,
            ffn_up_exps_off: ue_off,
            ffn_down_exps_off: de_off,
            moe_gate_exp_bytes: lge / (meta.n_expert as u64),
            moe_down_exp_bytes: lde / (meta.n_expert as u64),
            moe_gate_dtype: map_dt(ge_dt),
            moe_down_dtype: map_dt(de_dt),
            n_ff_exp: meta.n_ff_exp as u32,
            _pad_moe: 0,
        });
    }

    let weights_buf = weights_buf_opt.unwrap();
    let st = Qwen4MetalState::new(
        ctx.device(),
        &layer_descs,
        meta.n_gdn_layers(),
        meta.n_qsa_layers(),
        1024,
        QsaKvMode::HadamardQ4_0,
        meta.n_vocab,
    );

    let time_serial = |label: &str, bytes_mb: f64, f: &mut dyn FnMut(&ComputeCommandEncoderRef)| {
        let mut samples = Vec::with_capacity(ITERS);
        for it in 0..(WARMUP + ITERS) {
            unsafe {
                std::ptr::write_bytes(st.bar_state.contents().cast::<u8>(), 0, 256);
            }
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            f(enc);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            if it >= WARMUP {
                samples.push(command_buffer_gpu_seconds(cb) * 1e3);
            }
        }
        let ms = median(samples);
        if bytes_mb > 0.0 {
            let gbs = bytes_mb / ms;
            println!(
                "  {label:42} {ms:7.3} ms | {bytes_mb:7.1} MB | {gbs:6.1} GB/s ({:5.1}% ceil)",
                gbs / M1_MAX_CEIL * 100.0
            );
        } else {
            println!("  {label:42} {ms:7.3} ms");
        }
        ms
    };

    let time_conc = |label: &str, bytes_mb: f64, f: &mut dyn FnMut(&ComputeCommandEncoderRef)| {
        let mut samples = Vec::with_capacity(ITERS);
        for it in 0..(WARMUP + ITERS) {
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
            f(enc);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            if it >= WARMUP {
                samples.push(command_buffer_gpu_seconds(cb) * 1e3);
            }
        }
        let ms = median(samples);
        let gbs = bytes_mb / ms;
        println!(
            "  {label:42} {ms:7.3} ms | {bytes_mb:7.1} MB | {gbs:6.1} GB/s ({:5.1}% ceil)",
            gbs / M1_MAX_CEIL * 100.0
        );
        ms
    };

    println!("=== 1. Baseline Persistent pre_moe TPG Sweep (30L GDN & 10L QSA HC) ===");
    for &tpg in &[256u64, 384, 512, 640] {
        time_serial(
            &format!("30L GDN persistent pre_moe (tpg={tpg})"),
            1072.2,
            &mut |enc| {
                for &il in &gdn_indices {
                    let step = PersistentLayerStepArgs {
                        layer_idx: il as u32,
                        n_tgs: 32,
                        n_expert: 256,
                        top_k: 8,
                        do_prev_ffn_hc_post: u32::from(il > 0),
                        finalize_only: 0,
                        rms_eps: meta.rms_eps,
                        phase_mode: PHASE_FULL_LAYER,
                    };
                    ctx.moe().encode_persistent_layer_pre_moe(
                        enc,
                        &step,
                        (&st.descs_buf, 0),
                        (weights_buf, 0),
                        (&st.scratch, 0),
                        (&st.conv_a, 0),
                        (&st.conv_b, 0),
                        (&st.ssm_state, 0),
                        (&st.bar_state, 0),
                        tpg,
                    );
                }
            },
        );
        time_serial(
            &format!("10L QSA persistent pre+post (tpg={tpg})"),
            142.8,
            &mut |enc| {
                for &il in &qsa_indices {
                    let pre = PersistentLayerStepArgs {
                        layer_idx: il as u32,
                        n_tgs: 32,
                        n_expert: 256,
                        top_k: 8,
                        do_prev_ffn_hc_post: 1,
                        finalize_only: 0,
                        rms_eps: meta.rms_eps,
                        phase_mode: PHASE_ATTN_PRE_ONLY,
                    };
                    ctx.moe().encode_persistent_layer_pre_moe(
                        enc,
                        &pre,
                        (&st.descs_buf, 0),
                        (weights_buf, 0),
                        (&st.scratch, 0),
                        (&st.conv_a, 0),
                        (&st.conv_b, 0),
                        (&st.ssm_state, 0),
                        (&st.bar_state, 0),
                        tpg,
                    );
                    let post = PersistentLayerStepArgs {
                        layer_idx: il as u32,
                        n_tgs: 32,
                        n_expert: 256,
                        top_k: 8,
                        do_prev_ffn_hc_post: 0,
                        finalize_only: 0,
                        rms_eps: meta.rms_eps,
                        phase_mode: PHASE_ATTN_POST_AND_FFN,
                    };
                    ctx.moe().encode_persistent_layer_pre_moe(
                        enc,
                        &post,
                        (&st.descs_buf, 0),
                        (weights_buf, 0),
                        (&st.scratch, 0),
                        (&st.conv_a, 0),
                        (&st.conv_b, 0),
                        (&st.ssm_state, 0),
                        (&st.bar_state, 0),
                        tpg,
                    );
                }
            },
        );
    }

    let off_res_hc = (moe_scratch_layout::OFF_RES_HC * 4) as u64;
    let off_xn = (moe_scratch_layout::OFF_XN * 4) as u64;
    let off_lo = (moe_scratch_layout::OFF_LO * 4) as u64;
    let off_inj = (moe_scratch_layout::OFF_INJ * 4) as u64;
    let off_mixed = (moe_scratch_layout::OFF_MIXED * 4) as u64;
    let off_qkvz = (moe_scratch_layout::OFF_QKVZ * 4) as u64;
    let off_ba = (moe_scratch_layout::OFF_BA * 4) as u64;
    let off_gdn_out = (moe_scratch_layout::OFF_GDN_OUT * 4) as u64;
    let off_blk_out = (moe_scratch_layout::OFF_BLK_OUT * 4) as u64;
    let off_shexp_mid = (moe_scratch_layout::OFF_SHEXP_MID * 4) as u64;
    let off_router = (moe_scratch_layout::OFF_ROUTER_LOGIT * 4) as u64;
    let off_sg = (moe_scratch_layout::OFF_SHEXP_GATE * 4) as u64;
    let off_moe_mid = (moe_scratch_layout::OFF_MOE_MID * 4) as u64;
    let off_exp_ids = (moe_scratch_layout::OFF_MOE_EXP_IDS * 4) as u64;
    let off_exp_w = (moe_scratch_layout::OFF_MOE_EXP_W * 4) as u64;

    println!("\n=== 2. Isolated L1-Cached 30L GDN Sub-Phases ===");
    let t_qkv_nr2 = time_serial("30L attn_qkv_gate (Q4_K, nr2=true)", 424.7, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.mega().encode_mv_q4_k(
                enc,
                (weights_buf, d.attn_qkv_gate_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_qkvz),
                2048,
                12288,
                true,
            );
        }
    });
    let t_qkv_nr4 = time_serial("30L attn_qkv_gate (Q4_K, nr2=false)", 424.7, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.mega().encode_mv_q4_k(
                enc,
                (weights_buf, d.attn_qkv_gate_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_qkvz),
                2048,
                12288,
                false,
            );
        }
    });
    let t_ba = time_serial("30L ssm_beta_alpha (Q8_0)", 4.2, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.mega().encode_mv_q8_0(
                enc,
                (weights_buf, d.ssm_beta_alpha_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_ba),
                2048,
                64,
                true,
            );
        }
    });
    let t_ssm = time_serial("30L GDN conv1d+SSM (32 TG, F32 RW)", 125.8, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            let cv_off = u64::from(d.gdn_slot) * 3 * 8192 * 4;
            let st_off = u64::from(d.gdn_slot) * 32 * 16384 * 4;
            ctx.mega().encode_mega_gdn_step(
                enc,
                (&st.scratch, off_qkvz),
                (&st.scratch, off_ba),
                (&st.conv_a, cv_off),
                (&st.conv_b, cv_off),
                (weights_buf, d.ssm_conv1d_off),
                (weights_buf, d.ssm_dt_off),
                (weights_buf, d.ssm_a_off),
                (weights_buf, d.ssm_norm_off),
                (&st.ssm_state, st_off),
                (&st.scratch, off_gdn_out),
                16,
                32,
                128,
                meta.rms_eps,
            );
        }
    });
    let t_so_nr2 = time_serial("30L ssm_out (Q4_K, nr2=true)", 141.6, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.mega().encode_mv_q4_k(
                enc,
                (weights_buf, d.ssm_out_off),
                (&st.scratch, off_gdn_out),
                (&st.scratch, off_blk_out),
                4096,
                2048,
                true,
            );
        }
    });
    let t_so_nr4 = time_serial("30L ssm_out (Q4_K, nr2=false)", 141.6, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.mega().encode_mv_q4_k(
                enc,
                (weights_buf, d.ssm_out_off),
                (&st.scratch, off_gdn_out),
                (&st.scratch, off_blk_out),
                4096,
                2048,
                false,
            );
        }
    });
    let t_hcd = time_serial("60x HC_DOWN (Q8_0, 17 TGs)", 135.8, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.mega().encode_mega_hc_down_q8_0(
                enc,
                (weights_buf, d.hc_attn_down_off),
                (&st.scratch, off_xn),
                (&st.scratch, off_lo),
                (&st.scratch, off_inj),
                8192,
                256,
                4,
            );
            ctx.mega().encode_mega_hc_down_q8_0(
                enc,
                (weights_buf, d.hc_ffn_down_off),
                (&st.scratch, off_xn),
                (&st.scratch, off_lo),
                (&st.scratch, off_inj),
                8192,
                256,
                4,
            );
        }
    });
    let t_hcu = time_serial("60x HC_UP_MIX (Q4_K)", 70.8, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.mega().encode_mega_hc_up_mix_q4_k(
                enc,
                (weights_buf, d.hc_attn_up_off),
                (&st.scratch, off_lo),
                (&st.scratch, off_xn),
                (&st.scratch, off_mixed),
                256,
                2048,
                4,
            );
            ctx.mega().encode_mega_hc_up_mix_q4_k(
                enc,
                (weights_buf, d.hc_ffn_up_off),
                (&st.scratch, off_lo),
                (&st.scratch, off_xn),
                (&st.scratch, off_mixed),
                256,
                2048,
                4,
            );
        }
    });
    let t_rsh = time_serial("30L router + shexp_gu (F32+Q8_0)", 129.7, &mut |enc| {
        let rs = RouterShexpArgs {
            n_embd: 2048,
            n_expert: 256,
            n_ff_shexp: 512,
            top_k: 8,
        };
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.qsa_ple().encode_ffn_router_shexp(
                enc,
                &rs,
                (weights_buf, d.ffn_gate_inp_off),
                (weights_buf, d.ffn_gate_inp_shexp_off),
                (weights_buf, d.ffn_gate_shexp_off),
                (weights_buf, d.ffn_up_shexp_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_router),
                (&st.scratch, off_sg),
                (&st.scratch, off_shexp_mid),
            );
        }
    });
    let t_sdn = time_serial("30L shexp_down (Q8_0)", 33.4, &mut |enc| {
        let rs = RouterShexpArgs {
            n_embd: 2048,
            n_expert: 256,
            n_ff_shexp: 512,
            top_k: 8,
        };
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.qsa_ple().encode_ffn_shexp_down(
                enc,
                &rs,
                (weights_buf, d.ffn_down_shexp_off),
                (&st.scratch, off_shexp_mid),
                (&st.scratch, off_sg),
                (&st.scratch, off_blk_out),
            );
        }
    });
    let t_hcp = time_serial("60x hc_post_norm (4 TGs)", 4.0, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.mega().encode_mega_hc_post_norm(
                enc,
                (&st.scratch, off_res_hc),
                (&st.scratch, off_blk_out),
                (&st.scratch, off_inj),
                (weights_buf, d.hc_attn_norm_off),
                (&st.scratch, off_xn),
                2048,
                4,
                meta.rms_eps,
            );
            ctx.mega().encode_mega_hc_post_norm(
                enc,
                (&st.scratch, off_res_hc),
                (&st.scratch, off_blk_out),
                (&st.scratch, off_inj),
                (weights_buf, d.hc_ffn_norm_off),
                (&st.scratch, off_xn),
                2048,
                4,
                meta.rms_eps,
            );
        }
    });
    let sum_iso = t_qkv_nr2.min(t_qkv_nr4)
        + t_ba
        + t_ssm
        + t_so_nr2.min(t_so_nr4)
        + t_hcd
        + t_hcu
        + t_rsh
        + t_sdn
        + t_hcp;
    println!(
        "  SUM isolated best                          {sum_iso:7.3} ms | 1072.2 MB | {:6.1} GB/s ({:5.1}% ceil)",
        1072.2 / sum_iso,
        (1072.2 / sum_iso) / M1_MAX_CEIL * 100.0
    );

    println!("\n=== 3. Chained 30L L1-Cached GDN (Serial vs Concurrent Encoder) ===");
    let chain_gdn = |enc: &ComputeCommandEncoderRef, use_barriers: bool| {
        let rs = RouterShexpArgs {
            n_embd: 2048,
            n_expert: 256,
            n_ff_shexp: 512,
            top_k: 8,
        };
        let b = |e: &ComputeCommandEncoderRef| {
            if use_barriers {
                e.memory_barrier_with_resources(&[&st.scratch]);
            }
        };
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            let cv_off = u64::from(d.gdn_slot) * 3 * 8192 * 4;
            let st_off = u64::from(d.gdn_slot) * 32 * 16384 * 4;
            ctx.mega().encode_mega_hc_post_norm(
                enc,
                (&st.scratch, off_res_hc),
                (&st.scratch, off_blk_out),
                (&st.scratch, off_inj),
                (weights_buf, d.hc_attn_norm_off),
                (&st.scratch, off_xn),
                2048,
                4,
                meta.rms_eps,
            );
            b(enc);
            ctx.mega().encode_mega_hc_down_q8_0(
                enc,
                (weights_buf, d.hc_attn_down_off),
                (&st.scratch, off_xn),
                (&st.scratch, off_lo),
                (&st.scratch, off_inj),
                8192,
                256,
                4,
            );
            b(enc);
            ctx.mega().encode_mega_hc_up_mix_q4_k(
                enc,
                (weights_buf, d.hc_attn_up_off),
                (&st.scratch, off_lo),
                (&st.scratch, off_xn),
                (&st.scratch, off_mixed),
                256,
                2048,
                4,
            );
            b(enc);
            ctx.mega().encode_mv_q4_k(
                enc,
                (weights_buf, d.attn_qkv_gate_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_qkvz),
                2048,
                12288,
                true,
            );
            ctx.mega().encode_mv_q8_0(
                enc,
                (weights_buf, d.ssm_beta_alpha_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_ba),
                2048,
                64,
                true,
            );
            b(enc);
            ctx.mega().encode_mega_gdn_step(
                enc,
                (&st.scratch, off_qkvz),
                (&st.scratch, off_ba),
                (&st.conv_a, cv_off),
                (&st.conv_b, cv_off),
                (weights_buf, d.ssm_conv1d_off),
                (weights_buf, d.ssm_dt_off),
                (weights_buf, d.ssm_a_off),
                (weights_buf, d.ssm_norm_off),
                (&st.ssm_state, st_off),
                (&st.scratch, off_gdn_out),
                16,
                32,
                128,
                meta.rms_eps,
            );
            b(enc);
            ctx.mega().encode_mv_q4_k(
                enc,
                (weights_buf, d.ssm_out_off),
                (&st.scratch, off_gdn_out),
                (&st.scratch, off_blk_out),
                4096,
                2048,
                true,
            );
            b(enc);
            ctx.mega().encode_mega_hc_post_norm(
                enc,
                (&st.scratch, off_res_hc),
                (&st.scratch, off_blk_out),
                (&st.scratch, off_inj),
                (weights_buf, d.hc_ffn_norm_off),
                (&st.scratch, off_xn),
                2048,
                4,
                meta.rms_eps,
            );
            b(enc);
            ctx.mega().encode_mega_hc_down_q8_0(
                enc,
                (weights_buf, d.hc_ffn_down_off),
                (&st.scratch, off_xn),
                (&st.scratch, off_lo),
                (&st.scratch, off_inj),
                8192,
                256,
                4,
            );
            b(enc);
            ctx.mega().encode_mega_hc_up_mix_q4_k(
                enc,
                (weights_buf, d.hc_ffn_up_off),
                (&st.scratch, off_lo),
                (&st.scratch, off_xn),
                (&st.scratch, off_mixed),
                256,
                2048,
                4,
            );
            b(enc);
            ctx.qsa_ple().encode_ffn_router_shexp(
                enc,
                &rs,
                (weights_buf, d.ffn_gate_inp_off),
                (weights_buf, d.ffn_gate_inp_shexp_off),
                (weights_buf, d.ffn_gate_shexp_off),
                (weights_buf, d.ffn_up_shexp_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_router),
                (&st.scratch, off_sg),
                (&st.scratch, off_shexp_mid),
            );
            b(enc);
            ctx.moe().encode_route_top8(
                enc,
                (&st.scratch, off_router),
                (&st.scratch, off_exp_ids),
                (&st.scratch, off_exp_w),
                256,
                8,
            );
            ctx.qsa_ple().encode_ffn_shexp_down(
                enc,
                &rs,
                (weights_buf, d.ffn_down_shexp_off),
                (&st.scratch, off_shexp_mid),
                (&st.scratch, off_sg),
                (&st.scratch, off_blk_out),
            );
            b(enc);
        }
    };
    time_serial("30L GDN chained (Serial, 360 disp)", 1072.2, &mut |enc| {
        chain_gdn(enc, false)
    });
    time_conc("30L GDN chained (Concurrent+bar)", 1072.2, &mut |enc| {
        chain_gdn(enc, true)
    });

    println!("\n=== 4. Dispatch Overhead Micro-Test ===");
    let tiny_w = ctx
        .device()
        .new_buffer(4096, metal::MTLResourceOptions::StorageModeShared);
    time_serial("30x tiny route_top8 (serial)", 0.0, &mut |enc| {
        for _ in 0..30 {
            ctx.moe().encode_route_top8(
                enc,
                (&st.scratch, off_router),
                (&st.scratch, off_exp_ids),
                (&st.scratch, off_exp_w),
                256,
                8,
            );
        }
    });
    time_serial("300x tiny route_top8 (serial)", 0.0, &mut |enc| {
        for _ in 0..300 {
            ctx.moe().encode_route_top8(
                enc,
                (&st.scratch, off_router),
                (&st.scratch, off_exp_ids),
                (&st.scratch, off_exp_w),
                256,
                8,
            );
        }
    });
    let _ = tiny_w;

    println!("\n=== 5. 40L MoE Grid Sweep ===");
    for &(tgs, tpg) in &[(32u64, 512u64), (64, 256), (128, 128), (128, 256)] {
        time_serial(
            &format!("40L MoE gate_up_silu ({tgs}x{tpg})"),
            416.0,
            &mut |enc| {
                for d in &layer_descs {
                    ctx.moe().encode_gate_up_silu(
                        enc,
                        &MoeGateUpArgs {
                            k: 2048,
                            n_ff: d.n_ff_exp,
                            top_k: 8,
                            dtype: d.moe_gate_dtype,
                            expert_bytes: d.moe_gate_exp_bytes,
                        },
                        (weights_buf, d.ffn_gate_exps_off),
                        (weights_buf, d.ffn_up_exps_off),
                        (&st.scratch, off_mixed),
                        (&st.scratch, off_exp_ids),
                        (&st.scratch, off_moe_mid),
                        tgs,
                        tpg,
                    );
                }
            },
        );
    }
    for &(tgs, tpg) in &[(64u64, 256u64), (128, 128), (128, 256), (256, 128)] {
        time_serial(
            &format!("40L MoE down_merge ({tgs}x{tpg})"),
            215.0,
            &mut |enc| {
                for d in &layer_descs {
                    ctx.moe().encode_down_merge(
                        enc,
                        &MoeDownMergeArgs {
                            k: d.n_ff_exp,
                            n: 2048,
                            top_k: 8,
                            dtype: d.moe_down_dtype,
                            has_shexp: 1,
                            _pad: 0,
                            expert_bytes: d.moe_down_exp_bytes,
                        },
                        (weights_buf, d.ffn_down_exps_off),
                        (&st.scratch, off_moe_mid),
                        (&st.scratch, off_exp_ids),
                        (&st.scratch, off_exp_w),
                        (&st.scratch, off_blk_out),
                        (&st.scratch, off_blk_out),
                        tgs,
                        tpg,
                    );
                }
            },
        );
    }

    println!("\n=== 6. New High-Occupancy L1-Cached Kernels (30L GDN) ===");
    let n_hcd = time_serial("60x HC_DOWN fast (130x256 Q8_0)", 135.8, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.qsa_ple().encode_hc_down_q8_0_fast(
                enc,
                (weights_buf, d.hc_attn_down_off),
                (&st.scratch, off_xn),
                (&st.scratch, off_lo),
                (&st.scratch, off_inj),
                8192,
                256,
                4,
            );
            ctx.qsa_ple().encode_hc_down_q8_0_fast(
                enc,
                (weights_buf, d.hc_ffn_down_off),
                (&st.scratch, off_xn),
                (&st.scratch, off_lo),
                (&st.scratch, off_inj),
                8192,
                256,
                4,
            );
        }
    });
    let n_qkv = time_serial("30L qkvz_ba fast (1544x128 NR0=2)", 428.9, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.qsa_ple().encode_gdn_qkvz_ba_fast(
                enc,
                (weights_buf, d.attn_qkv_gate_off),
                (weights_buf, d.ssm_beta_alpha_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_qkvz),
                (&st.scratch, off_ba),
                2048,
                12288,
                64,
            );
        }
    });
    let n_ssm = time_serial("30L GDN step fast (128x256 4TG/h)", 125.8, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            let cv_off = u64::from(d.gdn_slot) * 3 * 8192 * 4;
            let st_off = u64::from(d.gdn_slot) * 32 * 16384 * 4;
            ctx.qsa_ple().encode_gdn_step_fast(
                enc,
                (&st.scratch, off_qkvz),
                (&st.scratch, off_ba),
                (&st.conv_a, cv_off),
                (&st.conv_b, cv_off),
                (weights_buf, d.ssm_conv1d_off),
                (weights_buf, d.ssm_dt_off),
                (weights_buf, d.ssm_a_off),
                (&st.ssm_state, st_off),
                (&st.scratch, off_gdn_out),
                (&st.gdn_y_sq, 0),
                16,
                32,
                128,
                meta.rms_eps,
            );
        }
    });
    let n_sout = time_serial("30L ssm_out+EVDN fast (128x128)", 141.6, &mut |enc| {
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.qsa_ple().encode_gdn_ssm_out_evdn_fast(
                enc,
                (weights_buf, d.ssm_out_off),
                (&st.scratch, off_gdn_out),
                (&st.gdn_y_sq, 0),
                (&st.scratch, off_qkvz),
                (weights_buf, d.ssm_norm_off),
                (&st.scratch, off_blk_out),
                4096,
                2048,
                meta.rms_eps,
            );
        }
    });
    let n_rsh = time_serial("30L router+shexp fast (128x128)", 129.7, &mut |enc| {
        let rs = RouterShexpArgs {
            n_embd: 2048,
            n_expert: 256,
            n_ff_shexp: 512,
            top_k: 8,
        };
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.qsa_ple().encode_ffn_router_shexp_fast(
                enc,
                &rs,
                (weights_buf, d.ffn_gate_inp_off),
                (weights_buf, d.ffn_gate_inp_shexp_off),
                (weights_buf, d.ffn_gate_shexp_off),
                (weights_buf, d.ffn_up_shexp_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_router),
                (&st.scratch, off_sg),
                (&st.scratch, off_shexp_mid),
            );
        }
    });
    let n_sdn = time_serial("30L shexp_down fast (128x128)", 33.4, &mut |enc| {
        let rs = RouterShexpArgs {
            n_embd: 2048,
            n_expert: 256,
            n_ff_shexp: 512,
            top_k: 8,
        };
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            ctx.qsa_ple().encode_ffn_shexp_down_fast(
                enc,
                &rs,
                (weights_buf, d.ffn_down_shexp_off),
                (&st.scratch, off_shexp_mid),
                (&st.scratch, off_sg),
                (&st.scratch, off_blk_out),
            );
        }
    });
    let sum_new = n_hcd + t_hcu + n_qkv + n_ssm + n_sout + n_rsh + n_sdn + t_hcp;
    println!(
        "  SUM new isolated                           {sum_new:7.3} ms | 1072.2 MB | {:6.1} GB/s ({:5.1}% ceil)",
        1072.2 / sum_new,
        (1072.2 / sum_new) / M1_MAX_CEIL * 100.0
    );
    let chain_new = |enc: &ComputeCommandEncoderRef, use_bar: bool| {
        let rs = RouterShexpArgs {
            n_embd: 2048,
            n_expert: 256,
            n_ff_shexp: 512,
            top_k: 8,
        };
        let b = |e: &ComputeCommandEncoderRef| {
            if use_bar {
                e.memory_barrier_with_resources(&[&st.scratch, &st.gdn_y_sq]);
            }
        };
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            let cv_off = u64::from(d.gdn_slot) * 3 * 8192 * 4;
            let st_off = u64::from(d.gdn_slot) * 32 * 16384 * 4;
            ctx.mega().encode_mega_hc_post_norm(
                enc,
                (&st.scratch, off_res_hc),
                (&st.scratch, off_blk_out),
                (&st.scratch, off_inj),
                (weights_buf, d.hc_attn_norm_off),
                (&st.scratch, off_xn),
                2048,
                4,
                meta.rms_eps,
            );
            b(enc);
            ctx.qsa_ple().encode_hc_down_q8_0_fast(
                enc,
                (weights_buf, d.hc_attn_down_off),
                (&st.scratch, off_xn),
                (&st.scratch, off_lo),
                (&st.scratch, off_inj),
                8192,
                256,
                4,
            );
            b(enc);
            ctx.mega().encode_mega_hc_up_mix_q4_k(
                enc,
                (weights_buf, d.hc_attn_up_off),
                (&st.scratch, off_lo),
                (&st.scratch, off_xn),
                (&st.scratch, off_mixed),
                256,
                2048,
                4,
            );
            b(enc);
            ctx.qsa_ple().encode_gdn_qkvz_ba_fast(
                enc,
                (weights_buf, d.attn_qkv_gate_off),
                (weights_buf, d.ssm_beta_alpha_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_qkvz),
                (&st.scratch, off_ba),
                2048,
                12288,
                64,
            );
            b(enc);
            ctx.qsa_ple().encode_gdn_step_fast(
                enc,
                (&st.scratch, off_qkvz),
                (&st.scratch, off_ba),
                (&st.conv_a, cv_off),
                (&st.conv_b, cv_off),
                (weights_buf, d.ssm_conv1d_off),
                (weights_buf, d.ssm_dt_off),
                (weights_buf, d.ssm_a_off),
                (&st.ssm_state, st_off),
                (&st.scratch, off_gdn_out),
                (&st.gdn_y_sq, 0),
                16,
                32,
                128,
                meta.rms_eps,
            );
            b(enc);
            ctx.qsa_ple().encode_gdn_ssm_out_evdn_fast(
                enc,
                (weights_buf, d.ssm_out_off),
                (&st.scratch, off_gdn_out),
                (&st.gdn_y_sq, 0),
                (&st.scratch, off_qkvz),
                (weights_buf, d.ssm_norm_off),
                (&st.scratch, off_blk_out),
                4096,
                2048,
                meta.rms_eps,
            );
            b(enc);
            ctx.mega().encode_mega_hc_post_norm(
                enc,
                (&st.scratch, off_res_hc),
                (&st.scratch, off_blk_out),
                (&st.scratch, off_inj),
                (weights_buf, d.hc_ffn_norm_off),
                (&st.scratch, off_xn),
                2048,
                4,
                meta.rms_eps,
            );
            b(enc);
            ctx.qsa_ple().encode_hc_down_q8_0_fast(
                enc,
                (weights_buf, d.hc_ffn_down_off),
                (&st.scratch, off_xn),
                (&st.scratch, off_lo),
                (&st.scratch, off_inj),
                8192,
                256,
                4,
            );
            b(enc);
            ctx.mega().encode_mega_hc_up_mix_q4_k(
                enc,
                (weights_buf, d.hc_ffn_up_off),
                (&st.scratch, off_lo),
                (&st.scratch, off_xn),
                (&st.scratch, off_mixed),
                256,
                2048,
                4,
            );
            b(enc);
            ctx.qsa_ple().encode_ffn_router_shexp_fast(
                enc,
                &rs,
                (weights_buf, d.ffn_gate_inp_off),
                (weights_buf, d.ffn_gate_inp_shexp_off),
                (weights_buf, d.ffn_gate_shexp_off),
                (weights_buf, d.ffn_up_shexp_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_router),
                (&st.scratch, off_sg),
                (&st.scratch, off_shexp_mid),
            );
            b(enc);
            ctx.moe().encode_route_top8(
                enc,
                (&st.scratch, off_router),
                (&st.scratch, off_exp_ids),
                (&st.scratch, off_exp_w),
                256,
                8,
            );
            ctx.qsa_ple().encode_ffn_shexp_down_fast(
                enc,
                &rs,
                (weights_buf, d.ffn_down_shexp_off),
                (&st.scratch, off_shexp_mid),
                (&st.scratch, off_sg),
                (&st.scratch, off_blk_out),
            );
            b(enc);
        }
    };
    time_serial("30L GDN fast chained (Serial)", 1072.2, &mut |enc| {
        chain_new(enc, false)
    });
    time_conc(
        "30L GDN fast chained (Concurrent+bar)",
        1072.2,
        &mut |enc| chain_new(enc, true),
    );
    let chain_best = |enc: &ComputeCommandEncoderRef, use_bar: bool| {
        let rs = RouterShexpArgs {
            n_embd: 2048,
            n_expert: 256,
            n_ff_shexp: 512,
            top_k: 8,
        };
        let b = |e: &ComputeCommandEncoderRef| {
            if use_bar {
                e.memory_barrier_with_resources(&[&st.scratch, &st.gdn_y_sq]);
            }
        };
        for &il in &gdn_indices {
            let d = &layer_descs[il];
            let cv_off = u64::from(d.gdn_slot) * 3 * 8192 * 4;
            let st_off = u64::from(d.gdn_slot) * 32 * 16384 * 4;
            ctx.mega().encode_mega_hc_post_norm(
                enc,
                (&st.scratch, off_res_hc),
                (&st.scratch, off_blk_out),
                (&st.scratch, off_inj),
                (weights_buf, d.hc_attn_norm_off),
                (&st.scratch, off_xn),
                2048,
                4,
                meta.rms_eps,
            );
            b(enc);
            ctx.qsa_ple().encode_hc_down_q8_0_fast(
                enc,
                (weights_buf, d.hc_attn_down_off),
                (&st.scratch, off_xn),
                (&st.scratch, off_lo),
                (&st.scratch, off_inj),
                8192,
                256,
                4,
            );
            b(enc);
            ctx.mega().encode_mega_hc_up_mix_q4_k(
                enc,
                (weights_buf, d.hc_attn_up_off),
                (&st.scratch, off_lo),
                (&st.scratch, off_xn),
                (&st.scratch, off_mixed),
                256,
                2048,
                4,
            );
            b(enc);
            ctx.mega().encode_mv_q4_k(
                enc,
                (weights_buf, d.attn_qkv_gate_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_qkvz),
                2048,
                12288,
                true,
            );
            ctx.mega().encode_mv_q8_0(
                enc,
                (weights_buf, d.ssm_beta_alpha_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_ba),
                2048,
                64,
                true,
            );
            b(enc);
            ctx.qsa_ple().encode_gdn_step_fast(
                enc,
                (&st.scratch, off_qkvz),
                (&st.scratch, off_ba),
                (&st.conv_a, cv_off),
                (&st.conv_b, cv_off),
                (weights_buf, d.ssm_conv1d_off),
                (weights_buf, d.ssm_dt_off),
                (weights_buf, d.ssm_a_off),
                (&st.ssm_state, st_off),
                (&st.scratch, off_gdn_out),
                (&st.gdn_y_sq, 0),
                16,
                32,
                128,
                meta.rms_eps,
            );
            b(enc);
            ctx.qsa_ple().encode_gdn_evdn_fast(
                enc,
                (&st.scratch, off_gdn_out),
                (&st.gdn_y_sq, 0),
                (&st.scratch, off_qkvz),
                (weights_buf, d.ssm_norm_off),
                (&st.scratch, off_gdn_out),
                meta.rms_eps,
            );
            b(enc);
            ctx.mega().encode_mv_q4_k(
                enc,
                (weights_buf, d.ssm_out_off),
                (&st.scratch, off_gdn_out),
                (&st.scratch, off_blk_out),
                4096,
                2048,
                false,
            );
            b(enc);
            ctx.mega().encode_mega_hc_post_norm(
                enc,
                (&st.scratch, off_res_hc),
                (&st.scratch, off_blk_out),
                (&st.scratch, off_inj),
                (weights_buf, d.hc_ffn_norm_off),
                (&st.scratch, off_xn),
                2048,
                4,
                meta.rms_eps,
            );
            b(enc);
            ctx.qsa_ple().encode_hc_down_q8_0_fast(
                enc,
                (weights_buf, d.hc_ffn_down_off),
                (&st.scratch, off_xn),
                (&st.scratch, off_lo),
                (&st.scratch, off_inj),
                8192,
                256,
                4,
            );
            b(enc);
            ctx.mega().encode_mega_hc_up_mix_q4_k(
                enc,
                (weights_buf, d.hc_ffn_up_off),
                (&st.scratch, off_lo),
                (&st.scratch, off_xn),
                (&st.scratch, off_mixed),
                256,
                2048,
                4,
            );
            b(enc);
            ctx.qsa_ple().encode_ffn_router_shexp_fast(
                enc,
                &rs,
                (weights_buf, d.ffn_gate_inp_off),
                (weights_buf, d.ffn_gate_inp_shexp_off),
                (weights_buf, d.ffn_gate_shexp_off),
                (weights_buf, d.ffn_up_shexp_off),
                (&st.scratch, off_mixed),
                (&st.scratch, off_router),
                (&st.scratch, off_sg),
                (&st.scratch, off_shexp_mid),
            );
            b(enc);
            ctx.moe().encode_route_top8(
                enc,
                (&st.scratch, off_router),
                (&st.scratch, off_exp_ids),
                (&st.scratch, off_exp_w),
                256,
                8,
            );
            ctx.qsa_ple().encode_ffn_shexp_down_fast(
                enc,
                &rs,
                (weights_buf, d.ffn_down_shexp_off),
                (&st.scratch, off_shexp_mid),
                (&st.scratch, off_sg),
                (&st.scratch, off_blk_out),
            );
            b(enc);
        }
    };
    time_serial("30L GDN BEST chained (Serial)", 1072.2, &mut |enc| {
        chain_best(enc, false)
    });
    time_conc(
        "30L GDN BEST chained (Concurrent+bar)",
        1072.2,
        &mut |enc| chain_best(enc, true),
    );
    time_serial("30x new parallel route_top8", 0.0, &mut |enc| {
        for _ in 0..30 {
            ctx.moe().encode_route_top8(
                enc,
                (&st.scratch, off_router),
                (&st.scratch, off_exp_ids),
                (&st.scratch, off_exp_w),
                256,
                8,
            );
        }
    });
}
