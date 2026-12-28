//! Real-weight Wave 10 Stage 2C-1 full 40-layer Qwen4-35B-A3B (`qwen4exp`) parity & decode benchmark.
//!
//! Usage:
//!   EVON_MODEL_DIR=/path/to/iq1-research-v1 \
//!     EVON_BENCH_JSON=experiments/data/wave10_stage2c1_qwen4_full40.json \
//!     cargo run --release -p evon-metal --example bench_qwen4_full40 --offline

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("bench_qwen4_full40 requires macOS Apple Silicon (Metal).");
}

#[cfg(target_os = "macos")]
fn main() {
    use std::path::PathBuf;
    use std::time::Instant;

    use evon_core::{
        dequantize_iq4_nl_row, output_hc_collapse_ref, ple_step_ref, qsa_attn_step_ref,
        qsa_build_sel_indices_ref, DType, PleLayerWeights, QsaCpuCache, QsaKvMode, QsaLayerWeights,
    };
    use evon_gguf::{qwen4_ple_ngram_hashes, EngramPleCache, GgufFile, Qwen4GgufMeta};
    use evon_metal::{
        command_buffer_gpu_seconds, moe_scratch_layout, EvonMetalContext, ModelHeadOffsets,
        OutputHcArgs, PersistentMoeLayerDesc, PleGateConvArgs, PleLayerOffsets, PleProjArgs,
        QsaAttnArgs, QsaLayerOffsets, QsaOutArgs, QsaPrepArgs, QsaProjArgs, QsaSelBatchArgs,
        Qwen4MetalState, TokEmbdArgs,
    };
    use metal::MTLResourceOptions;
    use serde_json::json;

    const M1_MAX_CEILING_GBS: f64 = 321.3;
    const M1_MAX_NOMINAL_GBS: f64 = 400.0;
    const WARMUP: usize = 3;
    const ITERS: usize = 10;

    fn phys_footprint_gib() -> f64 {
        let mut usage: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
        let pid = unsafe { libc::getpid() };
        // SAFETY: `usage` is a valid zero-initialized `rusage_info_v4` matching `RUSAGE_INFO_V4`.
        let rc = unsafe {
            libc::proc_pid_rusage(
                pid,
                libc::RUSAGE_INFO_V4,
                (&mut usage as *mut libc::rusage_info_v4).cast(),
            )
        };
        if rc == 0 {
            (usage.ri_phys_footprint as f64) / (1024.0 * 1024.0 * 1024.0)
        } else {
            0.0
        }
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    }

    fn read_f32_slice(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn max_rel(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs() / (1.0 + x.abs()))
            .fold(0.0f32, f32::max)
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot / (na.sqrt() * nb.sqrt())
        }
    }

    fn kld_softmax(p_logits: &[f32], q_logits: &[f32]) -> f64 {
        let max_p = p_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let max_q = q_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum_p: f64 = p_logits.iter().map(|&x| (f64::from(x) - max_p).exp()).sum();
        let sum_q: f64 = q_logits.iter().map(|&x| (f64::from(x) - max_q).exp()).sum();
        let lp_z = max_p + sum_p.ln();
        let lq_z = max_q + sum_q.ln();
        let mut kl = 0.0f64;
        for (&xp, &xq) in p_logits.iter().zip(q_logits.iter()) {
            let lp = f64::from(xp) - lp_z;
            let lq = f64::from(xq) - lq_z;
            let p = lp.exp();
            if p > 1e-12 {
                kl += p * (lp - lq);
            }
        }
        kl
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    let model_dir = std::env::var("EVON_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            eprintln!(
                "Error: set EVON_MODEL_DIR to directory containing evon-00001/00002-of-00002.gguf"
            );
            std::process::exit(2);
        });

    let t0 = Instant::now();
    let s1 = GgufFile::open(model_dir.join("evon-00001-of-00002.gguf")).expect("open shard 1");
    let s2 = GgufFile::open(model_dir.join("evon-00002-of-00002.gguf")).expect("open shard 2");
    let meta = Qwen4GgufMeta::from_gguf(&s1).expect("parse Qwen4GgufMeta");
    let ctx = EvonMetalContext::new().expect("init Metal");
    let zview = ctx.map_zero_copy(s1.as_bytes()).expect("zero-copy shard 1");

    let ple_tensor = s2
        .tensor("per_layer_token_embd.weight")
        .expect("missing per_layer_token_embd.weight in shard 2");
    let ple_base_off = s2.tensor_file_offset(ple_tensor).expect("ple base offset");
    let ple_row_bytes = (meta.ple_head_dim / 32) * 18; // IQ4_NL: 128/32 * 18 = 72 B
    let ple_n_rows = ple_tensor.dims[1] as usize;
    let mut ple_cache = EngramPleCache::open(
        model_dir.join("evon-00002-of-00002.gguf"),
        ple_base_off,
        ple_n_rows,
        ple_row_bytes,
        64 * 1024 * 1024,
    )
    .expect("open EngramPleCache");

    println!(
        "Device: {} | layers={} ({} GDN + {} QSA + PLE={:?}) | vocab={} | load={:.3}s | footprint={:.3} GiB",
        ctx.device_name(),
        meta.n_layers,
        meta.n_gdn_layers(),
        meta.n_qsa_layers(),
        meta.ple_layers,
        meta.n_vocab,
        t0.elapsed().as_secs_f64(),
        phys_footprint_gib(),
    );

    let resolve = |name: &str| {
        let info = s1
            .tensor(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        let off = s1.tensor_file_offset(info).expect("tensor offset");
        let len = s1.tensor_byte_len(info).expect("tensor byte len");
        let (buf, boff) = zview.resolve(off, len).expect("zero-copy resolve");
        (info, buf, boff, len)
    };

    let mut weights_buf_opt: Option<&metal::BufferRef> = None;
    let mut off_of = |name: &str| -> (u64, DType, u64) {
        let (info, buf, boff, len) = resolve(name);
        if let Some(sb) = weights_buf_opt {
            assert_eq!(sb.contents(), buf.contents(), "{name} spans views");
        } else {
            weights_buf_opt = Some(buf);
        }
        (boff, info.dtype, len as u64)
    };

    let mut layer_descs = Vec::with_capacity(meta.n_layers);
    let mut qsa_layers = Vec::with_capacity(meta.n_qsa_layers());
    let mut gdn_slot = 0u32;
    let mut qsa_slot = 0usize;
    let mut active_bytes_per_tok = 0u64;

    for il in 0..meta.n_layers {
        let p = |suf: &str| format!("blk.{il}.{suf}");
        let is_recr = meta.recurrent_layers[il];

        let (hc_ad, _, l1) = off_of(&p("hc_attn_down_inject.weight"));
        let (hc_au, _, l2) = off_of(&p("hc_attn_up.weight"));
        let (hc_an, _, _) = off_of(&p("hc_attn_norm.weight"));
        let (hc_fd, _, l3) = off_of(&p("hc_ffn_down_inject.weight"));
        let (hc_fu, _, l4) = off_of(&p("hc_ffn_up.weight"));
        let (hc_fn, _, _) = off_of(&p("hc_ffn_norm.weight"));
        active_bytes_per_tok += l1 + l2 + l3 + l4;

        let (qkv_off, ba_off, cv_off, dt_off, a_off, sn_off, so_off, cur_gdn_slot) = if is_recr {
            let s = gdn_slot;
            gdn_slot += 1;
            let (qkv, _, a) = off_of(&p("attn_qkv_gate.weight"));
            let (ba, _, b) = off_of(&p("ssm_beta_alpha.weight"));
            let (cv, _, _) = off_of(&p("ssm_conv1d.weight"));
            let (dt, _, _) = off_of(&p("ssm_dt.bias"));
            let (sa, _, _) = off_of(&p("ssm_a"));
            let (sn, _, _) = off_of(&p("ssm_norm.weight"));
            let (so, _, c) = off_of(&p("ssm_out.weight"));
            active_bytes_per_tok += a + b + c;
            (qkv, ba, cv, dt, sa, sn, so, s)
        } else {
            let qs = qsa_slot;
            qsa_slot += 1;
            let (aq, _, lq) = off_of(&p("attn_q.weight"));
            let (ak, _, lk) = off_of(&p("attn_k.weight"));
            let (av, _, lv) = off_of(&p("attn_v.weight"));
            let (ao, _, lo) = off_of(&p("attn_output.weight"));
            let (qn, _, _) = off_of(&p("attn_q_norm.weight"));
            let (kn, _, _) = off_of(&p("attn_k_norm.weight"));
            let (iq, _, liq) = off_of(&p("indexer.q_proj.weight"));
            let (ik, _, lik) = off_of(&p("indexer.k_proj.weight"));
            let (iqn, _, _) = off_of(&p("indexer.q_norm.weight"));
            let (ikn, _, _) = off_of(&p("indexer.k_norm.weight"));
            active_bytes_per_tok += lq + lk + lv + lo + liq + lik;
            qsa_layers.push(QsaLayerOffsets {
                layer_idx: il,
                qsa_slot: qs,
                attn_q_off: aq,
                attn_k_off: ak,
                attn_v_off: av,
                attn_out_off: ao,
                q_norm_off: qn,
                k_norm_off: kn,
                idx_q_off: iq,
                idx_k_off: ik,
                idx_q_norm_off: iqn,
                idx_k_norm_off: ikn,
            });
            (0, 0, 0, 0, 0, 0, 0, 0)
        };

        let (r_off, _, lr) = off_of(&p("ffn_gate_inp.weight"));
        let (sg_off, _, _) = off_of(&p("ffn_gate_inp_shexp.weight"));
        let (gs_off, _, lgs) = off_of(&p("ffn_gate_shexp.weight"));
        let (us_off, _, lus) = off_of(&p("ffn_up_shexp.weight"));
        let (ds_off, _, lds) = off_of(&p("ffn_down_shexp.weight"));
        let (ge_off, ge_dt, lge) = off_of(&p("ffn_gate_exps.weight"));
        let (ue_off, _, lue) = off_of(&p("ffn_up_exps.weight"));
        let (de_off, de_dt, lde) = off_of(&p("ffn_down_exps.weight"));

        let ge_exp_bytes = lge / (meta.n_expert as u64);
        let de_exp_bytes = lde / (meta.n_expert as u64);
        active_bytes_per_tok += lr
            + lgs
            + lus
            + lds
            + (ge_exp_bytes + lue / (meta.n_expert as u64) + de_exp_bytes)
                * (meta.n_expert_used as u64);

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
            moe_gate_exp_bytes: ge_exp_bytes,
            moe_down_exp_bytes: de_exp_bytes,
            moe_gate_dtype: match ge_dt {
                DType::Iq2Xxs => 16,
                DType::Iq2Xs => 17,
                DType::Iq1S => 19,
                DType::Iq1M => 29,
                DType::Q4K => 12,
                other => panic!("unexpected moe gate dtype {other:?}"),
            },
            moe_down_dtype: match de_dt {
                DType::Iq2Xxs => 16,
                DType::Iq2Xs => 17,
                DType::Iq1S => 19,
                DType::Iq1M => 29,
                DType::Q4K => 12,
                other => panic!("unexpected moe down dtype {other:?}"),
            },
            n_ff_exp: meta.n_ff_exp as u32,
            _pad_moe: 0,
        });
    }

    let ple_offsets = if let Some(&il) = meta.ple_layers.first() {
        let p = |suf: &str| format!("blk.{il}.{suf}");
        let (k, _, lk) = off_of(&p("ple_key.weight"));
        let (v, _, lv) = off_of(&p("ple_value.weight"));
        let (nk, _, _) = off_of(&p("ple_norm_key.weight"));
        let (nq, _, _) = off_of(&p("ple_norm_query.weight"));
        let (nc, _, _) = off_of(&p("ple_norm_conv.weight"));
        let (c1, _, lc) = off_of(&p("ple_conv1d.weight"));
        active_bytes_per_tok += lk + lv + lc;
        Some(PleLayerOffsets {
            layer_idx: il,
            key_off: k,
            value_off: v,
            norm_key_off: nk,
            norm_query_off: nq,
            norm_conv_off: nc,
            conv1d_off: c1,
        })
    } else {
        None
    };

    let (tok_off, tok_dt, _) = off_of("token_embd.weight");
    assert_eq!(tok_dt, DType::Iq4Nl);
    let (ohc_n, _, _) = off_of("output_hc_norm.weight");
    let (ohc_d, ohc_d_dt, ld) = off_of("output_hc_down.weight");
    let (ohc_u, ohc_u_dt, lu) = off_of("output_hc_up.weight");
    assert_eq!(ohc_d_dt, DType::Q8_0);
    assert_eq!(ohc_u_dt, DType::Q8_0);
    let (out_w, out_dt, lo) = off_of("output.weight");
    assert_eq!(out_dt, DType::Q5K);
    active_bytes_per_tok += ld + lu + lo;

    let head = ModelHeadOffsets {
        token_embd_off: tok_off,
        output_hc_norm_off: ohc_n,
        output_hc_down_off: ohc_d,
        output_hc_up_off: ohc_u,
        output_weight_off: out_w,
    };
    let weights_buf = weights_buf_opt.unwrap();
    let opts = MTLResourceOptions::StorageModeShared;

    // Helper: gather 2048-float PLE embedding from shard 2 via bounded EngramPleCache.
    let mut gather_ple = |tokens: &[i32], pos: usize| -> Vec<f32> {
        let ids = qwen4_ple_ngram_hashes(
            tokens,
            pos,
            meta.ple_eos_token_id,
            &meta.ple_layer_multipliers,
            &meta.ple_head_vocab_sizes,
            &meta.ple_head_offsets,
            meta.ple_heads_per_ngram,
        );
        let mut out = vec![0.0f32; meta.n_embd];
        for (h, &rid) in ids.iter().enumerate() {
            let raw = ple_cache.get_row(rid as usize).expect("ple pread");
            let dst = &mut out[h * meta.ple_head_dim..(h + 1) * meta.ple_head_dim];
            dequantize_iq4_nl_row(raw, dst).expect("dequantize ple IQ4_NL");
        }
        out
    };

    // -----------------------------------------------------------------------
    // 1. Real-Weight Component Parity Checks (max_rel < 1e-4 hard gate)
    // -----------------------------------------------------------------------
    let test_tokens = [100i32, 200, 300, 400, 500];
    let tok_info = s1.tensor("token_embd.weight").unwrap();
    let tok_raw = s1.tensor_exact_bytes(tok_info).unwrap();
    let tok_row_bytes = (meta.n_embd / 32) * 18;
    let mut emb_cpu = vec![0.0f32; meta.n_embd];
    dequantize_iq4_nl_row(
        &tok_raw[test_tokens[0] as usize * tok_row_bytes
            ..(test_tokens[0] as usize + 1) * tok_row_bytes],
        &mut emb_cpu,
    )
    .unwrap();

    let b_scr = ctx
        .device()
        .new_buffer((moe_scratch_layout::TOTAL_MOE_FLOATS * 4) as u64, opts);
    {
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        ctx.qsa_ple().encode_token_embd(
            enc,
            &TokEmbdArgs {
                token_id: test_tokens[0] as u32,
                n_embd: meta.n_embd as u32,
                hc_mult: meta.hc_mult as u32,
                fuse_hc_norm: 1,
                rms_eps: meta.rms_eps,
                _pad: 0,
            },
            (weights_buf, head.token_embd_off),
            (weights_buf, layer_descs[0].hc_attn_norm_off),
            (&b_scr, 0),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }
    let emb_gpu =
        unsafe { std::slice::from_raw_parts(b_scr.contents().cast::<f32>(), meta.n_embd) };
    let emb_rel = max_rel(&emb_cpu, emb_gpu);
    println!(
        "[Parity] token_embd IQ4_NL (tok={}): max_rel={emb_rel:.3e}",
        test_tokens[0]
    );
    assert!(emb_rel < 1e-5, "token_embd parity failed: {emb_rel}");

    // 1B. Real-weight blk.1 Engram PLE parity
    let ple_off = ple_offsets.as_ref().unwrap();
    let ple_emb_0 = gather_ple(&test_tokens, 0);
    let mut res_hc_cpu: Vec<f32> = (0..4).flat_map(|_| emb_cpu.iter().copied()).collect();
    let mut ple_state_cpu = vec![0.0f32; meta.ple_conv_hist() * meta.n_embd * meta.hc_mult];
    let pw = PleLayerWeights {
        key_bf16: s1
            .tensor_exact_bytes(s1.tensor("blk.1.ple_key.weight").unwrap())
            .unwrap(),
        value_bf16: s1
            .tensor_exact_bytes(s1.tensor("blk.1.ple_value.weight").unwrap())
            .unwrap(),
        norm_key: &read_f32_slice(
            s1.tensor_exact_bytes(s1.tensor("blk.1.ple_norm_key.weight").unwrap())
                .unwrap(),
        ),
        norm_query: &read_f32_slice(
            s1.tensor_exact_bytes(s1.tensor("blk.1.ple_norm_query.weight").unwrap())
                .unwrap(),
        ),
        norm_conv: &read_f32_slice(
            s1.tensor_exact_bytes(s1.tensor("blk.1.ple_norm_conv.weight").unwrap())
                .unwrap(),
        ),
        conv1d_f16: s1
            .tensor_exact_bytes(s1.tensor("blk.1.ple_conv1d.weight").unwrap())
            .unwrap(),
    };
    ple_step_ref(
        &ple_emb_0,
        &mut res_hc_cpu,
        &mut ple_state_cpu,
        &pw,
        meta.n_embd,
        meta.hc_mult,
        meta.ple_conv_kernel,
        meta.ple_ngram_size,
        meta.rms_eps,
    )
    .unwrap();

    let b_ple_emb = ctx.device().new_buffer_with_data(
        ple_emb_0.as_ptr().cast(),
        (ple_emb_0.len() * 4) as u64,
        opts,
    );
    let b_ple_k = ctx.device().new_buffer(8192 * 4, opts);
    let b_ple_v = ctx.device().new_buffer(2048 * 4, opts);
    let b_ple_st = ctx.device().new_buffer((9 * 8192 * 4) as u64, opts);
    unsafe { std::ptr::write_bytes(b_ple_st.contents().cast::<u8>(), 0, 9 * 8192 * 4) };
    {
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        ctx.qsa_ple().encode_ple_proj(
            enc,
            &PleProjArgs {
                n_embd: 2048,
                hc_mult: 4,
                _pad0: 0,
                _pad1: 0,
            },
            (weights_buf, ple_off.key_off),
            (weights_buf, ple_off.value_off),
            (&b_ple_emb, 0),
            (&b_ple_k, 0),
            (&b_ple_v, 0),
        );
        enc.memory_barrier_with_resources(&[&b_ple_k, &b_ple_v]);
        ctx.qsa_ple().encode_ple_gate_conv(
            enc,
            &PleGateConvArgs {
                n_embd: 2048,
                hc_mult: 4,
                conv_kernel: 4,
                ngram_size: 3,
                fuse_hc_norm: 1,
                rms_eps: meta.rms_eps,
                _pad0: 0,
                _pad1: 0,
            },
            (&b_ple_k, 0),
            (&b_ple_v, 0),
            (weights_buf, ple_off.norm_key_off),
            (weights_buf, ple_off.norm_query_off),
            (weights_buf, ple_off.norm_conv_off),
            (weights_buf, ple_off.conv1d_off),
            (weights_buf, layer_descs[1].hc_attn_norm_off),
            (&b_ple_st, 0),
            (&b_scr, 0),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }
    let ple_gpu = unsafe { std::slice::from_raw_parts(b_scr.contents().cast::<f32>(), 8192) };
    let ple_rel = max_rel(&res_hc_cpu, ple_gpu);
    println!("[Parity] blk.1 Engram PLE (shard 2 pread): max_rel={ple_rel:.3e}");
    assert!(ple_rel < 1e-4, "PLE parity failed: {ple_rel}");

    // 1C. Real-weight blk.3 QSA full attention over pos=0..5 (triggers kpool=4 pooling at pos=3!)
    let q3 = &qsa_layers[0];
    let q3_qn = read_f32_slice(
        s1.tensor_exact_bytes(s1.tensor("blk.3.attn_q_norm.weight").unwrap())
            .unwrap(),
    );
    let q3_kn = read_f32_slice(
        s1.tensor_exact_bytes(s1.tensor("blk.3.attn_k_norm.weight").unwrap())
            .unwrap(),
    );
    let q3_iqn = read_f32_slice(
        s1.tensor_exact_bytes(s1.tensor("blk.3.indexer.q_norm.weight").unwrap())
            .unwrap(),
    );
    let q3_ikn = read_f32_slice(
        s1.tensor_exact_bytes(s1.tensor("blk.3.indexer.k_norm.weight").unwrap())
            .unwrap(),
    );
    let q3_w = QsaLayerWeights {
        attn_q_q5k: s1
            .tensor_exact_bytes(s1.tensor("blk.3.attn_q.weight").unwrap())
            .unwrap(),
        attn_k_q5k: s1
            .tensor_exact_bytes(s1.tensor("blk.3.attn_k.weight").unwrap())
            .unwrap(),
        attn_v_q5k: s1
            .tensor_exact_bytes(s1.tensor("blk.3.attn_v.weight").unwrap())
            .unwrap(),
        attn_out_q5k: s1
            .tensor_exact_bytes(s1.tensor("blk.3.attn_output.weight").unwrap())
            .unwrap(),
        attn_q_norm: &q3_qn,
        attn_k_norm: &q3_kn,
        idx_q_bf16: s1
            .tensor_exact_bytes(s1.tensor("blk.3.indexer.q_proj.weight").unwrap())
            .unwrap(),
        idx_k_bf16: s1
            .tensor_exact_bytes(s1.tensor("blk.3.indexer.k_proj.weight").unwrap())
            .unwrap(),
        idx_q_norm: &q3_iqn,
        idx_k_norm: &q3_ikn,
    };

    let mut qsa_par_results = serde_json::Map::new();
    for &kv_mode in &[QsaKvMode::F16, QsaKvMode::HadamardQ4_0] {
        let mut cpu_cache = QsaCpuCache::new(64, 2, 256, 128, 4);
        let elem_b = if kv_mode == QsaKvMode::F16 {
            512u64
        } else {
            144u64
        };
        let b_kvk = ctx.device().new_buffer(2 * 64 * elem_b, opts);
        let b_kvv = ctx.device().new_buffer(2 * 64 * elem_b, opts);
        let b_ring = ctx.device().new_buffer(4 * 128 * 4, opts);
        let b_pool = ctx.device().new_buffer(16 * 128 * 2, opts);
        let b_qt = ctx.device().new_buffer(40_960 * 4, opts);
        let b_sc = ctx.device().new_buffer(16 * 4, opts);
        let b_sel = ctx.device().new_buffer(32 * 4, opts);
        let b_x = ctx.device().new_buffer(2048 * 4, opts);
        let b_out = ctx.device().new_buffer(2048 * 4, opts);

        let mut worst_rel = 0.0f32;
        for step in 0..6usize {
            let x: Vec<f32> = (0..2048)
                .map(|i| ((i as f32 * 0.013 + step as f32 * 0.7).sin()) * 0.3)
                .collect();
            unsafe {
                std::ptr::copy_nonoverlapping(x.as_ptr(), b_x.contents().cast::<f32>(), 2048);
            }
            let pos4 = [step as i32; 4];
            let cpu_out = qsa_attn_step_ref(
                &x,
                &q3_w,
                &mut cpu_cache,
                pos4,
                step,
                2048,
                16,
                4,
                64,
                meta.rope_sections,
                meta.rope_freq_base,
                2048,
                meta.rms_eps,
                kv_mode,
            )
            .unwrap();

            let o_qfull = 0u64;
            let o_k = 8192 * 4;
            let o_v = (8192 + 512) * 4;
            let o_iq_raw = (8192 + 1024) * 4;
            let o_q = (8192 + 1536) * 4;
            let o_gate = (8192 + 1536 + 4096) * 4;
            let o_iq = (8192 + 1536 + 8192) * 4;
            let o_ag = (8192 + 1536 + 8192 + 512) * 4;
            let o_po = (8192 + 1536 + 8192 + 512 + 4096) * 4;
            let o_pml = (8192 + 1536 + 8192 + 512 + 4096 + 32_768) * 4;

            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            ctx.qsa_ple().encode_qsa_qkv_idx_proj(
                enc,
                &QsaProjArgs {
                    n_embd: 2048,
                    q_full_dim: 8192,
                    kv_dim: 512,
                    idx_q_dim: 512,
                    idx_k_dim: 128,
                    ring_slot: (step % 4) as u32,
                    _pad0: 0,
                    _pad1: 0,
                },
                (weights_buf, q3.attn_q_off),
                (weights_buf, q3.attn_k_off),
                (weights_buf, q3.attn_v_off),
                (weights_buf, q3.idx_q_off),
                (weights_buf, q3.idx_k_off),
                (&b_x, 0),
                (&b_qt, o_qfull),
                (&b_qt, o_k),
                (&b_qt, o_v),
                (&b_qt, o_iq_raw),
                (&b_ring, 0),
            );
            enc.memory_barrier_with_resources(&[&b_qt, &b_ring]);
            ctx.qsa_ple().encode_qsa_prep(
                enc,
                &QsaPrepArgs {
                    seq_pos: step as u32,
                    max_ctx: 64,
                    n_head: 16,
                    n_head_kv: 2,
                    head_dim: 256,
                    n_idx_head: 4,
                    idx_dim: 128,
                    kpool: 4,
                    n_rot: 64,
                    kv_mode: kv_mode as u32,
                    rope_freq_base: meta.rope_freq_base,
                    rms_eps: meta.rms_eps,
                    pos: pos4,
                    sections: meta.rope_sections,
                },
                (&b_qt, o_qfull),
                (&b_qt, o_k),
                (&b_qt, o_v),
                (&b_qt, o_iq_raw),
                (&b_ring, 0),
                (weights_buf, q3.q_norm_off),
                (weights_buf, q3.k_norm_off),
                (weights_buf, q3.idx_q_norm_off),
                (weights_buf, q3.idx_k_norm_off),
                (&b_qt, o_q),
                (&b_qt, o_gate),
                (&b_qt, o_iq),
                (&b_kvk, 0),
                (&b_kvv, 0),
                (&b_pool, 0),
            );
            enc.memory_barrier_with_resources(&[&b_qt, &b_kvk, &b_kvv, &b_pool]);
            ctx.qsa_ple().encode_qsa_selvec_1tg(
                enc,
                &QsaSelBatchArgs {
                    seq_pos0: step as u32,
                    kpool: 4,
                    n_top_pool: 512,
                    n_tok: 1,
                    score_stride: 16,
                    sel_stride: 32,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&b_sc, 0),
                (&b_sel, 0),
            );
            enc.memory_barrier_with_resources(&[&b_sel]);
            ctx.qsa_ple().encode_qsa_gqa(
                enc,
                &QsaAttnArgs {
                    max_ctx: 64,
                    n_head: 16,
                    n_head_kv: 2,
                    head_dim: 256,
                    n_sel_padded: 32,
                    n_splits: 1,
                    kv_mode: kv_mode as u32,
                    kq_scale: 1.0 / 16.0,
                },
                (&b_qt, o_q),
                (&b_qt, o_gate),
                (&b_kvk, 0),
                (&b_kvv, 0),
                (&b_sel, 0),
                (&b_qt, o_po),
                (&b_qt, o_pml),
                (&b_qt, o_ag),
            );
            enc.memory_barrier_with_resources(&[&b_qt]);
            ctx.qsa_ple().encode_qsa_out_proj(
                enc,
                &QsaOutArgs { k: 4096, n: 2048 },
                (weights_buf, q3.attn_out_off),
                (&b_qt, o_ag),
                (&b_out, 0),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let gpu_out =
                unsafe { std::slice::from_raw_parts(b_out.contents().cast::<f32>(), 2048) };
            worst_rel = worst_rel.max(max_rel(&cpu_out, gpu_out));
        }
        println!("[Parity] blk.3 QSA ({kv_mode:?}, 6 steps w/ kpool=4): max_rel={worst_rel:.3e}");
        assert!(
            worst_rel < 1e-4,
            "QSA {kv_mode:?} parity failed: {worst_rel}"
        );
        qsa_par_results.insert(format!("{kv_mode:?}"), json!(worst_rel));
    }

    // 1D. Real-weight output_hc collapse parity
    let ohc_norm_v = read_f32_slice(
        s1.tensor_exact_bytes(s1.tensor("output_hc_norm.weight").unwrap())
            .unwrap(),
    );
    let ohc_down_raw = s1
        .tensor_exact_bytes(s1.tensor("output_hc_down.weight").unwrap())
        .unwrap();
    let ohc_up_raw = s1
        .tensor_exact_bytes(s1.tensor("output_hc_up.weight").unwrap())
        .unwrap();
    let ohc_cpu = output_hc_collapse_ref(
        &res_hc_cpu,
        &ohc_norm_v,
        ohc_down_raw,
        ohc_up_raw,
        2048,
        4,
        256,
        meta.rms_eps,
    )
    .unwrap();
    {
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        ctx.qsa_ple().encode_output_hc(
            enc,
            &OutputHcArgs {
                n_embd: 2048,
                hc_mult: 4,
                hc_lr: 256,
                rms_eps: meta.rms_eps,
            },
            (weights_buf, head.output_hc_norm_off),
            (weights_buf, head.output_hc_down_off),
            (weights_buf, head.output_hc_up_off),
            (&b_scr, 0),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }
    let ohc_gpu = unsafe {
        std::slice::from_raw_parts(
            b_scr
                .contents()
                .cast::<f32>()
                .add(moe_scratch_layout::OFF_MIXED),
            2048,
        )
    };
    let ohc_rel = max_rel(&ohc_cpu, ohc_gpu);
    println!("[Parity] output_hc (Q8_0 down/up): max_rel={ohc_rel:.3e}");
    assert!(ohc_rel < 1e-4, "output_hc parity failed: {ohc_rel}");

    // -----------------------------------------------------------------------
    // 2. Full 40-Layer Real-Weight Multi-Token Run: Persistent vs Fast L1-Cached
    // -----------------------------------------------------------------------
    let mut run_seq = |kv_mode: QsaKvMode, use_fast: bool| -> Vec<f32> {
        let mut st = Qwen4MetalState::new(
            ctx.device(),
            &layer_descs,
            meta.n_gdn_layers(),
            meta.n_qsa_layers(),
            64,
            kv_mode,
            meta.n_vocab,
        );
        let mut last_logits = Vec::new();
        for (step, &tok) in test_tokens.iter().enumerate() {
            let pe = gather_ple(&test_tokens, step);
            st.write_ple_emb(&pe);
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            if use_fast {
                st.encode_full_40l_forward_fast(
                    &ctx,
                    enc,
                    weights_buf,
                    &layer_descs,
                    &qsa_layers,
                    ple_offsets.as_ref(),
                    &head,
                    tok as u32,
                    step as u32,
                    [step as i32; 4],
                    meta.rope_sections,
                    meta.rope_freq_base,
                    meta.indexer_top_k as u32,
                    meta.indexer_kpool as u32,
                    meta.n_expert as u32,
                    meta.n_expert_used as u32,
                    meta.rms_eps,
                );
            } else {
                st.encode_full_40l_forward(
                    &ctx,
                    enc,
                    weights_buf,
                    &layer_descs,
                    &qsa_layers,
                    ple_offsets.as_ref(),
                    &head,
                    tok as u32,
                    step as u32,
                    [step as i32; 4],
                    meta.rope_sections,
                    meta.rope_freq_base,
                    meta.indexer_top_k as u32,
                    meta.indexer_kpool as u32,
                    meta.n_expert as u32,
                    meta.n_expert_used as u32,
                    meta.rms_eps,
                    640,
                );
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            last_logits = st.read_logits(meta.n_vocab);
            assert!(
                last_logits.iter().all(|v| v.is_finite()),
                "non-finite logits at step {step}"
            );
        }
        last_logits
    };

    let logits_f16_pers = run_seq(QsaKvMode::F16, false);
    let logits_f16 = run_seq(QsaKvMode::F16, true);
    let logits_had = run_seq(QsaKvMode::HadamardQ4_0, true);
    let fast_vs_pers_rel = max_rel(&logits_f16_pers, &logits_f16);
    let cos_kv = cosine_sim(&logits_f16, &logits_had);
    let kld_kv = kld_softmax(&logits_f16, &logits_had);
    let arg_f16 = argmax(&logits_f16);
    let arg_had = argmax(&logits_had);
    println!(
        "[Parity] Fast L1-cached vs Persistent (40L 5-tok F16): max_rel={fast_vs_pers_rel:.3e} | argmax_pers={} argmax_fast={arg_f16}",
        argmax(&logits_f16_pers)
    );
    assert!(
        fast_vs_pers_rel < 1e-3 && argmax(&logits_f16_pers) == arg_f16,
        "fast vs persistent mismatch: rel={fast_vs_pers_rel}"
    );
    println!(
        "[Full 40L 5-tok FAST] F16 argmax={arg_f16} ({:.3}) | Had+Q4_0 argmax={arg_had} ({:.3}) | cos={cos_kv:.6} | KLD={kld_kv:.6}",
        logits_f16[arg_f16], logits_had[arg_had]
    );

    // 20-run deterministic repeatability check on winning persistent no-barrier path
    let mut rep_max_rel = 0.0f32;
    {
        let mut st = Qwen4MetalState::new(
            ctx.device(),
            &layer_descs,
            meta.n_gdn_layers(),
            meta.n_qsa_layers(),
            64,
            QsaKvMode::F16,
            meta.n_vocab,
        );
        let pe = gather_ple(&test_tokens, 0);
        let mut ref_l = Vec::new();
        for r in 0..20 {
            st.reset();
            st.write_ple_emb(&pe);
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            st.encode_full_40l_forward(
                &ctx,
                enc,
                weights_buf,
                &layer_descs,
                &qsa_layers,
                ple_offsets.as_ref(),
                &head,
                test_tokens[0] as u32,
                0,
                [0; 4],
                meta.rope_sections,
                meta.rope_freq_base,
                meta.indexer_top_k as u32,
                meta.indexer_kpool as u32,
                meta.n_expert as u32,
                meta.n_expert_used as u32,
                meta.rms_eps,
                640,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let cur = st.read_logits(meta.n_vocab);
            if r == 0 {
                ref_l = cur;
            } else {
                rep_max_rel = rep_max_rel.max(max_rel(&ref_l, &cur));
            }
        }
    }
    println!("[Repeatability] 20x persistent no-barrier 40L: max_rel={rep_max_rel:.3e}");
    assert_eq!(
        rep_max_rel, 0.0,
        "non-deterministic persistent path detected!"
    );

    // 5-token F16 parity + 20-run deterministic repeatability check for `fast_l1_conc`
    let (conc_vs_pers_rel, conc_arg_f16) = {
        let mut st = Qwen4MetalState::new(
            ctx.device(),
            &layer_descs,
            meta.n_gdn_layers(),
            meta.n_qsa_layers(),
            64,
            QsaKvMode::F16,
            meta.n_vocab,
        );
        let mut last_logits = Vec::new();
        for (step, &tok) in test_tokens.iter().enumerate() {
            let pe = gather_ple(&test_tokens, step);
            st.write_ple_emb(&pe);
            let cb = ctx.queue().new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
            st.encode_full_40l_forward_fast_ex(
                &ctx,
                enc,
                weights_buf,
                &layer_descs,
                &qsa_layers,
                ple_offsets.as_ref(),
                &head,
                tok as u32,
                step as u32,
                [step as i32; 4],
                meta.rope_sections,
                meta.rope_freq_base,
                meta.indexer_top_k as u32,
                meta.indexer_kpool as u32,
                meta.n_expert as u32,
                meta.n_expert_used as u32,
                meta.rms_eps,
                true,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            last_logits = st.read_logits(meta.n_vocab);
            assert!(
                last_logits.iter().all(|v| v.is_finite()),
                "non-finite concurrent logits at step {step}"
            );
        }
        (
            max_rel(&logits_f16_pers, &last_logits),
            argmax(&last_logits),
        )
    };
    println!(
        "[Parity] Concurrent L1 vs Persistent (40L 5-tok F16): max_rel={conc_vs_pers_rel:.3e} | argmax_pers={} argmax_conc={conc_arg_f16}",
        argmax(&logits_f16_pers)
    );
    assert!(
        conc_vs_pers_rel < 1e-4 && conc_arg_f16 == 264,
        "concurrent vs persistent parity failed: rel={conc_vs_pers_rel} argmax={conc_arg_f16}"
    );

    let mut conc_rep_max_rel = 0.0f32;
    {
        let mut st = Qwen4MetalState::new(
            ctx.device(),
            &layer_descs,
            meta.n_gdn_layers(),
            meta.n_qsa_layers(),
            64,
            QsaKvMode::F16,
            meta.n_vocab,
        );
        let pe = gather_ple(&test_tokens, 0);
        let mut ref_l = Vec::new();
        for r in 0..20 {
            st.reset();
            st.write_ple_emb(&pe);
            let cb = ctx.queue().new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
            st.encode_full_40l_forward_fast_ex(
                &ctx,
                enc,
                weights_buf,
                &layer_descs,
                &qsa_layers,
                ple_offsets.as_ref(),
                &head,
                test_tokens[0] as u32,
                0,
                [0; 4],
                meta.rope_sections,
                meta.rope_freq_base,
                meta.indexer_top_k as u32,
                meta.indexer_kpool as u32,
                meta.n_expert as u32,
                meta.n_expert_used as u32,
                meta.rms_eps,
                true,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let cur = st.read_logits(meta.n_vocab);
            if r == 0 {
                ref_l = cur;
            } else {
                conc_rep_max_rel = conc_rep_max_rel.max(max_rel(&ref_l, &cur));
            }
        }
    }
    println!("[Repeatability] 20x fast_l1_conc 40L: max_rel={conc_rep_max_rel:.3e}");
    assert_eq!(
        conc_rep_max_rel, 0.0,
        "non-deterministic fast_l1_conc path detected!"
    );

    // -----------------------------------------------------------------------
    // 3. Full 40-Layer Real-Weight Decode Benchmarks (short pos=64 & 64K sparse!)
    // -----------------------------------------------------------------------
    let mut bench_mode = |label: &str,
                          max_ctx: usize,
                          seq_pos: u32,
                          kv_mode: QsaKvMode,
                          mode: u8|
     -> serde_json::Value {
        let mut st = Qwen4MetalState::new(
            ctx.device(),
            &layer_descs,
            meta.n_gdn_layers(),
            meta.n_qsa_layers(),
            max_ctx,
            kv_mode,
            meta.n_vocab,
        );
        let pe = gather_ple(&test_tokens, 4);
        st.write_ple_emb(&pe);
        let mut times_ms = Vec::with_capacity(ITERS);
        for i in 0..(WARMUP + ITERS) {
            let cb = ctx.queue().new_command_buffer();
            let enc = if mode == 2 {
                cb.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent)
            } else {
                cb.new_compute_command_encoder()
            };
            if mode >= 1 {
                st.encode_full_40l_forward_fast_ex(
                    &ctx,
                    enc,
                    weights_buf,
                    &layer_descs,
                    &qsa_layers,
                    ple_offsets.as_ref(),
                    &head,
                    test_tokens[4] as u32,
                    seq_pos,
                    [seq_pos as i32; 4],
                    meta.rope_sections,
                    meta.rope_freq_base,
                    meta.indexer_top_k as u32,
                    meta.indexer_kpool as u32,
                    meta.n_expert as u32,
                    meta.n_expert_used as u32,
                    meta.rms_eps,
                    mode == 2,
                );
            } else {
                st.encode_full_40l_forward(
                    &ctx,
                    enc,
                    weights_buf,
                    &layer_descs,
                    &qsa_layers,
                    ple_offsets.as_ref(),
                    &head,
                    test_tokens[4] as u32,
                    seq_pos,
                    [seq_pos as i32; 4],
                    meta.rope_sections,
                    meta.rope_freq_base,
                    meta.indexer_top_k as u32,
                    meta.indexer_kpool as u32,
                    meta.n_expert as u32,
                    meta.n_expert_used as u32,
                    meta.rms_eps,
                    640,
                );
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let ms = command_buffer_gpu_seconds(cb) * 1000.0;
            if i >= WARMUP {
                times_ms.push(ms);
            }
        }
        let med_ms = median(times_ms);
        let tok_s = 1000.0 / med_ms;
        let n_sel_eff = (seq_pos as u64 + 1).min(2051);
        let kv_read_bytes = 10u64 * 2u64 * 2u64 * n_sel_eff * st.kv_elem_bytes;
        let idx_read_bytes = if (seq_pos + 1) / 4 > 512 {
            10u64 * ((seq_pos as u64 + 1) / 4) * 128u64 * 2u64
        } else {
            0
        };
        let total_bytes = active_bytes_per_tok + kv_read_bytes + idx_read_bytes;
        let gbs = (total_bytes as f64 / 1e9) / (med_ms / 1000.0);
        let foot = phys_footprint_gib();
        let state_mib = st.state_bytes() as f64 / (1024.0 * 1024.0);
        println!(
            "[Bench {label}] med={med_ms:.3} ms | {tok_s:.2} tok/s | {:.2} MB/tok | {gbs:.1} GB/s ({:.1}% ceil / {:.1}% nom) | state={state_mib:.1} MiB | phys={foot:.3} GiB",
            total_bytes as f64 / 1e6,
            100.0 * gbs / M1_MAX_CEILING_GBS,
            100.0 * gbs / M1_MAX_NOMINAL_GBS,
        );
        assert!(
            foot <= 12.0,
            "phys_footprint {foot:.3} GiB exceeded 12.0 GiB hard gate!"
        );
        json!({
            "label": label,
            "mode": match mode {
                2 => "fast_l1_concurrent",
                1 => "fast_l1_serial",
                _ => "persistent_pre_moe",
            },
            "max_ctx": max_ctx,
            "seq_pos": seq_pos,
            "kv_mode": format!("{kv_mode:?}"),
            "median_ms": med_ms,
            "tok_per_s": tok_s,
            "active_bytes_per_tok": total_bytes,
            "bw_gbs": gbs,
            "pct_ceil_321_3": 100.0 * gbs / M1_MAX_CEILING_GBS,
            "pct_nom_400_0": 100.0 * gbs / M1_MAX_NOMINAL_GBS,
            "state_mib": state_mib,
            "phys_footprint_gib": foot,
        })
    };

    let b_short_fast = bench_mode("pos64_fast_l1_serial", 128, 63, QsaKvMode::HadamardQ4_0, 1);
    let b_short_conc = bench_mode("pos64_fast_l1_conc", 128, 63, QsaKvMode::HadamardQ4_0, 2);
    let b_short = bench_mode(
        "pos64_persistent_had_q4_0",
        128,
        63,
        QsaKvMode::HadamardQ4_0,
        0,
    );
    let b_64k = bench_mode(
        "ctx64k_fast_l1_conc",
        65_536,
        65_535,
        QsaKvMode::HadamardQ4_0,
        2,
    );
    let b_64k_pers = bench_mode(
        "ctx64k_persistent_had_q4_0",
        65_536,
        65_535,
        QsaKvMode::HadamardQ4_0,
        0,
    );
    let b_82k = bench_mode(
        "ctx82k_fast_l1_conc",
        82_944,
        82_943,
        QsaKvMode::HadamardQ4_0,
        2,
    );

    if std::env::var("EVON_PROFILE").as_deref() == Ok("1") {
        use evon_metal::{
            moe::{PHASE_ATTN_POST_AND_FFN, PHASE_ATTN_PRE_ONLY, PHASE_FULL_LAYER},
            MoeDownMergeArgs, MoeGateUpArgs, PersistentLayerStepArgs, QsaIdxScoreArgs,
        };
        let time_cb = |label: &str, f: &mut dyn FnMut(&metal::ComputeCommandEncoderRef)| {
            let mut ts = Vec::with_capacity(ITERS);
            for i in 0..(WARMUP + ITERS) {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                f(enc);
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                if i >= WARMUP {
                    ts.push(command_buffer_gpu_seconds(cb) * 1000.0);
                }
            }
            let med = median(ts);
            println!("[PROFILE] {label:<32} {med:7.3} ms");
            med
        };

        let st = Qwen4MetalState::new(
            ctx.device(),
            &layer_descs,
            meta.n_gdn_layers(),
            meta.n_qsa_layers(),
            65_536,
            QsaKvMode::HadamardQ4_0,
            meta.n_vocab,
        );
        let pe = gather_ple(&test_tokens, 4);
        st.write_ple_emb(&pe);
        let off_mixed = (moe_scratch_layout::OFF_MIXED * 4) as u64;
        let off_blk_out = (moe_scratch_layout::OFF_BLK_OUT * 4) as u64;
        let off_moe_mid = (moe_scratch_layout::OFF_MOE_MID * 4) as u64;
        let off_exp_ids = (moe_scratch_layout::OFF_MOE_EXP_IDS * 4) as u64;
        let off_exp_w = (moe_scratch_layout::OFF_MOE_EXP_W * 4) as u64;
        let o_qfull = 0u64;
        let o_k = 8192u64 * 4;
        let o_v = (8192 + 512) * 4;
        let o_iq_raw = (8192 + 1024) * 4;
        let o_q = (8192 + 1536) * 4;
        let o_gate = (8192 + 1536 + 4096) * 4;
        let o_iq = (8192 + 1536 + 8192) * 4;
        let o_ag = (8192 + 1536 + 8192 + 512) * 4;
        let o_po = (8192 + 1536 + 8192 + 512 + 4096) * 4;
        let o_pml = (8192 + 1536 + 8192 + 512 + 4096 + 32_768) * 4;
        let kv_lb = 2u64 * 65_536 * st.kv_elem_bytes;
        let pool_lb = (65_536 / 4) * 128 * 2;
        let ring_lb = 4 * 128 * 4;

        println!("=== PER-PHASE ISOLATED GPU PROFILE (no inter-dispatch barriers) ===");
        let t_gdn = time_cb("30L GDN pre_moe (no bar)", &mut |enc| {
            for (il, d) in layer_descs.iter().enumerate() {
                if d.is_recr == 0 {
                    continue;
                }
                ctx.moe().encode_persistent_layer_pre_moe(
                    enc,
                    &PersistentLayerStepArgs {
                        layer_idx: il as u32,
                        n_tgs: 32,
                        n_expert: 256,
                        top_k: 8,
                        do_prev_ffn_hc_post: u32::from(il > 0),
                        finalize_only: 0,
                        rms_eps: meta.rms_eps,
                        phase_mode: PHASE_FULL_LAYER,
                    },
                    (&st.descs_buf, 0),
                    (weights_buf, 0),
                    (&st.scratch, 0),
                    (&st.conv_a, 0),
                    (&st.conv_b, 0),
                    (&st.ssm_state, 0),
                    (&st.bar_state, 0),
                    640,
                );
            }
        });
        let t_qsa_hc = time_cb("10L QSA pre+post HC (no bar)", &mut |enc| {
            for q in &qsa_layers {
                ctx.moe().encode_persistent_layer_pre_moe(
                    enc,
                    &PersistentLayerStepArgs {
                        layer_idx: q.layer_idx as u32,
                        n_tgs: 32,
                        n_expert: 256,
                        top_k: 8,
                        do_prev_ffn_hc_post: 1,
                        finalize_only: 0,
                        rms_eps: meta.rms_eps,
                        phase_mode: PHASE_ATTN_PRE_ONLY,
                    },
                    (&st.descs_buf, 0),
                    (weights_buf, 0),
                    (&st.scratch, 0),
                    (&st.conv_a, 0),
                    (&st.conv_b, 0),
                    (&st.ssm_state, 0),
                    (&st.bar_state, 0),
                    640,
                );
                ctx.moe().encode_persistent_layer_pre_moe(
                    enc,
                    &PersistentLayerStepArgs {
                        layer_idx: q.layer_idx as u32,
                        n_tgs: 32,
                        n_expert: 256,
                        top_k: 8,
                        do_prev_ffn_hc_post: 0,
                        finalize_only: 0,
                        rms_eps: meta.rms_eps,
                        phase_mode: PHASE_ATTN_POST_AND_FFN,
                    },
                    (&st.descs_buf, 0),
                    (weights_buf, 0),
                    (&st.scratch, 0),
                    (&st.conv_a, 0),
                    (&st.conv_b, 0),
                    (&st.ssm_state, 0),
                    (&st.bar_state, 0),
                    640,
                );
            }
        });
        let t_qsa_proj = time_cb("10L QSA qkv_idx_proj", &mut |enc| {
            for q in &qsa_layers {
                let qs = q.qsa_slot as u64;
                ctx.qsa_ple().encode_qsa_qkv_idx_proj(
                    enc,
                    &QsaProjArgs {
                        n_embd: 2048,
                        q_full_dim: 8192,
                        kv_dim: 512,
                        idx_q_dim: 512,
                        idx_k_dim: 128,
                        ring_slot: 3,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (weights_buf, q.attn_q_off),
                    (weights_buf, q.attn_k_off),
                    (weights_buf, q.attn_v_off),
                    (weights_buf, q.idx_q_off),
                    (weights_buf, q.idx_k_off),
                    (&st.scratch, off_mixed),
                    (&st.qsa_tmp, o_qfull),
                    (&st.qsa_tmp, o_k),
                    (&st.qsa_tmp, o_v),
                    (&st.qsa_tmp, o_iq_raw),
                    (&st.idx_k_ring, qs * ring_lb),
                );
            }
        });
        let t_qsa_prep = time_cb("10L QSA prep_kv_pool (HadQ4)", &mut |enc| {
            for q in &qsa_layers {
                let qs = q.qsa_slot as u64;
                ctx.qsa_ple().encode_qsa_prep(
                    enc,
                    &QsaPrepArgs {
                        seq_pos: 63,
                        max_ctx: 65_536,
                        n_head: 16,
                        n_head_kv: 2,
                        head_dim: 256,
                        n_idx_head: 4,
                        idx_dim: 128,
                        kpool: 4,
                        n_rot: 64,
                        kv_mode: 1,
                        rope_freq_base: meta.rope_freq_base,
                        rms_eps: meta.rms_eps,
                        pos: [63; 4],
                        sections: meta.rope_sections,
                    },
                    (&st.qsa_tmp, o_qfull),
                    (&st.qsa_tmp, o_k),
                    (&st.qsa_tmp, o_v),
                    (&st.qsa_tmp, o_iq_raw),
                    (&st.idx_k_ring, qs * ring_lb),
                    (weights_buf, q.q_norm_off),
                    (weights_buf, q.k_norm_off),
                    (weights_buf, q.idx_q_norm_off),
                    (weights_buf, q.idx_k_norm_off),
                    (&st.qsa_tmp, o_q),
                    (&st.qsa_tmp, o_gate),
                    (&st.qsa_tmp, o_iq),
                    (&st.kv_k, qs * kv_lb),
                    (&st.kv_v, qs * kv_lb),
                    (&st.idx_k_pooled, qs * pool_lb),
                );
            }
        });
        let t_idx_64k = time_cb("10L QSA idx_score (64K)", &mut |enc| {
            for q in &qsa_layers {
                let qs = q.qsa_slot as u64;
                ctx.qsa_ple().encode_qsa_idx_score(
                    enc,
                    &QsaIdxScoreArgs {
                        n_pool: 16_384,
                        n_idx_head: 4,
                        idx_dim: 128,
                        scale: 1.0 / 128.0f32.sqrt(),
                    },
                    (&st.qsa_tmp, o_iq),
                    (&st.idx_k_pooled, qs * pool_lb),
                    (&st.idx_scores, 0),
                );
            }
        });
        let t_sel_64k = time_cb("10L QSA selvec_top512_1tg (64K)", &mut |enc| {
            for _ in &qsa_layers {
                ctx.qsa_ple().encode_qsa_selvec_1tg(
                    enc,
                    &QsaSelBatchArgs {
                        seq_pos0: 65_535,
                        kpool: 4,
                        n_top_pool: 512,
                        n_tok: 1,
                        score_stride: 16_384,
                        sel_stride: 2080,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (&st.idx_scores, 0),
                    (&st.sel_idxs, 0),
                );
            }
        });
        let t_gqa_64 = time_cb("10L QSA gqa (pos=64, 1 split)", &mut |enc| {
            for q in &qsa_layers {
                let qs = q.qsa_slot as u64;
                ctx.qsa_ple().encode_qsa_gqa(
                    enc,
                    &QsaAttnArgs {
                        max_ctx: 65_536,
                        n_head: 16,
                        n_head_kv: 2,
                        head_dim: 256,
                        n_sel_padded: 64,
                        n_splits: 1,
                        kv_mode: 1,
                        kq_scale: 1.0 / 16.0,
                    },
                    (&st.qsa_tmp, o_q),
                    (&st.qsa_tmp, o_gate),
                    (&st.kv_k, qs * kv_lb),
                    (&st.kv_v, qs * kv_lb),
                    (&st.sel_idxs, 0),
                    (&st.qsa_tmp, o_po),
                    (&st.qsa_tmp, o_pml),
                    (&st.qsa_tmp, o_ag),
                );
            }
        });
        let t_gqa_64k = time_cb("10L QSA gqa (64K, 8 splits)", &mut |enc| {
            for q in &qsa_layers {
                let qs = q.qsa_slot as u64;
                ctx.qsa_ple().encode_qsa_gqa(
                    enc,
                    &QsaAttnArgs {
                        max_ctx: 65_536,
                        n_head: 16,
                        n_head_kv: 2,
                        head_dim: 256,
                        n_sel_padded: 2080,
                        n_splits: 8,
                        kv_mode: 1,
                        kq_scale: 1.0 / 16.0,
                    },
                    (&st.qsa_tmp, o_q),
                    (&st.qsa_tmp, o_gate),
                    (&st.kv_k, qs * kv_lb),
                    (&st.kv_v, qs * kv_lb),
                    (&st.sel_idxs, 0),
                    (&st.qsa_tmp, o_po),
                    (&st.qsa_tmp, o_pml),
                    (&st.qsa_tmp, o_ag),
                );
            }
        });
        let t_qsa_out = time_cb("10L QSA out_proj (Q5_K)", &mut |enc| {
            for q in &qsa_layers {
                ctx.qsa_ple().encode_qsa_out_proj(
                    enc,
                    &QsaOutArgs { k: 4096, n: 2048 },
                    (weights_buf, q.attn_out_off),
                    (&st.qsa_tmp, o_ag),
                    (&st.scratch, off_blk_out),
                );
            }
        });
        let t_moe_gu = time_cb("40L MoE gate_up_silu", &mut |enc| {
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
                    32,
                    512,
                );
            }
        });
        let t_moe_dn = time_cb("40L MoE down_merge", &mut |enc| {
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
                    64,
                    256,
                );
            }
        });
        let t_ple = time_cb("1L PLE proj+gate_conv", &mut |enc| {
            let p = ple_offsets.as_ref().unwrap();
            ctx.qsa_ple().encode_ple_proj(
                enc,
                &PleProjArgs {
                    n_embd: 2048,
                    hc_mult: 4,
                    _pad0: 0,
                    _pad1: 0,
                },
                (weights_buf, p.key_off),
                (weights_buf, p.value_off),
                (&st.ple_emb_buf, 0),
                (&st.ple_key_buf, 0),
                (&st.ple_val_buf, 0),
            );
            ctx.qsa_ple().encode_ple_gate_conv(
                enc,
                &PleGateConvArgs {
                    n_embd: 2048,
                    hc_mult: 4,
                    conv_kernel: 4,
                    ngram_size: 3,
                    fuse_hc_norm: 1,
                    rms_eps: meta.rms_eps,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&st.ple_key_buf, 0),
                (&st.ple_val_buf, 0),
                (weights_buf, p.norm_key_off),
                (weights_buf, p.norm_query_off),
                (weights_buf, p.norm_conv_off),
                (weights_buf, p.conv1d_off),
                (weights_buf, layer_descs[1].hc_attn_norm_off),
                (&st.ple_conv_state, 0),
                (&st.scratch, 0),
            );
        });
        let t_head = time_cb("output_hc + lm_head (Q5_K)", &mut |enc| {
            ctx.qsa_ple().encode_output_hc(
                enc,
                &OutputHcArgs {
                    n_embd: 2048,
                    hc_mult: 4,
                    hc_lr: 256,
                    rms_eps: meta.rms_eps,
                },
                (weights_buf, head.output_hc_norm_off),
                (weights_buf, head.output_hc_down_off),
                (weights_buf, head.output_hc_up_off),
                (&st.scratch, 0),
            );
            ctx.mega().encode_mv_q5_k(
                enc,
                (weights_buf, head.output_weight_off),
                (&st.scratch, off_mixed),
                (&st.logits, 0),
                2048,
                248_320,
                true,
            );
        });
        let sum_pos64 = t_gdn
            + t_qsa_hc
            + t_qsa_proj
            + t_qsa_prep
            + t_gqa_64
            + t_qsa_out
            + t_moe_gu
            + t_moe_dn
            + t_ple
            + t_head;
        let sum_64k = sum_pos64 - t_gqa_64 + t_idx_64k + t_sel_64k + t_gqa_64k;
        println!("[PROFILE] SUM pos=64={sum_pos64:.3} ms | SUM ctx=64K={sum_64k:.3} ms");
    }

    // Quick sanity check of deterministic sparse SelectionVector helper
    let _ = qsa_build_sel_indices_ref(&[0.0; 8], 31, 4, 2048);

    if let Ok(json_path) = std::env::var("EVON_BENCH_JSON") {
        let report = json!({
            "stage": "wave10_stage2c2b_gdn_bw",
            "device": ctx.device_name(),
            "model_layers": meta.n_layers,
            "n_gdn_layers": meta.n_gdn_layers(),
            "n_qsa_layers": meta.n_qsa_layers(),
            "ple_layers": meta.ple_layers,
            "ple_cache_stats": {
                "hits": ple_cache.stats().hits,
                "misses": ple_cache.stats().misses,
                "evictions": ple_cache.stats().evictions,
                "cached_bytes": ple_cache.stats().cached_bytes,
            },
            "parity": {
                "token_embd_iq4_nl_max_rel": emb_rel,
                "ple_blk1_max_rel": ple_rel,
                "qsa_blk3_6step_max_rel": qsa_par_results,
                "output_hc_max_rel": ohc_rel,
                "fast_l1_vs_persistent_max_rel": fast_vs_pers_rel,
                "fast_l1_repeatability_20x_max_rel": rep_max_rel,
                "conc_vs_persistent_max_rel": conc_vs_pers_rel,
                "conc_repeatability_20x_max_rel": conc_rep_max_rel,
                "full40_5tok_f16_vs_had_q4_0": {
                    "argmax_f16": arg_f16,
                    "argmax_had_q4_0": arg_had,
                    "argmax_match": arg_f16 == arg_had,
                    "cosine_sim": cos_kv,
                    "kld": kld_kv,
                }
            },
            "benchmarks": [b_short_fast, b_short_conc, b_short, b_64k, b_64k_pers, b_82k],
        });
        std::fs::write(&json_path, serde_json::to_string_pretty(&report).unwrap())
            .expect("write bench JSON");
        println!("Wrote {json_path}");
    }
}
