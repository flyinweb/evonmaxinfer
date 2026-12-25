//! Real-weight Wave 10 Stage 2C-3A verification:
//! 1. `blk.40` MTP (`nextn`) GPU↔CPU exact parity (`h_nextn`, `cur`, `logits`, `argmax`) in F16 & HadamardQ4_0
//! 2. `blk.40` MTP GPU latency at `pos=64` and `ctx=64K`
//! 3. End-to-end greedy 32-token generation on a real Qwen4 coding chat prompt + MTP acceptance rate
//!
//! Usage:
//!   EVON_MODEL_DIR=/path/to/iq1-research-v1 \
//!     cargo run --release -p evon-metal --example verify_stage2c3a --offline

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("verify_stage2c3a requires macOS Apple Silicon (Metal).");
}

#[cfg(target_os = "macos")]
fn main() {
    use std::path::PathBuf;
    use std::time::Instant;

    use evon_core::{mtp_step_ref, DType, MtpLayerWeights, QsaCpuCache, QsaKvMode};
    use evon_gguf::{
        qwen4_ple_ngram_hashes, render_qwen4_chat_prompt, ChatTemplateMessage, EngramPleCache,
        GgufFile, Qwen4GgufMeta, Qwen4Tokenizer,
    };
    use evon_metal::{
        command_buffer_gpu_seconds, EvonMetalContext, ModelHeadOffsets, MtpLayerOffsets,
        MtpMetalState, PersistentMoeLayerDesc, PleLayerOffsets, QsaLayerOffsets, Qwen4MetalState,
    };

    fn max_rel(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs() / (1.0 + x.abs()))
            .fold(0.0f32, f32::max)
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn read_f32_slice(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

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

    let t0 = Instant::now();
    let s1 = GgufFile::open(model_dir.join("evon-00001-of-00002.gguf")).expect("open shard 1");
    let s2 = GgufFile::open(model_dir.join("evon-00002-of-00002.gguf")).expect("open shard 2");
    let meta = Qwen4GgufMeta::from_gguf(&s1).expect("parse meta");
    let tokenizer = Qwen4Tokenizer::from_gguf(&s1).expect("load tokenizer");
    let ctx = EvonMetalContext::new().expect("init Metal");
    let zview = ctx.map_zero_copy(s1.as_bytes()).expect("zero-copy shard 1");

    let ple_tensor = s2
        .tensor("per_layer_token_embd.weight")
        .expect("missing PLE tensor");
    let ple_base_off = s2.tensor_file_offset(ple_tensor).expect("ple base off");
    let ple_row_bytes = (meta.ple_head_dim / 32) * 18;
    let mut ple_cache = EngramPleCache::open(
        model_dir.join("evon-00002-of-00002.gguf"),
        ple_base_off,
        ple_tensor.dims[1] as usize,
        ple_row_bytes,
        64 * 1024 * 1024,
    )
    .expect("open PLE cache");

    println!(
        "Loaded model + tokenizer ({} vocab) in {:.3}s",
        tokenizer.vocab_size(),
        t0.elapsed().as_secs_f64()
    );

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
    let bytes_of = |name: &str| -> &[u8] {
        let info = s1.tensor(name).unwrap();
        s1.tensor_exact_bytes(info).unwrap()
    };

    let map_dt = |dt: DType| match dt {
        DType::Iq2Xxs => 16u32,
        DType::Iq2Xs => 17,
        DType::Iq1S => 19,
        DType::Iq1M => 29,
        DType::Q4K => 12,
        other => panic!("unexpected dtype {other:?}"),
    };

    let mut layer_descs = Vec::with_capacity(meta.n_layers);
    let mut qsa_layers = Vec::with_capacity(meta.n_qsa_layers());
    let mut gdn_slot = 0u32;
    let mut qsa_slot = 0usize;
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
            let qs = qsa_slot;
            qsa_slot += 1;
            qsa_layers.push(QsaLayerOffsets {
                layer_idx: il,
                qsa_slot: qs,
                attn_q_off: off_of(&p("attn_q.weight")).0,
                attn_k_off: off_of(&p("attn_k.weight")).0,
                attn_v_off: off_of(&p("attn_v.weight")).0,
                attn_out_off: off_of(&p("attn_output.weight")).0,
                q_norm_off: off_of(&p("attn_q_norm.weight")).0,
                k_norm_off: off_of(&p("attn_k_norm.weight")).0,
                idx_q_off: off_of(&p("indexer.q_proj.weight")).0,
                idx_k_off: off_of(&p("indexer.k_proj.weight")).0,
                idx_q_norm_off: off_of(&p("indexer.q_norm.weight")).0,
                idx_k_norm_off: off_of(&p("indexer.k_norm.weight")).0,
            });
            (0, 0, 0, 0, 0, 0, 0, 0)
        };
        let (ge_off, ge_dt, lge) = off_of(&p("ffn_gate_exps.weight"));
        let (ue_off, _, _) = off_of(&p("ffn_up_exps.weight"));
        let (de_off, de_dt, lde) = off_of(&p("ffn_down_exps.weight"));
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
            ffn_gate_inp_off: off_of(&p("ffn_gate_inp.weight")).0,
            ffn_gate_inp_shexp_off: off_of(&p("ffn_gate_inp_shexp.weight")).0,
            ffn_gate_shexp_off: off_of(&p("ffn_gate_shexp.weight")).0,
            ffn_up_shexp_off: off_of(&p("ffn_up_shexp.weight")).0,
            ffn_down_shexp_off: off_of(&p("ffn_down_shexp.weight")).0,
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

    let head = ModelHeadOffsets {
        token_embd_off: off_of("token_embd.weight").0,
        output_hc_norm_off: off_of("output_hc_norm.weight").0,
        output_hc_down_off: off_of("output_hc_down.weight").0,
        output_hc_up_off: off_of("output_hc_up.weight").0,
        output_weight_off: off_of("output.weight").0,
    };

    let mp = |suf: &str| format!("blk.40.{suf}");
    let (m_ge, _, m_lge) = off_of(&mp("ffn_gate_exps.weight"));
    let (m_de, _, m_lde) = off_of(&mp("ffn_down_exps.weight"));
    let mtp_offsets = MtpLayerOffsets {
        nextn_enorm_off: off_of(&mp("nextn.enorm.weight")).0,
        nextn_hnorm_off: off_of(&mp("nextn.hnorm.weight")).0,
        nextn_eh_proj_off: off_of(&mp("nextn.eh_proj.weight")).0,
        hc_attn_norm_off: off_of(&mp("hc_attn_norm.weight")).0,
        hc_attn_down_off: off_of(&mp("hc_attn_down_inject.weight")).0,
        hc_attn_up_off: off_of(&mp("hc_attn_up.weight")).0,
        attn_q_off: off_of(&mp("attn_q.weight")).0,
        attn_k_off: off_of(&mp("attn_k.weight")).0,
        attn_v_off: off_of(&mp("attn_v.weight")).0,
        attn_out_off: off_of(&mp("attn_output.weight")).0,
        q_norm_off: off_of(&mp("attn_q_norm.weight")).0,
        k_norm_off: off_of(&mp("attn_k_norm.weight")).0,
        idx_q_off: off_of(&mp("indexer.q_proj.weight")).0,
        idx_k_off: off_of(&mp("indexer.k_proj.weight")).0,
        idx_q_norm_off: off_of(&mp("indexer.q_norm.weight")).0,
        idx_k_norm_off: off_of(&mp("indexer.k_norm.weight")).0,
        hc_ffn_norm_off: off_of(&mp("hc_ffn_norm.weight")).0,
        hc_ffn_down_off: off_of(&mp("hc_ffn_down_inject.weight")).0,
        hc_ffn_up_off: off_of(&mp("hc_ffn_up.weight")).0,
        ffn_gate_inp_off: off_of(&mp("ffn_gate_inp.weight")).0,
        ffn_gate_inp_shexp_off: off_of(&mp("ffn_gate_inp_shexp.weight")).0,
        ffn_gate_shexp_off: off_of(&mp("ffn_gate_shexp.weight")).0,
        ffn_up_shexp_off: off_of(&mp("ffn_up_shexp.weight")).0,
        ffn_down_shexp_off: off_of(&mp("ffn_down_shexp.weight")).0,
        ffn_gate_exps_off: m_ge,
        ffn_up_exps_off: off_of(&mp("ffn_up_exps.weight")).0,
        ffn_down_exps_off: m_de,
        hc_head_norm_off: off_of(&mp("nextn.hc_head_norm.weight")).0,
        hc_head_down_off: off_of(&mp("nextn.hc_head_down.weight")).0,
        hc_head_up_off: off_of(&mp("nextn.hc_head_up.weight")).0,
        moe_gu_exp_bytes: m_lge / (meta.n_expert as u64),
        moe_dn_exp_bytes: m_lde / (meta.n_expert as u64),
    };

    let weights_buf = weights_buf_opt.unwrap();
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
            evon_core::dequantize_iq4_nl_row(raw, dst).expect("dequantize ple IQ4_NL");
        }
        out
    };

    // -----------------------------------------------------------------------
    // 1. Real-weight blk.40 MTP GPU<->CPU parity (F16 & HadamardQ4_0)
    // -----------------------------------------------------------------------
    let test_tokens = [100i32, 200, 300, 400, 500];
    let mut target_st = Qwen4MetalState::new(
        ctx.device(),
        &layer_descs,
        meta.n_gdn_layers(),
        meta.n_qsa_layers(),
        64,
        QsaKvMode::F16,
        meta.n_vocab,
    );
    let h_tap = ctx
        .device()
        .new_buffer(8192 * 4, metal::MTLResourceOptions::StorageModeShared);
    let mut t_pred = 0usize;
    for (step, &tok) in test_tokens.iter().enumerate() {
        let pe = gather_ple(&test_tokens, step);
        target_st.write_ple_emb(&pe);
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        target_st.encode_full_40l_forward_ex(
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
            step + 1 == test_tokens.len(),
            Some((&h_tap, 0)),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        if step + 1 == test_tokens.len() {
            let logits = target_st.read_logits(meta.n_vocab);
            t_pred = argmax(&logits);
        }
    }
    let h_vec =
        unsafe { std::slice::from_raw_parts(h_tap.contents().cast::<f32>(), 8192).to_vec() };
    println!(
        "[Target 40L 5-tok F16] t_pred={t_pred} | h_tap[0..4]={:?}",
        &h_vec[..4]
    );

    let mtp_w = MtpLayerWeights {
        token_embd_iq4_nl: bytes_of("token_embd.weight"),
        nextn_enorm: &read_f32_slice(bytes_of(&mp("nextn.enorm.weight"))),
        nextn_hnorm: &read_f32_slice(bytes_of(&mp("nextn.hnorm.weight"))),
        nextn_eh_proj_q4k: bytes_of(&mp("nextn.eh_proj.weight")),
        hc_attn_norm: &read_f32_slice(bytes_of(&mp("hc_attn_norm.weight"))),
        hc_attn_down_inject_q4k: bytes_of(&mp("hc_attn_down_inject.weight")),
        hc_attn_up_q4k: bytes_of(&mp("hc_attn_up.weight")),
        attn_q_q4k: bytes_of(&mp("attn_q.weight")),
        attn_k_q4k: bytes_of(&mp("attn_k.weight")),
        attn_v_q4k: bytes_of(&mp("attn_v.weight")),
        attn_out_q4k: bytes_of(&mp("attn_output.weight")),
        attn_q_norm: &read_f32_slice(bytes_of(&mp("attn_q_norm.weight"))),
        attn_k_norm: &read_f32_slice(bytes_of(&mp("attn_k_norm.weight"))),
        idx_q_bf16: bytes_of(&mp("indexer.q_proj.weight")),
        idx_k_bf16: bytes_of(&mp("indexer.k_proj.weight")),
        idx_q_norm: &read_f32_slice(bytes_of(&mp("indexer.q_norm.weight"))),
        idx_k_norm: &read_f32_slice(bytes_of(&mp("indexer.k_norm.weight"))),
        hc_ffn_norm: &read_f32_slice(bytes_of(&mp("hc_ffn_norm.weight"))),
        hc_ffn_down_inject_q4k: bytes_of(&mp("hc_ffn_down_inject.weight")),
        hc_ffn_up_q4k: bytes_of(&mp("hc_ffn_up.weight")),
        ffn_gate_inp: &read_f32_slice(bytes_of(&mp("ffn_gate_inp.weight"))),
        ffn_gate_inp_shexp: &read_f32_slice(bytes_of(&mp("ffn_gate_inp_shexp.weight"))),
        ffn_gate_shexp_q4k: bytes_of(&mp("ffn_gate_shexp.weight")),
        ffn_up_shexp_q4k: bytes_of(&mp("ffn_up_shexp.weight")),
        ffn_down_shexp_q4k: bytes_of(&mp("ffn_down_shexp.weight")),
        ffn_gate_exps_q4k: bytes_of(&mp("ffn_gate_exps.weight")),
        ffn_up_exps_q4k: bytes_of(&mp("ffn_up_exps.weight")),
        ffn_down_exps_q4k: bytes_of(&mp("ffn_down_exps.weight")),
        hc_head_norm: &read_f32_slice(bytes_of(&mp("nextn.hc_head_norm.weight"))),
        hc_head_down_q4k: bytes_of(&mp("nextn.hc_head_down.weight")),
        hc_head_up_q4k: bytes_of(&mp("nextn.hc_head_up.weight")),
        output_q5k: bytes_of("output.weight"),
    };

    for kv_mode in [QsaKvMode::F16, QsaKvMode::HadamardQ4_0] {
        let mut cpu_cache = QsaCpuCache::new(64, 2, 256, 128, meta.indexer_kpool);
        let cpu = mtp_step_ref(
            t_pred,
            &h_vec,
            &mtp_w,
            &mut cpu_cache,
            [4; 4],
            4,
            meta.n_embd,
            4,
            256,
            16,
            4,
            64,
            meta.rope_sections,
            meta.rope_freq_base,
            meta.indexer_top_k,
            meta.n_expert,
            meta.n_expert_used,
            meta.n_ff_exp,
            meta.n_vocab,
            meta.rms_eps,
            kv_mode,
            true,
        )
        .expect("cpu mtp_step_ref");

        let mut mtp_gpu = MtpMetalState::new(ctx.device(), 64, kv_mode, meta.n_vocab);
        unsafe {
            std::ptr::copy_nonoverlapping(
                h_vec.as_ptr(),
                mtp_gpu.h_in.contents().cast::<f32>(),
                8192,
            );
        }
        let h_in_ref = mtp_gpu.h_in.clone();
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        mtp_gpu.encode_mtp_step(
            &ctx,
            enc,
            weights_buf,
            &mtp_offsets,
            &head,
            t_pred as u32,
            (&h_in_ref, 0),
            4,
            [4; 4],
            meta.rope_sections,
            meta.rope_freq_base,
            meta.indexer_top_k as u32,
            meta.indexer_kpool as u32,
            meta.n_expert as u32,
            meta.n_expert_used as u32,
            meta.n_ff_exp as u32,
            meta.rms_eps,
            true,
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let gh = mtp_gpu.read_h_out();
        let gc = mtp_gpu.read_cur();
        let gl = mtp_gpu.read_logits(meta.n_vocab);
        let rh = max_rel(&cpu.h_nextn, &gh);
        let rc = max_rel(&cpu.cur, &gc);
        let rl = max_rel(&cpu.logits, &gl);
        let ac = argmax(&cpu.logits);
        let ag = argmax(&gl);
        println!(
            "[Parity blk.40 MTP {kv_mode:?}] h_nextn={rh:.3e} cur={rc:.3e} logits={rl:.3e} | argmax cpu={ac} gpu={ag}"
        );
        assert!(rh < 1e-4, "h_nextn rel {rh} >= 1e-4");
        assert!(rc < 1e-4, "cur rel {rc} >= 1e-4");
        assert!(rl < 1e-4, "logits rel {rl} >= 1e-4");
        assert_eq!(ac, ag, "MTP argmax mismatch!");
    }

    // -----------------------------------------------------------------------
    // 2. blk.40 MTP GPU latency (pos=64 and ctx=64K, HadamardQ4_0)
    // -----------------------------------------------------------------------
    for &(label, max_ctx, seq_pos, do_logits) in &[
        ("mtp_pos64_body_only", 128usize, 63u32, false),
        ("mtp_pos64_with_logits", 128, 63, true),
        ("mtp_64k_with_logits", 65_536, 65_535, true),
    ] {
        let mut mtp_gpu =
            MtpMetalState::new(ctx.device(), max_ctx, QsaKvMode::HadamardQ4_0, meta.n_vocab);
        let h_in_ref = mtp_gpu.h_in.clone();
        let mut ts = Vec::new();
        for it in 0..13 {
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            mtp_gpu.encode_mtp_step(
                &ctx,
                enc,
                weights_buf,
                &mtp_offsets,
                &head,
                t_pred as u32,
                (&h_in_ref, 0),
                seq_pos,
                [seq_pos as i32; 4],
                meta.rope_sections,
                meta.rope_freq_base,
                meta.indexer_top_k as u32,
                meta.indexer_kpool as u32,
                meta.n_expert as u32,
                meta.n_expert_used as u32,
                meta.n_ff_exp as u32,
                meta.rms_eps,
                do_logits,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            if it >= 3 {
                ts.push(command_buffer_gpu_seconds(cb) * 1e3);
            }
        }
        println!("[Bench {label:24}] med={:.3} ms", median(ts));
    }

    // -----------------------------------------------------------------------
    // 3. Real coding prompt 32-token greedy generation + MTP acceptance rate
    // -----------------------------------------------------------------------
    let prompt = render_qwen4_chat_prompt(
        &[ChatTemplateMessage {
            role: "user".into(),
            content: "Write a concise Rust function `fn add(a: i32, b: i32) -> i32`.".into(),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
        }],
        &[],
        "off",
        true,
        true,
    );
    let prompt_ids: Vec<i32> = tokenizer
        .encode(&prompt, true)
        .into_iter()
        .map(|x| x as i32)
        .collect();
    println!("[Prompt] {} tokens", prompt_ids.len());

    let mut tgt = Qwen4MetalState::new(
        ctx.device(),
        &layer_descs,
        meta.n_gdn_layers(),
        meta.n_qsa_layers(),
        512,
        QsaKvMode::HadamardQ4_0,
        meta.n_vocab,
    );
    let mut mtp = MtpMetalState::new(ctx.device(), 512, QsaKvMode::HadamardQ4_0, meta.n_vocab);
    let mut hist = prompt_ids.clone();
    let mut h_prev_buf = ctx
        .device()
        .new_buffer(8192 * 4, metal::MTLResourceOptions::StorageModeShared);
    let h_prev_ref = h_prev_buf.clone();
    let mut h_cur_buf = ctx
        .device()
        .new_buffer(8192 * 4, metal::MTLResourceOptions::StorageModeShared);

    // Prefill prompt tokens 0..len-1 (feeding blk.40 at p=t-1 with (tok[t], h[t-1]))
    let mut last_tok = 0u32;
    let t_pf = Instant::now();
    for (p, &tok) in prompt_ids.iter().enumerate() {
        let pe = gather_ple(&hist, p);
        tgt.write_ple_emb(&pe);
        let is_last = p + 1 == prompt_ids.len();
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        tgt.encode_full_40l_forward_ex(
            &ctx,
            enc,
            weights_buf,
            &layer_descs,
            &qsa_layers,
            ple_offsets.as_ref(),
            &head,
            tok as u32,
            p as u32,
            [p as i32; 4],
            meta.rope_sections,
            meta.rope_freq_base,
            meta.indexer_top_k as u32,
            meta.indexer_kpool as u32,
            meta.n_expert as u32,
            meta.n_expert_used as u32,
            meta.rms_eps,
            640,
            is_last,
            Some((&h_cur_buf, 0)),
        );
        if p > 0 {
            mtp.encode_mtp_step(
                &ctx,
                enc,
                weights_buf,
                &mtp_offsets,
                &head,
                tok as u32,
                (&h_prev_ref, 0),
                (p - 1) as u32,
                [(p - 1) as i32; 4],
                meta.rope_sections,
                meta.rope_freq_base,
                meta.indexer_top_k as u32,
                meta.indexer_kpool as u32,
                meta.n_expert as u32,
                meta.n_expert_used as u32,
                meta.n_ff_exp as u32,
                meta.rms_eps,
                false,
            );
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        std::mem::swap(&mut h_prev_buf, &mut h_cur_buf);
        if is_last {
            last_tok = argmax(&tgt.read_logits(meta.n_vocab)) as u32;
        }
    }
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
    println!(
        "[Prefill] {} toks in {pf_ms:.1} ms ({:.1} tok/s)",
        prompt_ids.len(),
        prompt_ids.len() as f64 / (pf_ms / 1e3)
    );

    // Note: h_prev_buf holds h[prompt_len - 1]; now run draft + target for 32 tokens
    let mut gen_ids = vec![last_tok];
    hist.push(last_tok as i32);
    let mut accepted = 0usize;
    let mut checked = 0usize;
    let t_dec = Instant::now();
    for step in 0..31 {
        let p_target = prompt_ids.len() + step;
        let p_draft = p_target - 1;
        let pe = gather_ple(&hist, p_target);
        tgt.write_ple_emb(&pe);
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        mtp.encode_mtp_step(
            &ctx,
            enc,
            weights_buf,
            &mtp_offsets,
            &head,
            last_tok,
            (&h_prev_buf, 0),
            p_draft as u32,
            [p_draft as i32; 4],
            meta.rope_sections,
            meta.rope_freq_base,
            meta.indexer_top_k as u32,
            meta.indexer_kpool as u32,
            meta.n_expert as u32,
            meta.n_expert_used as u32,
            meta.n_ff_exp as u32,
            meta.rms_eps,
            true,
        );
        tgt.encode_full_40l_forward_ex(
            &ctx,
            enc,
            weights_buf,
            &layer_descs,
            &qsa_layers,
            ple_offsets.as_ref(),
            &head,
            last_tok,
            p_target as u32,
            [p_target as i32; 4],
            meta.rope_sections,
            meta.rope_freq_base,
            meta.indexer_top_k as u32,
            meta.indexer_kpool as u32,
            meta.n_expert as u32,
            meta.n_expert_used as u32,
            meta.rms_eps,
            640,
            true,
            Some((&h_cur_buf, 0)),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let t_draft = argmax(&mtp.read_logits(meta.n_vocab)) as u32;
        let t_target = argmax(&tgt.read_logits(meta.n_vocab)) as u32;
        checked += 1;
        if t_draft == t_target {
            accepted += 1;
        }
        last_tok = t_target;
        gen_ids.push(last_tok);
        hist.push(last_tok as i32);
        std::mem::swap(&mut h_prev_buf, &mut h_cur_buf);
        if tokenizer.is_eos(last_tok) {
            break;
        }
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
    println!(
        "[MTP 32-tok] accepted={accepted}/{checked} ({:.1}%) | gen={} toks | {dec_ms:.1} ms ({:.2} tok/s incl. draft)",
        100.0 * accepted as f64 / checked.max(1) as f64,
        gen_ids.len(),
        checked as f64 / (dec_ms / 1e3)
    );
    println!("[Decoded]\n{}", tokenizer.decode(&gen_ids, false));
}
