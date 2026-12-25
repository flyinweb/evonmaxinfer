//! Real Qwen4-35B-A3B Wave 10 Stage 2B-2 zero-copy sparse MoE IQ parity & bandwidth benchmark.
//!
//! Usage:
//!   EVON_MODEL_PATH=/path/to/evon-00001-of-00002.gguf \
//!     EVON_BENCH_JSON=experiments/data/wave10_stage2b2_moe_iq.json \
//!     cargo run --release -p evon-metal --example bench_moe_bandwidth --offline

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("bench_moe_bandwidth requires macOS Apple Silicon (Metal).");
}

#[cfg(target_os = "macos")]
fn main() {
    use std::time::Instant;

    use evon_core::{
        ffn_shexp_and_router_ref, matvec_moe_expert_ref, matvec_q4_k_ref, matvec_q5_k_ref,
        matvec_q8_0_ref, mega_gdn_step_ref, mega_hc_down_q8_0_ref, mega_hc_norm_ref,
        mega_hc_post_norm_ref, mega_hc_up_mix_q4_k_ref, moe_layer_ffn_ref, moe_route_top8_ref,
        DType,
    };
    use evon_gguf::GgufFile;
    use evon_metal::{
        command_buffer_gpu_seconds, moe_scratch_layout, EvonMetalContext, MoeDownMergeArgs,
        MoeGateUpArgs, PersistentMoeLayerDesc,
    };
    use metal::MTLResourceOptions;
    use serde_json::json;

    const M1_MAX_CEILING_GBS: f64 = 321.3;
    const M1_MAX_NOMINAL_GBS: f64 = 400.0;
    const WARMUP: usize = 5;
    const ITERS: usize = 25;
    const N_LAYERS: usize = 40;
    const N_EXPERT: usize = 256;
    const TOP_K: usize = 8;
    const N_EMBD: usize = 2048;
    const HC: usize = 4;
    const N_FF_EXP: usize = 512;
    const N_FF_SHEXP: usize = 512;

    let model_path = std::env::var("EVON_MODEL_PATH").unwrap_or_else(|_| {
        eprintln!("Error: set EVON_MODEL_PATH to evon-00001-of-00002.gguf");
        std::process::exit(2);
    });

    fn current_phys_footprint_gib() -> f64 {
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

    fn max_abs_rel(a: &[f32], b: &[f32]) -> (f32, f32) {
        let mut abs = 0.0f32;
        let mut rel = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y).abs();
            if d > abs {
                abs = d;
            }
            let r = d / (1.0 + x.abs());
            if r > rel {
                rel = r;
            }
        }
        (abs, rel)
    }

    fn fmt_bw(bytes: u64, sec: f64) -> (f64, f64, f64) {
        let gbs = (bytes as f64 / 1e9) / sec;
        (
            gbs,
            100.0 * gbs / M1_MAX_CEILING_GBS,
            100.0 * gbs / M1_MAX_NOMINAL_GBS,
        )
    }

    let t0 = Instant::now();
    let gguf = GgufFile::open(&model_path).expect("open GGUF shard");
    let ctx = EvonMetalContext::new().expect("init Metal");
    let zview = ctx
        .map_zero_copy(gguf.as_bytes())
        .expect("zero-copy MTLBuffer view");
    let load_s = t0.elapsed().as_secs_f64();

    println!(
        "Device: {} | GGUF: {:.3} GiB ({} tensors) | load: {:.3}s | footprint: {:.3} GiB",
        ctx.device_name(),
        gguf.file_len() as f64 / (1024.0 * 1024.0 * 1024.0),
        gguf.tensors.len(),
        load_s,
        current_phys_footprint_gib(),
    );

    let opts = MTLResourceOptions::StorageModeShared;
    let resolve = |name: &str| {
        let info = gguf
            .tensor(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        let off = gguf.tensor_file_offset(info).expect("tensor offset");
        let len = gguf.tensor_byte_len(info).expect("tensor byte len");
        let (buf, boff) = zview.resolve(off, len).expect("zero-copy resolve");
        (info, buf, boff, len)
    };

    // Build all 40 trunk layer descriptors & compute exact active bytes/token.
    let mut layer_descs = Vec::with_capacity(N_LAYERS);
    let mut gdn_slot = 0u32;
    let mut moe_only_bytes = 0u64;
    let mut trunk_non_moe_bytes = 0u64;
    let mut shexp_bytes = 0u64;
    let mut shared_buf_opt: Option<&metal::BufferRef> = None;

    for il in 0..N_LAYERS {
        let p = |suffix: &str| format!("blk.{il}.{suffix}");
        let is_recr = gguf.tensor(&p("ssm_out.weight")).is_some();

        let mut off_of = |name: &str| -> u64 {
            let (_info, buf, boff, _len) = resolve(name);
            if let Some(sb) = shared_buf_opt {
                assert_eq!(
                    sb.contents(),
                    buf.contents(),
                    "tensor {name} spans multiple zero-copy views"
                );
            } else {
                shared_buf_opt = Some(buf);
            }
            boff
        };

        let hc_ad = off_of(&p("hc_attn_down_inject.weight"));
        let hc_au = off_of(&p("hc_attn_up.weight"));
        let hc_an = off_of(&p("hc_attn_norm.weight"));
        let hc_fd = off_of(&p("hc_ffn_down_inject.weight"));
        let hc_fu = off_of(&p("hc_ffn_up.weight"));
        let hc_fn = off_of(&p("hc_ffn_norm.weight"));

        trunk_non_moe_bytes += gguf
            .tensor_byte_len(gguf.tensor(&p("hc_attn_down_inject.weight")).unwrap())
            .unwrap() as u64;
        trunk_non_moe_bytes += gguf
            .tensor_byte_len(gguf.tensor(&p("hc_attn_up.weight")).unwrap())
            .unwrap() as u64;
        trunk_non_moe_bytes += gguf
            .tensor_byte_len(gguf.tensor(&p("hc_ffn_down_inject.weight")).unwrap())
            .unwrap() as u64;
        trunk_non_moe_bytes += gguf
            .tensor_byte_len(gguf.tensor(&p("hc_ffn_up.weight")).unwrap())
            .unwrap() as u64;

        let (qkv_off, ba_off, cv_off, dt_off, a_off, sn_off, so_off, cur_slot) = if is_recr {
            let s = gdn_slot;
            gdn_slot += 1;
            trunk_non_moe_bytes += gguf
                .tensor_byte_len(gguf.tensor(&p("attn_qkv_gate.weight")).unwrap())
                .unwrap() as u64;
            trunk_non_moe_bytes += gguf
                .tensor_byte_len(gguf.tensor(&p("ssm_beta_alpha.weight")).unwrap())
                .unwrap() as u64;
            trunk_non_moe_bytes += gguf
                .tensor_byte_len(gguf.tensor(&p("ssm_out.weight")).unwrap())
                .unwrap() as u64;
            (
                off_of(&p("attn_qkv_gate.weight")),
                off_of(&p("ssm_beta_alpha.weight")),
                off_of(&p("ssm_conv1d.weight")),
                off_of(&p("ssm_dt.bias")),
                off_of(&p("ssm_a")),
                off_of(&p("ssm_norm.weight")),
                off_of(&p("ssm_out.weight")),
                s,
            )
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0)
        };

        let r_off = off_of(&p("ffn_gate_inp.weight"));
        let sg_off = off_of(&p("ffn_gate_inp_shexp.weight"));
        let gsh_off = off_of(&p("ffn_gate_shexp.weight"));
        let ush_off = off_of(&p("ffn_up_shexp.weight"));
        let dsh_off = off_of(&p("ffn_down_shexp.weight"));
        shexp_bytes += gguf
            .tensor_byte_len(gguf.tensor(&p("ffn_gate_inp.weight")).unwrap())
            .unwrap() as u64;
        shexp_bytes += gguf
            .tensor_byte_len(gguf.tensor(&p("ffn_gate_shexp.weight")).unwrap())
            .unwrap() as u64;
        shexp_bytes += gguf
            .tensor_byte_len(gguf.tensor(&p("ffn_up_shexp.weight")).unwrap())
            .unwrap() as u64;
        shexp_bytes += gguf
            .tensor_byte_len(gguf.tensor(&p("ffn_down_shexp.weight")).unwrap())
            .unwrap() as u64;

        let t_gexp = gguf.tensor(&p("ffn_gate_exps.weight")).unwrap();
        let t_uexp = gguf.tensor(&p("ffn_up_exps.weight")).unwrap();
        let t_dexp = gguf.tensor(&p("ffn_down_exps.weight")).unwrap();
        assert_eq!(t_gexp.dtype, t_uexp.dtype);

        let g_exp_bytes = t_gexp
            .dtype
            .tensor_nbytes(&[N_EMBD as u64, N_FF_EXP as u64])
            .unwrap() as u64;
        let d_exp_bytes = t_dexp
            .dtype
            .tensor_nbytes(&[N_FF_EXP as u64, N_EMBD as u64])
            .unwrap() as u64;
        moe_only_bytes += (TOP_K as u64) * (2 * g_exp_bytes + d_exp_bytes);

        let dtype_id = |d: DType| -> u32 {
            match d {
                DType::Iq2Xxs => 16,
                DType::Iq2Xs => 17,
                DType::Iq1S => 19,
                DType::Iq1M => 29,
                DType::Q4K => 12,
                other => panic!("unexpected MoE dtype {other:?}"),
            }
        };

        layer_descs.push(PersistentMoeLayerDesc {
            is_recr: u32::from(is_recr),
            gdn_slot: cur_slot,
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
            ffn_gate_shexp_off: gsh_off,
            ffn_up_shexp_off: ush_off,
            ffn_down_shexp_off: dsh_off,
            ffn_gate_exps_off: off_of(&p("ffn_gate_exps.weight")),
            ffn_up_exps_off: off_of(&p("ffn_up_exps.weight")),
            ffn_down_exps_off: off_of(&p("ffn_down_exps.weight")),
            moe_gate_exp_bytes: g_exp_bytes,
            moe_down_exp_bytes: d_exp_bytes,
            moe_gate_dtype: dtype_id(t_gexp.dtype),
            moe_down_dtype: dtype_id(t_dexp.dtype),
            n_ff_exp: N_FF_EXP as u32,
            _pad_moe: 0,
        });
    }

    let (_, w_buf, output_off, output_bytes) = resolve("output.weight");
    assert_eq!(shared_buf_opt.unwrap().contents(), w_buf.contents());
    let output_bytes = output_bytes as u64;
    let total_full_bytes = trunk_non_moe_bytes + shexp_bytes + moe_only_bytes + output_bytes;
    println!(
        "Active bytes/token (40L trunk, {gdn_slot} GDN): non_moe={:.2} MB | shexp+router={:.2} MB | sparse_moe={:.2} MB | lm_head={:.2} MB | TOTAL={:.2} MB",
        trunk_non_moe_bytes as f64 / 1e6,
        shexp_bytes as f64 / 1e6,
        moe_only_bytes as f64 / 1e6,
        output_bytes as f64 / 1e6,
        total_full_bytes as f64 / 1e6,
    );

    // -----------------------------------------------------------------------
    // A. Real-Weight GPU vs CPU Parity
    // -----------------------------------------------------------------------
    println!("\n=== A. Real-Weight Sparse MoE IQ GPU vs CPU Parity ===");
    let x_2048: Vec<f32> = (0..N_EMBD)
        .map(|i| (i as f32 * 0.0131).sin() * 0.25)
        .collect();
    let x_512: Vec<f32> = (0..N_FF_EXP)
        .map(|i| (i as f32 * 0.0193).cos() * 0.25)
        .collect();

    let mut parity_json = serde_json::Map::new();

    let single_checks = [
        (
            "blk.0.ffn_gate_exps.weight",
            DType::Iq2Xxs,
            N_EMBD,
            N_FF_EXP,
            17usize,
            &x_2048[..],
        ),
        (
            "blk.0.ffn_down_exps.weight",
            DType::Iq2Xxs,
            N_FF_EXP,
            N_EMBD,
            17usize,
            &x_512[..],
        ),
        (
            "blk.8.ffn_gate_exps.weight",
            DType::Iq1S,
            N_EMBD,
            N_FF_EXP,
            42usize,
            &x_2048[..],
        ),
        (
            "blk.24.ffn_gate_exps.weight",
            DType::Iq1M,
            N_EMBD,
            N_FF_EXP,
            99usize,
            &x_2048[..],
        ),
        (
            "blk.32.ffn_down_exps.weight",
            DType::Iq2Xs,
            N_FF_EXP,
            N_EMBD,
            123usize,
            &x_512[..],
        ),
    ];

    for (name, dtype, k, n, eid, x) in single_checks {
        let (info, buf, boff, _len) = resolve(name);
        assert_eq!(info.dtype, dtype);
        let raw = gguf.tensor_exact_bytes(info).unwrap();
        let exp_bytes = dtype.tensor_nbytes(&[k as u64, n as u64]).unwrap() as u64;
        let cpu = matvec_moe_expert_ref(dtype, raw, eid, x, k, n).unwrap();

        let bx = ctx
            .device()
            .new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let by = ctx.device().new_buffer((n * 4) as u64, opts);
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        ctx.moe()
            .encode_mv_iq(
                enc,
                dtype,
                (buf, boff),
                (&bx, 0),
                (&by, 0),
                k as u32,
                n as u32,
                eid as u32,
                exp_bytes,
                32,
                512,
            )
            .unwrap();
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let gpu = unsafe { std::slice::from_raw_parts(by.contents().cast::<f32>(), n).to_vec() };
        let (ea, er) = max_abs_rel(&cpu, &gpu);
        let cpu_max = cpu.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!(
            "  {name:32} ({dtype:?} e={eid:3}): cpu_max={cpu_max:.4} abs={ea:.2e} rel={er:.2e}"
        );
        assert!(cpu_max > 1e-3, "{name} cpu output unexpectedly near-zero");
        assert!(er < 1e-4, "{name} parity failed: rel={er:.3e}");
        parity_json.insert(
            format!("{name}_e{eid}"),
            json!({"dtype": format!("{dtype:?}"), "cpu_max": cpu_max, "max_abs": ea, "max_rel": er}),
        );
    }

    // Full single-layer MoE + shexp + EVFM parity across all 4 dtype regimes (blk.0, blk.8, blk.24, blk.32)
    println!("\n=== A2. Full Single-Layer Sparse MoE + shexp + EVFM Parity ===");
    for &il in &[0usize, 8, 24, 32] {
        let p = |s: &str| format!("blk.{il}.{s}");
        let t_r = gguf.tensor(&p("ffn_gate_inp.weight")).unwrap();
        let t_sg = gguf.tensor(&p("ffn_gate_inp_shexp.weight")).unwrap();
        let t_gsh = gguf.tensor(&p("ffn_gate_shexp.weight")).unwrap();
        let t_ush = gguf.tensor(&p("ffn_up_shexp.weight")).unwrap();
        let t_dsh = gguf.tensor(&p("ffn_down_shexp.weight")).unwrap();
        let t_g = gguf.tensor(&p("ffn_gate_exps.weight")).unwrap();
        let t_u = gguf.tensor(&p("ffn_up_exps.weight")).unwrap();
        let t_d = gguf.tensor(&p("ffn_down_exps.weight")).unwrap();

        let wr = read_f32_slice(gguf.tensor_exact_bytes(t_r).unwrap());
        let wsg = read_f32_slice(gguf.tensor_exact_bytes(t_sg).unwrap());
        let gsh = gguf.tensor_exact_bytes(t_gsh).unwrap();
        let ush = gguf.tensor_exact_bytes(t_ush).unwrap();
        let dsh = gguf.tensor_exact_bytes(t_dsh).unwrap();
        let wg = gguf.tensor_exact_bytes(t_g).unwrap();
        let wu = gguf.tensor_exact_bytes(t_u).unwrap();
        let wd = gguf.tensor_exact_bytes(t_d).unwrap();

        let (rl, shexp_cpu) = ffn_shexp_and_router_ref(
            &x_2048, &wr, &wsg, gsh, ush, dsh, N_EMBD, N_EXPERT, N_FF_SHEXP,
        )
        .unwrap();
        let cpu_full = moe_layer_ffn_ref(
            &x_2048, &wr, &wsg, gsh, ush, dsh, t_g.dtype, wg, wu, t_d.dtype, wd, N_EMBD, N_EXPERT,
            TOP_K, N_FF_EXP, N_FF_SHEXP,
        )
        .unwrap();

        let (cpu_ids, _cpu_w) = moe_route_top8_ref(&rl, TOP_K).unwrap();
        let b_rl =
            ctx.device()
                .new_buffer_with_data(rl.as_ptr().cast(), (N_EXPERT * 4) as u64, opts);
        let b_ids = ctx.device().new_buffer((TOP_K * 4) as u64, opts);
        let b_ew = ctx.device().new_buffer((TOP_K * 4) as u64, opts);
        let b_x =
            ctx.device()
                .new_buffer_with_data(x_2048.as_ptr().cast(), (N_EMBD * 4) as u64, opts);
        let b_mid = ctx.device().new_buffer((TOP_K * N_FF_EXP * 4) as u64, opts);
        let b_sh =
            ctx.device()
                .new_buffer_with_data(shexp_cpu.as_ptr().cast(), (N_EMBD * 4) as u64, opts);
        let b_out = ctx.device().new_buffer((N_EMBD * 4) as u64, opts);

        let desc = &layer_descs[il];
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        ctx.moe().encode_route_top8(
            enc,
            (&b_rl, 0),
            (&b_ids, 0),
            (&b_ew, 0),
            N_EXPERT as u32,
            TOP_K as u32,
        );
        enc.memory_barrier_with_resources(&[&b_ids, &b_ew]);
        let gu_args = MoeGateUpArgs {
            k: N_EMBD as u32,
            n_ff: N_FF_EXP as u32,
            top_k: TOP_K as u32,
            dtype: desc.moe_gate_dtype,
            expert_bytes: desc.moe_gate_exp_bytes,
        };
        ctx.moe().encode_gate_up_silu(
            enc,
            &gu_args,
            (w_buf, desc.ffn_gate_exps_off),
            (w_buf, desc.ffn_up_exps_off),
            (&b_x, 0),
            (&b_ids, 0),
            (&b_mid, 0),
            32,
            512,
        );
        enc.memory_barrier_with_resources(&[&b_mid]);
        let dn_args = MoeDownMergeArgs {
            k: N_FF_EXP as u32,
            n: N_EMBD as u32,
            top_k: TOP_K as u32,
            dtype: desc.moe_down_dtype,
            has_shexp: 1,
            _pad: 0,
            expert_bytes: desc.moe_down_exp_bytes,
        };
        ctx.moe().encode_down_merge(
            enc,
            &dn_args,
            (w_buf, desc.ffn_down_exps_off),
            (&b_mid, 0),
            (&b_ids, 0),
            (&b_ew, 0),
            (&b_sh, 0),
            (&b_out, 0),
            64,
            256,
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let gpu_ids: Vec<usize> = unsafe {
            std::slice::from_raw_parts(b_ids.contents().cast::<u32>(), TOP_K)
                .iter()
                .map(|&v| v as usize)
                .collect()
        };
        let gpu_full =
            unsafe { std::slice::from_raw_parts(b_out.contents().cast::<f32>(), N_EMBD).to_vec() };
        let (ea, er) = max_abs_rel(&cpu_full, &gpu_full);
        let cpu_max = cpu_full.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!(
            "  blk.{il:02} ({:?}/{:?}) ids={:?}: cpu_max={cpu_max:.4} abs={ea:.2e} rel={er:.2e}",
            t_g.dtype, t_d.dtype, gpu_ids
        );
        assert_eq!(cpu_ids, gpu_ids, "blk.{il} top-8 router ID mismatch");
        assert!(cpu_max > 1e-3);
        assert!(er < 1e-4, "blk.{il} full MoE parity failed: rel={er:.3e}");
        parity_json.insert(
            format!("blk_{il}_full_moe"),
            json!({
                "gate_dtype": format!("{:?}", t_g.dtype),
                "down_dtype": format!("{:?}", t_d.dtype),
                "cpu_max": cpu_max,
                "max_abs": ea,
                "max_rel": er,
                "top8_ids": gpu_ids,
            }),
        );
    }

    // -----------------------------------------------------------------------
    // A3. Full 40-Layer Chained Persistent MoE Trunk + lm_head Parity
    // -----------------------------------------------------------------------
    println!("\n=== A3. Full 40L Chained Persistent MoE Trunk + lm_head Parity (tpg=640) ===");
    let n_gdn = gdn_slot as usize;
    let conv_len = n_gdn * 3 * 8192;
    let state_len = n_gdn * 32 * 128 * 128;
    let conv_in_init: Vec<f32> = (0..conv_len)
        .map(|i| ((i % 997) as f32 * 0.007).sin() * 0.05)
        .collect();
    let ssm_state_init: Vec<f32> = (0..state_len)
        .map(|i| ((i % 1009) as f32 * 0.003).cos() * 0.01)
        .collect();
    let init_res_hc: Vec<f32> = (0..8192).map(|i| (i as f32 * 0.0113).sin() * 0.2).collect();

    let mut cpu_res = init_res_hc.clone();
    let mut cpu_xn = mega_hc_norm_ref(
        &cpu_res,
        &read_f32_slice(
            gguf.tensor_exact_bytes(gguf.tensor("blk.0.hc_attn_norm.weight").unwrap())
                .unwrap(),
        ),
        N_EMBD,
        HC,
        1e-6,
    )
    .unwrap();
    let init_xn = cpu_xn.clone();
    let mut cpu_conv = conv_in_init.clone();
    let mut cpu_ssm = ssm_state_init.clone();
    let mut cpu_mixed = vec![0.0f32; N_EMBD];

    let mut g_idx = 0usize;
    for il in 0..N_LAYERS {
        let p = |s: &str| format!("blk.{il}.{s}");
        let is_recr = gguf.tensor(&p("ssm_out.weight")).is_some();

        let (lo_a, inj_a) = mega_hc_down_q8_0_ref(
            gguf.tensor_exact_bytes(gguf.tensor(&p("hc_attn_down_inject.weight")).unwrap())
                .unwrap(),
            &cpu_xn,
            8192,
            256,
            HC,
        )
        .unwrap();
        let mixed_a = mega_hc_up_mix_q4_k_ref(
            gguf.tensor_exact_bytes(gguf.tensor(&p("hc_attn_up.weight")).unwrap())
                .unwrap(),
            &lo_a,
            &cpu_xn,
            256,
            N_EMBD,
            HC,
        )
        .unwrap();

        if is_recr {
            let qkvz = matvec_q4_k_ref(
                gguf.tensor_exact_bytes(gguf.tensor(&p("attn_qkv_gate.weight")).unwrap())
                    .unwrap(),
                &mixed_a,
                N_EMBD,
                12288,
            )
            .unwrap();
            let ba = matvec_q8_0_ref(
                gguf.tensor_exact_bytes(gguf.tensor(&p("ssm_beta_alpha.weight")).unwrap())
                    .unwrap(),
                &mixed_a,
                N_EMBD,
                64,
            )
            .unwrap();
            let cv_slice = &mut cpu_conv[g_idx * 3 * 8192..(g_idx + 1) * 3 * 8192];
            let st_slice = &mut cpu_ssm[g_idx * 32 * 16384..(g_idx + 1) * 32 * 16384];
            let gdn_out = mega_gdn_step_ref(
                &qkvz,
                &ba,
                cv_slice,
                &read_f32_slice(
                    gguf.tensor_exact_bytes(gguf.tensor(&p("ssm_conv1d.weight")).unwrap())
                        .unwrap(),
                ),
                &read_f32_slice(
                    gguf.tensor_exact_bytes(gguf.tensor(&p("ssm_dt.bias")).unwrap())
                        .unwrap(),
                ),
                &read_f32_slice(
                    gguf.tensor_exact_bytes(gguf.tensor(&p("ssm_a")).unwrap())
                        .unwrap(),
                ),
                &read_f32_slice(
                    gguf.tensor_exact_bytes(gguf.tensor(&p("ssm_norm.weight")).unwrap())
                        .unwrap(),
                ),
                st_slice,
                16,
                32,
                128,
                1e-6,
            )
            .unwrap();
            let blk_out = matvec_q4_k_ref(
                gguf.tensor_exact_bytes(gguf.tensor(&p("ssm_out.weight")).unwrap())
                    .unwrap(),
                &gdn_out,
                4096,
                N_EMBD,
            )
            .unwrap();
            cpu_xn = mega_hc_post_norm_ref(
                &mut cpu_res,
                &blk_out,
                &inj_a,
                &read_f32_slice(
                    gguf.tensor_exact_bytes(gguf.tensor(&p("hc_ffn_norm.weight")).unwrap())
                        .unwrap(),
                ),
                N_EMBD,
                HC,
                1e-6,
            )
            .unwrap();
            g_idx += 1;
        }

        let (lo_f, inj_f) = mega_hc_down_q8_0_ref(
            gguf.tensor_exact_bytes(gguf.tensor(&p("hc_ffn_down_inject.weight")).unwrap())
                .unwrap(),
            &cpu_xn,
            8192,
            256,
            HC,
        )
        .unwrap();
        cpu_mixed = mega_hc_up_mix_q4_k_ref(
            gguf.tensor_exact_bytes(gguf.tensor(&p("hc_ffn_up.weight")).unwrap())
                .unwrap(),
            &lo_f,
            &cpu_xn,
            256,
            N_EMBD,
            HC,
        )
        .unwrap();

        let t_g = gguf.tensor(&p("ffn_gate_exps.weight")).unwrap();
        let t_d = gguf.tensor(&p("ffn_down_exps.weight")).unwrap();
        let blk_out = moe_layer_ffn_ref(
            &cpu_mixed,
            &read_f32_slice(
                gguf.tensor_exact_bytes(gguf.tensor(&p("ffn_gate_inp.weight")).unwrap())
                    .unwrap(),
            ),
            &read_f32_slice(
                gguf.tensor_exact_bytes(gguf.tensor(&p("ffn_gate_inp_shexp.weight")).unwrap())
                    .unwrap(),
            ),
            gguf.tensor_exact_bytes(gguf.tensor(&p("ffn_gate_shexp.weight")).unwrap())
                .unwrap(),
            gguf.tensor_exact_bytes(gguf.tensor(&p("ffn_up_shexp.weight")).unwrap())
                .unwrap(),
            gguf.tensor_exact_bytes(gguf.tensor(&p("ffn_down_shexp.weight")).unwrap())
                .unwrap(),
            t_g.dtype,
            gguf.tensor_exact_bytes(t_g).unwrap(),
            gguf.tensor_exact_bytes(gguf.tensor(&p("ffn_up_exps.weight")).unwrap())
                .unwrap(),
            t_d.dtype,
            gguf.tensor_exact_bytes(t_d).unwrap(),
            N_EMBD,
            N_EXPERT,
            TOP_K,
            N_FF_EXP,
            N_FF_SHEXP,
        )
        .unwrap();

        if il + 1 < N_LAYERS {
            let next_an = read_f32_slice(
                gguf.tensor_exact_bytes(
                    gguf.tensor(&format!("blk.{}.hc_attn_norm.weight", il + 1))
                        .unwrap(),
                )
                .unwrap(),
            );
            cpu_xn =
                mega_hc_post_norm_ref(&mut cpu_res, &blk_out, &inj_f, &next_an, N_EMBD, HC, 1e-6)
                    .unwrap();
        } else {
            for s in 0..HC {
                let inj = inj_f[s];
                for i in 0..N_EMBD {
                    cpu_res[s * N_EMBD + i] += blk_out[i] * inj;
                }
            }
        }
    }
    let out_raw = gguf
        .tensor_exact_bytes(gguf.tensor("output.weight").unwrap())
        .unwrap();
    let row_bytes_q5 = (N_EMBD / 256) * 176;
    let cpu_logits_4096 =
        matvec_q5_k_ref(&out_raw[..4096 * row_bytes_q5], &cpu_mixed, N_EMBD, 4096).unwrap();

    // Persistent GPU buffers
    let b_descs = ctx.device().new_buffer_with_data(
        layer_descs.as_ptr().cast(),
        (layer_descs.len() * std::mem::size_of::<PersistentMoeLayerDesc>()) as u64,
        opts,
    );
    let mut scratch_init = vec![0.0f32; moe_scratch_layout::TOTAL_MOE_FLOATS];
    scratch_init[moe_scratch_layout::OFF_RES_HC..moe_scratch_layout::OFF_RES_HC + 8192]
        .copy_from_slice(&init_res_hc);
    scratch_init[moe_scratch_layout::OFF_XN..moe_scratch_layout::OFF_XN + 8192]
        .copy_from_slice(&init_xn);
    let b_scratch = ctx.device().new_buffer_with_data(
        scratch_init.as_ptr().cast(),
        (scratch_init.len() * 4) as u64,
        opts,
    );
    let b_conv_in = ctx.device().new_buffer_with_data(
        conv_in_init.as_ptr().cast(),
        (conv_len * 4) as u64,
        opts,
    );
    let b_conv_out = ctx.device().new_buffer((conv_len * 4) as u64, opts);
    let b_ssm = ctx.device().new_buffer_with_data(
        ssm_state_init.as_ptr().cast(),
        (state_len * 4) as u64,
        opts,
    );
    let b_logits = ctx.device().new_buffer((248_320 * 4) as u64, opts);
    let bar_zeros = [0u32; 64];
    let b_bar = ctx
        .device()
        .new_buffer_with_data(bar_zeros.as_ptr().cast(), 256, opts);

    let cb = ctx.queue().new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    ctx.moe().encode_full_40l_moe_decode(
        enc,
        ctx.mega(),
        &layer_descs,
        (&b_descs, 0),
        (w_buf, 0),
        (&b_scratch, 0),
        (&b_conv_in, 0),
        (&b_conv_out, 0),
        (&b_ssm, 0),
        (&b_bar, 0),
        (&b_logits, 0),
        output_off,
        N_EXPERT as u32,
        TOP_K as u32,
        1e-6,
        640,
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let gpu_res =
        unsafe { std::slice::from_raw_parts(b_scratch.contents().cast::<f32>(), 8192).to_vec() };
    let gpu_logits_4096 =
        unsafe { std::slice::from_raw_parts(b_logits.contents().cast::<f32>(), 4096).to_vec() };
    let (ra, rr) = max_abs_rel(&cpu_res, &gpu_res);
    let (la, lr) = max_abs_rel(&cpu_logits_4096, &gpu_logits_4096);
    let res_max = cpu_res.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let log_max = cpu_logits_4096.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!(
        "  40L chained REAL MoE parity @ tpg=640: res_hc max={res_max:.3} abs={ra:.2e} rel={rr:.2e} | logits max={log_max:.3} abs={la:.2e} rel={lr:.2e}"
    );
    assert!(
        res_max > 1e-2 && log_max > 1e-2,
        "40L chained output unexpectedly zero"
    );
    assert!(
        rr < 1e-4 && lr < 1e-4,
        "40L chained MoE parity exceeded 1e-4 (rr={rr:.3e}, lr={lr:.3e})"
    );
    parity_json.insert(
        "chained_40l_persistent_moe_tpg640".into(),
        json!({
            "res_hc_max": res_max, "res_hc_abs": ra, "res_hc_rel": rr,
            "logits_max": log_max, "logits_abs": la, "logits_rel": lr,
        }),
    );

    // -----------------------------------------------------------------------
    // B. Isolated Real-Weight IQ Dtype Bandwidth
    // -----------------------------------------------------------------------
    println!("\n=== B. Isolated Real-Weight IQ Dtype Bandwidth (M1 Max 321.3 GB/s ceil / 400.0 GB/s nom) ===");
    let mut isolated_json = serde_json::Map::new();
    let bench_cases = [
        (
            "IQ2_XXS_gate_K2048",
            "blk.0.ffn_gate_exps.weight",
            DType::Iq2Xxs,
            N_EMBD,
            N_FF_EXP,
            &x_2048[..],
        ),
        (
            "IQ2_XXS_down_K512",
            "blk.0.ffn_down_exps.weight",
            DType::Iq2Xxs,
            N_FF_EXP,
            N_EMBD,
            &x_512[..],
        ),
        (
            "IQ2_XS_down_K512",
            "blk.32.ffn_down_exps.weight",
            DType::Iq2Xs,
            N_FF_EXP,
            N_EMBD,
            &x_512[..],
        ),
        (
            "IQ1_S_gate_K2048",
            "blk.8.ffn_gate_exps.weight",
            DType::Iq1S,
            N_EMBD,
            N_FF_EXP,
            &x_2048[..],
        ),
        (
            "IQ1_M_gate_K2048",
            "blk.24.ffn_gate_exps.weight",
            DType::Iq1M,
            N_EMBD,
            N_FF_EXP,
            &x_2048[..],
        ),
    ];

    for (label, name, dtype, k, n, x) in bench_cases {
        let (_info, buf, boff, _len) = resolve(name);
        let exp_bytes = dtype.tensor_nbytes(&[k as u64, n as u64]).unwrap() as u64;
        // Sweep 64 experts per CB to amortize launch overhead cleanly while reading cold-ish slices
        let n_batch = 64u64;
        let bx = ctx
            .device()
            .new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let by = ctx.device().new_buffer((n as u64 * 4) * n_batch, opts);

        let mut best = (f64::MAX, 0u64, 0u64);
        for &(n_tgs, tpg) in &[(32u64, 512u64), (32, 640), (64, 256), (64, 512)] {
            if tpg
                > ctx
                    .moe()
                    .mv_pipeline(dtype)
                    .unwrap()
                    .max_total_threads_per_threadgroup()
            {
                continue;
            }
            for _ in 0..WARMUP {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                for e in 0..n_batch {
                    ctx.moe()
                        .encode_mv_iq(
                            enc,
                            dtype,
                            (buf, boff),
                            (&bx, 0),
                            (&by, e * (n as u64) * 4),
                            k as u32,
                            n as u32,
                            (e * 3) as u32 % (N_EXPERT as u32),
                            exp_bytes,
                            n_tgs,
                            tpg,
                        )
                        .unwrap();
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            let mut times = Vec::with_capacity(ITERS);
            for _ in 0..ITERS {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                for e in 0..n_batch {
                    ctx.moe()
                        .encode_mv_iq(
                            enc,
                            dtype,
                            (buf, boff),
                            (&bx, 0),
                            (&by, e * (n as u64) * 4),
                            k as u32,
                            n as u32,
                            (e * 3) as u32 % (N_EXPERT as u32),
                            exp_bytes,
                            n_tgs,
                            tpg,
                        )
                        .unwrap();
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                times.push(command_buffer_gpu_seconds(cb));
            }
            let med = median(times);
            if med < best.0 {
                best = (med, n_tgs, tpg);
            }
        }
        let bytes = exp_bytes * n_batch;
        let (gbs, pct_c, pct_n) = fmt_bw(bytes, best.0);
        println!(
            "  {label:20}: {:6.3} ms (x{n_batch}) | {gbs:6.1} GB/s ({pct_c:5.1}% ceil / {pct_n:5.1}% nom) [grid={}x{}]",
            best.0 * 1e3,
            best.1,
            best.2,
        );
        isolated_json.insert(
            label.into(),
            json!({
                "bytes": bytes,
                "gpu_ms": best.0 * 1e3,
                "gbs": gbs,
                "pct_ceiling_321_3": pct_c,
                "pct_nominal_400": pct_n,
                "grid_tgs": best.1,
                "threads_per_tg": best.2,
            }),
        );
    }

    // Fused 8-expert real-weight MoE kernel throughput per dtype regime (amortizes tg_lut!)
    println!("\n=== B2. Fused Top-8 Real-Weight MoE Kernel Bandwidth (tg_lut amortized) ===");
    let b_ids_b2 = ctx.device().new_buffer((TOP_K * 4) as u64, opts);
    let b_ew_b2 = ctx.device().new_buffer((TOP_K * 4) as u64, opts);
    let b_mid_b2 = ctx.device().new_buffer((TOP_K * N_FF_EXP * 4) as u64, opts);
    let b_sh_b2 = ctx.device().new_buffer((N_EMBD * 4) as u64, opts);
    let b_out_b2 = ctx.device().new_buffer((N_EMBD * 4) as u64, opts);
    let b_x_b2 =
        ctx.device()
            .new_buffer_with_data(x_2048.as_ptr().cast(), (N_EMBD * 4) as u64, opts);
    unsafe {
        let ip = b_ids_b2.contents().cast::<u32>();
        let wp = b_ew_b2.contents().cast::<f32>();
        for k in 0..TOP_K {
            *ip.add(k) = (k * 29 + 5) as u32;
            *wp.add(k) = 1.0 / TOP_K as f32;
        }
    }
    let mut fused_json = serde_json::Map::new();
    for &(label, il, is_gate) in &[
        ("IQ2_XXS_gate_up_8e", 0usize, true),
        ("IQ1_S_gate_up_8e", 8usize, true),
        ("IQ1_M_gate_up_8e", 24usize, true),
        ("IQ2_XXS_down_8e", 0usize, false),
        ("IQ2_XS_down_8e", 32usize, false),
    ] {
        let desc = &layer_descs[il];
        let bytes = if is_gate {
            (TOP_K as u64) * 2 * desc.moe_gate_exp_bytes
        } else {
            (TOP_K as u64) * desc.moe_down_exp_bytes
        };
        let run_one = || {
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for _ in 0..8 {
                if is_gate {
                    let gu_args = MoeGateUpArgs {
                        k: N_EMBD as u32,
                        n_ff: N_FF_EXP as u32,
                        top_k: TOP_K as u32,
                        dtype: desc.moe_gate_dtype,
                        expert_bytes: desc.moe_gate_exp_bytes,
                    };
                    ctx.moe().encode_gate_up_silu(
                        enc,
                        &gu_args,
                        (w_buf, desc.ffn_gate_exps_off),
                        (w_buf, desc.ffn_up_exps_off),
                        (&b_x_b2, 0),
                        (&b_ids_b2, 0),
                        (&b_mid_b2, 0),
                        32,
                        512,
                    );
                } else {
                    let dn_args = MoeDownMergeArgs {
                        k: N_FF_EXP as u32,
                        n: N_EMBD as u32,
                        top_k: TOP_K as u32,
                        dtype: desc.moe_down_dtype,
                        has_shexp: 1,
                        _pad: 0,
                        expert_bytes: desc.moe_down_exp_bytes,
                    };
                    ctx.moe().encode_down_merge(
                        enc,
                        &dn_args,
                        (w_buf, desc.ffn_down_exps_off),
                        (&b_mid_b2, 0),
                        (&b_ids_b2, 0),
                        (&b_ew_b2, 0),
                        (&b_sh_b2, 0),
                        (&b_out_b2, 0),
                        64,
                        256,
                    );
                }
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            command_buffer_gpu_seconds(cb) / 8.0
        };
        for _ in 0..WARMUP {
            let _ = run_one();
        }
        let med = median((0..ITERS).map(|_| run_one()).collect());
        let (gbs, pc, pn) = fmt_bw(bytes, med);
        println!(
            "  {label:20}: {:6.3} ms ({:.2} MB) | {gbs:6.1} GB/s ({pc:5.1}% ceil / {pn:5.1}% nom)",
            med * 1e3,
            bytes as f64 / 1e6,
        );
        fused_json.insert(
            label.into(),
            json!({"bytes": bytes, "gpu_ms": med * 1e3, "gbs": gbs, "pct_ceiling_321_3": pc, "pct_nominal_400": pn}),
        );
    }

    // -----------------------------------------------------------------------
    // C. 40L Sparse MoE Standalone (80 disp) vs Spill-Free 40L Persistent-Core + MoE + lm_head
    // -----------------------------------------------------------------------
    println!("\n=== C. 40L Sparse MoE & Spill-Free 40L Persistent-Core + Sparse MoE + lm_head ===");
    // Standalone 40L sparse MoE (gate_up_silu + down_merge per layer = 80 dispatches)
    let b_ids_s = ctx.device().new_buffer((N_LAYERS * TOP_K * 4) as u64, opts);
    let b_ew_s = ctx.device().new_buffer((N_LAYERS * TOP_K * 4) as u64, opts);
    let b_x_s =
        ctx.device()
            .new_buffer_with_data(x_2048.as_ptr().cast(), (N_EMBD * 4) as u64, opts);
    let b_mid_s = ctx.device().new_buffer((TOP_K * N_FF_EXP * 4) as u64, opts);
    let b_sh_s = ctx.device().new_buffer((N_EMBD * 4) as u64, opts);
    let b_out_s = ctx.device().new_buffer((N_EMBD * 4) as u64, opts);
    unsafe {
        let ip = b_ids_s.contents().cast::<u32>();
        let wp = b_ew_s.contents().cast::<f32>();
        for il in 0..N_LAYERS {
            for k in 0..TOP_K {
                *ip.add(il * TOP_K + k) = ((il * 17 + k * 29 + 3) % N_EXPERT) as u32;
                *wp.add(il * TOP_K + k) = 1.0 / TOP_K as f32;
            }
        }
    }

    let run_standalone_moe = || {
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        for (il, desc) in layer_descs.iter().enumerate() {
            let ioff = (il * TOP_K * 4) as u64;
            let gu_args = MoeGateUpArgs {
                k: N_EMBD as u32,
                n_ff: N_FF_EXP as u32,
                top_k: TOP_K as u32,
                dtype: desc.moe_gate_dtype,
                expert_bytes: desc.moe_gate_exp_bytes,
            };
            ctx.moe().encode_gate_up_silu(
                enc,
                &gu_args,
                (w_buf, desc.ffn_gate_exps_off),
                (w_buf, desc.ffn_up_exps_off),
                (&b_x_s, 0),
                (&b_ids_s, ioff),
                (&b_mid_s, 0),
                32,
                512,
            );
            enc.memory_barrier_with_resources(&[&b_mid_s]);
            let dn_args = MoeDownMergeArgs {
                k: N_FF_EXP as u32,
                n: N_EMBD as u32,
                top_k: TOP_K as u32,
                dtype: desc.moe_down_dtype,
                has_shexp: 1,
                _pad: 0,
                expert_bytes: desc.moe_down_exp_bytes,
            };
            ctx.moe().encode_down_merge(
                enc,
                &dn_args,
                (w_buf, desc.ffn_down_exps_off),
                (&b_mid_s, 0),
                (&b_ids_s, ioff),
                (&b_ew_s, ioff),
                (&b_sh_s, 0),
                (&b_out_s, 0),
                64,
                256,
            );
            enc.memory_barrier_with_resources(&[&b_out_s]);
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        command_buffer_gpu_seconds(cb)
    };
    for _ in 0..WARMUP {
        let _ = run_standalone_moe();
    }
    let st_moe_times: Vec<f64> = (0..ITERS).map(|_| run_standalone_moe()).collect();
    let st_moe_med = median(st_moe_times);
    let (st_gbs, st_pc, st_pn) = fmt_bw(moe_only_bytes, st_moe_med);
    println!(
        "  Standalone 40L Sparse MoE (80 disp, {:.2} MB): {:6.3} ms | {st_gbs:6.1} GB/s ({st_pc:5.1}% ceil / {st_pn:5.1}% nom)",
        moe_only_bytes as f64 / 1e6,
        st_moe_med * 1e3,
    );

    // Spill-free 40L Persistent-Core + Sparse MoE + lm_head (122 dispatches in 1 CB!)
    let mut full_results = serde_json::Map::new();
    for &tpg in &[512u64, 640u64] {
        if tpg
            > ctx
                .moe()
                .persistent_layer_pre_moe
                .max_total_threads_per_threadgroup()
        {
            continue;
        }
        let run_full = || {
            unsafe {
                std::ptr::write_bytes(b_bar.contents().cast::<u8>(), 0, 256);
                std::ptr::copy_nonoverlapping(
                    scratch_init.as_ptr(),
                    b_scratch.contents().cast::<f32>(),
                    8192 * 2,
                );
            }
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            ctx.moe().encode_full_40l_moe_decode(
                enc,
                ctx.mega(),
                &layer_descs,
                (&b_descs, 0),
                (w_buf, 0),
                (&b_scratch, 0),
                (&b_conv_in, 0),
                (&b_conv_out, 0),
                (&b_ssm, 0),
                (&b_bar, 0),
                (&b_logits, 0),
                output_off,
                N_EXPERT as u32,
                TOP_K as u32,
                1e-6,
                tpg,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            command_buffer_gpu_seconds(cb)
        };
        for _ in 0..WARMUP {
            let _ = run_full();
        }
        let times: Vec<f64> = (0..ITERS).map(|_| run_full()).collect();
        let med = median(times);
        let (gbs, pc, pn) = fmt_bw(total_full_bytes, med);
        println!(
            "  Spill-Free 40L Full+MoE+lm_head 122d (32x{tpg}, {:.2} MB): {:6.3} ms | {gbs:6.1} GB/s ({pc:5.1}% ceil / {pn:5.1}% nom) | {:.1} tok/s",
            total_full_bytes as f64 / 1e6,
            med * 1e3,
            1.0 / med,
        );
        full_results.insert(
            format!("spill_free_40l_full_moe_lmhead_122d_tpg{tpg}"),
            json!({
                "bytes": total_full_bytes,
                "gpu_ms": med * 1e3,
                "gbs": gbs,
                "pct_ceiling_321_3": pc,
                "pct_nominal_400": pn,
                "est_tok_s_trunk_moe_lmhead": 1.0 / med,
                "dispatches": 122,
                "tpg": tpg,
            }),
        );
    }

    let fp_gib = current_phys_footprint_gib();
    println!("\nPeak phys_footprint: {fp_gib:.3} GiB");

    let out_json = json!({
        "wave": "10-stage-2b-2-moe-iq",
        "device": ctx.device_name(),
        "ceiling_gbs_measured": M1_MAX_CEILING_GBS,
        "nominal_gbs": M1_MAX_NOMINAL_GBS,
        "active_bytes_per_token": {
            "trunk_non_moe": trunk_non_moe_bytes,
            "shexp_and_router": shexp_bytes,
            "sparse_moe_40l": moe_only_bytes,
            "lm_head": output_bytes,
            "total_40l_full_moe_lmhead": total_full_bytes,
        },
        "parity": parity_json,
        "isolated_iq_bandwidth": isolated_json,
        "fused_8e_iq_bandwidth": fused_json,
        "standalone_40l_moe_80d": {
            "bytes": moe_only_bytes,
            "gpu_ms": st_moe_med * 1e3,
            "gbs": st_gbs,
            "pct_ceiling_321_3": st_pc,
            "pct_nominal_400": st_pn,
            "dispatches": 80,
        },
        "persistent_40l_full_moe_lmhead": full_results,
        "phys_footprint_gib": fp_gib,
        "history": {
            "stage_2b2_monolithic_2d_tpg640_ms": 24.138,
            "stage_2b2_standalone_moe_80d_ms": 5.011,
            "stage_2b2_5_monolithic_2d_tpg640_ms": 22.893,
            "stage_2b2_5_standalone_moe_80d_ms": 3.691,
        },
    });

    if let Ok(path) = std::env::var("EVON_BENCH_JSON") {
        std::fs::write(&path, serde_json::to_string_pretty(&out_json).unwrap())
            .expect("write EVON_BENCH_JSON");
        println!("Wrote JSON archive: {path}");
    }
}
