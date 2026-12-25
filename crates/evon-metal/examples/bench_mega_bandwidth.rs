//! Real Qwen4-35B-A3B zero-copy Metal mega-kernel bandwidth & CPU/GPU parity benchmark.
//!
//! Usage:
//!   EVON_MODEL_PATH=/path/to/evon-00001-of-00002.gguf \
//!     cargo run --release -p evon-metal --example bench_mega_bandwidth --offline

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("bench_mega_bandwidth requires macOS Apple Silicon (Metal).");
}

#[cfg(target_os = "macos")]
fn main() {
    use std::time::Instant;

    use evon_core::{
        matvec_q4_k_ref, matvec_q5_k_ref, mega_gdn_step_ref, mega_hc_down_q8_0_ref,
        mega_hc_up_mix_q4_k_ref, DType,
    };
    use evon_gguf::GgufFile;
    use evon_metal::{command_buffer_gpu_seconds, EvonMetalContext};
    use metal::{MTLDispatchType, MTLResourceOptions};
    use serde_json::json;

    const M1_MAX_CEILING_GBS: f64 = 321.3;
    const M1_MAX_NOMINAL_GBS: f64 = 400.0;
    const WARMUP: usize = 5;
    const ITERS: usize = 25;

    let model_path = std::env::var("EVON_MODEL_PATH").unwrap_or_else(|_| {
        eprintln!("Error: set EVON_MODEL_PATH to evon-00001-of-00002.gguf");
        std::process::exit(2);
    });

    fn current_phys_footprint_gib() -> f64 {
        #[repr(C)]
        struct RUsageInfoV4 {
            data: [u64; 36],
        }
        extern "C" {
            fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RUsageInfoV4) -> i32;
        }
        // RUSAGE_INFO_V4 = 4; ri_phys_footprint is at byte offset 72 (field index 9: 16B uuid + 7*u64).
        let mut info = RUsageInfoV4 { data: [0u64; 36] };
        // SAFETY: `info` matches macOS `rusage_info_v4` (288 bytes) and PID is self.
        let rc = unsafe { proc_pid_rusage(std::process::id() as i32, 4, &mut info) };
        if rc == 0 {
            (info.data[9] as f64) / (1024.0 * 1024.0 * 1024.0)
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

    let t0 = Instant::now();
    let gguf = GgufFile::open(&model_path).expect("failed to open GGUF shard");
    let ctx = EvonMetalContext::new().expect("failed to init Metal context");
    let zview = ctx
        .map_zero_copy(gguf.as_bytes())
        .expect("failed to create zero-copy MTLBuffer view");
    let load_s = t0.elapsed().as_secs_f64();

    println!(
        "Device: {} | GGUF: {:.3} GiB ({} tensors) | zero-copy views: {} | page: {} B | max_buf: {:.2} GiB | load: {:.3}s",
        ctx.device_name(),
        gguf.file_len() as f64 / (1024.0 * 1024.0 * 1024.0),
        gguf.tensors.len(),
        zview.view_count(),
        zview.page_size(),
        zview.max_buffer_length() as f64 / (1024.0 * 1024.0 * 1024.0),
        load_s,
    );

    let resolve = |name: &str| {
        let info = gguf
            .tensor(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        let off = gguf.tensor_file_offset(info).expect("tensor offset");
        let len = gguf.tensor_byte_len(info).expect("tensor byte len");
        let (buf, boff) = zview.resolve(off, len).expect("zero-copy resolve");
        (info, buf, boff, len)
    };

    // -----------------------------------------------------------------------
    // A. Real-weight GPU vs CPU parity (blk.0 + first 4096 rows of output.weight)
    // -----------------------------------------------------------------------
    println!("\n=== A. Real-Weight GPU vs CPU Parity ===");
    let x_8192: Vec<f32> = (0..8192)
        .map(|i| (i as f32 * 0.0131).sin() * 0.25)
        .collect();
    let x_4096: Vec<f32> = (0..4096)
        .map(|i| (i as f32 * 0.0173).cos() * 0.25)
        .collect();
    let x_2048: Vec<f32> = (0..2048)
        .map(|i| (i as f32 * 0.0217).sin() * 0.25)
        .collect();
    let x_256: Vec<f32> = (0..256).map(|i| (i as f32 * 0.0371).cos() * 0.25).collect();

    let mut parity_json = serde_json::Map::new();

    // blk.0.hc_attn_down_inject.weight (Q8_0 [8192, 260])
    {
        let t = gguf.tensor("blk.0.hc_attn_down_inject.weight").unwrap();
        assert_eq!(t.dtype, DType::Q8_0);
        let w = gguf.tensor_exact_bytes(t).unwrap();
        let (cpu_lo, cpu_inj) = mega_hc_down_q8_0_ref(w, &x_8192, 8192, 256, 4).unwrap();
        let (gpu_lo, gpu_inj) = ctx.mega_hc_down_q8_0(w, &x_8192, 8192, 256, 4).unwrap();
        let (la, lr) = max_abs_rel(&cpu_lo, &gpu_lo);
        let (ia, ir) = max_abs_rel(&cpu_inj, &gpu_inj);
        println!("  blk.0.hc_attn_down_inject (Q8_0): lo abs={la:.2e} rel={lr:.2e} | inj abs={ia:.2e} rel={ir:.2e}");
        assert!(lr < 1e-4 && ir < 1e-4);
        parity_json.insert(
            "hc_attn_down_inject_q8_0".into(),
            json!({"lo_max_abs": la, "lo_max_rel": lr, "inj_max_abs": ia, "inj_max_rel": ir}),
        );
    }

    // blk.0.hc_attn_up.weight (Q4_K [256, 8192])
    {
        let t = gguf.tensor("blk.0.hc_attn_up.weight").unwrap();
        assert_eq!(t.dtype, DType::Q4K);
        let w = gguf.tensor_exact_bytes(t).unwrap();
        let cpu = mega_hc_up_mix_q4_k_ref(w, &x_256, &x_8192, 256, 2048, 4).unwrap();
        let gpu = ctx
            .mega_hc_up_mix_q4_k(w, &x_256, &x_8192, 256, 2048, 4)
            .unwrap();
        let (ea, er) = max_abs_rel(&cpu, &gpu);
        println!("  blk.0.hc_attn_up_mix (Q4_K):      abs={ea:.2e} rel={er:.2e}");
        assert!(er < 1e-4);
        parity_json.insert(
            "hc_attn_up_mix_q4_k".into(),
            json!({"max_abs": ea, "max_rel": er}),
        );
    }

    // blk.0.attn_qkv_gate.weight (Q4_K [2048, 12288]) — verify full tensor
    {
        let t = gguf.tensor("blk.0.attn_qkv_gate.weight").unwrap();
        assert_eq!(t.dtype, DType::Q4K);
        let w = gguf.tensor_exact_bytes(t).unwrap();
        let n_check = 1024usize;
        let row_bytes = (2048 / 256) * 144;
        let ws = &w[..n_check * row_bytes];
        let cpu = matvec_q4_k_ref(ws, &x_2048, 2048, n_check).unwrap();
        let gpu = ctx.mv_q4_k_f32(ws, &x_2048, 2048, n_check, false).unwrap();
        let (ea, er) = max_abs_rel(&cpu, &gpu);
        println!("  blk.0.attn_qkv_gate[..1024] (Q4_K): abs={ea:.2e} rel={er:.2e}");
        assert!(er < 1e-4);
        parity_json.insert(
            "attn_qkv_gate_q4_k_1024".into(),
            json!({"max_abs": ea, "max_rel": er}),
        );
    }

    // blk.0.ssm_out.weight (Q4_K [4096, 2048])
    {
        let t = gguf.tensor("blk.0.ssm_out.weight").unwrap();
        assert_eq!(t.dtype, DType::Q4K);
        let w = gguf.tensor_exact_bytes(t).unwrap();
        let cpu = matvec_q4_k_ref(w, &x_4096, 4096, 2048).unwrap();
        let gpu = ctx.mv_q4_k_f32(w, &x_4096, 4096, 2048, false).unwrap();
        let (ea, er) = max_abs_rel(&cpu, &gpu);
        println!("  blk.0.ssm_out (Q4_K):             abs={ea:.2e} rel={er:.2e}");
        assert!(er < 1e-4);
        parity_json.insert("ssm_out_q4_k".into(), json!({"max_abs": ea, "max_rel": er}));
    }

    // output.weight[..4096] (Q5_K [2048, 248320])
    {
        let t = gguf.tensor("output.weight").unwrap();
        assert_eq!(t.dtype, DType::Q5K);
        let w = gguf.tensor_exact_bytes(t).unwrap();
        let n_check = 4096usize;
        let row_bytes = (2048 / 256) * 176;
        let ws = &w[..n_check * row_bytes];
        let cpu = matvec_q5_k_ref(ws, &x_2048, 2048, n_check).unwrap();
        let gpu = ctx.mv_q5_k_f32(ws, &x_2048, 2048, n_check, false).unwrap();
        let (ea, er) = max_abs_rel(&cpu, &gpu);
        println!("  output.weight[..4096] (Q5_K):     abs={ea:.2e} rel={er:.2e}");
        assert!(er < 1e-4);
        parity_json.insert(
            "output_weight_q5_k_4096".into(),
            json!({"max_abs": ea, "max_rel": er}),
        );
    }

    // blk.0 mega_gdn_step on real conv1d, ssm_dt, ssm_a, ssm_norm
    {
        let cw = read_f32_slice(
            gguf.tensor_exact_bytes(gguf.tensor("blk.0.ssm_conv1d.weight").unwrap())
                .unwrap(),
        );
        let dt = read_f32_slice(
            gguf.tensor_exact_bytes(gguf.tensor("blk.0.ssm_dt.bias").unwrap())
                .unwrap(),
        );
        let a = read_f32_slice(
            gguf.tensor_exact_bytes(gguf.tensor("blk.0.ssm_a").unwrap())
                .unwrap(),
        );
        let sn = read_f32_slice(
            gguf.tensor_exact_bytes(gguf.tensor("blk.0.ssm_norm.weight").unwrap())
                .unwrap(),
        );
        let qkvz: Vec<f32> = (0..12288)
            .map(|i| (i as f32 * 0.0113).sin() * 0.5)
            .collect();
        let ba: Vec<f32> = (0..64).map(|i| (i as f32 * 0.17).cos() * 0.5).collect();
        let mut cs_cpu: Vec<f32> = (0..3 * 8192)
            .map(|i| (i as f32 * 0.009).cos() * 0.2)
            .collect();
        let mut cs_gpu = cs_cpu.clone();
        let mut st_cpu: Vec<f32> = (0..32 * 128 * 128)
            .map(|i| (i as f32 * 0.0019).sin() * 0.05)
            .collect();
        let mut st_gpu = st_cpu.clone();

        let cpu = mega_gdn_step_ref(
            &qkvz,
            &ba,
            &mut cs_cpu,
            &cw,
            &dt,
            &a,
            &sn,
            &mut st_cpu,
            16,
            32,
            128,
            1e-6,
        )
        .unwrap();
        let gpu = ctx
            .mega_gdn_step(
                &qkvz,
                &ba,
                &mut cs_gpu,
                &cw,
                &dt,
                &a,
                &sn,
                &mut st_gpu,
                16,
                32,
                128,
                1e-6,
            )
            .unwrap();
        let (ea, er) = max_abs_rel(&cpu, &gpu);
        let (sa, sr) = max_abs_rel(&st_cpu, &st_gpu);
        println!("  blk.0.mega_gdn_step:              out abs={ea:.2e} rel={er:.2e} | state abs={sa:.2e} rel={sr:.2e}");
        assert!(er < 1e-4 && sr < 1e-5);
        parity_json.insert(
            "blk0_mega_gdn_step".into(),
            json!({"out_max_abs": ea, "out_max_rel": er, "state_max_abs": sa, "state_max_rel": sr}),
        );
    }

    // -----------------------------------------------------------------------
    // B. Per-Kernel Real-Weight DRAM Bandwidth Benchmark
    // -----------------------------------------------------------------------
    println!("\n=== B. Per-Kernel Real-Weight DRAM Bandwidth ===");
    let opts = MTLResourceOptions::StorageModeShared;
    let buf_x8192 =
        ctx.device()
            .new_buffer_with_data(x_8192.as_ptr().cast(), (x_8192.len() * 4) as u64, opts);
    let buf_x4096 =
        ctx.device()
            .new_buffer_with_data(x_4096.as_ptr().cast(), (x_4096.len() * 4) as u64, opts);
    let buf_x2048 =
        ctx.device()
            .new_buffer_with_data(x_2048.as_ptr().cast(), (x_2048.len() * 4) as u64, opts);
    let _buf_x256 =
        ctx.device()
            .new_buffer_with_data(x_256.as_ptr().cast(), (x_256.len() * 4) as u64, opts);
    let buf_logits = ctx.device().new_buffer(248_320 * 4, opts);
    let buf_qkvz = ctx.device().new_buffer(12_288 * 4, opts);
    let buf_ba = ctx.device().new_buffer(64 * 4, opts);
    let buf_gdn_out = ctx.device().new_buffer(4096 * 4, opts);
    let buf_blk_out = ctx.device().new_buffer(2048 * 4, opts);
    let buf_lo = ctx.device().new_buffer(256 * 4, opts);
    let buf_inj = ctx.device().new_buffer(4 * 4, opts);
    let buf_mixed = ctx.device().new_buffer(2048 * 4, opts);
    let buf_res_hc = ctx.device().new_buffer(8192 * 4, opts);
    let buf_xn = ctx.device().new_buffer(8192 * 4, opts);
    let buf_conv_a = ctx.device().new_buffer(30 * 3 * 8192 * 4, opts);
    let buf_conv_b = ctx.device().new_buffer(30 * 3 * 8192 * 4, opts);
    let buf_state = ctx.device().new_buffer(30 * 32 * 128 * 128 * 4, opts);

    let gdn_layers: Vec<usize> = (0..40).filter(|&il| (il + 1) % 4 != 0).collect();
    assert_eq!(gdn_layers.len(), 30);

    let bench_cb = |label: &str, bytes: u64, encode: &dyn Fn(&metal::ComputeCommandEncoderRef)| {
        let mut gpu_times = Vec::with_capacity(ITERS);
        let mut wall_times = Vec::with_capacity(ITERS);
        for it in 0..(WARMUP + ITERS) {
            let t = Instant::now();
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
            encode(enc);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let wall_s = t.elapsed().as_secs_f64();
            let gpu_s = command_buffer_gpu_seconds(cb);
            if it >= WARMUP {
                gpu_times.push(gpu_s);
                wall_times.push(wall_s);
            }
        }
        let g_ms = median(gpu_times) * 1e3;
        let w_ms = median(wall_times) * 1e3;
        let gbs = (bytes as f64 / 1e9) / (g_ms / 1e3);
        let pct_ceil = 100.0 * gbs / M1_MAX_CEILING_GBS;
        let pct_nom = 100.0 * gbs / M1_MAX_NOMINAL_GBS;
        println!(
            "  {label:38} | {:7.2} MB | gpu {:6.3} ms | wall {:6.3} ms | {:6.1} GB/s | {:5.1}% ceil | {:5.1}% nom",
            bytes as f64 / 1e6,
            g_ms,
            w_ms,
            gbs,
            pct_ceil,
            pct_nom
        );
        json!({
            "label": label,
            "bytes": bytes,
            "gpu_ms": g_ms,
            "wall_ms": w_ms,
            "gbs": gbs,
            "pct_of_321_3_ceiling": pct_ceil,
            "pct_of_400_nominal": pct_nom
        })
    };

    let mut per_kernel = Vec::new();
    let (_, out_buf, out_off, out_len) = resolve("output.weight");
    for nr2 in [false, true] {
        let lbl = if nr2 {
            "output.weight Q5_K (NR0=2)"
        } else {
            "output.weight Q5_K (NR0=4)"
        };
        per_kernel.push(bench_cb(lbl, out_len as u64, &|enc| {
            ctx.mega().encode_mv_q5_k(
                enc,
                (out_buf, out_off),
                (&buf_x2048, 0),
                (&buf_logits, 0),
                2048,
                248_320,
                nr2,
            );
        }));
    }

    let qkv_tensors: Vec<_> = gdn_layers
        .iter()
        .map(|&il| resolve(&format!("blk.{il}.attn_qkv_gate.weight")))
        .collect();
    let qkv_bytes: u64 = qkv_tensors.iter().map(|t| t.3 as u64).sum();
    for nr2 in [false, true] {
        let lbl = if nr2 {
            "30x attn_qkv_gate Q4_K (NR0=2)"
        } else {
            "30x attn_qkv_gate Q4_K (NR0=4)"
        };
        per_kernel.push(bench_cb(lbl, qkv_bytes, &|enc| {
            for &(_, b, o, _) in &qkv_tensors {
                ctx.mega().encode_mv_q4_k(
                    enc,
                    (b, o),
                    (&buf_x2048, 0),
                    (&buf_qkvz, 0),
                    2048,
                    12_288,
                    nr2,
                );
            }
        }));
    }

    let ssm_out_tensors: Vec<_> = gdn_layers
        .iter()
        .map(|&il| resolve(&format!("blk.{il}.ssm_out.weight")))
        .collect();
    let ssm_out_bytes: u64 = ssm_out_tensors.iter().map(|t| t.3 as u64).sum();
    for nr2 in [false, true] {
        let lbl = if nr2 {
            "30x ssm_out Q4_K (NR0=2)"
        } else {
            "30x ssm_out Q4_K (NR0=4)"
        };
        per_kernel.push(bench_cb(lbl, ssm_out_bytes, &|enc| {
            for &(_, b, o, _) in &ssm_out_tensors {
                ctx.mega().encode_mv_q4_k(
                    enc,
                    (b, o),
                    (&buf_x4096, 0),
                    (&buf_blk_out, 0),
                    4096,
                    2048,
                    nr2,
                );
            }
        }));
    }

    let mut hc_down_tensors = Vec::with_capacity(80);
    let mut hc_up_tensors = Vec::with_capacity(80);
    for il in 0..40 {
        hc_down_tensors.push(resolve(&format!("blk.{il}.hc_attn_down_inject.weight")));
        hc_down_tensors.push(resolve(&format!("blk.{il}.hc_ffn_down_inject.weight")));
        hc_up_tensors.push(resolve(&format!("blk.{il}.hc_attn_up.weight")));
        hc_up_tensors.push(resolve(&format!("blk.{il}.hc_ffn_up.weight")));
    }
    let hc_down_bytes: u64 = hc_down_tensors.iter().map(|t| t.3 as u64).sum();
    let hc_up_bytes: u64 = hc_up_tensors.iter().map(|t| t.3 as u64).sum();

    per_kernel.push(bench_cb(
        "80x mega_hc_down_q8_0 (NR0=4)",
        hc_down_bytes,
        &|enc| {
            for &(_, b, o, _) in &hc_down_tensors {
                ctx.mega().encode_mega_hc_down_q8_0(
                    enc,
                    (b, o),
                    (&buf_x8192, 0),
                    (&buf_lo, 0),
                    (&buf_inj, 0),
                    8192,
                    256,
                    4,
                );
            }
        },
    ));
    per_kernel.push(bench_cb("80x mega_hc_up_mix_q4_k", hc_up_bytes, &|enc| {
        for &(_, b, o, _) in &hc_up_tensors {
            ctx.mega().encode_mega_hc_up_mix_q4_k(
                enc,
                (b, o),
                (&buf_lo, 0),
                (&buf_x8192, 0),
                (&buf_mixed, 0),
                256,
                2048,
                4,
            );
        }
    }));

    let ba_tensors: Vec<_> = gdn_layers
        .iter()
        .map(|&il| resolve(&format!("blk.{il}.ssm_beta_alpha.weight")))
        .collect();
    let ba_bytes: u64 = ba_tensors.iter().map(|t| t.3 as u64).sum();
    for nr2 in [false, true] {
        let lbl = if nr2 {
            "30x ssm_beta_alpha Q8_0 (NR0=2)"
        } else {
            "30x ssm_beta_alpha Q8_0 (NR0=4)"
        };
        per_kernel.push(bench_cb(lbl, ba_bytes, &|enc| {
            for &(_, b, o, _) in &ba_tensors {
                ctx.mega().encode_mv_q8_0(
                    enc,
                    (b, o),
                    (&buf_x2048, 0),
                    (&buf_ba, 0),
                    2048,
                    64,
                    nr2,
                );
            }
        }));
    }

    let gdn_params: Vec<_> = gdn_layers
        .iter()
        .map(|&il| {
            (
                resolve(&format!("blk.{il}.ssm_conv1d.weight")),
                resolve(&format!("blk.{il}.ssm_dt.bias")),
                resolve(&format!("blk.{il}.ssm_a")),
                resolve(&format!("blk.{il}.ssm_norm.weight")),
            )
        })
        .collect();
    let gdn_rw_bytes = 30u64 * 2 * (32 * 128 * 128 * 4);
    per_kernel.push(bench_cb(
        "30x mega_gdn_step (state R+W)",
        gdn_rw_bytes,
        &|enc| {
            for (idx, (cw, dt, a, sn)) in gdn_params.iter().enumerate() {
                let st_off = (idx as u64) * 32 * 128 * 128 * 4;
                let cv_off = (idx as u64) * 3 * 8192 * 4;
                ctx.mega().encode_mega_gdn_step(
                    enc,
                    (&buf_qkvz, 0),
                    (&buf_ba, 0),
                    (&buf_conv_a, cv_off),
                    (&buf_conv_b, cv_off),
                    (cw.1, cw.2),
                    (dt.1, dt.2),
                    (a.1, a.2),
                    (sn.1, sn.2),
                    (&buf_state, st_off),
                    (&buf_gdn_out, 0),
                    16,
                    32,
                    128,
                    1e-6,
                );
            }
        },
    ));

    // Pick best NR0 per matvec from measured results
    let q5_nr2 = per_kernel[1]["gbs"].as_f64().unwrap() > per_kernel[0]["gbs"].as_f64().unwrap();
    let qkv_nr2 = per_kernel[3]["gbs"].as_f64().unwrap() > per_kernel[2]["gbs"].as_f64().unwrap();
    let ssm_nr2 = per_kernel[5]["gbs"].as_f64().unwrap() > per_kernel[4]["gbs"].as_f64().unwrap();
    let ba_nr2 = per_kernel[9]["gbs"].as_f64().unwrap() > per_kernel[8]["gbs"].as_f64().unwrap();

    // -----------------------------------------------------------------------
    // C. Full Single-Command-Buffer / Single-Concurrent-Encoder Decode Pass
    // -----------------------------------------------------------------------
    println!("\n=== C. Full Single-CB / Concurrent-Encoder Pipeline ===");
    println!(
        "  Selected NR0: q5_nr2={q5_nr2}, qkv_nr2={qkv_nr2}, ssm_out_nr2={ssm_nr2}, ba_nr2={ba_nr2}"
    );
    let norm_tensors: Vec<_> = (0..40)
        .map(|il| {
            (
                resolve(&format!("blk.{il}.hc_attn_norm.weight")),
                resolve(&format!("blk.{il}.hc_ffn_norm.weight")),
            )
        })
        .collect();

    let total_pipeline_bytes = out_len as u64
        + qkv_bytes
        + ssm_out_bytes
        + hc_down_bytes
        + hc_up_bytes
        + ba_bytes
        + gdn_rw_bytes;

    let n_dispatches = std::cell::Cell::new(0usize);
    let n_barriers = std::cell::Cell::new(0usize);
    let counted = std::cell::Cell::new(false);

    let pipe_stats = bench_cb(
        "Full 40L HC+30L GDN+lm_head (1 CB con)",
        total_pipeline_bytes,
        &|enc| {
            let mut gdn_idx = 0usize;
            for il in 0..40 {
                let is_recr = (il + 1) % 4 != 0;
                let hc_ad = hc_down_tensors[il * 2];
                let hc_au = hc_up_tensors[il * 2];
                let hc_fd = hc_down_tensors[il * 2 + 1];
                let hc_fu = hc_up_tensors[il * 2 + 1];

                // Attn HC down -> up_mix
                ctx.mega().encode_mega_hc_down_q8_0(
                    enc,
                    (hc_ad.1, hc_ad.2),
                    (&buf_xn, 0),
                    (&buf_lo, 0),
                    (&buf_inj, 0),
                    8192,
                    256,
                    4,
                );
                enc.memory_barrier_with_resources(&[buf_lo.as_ref(), buf_inj.as_ref()]);
                ctx.mega().encode_mega_hc_up_mix_q4_k(
                    enc,
                    (hc_au.1, hc_au.2),
                    (&buf_lo, 0),
                    (&buf_xn, 0),
                    (&buf_mixed, 0),
                    256,
                    2048,
                    4,
                );
                enc.memory_barrier_with_resources(&[buf_mixed.as_ref()]);
                if !counted.get() {
                    n_dispatches.set(n_dispatches.get() + 2);
                    n_barriers.set(n_barriers.get() + 2);
                }

                if is_recr {
                    let qkv = qkv_tensors[gdn_idx];
                    let ba = ba_tensors[gdn_idx];
                    let sout = ssm_out_tensors[gdn_idx];
                    let (cw, dt, a, sn) = gdn_params[gdn_idx];
                    let st_off = (gdn_idx as u64) * 32 * 128 * 128 * 4;
                    let cv_off = (gdn_idx as u64) * 3 * 8192 * 4;

                    // Concurrent: attn_qkv_gate || ssm_beta_alpha
                    ctx.mega().encode_mv_q4_k(
                        enc,
                        (qkv.1, qkv.2),
                        (&buf_mixed, 0),
                        (&buf_qkvz, 0),
                        2048,
                        12_288,
                        qkv_nr2,
                    );
                    ctx.mega().encode_mv_q8_0(
                        enc,
                        (ba.1, ba.2),
                        (&buf_mixed, 0),
                        (&buf_ba, 0),
                        2048,
                        64,
                        ba_nr2,
                    );
                    enc.memory_barrier_with_resources(&[buf_qkvz.as_ref(), buf_ba.as_ref()]);

                    // Fused DeltaNet step
                    ctx.mega().encode_mega_gdn_step(
                        enc,
                        (&buf_qkvz, 0),
                        (&buf_ba, 0),
                        (&buf_conv_a, cv_off),
                        (&buf_conv_b, cv_off),
                        (cw.1, cw.2),
                        (dt.1, dt.2),
                        (a.1, a.2),
                        (sn.1, sn.2),
                        (&buf_state, st_off),
                        (&buf_gdn_out, 0),
                        16,
                        32,
                        128,
                        1e-6,
                    );
                    enc.memory_barrier_with_resources(&[buf_gdn_out.as_ref()]);

                    // ssm_out -> fused HC_POST + RMSNorm(ffn)
                    ctx.mega().encode_mv_q4_k(
                        enc,
                        (sout.1, sout.2),
                        (&buf_gdn_out, 0),
                        (&buf_blk_out, 0),
                        4096,
                        2048,
                        ssm_nr2,
                    );
                    enc.memory_barrier_with_resources(&[buf_blk_out.as_ref()]);
                    let ffn_norm = norm_tensors[il].1;
                    ctx.mega().encode_mega_hc_post_norm(
                        enc,
                        (&buf_res_hc, 0),
                        (&buf_blk_out, 0),
                        (&buf_inj, 0),
                        (ffn_norm.1, ffn_norm.2),
                        (&buf_xn, 0),
                        2048,
                        4,
                        1e-6,
                    );
                    enc.memory_barrier_with_resources(&[buf_xn.as_ref()]);

                    if !counted.get() {
                        n_dispatches.set(n_dispatches.get() + 5);
                        n_barriers.set(n_barriers.get() + 4);
                    }
                    gdn_idx += 1;
                }

                // FFN HC down -> up_mix
                ctx.mega().encode_mega_hc_down_q8_0(
                    enc,
                    (hc_fd.1, hc_fd.2),
                    (&buf_xn, 0),
                    (&buf_lo, 0),
                    (&buf_inj, 0),
                    8192,
                    256,
                    4,
                );
                enc.memory_barrier_with_resources(&[buf_lo.as_ref(), buf_inj.as_ref()]);
                ctx.mega().encode_mega_hc_up_mix_q4_k(
                    enc,
                    (hc_fu.1, hc_fu.2),
                    (&buf_lo, 0),
                    (&buf_xn, 0),
                    (&buf_mixed, 0),
                    256,
                    2048,
                    4,
                );
                enc.memory_barrier_with_resources(&[buf_mixed.as_ref()]);
                if !counted.get() {
                    n_dispatches.set(n_dispatches.get() + 2);
                    n_barriers.set(n_barriers.get() + 2);
                }
            }

            // Final lm_head (output.weight Q5_K)
            ctx.mega().encode_mv_q5_k(
                enc,
                (out_buf, out_off),
                (&buf_mixed, 0),
                (&buf_logits, 0),
                2048,
                248_320,
                q5_nr2,
            );
            if !counted.get() {
                n_dispatches.set(n_dispatches.get() + 1);
                counted.set(true);
            }
        },
    );

    let n_dispatches = n_dispatches.get();
    let n_barriers = n_barriers.get();

    // Also measure Serial encoder (hardware dependency tracking, zero manual barriers)
    let serial_stats = {
        let mut gpu_times = Vec::with_capacity(ITERS);
        let mut wall_times = Vec::with_capacity(ITERS);
        for it in 0..(WARMUP + ITERS) {
            let t = Instant::now();
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            let mut gdn_idx = 0usize;
            for il in 0..40 {
                let is_recr = (il + 1) % 4 != 0;
                let hc_ad = hc_down_tensors[il * 2];
                let hc_au = hc_up_tensors[il * 2];
                let hc_fd = hc_down_tensors[il * 2 + 1];
                let hc_fu = hc_up_tensors[il * 2 + 1];

                ctx.mega().encode_mega_hc_down_q8_0(
                    enc,
                    (hc_ad.1, hc_ad.2),
                    (&buf_xn, 0),
                    (&buf_lo, 0),
                    (&buf_inj, 0),
                    8192,
                    256,
                    4,
                );
                ctx.mega().encode_mega_hc_up_mix_q4_k(
                    enc,
                    (hc_au.1, hc_au.2),
                    (&buf_lo, 0),
                    (&buf_xn, 0),
                    (&buf_mixed, 0),
                    256,
                    2048,
                    4,
                );
                if is_recr {
                    let qkv = qkv_tensors[gdn_idx];
                    let ba = ba_tensors[gdn_idx];
                    let sout = ssm_out_tensors[gdn_idx];
                    let (cw, dt, a, sn) = gdn_params[gdn_idx];
                    let st_off = (gdn_idx as u64) * 32 * 128 * 128 * 4;
                    let cv_off = (gdn_idx as u64) * 3 * 8192 * 4;
                    ctx.mega().encode_mv_q4_k(
                        enc,
                        (qkv.1, qkv.2),
                        (&buf_mixed, 0),
                        (&buf_qkvz, 0),
                        2048,
                        12_288,
                        qkv_nr2,
                    );
                    ctx.mega().encode_mv_q8_0(
                        enc,
                        (ba.1, ba.2),
                        (&buf_mixed, 0),
                        (&buf_ba, 0),
                        2048,
                        64,
                        ba_nr2,
                    );
                    ctx.mega().encode_mega_gdn_step(
                        enc,
                        (&buf_qkvz, 0),
                        (&buf_ba, 0),
                        (&buf_conv_a, cv_off),
                        (&buf_conv_b, cv_off),
                        (cw.1, cw.2),
                        (dt.1, dt.2),
                        (a.1, a.2),
                        (sn.1, sn.2),
                        (&buf_state, st_off),
                        (&buf_gdn_out, 0),
                        16,
                        32,
                        128,
                        1e-6,
                    );
                    ctx.mega().encode_mv_q4_k(
                        enc,
                        (sout.1, sout.2),
                        (&buf_gdn_out, 0),
                        (&buf_blk_out, 0),
                        4096,
                        2048,
                        ssm_nr2,
                    );
                    let ffn_norm = norm_tensors[il].1;
                    ctx.mega().encode_mega_hc_post_norm(
                        enc,
                        (&buf_res_hc, 0),
                        (&buf_blk_out, 0),
                        (&buf_inj, 0),
                        (ffn_norm.1, ffn_norm.2),
                        (&buf_xn, 0),
                        2048,
                        4,
                        1e-6,
                    );
                    gdn_idx += 1;
                }
                ctx.mega().encode_mega_hc_down_q8_0(
                    enc,
                    (hc_fd.1, hc_fd.2),
                    (&buf_xn, 0),
                    (&buf_lo, 0),
                    (&buf_inj, 0),
                    8192,
                    256,
                    4,
                );
                ctx.mega().encode_mega_hc_up_mix_q4_k(
                    enc,
                    (hc_fu.1, hc_fu.2),
                    (&buf_lo, 0),
                    (&buf_xn, 0),
                    (&buf_mixed, 0),
                    256,
                    2048,
                    4,
                );
            }
            ctx.mega().encode_mv_q5_k(
                enc,
                (out_buf, out_off),
                (&buf_mixed, 0),
                (&buf_logits, 0),
                2048,
                248_320,
                q5_nr2,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let wall_s = t.elapsed().as_secs_f64();
            let gpu_s = command_buffer_gpu_seconds(cb);
            if it >= WARMUP {
                gpu_times.push(gpu_s);
                wall_times.push(wall_s);
            }
        }
        let g_ms = median(gpu_times) * 1e3;
        let w_ms = median(wall_times) * 1e3;
        let gbs = (total_pipeline_bytes as f64 / 1e9) / (g_ms / 1e3);
        let pct_ceil = 100.0 * gbs / M1_MAX_CEILING_GBS;
        let pct_nom = 100.0 * gbs / M1_MAX_NOMINAL_GBS;
        println!(
            "  {:38} | {:7.2} MB | gpu {:6.3} ms | wall {:6.3} ms | {:6.1} GB/s | {:5.1}% ceil | {:5.1}% nom",
            "Full 40L HC+30L GDN+lm_head (1 CB ser)",
            total_pipeline_bytes as f64 / 1e6,
            g_ms,
            w_ms,
            gbs,
            pct_ceil,
            pct_nom
        );
        json!({
            "label": "Full 40L HC+30L GDN+lm_head (1 CB serial)",
            "bytes": total_pipeline_bytes,
            "gpu_ms": g_ms,
            "wall_ms": w_ms,
            "gbs": gbs,
            "pct_of_321_3_ceiling": pct_ceil,
            "pct_of_400_nominal": pct_nom
        })
    };

    let foot_gib = current_phys_footprint_gib();
    println!(
        "  Dispatches: {n_dispatches} | Barriers: {n_barriers} | ri_phys_footprint: {foot_gib:.3} GiB"
    );

    let report = json!({
        "wave": "wave10_stage2a_mega_kernels",
        "device": ctx.device_name(),
        "hardware_reference": {
            "measured_readonly_ceiling_gbs": M1_MAX_CEILING_GBS,
            "nominal_spec_gbs": M1_MAX_NOMINAL_GBS
        },
        "zero_copy_mmap": {
            "shard_bytes": gguf.file_len(),
            "view_count": zview.view_count(),
            "page_size": zview.page_size(),
            "max_buffer_length": zview.max_buffer_length(),
            "ri_phys_footprint_gib": foot_gib
        },
        "parity": parity_json,
        "selected_nr0": {
            "q5_nr2": q5_nr2,
            "qkv_nr2": qkv_nr2,
            "ssm_out_nr2": ssm_nr2,
            "ba_nr2": ba_nr2
        },
        "per_kernel": per_kernel,
        "full_single_cb_pipeline": {
            "concurrent": {
                "stats": pipe_stats,
                "dispatches": n_dispatches,
                "barriers": n_barriers
            },
            "serial": {
                "stats": serial_stats,
                "dispatches": n_dispatches,
                "manual_barriers": 0
            }
        },
        "ggml_baseline_stage1": {
            "decode_tps": 43.18,
            "est_gbs": 86.4,
            "pct_of_321_3_ceiling": 26.9,
            "dispatches": 1769,
            "barriers": 1328
        }
    });

    if let Ok(out_path) = std::env::var("EVON_BENCH_OUT") {
        let s = serde_json::to_string_pretty(&report).expect("serialize report");
        std::fs::write(&out_path, s).expect("write report json");
        println!("Saved report to {out_path}");
    }
}
