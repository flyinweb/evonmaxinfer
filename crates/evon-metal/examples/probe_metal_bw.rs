//! Read-only contiguous `float4` Metal DRAM bandwidth ceiling probe.
//!
//! Usage:
//!   cargo run --release -p evon-metal --example probe_metal_bw

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("probe_metal_bw requires macOS Apple Silicon (Metal).");
}

#[cfg(target_os = "macos")]
fn main() {
    use std::path::PathBuf;

    use evon_metal::command_buffer_gpu_seconds;
    use metal::{CompileOptions, Device, MTLResourceOptions, MTLSize};
    use serde_json::json;

    const SHADER_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void kernel_evon_bw_probe_f4(
        constant uint &n_vec4      [[buffer(0)]],
        device const float4 *src   [[buffer(1)]],
        device float *sink         [[buffer(2)]],
        uint tid                   [[thread_position_in_grid]],
        uint n_threads             [[threads_per_grid]]) {
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    const uint stride = n_threads;
    const uint stride2 = n_threads * 2u;
    uint i = tid;
    for (; i + stride < n_vec4; i += stride2) {
        acc0 += src[i];
        acc1 += src[i + stride];
    }
    if (i < n_vec4) {
        acc0 += src[i];
    }
    const float4 sum = acc0 + acc1;
    // Conditional dead-code prevention write (never taken for zero-initialized buffers).
    if (tid == 0u && sum.x == 1.2345e30f) {
        sink[0] = sum.x + sum.y + sum.z + sum.w;
    }
}
"#;

    const WARMUP: usize = 5;
    const ITERS: usize = 25;

    fn run_probe(
        device: &metal::DeviceRef,
        queue: &metal::CommandQueueRef,
        pso: &metal::ComputePipelineStateRef,
        bytes: usize,
        nominal_gbs: f64,
    ) -> (f64, f64, f64) {
        assert_eq!(bytes % 16, 0);
        let n_vec4 = (bytes / 16) as u32;
        let opts = MTLResourceOptions::StorageModeShared;
        let buf_src = device.new_buffer(bytes as u64, opts);
        // SAFETY: freshly allocated shared buffer of length `bytes`.
        unsafe {
            std::ptr::write_bytes(buf_src.contents().cast::<u8>(), 0, bytes);
        }
        // Touch pages cleanly with non-zero finite pattern to avoid OS zero-page dedup artifacts.
        let slice =
            unsafe { std::slice::from_raw_parts_mut(buf_src.contents().cast::<u32>(), bytes / 4) };
        for (idx, word) in slice.iter_mut().step_by(1024).enumerate() {
            *word = 0x3b80_0000u32.wrapping_add((idx as u32) & 0xFF);
        }

        let buf_sink = device.new_buffer(16, opts);
        unsafe {
            std::ptr::write_bytes(buf_sink.contents().cast::<u8>(), 0, 16);
        }

        let tpg = 256u64;
        // Saturate GPU memory controllers without excess dispatch overhead.
        let n_tg = 2048u64;
        let mut samples_s = Vec::with_capacity(ITERS);

        for it in 0..(WARMUP + ITERS) {
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                std::mem::size_of::<u32>() as u64,
                (&n_vec4 as *const u32).cast(),
            );
            enc.set_buffer(1, Some(&buf_src), 0);
            enc.set_buffer(2, Some(&buf_sink), 0);
            enc.dispatch_thread_groups(MTLSize::new(n_tg, 1, 1), MTLSize::new(tpg, 1, 1));
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            if it >= WARMUP {
                samples_s.push(command_buffer_gpu_seconds(cb));
            }
        }

        samples_s.sort_by(|a, b| a.total_cmp(b));
        let med_s = samples_s[samples_s.len() / 2];
        let gbs = (bytes as f64) / med_s / 1e9;
        let pct_nom = 100.0 * gbs / nominal_gbs;
        (med_s * 1e3, gbs, pct_nom)
    }

    let device = Device::system_default().expect("no Metal device");
    let device_name = device.name().to_string();
    let nominal_gbs: f64 = if device_name.contains("M1 Pro") || device_name.contains("M2 Pro") {
        200.0
    } else {
        400.0
    };
    let max_buf_len = device.max_buffer_length();
    let rec_ws_bytes = device.recommended_max_working_set_size();
    let queue = device.new_command_queue();
    let opts = CompileOptions::new();
    let lib = device
        .new_library_with_source(SHADER_SRC, &opts)
        .expect("compile probe shader");
    let func = lib
        .get_function("kernel_evon_bw_probe_f4", None)
        .expect("get probe function");
    let pso = device
        .new_compute_pipeline_state_with_function(&func)
        .expect("build probe pipeline");

    let (ms_256, gbs_256, pct_256) =
        run_probe(&device, &queue, &pso, 256 * 1024 * 1024, nominal_gbs);
    let (ms_512, gbs_512, pct_512) =
        run_probe(&device, &queue, &pso, 512 * 1024 * 1024, nominal_gbs);
    let ceil_gbs = gbs_256.max(gbs_512);

    println!("Device: {device_name}");
    println!("  max_buffer_length: {max_buf_len} B ({:.3} GiB) | recommended_working_set: {rec_ws_bytes} B ({:.3} GiB)",
        max_buf_len as f64 / (1024.0 * 1024.0 * 1024.0),
        rec_ws_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("  256 MiB float4 read: {ms_256:.3} ms | {gbs_256:.2} GB/s ({pct_256:.2}% of {nominal_gbs:.1} GB/s nominal)");
    println!("  512 MiB float4 read: {ms_512:.3} ms | {gbs_512:.2} GB/s ({pct_512:.2}% of {nominal_gbs:.1} GB/s nominal)");
    println!(
        "  Measured read-only ceiling: {ceil_gbs:.2} GB/s ({:.2}% of {nominal_gbs:.1} GB/s nominal)",
        100.0 * ceil_gbs / nominal_gbs
    );

    let report = json!({
        "device_name": device_name,
        "nominal_gbs": nominal_gbs,
        "max_buffer_length_bytes": max_buf_len,
        "recommended_max_working_set_bytes": rec_ws_bytes,
        "warmup": WARMUP,
        "iters": ITERS,
        "probe_256mib_ms": ms_256,
        "probe_256mib_gbs": gbs_256,
        "probe_256mib_pct_nominal": pct_256,
        "probe_512mib_ms": ms_512,
        "probe_512mib_gbs": gbs_512,
        "probe_512mib_pct_nominal": pct_512,
        "measured_readonly_ceiling_gbs": ceil_gbs,
        "measured_readonly_ceiling_pct_nominal": 100.0 * ceil_gbs / nominal_gbs,
        "methodology": "contiguous 128-bit float4 read-only StorageModeShared buffer, non-zero page touch, zero barriers, conditional sink write, median of 25 timed command buffers after 5 warmup",
    });

    let out_path = std::env::var("EVON_BW_PROBE_OUT")
        .or_else(|_| std::env::var("EVON_BW_OUT"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("experiments/data/m2max_bw_ceiling.json"));
    std::fs::create_dir_all(out_path.parent().unwrap()).expect("mkdir experiments/data");
    std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap()).expect("write json");
    println!("Wrote {}", out_path.display());
}
