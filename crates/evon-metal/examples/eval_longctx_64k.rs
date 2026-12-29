//! Stage 2C-3F: Real 64K long-context needle-in-a-haystack evaluation (`max_ctx = 82,944`,
//! `HadamardQ4_0`, `active_core <= 12.0 GiB`, `swap_delta == 0.0 MB`).
//!
//! Usage:
//!   EVON_MODEL_DIR=/path/to/iq1-research-v1 \
//!     cargo run --release --offline -p evon-metal --example eval_longctx_64k

#[cfg(target_os = "macos")]
fn main() {
    use std::path::PathBuf;
    use std::process::Command;
    use std::time::Instant;

    use evon_core::QsaKvMode;
    use evon_gguf::{render_qwen4_chat_prompt, ChatTemplateMessage};
    use evon_metal::{GenerateOptions, Qwen4NativeEngine};
    use serde_json::json;

    fn swap_used_mb() -> f64 {
        let out = Command::new("sysctl")
            .args(["-n", "vm.swapusage"])
            .output()
            .ok();
        let Some(o) = out else { return 0.0 };
        let s = String::from_utf8_lossy(&o.stdout);
        if let Some(idx) = s.find("used =") {
            let rest = &s[idx + 6..].trim_start();
            let num: String = rest
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            return num.parse::<f64>().unwrap_or(0.0);
        }
        0.0
    }

    let model_dir = std::env::var("EVON_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            eprintln!("Set EVON_MODEL_DIR to Qwen4-35B-A3B GGUF directory");
            std::process::exit(2);
        });
    let max_ctx: usize = 82_944;
    let shard1_gib = std::fs::metadata(model_dir.join("evon-00001-of-00002.gguf"))
        .map(|m| m.len() as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(0.0);
    let swap_before = swap_used_mb();

    let t_load = Instant::now();
    let mut engine = Qwen4NativeEngine::load(&model_dir, max_ctx, QsaKvMode::HadamardQ4_0)
        .expect("load Qwen4NativeEngine @ max_ctx=82,944");
    let load_s = t_load.elapsed().as_secs_f64();

    // Build a deterministic ~65,536-token Rust haystack with a unique needle near ~32K depth.
    // Tokenize one representative line first so we hit ~65.5K tokens reliably without overshooting.
    let sample_line =
        "pub fn module_helper_0001(x: u64) -> u64 { x.wrapping_mul(38).wrapping_add(1) }\n";
    let line_toks = engine.tokenizer.encode(sample_line, false).len().max(1);
    let target_tokens: usize = 65_536;
    let n_lines = (target_tokens / line_toks).max(100);
    let needle_line = n_lines / 2;

    let mut haystack = String::with_capacity(n_lines * sample_line.len() + 128);
    for i in 0..n_lines {
        haystack.push_str(&format!(
            "pub fn module_helper_{i:04}(x: u64) -> u64 {{ x.wrapping_mul({}).wrapping_add({i}) }}\n",
            (i % 97) * 31 + 7
        ));
        if i == needle_line {
            haystack.push_str("pub const EVON_VAULT_CHECKSUM: u32 = 91847;\n");
        }
    }

    let prompt = render_qwen4_chat_prompt(
        &[ChatTemplateMessage {
            role: "user".into(),
            content: format!(
                "Here is a large Rust codebase dump:\n```rust\n{haystack}```\nWhat is the exact numeric value of `EVON_VAULT_CHECKSUM`? Answer with just the number."
            ),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }],
        &[],
        "off",
        true,
        true,
    );

    let mut ids = engine.tokenizer.encode(&prompt, true);
    if ids.len() < 64_000 {
        // Pad cleanly with extra helper lines if tokenization compressed tighter than estimated.
        let deficit = 64_500 - ids.len();
        let extra = (deficit / line_toks) + 16;
        let mut prefix = String::new();
        for i in 0..extra {
            prefix.push_str(&format!(
                "pub fn extra_pad_{i:04}(v: u32) -> u32 {{ v.wrapping_add({i}) }}\n"
            ));
        }
        let full = render_qwen4_chat_prompt(
            &[ChatTemplateMessage {
                role: "user".into(),
                content: format!(
                    "Here is a large Rust codebase dump:\n```rust\n{prefix}{haystack}```\nWhat is the exact numeric value of `EVON_VAULT_CHECKSUM`? Answer with just the number."
                ),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            }],
            &[],
            "off",
            true,
            true,
        );
        ids = engine.tokenizer.encode(&full, true);
    }
    let prompt_tokens = ids.len();
    assert!(
        prompt_tokens >= 64_000 && prompt_tokens < max_ctx - 64,
        "unexpected 64K needle prompt_tokens={prompt_tokens}"
    );
    println!("64K Needle prompt tokenized: {prompt_tokens} tokens (load={load_s:.3}s)");

    let opts = GenerateOptions {
        max_tokens: 48,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        presence_penalty: 0.0,
        mtp_draft_k: 5,
        adaptive_mtp: true,
        reasoning_budget: None,
        seed: Some(42),
        ..Default::default()
    };
    let out = engine
        .generate_with_callback(&ids, &opts, |_, _| {})
        .expect("run 64K needle generation");

    let swap_after = swap_used_mb();
    let swap_delta_mb = (swap_after - swap_before).max(0.0);
    let active_core_gib = shard1_gib + out.phys_footprint_gib;
    let needle_found = out.text.contains("91847");
    let mem_ok = active_core_gib <= 12.0;
    let swap_ok = swap_delta_mb == 0.0;
    let passed = needle_found && mem_ok && swap_ok;

    println!(
        "[{}] 64K needle | prompt={} out={} | prefill={:.1} tok/s | ttft={:.1} ms | decode={:.2} tok/s | mtp={}/{} | active_core={:.3} GiB | swap_delta={:.2} MB | text={:?}",
        if passed { "PASS" } else { "FAIL" },
        out.prompt_tokens,
        out.completion_tokens,
        out.prefill_tok_s,
        out.ttft_ms,
        out.decode_tok_s,
        out.mtp_accepted,
        out.mtp_drafted,
        active_core_gib,
        swap_delta_mb,
        out.text,
    );

    let report = json!({
        "stage": std::env::var("EVON_EVAL_STAGE").unwrap_or_else(|_| "wave10_stage2c3f_64k_needle".into()),
        "passed": passed,
        "kv_mode": "HadamardQ4_0",
        "max_ctx": max_ctx,
        "needle_expected": "91847",
        "needle_found": needle_found,
        "needle_depth_fraction": 0.5,
        "output_text": out.text,
        "prompt_tokens": out.prompt_tokens,
        "completion_tokens": out.completion_tokens,
        "ttft_ms": out.ttft_ms,
        "prefill_tok_s": out.prefill_tok_s,
        "decode_tok_s": out.decode_tok_s,
        "mtp_drafted": out.mtp_drafted,
        "mtp_accepted": out.mtp_accepted,
        "load_s": load_s,
        "memory": {
            "shard1_gib": shard1_gib,
            "phys_footprint_gib": out.phys_footprint_gib,
            "active_core_gib": active_core_gib,
            "active_core_limit_gib": 12.0,
            "swap_delta_mb": swap_delta_mb,
        },
    });
    let out_path = std::env::var("EVON_EVAL_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("experiments/data/wave10_stage2c3f_64k_needle.json"));
    std::fs::create_dir_all(out_path.parent().unwrap()).expect("mkdir");
    std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap()).expect("write");
    println!("Wrote {}", out_path.display());

    assert!(needle_found, "64K needle 91847 not found in {:?}", out.text);
    assert!(mem_ok, "active_core_gib={active_core_gib:.3} > 12.0");
    assert!(swap_ok, "swap_delta_mb={swap_delta_mb:.2} != 0.0");
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("eval_longctx_64k requires macOS Apple Silicon");
}
