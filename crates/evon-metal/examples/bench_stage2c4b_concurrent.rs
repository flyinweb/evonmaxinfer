//! Stage 2C-4B Multi-Slot Heterogeneous Continuous Batching Benchmark
//! (`experiments/data/wave10_stage2c4b_concurrent.json`).
//!
//! Verifies:
//!   0. Bit-exact cross-slot isolation (`s0 == s1 == s2 == s3`, `max_abs == 0.0`) and `B=1 vs B=4`
//!      numerical parity (`max_rel < 1e-4`)
//!   1. 4/4 concurrent greedy token-ID parity vs serial `B=1, K=0` baseline on the canonical
//!      Stage 2C-3B workloads + `binary_search`
//!   2. Aggregate 4-way concurrent throughput speedup (`> 1.0x` vs serial)
//!   3. Zero decode starvation when a 512-token prompt prefills alongside 3 active decode streams
//!   4. Hard memory gates: `Active Core <= 12.0 GiB`, `Swap Delta = 0.00 MB`

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("bench_stage2c4b_concurrent requires macOS Apple Silicon");
}

#[cfg(target_os = "macos")]
fn main() {
    use std::path::PathBuf;
    use std::process::Command;
    use std::time::Instant;

    use evon_core::QsaKvMode;
    use evon_gguf::{render_qwen4_chat_prompt, ChatTemplateMessage, ChatTemplateTool};
    use evon_metal::{
        BatchTokenEntry, ContinuousBatchScheduler, GenerateOptions, Qwen4NativeEngine, SeqPhase,
    };
    use serde_json::{json, Value};

    fn swap_used_mb() -> f64 {
        let out = Command::new("sysctl")
            .args(["-n", "vm.swapusage"])
            .output()
            .ok();
        let Some(o) = out else { return 0.0 };
        let s = String::from_utf8_lossy(&o.stdout);
        if let Some(idx) = s.find("used =") {
            let rest = s[idx + 6..].trim_start();
            let num: String = rest
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            return num.parse::<f64>().unwrap_or(0.0);
        }
        0.0
    }

    fn read_measured_ceiling_gbs() -> Option<(String, f64)> {
        let p = PathBuf::from("experiments/data/m2max_bw_ceiling.json");
        let text = std::fs::read_to_string(p).ok()?;
        let v: Value = serde_json::from_str(&text).ok()?;
        let dev = v
            .get("device_name")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let ceil = v
            .get("measured_readonly_ceiling_gbs")
            .and_then(Value::as_f64)?;
        Some((dev, ceil))
    }

    fn logit_err(a: &[f32], b: &[f32]) -> (f32, f32) {
        let mut ma = 0.0f32;
        let mut mr = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y).abs();
            ma = ma.max(d);
            mr = mr.max(d / (1.0 + x.abs()));
        }
        (ma, mr)
    }

    let model_dir = PathBuf::from(
        std::env::var("EVON_MODEL_DIR").expect("set EVON_MODEL_DIR to iq1-research-v1 directory"),
    );
    let shard1_bytes = std::fs::metadata(model_dir.join("evon-00001-of-00002.gguf"))
        .map(|m| m.len())
        .unwrap_or(0);
    let shard1_gib = (shard1_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let swap_before = swap_used_mb();
    let bw_ceil = read_measured_ceiling_gbs();

    let t_load = Instant::now();
    let mut engine =
        Qwen4NativeEngine::load_concurrent(&model_dir, 82_944, QsaKvMode::HadamardQ4_0, 4)
            .expect("load Qwen4NativeEngine with 4 slots");
    let load_s = t_load.elapsed().as_secs_f64();
    let state_gib = (engine.state_bytes() as f64) / (1024.0 * 1024.0 * 1024.0);
    let mut peak_phys_gib = Qwen4NativeEngine::phys_footprint_gib();
    println!(
        "Loaded 4-slot engine in {load_s:.3}s | device={} | slot_ctx={} | shard1={shard1_gib:.3} GiB | state={state_gib:.3} GiB | phys={peak_phys_gib:.3} GiB",
        engine.ctx.device_name(),
        engine.max_ctx(),
    );
    if let Some((ref dev, ceil)) = bw_ceil {
        println!("Measured read-only BW ceiling ({dev}): {ceil:.2} GB/s");
    }

    // -----------------------------------------------------------------------
    // Test 0: Bit-Exact Cross-Slot Isolation Gate (4 identical 1-token inputs)
    // -----------------------------------------------------------------------
    println!("\n=== Test 0: Bit-Exact Cross-Slot Isolation ===");
    engine.reset();
    let e1 = [BatchTokenEntry {
        slot_id: 0,
        seq_pos: 0,
        token_id: 100,
        wants_logits: true,
    }];
    let l1 = engine
        .step_multislot(&e1, true)
        .expect("test0 b1")
        .into_iter()
        .next()
        .unwrap()
        .2
        .unwrap();

    engine.reset();
    let e4: Vec<BatchTokenEntry> = (0..4)
        .map(|sid| BatchTokenEntry {
            slot_id: sid,
            seq_pos: 0,
            token_id: 100,
            wants_logits: true,
        })
        .collect();
    let r4 = engine.step_multislot(&e4, true).expect("test0 b4");
    let l4_0 = r4[0].2.as_deref().unwrap();
    let mut cross_slot_max_abs = 0.0f32;
    for slot_out in r4.iter().skip(1) {
        let (ma, _) = logit_err(l4_0, slot_out.2.as_deref().unwrap());
        cross_slot_max_abs = cross_slot_max_abs.max(ma);
    }
    let (b1_b4_abs, b1_b4_rel) = logit_err(&l1, l4_0);
    println!(
        "  cross_slot_max_abs={cross_slot_max_abs:.3e} | b1_vs_b4 max_abs={b1_b4_abs:.3e} max_rel={b1_b4_rel:.3e}"
    );
    assert_eq!(
        cross_slot_max_abs, 0.0,
        "cross-slot isolation failed: max_abs={cross_slot_max_abs}"
    );
    assert!(
        b1_b4_rel < 1e-4,
        "b1 vs b4 parity failed: max_rel={b1_b4_rel}"
    );

    // -----------------------------------------------------------------------
    // Canonical Stage 2C-3B Workloads + binary_search
    // -----------------------------------------------------------------------
    let mk_user = |sys: &str, user: &str, effort: &str| {
        render_qwen4_chat_prompt(
            &[
                ChatTemplateMessage {
                    role: "system".into(),
                    content: sys.into(),
                    reasoning_content: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                ChatTemplateMessage {
                    role: "user".into(),
                    content: user.into(),
                    reasoning_content: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
            ],
            &[],
            effort,
            true,
            true,
        )
    };

    let p0 = mk_user(
        "You are a concise Rust coding assistant.",
        "Write a complete Rust implementation of an LRU cache backed by HashMap and doubly-linked Vec arena with get and put methods. Output code only.",
        "off",
    );
    let p1 = render_qwen4_chat_prompt(
        &[
            ChatTemplateMessage {
                role: "system".into(),
                content: "You are a coding agent. Use the provided tools when needed.".into(),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
            },
            ChatTemplateMessage {
                role: "user".into(),
                content: "Read the file Cargo.toml to inspect workspace members.".into(),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
            },
        ],
        &[ChatTemplateTool {
            json: json!({
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "Read the contents of a file from disk.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Path to the file to read"}
                        },
                        "required": ["path"]
                    }
                }
            })
            .to_string(),
        }],
        "off",
        true,
        true,
    );
    let p2 = mk_user(
        "You are a concise Rust coding assistant.",
        "Explain in 2 short sentences why Q4_0 KV cache benefits from Hadamard rotation, then give one tip.",
        "low",
    );
    let p3 = mk_user(
        "You are a concise Rust coding assistant.",
        "Write a Rust binary_search_first(slice: &[i32], target: i32) -> Option<usize> function. Output code only.",
        "off",
    );

    let names = [
        "coding_lru",
        "tool_call_read",
        "reasoning_low",
        "binary_search",
    ];
    let prompts: Vec<Vec<u32>> = [&p0, &p1, &p2, &p3]
        .iter()
        .map(|s| engine.tokenizer.encode(s, true))
        .collect();
    let max_tok = 48usize;

    // -----------------------------------------------------------------------
    // Test 1a: Serial B=1 K=0 Reference Baseline
    // -----------------------------------------------------------------------
    println!("\n=== Test 1a: Serial B=1 K=0 Reference ===");
    let opts = GenerateOptions {
        max_tokens: max_tok,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        presence_penalty: 0.0,
        mtp_draft_k: 0,
        adaptive_mtp: false,
        reasoning_budget: None,
        seed: Some(42),
        ..Default::default()
    };
    let mut ref_ids: Vec<Vec<u32>> = Vec::with_capacity(4);
    let mut serial_total_ms = 0.0f64;
    let mut serial_decode_ms = 0.0f64;
    let mut serial_total_comp = 0usize;
    let mut serial_total_dec = 0usize;

    for (i, ids) in prompts.iter().enumerate() {
        engine.reset_slot(0);
        let t0 = Instant::now();
        let out = engine
            .generate_with_callback(ids, &opts, |_, _| {})
            .expect("serial generate");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        serial_total_ms += elapsed_ms;
        serial_decode_ms += out.decode_ms;
        serial_total_comp += out.completion_tokens;
        serial_total_dec += out.completion_tokens.saturating_sub(1);
        peak_phys_gib = peak_phys_gib.max(out.phys_footprint_gib);
        println!(
            "  [serial {:16}] in={:3} out={:2} | ttft={:6.1}ms | dec={:6.1}ms ({:5.2} tok/s) | total={:6.1}ms",
            names[i], out.prompt_tokens, out.completion_tokens, out.ttft_ms, out.decode_ms, out.decode_tok_s, elapsed_ms
        );
        ref_ids.push(out.token_ids);
    }
    let serial_agg_tok_s = (serial_total_comp as f64) / (serial_total_ms / 1e3).max(1e-9);
    let serial_dec_tok_s = (serial_total_dec as f64) / (serial_decode_ms / 1e3).max(1e-9);

    // -----------------------------------------------------------------------
    // Test 1b: 4-Way Concurrent Continuous Batching (Parity & Throughput)
    // -----------------------------------------------------------------------
    println!("\n=== Test 1b: 4-Way Concurrent Continuous Batching ===");
    engine.reset();
    let mut sched = ContinuousBatchScheduler::new(4, 32, 16);
    let mut conc_ids: Vec<Vec<u32>> = vec![Vec::new(); 4];
    for (i, ids) in prompts.iter().enumerate() {
        let sid = sched
            .admit((i + 1) as u64, ids.clone(), max_tok)
            .expect("admit");
        assert_eq!(sid, i);
    }

    let t_conc = Instant::now();
    let mut decode_phase_start: Option<Instant> = None;
    let mut decode_phase_toks = 0usize;
    let mut steps = 0usize;

    while sched.active_slots() > 0 {
        let plan = sched.plan_next_step();
        let all_decode =
            (0..4).all(|s| sched.slot(s).is_none_or(|sl| sl.phase == SeqPhase::Decode));
        if all_decode && decode_phase_start.is_none() {
            decode_phase_start = Some(Instant::now());
        }
        let outs = engine
            .step_multislot(&plan.entries, false)
            .expect("multislot step");
        let mut commits = Vec::with_capacity(outs.len());
        for (slot_id, tok, _) in outs {
            let is_eos = engine.tokenizer.is_eos(tok);
            if !is_eos {
                conc_ids[slot_id].push(tok);
                if all_decode && decode_phase_start.is_some() {
                    decode_phase_toks += 1;
                }
            }
            commits.push((slot_id, tok, is_eos));
        }
        let _ = sched.commit_step(&plan, &commits);
        steps += 1;
        peak_phys_gib = peak_phys_gib.max(Qwen4NativeEngine::phys_footprint_gib());
    }

    let conc_total_ms = t_conc.elapsed().as_secs_f64() * 1e3;
    let conc_total_comp: usize = conc_ids.iter().map(Vec::len).sum();
    let conc_agg_tok_s = (conc_total_comp as f64) / (conc_total_ms / 1e3).max(1e-9);
    let conc_dec_ms = decode_phase_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
    let conc_dec_tok_s = if conc_dec_ms > 0.0 {
        (decode_phase_toks as f64) / (conc_dec_ms / 1e3)
    } else {
        0.0
    };
    let speedup_total = conc_agg_tok_s / serial_agg_tok_s.max(1e-9);
    let speedup_decode = conc_dec_tok_s / serial_dec_tok_s.max(1e-9);

    let mut parity_count = 0usize;
    let mut slot_parity = Vec::new();
    for i in 0..4 {
        let ok = conc_ids[i] == ref_ids[i];
        if ok {
            parity_count += 1;
        } else {
            let diff_pos = conc_ids[i]
                .iter()
                .zip(ref_ids[i].iter())
                .position(|(a, b)| a != b);
            println!(
                "  [MISMATCH {:16}] len_conc={} len_ref={} first_diff={diff_pos:?}",
                names[i],
                conc_ids[i].len(),
                ref_ids[i].len()
            );
        }
        slot_parity.push(json!({
            "name": names[i],
            "exact_match": ok,
            "ref_tokens": ref_ids[i].len(),
            "conc_tokens": conc_ids[i].len(),
        }));
    }
    println!(
        "  Parity: {parity_count}/4 | steps={steps} | serial={serial_agg_tok_s:.2} tok/s ({serial_total_ms:.1}ms) | conc={conc_agg_tok_s:.2} tok/s ({conc_total_ms:.1}ms) | speedup={speedup_total:.2}x | decode_agg={conc_dec_tok_s:.2} tok/s vs serial_dec={serial_dec_tok_s:.2} tok/s ({speedup_decode:.2}x)"
    );

    // -----------------------------------------------------------------------
    // Test 2: Long 512-tok Prefill Must Not Starve 3 Active Decode Streams
    // -----------------------------------------------------------------------
    println!("\n=== Test 2: 3 Active Decodes + Concurrent 512-tok Prefill ===");
    engine.reset();
    let unit = engine.tokenizer.encode(
        "fn step(x: i32, y: i32) -> i32 { x.wrapping_add(y) }\n",
        false,
    );
    let mut long_prompt = Vec::with_capacity(512);
    while long_prompt.len() < 512 {
        let need = 512 - long_prompt.len();
        long_prompt.extend_from_slice(&unit[..need.min(unit.len())]);
    }

    let mut sched2 = ContinuousBatchScheduler::new(4, 32, 16);
    let mut t2_ids: Vec<Vec<u32>> = vec![Vec::new(); 4];
    for (i, ids) in prompts.iter().take(3).enumerate() {
        sched2
            .admit((i + 1) as u64, ids.clone(), max_tok)
            .expect("admit");
    }
    while (0..3).any(|s| {
        sched2
            .slot(s)
            .is_some_and(|sl| sl.phase == SeqPhase::Prefill)
    }) {
        let plan = sched2.plan_next_step();
        let outs = engine
            .step_multislot(&plan.entries, false)
            .expect("warmup step");
        let mut commits = Vec::new();
        for (slot_id, tok, _) in outs {
            let is_eos = engine.tokenizer.is_eos(tok);
            if !is_eos {
                t2_ids[slot_id].push(tok);
            }
            commits.push((slot_id, tok, is_eos));
        }
        let _ = sched2.commit_step(&plan, &commits);
    }

    let s_long = sched2
        .admit(99, long_prompt, 8)
        .expect("admit 512-tok prompt");
    assert_eq!(s_long, 3);
    let mut overlap_steps = 0usize;
    let mut starvation_steps = 0usize;
    let mut itl_ms_during_prefill = Vec::new();

    while sched2.active_slots() > 0 {
        let long_prefilling = sched2
            .slot(3)
            .is_some_and(|sl| sl.phase == SeqPhase::Prefill);
        let active_decode_slots: Vec<usize> = (0..3)
            .filter(|&s| {
                sched2
                    .slot(s)
                    .is_some_and(|sl| sl.phase == SeqPhase::Decode)
            })
            .collect();
        let plan = sched2.plan_next_step();
        let t_step = Instant::now();
        let outs = engine
            .step_multislot(&plan.entries, false)
            .expect("mixed decode+prefill step");
        let step_ms = t_step.elapsed().as_secs_f64() * 1e3;

        if long_prefilling && !active_decode_slots.is_empty() {
            overlap_steps += 1;
            itl_ms_during_prefill.push(step_ms);
            for &ds in &active_decode_slots {
                if !outs.iter().any(|&(sid, _, _)| sid == ds) {
                    starvation_steps += 1;
                }
            }
        }

        let mut commits = Vec::new();
        for (slot_id, tok, _) in outs {
            let is_eos = engine.tokenizer.is_eos(tok);
            if !is_eos {
                t2_ids[slot_id].push(tok);
            }
            commits.push((slot_id, tok, is_eos));
        }
        let _ = sched2.commit_step(&plan, &commits);
        peak_phys_gib = peak_phys_gib.max(Qwen4NativeEngine::phys_footprint_gib());
    }

    let mut t2_parity = 0usize;
    for i in 0..3 {
        if t2_ids[i] == ref_ids[i] {
            t2_parity += 1;
        }
    }
    itl_ms_during_prefill.sort_by(|a, b| a.total_cmp(b));
    let itl_min = itl_ms_during_prefill.first().copied().unwrap_or(0.0);
    let itl_med = if itl_ms_during_prefill.is_empty() {
        0.0
    } else {
        itl_ms_during_prefill[itl_ms_during_prefill.len() / 2]
    };
    let itl_max = itl_ms_during_prefill.last().copied().unwrap_or(0.0);
    println!(
        "  overlap_steps={overlap_steps} | starvation_steps={starvation_steps} | decode_parity={t2_parity}/3 | ITL(ms) min={itl_min:.1} med={itl_med:.1} max={itl_max:.1}"
    );

    // -----------------------------------------------------------------------
    // Test 3: Paged-KV 82,944 Ctx + Zero-Copy Cross-Session Prefix Sharing + CoW Fork
    // -----------------------------------------------------------------------
    println!("\n=== Test 3: Paged-KV Prefix Page Sharing + CoW Fork ===");
    match engine.chip_profile() {
        evon_metal::ChipProfile::M2Max38c => assert_eq!(
            engine.max_ctx(),
            82_944,
            "expected full 82,944 ctx per slot in 4-way paged mode on M2Max38c, got {}",
            engine.max_ctx()
        ),
        evon_metal::ChipProfile::M1Pro14c => assert!(
            engine.max_ctx() >= 32_768,
            "expected >= 32,768 ctx per slot in 4-way paged mode on M1Pro14c, got {}",
            engine.max_ctx()
        ),
    }
    let shared_sys = "You are an expert Rust systems engineer building a low-latency Apple Silicon Metal inference engine. ".repeat(18);
    let shared_prefix_toks: Vec<u32> = engine
        .tokenizer
        .encode(&shared_sys, true)
        .into_iter()
        .take(192)
        .collect();
    assert_eq!(
        shared_prefix_toks.len(),
        192,
        "expected exactly 192 shared prefix tokens (3 pages)"
    );
    let suffixes = [
        "Write a Rust function fn fib(n: u32) -> u32.",
        "Explain RAII in one short paragraph.",
        "Write a Rust struct Point { x: f32, y: f32 } with dot().",
        "List three benefits of unified memory on Apple Silicon.",
    ];
    let t3_prompts: Vec<Vec<u32>> = suffixes
        .iter()
        .map(|s| {
            let mut v = shared_prefix_toks.clone();
            v.extend(engine.tokenizer.encode(s, false));
            v
        })
        .collect();
    let t3_max_tok = 24usize;

    let mut t3_ref_ids: Vec<Vec<u32>> = Vec::with_capacity(4);
    for ids in &t3_prompts {
        engine.reset_slot(0);
        let out = engine
            .generate_with_callback(
                ids,
                &GenerateOptions {
                    max_tokens: t3_max_tok,
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    presence_penalty: 0.0,
                    mtp_draft_k: 0,
                    adaptive_mtp: false,
                    reasoning_budget: None,
                    seed: Some(42),
                    ..Default::default()
                },
                |_, _| {},
            )
            .expect("t3 serial ref");
        t3_ref_ids.push(out.token_ids);
    }

    // Prefill the 192-token shared prefix once into slot 0 and seal/snapshot its 3 pages.
    engine.reset();
    for chunk_start in (0..shared_prefix_toks.len()).step_by(32) {
        let end = (chunk_start + 32).min(shared_prefix_toks.len());
        let entries: Vec<BatchTokenEntry> = (chunk_start..end)
            .map(|p| BatchTokenEntry {
                slot_id: 0,
                seq_pos: p as u32,
                token_id: shared_prefix_toks[p],
                wants_logits: false,
            })
            .collect();
        let _ = engine
            .step_multislot(&entries, false)
            .expect("t3 prefill prefix");
    }
    let sealed_pages = engine
        .capture_prefix_snapshot(0)
        .expect("capture prefix snapshot");
    assert_eq!(sealed_pages, 3, "expected 3 sealed prefix pages");

    // Attach all 4 slots zero-copy to the same 3 physical pages.
    let mut attached_counts = [0usize; 4];
    for (sid, t3_prompt) in t3_prompts.iter().enumerate().take(4) {
        let cached = engine
            .attach_shared_prefix(sid, t3_prompt)
            .expect("attach shared prefix");
        assert_eq!(cached, 192, "slot {sid} expected 192 cached prefix tokens");
        attached_counts[sid] = cached;
    }
    let (active_pages_shared, refcount_p0_shared, old_p0, total_pool_pages, pool_cap_tokens) = {
        let gp = engine.paged_kv_pool().expect("paged KV pool active");
        let p0 = engine.slot_page_table(0)[0];
        for sid in 1..4 {
            assert_eq!(
                engine.slot_page_table(sid)[0..3],
                engine.slot_page_table(0)[0..3],
                "slots must share identical physical pages"
            );
        }
        (
            gp.pool.active_pages(),
            gp.pool.refcount(p0),
            p0,
            gp.total_pages(),
            gp.pool.capacity_tokens(),
        )
    };
    assert_eq!(active_pages_shared, 3, "expected 3 shared physical pages");
    assert_eq!(
        refcount_p0_shared, 4,
        "expected refcount=4 on shared page 0"
    );

    // Run 4-way concurrent decode starting from cached prefix cursor 192.
    let mut sched3 = ContinuousBatchScheduler::new(4, 32, 16);
    let mut t3_conc_ids: Vec<Vec<u32>> = vec![Vec::new(); 4];
    for (sid, t3_prompt) in t3_prompts.iter().enumerate().take(4) {
        let got = sched3
            .admit_with_prefix((sid + 1) as u64, t3_prompt.clone(), 192, t3_max_tok)
            .expect("t3 admit_with_prefix");
        assert_eq!(got, sid);
    }
    while sched3.active_slots() > 0 {
        let plan = sched3.plan_next_step();
        let outs = engine
            .step_multislot(&plan.entries, false)
            .expect("t3 multislot step");
        let mut commits = Vec::with_capacity(outs.len());
        for (slot_id, tok, _) in outs {
            let is_eos = engine.tokenizer.is_eos(tok);
            if !is_eos {
                t3_conc_ids[slot_id].push(tok);
            }
            commits.push((slot_id, tok, is_eos));
        }
        let _ = sched3.commit_step(&plan, &commits);
        peak_phys_gib = peak_phys_gib.max(Qwen4NativeEngine::phys_footprint_gib());
    }
    let mut t3_parity = 0usize;
    for i in 0..4 {
        if t3_conc_ids[i] == t3_ref_ids[i] {
            t3_parity += 1;
        } else {
            let diff_pos = t3_conc_ids[i]
                .iter()
                .zip(t3_ref_ids[i].iter())
                .position(|(a, b)| a != b);
            println!(
                "  [T3 MISMATCH slot {i}] len_conc={} len_ref={} first_diff={diff_pos:?}",
                t3_conc_ids[i].len(),
                t3_ref_ids[i].len()
            );
        }
    }

    // Verify CoW fork on shared page 0 of slot 1 across all 10 QSA layers.
    let (new_p0, did_fork) = engine.cow_fork_slot_page(1, 0).expect("cow fork");
    assert!(did_fork, "expected CoW fork on refcount=4 page");
    assert_ne!(
        new_p0, old_p0,
        "CoW fork must allocate a distinct physical page"
    );
    let (cow_old_rc, cow_new_rc, cow_bit_exact) = {
        let gp = engine.paged_kv_pool().expect("paged KV pool");
        let old_rc = gp.pool.refcount(old_p0);
        let new_rc = gp.pool.refcount(new_p0);
        let page_kv_bytes = evon_kv::PAGE_TOKENS * gp.kv_elem_bytes as usize;
        let kv_layer_bytes = gp.kv_layer_bytes() as usize;
        let phys_max_ctx = gp.phys_max_ctx();
        let page_pool_bytes = (evon_kv::PAGE_TOKENS / 4) * 128 * 2;
        let pool_layer_bytes = gp.pooled_layer_bytes() as usize;
        let mut exact = true;
        for qs in 0..gp.n_qsa {
            for kh in 0..2 {
                let base = qs * kv_layer_bytes + kh * phys_max_ctx * gp.kv_elem_bytes as usize;
                for buf in [&gp.kv_k, &gp.kv_v] {
                    let p = buf.contents().cast::<u8>();
                    let sa = unsafe {
                        std::slice::from_raw_parts(
                            p.add(base + (old_p0 as usize) * page_kv_bytes),
                            page_kv_bytes,
                        )
                    };
                    let sb = unsafe {
                        std::slice::from_raw_parts(
                            p.add(base + (new_p0 as usize) * page_kv_bytes),
                            page_kv_bytes,
                        )
                    };
                    if sa != sb {
                        exact = false;
                    }
                }
            }
            let p_base = qs * pool_layer_bytes;
            let ptr = gp.idx_k_pooled.contents().cast::<u8>();
            let pa = unsafe {
                std::slice::from_raw_parts(
                    ptr.add(p_base + (old_p0 as usize) * page_pool_bytes),
                    page_pool_bytes,
                )
            };
            let pb = unsafe {
                std::slice::from_raw_parts(
                    ptr.add(p_base + (new_p0 as usize) * page_pool_bytes),
                    page_pool_bytes,
                )
            };
            if pa != pb {
                exact = false;
            }
        }
        (old_rc, new_rc, exact)
    };
    assert_eq!(cow_old_rc, 3);
    assert_eq!(cow_new_rc, 1);
    assert!(
        cow_bit_exact,
        "CoW fork page bytes differed across QSA layers"
    );
    println!(
        "  slot_ctx={} | pool_pages={total_pool_pages} ({pool_cap_tokens} tok) | active_shared={active_pages_shared} (rc={refcount_p0_shared}) | prefix_parity={t3_parity}/4 | cow_fork=({old_p0}->{new_p0}, rc={cow_old_rc}/{cow_new_rc}, bit_exact={cow_bit_exact})",
        engine.max_ctx(),
    );

    let swap_after = swap_used_mb();
    let swap_delta_mb = (swap_after - swap_before).max(0.0);
    let active_core_gib = shard1_gib + peak_phys_gib;
    println!(
        "\n=== Memory Gates ===\nshard1={shard1_gib:.3} GiB | state={state_gib:.3} GiB | peak_phys={peak_phys_gib:.3} GiB | active_core={active_core_gib:.3} GiB (limit 12.0 GiB) | swap_delta={swap_delta_mb:.2} MB"
    );

    let out_path = std::env::var("EVON_BENCH_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("experiments/data/wave10_stage2c4b_concurrent.json"));
    let stage_name = std::env::var("EVON_BENCH_STAGE").unwrap_or_else(|_| {
        out_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("wave10_stage2c4b_concurrent")
            .to_string()
    });
    let report = json!({
        "stage": stage_name,
        "device_name": engine.ctx.device_name(),
        "measured_bw_ceiling_gbs": bw_ceil.as_ref().map(|(_, c)| *c),
        "nominal_bw_gbs": match engine.chip_profile() {
            evon_metal::ChipProfile::M2Max38c => 400.0,
            evon_metal::ChipProfile::M1Pro14c => 200.0,
        },
        "kv_mode": "HadamardQ4_0",
        "max_slots": 4,
        "slot_ctx": engine.max_ctx(),
        "load_seconds": load_s,
        "memory": {
            "shard1_gib": shard1_gib,
            "state_gib_4slots": state_gib,
            "peak_phys_footprint_gib": peak_phys_gib,
            "active_core_gib": active_core_gib,
            "active_core_limit_gib": 12.0,
            "swap_before_mb": swap_before,
            "swap_after_mb": swap_after,
            "swap_delta_mb": swap_delta_mb,
        },
        "test0_cross_slot_isolation": {
            "cross_slot_max_abs": cross_slot_max_abs,
            "b1_vs_b4_max_abs": b1_b4_abs,
            "b1_vs_b4_max_rel": b1_b4_rel,
            "passed": cross_slot_max_abs == 0.0 && b1_b4_rel < 1e-4,
        },
        "test1_4way_concurrent": {
            "parity_passed": parity_count,
            "parity_total": 4,
            "slots": slot_parity,
            "steps": steps,
            "serial_total_ms": serial_total_ms,
            "serial_agg_tok_s": serial_agg_tok_s,
            "serial_decode_tok_s": serial_dec_tok_s,
            "concurrent_total_ms": conc_total_ms,
            "concurrent_agg_tok_s": conc_agg_tok_s,
            "concurrent_decode_agg_tok_s": conc_dec_tok_s,
            "speedup_total_vs_serial": speedup_total,
            "speedup_decode_vs_serial": speedup_decode,
        },
        "test2_no_decode_starvation": {
            "prefill_tokens": 512,
            "overlap_steps": overlap_steps,
            "starvation_steps": starvation_steps,
            "decode_parity_passed": t2_parity,
            "decode_parity_total": 3,
            "decode_itl_min_ms": itl_min,
            "decode_itl_median_ms": itl_med,
            "decode_itl_max_ms": itl_max,
        },
        "test3_paged_kv_prefix_sharing_cow": {
            "slot_ctx": engine.max_ctx(),
            "total_pool_pages": total_pool_pages,
            "pool_capacity_tokens": pool_cap_tokens,
            "shared_prefix_tokens": 192,
            "sealed_pages": sealed_pages,
            "attached_counts": attached_counts,
            "active_pages_while_shared": active_pages_shared,
            "shared_page0_refcount": refcount_p0_shared,
            "parity_passed": t3_parity,
            "parity_total": 4,
            "cow_old_page_id": old_p0,
            "cow_new_page_id": new_p0,
            "cow_did_fork": did_fork,
            "cow_old_refcount": cow_old_rc,
            "cow_new_refcount": cow_new_rc,
            "cow_bit_exact_all_10_qsa": cow_bit_exact,
        }
    });

    std::fs::create_dir_all(out_path.parent().unwrap()).expect("mkdir experiments/data");
    std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap()).expect("write json");
    println!("Wrote {}", out_path.display());

    assert_eq!(parity_count, 4, "4/4 concurrent greedy parity failed");
    assert!(
        speedup_total > 1.0,
        "expected concurrent speedup > 1.0x, got {speedup_total:.2}x"
    );
    assert!(
        overlap_steps > 0,
        "expected mixed prefill+decode overlap steps"
    );
    assert_eq!(starvation_steps, 0, "decode starvation detected");
    assert_eq!(t2_parity, 3, "3/3 mixed decode parity failed");
    assert_eq!(t3_parity, 4, "4/4 prefix-shared paged-KV parity failed");
    assert!(
        active_core_gib <= 12.0,
        "active_core_gib {active_core_gib:.3} exceeded 12.0 GiB"
    );
    assert_eq!(swap_delta_mb, 0.0, "swap delta must be 0.00 MB");
}
