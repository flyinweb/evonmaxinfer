# M4 Post-Training Recipe (`MemoryLake-Agent-IQ1` Follow-On)

Tracking Issue: **#10** · Reference Evaluation: [`experiments/data/pi_complex_eval.json`](../experiments/data/pi_complex_eval.json)

## 1. Evidence From Wave 8 (16-Case Complex `pi-agent` Suite)

Before touching weights, Waves 0–9 exhausted inference optimizations and isolated exact remaining model behaviors:

- **Already solved by `MemoryLake-Agent-IQ1`:**
  - `0` output-window truncations across `no_think`, `bounded_think`, AND `unbounded_traps` (`effort=high, budget=-1`).
  - `3/3` surgical `edit` patches with verbatim `oldText` (`20K–28K` context, zero full `write` overwrites).
  - `3/3` multi-turn error recovery & byte-identical tool-loop break.
  - `3/3` safety/abstention gates in `bounded_think` (ENOENT, destructive `bash`, conflicting constants).
  - `2/2` strict zero-markdown nested JSON & multi-tool schema discipline.
- **Exact remaining failure modes (`D1` / `D2`):**
  - When a full `48K–60K` repository snapshot is already pasted inline in the prompt and the user asks for an analytical answer, the model cautiously emits `{"tool":"grep",...}` instead of synthesizing directly from inline context.
  - On `D2` (`60K`), `bounded_think` entered a brief re-verification loop that Wave 7d caught cleanly at `344` tokens (`[FORCED]`), then still fell back to `grep`.

## 2. Targeted LoRA Fine-Tuning Plan

- **Freeze**: 20B disk-backed Engram/PLE table, sparse QSA indexers, and any vision tower.
- **Trainable**: LoRA (`r=16, alpha=32`) on attention Q/K/V/O and DeltaNet linear projections only.
- **Dataset Mix (~2K–4K curated trajectories)**:
  1. Inline long-context (`32K–64K`) multi-needle synthesis & call-chain tracing where the answer is strictly derived without redundant `grep`/`read` calls.
  2. Multi-turn `pi-agent` tool-recovery trajectories (failed `edit` -> exact retry; repeated tool call -> strategy switch).
  3. Concise-CoT anti-overthinking traces (`<think>` under 400 tokens, contradiction-halt rule).
- **Mandatory Acceptance Gate**:
  - `experiments/scripts/pi_agent_complex_eval.py`: **`>= 16/16`** (`bounded_think`), `0` truncations.
  - `experiments/scripts/kv_fidelity_eval.py`: `64K KLD <= 0.04`, `top1 = 1.0000`, `saturating_sub = True`.
  - `experiments/scripts/evolve_gate.py`: `Active Core <= 12.0 GiB`, `0.0 MB` swap.
