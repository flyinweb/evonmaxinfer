# Project Board & Collaboration Setup

`evonmaxinfer` uses GitHub **Milestones (M0–M4)**, **Labels**, **Issues**, **PRs**, and **GitHub Actions CI/CD** to track production engineering and scientific experiments.

## Milestones

| Milestone | Scope | Exit Gate |
| :--- | :--- | :--- |
| **M0: Reference Baseline** | Waves 0–9 C++/Metal exhaustion, 64K KLD, 16-case `pi-agent` eval, 80K qualification | All gates green, data archived in `experiments/` |
| **M1: Native Metal Kernels** | `HyperHadamard-256`, `EVHC`, `EVBA`, `QSA SelectionVector`, `IQ1_S`/`IQ1_M`/`IQ2_XXS` MoE matvec | GPU vs CPU `max_abs_err < 1e-5` on Apple Silicon |
| **M2: Full Native Graph & Snapshots** | 40L Qwen4-35B-A3B graph, lazy 64 MiB PLE, `EVONSNAP` session pool | `< 200 ms` 64K restore, `Active Core <= 12.0 GiB` |
| **M3: MTP & Production Server** | `blk.40` MTP (`n6_p5`), SSE streaming, anti-overthinking + tool circuit breaker | `>= 60 t/s` decode, `0.0 MB` swap |
| **M4: Post-Training Loop** | Frozen Engram/indexer LoRA targeting Wave 8 failure diagnostics | Beat M0 16-case `pi-agent` score w/ zero KLD drop |

## GitHub Projects v2 Board

If the local `gh` CLI token does not yet include the `project` scope, run once:

```sh
gh auth refresh -h github.com -s project,read:project
gh project create --owner flyinweb --title "EvonMaxInfer v0.1.0"
```

Then add Issues `#1`–`#10` and configure columns: `Backlog` -> `Ready` -> `In Progress` -> `In Review (CI Gate)` -> `Verified & Done`.
