# PROJECT ZERO LIMIT master plan

## Mission gate

The mission is not yet achieved. Level A and Level B are both **not demonstrated**. The current repository baseline had documentation only. The sandbox is not the target laptop/phone.

## Phases and current status

| Phase | State | Exit evidence still required |
|---|---|---|
| 0. Inventory/source preservation | **Completed for this checkout** | `REPOSITORY_AUDIT.md`; audit must be refreshed as files are added. |
| 1. Mathematical audit | **In progress (first primitives and Gaussian quantizer check)** | Gaussian constants independently reproduced under a standard-normal assumption; unweighted anchor orientation and always-on matvec tested; still need activation-weighted anchor, routing and KV math. |
| 2. Correctness reference | **In progress** | Always-on anchor + residual layer, explicit reconstruction tests and tiny-model loader complete; still missing calibration, routing and attention. |
| 3. Real weights/activations | **Local smoke test only** | Trained MLP measured end-to-end. Still need licensed pretrained transformer weights, activations and quality metrics. |
| 4. Packed storage/native kernels | **Prototype storage only** | Framing and exact serialized bytes measured on the MLP. Model interchange, native scalar implementation, cross-language tests and kernel measurements remain open. |
| 5. Full transformer integration | **Not started** | Architecture-complete pretrained proxy runtime, logits/output comparison. |
| 6. Full 10B+ local inference | **Not started** | Complete parameter inventory and offline generation on named consumer hardware. |
| 7. Optimization/usability | **Blocked by Phase 6** | Freeze thresholds before full-model run; fair baselines and sustained telemetry. |
| 8. Mobile port | **Blocked by laptop gate** | Named physical phone and full local inference validation. |

## Decisions

- The worktree contains no inherited implementation despite the handoff describing one. Start an independently testable oracle rather than fabricate an audit of absent code.
- Prefer dependency-free, scalar reference code until equations and representation are fixed. Do not optimize this Python implementation or infer performance from it.
- Do not use server host capacity as a proxy for target hardware.
- Keep hypotheses falsifiable and retain negative findings. No novelty claim is established.

## Current gate

**16 tests passed** using `python3 -m unittest discover -s TESTS -v`. The separate [local MLP experiment](EXPERIMENTS/TINY_LM_SMOKE.md) passed packed-checkpoint generation and failed the candidate's quality smoke tolerance. Neither milestone validates a pretrained transformer or production runtime.
