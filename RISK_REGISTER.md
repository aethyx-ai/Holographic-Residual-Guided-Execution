# Risk register

| Risk | Severity | Current evidence / mitigation |
|---|---|---|
| No implementation or experimental artifacts were present at baseline despite handoff references to a prototype | High | Confirmed by full tree inventory; report missing artifacts explicitly and build validated primitives from scratch. |
| 10B+ model feasibility and acceptable quality remain entirely unknown | Critical | No model/runtime/weights. Must proceed through real-layer and complete architecture gates; no success claim. |
| Current host differs from consumer target and lacks visible GPU tooling | High | Current Xeon sandbox (earlier audit: EPYC), no visible GPU; do not use as target evidence. |
| Compressed representation may not capture full tensor inventory, metadata, KV and activation overhead | High | Exact checkpoint accounting for the tiny MLP only; still need full transformer and runtime accounting. |
| Anchor factorization and residual reconstruction may use incorrect orientation/scaling | High | Unweighted anchor + residual passed explicit matrix reconstruction tests; activation-weighted formulation untested. |
| Gaussian assumptions may not describe transformed residuals in actual model layers | High | Gaussian constants reproduced numerically; Gaussian-derived levels lost to INT4 at rank 2 on the tiny MLP. No pretrained residual measurements. |
| Python packed bit iteration may be much slower than conventional matrix kernels | Medium/high | Tests establish correctness only. Do not infer performance; native scalar then SIMD profiling required. |
| Cross-platform deterministic signs may diverge via integer width/overflow semantics | Medium | SplitMix64 Python recurrence implemented; cross-language known-answer vectors and C++ tests still required. |
| Model/dataset license or access restriction may block proxy/full model use | High | No download or license accepted; select and record exact legal terms before artifacts. |
| Synthetic unit tests can create false confidence about model quality | High | Claims matrix explicitly labels tests synthetic and states limits. |
| KV implementation could omit values, RoPE, or grouped-query layout | High | No cache implementation; require complete attention output test before advancing. |
