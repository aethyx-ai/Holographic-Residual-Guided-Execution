# Claim–evidence matrix

Status vocabulary: **unsupported** (no executable evidence), **analytically established** (follows from stated math), **synthetically tested** (test on constructed data), **real-weight tested**, **full-model tested**, **physical target measured**. No claim is promoted beyond its evidence.

| Claim / hypothesis | Mathematical basis / required inputs | Evidence in this checkout | Status / limitation |
|---|---|---|---|
| A normalized FWHT is orthogonal and its own inverse for power-of-two length | Sylvester Hadamard butterfly squares to `n I`; scale `1/sqrt(n)` | `IMPLEMENTATION/reference/hrge_reference.py::fwht`; identity and norm tests in `TESTS/unit/test_hrge_reference.py` | **Analytically established; synthetically tested.** Matrix tail padding is tested separately; native cross-backend agreement is untested. |
| SplitMix64 seeded signs are deterministic | Explicit unsigned 64-bit recurrence and low-bit mapping | `splitmix64_signs`; repeat/seed tests in unit suite | **Analytically specified; synthetically tested** in Python only. Cross-language known-answer vectors not yet tested. |
| Two sign planes encode four values `alpha*(s1 + gamma*s2)` | Four sign combinations produce `±alpha(1-gamma)`, `±alpha(1+gamma)` for `alpha>0, 0<gamma<1` | encode/decode and dot identity tests | **Analytically established; synthetically tested**. Does not establish an optimal quantizer or weight quality. |
| Physical sign data is one bit per sign in the prototype | LSB-first binary packing, partial-byte padding | `pack_bits` / `pack_signs`; byte layout and random round-trip tests | **Synthetically tested** for raw planes. This is not a complete model format and counts no headers, scales, alignment, other tensors, or activations. |
| Packed sign dot avoids expanding a complete sign vector | Scalar bit lookup while consuming values | `packed_sign_dot`; randomized dot test | **Synthetically tested**; Python scalar speed is unmeasured and likely not an inference optimization. |
| 2.24 bits/parameter total storage | Requires exact tensor inventory, anchor factors, residual planes, metadata, padding, and parameter weighting | Exact size accounting for the tiny MLP only | **Unsupported** for the proposed 10B+ model. |
| 1.54 bits/parameter/token active traffic | Requires defined routing, actual bytes read and transferred per decode, cache behavior and all model tensors | None | **Unsupported.** Storage and token traffic are distinct; no instrumentation. |
| 0.32-bit Anchor Core | Requires rank, factor precision/scales, dimensions, quantization, layer distribution and metadata | Unweighted float32 anchor tested only on toy matrices and locally trained MLP | **Unsupported** for the proposed model and factor precision. |
| 45% quiescent tile share | Requires calibrated tile score and measured selection/error over real prompts/layers | None | **Unsupported.** No policy implemented. |
| 7.1x KV reduction | Must account for both K and V, RoPE order, GQA/MQA, scales, metadata, output error | No KV implementation or model | **Unsupported.** |
| Gaussian Lloyd-Max levels and one-bit fallback constants in handoff | Independent Gaussian integrals/optimization and numerical convergence check | `MATHEMATICS/verification/gaussian_lloyd_max.py`; Simpson quadrature and fixed-point tests in `TESTS/unit/test_hrge_reference.py`; results in `MATHEMATICS/MATHEMATICAL_AUDIT.md` | **Independently numerically reproduced under a standard-normal assumption.** Does not establish real residual distribution or model quality. |
| 10B+ feasibility, laptop/mobile throughput, power and thermal claims | Reproducible end-to-end run and device telemetry | Tiny MLP smoke test on a Xeon sandbox, no production model or physical target | **Unsupported / not measured.** |
| Self-speculative speedup or thermal cap | Working algorithm/controller plus measured verify acceptance, telemetry and sustained run | None | **Unsupported.** |

## Local tiny-model evidence

| Claim / hypothesis | Evidence | Status / limitation |
|---|---|---|
| Packed anchor + residual matvec matches its explicitly reconstructed matrix | `TESTS/unit/test_packed_linear.py`: direct inverse via a Sylvester matrix, rank/rotation ablations, partial blocks | **Synthetically tested** at `1e-12` absolute tolerance for the seeded test. This is equivalence to the approximation, not to the original weights. |
| A complete small model can generate locally from packed bytes | [`tiny-lm-smoke-001`](EXPERIMENTS/TINY_LM_SMOKE.md): 80 chars from a standalone 3,746-byte checkpoint, vs 11,696 bytes dense | **Tested on a complete locally trained 2,906-parameter MLP.** No transformer, public pretrained model, or physical target evidence. |
| The rank-2 rotated candidate preserves quality vs. dense or standard INT4 on this proxy | [Raw held-out comparison](EXPERIMENTS/results/tiny_lm_smoke_001.json): candidate +0.25215 nats/char vs dense, conventional INT4 +0.00085 | **Not supported on this proxy.** INT4 is smaller and more accurate than the rank-2 rotated candidate. No general conclusion about activation-aware anchors or pretrained transformers. |

## Evidence files

- Unit checks: `TESTS/unit/test_hrge_reference.py`
- Reference implementation: `IMPLEMENTATION/reference/hrge_reference.py`
- Baseline inventory and environment: `REPOSITORY_AUDIT.md`
- Current execution record: `RESEARCH_LOG.md`
