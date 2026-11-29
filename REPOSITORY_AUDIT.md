# Repository audit — baseline and first implementation

**Audit date:** 2026-11-30 (sandbox clock)  
**Baseline commit:** `e950d607bba73de1dc904831fcb573fcbcbe1e1a`  
**Branch:** `coarena-work`  
**Initial worktree:** clean. No project source/tests/build scripts were present.

## Inventory

The baseline repository contained exactly two tracked files:

| File | Size | Role / status |
|---|---:|---|
| `README.md` | 3,834 B | Mission summary and workflow; explicitly says there is no runtime or demonstrated 10B+ run. |
| `PROJECT_ZERO_LIMIT_HRGE_AGENT_HANDOFF.md` | 48,684 B | Research/engineering directive, proposed HRGE components, risks, and staged validation requirements. This is not a supplied implementation or experimental report. |

There were no Python/C++ sources, model files, tests, dependency manifests, CI, benchmark outputs, conversion tools, or existing evidence artifacts to execute or preserve. History comprises the README/handoff commit and an initial commit. The baseline environment has Python 3.12.3 and g++; NumPy/SciPy, `nvidia-smi`, and `nvcc` are absent. The visible host reports x86_64 AMD EPYC 9254, 377 GiB RAM, Linux 6.8.0-94-generic. This appears to be a cloud/server sandbox and is **not** evidence from the named consumer laptop or any phone. No physical device or GPU was verified.

## Baseline reproduction

- `python3 -m unittest discover -s TESTS -v` initially found no tests (exit 5), because the baseline had no test tree. This was a discovery-command limitation, not a failing existing project test suite.
- There was no existing build/test command or source build to reproduce.
- After adding the first reference primitive, `python3 -m unittest discover -s TESTS -v` passes 9 tests (synthetic mathematical/unit tests only); `python3 -m compileall -q IMPLEMENTATION TESTS MATHEMATICS` succeeds. The root discovery command initially found no tests before test files/package markers were added.

## Initial engineering implementation

Added `IMPLEMENTATION/reference/hrge_reference.py`, an intentionally scalar, dependency-free oracle for a subset of Phase 2: normalized FWHT, deterministic SplitMix64 signs, bit packing, packed-sign dot product, and two-plane four-level encoding/decoding. Added `MATHEMATICS/verification/gaussian_lloyd_max.py` for a standard-library Simpson/Lloyd-Max calculation and tests under `TESTS/unit/`. The bit-plane format currently specifies LSB-first bits, `-1 -> 0`, `+1 -> 1`, and zero padding in a final partial byte. No model converter, matrix/linear-layer implementation, native backend, or inference runtime is claimed.

## Baseline claims / gaps

The handoff itself identifies prototype defects as risks, including byte-per-sign Python arrays versus packed-size accounting, incomplete cache-value path, unverified cross-language seeding and native code, and projected thermal/speculative results. No underlying prototype source mentioned by the handoff is actually in this repository, so none of these code defects could be directly reproduced here. They remain unverified claims/risks, not findings about extant source in this checkout. See `CLAIM_EVIDENCE_MATRIX.md`.

## Next engineering steps

1. Extend the reference with independently verified activation-aware low-rank math, quantizer fitting/distortion and scalar linear-layer integration.
2. Add serialization/container framing and byte-accounting tests (the current raw planes alone omit dimensions/scales/metadata).
3. Test against real licensed pretrained weights/calibration activations after establishing artifact/license access; do not substitute synthetic results.
4. Implement a scalar native oracle, cross-language deterministic sign/format tests, then benchmark only on named hardware.
5. Select a complete-model runtime/architecture and model only after device feasibility and licensing are established.

No 10B+ model, full transformer, complete cache, consumer-device run, or mission acceptance gate has been achieved.

## Local CPU smoke-test checkpoint

At intake `87d4cd98d23f8a8bbe5253886244eb02bbc13446` on `coarena-work`, the worktree was clean and the inherited 9 tests passed. This sandbox reports Ubuntu 24.04.5 LTS, Linux 6.1.190 x86-64, 2 visible Intel Xeon 6975P-C CPUs, and CPython 3.12.3; the earlier EPYC observation is historical. No visible GPU or local pretrained checkpoint was found. GitHub and package registries did not resolve here.

The current implementation adds a scalar packed matrix layer, a conventional INT4 comparator and a complete, locally trainable character MLP with checkpoint load and generation. The [experiment](EXPERIMENTS/TINY_LM_SMOKE.md) reran with identical checkpoint hashes. All 16 tests pass. The experimental framing is specified in `FORMAT/TINY_LM_FORMAT.md`; no native builds or production model/runtime exist. INT4 is the stronger baseline on the tested proxy; the next step is a paired evaluation on pretrained transformer tensors, not native optimization.
