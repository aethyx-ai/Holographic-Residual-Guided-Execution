# Research and engineering log

## 2026-11-30 — Intake, correctness-first primitives, Gaussian quantizer check

- Baseline: commit `e950d607bba73de1dc904831fcb573fcbcbe1e1a`, branch `coarena-work`, initially clean. Full inventory is in `REPOSITORY_AUDIT.md`.
- Observation: checkout contains only the mission README and handoff. There is no prototype code/test/build despite the handoff mentioning a prior prototype. Do not infer code defects in absent code.
- Environment: Python 3.12.3; host reports AMD EPYC 9254, x86_64, Linux 6.8, 377 GiB RAM. NumPy/SciPy, `nvidia-smi`, and `nvcc` unavailable; g++ available. This is not named consumer hardware.
- Baseline test attempt: `python3 -m unittest discover -s TESTS -v` -> exit 5, 0 tests discovered because no tests existed.
- Hypothesis: the raw representation and scalar identities at the center of the binary-plane proposal can be specified and independently unit-tested without third-party packages; a plane can occupy exactly `ceil(n/8)` raw bytes and packed dot results can equal scalar signed sums.
- Implemented a scalar reference in `IMPLEMENTATION/reference/hrge_reference.py` and tests in `TESTS/unit/test_hrge_reference.py`: orthonormal FWHT, SplitMix64 sign stream, LSB-first bit/sign packing, packed sign dot, nearest-of-four two-sign quantization, exact decode and combined-plane dot.
- Initial primitive test command: `python3 -m unittest discover -s TESTS/unit -v` -> 8 tests passed (fixed-seed synthetic/unit data, 0.005 sec). Subsequent Gaussian regression test increased the current suite to 9 tests; this is correctness evidence for reference math only, not performance or model quality.
- Theoretical raw payload for two dense planes is `2*ceil(N/8)` bytes (except when a plane is omitted); it excludes all metadata and any anchors/other tensors. No 2.24-bit storage or 1.54-bit active-traffic claim was reproduced.
- First-pass mathematical distinction: the normalized Sylvester FWHT is self-inverse for power-of-two vector length. The four-level sign mapping is exact when `alpha>0`, `0<gamma<1`; that does not imply Gaussian-optimal levels or good neural-network quality.
- Initial broad discovery command `python3 -m unittest discover -s TESTS -v` was not appropriate before test files existed and later required package markers. Added `TESTS/__init__.py` and `TESTS/unit/__init__.py`; the root-level command now discovers and passes the suite.
- No model download attempted; no license accepted and no external data uploaded.
- Gaussian quantizer experiment: `python3 MATHEMATICS/verification/gaussian_lloyd_max.py` (200,000-interval composite Simpson integration) reproduced `L1=0.452780035`, `L2=1.510417608`, threshold/alpha `0.981598822`, `gamma=0.538732092`, MSE `0.117481848 sigma^2`; one-bit centroid `sqrt(2/pi)=0.797884561`, ratio to alpha `0.812841808`. A 20,000-interval regression test passes. This supports the handoff constants under the standard-normal model only.
- Final verification: `python3 -m unittest discover -s TESTS -v` -> all 9 tests pass; `python3 -m compileall -q IMPLEMENTATION TESTS MATHEMATICS` -> success; `git diff --check` -> success. No performance benchmark was run.

## Checkpoint

- Stable first increment committed on branch `coarena-work`: `3528548` (`Add correctness-first HRGE reference primitives and audit`). Worktree was clean immediately after commit; no remote push performed.

### Reference material consulted

- Project handoff, sections 2, 3, 6, 9, 14: repository-local directive (`PROJECT_ZERO_LIMIT_HRGE_AGENT_HANDOFF.md`).
- SplitMix64 constants/recurrence are explicitly embedded in the implementation; cross-language validation against a published known-answer vector remains a TODO. No external prior-art novelty survey was performed in this iteration.

## 2026-11-29 — Tiny-model packed CPU inference (current sandbox clock)

- Intake: `87d4cd98d23f8a8bbe5253886244eb02bbc13446` on `coarena-work`, clean; inherited 9 tests passed. Current sandbox: Intel Xeon 6975P-C (2 visible CPUs), Ubuntu 24.04.5 LTS, Linux 6.1.190 x86-64, CPython 3.12.3. No public checkpoint staged. `git ls-remote` to GitHub returned `Could not resolve host: github.com`, and `npm ping` returned `ENOTFOUND`; no external artifact retrieved.
- Implemented always-on packed matvec (unweighted anchor + randomized orthogonal FWHT + two packed planes), a groupwise INT4 control, and a trainable character MLP from local text. Tests include independent inverse reconstruction with padded tails, finite-difference SGD gradients and packed checkpoint replay. Source checkpoint: `1b8678fd3e3f86822eef58f22843b4b8589c6c93`.
- `sh EXPERIMENTS/prototypes/run_tiny_lm_smoke.sh /usr/share/common-licenses/GPL-3` trained a 2,906-parameter model, produced six checkpoint variants including dense and INT4, scored 3,421 held-out targets, and generated 80 characters from an isolated packed-only invocation. The repeat produced identical hashes for all six checkpoints. Python unit tests: 16 passed; compileall, shell syntax check and `git diff --check` passed.
- Rank-2 rotated candidate used 3,746 B vs 11,696 B dense, but scored 2.66415 nats/char vs 2.41200 dense (failed the +0.20 tolerance). INT4 used 3,208 B and scored 2.41285. [Experiment and limitations](EXPERIMENTS/TINY_LM_SMOKE.md); [raw outputs](EXPERIMENTS/results/tiny_lm_smoke_001.json). No pretrained transformer, consumer hardware, runtime performance or full mission pass.
