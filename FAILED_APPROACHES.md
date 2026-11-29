# Failed approaches and blockers

## Baseline test discovery before tests existed

- `python3 -m unittest discover -s TESTS -v` on the initial checkout exited 5 with `Ran 0 tests`; there were no test files at baseline. This was not a project regression or a result about HRGE.
- Once the first tests were introduced under `TESTS/unit`, root test discovery initially still required package marker files. Adding `TESTS/__init__.py` and `TESTS/unit/__init__.py` made the documented root discovery command work.

## Prototype source expected by handoff was absent

The handoff discusses `bootstrap_zero_limit.py`, malformed C++ syntax, and a Metal implementation as if provided previously. Inventory showed only README and handoff. No source could be compiled/audited and no specific prototype defect can be asserted for this checkout. The next step was a clean scalar reference rather than inventing findings about missing code.

## Environment limitation

No `nvidia-smi`, `nvcc`, NumPy, or SciPy were available. This prevents GPU/device tests and use of those third-party scientific tools. The independent Gaussian Lloyd–Max check was instead implemented with standard-library Simpson integration. A cloud-like EPYC host cannot substantiate consumer hardware performance.

## Rank-2 rotated two-plane candidate on a local character model

`tiny-lm-smoke-001` generated from packed bytes and reduced whole-checkpoint size by 68% vs dense, but its held-out NLL penalty was +0.252 nats/char, above the +0.20 proxy tolerance. Rank-2 factors cost 1,168 bytes, enough that conventional INT4 fit in fewer total bytes and had only a +0.00085 penalty. Removing rank saved bytes but did not restore NLL; rotation was not consistently beneficial. Keep INT4 as a control and measure activation-calibrated factors at an explicit byte budget on pretrained tensors before optimizing this design. [Results and reproduction](EXPERIMENTS/TINY_LM_SMOKE.md).

## Pretrained checkpoint access in the current sandbox

`git ls-remote https://github.com/karpathy/llama2.c.git HEAD` failed with `Could not resolve host: github.com`. GitHub raw/API, PyPI, and Ubuntu repositories also failed name resolution; npm reported `ENOTFOUND`. The local model was trained from installed text without external inputs. This is a fallback, not evidence on any published model.
