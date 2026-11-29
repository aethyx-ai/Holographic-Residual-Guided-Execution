# TinyLM local CPU smoke test (tiny-lm-smoke-001)

**Result: packed generation works; the tested HRGE configuration does not preserve quality well enough.** This is a complete locally trained character MLP, not a transformer, a public pretrained checkpoint, or a 10B+ run.

## Setup and reproduction

- 2026-11-29 UTC (sandbox clock), source commit `1b8678fd3e3f86822eef58f22843b4b8589c6c93`. Ubuntu 24.04.5 LTS, Linux 6.1.190 x86-64, Intel Xeon 6975P-C sandbox (2 visible CPUs), CPython 3.12.3, standard library only, no GPU. This is not the project's target hardware.
- No pretrained checkpoint was available locally. `git ls-remote https://github.com/karpathy/llama2.c.git HEAD` failed with `Could not resolve host: github.com`; HEAD requests to Hugging Face and PyPI returned `curl: (6) Could not resolve host`. No weights, data, or dependencies were downloaded or uploaded.
- Corpus: existing Ubuntu `/usr/share/common-licenses/GPL-3` (GNU GPL v3 document, 29 June 2007), SHA-256 `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`. Read locally; no corpus distributed with the experiment. Lowercased and whitespace-collapsed; first 90% of normalized characters for training (30,854), last 10% held out (3,429). Vocabulary of 50 including unknown is derived only from training. No context crosses the split. 3,421 held-out predictions include 4 unknown targets.
- Model: fixed context of 8 characters × 4-d embeddings → 32-unit tanh hidden layer → 50 logits; 2,906 original trainable parameters. SGD (50,000 single-window updates sampled with replacement, lr 0.08 → 0.02, seed 701). Dense and packed inference use float32 checkpoints and Python float arithmetic. No attention, KV cache, device offload, calibration, or routing. Only hidden and output projection matrices are packed, for both HRGE and INT4; embeddings and biases stay float32.
- HRGE candidate: both residual planes, block size 16, rank-2 unweighted anchor per matrix, orthonormal randomized Hadamard rotation (layer seeds 42 and 43). Ablations turn off rank and/or rotation. Control: conventional symmetric INT4 with groups of 16 and float32 group scales. All variants use the same learned weights, text and tokenizer. INT4 and two-plane variants differ in byte cost; compare both columns rather than interpreting the trials as matched bits/parameter.

Run from the repo root (generates files in ignored `build/tiny-lm/`):

```sh
python3 -m unittest discover -s TESTS -v
sh EXPERIMENTS/prototypes/run_tiny_lm_smoke.sh /usr/share/common-licenses/GPL-3
```

The script contains the train, convert, compare and generate commands, including a fresh process given only the packed checkpoint. The exact corpus SHA is reported by the CLI. [Raw results, artifact checksums and generation](results/tiny_lm_smoke_001.json) are checked in; generated weights are not. Checkpoints and commands use [the TinyLM format](../FORMAT/TINY_LM_FORMAT.md).

## Held-out results

Held-out next-character negative log-likelihood (NLL) is in nats/char; lower is better. The randomly initialized dense model scored **3.91038** before any training. KL is `KL(dense || variant)` averaged over the same held-out windows; top-1 agreement compares argmax predictions with trained dense.

| Variant | Entire checkpoint (B) | NLL | Δ NLL vs. trained dense | Perplexity | KL | Top-1 agreement |
|---|---:|---:|---:|---:|---:|---:|
| Trained dense | 11,696 | 2.41200 | — | 11.156 | — | — |
| Rank-2 + rotation + planes | 3,746 | 2.66415 | +0.25215 | 14.356 | 0.25571 | 70.04% |
| Rank-0 + rotation + planes | 2,578 | 2.63977 | +0.22777 | 14.010 | 0.34364 | 61.47% |
| Rank-2 + planes (no rotation) | 3,746 | 2.60411 | +0.19211 | 13.519 | 0.28150 | 66.76% |
| Planes only | 2,578 | 2.67165 | +0.25965 | 14.464 | 0.34396 | 65.68% |
| Groupwise INT4 | 3,208 | 2.41285 | +0.00085 | 11.166 | 0.03119 | 88.40% |

- The full candidate checkpoint is **68.0% smaller** than dense (3.12× ratio), counting headers, vocabulary, biases, embeddings, factors, scales and planes. Its breakdown: 1,200 B outer metadata/vocab/unchanged weights + 66 B matrix framing + 1,168 B anchor factors + 1,312 B scales/planes. This is not RAM use or bytes moved per token.
- The packed candidate completed **80 autoregressive characters** from the prompt `the license ` (seed 313, temperature 0.7) in a separate process given only the packed file. Outputs for both variants look like fragments of English, not fluent completions. The run passes the mechanics/size check but misses the **+0.20 nats/char** smoke tolerance set before comparing the packed variants. That is a proxy tolerance, not a mission acceptance threshold.
- At the measured sizes INT4 is both smaller and materially more accurate than the rank-2 rotated candidate. The two rank-0 variants are smaller than INT4 but substantially worse on NLL. FWHT had opposite effects on NLL in the two rank settings; rank and rotation did not reliably improve the metric under this policy. These are one-seed, one-document results for this quantizer, not evidence that rotation or an activation-aware anchor is generally harmful.
- We did not benchmark memory allocations, latency, throughput, energy or thermals. Results neither validate a practical HRGE runtime nor establish novelty or either full-model acceptance level.
