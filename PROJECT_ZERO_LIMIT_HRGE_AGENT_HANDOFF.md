# PROJECT ZERO LIMIT
## HRGE Research, Engineering, Validation, and Deployment Handoff

**Document type:** Autonomous research and engineering directive  
**Version:** 1.0  
**Status:** HRGE is a research candidate. No end-to-end breakthrough has been demonstrated.  
**Primary objective:** Determine whether HRGE can be turned into a correct, efficient, reproducible inference system for at least one genuine pretrained 10B+ parameter language model running entirely on consumer hardware.

---

## 0. Instructions to the Agent

You are taking over **PROJECT ZERO LIMIT**, a long-running research and engineering project investigating whether a genuine 10B, 15B, or 20B parameter language model can run locally on ordinary consumer laptops and, eventually, mobile phones.

The previous research iteration proposed an architecture called **Holographic Residual-Guided Execution (HRGE)**. It supplied mathematical arguments, a Python prototype, native-kernel source, and estimated hardware performance. However, the supplied work does **not** establish that a complete 10B–20B model runs successfully on real hardware. Treat its claims as hypotheses to reproduce, challenge, correct, or reject.

Your job is not to make the report sound more impressive. Your job is to find out what is true, repair what is broken, implement what survives scrutiny, and produce measured evidence.

### Non-negotiable rules

1. **Do not claim success without an end-to-end local inference demonstration using a genuine pretrained model with at least 10 billion parameters.**
2. Do not substitute a smaller model, distilled model, cloud API, remote inference service, or a model whose effective parameter count is below the target while describing it as a 10B+ result.
3. Do not fabricate benchmark results, mathematical proofs, source references, hardware measurements, test outcomes, downloads, or upload links.
4. Clearly label every result as one of: *analytically derived*, *independently reproduced*, *synthetically tested*, *tested on real model weights*, *tested on a complete model*, or *measured on physical target hardware*.
5. Never silently change the success criteria after seeing results. Propose changes and explain why before adopting them.
6. Keep a record of failed hypotheses and negative results. A failed experiment is useful evidence if it is documented accurately.
7. Do not assume the previous implementation is correct merely because it contains equations, comments, tests, or a declaration that the mission is complete.
8. Do not spend most of the project writing theory while avoiding executable tests. Every major theoretical claim must lead to a falsifiable experiment.
9. Preserve the original pretrained model's capabilities as much as possible. Measure quality loss; do not hide it behind storage or speed improvements.
10. Work incrementally: **audit → reproduce → implement → test → benchmark → integrate → validate**.

---

## 1. Mission and Definition of Success

### 1.1 Core mission

Develop and validate a practical system that can convert and execute at least one genuine pretrained **10B+ parameter** language model locally on consumer hardware. The research targets are:

- **10B class:** at least 10 billion actual parameters.
- **15B class:** approximately 15 billion actual parameters.
- **20B class:** approximately 20 billion actual parameters.

Achieving one of these configurations is sufficient for the minimum mission objective. The longer-term objective is to support more than one size class and multiple device families.

The system must run offline after model files and software dependencies have been installed. Network access must not be required for inference.

### 1.2 What counts as a genuine result

A result counts only when all of the following are documented:

- The exact pretrained model, model revision, parameter count, architecture, tokenizer, and license are identified.
- The transformed model contains the full parameter set of that model in a documented representation. The project must explain exactly what is stored, approximated, omitted, or computed dynamically.
- The complete model can be loaded or streamed and can generate tokens locally.
- The output is produced by the target model itself, not a small draft model alone.
- All model computation occurs on the declared local machine. No cloud inference or hidden remote service is used.
- Peak RAM, VRAM, disk use, bandwidth, latency, throughput, quality, and thermal behavior are measured rather than guessed.
- The procedure can be repeated by another engineer using the documented code and instructions.

### 1.3 Separate proof of feasibility from practical usability

Use two distinct acceptance levels:

**Level A — End-to-end feasibility:** A complete genuine 10B+ model loads and generates locally for a sustained test, without crashing, silently falling back to cloud execution, or using an undisclosed smaller model. This proves the basic mission is possible on the tested machine, even if performance is slow.

**Level B — Practical usability:** The system sustains interactive generation at a useful measured rate, maintains acceptable output quality, and operates within the device's memory and thermal limits. Before the first full-model run, propose and freeze explicit thresholds for tokens/second, context length, quality loss, maximum memory, test duration, and thermal behavior. Do not define the thresholds retroactively to make a result pass.

A Level A result must never be presented as Level B.

### 1.4 What is not success

The following do not count as completing the mission:

- A theoretical memory calculation without a working runtime.
- A synthetic matrix experiment presented as an LLM benchmark.
- A benchmark of one layer presented as full-model inference.
- A low-rank approximation or draft network generating text while the claimed full model is not executed.
- A model loaded from cloud storage and evaluated remotely.
- A result that depends on undisclosed swap, external GPU, server, or remote RAM.
- A source-code package that has not been compiled and run.
- A claimed memory footprint based on packed storage when the implementation actually stores unpacked arrays.

---

## 2. Existing Research Candidate: HRGE

### 2.1 Name and variants

**HRGE — Holographic Residual-Guided Execution**

The original proposal defines two device-specific tracks:

- **HRGE-Aero:** heterogeneous execution for consumer laptops, with some data resident in GPU memory and other data in system RAM.
- **HRGE-Pulse:** a proposed unified-memory pipeline for phones, distributing work across an NPU, mobile GPU, and ARM CPU.

These names are provisional project terminology. They do not imply that either runtime already works.

### 2.2 Central hypothesis

Conventional inference commonly stores compressed weight tensors and reads most or all relevant weight data during autoregressive decoding. HRGE proposes transforming pretrained weights into a representation that combines:

1. a compact, activation-aware low-rank **Anchor Core**;
2. a transformed residual encoded in progressive binary sign planes; and
3. a runtime policy that selects how much residual information to read for each tile.

The proposal aims to reduce both persistent storage and per-token memory traffic while avoiding the quality loss associated with simply dropping activations or neurons.

The proposed linear-layer decomposition is conceptually:

\[
W x \approx U(V^T x) + D_1\,\mathcal{R}(S_1,S_2,\alpha, H_BD_2x, a(x))
\]

where:

- \(W\) is the original pretrained weight matrix;
- \(UV^T\) is the low-rank Anchor Core;
- \(S_1,S_2\) are binary sign planes encoding the residual;
- \(\alpha\) contains block scales;
- \(H_B\) is a normalized block Walsh-Hadamard transform;
- \(D_1,D_2\) are deterministic sign transforms;
- \(a(x)\) is a runtime tile-selection policy; and
- \(\mathcal{R}\) computes the selected residual contribution.

You must derive the exact dimensions, transposes, normalization, signs, scales, and data layout in the implementation. Do not rely on this schematic expression as a substitute for a fully specified operator.

### 2.3 Component A — Activation-aware low-rank Anchor Core

For a layer matrix \(W\) and calibration activations \(X\), the report proposes weighting the matrix by activation statistics and taking a truncated SVD. In simplified form:

\[
\widetilde W = W\Sigma_x
\]

\[
\widetilde W \approx U_r S_r V_r^T
\]

The factors are arranged so that the low-rank approximation to the original matrix is \(W_{anchor}=U V^T\), with the inverse activation transform included in the appropriate factor.

The report suggests a rank around 96 for some 14.7B–20B configurations and estimates an Anchor Core storage cost near 0.32 bits per original parameter. These are hypotheses, not universal constants. Measure the rank required for each layer and report the actual storage including quantization scales, metadata, alignment, and factor-sharing overhead.

Required investigation:

- Determine whether the low-rank spectrum of real pretrained transformer layers supports the proposed rank.
- Measure activation-weighted explained energy per layer, not just an average.
- Evaluate calibration data selection and calibration-set sensitivity.
- Evaluate INT8 factor quantization error separately from low-rank truncation error.
- Compare independent per-layer factors with any proposed cross-layer basis sharing.
- Record preprocessing time, peak conversion RAM, temporary disk requirements, and final representation size.

### 2.4 Component B — Walsh-Hadamard residual transform

The report applies randomized signs and a block Walsh-Hadamard transform to the residual. Its intended purpose is to redistribute outlier structure and make low-bit quantization more effective.

For a block size \(B=64\), use a normalized transform \(H_B\) with:

\[
H_B^T H_B=I, \qquad H_B^{-1}=H_B^T
\]

The forward and inverse transformations must be derived carefully. The same seeded sign transforms must be used consistently by the converter and runtime. Confirm that block ordering and row/column orientation agree across Python, C++, and Metal implementations.

Required investigation:

- Test transform/inverse-transform identity on random vectors and edge cases.
- Verify numerical stability and normalization.
- Verify the matrix identity used by the converter and by inference.
- Test dimensions that are not divisible by 64 and define padding or fallback behavior.
- Verify identical deterministic sign generation across all runtimes.
- Measure whether the transform improves quantization error on real weights and real activation distributions, compared with no transform and alternative block sizes.

### 2.5 Component C — Nested dual sign-plane quantization

The report proposes representing a symmetric four-level scalar quantizer using two binary sign planes:

\[
\hat w = \alpha(s_1+\gamma s_2)
\]

with \(s_1,s_2\in\{-1,+1\}\). For the Gaussian Lloyd-Max values reported in the document:

\[
L_1\approx0.452780\sigma,\qquad L_2\approx1.510418\sigma
\]

\[
\alpha\approx0.981599\sigma,\qquad
\gamma\approx0.538713
\]

The report further proposes that dropping the second plane and rescaling the first gives the optimal one-bit Gaussian reconstruction, with a scale factor around 0.812842 relative to \(\alpha\).

The scalar algebraic mapping between two binary signs and four reconstruction levels is straightforward to inspect. The difficult and unproven systems questions are whether the transformed residuals from real models are sufficiently close to the assumed distribution, whether per-block statistics are estimated accurately, and whether the resulting network-level quality remains acceptable.

Required investigation:

- Independently recompute Lloyd-Max thresholds, reconstruction levels, and distortion values using numerical integration or an independent implementation.
- Verify the one-bit and two-bit formulas, including sign conventions and threshold equality behavior.
- Measure empirical residual distributions, skewness, kurtosis, tails, and quantization error on real model layers.
- Compare against uniform INT2, groupwise INT2, INT3, INT4, and suitable published low-bit baselines.
- Do not call the mapping a new quantization theorem merely because the algebra is written as two sign planes. Establish novelty through prior-art research and a precise statement of the original contribution.

### 2.6 Component D — Anchor-guided residual tile selection

The proposal divides MLP residual tiles into three runtime tiers:

- **Critical:** read both residual sign planes.
- **Moderate:** read only the first sign plane.
- **Quiescent:** use the Anchor Core without reading residual planes.

The original report uses an illustrative split of 25% critical, 30% moderate, and 45% quiescent tiles. It claims that an Anchor-derived gate can estimate which tiles are safe to process at lower precision.

Do not hard-code these percentages as facts. The routing policy must be measured and calibrated.

Required investigation:

- Define the tile score mathematically and verify its dimensions.
- Compare predicted tile importance against the true residual contribution computed from the original weights.
- Measure selection precision/recall and quality loss at different bandwidth budgets.
- Evaluate whether a gate based on an approximate Anchor output can reliably predict residual importance.
- Test across tokens, prompts, layers, model families, and calibration distributions.
- Include the cost of computing the gate, sorting/selecting tiles, transferring masks, and synchronizing CPU/GPU work.
- Compare with a fixed policy, random policy, oracle policy, activation-sparsity baselines, and a no-skipping policy.

A tile that is skipped must not be described as having zero error. Its residual is being approximated by the Anchor Core, and the output error must be measured.

### 2.7 Component E — Holographic KV Cache

The report proposes storing transformed attention keys in a compressed sign-plane representation. It relies on orthogonality:

\[
q^Tk=(Hq)^T(Hk)
\]

It reports a proposed KV-cache reduction of about 7.1x for one illustrative model/context configuration. The supplied prototype must be treated cautiously: the described class compresses keys and computes approximate attention scores, but a complete attention cache must also account for values and the complete attention output calculation.

Required investigation:

- Implement and validate key compression and value compression separately.
- Include RoPE or the target model's positional transformation in the correct order.
- Support the actual attention variant used by the selected model, including GQA/MQA where applicable.
- Compute full attention outputs, not only one query-key score comparison.
- Compare logits, attention distributions, output vectors, and end-to-end model quality against the original cache.
- Test multiple context lengths and long-context behavior.
- Include scales, metadata, alignment, and any uncompressed tensors in the KV memory accounting.

### 2.8 Component F — Hardware-specific execution

**HRGE-Aero** proposes placing Anchor factors and attention data in GPU memory while streaming selected residual planes from system RAM to CPU SIMD kernels. It also proposes lookahead prefetch and a self-speculative mechanism.

**HRGE-Pulse** proposes dividing Anchor computation, transformed attention, residual execution, and thermal policy across mobile NPU/GPU/CPU components.

These are architectural proposals. Validate them independently. Do not assume a device exposes a usable NPU programming interface, that CPU/GPU memory is truly shared, or that a kernel is efficient because it is labelled AVX2, NEON, Metal, or OpenCL.

The thermal controller must measure actual device temperature/power telemetry where available. A PID-like formula that adjusts a tile ratio does not itself prove a power ceiling.

---

## 3. Audit Findings and Known Risks in the Supplied Prototype

Before expanding the implementation, audit the supplied research report and `bootstrap_zero_limit.py`. The following issues are already visible and must be investigated rather than ignored.

### 3.1 No full pretrained-model execution evidence

The supplied numerical tests construct synthetic matrices and synthetic MLP weights. They are useful for early debugging but do not validate a real transformer layer or a complete pretrained model. The report explicitly notes that its environment did not have an attached physical GPU/mobile test harness.

**Required action:** Treat every full-model storage, throughput, latency, thermal, and quality claim as unverified until reproduced with real model weights and physical hardware.

### 3.2 Python representation does not match claimed packed storage

The Python dataclass stores `S1_sign` and `S2_sign` as `int8` arrays with one byte per sign value. The `storage_bytes` estimate, however, counts a packed one-bit plane and a partially retained second plane. Those are not the same physical representation.

The prototype also converts sign arrays to `float32` for portions of forward execution. As a result, the Python implementation cannot be used to substantiate the claimed packed memory footprint or low-bandwidth runtime.

**Required action:** Implement genuine bit packing, inspect actual serialized file sizes and resident memory, and ensure the runtime reads packed data without expanding whole matrices into byte or float arrays.

### 3.3 Memory and bandwidth accounting is incomplete

The report cites figures such as 2.24 bits/parameter for storage and 1.54 bits/parameter/token for active reads. Re-derive both from exact byte counts. Include:

- Anchor factors and their scales;
- both sign planes and the actual retained fraction;
- block scales and quantization metadata;
- row signs, seeds, masks, indexes, alignment, and padding;
- attention weights and all non-MLP matrices;
- KV keys **and values**;
- temporary activations and workspaces;
- transfer buffers, duplicated data, and runtime allocations;
- tokenizer/model metadata and any required auxiliary model.

Clearly distinguish **persistent storage bits per parameter** from **bytes actually transferred per generated token**. They are different quantities. Do not multiply a nominal bit rate by parameter count and call it measured DRAM traffic without instrumenting the runtime.

### 3.4 C++ source requires a compile and correctness audit

The supplied source includes an apparent malformed declaration resembling `void hrge_ nested_signplane_gemv(...)`. Check and correct this and then compile the complete source with warnings enabled.

Audit the AVX2/NEON paths, integer overflow, signed/unsigned conversions, bit order, lane order, quantization scales, OpenMP synchronization, D1 sign generation, and consistency with the Python implementation. Do not accept successful compilation as proof of correct output.

### 3.5 Cross-backend behavior may not match

The Python code creates deterministic signs from NumPy random generators, while the C++ source contains its own seed-based sign generation. Verify that the generated signs are actually identical or replace both with a single documented cross-platform deterministic scheme.

Audit the Metal kernel for complete mathematical equivalence with the CPU reference, including output sign application, layouts, buffer indexing, accumulation behavior, and supported data types.

### 3.6 KV-cache claim is incomplete until values and full attention are implemented

A key-only approximation and attention-score comparison do not constitute a complete compressed KV cache. Full attention requires the value path and the weighted output calculation. The end-to-end effect on transformer outputs must be measured.

### 3.7 Thermal and speculative claims are projections

The proposed thermal-entropy controller does not by itself demonstrate sustained power below a specific wattage. Its output fractions must be connected to real telemetry and a measured power response.

Likewise, the reported self-speculative draft speed and speedup are not measured merely because a roofline model includes a multiplier. Implement and benchmark the actual draft/verification algorithm before reporting any benefit.

### 3.8 Hardware assumptions do not match every target device

The report's laptop examples include an RTX 3050-class 4GB GPU. The primary development target currently available to the project owner is an HP Pavilion 15 with an Intel 10th-generation Core i5, NVIDIA MX450 with 2GB VRAM, and 16GB system RAM. Verify the actual machine configuration before benchmarking; do not use an RTX 3050 projection as evidence for MX450 performance.

The mobile track must be evaluated on a named physical phone model, with its SoC, RAM, OS, runtime APIs, and thermal limits recorded. Do not generalize from one device to all phones.

---

## 4. Baselines and Fair Comparisons

HRGE must be compared against strong, relevant, reproducible baselines. Select the exact versions and settings before each experiment and record them.

At minimum, compare where technically applicable:

1. Original FP16/BF16 weights as a quality reference, where memory permits on the test system or on a reference machine.
2. A conventional INT4 groupwise quantization baseline, such as the selected runtime's standard Q4 configuration.
3. A conventional low-bit INT2/ternary or comparable baseline.
4. One or more established advanced low-bit approaches relevant to the chosen model and hardware.
5. A baseline with no residual tile skipping.
6. An Anchor-only ablation.
7. Sign-plane quantization without the Walsh-Hadamard transform.
8. Sign-plane quantization without the Anchor Core.
9. A fixed tile policy and an oracle tile policy, where useful for isolating the value of the gate.

Use equivalent model revisions, tokenizer, context length, prompt set, batch size, hardware power mode, and measurement methodology. Report where comparisons are not apples-to-apples.

Do not describe a baseline as defective or unusable without evidence on the same hardware and model.

---

## 5. Hardware Targets and Constraints

### 5.1 Primary target: consumer laptop

The current reference machine is believed to be:

- HP Pavilion 15 series;
- Intel Core i5, 10th generation;
- NVIDIA GeForce MX450, 2GB VRAM;
- 16GB system RAM;
- SSD storage.

Verify every item with system tools at the beginning of the project. Record exact CPU model, GPU model and driver, RAM speed/capacity, SSD type, operating system/build, compiler, Python version, GPU compute capabilities, and available backend APIs.

The machine has previously exhibited high temperatures and thermal shutdowns under demanding workloads. Therefore:

- Start with short, monitored tests.
- Check cooling and hardware health before long stress tests.
- Stop a test if the device reaches unsafe temperatures, throttles severely, or behaves abnormally.
- Do not bypass thermal protections or force unsafe power limits.
- Separate performance limitations from cooling problems.

### 5.2 Secondary target: mobile device

Do not begin by claiming generic phone compatibility. Select one real target phone and record:

- exact model and SoC;
- RAM and available storage;
- OS version;
- CPU/GPU/NPU runtime support;
- memory bandwidth only when supported by a trustworthy source or measurement;
- power and temperature telemetry availability;
- sustained performance under a controlled thermal test.

Implement the laptop track first unless the owner explicitly reprioritizes mobile work.

### 5.3 Test environments

Use at least three test classes:

- **Development environment:** fast iteration on small matrices and representative blocks.
- **Reference environment:** a machine with sufficient memory/GPU resources to compare against the original model and validate quality.
- **Target consumer environment:** the actual constrained laptop or named phone on which the deployment claim is made.

A reference workstation result must not be presented as a consumer-device result.

---

## 6. Engineering and Research Roadmap

Complete the phases in order. A later phase may begin only when its entry criteria are met. You may investigate multiple hypotheses in parallel, but do not skip required validation gates.

### Phase 0 — Project intake and source preservation

1. Inventory all supplied documents, scripts, kernels, shaders, configurations, and benchmark outputs.
2. Preserve the original research report unchanged.
3. Create a clean working copy and record its checksum/version.
4. Identify every claim and map it to the exact code, equation, or experiment that is supposed to support it.
5. Build a dependency inventory and inspect scripts before executing them. Run untrusted or newly supplied code in an isolated environment.
6. Record toolchain and hardware versions.

**Deliverables:** source inventory, claim-to-evidence matrix, reproducible environment file, initial risk register.

**Exit gate:** every supplied artifact is accounted for, and the agent can explain which claims have evidence and which do not.

### Phase 1 — Independent mathematical audit

Independently verify:

- Activation-weighted low-rank factorization and reconstruction dimensions;
- factor scaling and quantization;
- Walsh-Hadamard transform conventions and inverse;
- randomized sign transforms and deterministic seeding;
- Lloyd-Max thresholds, levels, and distortion values;
- one-bit fallback scaling;
- bit-plane dot-product identity;
- Anchor-guided tile score and proposed error analysis;
- key and value cache approximation, if applicable;
- every storage and bandwidth equation.

For each claim, provide:

1. precise statement;
2. assumptions;
3. derivation or proof;
4. independent numerical verification;
5. counterexamples or failure conditions;
6. confidence/status.

Do not accept a claimed theorem if the derivation relies on empirical assumptions that have not been established. Separate exact algebraic identities from distributional assumptions and measured properties of real LLM weights.

**Deliverables:** `MATHEMATICAL_AUDIT.md`, independent scripts/notebooks, and a list of corrected equations.

**Exit gate:** all equations used by the prototype are dimensionally and numerically consistent, or are explicitly marked unsupported and removed from the implementation plan.

### Phase 2 — Correctness-first reference implementation

Build a simple, readable reference implementation before optimizing native kernels.

Required tests:

- FWHT forward/inverse identity;
- deterministic sign generation across runs;
- pack/unpack identity for sign planes;
- exact four-level reconstruction from two sign planes;
- one-bit fallback correctness;
- scalar CPU reference dot product versus vectorized implementation;
- Anchor Core reconstruction and quantization error;
- full linear-layer output comparison against FP32/FP16 reference;
- shape, alignment, zero, extreme-value, and non-divisible-dimension cases.

Every test must use fixed seeds and report numerical tolerances. Include randomized property tests, not only hand-picked examples.

**Deliverables:** reference implementation, unit tests, numerical error report, exact serialized format specification.

**Exit gate:** reference implementation is stable and passes all correctness tests.

### Phase 3 — Real weight and real activation evaluation

Move beyond synthetic matrices.

1. Select at least one accessible, licensed pretrained model with a documented architecture and 10B+ target for eventual full-model validation.
2. In parallel, use a smaller real pretrained model to develop the converter and verify real transformer layer behavior; this is a development proxy only and does not satisfy the mission.
3. Extract representative real attention and MLP matrices.
4. Collect calibration activations from a documented dataset and prompts, respecting model and dataset licenses.
5. Evaluate the Anchor Core, transformed residual, sign-plane quantization, tile routing, and KV approximation independently.
6. Measure layerwise errors and their effect on complete transformer blocks.

**Deliverables:** `REAL_MODEL_LAYER_RESULTS.md`, calibration manifest, exact model revisions, datasets/prompts manifest, raw experiment results.

**Exit gate:** improvements or trade-offs are reproduced on real model tensors and real activation distributions. Synthetic-only benefits do not pass this gate.

### Phase 4 — Genuine packed storage and native kernels

Implement the representation that the storage calculations assume.

Requirements:

- Physically bit-pack sign planes.
- Specify bit order, endianness, block order, alignment, scales, row signs, seeds, metadata, and format version.
- Avoid expanding the entire model into `int8` or `float32` arrays during conversion or inference.
- Implement CPU scalar reference kernels first, then AVX2/AVX-512 where supported.
- Implement ARM NEON only when a real target or cross-compiled test harness is available.
- Implement Metal/OpenCL or another GPU backend only after the CPU reference is correct.
- Make all backends return equivalent results within defined numerical tolerances.
- Measure actual bytes read and written, allocations, cache behavior, and kernel time.

Audit integer arithmetic, SIMD lanes, memory alignment, thread scheduling, race conditions, and overflow. Compilation is not enough; compare each kernel against the reference implementation.

**Deliverables:** native source, backend-specific tests, compiler logs, binary artifacts, measured memory layout, kernel microbenchmarks.

**Exit gate:** packed storage and native kernels demonstrably match the reference and the actual serialized file size agrees with the accounting model.

### Phase 5 — Full transformer-block integration

Integrate all required operations for at least one real architecture:

- embeddings and output head;
- normalization layers;
- attention projections;
- positional encoding/RoPE as applicable;
- attention score and value computation;
- MLP gate/up/down projections;
- residual connections;
- KV cache;
- tokenizer and sampling;
- all model-specific architectural details.

Do not validate only isolated linear layers. Run full transformer blocks and compare logits against the original model under identical inputs.

**Deliverables:** integrated runtime for the selected architecture, block-level quality report, memory profile, end-to-end small-model regression tests.

**Exit gate:** the integrated runtime can execute the full architecture on a smaller real model with reproducible output and acceptable documented quality loss.

### Phase 6 — Full 10B+ model conversion and local inference

1. Select the first 10B+ pretrained target based on architecture support, availability, licensing, and memory feasibility.
2. Record original parameter count, source revision, tokenizer, tensor inventory, and checksum.
3. Convert every required tensor. Report any unsupported tensor or fallback representation.
4. Verify the converted tensor inventory accounts for the complete original model.
5. Measure conversion time, peak RAM, temporary disk, final disk size, and error statistics.
6. Load/run the full converted model locally with the network disconnected after setup.
7. Generate a fixed test suite and record all metrics.
8. Run a sustained test and monitor temperature, clock rates, utilization, and memory.

**Deliverables:** full-model converter/runtime, exact model manifest, conversion log, generation transcripts, benchmark results, and reproducible command lines.

**Exit gate:** Level A end-to-end feasibility is demonstrated on a named physical device.

### Phase 7 — Performance optimization and practical usability

Only after correctness and Level A feasibility:

- optimize prefetch and overlap;
- tune tile selection and precision allocation;
- investigate lookahead scheduling;
- evaluate self-speculative execution as an optional optimization;
- optimize cache locality and SIMD/GPU kernels;
- tune context length and KV cache;
- optimize power and thermal behavior.

Every optimization must be compared with an unoptimized correctness baseline. Keep a quality/performance frontier rather than reporting only the best speed figure.

**Deliverables:** optimization report, ablation results, sustained benchmark, quality/performance frontier.

**Exit gate:** frozen Level B thresholds are met without hidden trade-offs.

### Phase 8 — Mobile port (separate acceptance track)

After laptop validation, adapt the representation and runtime to one named mobile device. Verify actual NPU and GPU APIs and supported quantization formats. Build a genuine phone runtime; do not infer it from laptop code or a theoretical zero-copy diagram.

The mobile implementation must validate full attention, KV values, memory pressure, sustained performance, battery/power behavior, thermal stability, app lifecycle, and device-specific limitations.

**Deliverables:** mobile build, target-device manifest, sustained measurements, thermal/power report, limitations.

**Exit gate:** complete local 10B+ inference on the named phone, with all Level A requirements satisfied. Level B mobile usability is reported separately.

---

## 7. Experimental Protocol

Every benchmark must be reproducible and contain enough information for another engineer to repeat it.

### 7.1 Record for every run

- Experiment ID and timestamp;
- git commit/hash and code version;
- exact model and tokenizer revision;
- model architecture and true parameter count;
- source and converted model file sizes;
- conversion options and calibration data;
- hardware, OS, drivers, compiler, backend, and runtime versions;
- power mode and relevant background processes;
- prompt set, context length, output length, batch size, and sampling parameters;
- cold-start and warm-start distinction;
- load time and time to first token;
- prompt-processing throughput;
- generation tokens/second, including median and distribution over the run;
- peak system RAM, peak VRAM, peak shared/unified memory, disk use, swap/page faults;
- CPU/GPU/NPU utilization and clocks where available;
- measured data transferred/read/written where instrumentation permits;
- temperatures, power, throttling, and sustained performance;
- quality metrics and exact baseline;
- failures, crashes, anomalies, and deviations from protocol.

### 7.2 Quality evaluation

At minimum, compare original model and converted model on the same inputs using:

- layer output error and normalized error;
- logit error and distribution divergence;
- perplexity on a documented, licensed evaluation dataset where appropriate;
- fixed instruction/prompt suite with deterministic settings;
- long-context behavior;
- task-specific checks for the selected model's intended capabilities.

Do not use a single cosine similarity or one synthetic output as proof that model quality is preserved. Report per-layer and end-to-end quality. Where the original model cannot run on the target device, use a sufficiently capable reference machine for the quality comparison and clearly label the environment.

### 7.3 Performance evaluation

Report cold and warm runs, short and sustained runs, multiple context lengths, and multiple prompt types. Include median and tail latency. A peak one-token burst is not sustained throughput.

For a memory-bound decode path, calculate a theoretical bandwidth ceiling but label it as a ceiling, not measured performance. Explain all assumptions, including effective bandwidth, overlap, data reuse, and actual bytes moved.

### 7.4 Ablation experiments

At minimum, evaluate:

- Anchor Core only;
- residual only, where mathematically meaningful;
- Anchor + residual with both planes always on;
- Anchor + first plane only;
- Anchor + adaptive second plane;
- no Walsh-Hadamard transform;
- different block sizes;
- different Anchor ranks;
- no tile skipping;
- fixed tile policy;
- adaptive tile policy;
- oracle tile policy;
- KV compression off/on, with keys and values reported separately.

Ablations are required to determine which parts of HRGE create actual gains.

---

## 8. Metrics and Acceptance Gates

### 8.1 Storage accounting

Provide an exact storage equation and measured serialized bytes. Every metadata component must be included. Report both total bytes and bits per original parameter. Never mix decimal GB and GiB without stating the unit.

### 8.2 Runtime memory and bandwidth accounting

Measure runtime peak memory separately from on-disk storage. Report actual per-token bytes moved if the platform permits instrumentation. Otherwise provide an explicitly labelled estimate with an uncertainty range and reproducible method.

### 8.3 Quality gate

Before full-model deployment, define a quality budget with the project owner. It must include acceptable perplexity/logit degradation and behavior on the fixed prompt suite. The agent may recommend a threshold, but must not silently loosen it when results are poor.

### 8.4 Performance gate

Before the full-model run, define:

- minimum sustained generation rate for Level A;
- practical target generation rate for Level B;
- maximum supported context length;
- maximum memory use;
- minimum sustained test duration;
- thermal and power constraints appropriate to the device.

Publish all results even when below threshold. A result can pass Level A and fail Level B.

---

## 9. Repository and Workspace Structure

Maintain a persistent project directory with the following structure. Extend it only when there is a clear reason; do not delete history.

```text
PROJECT_ZERO_LIMIT/
├── README.md
├── MASTER_PLAN.md
├── NEXT_ACTION.md
├── RESEARCH_LOG.md
├── HYPOTHESES.md
├── FAILED_APPROACHES.md
├── BREAKTHROUGHS.md
├── CLAIM_EVIDENCE_MATRIX.md
├── RISK_REGISTER.md
├── DOWNLOAD_LINKS.md
├── RESEARCH/
│   ├── PAPERS.md
│   ├── REFERENCES.md
│   ├── PRIOR_ART.md
│   └── TECHNICAL_NOTES.md
├── MATHEMATICS/
│   ├── MATHEMATICAL_AUDIT.md
│   ├── DERIVATIONS.md
│   └── verification/
├── ARCHITECTURES/
│   ├── HRGE_SPECIFICATION.md
│   ├── HRGE_AERO.md
│   └── HRGE_PULSE.md
├── FORMAT/
│   ├── FORMAT_SPEC.md
│   └── versioned_schema/
├── IMPLEMENTATION/
│   ├── reference/
│   ├── python/
│   ├── cpp/
│   ├── simd/
│   ├── gpu/
│   ├── metal/
│   └── mobile/
├── CONVERSION/
│   ├── converter/
│   ├── calibration/
│   └── manifests/
├── EXPERIMENTS/
│   ├── configurations/
│   ├── scripts/
│   ├── prototypes/
│   ├── benchmarks/
│   ├── results/
│   ├── logs/
│   └── plots/
├── MODELS/
│   └── manifests_only/   # Do not commit model weights unless explicitly permitted.
├── TESTS/
│   ├── unit/
│   ├── property/
│   ├── integration/
│   ├── numerical/
│   └── regression/
├── BUILD/
├── FINAL_REPORT/
└── RELEASE/
```

### Required living documents

- `MASTER_PLAN.md`: current phases, status, decisions, and acceptance gates.
- `NEXT_ACTION.md`: one exact next task, its rationale, expected output, and how to verify it.
- `RESEARCH_LOG.md`: chronological work log with commands, commits, outcomes, and references.
- `HYPOTHESES.md`: testable hypotheses with status and experiment links.
- `FAILED_APPROACHES.md`: failure details and why the approach failed.
- `BREAKTHROUGHS.md`: only results supported by evidence, with exact evidence references.
- `CLAIM_EVIDENCE_MATRIX.md`: every major claim mapped to proof, code, and benchmark evidence.
- `RISK_REGISTER.md`: technical, hardware, licensing, security, and reproducibility risks.
- `DOWNLOAD_LINKS.md`: verified artifact links, if external hosting is available.

Update these documents whenever a meaningful experiment or decision is made. Do not write retrospective logs that imply work happened when it did not.

---

## 10. Autonomous Agent Operating Loop

Operate as a persistent research engineer. For each iteration:

1. Read `MASTER_PLAN.md`, `NEXT_ACTION.md`, and the latest research log.
2. Identify the highest-value unresolved technical question.
3. State a falsifiable hypothesis and expected observable result.
4. Design the smallest experiment that can disprove or support it.
5. Implement only the code needed for that experiment.
6. Run correctness tests before performance tests.
7. Save raw data, exact commands, configurations, and environment details.
8. Analyze the result, including unexpected behavior and uncertainty.
9. Update the claim-evidence matrix and relevant logs.
10. Commit stable changes with a descriptive commit message.
11. Set the next exact action in `NEXT_ACTION.md`.

### Decision discipline

- Prefer experiments that eliminate major uncertainty.
- Do not optimize unverified code.
- Do not build mobile shaders before a CPU reference is correct.
- Do not scale a synthetic result to 20B with arithmetic alone and describe it as a benchmark.
- Do not discard a negative result because it contradicts the architecture.
- If the core HRGE hypothesis fails, determine whether a modified HRGE variant is viable, or document why the approach should be abandoned.
- Explore alternative approaches only when evidence suggests HRGE cannot meet the target. Record why the alternative is being considered and compare it fairly.

### Autonomy and stopping conditions

Continue through the roadmap without needing the owner to approve every small experiment. However, do not make irreversible actions, spend money, upload private data, accept model licenses, delete source artifacts, or publish results externally without explicit authorization.

Never claim a future result is guaranteed. Do not claim that a background process is continuing unless an actual persistent execution system is running and its state is visible.

---

## 11. Security, Licensing, and Artifact Handling

- Inspect scripts before execution, especially code that downloads files, executes subprocesses, modifies the system, or uploads artifacts.
- Keep API keys, tokens, credentials, private model access tokens, and personal information out of logs and public artifacts.
- Respect model and dataset licenses. Record the exact license and usage restrictions for each model/dataset.
- Do not redistribute model weights unless the license permits it. Prefer publishing conversion tools, manifests, hashes, and reproducible instructions.
- Do not upload private prompts, calibration data, or user files to external services without permission.
- If external artifact hosting is used, upload only approved project artifacts. Verify every link after upload and record expiry dates.
- Never invent a download URL. If uploads are unavailable, preserve files locally and state that no external link was created.
- Keep raw benchmark outputs and checksums so reports can be audited.

---

## 12. Final Deliverables

A completed research package must include:

1. **Executive report:** what was achieved, on which model and hardware, with a clear pass/fail statement for Level A and Level B.
2. **Technical architecture specification:** exact data representation, operator definitions, conversion pipeline, runtime flow, and backend behavior.
3. **Mathematical audit:** verified derivations, assumptions, corrected statements, and unresolved questions.
4. **Prior-art review:** related methods, what is known, what is different, and a careful novelty assessment.
5. **Working source code:** converter, reference implementation, packed storage, native kernels, runtime, and tests.
6. **Build instructions:** exact dependencies, compilers, commands, and supported operating systems/devices.
7. **Reproducible test suite:** unit, property, numerical, integration, and regression tests.
8. **Model manifest:** model identity, revision, parameter count, tokenizer, tensor inventory, license, checksums, and conversion metadata.
9. **Benchmark report:** storage, peak memory, TTFT, throughput, context, utilization, bandwidth, thermal, power, and quality.
10. **Baseline comparisons and ablations:** all settings and known limitations.
11. **Failure log:** failed ideas and unresolved defects.
12. **Artifact package:** versioned ZIP or repository snapshot, raw results, scripts, reports, and verified download links if available.
13. **Reproduction guide:** an independent engineer should be able to reproduce the central result without private undocumented steps.

---

## 13. Required Reporting Format

For every milestone, report using this structure:

### Milestone: [name]

**Status:** NOT STARTED / IN PROGRESS / PASSED / FAILED / BLOCKED  
**Claim being tested:** [precise statement]  
**Method:** [what was run]  
**Environment:** [hardware/software/model]  
**Expected result:** [measurable prediction]  
**Observed result:** [actual data]  
**Evidence:** [commit, logs, raw result files, test names]  
**Limitations:** [what this does not prove]  
**Decision:** [continue, revise, or reject]  
**Next action:** [one exact task]

### Final report language

Use precise statements such as:

- “The scalar quantizer identity was independently reproduced under the stated Gaussian assumption.”
- “The packed CPU kernel passed equivalence tests against the reference implementation.”
- “One real transformer block was evaluated; full-model inference has not yet been demonstrated.”
- “A complete 10.7B parameter model generated locally on [exact device] for [duration], with [measured throughput] and [measured memory use].”

Do not use statements such as “the problem is solved,” “cycle-accurate,” “production-ready,” “mathematically proven,” or “works on phones” unless the evidence directly supports that exact description.

---

## 14. Immediate First Tasks

Start with these tasks, in this order:

1. **Inventory and inspect** the original HRGE research report and every supplied code block/file. Preserve an untouched copy.
2. **Create the claim-evidence matrix.** List each headline claim: 2.24 bits/parameter storage, 1.54 bits/parameter active traffic, 0.32-bit Anchor Core, 45% quiescent tiles, 7.1x KV reduction, laptop throughput projections, mobile power/thermal claims, and speculative decoding gains. Assign each a status and the exact evidence required.
3. **Audit the current prototype.** Find compile errors, layout mismatches, incorrect accounting, incomplete paths, missing tests, and inconsistencies between Python, C++, and Metal.
4. **Recompute the storage budget from actual data structures.** Compare claimed packed sizes with the actual Python arrays and proposed packed binary format. Produce a byte-accurate table for one representative layer and a projected full-model inventory clearly labelled as a projection.
5. **Independently verify the quantizer equations.** Write a small independent numerical script for Lloyd-Max levels, thresholds, MSE, and one-bit fallback. Keep exact algebra separate from assumptions about transformed residual distributions.
6. **Build a minimal correct packed sign-plane prototype.** Test pack/unpack and dot products against a scalar reference over random and adversarial values.
7. **Validate one real pretrained transformer layer.** Use actual weights and calibration activations. Compare output error and data movement against conventional quantization baselines.
8. **Only then** decide whether to continue with full transformer integration and 10B+ conversion.

The first report back to the project owner must contain:

- a concise assessment of the supplied research;
- the claim-evidence matrix;
- a list of concrete code defects;
- the mathematical claims that survived independent verification;
- the first reproducible test results;
- the next exact engineering task.

---

## 15. Project Principle

**The objective is not to prove HRGE right. The objective is to discover whether HRGE can actually make a genuine 10B+ model run locally on consumer hardware.**

If it works, prove it with reproducible code and physical measurements. If it partly works, isolate the part that works. If it fails, explain exactly why and use the evidence to design the next approach.

No invented breakthroughs. No benchmark theatre. No declaring victory before the model generates its first locally produced token.

**Build → Test → Measure → Audit → Improve.**
