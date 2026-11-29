# Holographic Residual-Guided Execution

This repository is the working research environment for **PROJECT ZERO LIMIT**, an evidence-first program investigating whether Holographic Residual-Guided Execution (HRGE) can enable local inference with a genuine 10B+ parameter language model on consumer hardware.

## Mission

Determine whether HRGE can produce a correct, efficient, and reproducible local inference system. The project distinguishes two acceptance levels:

- **Level A — End-to-end feasibility:** a complete 10B+ pretrained model loads and generates locally on a named physical device.
- **Level B — Practical usability:** sustained interactive performance, acceptable quality, memory limits, and thermal behavior are demonstrated against thresholds frozen before the full-model run.

No end-to-end breakthrough or Level A/Level B success has been demonstrated at this stage.

## Project status

HRGE is a **research candidate**, not a validated runtime or production system. Claims in the handoff must be treated as hypotheses until independently reproduced and tested with real weights and physical hardware.

See [`PROJECT_ZERO_LIMIT_HRGE_AGENT_HANDOFF.md`](PROJECT_ZERO_LIMIT_HRGE_AGENT_HANDOFF.md) for the complete research directive, engineering roadmap, acceptance gates, audit requirements, and reporting protocol.

## Research tracks

- **HRGE-Aero:** heterogeneous laptop execution across GPU and system RAM.
- **HRGE-Pulse:** proposed unified-memory execution for a named mobile device.

Mobile work begins only after the CPU reference, packed representation, and laptop-track evidence are established.

## Core workstreams

1. Audit existing claims and preserve original artifacts.
2. Independently verify the Anchor, Walsh-Hadamard, sign-plane, and KV-cache mathematics.
3. Build a correctness-first reference implementation.
4. Evaluate real pretrained tensors and real transformer blocks.
5. Implement genuine packed storage and native CPU/GPU kernels.
6. Integrate a complete small-model architecture.
7. Convert and run a genuine 10B+ model locally.
8. Benchmark quality, memory, bandwidth, performance, and thermal behavior.

## Required discipline

- Synthetic matrices are not evidence of full-model inference.
- File sizes and runtime memory must be measured separately.
- HRGE must be compared with original and conventional quantized baselines.
- Quality loss, failed experiments, negative results, and limitations must be documented.
- Model weights should not be committed unless redistribution is explicitly permitted.
- External downloads or uploads require inspection and owner authorization.

## Repository layout

The handoff defines a persistent workspace covering planning, research, mathematics, format specifications, implementations, conversion manifests, experiments, tests, reports, and releases. Additional structure may be added when technically justified.

## Getting started

This repository currently provides the autonomous research and engineering directive. Implementation work should follow the directive in order, beginning with source inventory and the claim-evidence matrix.

The immediate sequence is:

1. Read `PROJECT_ZERO_LIMIT_HRGE_AGENT_HANDOFF.md`.
2. Inventory supplied artifacts and establish a baseline.
3. Create `CLAIM_EVIDENCE_MATRIX.md` and `NEXT_ACTION.md`.
4. Audit the mathematics and prototype implementation.
5. Add only the smallest executable tests needed to validate or reject the next hypothesis.

## Success standard

Success means measured, reproducible evidence on a complete genuine 10B+ pretrained model. Until then, every result must be labelled precisely as *analytically derived*, *independently reproduced*, *synthetically tested*, *tested on real model weights*, *tested on a complete model*, or *measured on physical target hardware*.
