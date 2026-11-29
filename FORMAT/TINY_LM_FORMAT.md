# TinyLM experiment checkpoint format (v1)

Experimental CPU-reference format, not HRGE model interchange. All integers are unsigned and little-endian. All persisted real numbers are IEEE binary32 little-endian; the scalar Python inference arithmetic uses binary64. No alignment, checksums, or compression beyond the declared encodings. Use only locally produced/trusted files.

## Checkpoint

- Header `<4sIIII`: magic (`HMD1` dense or `HMP1` packed), context length `C`, embedding width `E`, hidden width `H`, UTF-8 vocabulary byte length. Then the vocabulary string in token ID order. ID 0 is U+FFFD (unknown).
- If `V` is the vocabulary size in code points, the floating arrays are embeddings `[V,E]` in row-major order, hidden bias `[H]`, and head bias `[V]`.
- Then the two matrices with shapes `[H,C*E]` and `[V,H]`. `HMD1` stores row-major floats. `HMP1` prefixes each matrix with a `u32` byte length; each payload is a framed `HPL1` or `I4L1` matrix. There is no dense matrix fallback in `HMP1`.

## Two-plane matrix (`HPL1`)

1. Header `<4sIIIIBQ`: `HPL1`, rows `m`, columns `n`, block size `B` (power of two), actual anchor rank `r`, rotate flag (0/1), SplitMix64 seed. 29 bytes.
2. For each of `r` components, write `u_j` (`m` floats) then `v_j` (`n` floats). The anchor is `Σ_j u_j v_j^T`. Conversion currently uses unweighted power iteration and deflation, not activation-calibrated SVD.
3. For each row in order, for each successive group of `B` input columns, write float32 scale `alpha`, then LSB-first planes 1 and 2 of `ceil(B/8)` bytes each. See [raw sign plane conventions](FORMAT_SPEC.md). The final group is zero-padded **before** any transform. Scale zero represents an all-zero reconstruction; its plane bytes may be ignored. Other scales use `0.981598822 * RMS` of the padded transformed (or untransformed) residual, rounded to float32 before nearest-level assignment; fixed `gamma = 0.538732092`.

With rotation enabled let `D` be the diagonal SplitMix64 signs (same `B` signs per block of one matrix), `H_B` the orthonormal Sylvester Hadamard matrix, and `T = H_B D`. For each padded residual row block `w` expressed as a column and padded input block `x`, the converter quantizes `T w` and the runtime dots the decoded codes with `T x`. This equals the dot of the explicit reconstructed block `D H_B decoded` with `x`, because `T^T T = I`. It is **not** necessarily the dot with `w`, due to quantization. With rotation disabled, `T = I`. Anchor evaluation uses the original unpadded input, `Σ_j u_j (v_j^T x)`. Both planes are always enabled; no tile routing or KV cache.

Matrix byte count: `29 + 4*r*(m+n) + m*ceil(n/B)*(4 + 2*ceil(B/8))`, including tail padding, excluding its outer 4-byte length. The loader reads anchor factors and splitmix signs into Python objects; runtime reads residual planes in place without dense residual reconstruction. Disk bytes do not measure Python heap, peak RAM, or hardware traffic.

## Symmetric groupwise INT4 control (`I4L1`)

Header `<4sIII`: `I4L1`, rows, columns, positive even group size. For each group of each row in the same row-major order: float32 `s = max(abs(w))/7`, then signed two's-complement nibbles (even position in low nibble), with padded tail nibbles set to zero. Encoder uses `clip(round(w/s), -7, 7)` with ties to even and the persisted scale. Reconstruct each weight as `s*q`; all-zero groups have `s=0` and zero codes. No rotation or anchor. Matrix bytes: `16 + m*ceil(n/group)*(4 + group/2)` excluding its outer 4-byte length.
