# Mathematical audit: first-pass results

**Scope:** only simple reference primitives and the scalar symmetric Gaussian Lloyd–Max codebook. No real pretrained weights/activations were evaluated. Results are analytic identities plus independent numerical checks, not model-quality or hardware evidence.

## Orthonormal Walsh–Hadamard transform

For power-of-two `n`, the Sylvester Hadamard matrix `H_n` has entries ±1 and satisfies `H_n^T H_n=n I`; it is symmetric, so `H_n^2=n I`. The implementation runs the unnormalized butterfly and scales once by `1/sqrt(n)`. Consequently the normalized operator is symmetric, orthogonal and self-inverse. `fwht(fwht(x))≈x`, norm preservation and invalid-size rejection pass tests. It rejects non-power-of-two sizes rather than silently padding. No randomized-sign or block-matrix residual identity has yet been tested.

## Two-plane four-level mapping

With `alpha>0`, `0<gamma<1`, the code pairs yield levels in ascending order:

`(-1,-1) -> -alpha(1+gamma)`; `(-1,+1) -> -alpha(1-gamma)`; `(+1,-1) -> alpha(1-gamma)`; `(+1,+1) -> alpha(1+gamma)`.

This is exact scalar algebra. The nearest-level encoder is not the Lloyd–Max derivation and its scales must be fitted for the actual value distribution. Pack/decode and packed-plane dot identity pass unit tests.

## Independent Gaussian Lloyd–Max calculation

`MATHEMATICS/verification/gaussian_lloyd_max.py` uses only Python `math`, composite Simpson quadrature and the Lloyd centroid / midpoint-boundary iteration. For standard-normal input, four symmetric levels with boundaries `{-t,0,t}` converge numerically to:

- inner magnitude `L1 = 0.452780035 sigma`;
- outer magnitude `L2 = 1.510417608 sigma`;
- positive threshold `t = 0.981598822 sigma`;
- MSE `0.117481848 sigma^2` (integral truncated to [-10,10], tail negligible at displayed precision);
- `alpha=(L1+L2)/2 = 0.981598822 sigma`;
- `gamma=(L2-L1)/(L2+L1) = 0.538732092`.

This reproduces the handoff's rounded Gaussian constants (with slightly different rounding). The one-bit symmetric Lloyd level is `E[|X|]=sqrt(2/pi)=0.797884561 sigma`, and the relative coefficient is `0.812841808 * alpha`, matching the stated fallback ratio. Unit test uses a 20,000-interval Simpson integration; standalone command uses 200,000 intervals.

The result is conditional on standard Gaussian scalar inputs and the chosen symmetric codebook. It does **not** establish that trained model residuals are Gaussian, that per-block estimates are accurate, or that quantization retains network quality. Lloyd-Max stationarity is a local optimality condition; no exhaustive global search over all nonsymmetric codebooks is claimed.

## Unresolved derivations

Activation-weighted low-rank factor orientation and scaling; residual transform order; padded/block transform layout; real residual distributions; tile score and output-error bounds; full KV key/value attention; complete serialized storage and token traffic. See `HYPOTHESES.md` and `NEXT_ACTION.md`.
