# Raw sign-plane primitive format (not a model container)

**Status:** testable primitive convention; not versioned model interchange format and not suitable as a claim of total model storage.

## Bitstream

- Logical order: sequence index `i` maps to byte `i // 8`, bit position `i % 8` (least-significant-bit first).
- Sign mapping: bit 0 means `-1`; bit 1 means `+1`.
- Payload size per plane containing `N` signs: `ceil(N/8)` bytes.
- Unused high bits of the final partial byte are zero when produced by `pack_bits`; decoder ignores them.
- Two planes therefore require `2*ceil(N/8)` payload bytes for N values. For N divisible by 8 this is 2 bits/value exactly; for nonmultiples, padding increases the effective rate.
- This count excludes alpha/gamma/scales, dimensions, row/block metadata, headers, alignment, anchor factors, other model tensors, KV, and temporary/runtime memory.
- Python `bytes` are the serialized payload bytes. No array of one byte per sign is stored by these packing functions; the scalar dot consumer reads individual bits, not expanded whole-plane arrays.

## Four-level values

For `alpha > 0` and `0 < gamma < 1`, the code pair `(s1,s2)` decodes to `alpha*(s1+gamma*s2)`. Ascending values and pairs:

| Level | `(s1,s2)` |
|---|---|
| `-alpha*(1+gamma)` | `(-1,-1)` |
| `-alpha*(1-gamma)` | `(-1,+1)` |
| `+alpha*(1-gamma)` | `(+1,-1)` |
| `+alpha*(1+gamma)` | `(+1,+1)` |

Encoder picks nearest level; ties choose first in this ascending table. `alpha` and `gamma` are caller-supplied scalars and are not persisted by this primitive. The encoder is nearest-codebook assignment, not Lloyd-Max fitting.

## Implementation / tests

- Reference: `IMPLEMENTATION/reference/hrge_reference.py`
- Tests: `TESTS/unit/test_hrge_reference.py`
- This primitive has no container schema. See [the separate TinyLM smoke format](TINY_LM_FORMAT.md) for one experimental row/block layout, not a general model interchange format.
