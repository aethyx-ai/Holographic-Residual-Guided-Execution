"""Packed, always-on two-plane linear layer for small CPU experiments."""
from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field

from .hrge_reference import encode_signplanes, fwht, signplane_dot, splitmix64_signs

# Independently reproduced standard-normal Lloyd–Max constants. Scaling by
# block RMS is a heuristic, not a fit of a Gaussian to the trained weights.
GAMMA = 0.538732092
ALPHA_PER_RMS = 0.981598822
HEADER = struct.Struct("<4sIIIIBQ")  # magic, rows, cols, block, rank, rotate, seed
F32 = struct.Struct("<f")


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _rotate(padded_block, signs):
    return fwht([x * s for x, s in zip(padded_block, signs)]) if signs else padded_block


def _anchor(weights, rank):
    """Unweighted rank-k approximation by power iteration and deflation.

    Returns latent-major columns u_i and v_i and the remaining residual.
    This small-matrix heuristic is not a guaranteed truncated SVD.
    """
    residual = [list(row) for row in weights]
    factors = []
    for _ in range(rank):
        v = max(residual, key=lambda row: dot(row, row))
        n = math.sqrt(dot(v, v))
        if not n:
            break
        v = [x / n for x in v]
        for _ in range(24):
            u = [dot(row, v) for row in residual]
            z = [dot(u, col) for col in zip(*residual)]
            n = math.sqrt(dot(z, z))
            if not n:
                break
            v = [x / n for x in z]
        # Subtract exactly the factors that will be persisted as float32.
        u = [F32.unpack(F32.pack(dot(row, v)))[0] for row in residual]
        v = [F32.unpack(F32.pack(x))[0] for x in v]
        factors.append((u, v))
        residual = [[w - a * b for w, b in zip(row, v)] for row, a in zip(residual, u)]
    return factors, residual


def _check_shape(rows, cols, block, rank):
    if rows < 1 or cols < 1 or block < 1 or block & (block - 1):
        raise ValueError("require nonempty matrix and power-of-two block size")
    if not 0 <= rank <= min(rows, cols):
        raise ValueError("rank outside matrix dimensions")


@dataclass(frozen=True)
class PackedLinear:
    """A framed packed matrix with no dense matrix retained or decoded at runtime."""
    data: bytes
    rows: int = field(init=False)
    cols: int = field(init=False)
    block: int = field(init=False)
    _factors: tuple = field(init=False, repr=False)
    _signs: tuple = field(init=False, repr=False)
    _offset: int = field(init=False, repr=False)

    def __post_init__(self):
        if len(self.data) < HEADER.size:
            raise ValueError("truncated packed layer header")
        magic, rows, cols, block, rank, rotate, seed = HEADER.unpack_from(self.data)
        if magic != b"HPL1" or rotate not in (0, 1):
            raise ValueError("unsupported packed layer header")
        _check_shape(rows, cols, block, rank)
        chunks = (cols + block - 1) // block
        stride = F32.size + 2 * ((block + 7) // 8)
        offset = HEADER.size + F32.size * rank * (rows + cols)
        if len(self.data) != offset + rows * chunks * stride:
            raise ValueError("packed layer byte length mismatch")
        pos = HEADER.size
        factors = []
        for _ in range(rank):
            u = struct.unpack_from(f"<{rows}f", self.data, pos)
            pos += F32.size * rows
            v = struct.unpack_from(f"<{cols}f", self.data, pos)
            pos += F32.size * cols
            if not all(map(math.isfinite, u + v)):
                raise ValueError("non-finite anchor factor")
            factors.append((u, v))
        for pos in range(offset, len(self.data), stride):
            alpha = F32.unpack_from(self.data, pos)[0]
            if not math.isfinite(alpha) or alpha < 0:
                raise ValueError("invalid packed block scale")
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "cols", cols)
        object.__setattr__(self, "block", block)
        object.__setattr__(self, "_factors", tuple(factors))
        object.__setattr__(self, "_signs", tuple(splitmix64_signs(block, seed)) if rotate else ())
        object.__setattr__(self, "_offset", offset)

    @classmethod
    def encode(cls, weights, *, block=16, rank=2, rotate=True, seed=42):
        rows = len(weights)
        cols = len(weights[0]) if rows else 0
        _check_shape(rows, cols, block, rank)
        if any(len(row) != cols or not all(map(math.isfinite, row)) for row in weights):
            raise ValueError("weights must form a finite rectangular matrix")
        factors, residual = _anchor(weights, rank)
        seed %= 1 << 64
        payload = bytearray(HEADER.pack(b"HPL1", rows, cols, block, len(factors), rotate, seed))
        for u, v in factors:
            payload.extend(struct.pack(f"<{rows + cols}f", *(u + v)))
        signs = splitmix64_signs(block, seed) if rotate else ()
        for row in residual:
            for start in range(0, cols, block):
                part = row[start:start + block]
                x = _rotate(part + [0.0] * (block - len(part)), signs)
                scale_bytes = F32.pack(ALPHA_PER_RMS * math.sqrt(dot(x, x) / block))
                alpha = F32.unpack(scale_bytes)[0]
                payload.extend(scale_bytes)
                if alpha:
                    for plane in encode_signplanes(x, alpha, GAMMA):
                        payload.extend(plane)
                else:
                    payload.extend(bytes(2 * ((block + 7) // 8)))
        return cls(bytes(payload))

    def matvec(self, values: Sequence[float]) -> list[float]:
        if len(values) != self.cols:
            raise ValueError("packed layer input width mismatch")
        block = self.block
        chunks = []
        for start in range(0, self.cols, block):
            part = list(values[start:start + block])
            chunks.append(_rotate(part + [0.0] * (block - len(part)), self._signs))
        out = [0.0] * self.rows
        for u, v in self._factors:
            latent = dot(v, values)
            for i, a in enumerate(u):
                out[i] += a * latent
        plane_bytes = (block + 7) // 8
        pos = self._offset
        data = memoryview(self.data)
        for i in range(self.rows):
            for chunk in chunks:
                alpha = F32.unpack_from(data, pos)[0]
                start = pos + F32.size
                middle = start + plane_bytes
                pos = middle + plane_bytes
                if alpha:
                    out[i] += signplane_dot(data[start:middle], data[middle:pos], chunk, alpha, GAMMA)
        return out
