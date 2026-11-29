"""Conventional symmetric groupwise INT4 control for the tiny-model experiment."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import struct

from .packed_linear import F32

HEADER = struct.Struct("<4sIII")  # magic, rows, cols, group size


@dataclass(frozen=True)
class Int4Linear:
    data: bytes
    rows: int = field(init=False)
    cols: int = field(init=False)
    group: int = field(init=False)

    def __post_init__(self):
        if len(self.data) < HEADER.size:
            raise ValueError("truncated INT4 layer header")
        magic, rows, cols, group = HEADER.unpack_from(self.data)
        if magic != b"I4L1" or min(rows, cols, group) < 1 or group % 2:
            raise ValueError("invalid INT4 layer header")
        stride = 4 + group // 2
        if len(self.data) != HEADER.size + rows * ((cols + group - 1) // group) * stride:
            raise ValueError("INT4 layer byte length mismatch")
        for offset in range(HEADER.size, len(self.data), stride):
            scale = F32.unpack_from(self.data, offset)[0]
            if not math.isfinite(scale) or scale < 0:
                raise ValueError("invalid INT4 scale")
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "cols", cols)
        object.__setattr__(self, "group", group)

    @classmethod
    def encode(cls, weights, *, group=16):
        rows = len(weights)
        cols = len(weights[0]) if rows else 0
        if min(rows, cols, group) < 1 or group % 2:
            raise ValueError("require a nonempty matrix and a positive even group size")
        result = bytearray(HEADER.pack(b"I4L1", rows, cols, group))
        for row in weights:
            if len(row) != cols or not all(map(math.isfinite, row)):
                raise ValueError("weights must form a finite rectangular matrix")
            for start in range(0, cols, group):
                part = row[start:start + group]
                scale_bytes = F32.pack(max(map(abs, part)) / 7)
                result.extend(scale_bytes)
                scale = F32.unpack(scale_bytes)[0]
                nibbles = [max(-7, min(7, round(w / scale))) & 15 for w in part] if scale else []
                nibbles.extend([0] * (group - len(nibbles)))
                result.extend(a | (b << 4) for a, b in zip(nibbles[::2], nibbles[1::2]))
        return cls(bytes(result))

    def matvec(self, x):
        if len(x) != self.cols:
            raise ValueError("INT4 layer input width mismatch")
        offset = HEADER.size
        out = []
        for _ in range(self.rows):
            total = 0.0
            for start in range(0, self.cols, self.group):
                scale = F32.unpack_from(self.data, offset)[0]
                offset += 4
                accum = 0.0
                for j in range(min(self.group, self.cols - start)):
                    nibble = (self.data[offset + j // 2] >> (4 * (j % 2))) & 15
                    accum += (nibble if nibble < 8 else nibble - 16) * x[start + j]
                total += scale * accum
                offset += self.group // 2
            out.append(total)
        return out
