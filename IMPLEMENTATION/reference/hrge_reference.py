"""Small, dependency-free HRGE mathematical reference primitives.

This module is deliberately scalar and correctness-oriented; it is not a fast
inference backend. The packed format uses LSB-first bits within each byte and
row-major flattening for matrices.
"""
from __future__ import annotations

import math
from collections.abc import Sequence


def fwht(values: Sequence[float]) -> list[float]:
    """Apply the orthonormal Walsh-Hadamard transform to a power-of-two vector.

    The unnormalized butterfly is symmetric and squares to n*I. Scaling by
    1/sqrt(n) therefore makes this transform its own inverse.
    """
    n = len(values)
    if n == 0 or n & (n - 1):
        raise ValueError("FWHT length must be a non-zero power of two")
    out = [float(x) for x in values]
    span = 1
    while span < n:
        step = span * 2
        for base in range(0, n, step):
            for j in range(base, base + span):
                a, b = out[j], out[j + span]
                out[j], out[j + span] = a + b, a - b
        span = step
    scale = 1.0 / math.sqrt(n)
    return [x * scale for x in out]


def splitmix64_signs(count: int, seed: int) -> list[int]:
    """Cross-language deterministic +/-1 signs using SplitMix64 modulo 2^64."""
    if count < 0:
        raise ValueError("count must be non-negative")
    mask = (1 << 64) - 1
    state = seed & mask
    signs: list[int] = []
    for _ in range(count):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z ^= z >> 31
        signs.append(1 if z & 1 else -1)
    return signs


def pack_bits(bits: Sequence[int]) -> bytes:
    """Pack binary values (0/1) LSB-first; trailing unused bits are zero."""
    packed = bytearray((len(bits) + 7) // 8)
    for i, bit in enumerate(bits):
        if bit not in (0, 1):
            raise ValueError(f"bit {i} is not 0 or 1")
        packed[i >> 3] |= bit << (i & 7)
    return bytes(packed)


def unpack_bits(data: bytes, count: int) -> list[int]:
    """Unpack `count` LSB-first bits, rejecting insufficient or extra bytes."""
    if count < 0 or len(data) != (count + 7) // 8:
        raise ValueError("packed byte length does not match bit count")
    return [(data[i >> 3] >> (i & 7)) & 1 for i in range(count)]


def pack_signs(signs: Sequence[int]) -> bytes:
    """Pack -1/+1 signs, mapping -1 -> 0 and +1 -> 1."""
    if any(sign not in (-1, 1) for sign in signs):
        raise ValueError("signs must contain only -1 or +1")
    return pack_bits([int(sign == 1) for sign in signs])


def unpack_signs(data: bytes, count: int) -> list[int]:
    return [2 * bit - 1 for bit in unpack_bits(data, count)]


def packed_sign_dot(data: bytes | memoryview, count: int, values: Sequence[float]) -> float:
    """Dot packed signs with values without materializing a sign array."""
    if len(values) != count:
        raise ValueError("value count mismatch")
    if len(data) != (count + 7) // 8:
        raise ValueError("packed byte length does not match bit count")
    total = 0.0
    for i, value in enumerate(values):
        sign = 1 if (data[i >> 3] >> (i & 7)) & 1 else -1
        total += sign * value
    return total


def signplane_levels(alpha: float, gamma: float) -> tuple[float, ...]:
    """Return ascending levels encoded by alpha*(s1 + gamma*s2)."""
    if not math.isfinite(alpha) or not math.isfinite(gamma) or alpha <= 0 or not 0 < gamma < 1:
        raise ValueError("require finite alpha > 0 and 0 < gamma < 1")
    return tuple(sorted((-alpha * (1 + gamma), -alpha * (1 - gamma),
                         alpha * (1 - gamma), alpha * (1 + gamma))))


def encode_signplanes(values: Sequence[float], alpha: float, gamma: float) -> tuple[bytes, bytes]:
    """Nearest-level four-state quantization into two genuinely packed planes.

    Ties are resolved by the first level in ascending order, making encoding
    deterministic. The tuple returned contains plane1 then plane2 bytes.
    """
    levels = signplane_levels(alpha, gamma)
    code_signs = ((-1, -1), (-1, 1), (1, -1), (1, 1))
    plane1: list[int] = []
    plane2: list[int] = []
    for value in values:
        if not math.isfinite(value):
            raise ValueError("values must be finite")
        idx = min(range(4), key=lambda k: abs(value - levels[k]))
        s1, s2 = code_signs[idx]
        plane1.append(s1)
        plane2.append(s2)
    return pack_signs(plane1), pack_signs(plane2)


def decode_signplanes(plane1: bytes, plane2: bytes, count: int,
                      alpha: float, gamma: float) -> list[float]:
    """Decode two packed planes using the exact declared scalar mapping."""
    s1 = unpack_signs(plane1, count)
    s2 = unpack_signs(plane2, count)
    return [alpha * (a + gamma * b) for a, b in zip(s1, s2)]


def signplane_dot(plane1: bytes | memoryview, plane2: bytes | memoryview,
                  values: Sequence[float], alpha: float, gamma: float) -> float:
    """Compute dot(x, decoded planes) without unpacking either whole plane."""
    n = len(values)
    return alpha * (packed_sign_dot(plane1, n, values)
                    + gamma * packed_sign_dot(plane2, n, values))
