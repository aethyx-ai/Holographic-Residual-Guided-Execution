import math
import random
import struct
import unittest

from IMPLEMENTATION.reference.hrge_reference import splitmix64_signs
from IMPLEMENTATION.reference.packed_linear import GAMMA, HEADER, PackedLinear


class PackedLinearTests(unittest.TestCase):
    def test_matches_explicit_reconstruction_with_tail_padding(self):
        rng = random.Random(144)
        rows, cols, block, seed = 4, 13, 8, 92
        weights = [[rng.uniform(-1, 1) for _ in range(cols)] for _ in range(rows)]
        values = [rng.uniform(-2, 2) for _ in range(cols)]
        for rank in (0, 2):
            for rotate in (False, True):
                with self.subTest(rank=rank, rotate=rotate):
                    packed = PackedLinear.encode(weights, rank=rank, block=block, seed=seed, rotate=rotate)
                    matrix = [[0.0] * cols for _ in range(rows)]
                    pos = HEADER.size
                    for _ in range(rank):
                        factors = struct.unpack_from(f"<{rows + cols}f", packed.data, pos)
                        pos += 4 * (rows + cols)
                        for i in range(rows):
                            for j in range(cols):
                                matrix[i][j] += factors[i] * factors[rows + j]
                    signs = splitmix64_signs(block, seed)
                    for row in matrix:
                        for base in range(0, cols, block):
                            scale, s1, s2 = struct.unpack_from("<fBB", packed.data, pos)
                            pos += 6
                            decoded = [scale * ((2 * (s1 >> j & 1) - 1) + GAMMA * (2 * (s2 >> j & 1) - 1))
                                       for j in range(block)]
                            for j in range(min(block, cols - base)):
                                # Explicit D H matrix product (not the converter's butterfly).
                                row[base + j] += (signs[j] * sum((-1) ** ((k & j).bit_count()) * d
                                                                 for k, d in enumerate(decoded)) / math.sqrt(block)
                                                  if rotate else decoded[j])
                    self.assertEqual(pos, len(packed.data))
                    reloaded = PackedLinear(packed.data)
                    for y, row in zip(reloaded.matvec(values), matrix):
                        self.assertAlmostEqual(y, sum(w * x for w, x in zip(row, values)), delta=1e-12)

    def test_rank_one_and_zero_matrix(self):
        weights = [[1, -2, 3], [-3, 6, -9]]
        x = [0.3, 1.2, -0.7]
        packed = PackedLinear.encode(weights, rank=1, block=4)
        for got, expected in zip(packed.matvec(x), [-4.2, 12.6]):
            self.assertAlmostEqual(got, expected, delta=2e-6)
        zeros = PackedLinear.encode([[0.0] * 3] * 2, rank=2, block=4)
        self.assertEqual(zeros.matvec(x), [0.0, 0.0])
        self.assertEqual(len(zeros.data), HEADER.size + 2 * 6)  # no unnecessary factors

    def test_bad_input_and_payload(self):
        for weights, options in [([], {}), ([[1], [2, 3]], {}), ([[math.inf]], {}),
                                 ([[1]], {"block": 3}), ([[1]], {"rank": 2})]:
            with self.subTest(weights=weights, options=options), self.assertRaises(ValueError):
                PackedLinear.encode(weights, **({"rank": 0} | options))
        packed = PackedLinear.encode([[2.0]], rank=0, block=8)
        with self.assertRaises(ValueError):
            packed.matvec([1, 2])
        bad_scale = packed.data[:HEADER.size] + struct.pack("<f", -1.0) + packed.data[HEADER.size + 4:]
        for invalid in (b"", packed.data[:-1], packed.data + b"\0", bad_scale):
            with self.assertRaises(ValueError):
                PackedLinear(invalid)
