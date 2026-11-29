import math
import random
import unittest

from MATHEMATICS.verification.gaussian_lloyd_max import fit_four_level_standard_normal
from IMPLEMENTATION.reference.hrge_reference import (
    decode_signplanes,
    encode_signplanes,
    fwht,
    pack_bits,
    pack_signs,
    packed_sign_dot,
    signplane_dot,
    splitmix64_signs,
    unpack_bits,
    unpack_signs,
)


class PackedPlaneTests(unittest.TestCase):
    def test_bit_order_and_partial_byte(self):
        bits = [1, 0, 1, 1, 0, 0, 0, 1, 1]
        encoded = pack_bits(bits)
        self.assertEqual(encoded, bytes((0b10001101, 0b00000001)))
        self.assertEqual(unpack_bits(encoded, len(bits)), bits)

    def test_empty_and_invalid_lengths(self):
        self.assertEqual(pack_bits([]), b"")
        self.assertEqual(unpack_bits(b"", 0), [])
        with self.assertRaises(ValueError):
            unpack_bits(b"\0", 0)
        with self.assertRaises(ValueError):
            pack_bits([2])

    def test_random_sign_roundtrip_and_dot_without_expansion(self):
        rng = random.Random(410)
        for n in range(0, 100):
            signs = [rng.choice((-1, 1)) for _ in range(n)]
            x = [rng.uniform(-3, 3) for _ in range(n)]
            data = pack_signs(signs)
            self.assertEqual(unpack_signs(data, n), signs)
            expected = sum(a * b for a, b in zip(signs, x))
            self.assertAlmostEqual(packed_sign_dot(data, n, x), expected, places=12)
            self.assertEqual(len(data), (n + 7) // 8)

    def test_signplane_reconstructs_each_of_four_exact_levels(self):
        alpha, gamma = 0.73, 0.41
        inputs = [alpha * (s1 + gamma * s2)
                  for s1, s2 in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
        first, second = encode_signplanes(inputs, alpha, gamma)
        decoded = decode_signplanes(first, second, len(inputs), alpha, gamma)
        self.assertEqual(decoded, inputs)
        x = [0.1, -0.2, 0.7, 1.3]
        self.assertAlmostEqual(signplane_dot(first, second, x, alpha, gamma),
                               sum(a * b for a, b in zip(inputs, x)), places=12)

    def test_invalid_quantizer_parameters(self):
        for alpha, gamma in ((0, .5), (1, 0), (1, 1), (float("nan"), .5)):
            with self.assertRaises(ValueError):
                encode_signplanes([1], alpha, gamma)


class GaussianQuantizerTests(unittest.TestCase):
    def test_independent_simpson_lloyd_max_reproduces_reference_values(self):
        inner, outer, threshold, mse = fit_four_level_standard_normal(intervals=20_000)
        self.assertAlmostEqual(inner, 0.452780, places=5)
        self.assertAlmostEqual(outer, 1.510418, places=5)
        self.assertAlmostEqual(threshold, 0.981599, places=5)
        self.assertAlmostEqual(mse, 0.117482, places=5)
        alpha = (inner + outer) / 2
        gamma = (outer - inner) / (outer + inner)
        self.assertAlmostEqual(alpha, 0.981599, places=5)
        self.assertAlmostEqual(gamma, 0.538732, places=5)
        self.assertAlmostEqual(math.sqrt(2 / math.pi) / alpha, 0.812842, places=5)


class TransformTests(unittest.TestCase):
    def test_orthonormal_transform_is_its_own_inverse(self):
        rng = random.Random(73)
        for n in (1, 2, 4, 8, 64, 128):
            vector = [rng.uniform(-10, 10) for _ in range(n)]
            actual = fwht(fwht(vector))
            for got, expected in zip(actual, vector):
                self.assertAlmostEqual(got, expected, places=12)

    def test_fwht_preserves_norm_and_rejects_non_power_of_two(self):
        vector = [1.0, -2.0, 3.0, -4.0]
        transformed = fwht(vector)
        self.assertAlmostEqual(sum(x*x for x in transformed), sum(x*x for x in vector))
        for bad in ([], [1, 2, 3]):
            with self.assertRaises(ValueError):
                fwht(bad)

    def test_splitmix_signs_repeat_exactly(self):
        self.assertEqual(splitmix64_signs(16, 0),
                         [1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1])
        self.assertEqual(splitmix64_signs(512, 0x123456789ABCDEF0),
                         splitmix64_signs(512, 0x123456789ABCDEF0))
        self.assertNotEqual(splitmix64_signs(32, 1), splitmix64_signs(32, 2))
        self.assertEqual(set(splitmix64_signs(100, -1)), {-1, 1})
        with self.assertRaises(ValueError):
            splitmix64_signs(-1, 0)


if __name__ == "__main__":
    unittest.main()
