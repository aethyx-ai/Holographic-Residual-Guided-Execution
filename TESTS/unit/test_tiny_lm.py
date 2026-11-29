import math
import unittest

from EXPERIMENTS.prototypes.tiny_lm_smoke import measure
from IMPLEMENTATION.reference.int4_linear import Int4Linear
from IMPLEMENTATION.reference.packed_linear import PackedLinear
from IMPLEMENTATION.reference.tiny_lm import TinyLM, log_softmax, split_text


class TinyLMTests(unittest.TestCase):
    def test_training_gradient_matches_finite_difference(self):
        model = TinyLM.init("abc", 73, context=3, width=2, hidden=4)
        ids, target = [1, 2, 1], 3  # repeated token accumulates two gradients
        entries = [(model.embeddings[1], 0), (model.hidden[0], 4), (model.hidden_bias, 0),
                   (model.head[3], 1), (model.head_bias, 3)]
        numerical = []
        eps = 1e-5
        for row, index in entries:
            w = row[index]
            row[index] = w + eps
            plus = -log_softmax(model.forward(ids)[2])[target]
            row[index] = w - eps
            minus = -log_softmax(model.forward(ids)[2])[target]
            row[index] = w
            numerical.append((w, (plus - minus) / (2 * eps)))
        lr = 0.025
        model.train_step(ids, target, lr)
        for (row, index), (before, derivative) in zip(entries, numerical):
            self.assertAlmostEqual((before - row[index]) / lr, derivative, delta=1e-8)

    def test_training_scoring_and_packed_checkpoint_generation(self):
        text = " ABBA\nABBA " * 100
        train, test = split_text(text)
        model = TinyLM.init(train, 99, context=4, width=2, hidden=8)
        baseline = measure(model, model, test)["nll_nats_per_char"]
        ids = model.tokenize(train)
        for i in range(model.context, len(ids)):
            model.train_step(ids[i-model.context:i], ids[i], 0.04)
        dense = TinyLM.from_bytes(model.to_bytes())
        packed = dense.pack(block=8, rank=0, rotate=True, seed=56)
        encoded = packed.to_bytes()
        replay = TinyLM.from_bytes(encoded)
        self.assertIsInstance(replay.hidden, PackedLinear)
        self.assertIsInstance(replay.head, PackedLinear)
        self.assertEqual(replay.to_bytes(), encoded)
        self.assertEqual(dense.parameters, replay.parameters)
        self.assertEqual(replay.forward(ids[:4]), packed.forward(ids[:4]))
        results = measure(dense, replay, test)
        self.assertLess(results["nll_nats_per_char"], baseline)
        self.assertTrue(math.isfinite(results["mean_kl_from_reference"]))
        self.assertEqual(results["targets"], len(test) - model.context)
        completion = replay.generate("abba", 10, seed=65, temperature=0.7)
        self.assertEqual(len(completion), 10)
        self.assertLessEqual(set(completion), set(train))
        self.assertEqual(replay.generate("abba", 10, seed=65, temperature=0.7), completion)
        for invalid in (b"", encoded[:-1], encoded + b"\0"):
            with self.assertRaises(ValueError):
                TinyLM.from_bytes(invalid)

    def test_int4_layout_signed_nibbles_and_partial_group(self):
        packed = Int4Linear.encode([[-7, 5, -2], [7, -6, 1]], group=4)
        # Each scale is 1; lows/highs are signed 4-bit two's complement.
        self.assertTrue(packed.data.endswith(b"\x00\x00\x80\x3f\xa7\x01"))
        self.assertEqual(packed.matvec([2, 3, 4]), [-7.0, 0.0])
        model = TinyLM.init("abc", 91, hidden=4)
        dense = TinyLM.from_bytes(model.to_bytes())  # converter reads float32 input
        packed_model = dense.pack_int4(group=4)
        self.assertEqual(TinyLM.from_bytes(packed_model.to_bytes()).forward([1] * 8),
                         packed_model.forward([1] * 8))

    def test_train_only_vocabulary(self):
        train, test = split_text("A" * 90 + "z" * 10)
        model = TinyLM.init(train, 11)
        self.assertEqual(model.tokenize(test), [0] * 10)
