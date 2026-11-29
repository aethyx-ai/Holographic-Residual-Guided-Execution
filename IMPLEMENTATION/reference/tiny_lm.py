"""Offline character-level MLP smoke model; no third-party dependencies."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
import random
import re
import struct

from .int4_linear import Int4Linear
from .packed_linear import PackedLinear, dot

PACKED_TYPES = (PackedLinear, Int4Linear)
UNKNOWN = "\ufffd"
HEADER = struct.Struct("<4sIIII")  # magic, context, embedding width, hidden width, UTF-8 vocab bytes


def normalize(text):
    return re.sub(r"\s+", " ", text.lower())


def split_text(text):
    """Split before making examples: no windows cross the train/test boundary."""
    text = normalize(text).strip()
    cut = 9 * len(text) // 10
    return text[:cut], text[cut:]


def _matvec(weight, x):
    return weight.matvec(x) if isinstance(weight, PACKED_TYPES) else [dot(row, x) for row in weight]


def log_softmax(logits):
    peak = max(logits)
    z = math.log(sum(math.exp(x - peak) for x in logits))
    return [x - peak - z for x in logits]


@dataclass
class TinyLM:
    vocab: str
    context: int
    embeddings: list
    hidden: list | PackedLinear | Int4Linear
    hidden_bias: list
    head: list | PackedLinear | Int4Linear
    head_bias: list

    @classmethod
    def init(cls, train_text, seed, *, context=8, width=4, hidden=32):
        # Unknown input occupies token 0, and vocabulary sees only training text.
        vocab = UNKNOWN + "".join(sorted(set(train_text) - {UNKNOWN}))
        rng = random.Random(seed)

        def matrix(rows, cols):
            scale = 1.0 / math.sqrt(cols)
            return [[rng.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]

        return cls(vocab, context, matrix(len(vocab), width), matrix(hidden, context * width),
                   [0.0] * hidden, matrix(len(vocab), hidden), [0.0] * len(vocab))

    def tokenize(self, text):
        lookup = {c: i for i, c in enumerate(self.vocab)}
        return [lookup.get(c, 0) for c in text]

    @property
    def parameters(self):
        width, hidden, vocab = len(self.embeddings[0]), len(self.hidden_bias), len(self.vocab)
        return width * vocab + hidden * (self.context * width + 1) + vocab * (hidden + 1)

    def forward(self, ids):
        if len(ids) != self.context:
            raise ValueError("expected exactly one context window")
        x = [value for i in ids for value in self.embeddings[i]]
        h = [math.tanh(z + b) for z, b in zip(_matvec(self.hidden, x), self.hidden_bias)]
        logits = [z + b for z, b in zip(_matvec(self.head, h), self.head_bias)]
        return x, h, logits

    def train_step(self, ids, target, lr):
        if isinstance(self.hidden, PACKED_TYPES):
            raise ValueError("train the dense model before packing")
        x, h, logits = self.forward(ids)
        logp = log_softmax(logits)
        dlogit = [math.exp(lp) for lp in logp]
        dlogit[target] -= 1.0
        # All derivatives use weights from the forward pass, before SGD updates.
        dh = [sum(d * w for d, w in zip(dlogit, col)) * (1.0 - a * a)
              for a, col in zip(h, zip(*self.head))]
        dx = [sum(d * w for d, w in zip(dh, col)) for col in zip(*self.hidden)]
        for matrix, bias, grad, inp in ((self.head, self.head_bias, dlogit, h),
                                        (self.hidden, self.hidden_bias, dh, x)):
            for i, (d, row) in enumerate(zip(grad, matrix)):
                step = lr * d
                bias[i] -= step
                for j, value in enumerate(inp):
                    row[j] -= step * value
        width = len(self.embeddings[0])
        for i, token in enumerate(ids):
            for j in range(width):
                self.embeddings[token][j] -= lr * dx[i * width + j]
        return -logp[target]

    def _with_packed_layers(self, encode):
        if isinstance(self.hidden, PACKED_TYPES):
            raise ValueError("packing requires a dense checkpoint")
        return TinyLM(self.vocab, self.context, self.embeddings, encode(self.hidden, 0),
                      self.hidden_bias, encode(self.head, 1), self.head_bias)

    def pack(self, *, block, rank, rotate, seed):
        return self._with_packed_layers(lambda w, i: PackedLinear.encode(
            w, block=block, rank=rank, rotate=rotate, seed=seed + i))

    def pack_int4(self, *, group):
        return self._with_packed_layers(lambda w, _: Int4Linear.encode(w, group=group))

    def generate(self, prompt, count, *, seed, temperature):
        if count < 0 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("invalid generation count or temperature")
        ids = ([0] * self.context + self.tokenize(normalize(prompt)))[-self.context:]
        rng = random.Random(seed)
        text = []
        for _ in range(count):
            _, _, logits = self.forward(ids)
            # Token 0 is reserved for unseen input/prompt characters, not emitted.
            logits = logits[1:]
            best = max(range(len(logits)), key=logits.__getitem__)
            if temperature:
                peak = logits[best]
                weights = [math.exp((z - peak) / temperature) for z in logits]
                best = rng.choices(range(len(logits)), weights=weights)[0]
            ids = ids[1:] + [best + 1]
            text.append(self.vocab[best + 1])
        return "".join(text)

    def to_bytes(self):
        packed = isinstance(self.hidden, PACKED_TYPES)
        vocab = self.vocab.encode("utf-8")
        out = bytearray(HEADER.pack(b"HMP1" if packed else b"HMD1", self.context,
                                    len(self.embeddings[0]), len(self.hidden_bias), len(vocab)))
        out.extend(vocab)

        def floats(row):
            out.extend(struct.pack(f"<{len(row)}f", *row))

        for row in self.embeddings:
            floats(row)
        floats(self.hidden_bias)
        floats(self.head_bias)
        for matrix in (self.hidden, self.head):
            if packed:
                out.extend(struct.pack("<I", len(matrix.data)))
                out.extend(matrix.data)
            else:
                for row in matrix:
                    floats(row)
        return bytes(out)

    @classmethod
    def from_bytes(cls, data):
        reader = BytesIO(data)

        def read(size):
            if size > len(data) - reader.tell():
                raise ValueError("truncated model checkpoint")
            return reader.read(size)

        magic, context, width, hidden, nv = HEADER.unpack(read(HEADER.size))
        if magic not in (b"HMP1", b"HMD1") or min(context, width, hidden) < 1:
            raise ValueError("invalid model header")
        vocab = read(nv).decode("utf-8")
        if len(vocab) < 2 or vocab[0] != UNKNOWN or len(set(vocab)) != len(vocab):
            raise ValueError("invalid character vocabulary")

        def floats(n):
            raw = read(n * 4)
            values = list(struct.unpack(f"<{n}f", raw))
            if not all(map(math.isfinite, values)):
                raise ValueError("non-finite model parameters")
            return values

        def matrix(rows, cols):
            if magic == b"HMP1":
                size, = struct.unpack("<I", read(4))
                raw = read(size)
                packed = Int4Linear(raw) if raw.startswith(b"I4L1") else PackedLinear(raw)
                if (packed.rows, packed.cols) != (rows, cols):
                    raise ValueError("model layer shape mismatch")
                return packed
            return [floats(cols) for _ in range(rows)]

        embeddings = [floats(width) for _ in vocab]
        hidden_bias, head_bias = floats(hidden), floats(len(vocab))
        w1, w2 = matrix(hidden, context * width), matrix(len(vocab), hidden)
        if reader.tell() != len(data):
            raise ValueError("unexpected trailing model data")
        return cls(vocab, context, embeddings, w1, hidden_bias, w2, head_bias)
