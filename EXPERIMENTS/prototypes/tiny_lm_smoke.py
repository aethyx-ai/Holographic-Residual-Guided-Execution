"""Train, pack, compare, or generate with local TinyLM checkpoints."""
from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path
import random

from IMPLEMENTATION.reference.tiny_lm import TinyLM, log_softmax, split_text


def load(path):
    return TinyLM.from_bytes(path.read_bytes())


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def measure(reference, candidate, text):
    if (reference.vocab, reference.context) != (candidate.vocab, candidate.context):
        raise ValueError("can't compare different tokenizers or context lengths")
    ids = reference.tokenize(text)
    context = reference.context
    count = len(ids) - context
    if count < 1:
        raise ValueError("held-out text too short for evaluation")
    nll_ref, nll, kl, agreement = 0.0, 0.0, 0.0, 0
    for i in range(context, len(ids)):
        window, target = ids[i-context:i], ids[i]
        p = log_softmax(reference.forward(window)[2])
        q = p if candidate is reference else log_softmax(candidate.forward(window)[2])
        nll_ref -= p[target]
        nll -= q[target]
        kl += sum(math.exp(a) * (a - b) for a, b in zip(p, q))
        agreement += max(range(len(p)), key=p.__getitem__) == max(range(len(q)), key=q.__getitem__)
    return dict(targets=count, unknown_targets=ids[context:].count(0), nll_nats_per_char=nll / count,
                perplexity=math.exp(nll / count), nll_delta_vs_reference=(nll - nll_ref) / count,
                mean_kl_from_reference=kl / count, top1_agreement_vs_reference=agreement / count)


def train(args):
    raw = args.corpus.read_bytes()
    train_text, heldout = split_text(raw.decode("utf-8"))
    model = TinyLM.init(train_text, args.seed)
    ids = model.tokenize(train_text)
    if min(len(ids), len(heldout)) <= model.context or len(model.vocab) < 2:
        raise ValueError("need enough distinct training characters and a nonempty evaluation window")
    if args.steps < 1:
        raise ValueError("steps must be positive")
    initial = TinyLM.from_bytes(model.to_bytes())
    rng = random.Random(args.seed + 1)
    for step in range(args.steps):
        i = rng.randrange(model.context, len(ids))
        lr = 0.08 - 0.06 * step / max(1, args.steps - 1)
        model.train_step(ids[i-model.context:i], ids[i], lr)
    encoded = model.to_bytes()
    args.output.write_bytes(encoded)
    trained = TinyLM.from_bytes(encoded)
    return dict(corpus_sha256=sha256(raw), train_chars=len(ids), heldout_chars=len(heldout),
                parameters=model.parameters, vocab_size=len(model.vocab), seed=args.seed, steps=args.steps,
                checkpoint_bytes=len(encoded), checkpoint_sha256=sha256(encoded),
                init_heldout_nll=measure(initial, initial, heldout)["nll_nats_per_char"],
                trained_heldout_nll=measure(trained, trained, heldout)["nll_nats_per_char"])


def pack(args):
    model = load(args.input).pack(block=args.block, rank=args.rank, rotate=not args.no_rotation, seed=args.seed)
    encoded = model.to_bytes()
    args.output.write_bytes(encoded)
    return dict(checkpoint_bytes=len(encoded), checkpoint_sha256=sha256(encoded), block=args.block,
                rank_requested=args.rank, rotated=not args.no_rotation, seed=args.seed)


def pack_int4(args):
    encoded = load(args.input).pack_int4(group=args.group).to_bytes()
    args.output.write_bytes(encoded)
    return dict(checkpoint_bytes=len(encoded), checkpoint_sha256=sha256(encoded), group=args.group)


def compare(args):
    raw = args.corpus.read_bytes()
    _, heldout = split_text(raw.decode("utf-8"))
    reference = load(args.reference)
    return dict(corpus_sha256=sha256(raw), reference=str(args.reference), parameters=reference.parameters,
                checkpoints=[dict(path=str(path), checkpoint_bytes=path.stat().st_size,
                                  **measure(reference, reference if path == args.reference else load(path), heldout))
                             for path in [args.reference, *args.candidates]])


def generate(args):
    return dict(path=str(args.checkpoint), prompt=args.prompt, temperature=args.temperature,
                seed=args.seed, completion=load(args.checkpoint).generate(
                    args.prompt, args.count, seed=args.seed, temperature=args.temperature))


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    spec = sub.add_parser("train")
    spec.add_argument("corpus", type=Path)
    spec.add_argument("output", type=Path)
    spec.add_argument("--steps", type=int, default=50_000)
    spec.add_argument("--seed", type=int, default=701)
    spec.set_defaults(run=train)
    spec = sub.add_parser("pack")
    spec.add_argument("input", type=Path)
    spec.add_argument("output", type=Path)
    spec.add_argument("--block", type=int, default=16)
    spec.add_argument("--rank", type=int, default=2)
    spec.add_argument("--seed", type=int, default=42)
    spec.add_argument("--no-rotation", action="store_true")
    spec.set_defaults(run=pack)
    spec = sub.add_parser("pack-int4")
    spec.add_argument("input", type=Path)
    spec.add_argument("output", type=Path)
    spec.add_argument("--group", type=int, default=16)
    spec.set_defaults(run=pack_int4)
    spec = sub.add_parser("compare")
    spec.add_argument("corpus", type=Path)
    spec.add_argument("reference", type=Path)
    spec.add_argument("candidates", type=Path, nargs="+")
    spec.set_defaults(run=compare)
    spec = sub.add_parser("generate")
    spec.add_argument("checkpoint", type=Path)
    spec.add_argument("prompt")
    spec.add_argument("--count", type=int, default=80)
    spec.add_argument("--seed", type=int, default=313)
    spec.add_argument("--temperature", type=float, default=0.7)
    spec.set_defaults(run=generate)
    args = parser.parse_args()
    print(json.dumps(args.run(args), indent=2))


if __name__ == "__main__":
    main()
