"""Inspectable pre-norm decoder. Training and trace share the same forward method."""

import hashlib
import math
import random
import time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from . import store

PROSE = (
    "The clockmaker lived above a quiet shop. Each morning she opened the blue shutters "
    "and listened to the clocks. One small clock ran slowly. She cleaned its wheels and "
    "set it beside the window. In the evening their bells rang together. "
)
PATTERN = "red blue gold red blue gold. one two three one two three. "
QA = [
    ("Color of grass?", "green"),
    ("Color of snow?", "white"),
    ("Twice two?", "four"),
    ("Opposite of hot?", "cold"),
    ("Opposite of slow?", "fast"),
    ("Color of coal?", "black"),
]


def ids(text, vocab):
    return [ord(ch) - 31 if 32 <= ord(ch) < 31 + vocab else 0 for ch in text]


def decode(tokens):
    return "".join(chr(i + 31) if i else "�" for i in tokens)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.norm1 = nn.LayerNorm(c.width)
        self.norm2 = nn.LayerNorm(c.width)
        self.q = nn.Linear(c.width, c.width)
        self.k = nn.Linear(c.width, c.width)
        self.v = nn.Linear(c.width, c.width)
        self.proj = nn.Linear(c.width, c.width)
        self.fc = nn.Linear(c.width, c.ff)
        self.out = nn.Linear(c.ff, c.width)

    def __call__(self, x, trace=None):
        b, t, d = x.shape
        z = self.norm1(x)

        def split(layer):
            return layer(z).reshape(b, t, self.heads, -1).transpose(0, 2, 1, 3)

        q, k, v = [split(layer) for layer in [self.q, self.k, self.v]]
        scores = q @ k.transpose(0, 1, 3, 2) / math.sqrt(d // self.heads)
        mask = mx.arange(t)[:, None] >= mx.arange(t)[None, :]
        masked = mx.where(mask, scores, -float("inf"))
        attention = mx.softmax(masked, axis=-1)
        mixed = attention @ v
        residual = x + self.proj(mixed.transpose(0, 2, 1, 3).reshape(b, t, d))
        norm = self.norm2(residual)
        act = nn.gelu(self.fc(norm))
        result = residual + self.out(act)
        if trace is not None:
            trace.update(
                {
                    "Pre-attention layer norm": z[0],
                    "Queries · head 0": q[0, 0],
                    "Keys · head 0": k[0, 0],
                    "Values · head 0": v[0, 0],
                    "Scaled dot products": scores[0, 0],
                    "Causal mask": mask,
                    "Masked scores": masked[0, 0],
                    "Attention softmax": attention[0, 0],
                    "Weighted values": mixed[0, 0],
                    "Attention residual": residual[0],
                    "Pre-MLP layer norm": norm[0],
                    "Feed-forward GELU": act[0],
                    "Block output": result[0],
                }
            )
        return result


class TinyGPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embedding = nn.Embedding(c.vocab, c.width)
        self.position = nn.Embedding(c.context, c.width)
        self.blocks = [Block(c) for _ in range(c.depth)]
        self.norm = nn.LayerNorm(c.width)
        self.head = nn.Linear(c.width, c.vocab, bias=False)

    def __call__(self, x, trace=None):
        e = self.embedding(x)
        p = self.position(mx.arange(x.shape[1]))
        if trace is not None:
            trace.update(
                {
                    "Token embeddings": e[0],
                    "Position embeddings": p,
                    "Embedding sum": (e + p)[0],
                }
            )
        h = e + p
        for i, block in enumerate(self.blocks):
            h = block(h, trace if i == 0 else None)
        h = self.norm(h)
        logits = self.head(h)
        if trace is not None:
            trace.update(
                {
                    "Final hidden states": h[0],
                    "Output logits": logits[0],
                    "Next-token probabilities": mx.softmax(logits[0], axis=-1),
                }
            )
        return logits


def sample(model, prompt, c):
    tokens = ids(prompt, c.vocab)
    result = []
    for _ in range(min(c.max_tokens, 128)):
        logits = model(mx.array([tokens[-c.context :]]))[0, -1]
        token = int(mx.argmax(logits))
        tokens.append(token)
        result.append(token)
    return decode(result)


def example(rng, c):
    if c.mini_stage == "sft":
        q, a = rng.choice(QA)
        prefix = ids("Q: " + q + " A:", c.vocab)
        tokens = prefix + ids(" " + a + ".", c.vocab)
        mask = [0] * len(prefix) + [1] * (len(tokens) - len(prefix))
        return tokens[-(c.context + 1) :], mask[-(c.context + 1) :]
    text = PROSE if c.corpus == "prose" else PATTERN
    start = rng.randrange(len(text))
    tokens = ids((text * 6)[start : start + c.context + 1], c.vocab)
    return tokens, [1] * len(tokens)


def miniature(key, c, notify):

    parent = None
    if c.parent:
        parent = store.record(c.parent)
        if parent["kind"] != "mini" or parent["status"] != "completed":
            raise ValueError("Select a completed miniature checkpoint")
        inherited = parent["result"]["architecture"]
        c = c.model_copy(update=inherited)
    elif c.mini_stage in ("inspect", "sft"):
        raise ValueError("Select a miniature checkpoint first")
    mx.random.seed(c.seed)
    rng = random.Random(c.seed)
    model = TinyGPT(c)
    if parent:
        model.load_weights(str(store.ROOT / parent["result"]["artifact"]))
    start_params = dict(tree_flatten(model.parameters()))
    before = sample(model, c.prompt, c)
    optimizer = optim.Adam(c.lr)

    def loss(model, x, y, mask):
        return (nn.losses.cross_entropy(model(x), y) * mask).sum() / mask.sum()

    grad = nn.value_and_grad(model, loss)
    start = time.perf_counter()
    if c.mini_stage in ["sft", "pretrain"]:
        for step in range(1, c.steps + 1):
            batch = [example(rng, c) for _ in range(c.batch)]
            size = max(len(x) for x, _ in batch)
            x = mx.array([x + [0] * (size - len(x)) for x, m in batch])
            mask = mx.array([m + [0] * (size - len(m)) for x, m in batch])
            value, g = grad(model, x[:, :-1], x[:, 1:], mask[:, 1:])
            optimizer.update(model, g)
            mx.eval(model.parameters(), optimizer.state)
            notify(
                step=step,
                total=c.steps,
                loss=float(value),
                grad_norm=float(mx.linalg.norm(g["embedding"]["weight"])),
                elapsed=time.perf_counter() - start,
            )
    final = dict(tree_flatten(model.parameters()))
    delta = float(
        mx.sqrt(sum(mx.sum((v - start_params[k]) ** 2) for k, v in final.items()))
    )
    artifact = f"mini/{key}.safetensors"
    (store.ROOT / "mini").mkdir(exist_ok=True)
    model.save_weights(str(store.ROOT / artifact))
    tokens = ids(c.prompt, c.vocab)[-c.context :]
    trace = {}
    logits = model(mx.array([tokens]), trace)

    def matrix(a):
        raw = np.array(a.astype(mx.float32))
        return dict(
            shape=list(raw.shape),
            values=np.where(np.isfinite(raw), raw.astype(object), None).tolist(),
        )

    numeric = {k: matrix(v) for k, v in trace.items()}
    target = grad_value = None
    if len(tokens) > 1:
        x = mx.array([tokens])
        scalar, g = grad(model, x[:, :-1], x[:, 1:], mx.ones((1, len(tokens) - 1)))
        grad_value = float(scalar)
        target = tokens[1:]
        numeric["Embedding gradient · displayed input rows"] = matrix(
            g["embedding"]["weight"][mx.array(tokens)]
        )
    return dict(
        artifact=artifact,
        architecture={
            k: getattr(c, k)
            for k in ["width", "depth", "heads", "ff", "context", "vocab"]
        },
        corpus_sha256=hashlib.sha256(
            repr(
                QA
                if c.mini_stage == "sft"
                else PROSE
                if c.corpus == "prose"
                else PATTERN
            ).encode()
        ).hexdigest(),
        stage=c.mini_stage,
        parent=c.parent,
        parameters=sum(x.size for x in final.values()),
        delta_norm=delta,
        sample_before=before,
        sample_after=sample(model, c.prompt, c),
        input_ids=tokens,
        input_text=decode(tokens),
        selected_id=int(mx.argmax(logits[0, -1])),
        trace=numeric,
        prompt_loss=grad_value,
        targets=target,
        weights_before=start_params["embedding.weight"][:4, :6].tolist(),
        weights_after=final["embedding.weight"][:4, :6].tolist(),
    )
