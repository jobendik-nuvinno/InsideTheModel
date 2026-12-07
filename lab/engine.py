import gc
import math
import time
from contextlib import contextmanager
import mlx.core as mx
import numpy as np
import psutil
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.models.base import create_attention_mask
from . import store
from .registry import CONTEXT, FAMILY, MODELS, snapshot


def variants():
    out = []
    for f in sorted((store.ROOT / "adapters").glob("*/*/manifest.json")):
        import json

        out.append(json.loads(f.read_text()))
    return out


def identity(key):
    if key in MODELS:
        repo, rev = MODELS[key]
        return dict(id=key, family=FAMILY, repo=repo, revision=rev, stage=key)
    for v in variants():
        if v["id"] == key:
            return v
    raise ValueError("Unknown checkpoint: " + key)


@contextmanager
def opened(key, notify):
    info = identity(key)
    original = key if key in MODELS else "base"
    path = snapshot(original)
    if psutil.virtual_memory().available < 6 * 2**30:
        raise ValueError("Less than 6 GiB available for inference")
    adapter = None if key in MODELS else str(store.ROOT / info["artifact"])
    model, tok = load(str(path), adapter_path=adapter)
    model.eval()
    notify(
        loaded=key, revision=info["revision"], mlx_active_bytes=mx.get_active_memory()
    )
    try:
        yield model, tok, info
    finally:
        del model, tok
        gc.collect()
        mx.clear_cache()
        notify(unloaded=key)


FEW = "Question: What instrument measures temperature?\nAnswer: A thermometer.\n\nQuestion: What is twice nine?\nAnswer: 18.\n\n"


def effective(tok, key, text, mode):
    if mode == "few-shot":
        return FEW + "Question: " + text + "\nAnswer:", "two shared demonstrations v1"
    if mode in ["controlled", "benchmark"]:
        return text, "verbatim shared text"
    if key == "instruct":
        return tok.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=False,
            add_generation_prompt=True,
        ), "upstream chat template"
    if key == "base":
        return text, "raw continuation"
    return "User: " + text + "\nAssistant:", "local SFT dialogue v1"


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def input_ids(tok, text, suffix=(), reserve=0):
    ids = encode(tok, text) + list(suffix)
    if not ids or len(ids) + reserve > CONTEXT:
        raise ValueError(f"Input is empty or exceeds the {CONTEXT}-token context")
    return ids


def generate(model, tok, key, prompt, mode, c, seed):
    text, template = effective(tok, key, prompt, mode)
    ids = input_ids(tok, text, reserve=c.max_tokens)
    mx.random.seed(seed)
    started = time.perf_counter()
    output = ""
    count = 0
    status = "length"
    tokens = []
    for token in stream_generate(
        model,
        tok,
        ids,
        max_tokens=c.max_tokens,
        sampler=make_sampler(temp=c.temperature, top_p=c.top_p),
    ):
        count = token.generation_tokens
        output += token.text
        tokens.append(token.token)
        if token.finish_reason:
            status = token.finish_reason
        pos = [output.index(s) for s in c.stops if s in output]
        if pos:
            output = output[: min(pos)]
            status = "stop string"
            break
    elapsed = time.perf_counter() - started
    return dict(
        model=key,
        identity=identity(key),
        prompt=text,
        prompt_ids=ids,
        template=template,
        response=output,
        seconds=elapsed,
        output_tokens=count,
        output_ids=tokens,
        tokens_per_second=count / elapsed,
        context_used=len(ids) + count,
        context_limit=CONTEXT,
        finish=status,
        seed=seed,
        temperature=c.temperature,
        top_p=c.top_p,
        max_tokens=c.max_tokens,
        stops=c.stops,
    )


def compare_one(key, c, notify):
    with opened(key, notify) as (model, tok, _):
        return generate(model, tok, key, c.prompt, c.mode, c, c.seed)


def token_one(key, c, notify):
    with opened(key, notify) as (model, tok, info):
        prompt, template = effective(tok, key, c.prompt, c.mode)
        ids = input_ids(tok, prompt, c.prefix_ids)
        logits = model(mx.array([ids]))[0, -1].astype(mx.float32)
        p = np.array(mx.softmax(logits))
        top = np.argsort(-p)[:16]

        def entry(i):
            return dict(id=int(i), text=tok.decode([int(i)]), p=float(p[i]))

        nonzero = p[p > 0]
        return dict(
            model=key,
            identity=info,
            prompt=prompt,
            template=template,
            inputs=[dict(id=i, text=tok.decode([i])) for i in ids],
            entropy_bits=float(-(nonzero * np.log2(nonzero)).sum()),
            top=[entry(i) for i in top],
            selected=entry(c.selected) if c.selected is not None else None,
        )


def inspect_one(key, c, notify):
    with opened(key, notify) as (model, tok, info):
        block = model.layers[c.layer]
        group = (
            block.self_attn
            if c.group.endswith("proj") and c.group[0] in "qkvo"
            else block.mlp
        )
        proj = getattr(group, c.group)
        if hasattr(proj, "lora_a"):
            base = proj.linear.weight.astype(mx.float32)
            weight = base + proj.scale * (
                proj.lora_b.T.astype(mx.float32) @ proj.lora_a.T.astype(mx.float32)
            )
        else:
            weight = proj.weight.astype(mx.float32)
        ids = input_ids(tok, c.prompt)
        h = model.model.embed_tokens(mx.array([ids]))
        mask = create_attention_mask(h, None)
        for layer in model.layers[: c.layer + 1]:
            h = layer(h, mask)
        hidden = np.array(h[0, -1].astype(mx.float32))
        w = np.array(weight)
        counts, edges = np.histogram(w, bins=32)
        row = dict(
            model=key,
            identity=info,
            shape=list(w.shape),
            parameters=w.size,
            values=w[:6, :8].tolist(),
            norm=float(np.linalg.norm(w)),
            histogram=counts.tolist(),
            edges=edges.tolist(),
            hidden_norm=float(np.linalg.norm(hidden)),
            input_ids=ids,
            layer=c.layer,
            group=c.group,
        )
        if hasattr(proj, "lora_a"):
            row["adapter"] = dict(
                a=list(proj.lora_a.shape),
                b=list(proj.lora_b.shape),
                scale=proj.scale,
                a_norm=float(mx.linalg.norm(proj.lora_a)),
                b_norm=float(mx.linalg.norm(proj.lora_b)),
            )
        return row, w, hidden


def inspect(c, notify):
    first_w = first_h = None
    results = []
    for key in c.models:
        row, w, h = inspect_one(key, c, notify)
        if first_w is None:
            first_w, first_h = w, h
        delta = w - first_w
        row.update(
            delta_norm=float(np.linalg.norm(delta)),
            relative_delta=float(
                np.linalg.norm(delta) / max(1e-12, np.linalg.norm(first_w))
            ),
            hidden_cosine=float(
                np.dot(h, first_h) / (np.linalg.norm(h) * np.linalg.norm(first_h))
            ),
            delta_values=delta[:6, :8].tolist(),
        )
        results.append(row)
    return dict(rows=results, reference=c.models[0])
