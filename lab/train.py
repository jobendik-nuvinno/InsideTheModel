"""Assistant-token SFT and fixed-reference DPO with immutable LoRA checkpoints."""

import json
import os
import random
import shutil
import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import psutil
from mlx.utils import tree_flatten, tree_map
from mlx_lm.tuner.utils import linear_to_lora_layers
from . import store
from .registry import VOCAB, WIDTH, FAMILY
from .datasets import normalize, similar
from .benchmarks import TASKS
from .engine import encode, effective, identity, opened


def conversation(tok, messages):
    ids = []
    mask = []
    for user, assistant in zip(messages[::2], messages[1::2]):
        prompt, _ = effective(tok, "adapter", user["content"], "natural")
        head = encode(tok, ("\n" if ids else "") + prompt)
        body = encode(tok, " " + assistant["content"]) + [tok.eos_token_id]
        ids += head + body
        mask += [0] * len(head) + [1] * len(body)
    if len(ids) > 512:
        raise ValueError(
            "Training conversation exceeds 512 tokens. Shorten it before training."
        )
    return ids, mask


def pack(examples):
    size = max(len(ids) for ids, _ in examples)
    ids = mx.array([x + [0] * (size - len(x)) for x, _ in examples])
    mask = mx.array([m + [0] * (size - len(m)) for _, m in examples])
    return ids[:, :-1], ids[:, 1:], mask[:, 1:]


def logps(model, examples):
    x, y, mask = pack(examples)
    loss = nn.losses.cross_entropy(model(x).astype(mx.float32), y)
    return -(loss * mask).sum(axis=1), mask.sum(axis=1)


def sft_loss(model, examples):
    probs, counts = logps(model, examples)
    return -probs.sum() / counts.sum()


def preference_margin(model, chosen, rejected):
    # Identical packing for reference and policy also fixes the BF16 kernel shapes.
    log_probs, _ = logps(model, [chosen, rejected])
    return log_probs[0] - log_probs[1]


def dpo_loss(model, rows, beta):
    improvements = mx.stack(
        [
            preference_margin(model, chosen, rejected) - reference
            for chosen, rejected, reference in rows
        ]
    )
    return mx.logaddexp(0, -beta * improvements).mean()


def pref_data(model, tok, keys, seed):
    pairs = [store.item("preferences", k) for k in keys]
    if len(pairs) < 3:
        raise ValueError("DPO needs at least three distinct preference prompts")
    seen = [normalize(t["prompt"]) for t in TASKS]
    rows = []
    for pair in pairs:
        q = normalize(pair["prompt"])
        if any(similar(q, x) for x in seen):
            raise ValueError(
                "Preference prompts overlap each other or the evaluation suite"
            )
        seen.append(q)
        chosen, rejected = [
            conversation(
                tok,
                [
                    dict(role="user", content=pair["prompt"]),
                    dict(role="assistant", content=pair[k]),
                ],
            )
            for k in ["chosen", "rejected"]
        ]
        margin = float(preference_margin(model, chosen, rejected))
        rows.append((chosen, rejected, margin))
    random.Random(seed).shuffle(rows)
    n = max(1, len(rows) // 6)
    return rows[2 * n :], rows[:n], rows[n : 2 * n]


def accounting(rows, method):
    seqs = rows if method == "sft" else [seq for r in rows for seq in r[:2]]
    return sum(len(x) - 1 for x, _ in seqs)


def train(key, c, method, notify):
    parent = c.parent or "base"
    if parent == "instruct" or (method == "sft" and parent != "base"):
        raise ValueError(
            "SFT starts from the registered base; DPO may continue an SFT adapter"
        )
    if method == "dpo" and parent != "base" and identity(parent)["stage"] != "sft":
        raise ValueError("Select a base or SFT parent for DPO")
    estimated = 6 * 2**30 + c.batch * 512 * (VOCAB * 12 + c.layers * WIDTH * 32)
    if estimated > psutil.virtual_memory().available * 0.8:
        raise ValueError("Training estimate exceeds 80% of available memory")
    mx.random.seed(c.seed)
    rng = random.Random(c.seed)
    with opened(parent, notify) as (model, tok, origin):
        cfg = dict(
            num_layers=c.layers,
            fine_tune_type="lora",
            lora_parameters=dict(
                rank=c.rank,
                scale=c.scale,
                dropout=0.0,
                keys=["self_attn.q_proj", "self_attn.v_proj"],
            ),
        )
        if method == "sft":
            ds = store.item("datasets", c.dataset)
            trainset, val, test = [
                [conversation(tok, row["messages"]) for row in ds["splits"][split]]
                for split in ["train", "validation", "test"]
            ]
            loss = sft_loss
        else:
            trainset, val, test = pref_data(model, tok, c.preferences, c.seed)

            def loss(model, batch):
                return dpo_loss(model, batch, c.beta)

        model.freeze()
        if parent == "base":
            linear_to_lora_layers(model, c.layers, cfg["lora_parameters"])
        else:
            cfg = json.loads(
                (store.ROOT / origin["artifact"] / "adapter_config.json").read_text()
            )
            model.unfreeze(keys=["lora_a", "lora_b"])
        model.train()
        initial = dict(tree_flatten(model.trainable_parameters()))
        if not initial or any(not k.endswith(("lora_a", "lora_b")) for k in initial):
            raise ValueError("Trainable parameter audit failed")
        count = sum(w.size for w in initial.values())
        checkpoints_needed = (c.steps + c.every - 1) // c.every
        bytes_per_checkpoint = sum(w.nbytes for w in initial.values()) + 16384
        if (
            bytes_per_checkpoint * checkpoints_needed
            > shutil.disk_usage(store.ROOT).free * 0.85
        ):
            raise ValueError("Insufficient free disk for this checkpoint frequency")
        mx.eval(initial)
        opt = optim.Adam(learning_rate=c.lr)
        grad = nn.value_and_grad(model, loss)

        def heldout(rows):
            # Report micro-averaged response-token NLL or mean pairwise DPO loss.
            weights = [sum(r[1]) if method == "sft" else 1 for r in rows]
            return sum(
                float(loss(model, [r])) * w for r, w in zip(rows, weights)
            ) / sum(weights)

        notify(
            step=0,
            total=c.steps,
            validation_loss=heldout(val),
            trainable=count,
            frozen_base=True,
            estimated_bytes=estimated,
        )
        checkpoints = []
        tokens = 0
        start = time.perf_counter()
        for step in range(1, c.steps + 1):
            accum = None
            value = 0.0
            n_tokens = 0
            sampled = [
                [rng.choice(trainset) for _ in range(c.batch)]
                for _ in range(c.accumulation)
            ]
            weights = [
                sum(sum(r[1]) for r in batch) if method == "sft" else len(batch)
                for batch in sampled
            ]
            for batch, weight in zip(sampled, weights):
                scalar, g = grad(model, batch)
                factor = weight / sum(weights)
                scaled = tree_map(lambda a: a * factor, g)
                accum = (
                    scaled
                    if accum is None
                    else tree_map(lambda a, b: a + b, accum, scaled)
                )
                value += float(scalar) * factor
                n_tokens += accounting(batch, method)
                mx.eval(accum)
            prior = dict(tree_flatten(model.trainable_parameters()))
            gnorm = mx.sqrt(sum(mx.sum(a * a) for _, a in tree_flatten(accum)))
            opt.update(model, accum)
            mx.eval(model.trainable_parameters(), opt.state)
            params = dict(tree_flatten(model.trainable_parameters()))

            def distance(ref):
                return float(
                    mx.sqrt(sum(mx.sum((a - ref[k]) ** 2) for k, a in params.items()))
                )

            tokens += n_tokens
            metrics = dict(
                step=step,
                total=c.steps,
                loss=value,
                lr=c.lr,
                tokens=tokens,
                elapsed=time.perf_counter() - start,
                grad_norm=float(gnorm),
                update_norm=distance(prior),
                distance=distance(initial),
                trainable=count,
                mlx_active_bytes=mx.get_active_memory(),
                mlx_peak_bytes=mx.get_peak_memory(),
                rss_bytes=psutil.Process().memory_info().rss,
            )
            metrics["tokens_per_second"] = tokens / metrics["elapsed"]
            if step % c.every == 0 or step == c.steps:
                metrics["validation_loss"] = heldout(val)
                name = next(k for k in params if k.endswith("lora_b"))
                drift = np.array((params[name] - initial[name]).astype(mx.float32))
                counts, edges = np.histogram(drift, bins=24)
                metrics["parameter_sample"] = dict(
                    name=name,
                    index=[0, 0],
                    value=float(params[name][0, 0]),
                    initial=float(initial[name][0, 0]),
                    histogram=counts.tolist(),
                    edges=edges.tolist(),
                )
                rel = f"adapters/{key}/{step:06d}"
                path = store.ROOT / rel
                path.mkdir(parents=True)
                mx.save_safetensors(str(path / "adapters.safetensors"), params)
                (path / "adapter_config.json").write_text(json.dumps(cfg))
                ident = f"{key}.{step}"
                meta = dict(
                    id=ident,
                    family=FAMILY,
                    repo=origin["repo"],
                    revision=origin["revision"],
                    stage=method,
                    parent=parent,
                    step=step,
                    run=key,
                    artifact=rel,
                    dataset=c.dataset if method == "sft" else None,
                    adapter_config=cfg,
                )
                tmp = path / "pending.json"
                tmp.write_text(json.dumps(meta))
                os.replace(tmp, path / "manifest.json")
                checkpoints.append(ident)
                metrics["checkpoint"] = ident
            notify(**metrics)
        return dict(
            checkpoints=checkpoints,
            final=checkpoints[-1],
            parent=origin,
            method=method,
            trainable=count,
            frozen_base=True,
            heldout_test_loss=heldout(test),
            test_examples=len(test),
            validation_examples=len(val),
            training_examples=len(trainset),
            distance=distance(initial),
            adapter_config=cfg,
        )
