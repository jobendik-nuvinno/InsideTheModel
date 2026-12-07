import hashlib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from lab import store
from lab.api import app
from lab.benchmarks import TASKS, wilson
from lab.config import Settings
from lab.datasets import dataset, seed_examples
from lab.engine import compare_one, token_one, inspect
from lab.evaluate import code_score, paired, sandbox_image, summarize
from lab.mini import miniature
from lab.registry import snapshot
from lab.train import train


def noop(**kwargs):
    pass


def test_dataset_versions():
    seed_examples()
    records = store.items("datasets")
    assert len(records) == 3
    for d in records:
        assert [len(x) for x in d["splits"].values()] == [8, 2, 2]
    seed_examples()
    assert len(store.items("datasets")) == 3
    rows = [
        dict(instruction=x, response="An answer.")
        for x in [
            "Why is music rhythmic?",
            "Explain lifting a crate.",
            "What is a winding river?",
        ]
    ]
    key = dataset("New", rows)
    assert key == dataset("New", rows)
    rows[1]["response"] = "A different answer."
    assert key != dataset("New", rows)
    with pytest.raises(ValueError, match="overlap"):
        dataset(
            "Overlap", rows + [dict(instruction=TASKS[0]["prompt"], response="133")]
        )
    with pytest.raises(ValueError, match="uplicate"):
        dataset("Duplicates", rows + [rows[0]])
    with pytest.raises(ValueError):
        dataset("Empty", rows + [dict(instruction="Empty response", response="")])


def test_config():
    for data in [
        dict(width=17, heads=4),
        dict(seed=-1),
        dict(lr=0),
        dict(rank=0),
        dict(temperature=float("nan")),
        dict(seeds=[3, 3]),
    ]:
        with pytest.raises(ValueError):
            Settings(**data)
    assert Settings().width % Settings().heads == 0


def test_restart():
    with TestClient(app) as client:
        response = client.post("/api/jobs/mini", json=dict(width=5, heads=2))
        assert response.status_code == 422
        assert client.get("/api/state").json()["datasets"]
        key = store.create("compare", Settings().model_dump())
        store.event(key, test=7)
        store.finish(key, "completed", {"rows": []})
        assert (
            client.get(f"/api/runs/{key}/export/json").json()["events"][0]["test"] == 7
        )
        assert (
            client.post(
                "/api/jobs/mini", headers={"Origin": "https://other.test"}, json={}
            ).status_code
            == 403
        )
    pending = store.create("mini", {})
    with TestClient(app) as client:
        assert client.get(f"/api/runs/{key}").json()["status"] == "completed"
        assert client.get(f"/api/runs/{pending}").json()["status"] == "interrupted"
        assert client.get(f"/api/runs/{key}/export/csv").status_code == 200


def test_evaluation():
    lo, hi = wilson(2, 4)
    assert 0.14 < lo < 0.16 and 0.84 < hi < 0.86
    r = dict(model="base", category="Logic", task="one", score=True, seed=1)
    rows = [r, dict(r, score=False, seed=2), dict(r, task="two", score=None)]
    s = summarize(rows)[0]
    assert (
        s["n_tasks"] == 2
        and s["n_scored"] == 1
        and s["mean"] == 0.5
        and s["interval"] is None
    )
    rec = dict(
        kind="evaluate",
        status="completed",
        config=Settings().model_dump(),
        result=dict(suite="v1", rows=rows, sandbox_image=None),
    )
    assert paired(rec, rec, "base", "base")["tied"] == 1
    with pytest.raises(ValueError, match="Unmatched"):
        paired(
            rec,
            dict(rec, config=Settings(temperature=0.6).model_dump()),
            "base",
            "base",
        )


def test_code_isolation():
    assert code_score("def triangular(n): return 0", None) is None
    image = sandbox_image()
    if not image:
        pytest.skip("Install the optional pinned Python container")
    assert code_score("def triangular(n): return n*(n+1)//2", image) is True
    assert code_score("def triangular(n): return n", image) is False


def test_miniature():
    c = Settings(
        steps=3,
        batch=2,
        width=16,
        heads=2,
        depth=1,
        context=12,
        ff=24,
        max_tokens=4,
        prompt="red",
        mini_stage="pretrain",
    )
    events = []
    r = miniature("first", c, lambda **e: events.append(e))
    assert r["delta_norm"] > 0 and len(events) == 3 and events[-1]["loss"] > 0
    attn = np.array(r["trace"]["Attention softmax"]["values"])
    np.testing.assert_allclose(attn.sum(axis=-1), 1, atol=1e-6)
    assert np.max(np.triu(attn, 1)) == 0
    assert r["selected_id"] == np.argmax(r["trace"]["Output logits"]["values"][-1])
    again = miniature("second", c, noop)
    assert again["sample_after"] == r["sample_after"]
    key = store.create("mini", c.model_dump())
    store.finish(key, "completed", r)
    loaded = miniature(
        "inspect", c.model_copy(update=dict(parent=key, mini_stage="inspect")), noop
    )
    assert r["sample_after"] == loaded["sample_after"] and loaded["delta_norm"] == 0


def hashfile(key):
    with (snapshot(key) / "model.safetensors").open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@pytest.mark.models
def test_training():
    seed_examples()
    d = store.items("datasets")[0]
    c = Settings(
        dataset=d["id"], steps=2, every=1, batch=1, rank=2, layers=1, max_tokens=4
    )
    original = hashfile("base")
    events = []
    r = train("training", c, "sft", lambda **e: events.append(e))
    assert r["distance"] > 0 and len(r["checkpoints"]) == 2
    import mlx.core as mx

    saved = mx.load(str(store.ROOT / "adapters/training/000002/adapters.safetensors"))
    assert all(k.endswith(("lora_a", "lora_b")) for k in saved)
    assert sum(v.size for v in saved.values()) == r["trainable"]
    assert any(e.get("grad_norm", 0) > 0 for e in events)
    assert any("loss" in e and "validation_loss" in e for e in events)
    assert compare_one(r["final"], c, noop)["output_tokens"] > 0
    pairs = []
    for i, (q, a, b) in enumerate(
        [
            ("Describe a fern.", "A leafy plant.", "A mineral."),
            ("Name a string instrument.", "Violin.", "Drum."),
            ("Where do bees store honey?", "In wax cells.", "In roots."),
        ]
    ):
        store.save_item(
            "preferences",
            str(i),
            dict(prompt=q, chosen=a, rejected=b, source="authored test fixture"),
        )
        pairs.append(str(i))
    dpo_events = []
    dpo = train(
        "preference",
        c.model_copy(update=dict(steps=1, preferences=pairs, parent=r["final"])),
        "dpo",
        lambda **e: dpo_events.append(e),
    )
    assert (
        dpo["method"] == "dpo"
        and dpo["parent"]["id"] == r["final"]
        and dpo["distance"] > 0
    )
    assert next(
        e["validation_loss"] for e in dpo_events if e.get("step") == 0
    ) == pytest.approx(np.log(2), abs=1e-5)
    assert compare_one(dpo["final"], c, noop)["output_tokens"] > 0
    assert hashfile("base") == original


@pytest.mark.models
def test_inspection():
    c = Settings(prompt="A robin is", mode="controlled", max_tokens=4)
    base = compare_one("base", c, noop)
    assert base["output_ids"] == compare_one("base", c, noop)["output_ids"]
    instruct = compare_one("instruct", c, noop)
    assert (
        base["prompt_ids"] == instruct["prompt_ids"]
        and base["identity"]["revision"] != instruct["identity"]["revision"]
    )
    p = token_one("base", c, noop)
    assert p["top"][0]["id"] == base["output_ids"][0]
    assert p["entropy_bits"] > 0 and 0 < sum(x["p"] for x in p["top"]) <= 1.000001
    q = inspect(c, noop)["rows"]
    assert q[0]["delta_norm"] == 0 and q[1]["delta_norm"] > 0
    assert q[1]["parameters"] == sum(q[1]["histogram"])


def test_canceled_and_failed_workers():
    import time

    def wait(client, key, terminal):
        end = time.monotonic() + 30
        while time.monotonic() < end:
            state = client.get(f"/api/runs/{key}").json()
            if state["status"] in terminal:
                return state
            time.sleep(0.05)
        pytest.fail("Timed out waiting for job")

    with TestClient(app) as client:
        long = client.post(
            "/api/jobs/mini", json=dict(mini_stage="pretrain", steps=10000)
        ).json()["id"]
        wait(client, long, {"running"})
        queued = client.post("/api/jobs/mini", json={}).json()["id"]
        assert client.post(f"/api/runs/{queued}/cancel").json() == "canceled"
        assert client.post(f"/api/runs/{long}/cancel").json() == "canceled"
        failed = client.post(
            "/api/jobs/mini", json=dict(mini_stage="inspect", parent="missing")
        ).json()["id"]
        assert "Unknown experiment" in wait(client, failed, {"failed"})["error"]
        good = client.post("/api/jobs/mini", json=dict(max_tokens=3)).json()["id"]
        assert wait(client, good, {"completed"})["result"]["parameters"] > 0


def test_explicit_splits():
    seed_examples()
    d = store.items("datasets")[0]
    rows = [
        dict(split=s, **row) for s, entries in d["splits"].items() for row in entries
    ]
    assert dataset(d["name"], rows, d["source"], d["license"], d["seed"]) == d["id"]
    with pytest.raises(ValueError):
        dataset(
            "Broken",
            rows
            + [
                dict(
                    instruction="Define a novel specimen.",
                    response="A newly found example.",
                )
            ],
        )
