"""Exercise the running HTTP service and record portable verification measurements."""

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path
from lab.registry import snapshot

URL = os.getenv("INSIDE_URL", "http://127.0.0.1:8741")


def api(path, body=None):
    req = urllib.request.Request(
        URL + "/api/" + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=60))


def job(kind, **args):
    key = api("jobs/" + kind, args)["id"]
    print(kind, key, flush=True)
    while True:
        r = api("runs/" + key)
        if r["status"] == "completed":
            return r
        if r["status"] not in ["running", "queued"]:
            raise RuntimeError(r["error"])
        time.sleep(0.5)


def digest(key):
    with (snapshot(key) / "model.safetensors").open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    log = {}
    before = digest("base")
    protocol = dict(mode="benchmark", max_tokens=32)
    ds = next(
        d for d in api("state")["datasets"] if d["name"] == "Pedagogical Assistant"
    )
    study = job(
        "study", models=["base"], dataset=ds["id"], steps=4, every=2, **protocol
    )
    baseline, train, after = [
        api("runs/" + study["result"]["records"][k])
        for k in ["baseline", "training", "checkpoints"]
    ]
    final = train["result"]["final"]
    probe = job("sensitivity", parent=study["id"], mode="few-shot")
    paired = api(f"paired?left={baseline['id']}&right={after['id']}&a=base&b={final}")
    assert before == digest("base") and train["result"]["distance"] > 0
    snapshot("instruct")  # A missing download produces an actionable setup error.
    instruct_hash = digest("instruct")
    compare = job("compare", models=["base", "instruct", final], max_tokens=48)
    token = job(
        "tokens",
        models=["base", "instruct", final],
        mode="controlled",
        prompt="The ocean is",
        selected=42,
    )
    weights = job("weights", models=["base", "instruct", final])
    official = job("evaluate", models=["instruct"], **protocol)
    mini = job("mini", mini_stage="initialize", prompt="red ", max_tokens=12)
    pre = job(
        "mini",
        mini_stage="pretrain",
        parent=mini["id"],
        steps=24,
        batch=4,
        lr=0.003,
        prompt="red ",
        max_tokens=12,
    )
    tuned = job(
        "mini",
        mini_stage="sft",
        parent=pre["id"],
        steps=8,
        prompt="Q: Color of snow? A:",
        max_tokens=12,
    )
    assert pre["result"]["delta_norm"] > 0 and tuned["result"]["delta_norm"] > 0
    assert digest("instruct") == instruct_hash
    for name, run in [
        ("study", study),
        ("sensitivity", probe),
        ("baseline", baseline),
        ("sft", train),
        ("after", after),
        ("compare", compare),
        ("tokens", token),
        ("weights", weights),
        ("instruct", official),
        ("mini", mini),
        ("pretrain", pre),
        ("mini_sft", tuned),
    ]:
        log[name] = run["id"]
    out = dict(
        runs=log,
        environment=train["environment"],
        base_sha256=before,
        instruct_sha256=instruct_hash,
        sft=train["result"],
        training_events=[e for e in train["events"] if "step" in e],
        paired=paired,
        sensitivity=probe["result"]["sensitivity"],
        comparison=compare["result"]["rows"],
        suite=baseline["result"]["suite"],
        baseline=baseline["result"]["summary"],
        after=after["result"]["summary"],
        official=official["result"]["summary"],
        weight_differences=[
            {k: r[k] for k in ["model", "norm", "delta_norm", "hidden_cosine"]}
            for r in weights["result"]["rows"]
        ],
        mini_delta_norm=pre["result"]["delta_norm"],
    )
    outpath = Path(os.getenv("INSIDE_EVIDENCE", ".lab/verified-experiment.json"))
    outpath.write_text(json.dumps(out, indent=2))
    print(outpath, flush=True)


if __name__ == "__main__":
    main()
