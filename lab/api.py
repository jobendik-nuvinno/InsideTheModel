import csv
import time
import subprocess
import re
import io
import json
import platform
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
import psutil
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field
from . import store
from .benchmarks import VERSION
from .config import Settings
from .datasets import dataset, seed_examples
from .jobs import Queue
from .registry import FAMILY, LAYERS, VOCAB, MODELS, snapshot


@asynccontextmanager
async def lifespan(app):
    store.init()
    profile_path = store.ROOT / "family.json"
    fingerprint = {"family": FAMILY, "models": {k: list(v) for k, v in MODELS.items()}}
    if profile_path.exists() and json.loads(profile_path.read_text()) != fingerprint:
        raise ValueError("This workspace belongs to another checkpoint family")
    q = Queue()
    profile_path.write_text(json.dumps(fingerprint))
    try:
        seed_examples()
        app.state.queue = q
        yield
    finally:
        q.close()


app = FastAPI(title="Inside the Model", lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"],
)


@app.middleware("http")
async def local_origin(request: Request, call_next):
    origin = request.headers.get("origin")
    if (
        request.method not in ["GET", "HEAD", "OPTIONS"]
        and origin
        and urlparse(origin).netloc != request.headers.get("host")
    ):
        return JSONResponse({"detail": "Local origin required"}, status_code=403)
    return await call_next(request)


@app.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=422)


_pressure = (0, None)


def memory_pressure():
    global _pressure
    if time.monotonic() - _pressure[0] > 10:
        try:
            text = subprocess.check_output(
                ["/usr/bin/memory_pressure", "-Q"], timeout=2, text=True
            )
            match = re.search(r"System-wide memory free percentage: (\d+)%", text)
            _pressure = (time.monotonic(), int(match[1]) if match else None)
        except (OSError, subprocess.SubprocessError):
            _pressure = (time.monotonic(), None)
    return _pressure[1]


@app.get("/api/state")
def state():
    from .engine import variants

    models = []
    for key, (repo, rev) in MODELS.items():
        try:
            path = snapshot(key)
            size = (path / "model.safetensors").stat().st_size
        except (FileNotFoundError, OSError):
            size = None
        models.append(
            dict(
                id=key,
                repo=repo,
                revision=rev,
                stage=key,
                bytes=size,
                available=size is not None,
            )
        )
    models += variants()
    q = app.state.queue
    current = q.current
    loaded = None
    worker_rss = None
    if current:
        for ev in store.record(current)["events"]:
            if "loaded" in ev:
                loaded = ev["loaded"]
            if "unloaded" in ev:
                loaded = None
        try:
            worker_rss = psutil.Process(q.process.pid).memory_info().rss
        except (psutil.Error, AttributeError):
            pass
    ram = psutil.virtual_memory()
    return dict(
        family=FAMILY,
        layers=LAYERS,
        vocab=VOCAB,
        models=models,
        loaded=loaded,
        current=current,
        history=store.history(),
        suite=VERSION,
        device=platform.machine(),
        memory=dict(
            total=ram.total,
            available=ram.available,
            pressure_free_percent=memory_pressure(),
            server_rss=psutil.Process().memory_info().rss,
            worker_rss=worker_rss,
        ),
        datasets=[
            {k: v for k, v in d.items() if k != "splits"}
            | {"counts": {k: len(v) for k, v in d["splits"].items()}}
            for d in store.items("datasets")
        ],
        preferences=store.items("preferences"),
        reviews=store.items("reviews"),
    )


@app.post("/api/jobs/{kind}", status_code=202)
def submit(
    kind: Literal[
        "compare",
        "tokens",
        "weights",
        "evaluate",
        "sft",
        "dpo",
        "mini",
        "study",
        "sensitivity",
    ],
    c: Settings,
):
    from .engine import identity

    if kind == "sensitivity":
        source = store.record(c.parent)
        if source["kind"] != "study" or source["status"] != "completed":
            raise ValueError("Select a completed matched study")
        if source["config"]["mode"] == c.mode:
            raise ValueError("Select an alternative prompt protocol")
        fit = store.record(source["result"]["records"]["training"])
        c = Settings(
            **{
                **source["config"],
                "parent": c.parent,
                "mode": c.mode,
                "models": ["base", *fit["result"]["checkpoints"]],
            }
        )
    if kind == "study" and (c.steps + c.every - 1) // c.every > 15:
        raise ValueError(
            "Choose a checkpoint interval yielding at most 15 checkpoints in a matched study"
        )
    if kind != "mini":
        for k in c.models:
            identity(k)
    if kind in ["sft", "study"]:
        store.item("datasets", c.dataset)
    if kind == "dpo":
        if len(set(c.preferences)) < 3:
            raise ValueError("Choose at least three distinct preference pairs")
        for k in c.preferences:
            store.item("preferences", k)
    if kind not in ["evaluate", "study", "sensitivity"] and c.mode == "benchmark":
        raise ValueError("Benchmark mode runs through Evaluations")
    return {"id": app.state.queue.submit(kind, c.model_dump())}


@app.get("/api/runs/{key}")
def run(key: str):
    return store.record(key)


@app.post("/api/runs/{key}/cancel")
def cancel(key: str):
    app.state.queue.cancel(key)
    return store.record(key)["status"]


class Data(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    rows: list[dict] = Field(min_length=3, max_length=2000)
    source: str = "User-authored local import"
    license: str = "User supplied"
    seed: int = 42


@app.post("/api/datasets")
def create_dataset(d: Data):
    return {"id": dataset(**d.model_dump())}


@app.get("/api/datasets/{key}")
def get_dataset(key: str):
    return store.item("datasets", key)


@app.get("/api/datasets/{key}/export")
def export_dataset(key: str):
    d = get_dataset(key)
    return download(
        key,
        "jsonl",
        "\n".join(
            json.dumps(dict(split=s, **row))
            for s, rows in d["splits"].items()
            for row in rows
        ),
        "application/x-ndjson",
    )


class Preference(BaseModel):
    run: str
    chosen: str
    rejected: str
    criteria: str = Field(min_length=1, max_length=2000)
    source: str = Field(min_length=1, max_length=200)


@app.post("/api/preferences")
def preference(p: Preference):
    r = store.record(p.run)
    if r["kind"] != "compare" or r["status"] != "completed":
        raise ValueError("Select a completed comparison")
    rows = {x["model"]: x for x in r["result"]["rows"]}
    if p.chosen not in rows or p.rejected not in rows:
        raise ValueError("Both models must be in this comparison")
    a, b = rows[p.chosen], rows[p.rejected]
    if a["response"].strip() == b["response"].strip() or not all(
        x["response"].strip() for x in [a, b]
    ):
        raise ValueError("Responses must be distinct and nonempty")
    key = uuid.uuid4().hex
    entry = dict(
        id=key,
        run=p.run,
        created=store.now(),
        prompt=r["config"]["prompt"],
        chosen=a["response"],
        rejected=b["response"],
        chosen_model=a["identity"],
        rejected_model=b["identity"],
        criteria=p.criteria,
        source=p.source,
    )
    store.save_item("preferences", key, entry)
    return entry


class Review(BaseModel):
    run: str
    model: str
    task: str
    seed: int
    rating: int = Field(ge=1, le=5)
    note: str = Field(min_length=1, max_length=3000)
    reviewer: str = Field(min_length=1, max_length=200)


@app.post("/api/reviews")
def review(v: Review):
    r = store.record(v.run)
    if r["kind"] != "evaluate" or r["status"] != "completed":
        raise ValueError("Select a completed evaluation")
    if not any(
        x["model"] == v.model
        and x["task"] == v.task
        and x["seed"] == v.seed
        and x.get("rubric")
        for x in r["result"]["rows"]
    ):
        raise ValueError("No matching rubric trial")
    key = uuid.uuid4().hex
    data = dict(id=key, created=store.now(), **v.model_dump())
    store.save_item("reviews", key, data)
    return data


@app.get("/api/paired")
def pair(left: str, right: str, a: str, b: str):
    from .evaluate import paired

    return paired(store.record(left), store.record(right), a, b)


def download(key, ext, body, mime):
    return Response(
        body,
        media_type=mime,
        headers={"Content-Disposition": f'attachment; filename="{key}.{ext}"'},
    )


@app.get("/api/runs/{key}/export/{fmt}")
def export(key: str, fmt: Literal["json", "csv", "md"]):
    r = store.record(key)
    r["human_reviews"] = [v for v in store.items("reviews") if v["run"] == key]
    r["preferences"] = [v for v in store.items("preferences") if v["run"] == key]
    if r["config"].get("dataset"):
        r["dataset_version"] = store.item("datasets", r["config"]["dataset"])
    if r["kind"] == "dpo":
        r["preference_dataset"] = [
            store.item("preferences", k) for k in r["config"]["preferences"]
        ]
    if fmt == "json":
        return download(key, fmt, json.dumps(r, indent=2), "application/json")
    result = r["result"] or {}
    if fmt == "csv":
        rows = (
            result.get("rows")
            or result.get("trajectory")
            or r["events"]
            or [dict(status=r["status"])]
        )
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf, fieldnames=sorted(set().union(*(x.keys() for x in rows)))
        )
        writer.writeheader()
        for x in rows:
            writer.writerow(
                {
                    k: json.dumps(v) if isinstance(v, (list, dict)) else v
                    for k, v in x.items()
                }
            )
        return download(key, fmt, buf.getvalue(), "text/csv")
    sections = [
        f"# {r['kind'].title()} experiment",
        f"{key} · {r['created']} · {r['status']}",
        "## Protocol",
        "```json\n" + json.dumps(r["config"], indent=2) + "\n```",
        "## Observations",
    ]
    if "summary" in result:
        for s in result["summary"]:
            sections.append(
                f"- {s['model']} / {s['category']}: {s['correct_trials']} correct of {s['scored_trials']} scored trials; {s['n_tasks']} distinct items."
            )
    elif r["kind"] == "study" and "comparisons" in result:
        for paired_result in result["comparisons"]:
            sections.append(f"### Step {paired_result['step']}")
            sections.append(
                f"{paired_result['improved']} improved, {paired_result['regressed']} regressed and {paired_result['tied']} tied. Exact paired sign-test p = {paired_result['sign_test_p']:.4g}."
            )
            sections.append(
                "| Task | Capability | Before | After | Change |\n|---|---|---:|---:|---:|"
            )
            sections.extend(
                f"| {t['task']} | {t['category']} | {t['before']:.3g} | {t['after']:.3g} | {t['delta']:+.3g} |"
                for t in paired_result["tasks"]
            )
    elif r["kind"] == "compare":
        for row in result.get("rows", []):
            sections += ["### " + row["model"], row["response"]]
    else:
        sections.append(
            "```json\n"
            + json.dumps({k: v for k, v in result.items() if k != "trace"}, indent=2)
            + "\n```"
        )
    sections += [
        "## Interpretation",
        "Results describe these prompts, checkpoints and settings. A behavioral difference alone cannot establish loss of stored knowledge. Rubric judgments depend on their human reviewer.",
        "## Human review",
        json.dumps(r["human_reviews"], indent=2),
        "## Environment",
        json.dumps(r["environment"], indent=2),
    ]
    return download(key, fmt, "\n\n".join(sections), "text/markdown")


app.mount(
    "/",
    StaticFiles(directory=Path(__file__).resolve().parents[1] / "web", html=True),
    name="workspace",
)
