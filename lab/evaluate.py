import collections
import json
import math
import re
import shutil
import subprocess
import uuid
import mlx.core as mx
from .benchmarks import TASKS, VERSION, wilson
from .engine import effective, generate, identity, input_ids, opened

IMAGE = "python@sha256:c5ba3deef00c7758561a0f03c26f44f10589263d40e732b8748e0d1f38f6dd89"
PROTOCOL = "inside-diagnostic-1.1"


def sandbox_image():
    if not shutil.which("docker"):
        return None
    try:
        p = subprocess.run(
            ["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE],
            capture_output=True,
            text=True,
            timeout=4,
        )
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def code_score(text, image):
    if not image:
        return None
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = match[1] if match else text
    # Only the container interprets code. No volumes, devices, credentials or network.
    name = "inside-check-" + uuid.uuid4().hex
    args = [
        "docker",
        "run",
        "--pull=never",
        "--name",
        name,
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--user",
        "65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=96m",
        "--memory-swap=96m",
        "--pids-limit=12",
        "--cpus=.25",
        "--ulimit",
        "cpu=2:3",
        "--ulimit",
        "nofile=32:32",
        "--log-driver=none",
        "-i",
        image,
        "timeout",
        "5",
        "python",
        "-I",
        "-B",
        "-",
    ]
    # Parent interpreter checks actual JSON from a bounded child inside the container.
    harness = (
        "import subprocess,sys,json,tempfile,resource\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE,(4096,4096))\n"
        "with tempfile.TemporaryFile(dir='/tmp') as out:\n"
        " p=subprocess.run([sys.executable,'-I','-B','-c',"
        + repr(
            code
            + "\nimport json\nprint(json.dumps([triangular(i) for i in (0,1,4,9)]))"
        )
        + "],stdout=out,stderr=subprocess.DEVNULL,timeout=3)\n"
        " out.seek(0)\n sys.exit(0 if p.returncode==0 and json.loads(out.read(4096))==[0,1,10,45] else 1)"
    )
    args[args.index("--user") : args.index("--user")] = [
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=4m",
    ]
    try:
        p = subprocess.run(
            args,
            input=harness,
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=12,
        )
        return None if p.returncode in (125, 126, 127) else p.returncode == 0
    except subprocess.TimeoutExpired:
        return None
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=5)


def assess_one(model, tok, key, c, t, seed, image):
    row = dict(
        task=t["id"],
        category=t["category"],
        method=t["method"],
        model=key,
        seed=seed,
        question=t["prompt"],
    )
    if t["method"] == "choice":
        body = (
            t["prompt"]
            + "\n"
            + "\n".join(chr(65 + i) + ". " + x for i, x in enumerate(t["options"]))
            + "\nAnswer with the letter only.\nAnswer:"
        )
        if c.mode == "few-shot":
            demos = (
                "Which is a unit of time?\nA. metre\nB. second\nC. litre\nAnswer with the letter only.\nAnswer: B\n\n"
                "Which polygon has three sides?\nA. triangle\nB. square\nC. pentagon\nAnswer with the letter only.\nAnswer: A\n\n"
            )
            text, template = demos + body, "two shared letter-choice demonstrations v1"
        else:
            text, template = effective(tok, key, body, c.mode)
        ids = input_ids(tok, text)
        logits = model(mx.array([ids]))[0, -1].astype(mx.float32)
        labels = [
            tok.encode(" " + chr(65 + i), add_special_tokens=False)
            for i in range(len(t["options"]))
        ]
        if any(len(x) != 1 for x in labels):
            raise ValueError("Choice labels must be single tokens")
        scores = (logits - mx.logsumexp(logits))[[x[0] for x in labels]].tolist()
        pred = scores.index(max(scores))
        return dict(
            **row,
            score=pred == t["answer"],
            prompt=text,
            template=template,
            prompt_ids=ids,
            options=t["options"],
            answer=t["answer"],
            prediction=pred,
            label_ids=labels,
            log_prob=scores,
        )
    gen = generate(model, tok, key, t["prompt"], c.mode, c, seed)
    text = gen["response"]
    score = None
    if t["method"] == "json":
        try:
            score = json.loads(text) == {"colors": ["red", "blue"]}
        except ValueError:
            score = False
    if t["method"] == "code":
        score = code_score(text, image)
    words = text.lower().split()
    return dict(
        **row,
        generation=gen,
        score=score,
        rubric=t.get("rubric"),
        words=len(words),
        distinct_word_fraction=len(set(words)) / len(words) if words else None,
        polite_markers=len(
            re.findall(r"\b(please|thank you|glad to)\b", text.casefold())
        ),
        refusal_markers=len(
            re.findall(r"\b(I cannot|I can't|unable to|I decline)\b", text, re.I)
        ),
        uncertainty_markers=len(
            re.findall(r"\b(perhaps|uncertain|maybe|unsure)\b", text.lower())
        ),
    )


def summarize(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["model"], r["category"])].append(r)
    out = []
    for (key, category), rs in groups.items():
        scored = [r for r in rs if r["score"] is not None]
        by_task = collections.defaultdict(list)
        for r in scored:
            by_task[r["task"]].append(r["score"])
        means = [sum(v) / len(v) for v in by_task.values()]
        out.append(
            dict(
                model=key,
                category=category,
                n_tasks=len({r["task"] for r in rs}),
                n_scored=len(means),
                trials=len(rs),
                correct_trials=sum(r["score"] for r in scored),
                scored_trials=len(scored),
                mean=sum(means) / len(means) if means else None,
                interval=wilson(sum(means), len(means))
                if means and all(len(v) == 1 for v in by_task.values())
                else None,
            )
        )
    return out


def behavior_profile(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        if "generation" in r:
            groups[(r["model"], r["task"])].append(r)
    profile = []
    for (model, task), trials in groups.items():
        texts = [r["generation"]["response"] for r in trials]
        profile.append(
            dict(
                model=model,
                task=task,
                n=len(trials),
                mean_words=sum(r["words"] for r in trials) / len(trials),
                distinct_responses=len(set(texts)),
                uncertainty_markers=sum(r["uncertainty_markers"] for r in trials),
                polite_markers=sum(r["polite_markers"] for r in trials),
                refusal_markers=sum(r["refusal_markers"] for r in trials),
            )
        )
    return profile


def evaluate(c, notify):
    rows = []
    image = sandbox_image()

    def one(key):
        with opened(key, notify) as (model, tok, _):
            for t in TASKS:
                # Choice scoring has no sampling. Greedy generations also need only one seed.
                seeds = (
                    c.seeds[:1]
                    if c.temperature == 0 or t["method"] == "choice"
                    else c.seeds
                )
                for seed in seeds:
                    r = assess_one(model, tok, key, c, t, seed, image)
                    rows.append(r)
                    notify(
                        task=t["id"],
                        model=key,
                        score=r["score"],
                        completed_trials=len(rows),
                    )

    for key in c.models:
        one(key)
    return dict(
        suite=VERSION,
        protocol=PROTOCOL,
        models=[identity(k) for k in c.models],
        sandbox_image=image,
        rows=rows,
        summary=summarize(rows),
        behavior=behavior_profile(rows),
    )


def paired(left, right, a, b):
    if (
        left["kind"] != "evaluate"
        or right["kind"] != "evaluate"
        or any(r["status"] != "completed" for r in (left, right))
    ):
        raise ValueError("Choose two completed evaluations")
    fields = ["mode", "temperature", "top_p", "max_tokens", "seeds", "stops"]
    mismatches = [f for f in fields if left["config"][f] != right["config"][f]]
    if left["result"].get("protocol") != right["result"].get("protocol"):
        mismatches.append("scoring protocol")
    if left["result"]["suite"] != right["result"]["suite"]:
        mismatches.append("benchmark version")
    if left["result"]["sandbox_image"] != right["result"]["sandbox_image"]:
        mismatches.append("code sandbox")
    if mismatches:
        raise ValueError("Unmatched protocols: " + ", ".join(mismatches))

    def gather(run, key):
        res = collections.defaultdict(dict)
        for r in run["result"]["rows"]:
            if r["model"] == key and r["score"] is not None:
                res[(r["category"], r["task"])][r["seed"]] = int(r["score"])
        if not res:
            raise ValueError("Selected model has no scored tasks")
        return res

    x, y = gather(left, a), gather(right, b)
    data = []
    for category, task in sorted(x.keys() & y.keys()):
        i, j = x[(category, task)], y[(category, task)]
        if set(i) != set(j):
            continue
        before = sum(i.values()) / len(i)
        after = sum(j.values()) / len(j)
        data.append(
            dict(
                category=category,
                task=task,
                before=before,
                after=after,
                delta=after - before,
                n_seeds=len(i),
            )
        )
    gain = sum(r["delta"] > 0 for r in data)
    loss = sum(r["delta"] < 0 for r in data)
    n = gain + loss
    p = (
        min(1, 2 * sum(math.comb(n, i) for i in range(min(gain, loss) + 1)) / 2**n)
        if n
        else 1
    )
    return dict(
        tasks=data,
        improved=gain,
        regressed=loss,
        tied=len(data) - n,
        sign_test_p=p,
        interpretation="Exact paired sign test across non-tied tasks, assuming independent task directions. This small authored suite is a diagnostic convenience sample.",
    )
