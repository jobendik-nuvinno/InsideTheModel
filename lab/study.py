"""A durable base → train → checkpoint evaluation workflow in one MLX worker."""

from . import store
from .evaluate import evaluate, paired
from .train import train


def study(key, c, notify):
    baseline = c.model_copy(update={"models": ["base"]})
    records = {}

    def stage(name, kind, config, work):
        child = store.create(kind, config.model_dump())
        records[name] = child
        store.finish(child, "running")
        notify(phase=name, child=child)

        def log(**data):
            store.event(child, **data)
            notify(phase=name, **data)

        try:
            result = work(child, log)
            store.finish(child, "completed", result)
            return store.record(child)
        except Exception as exc:
            store.finish(child, "failed", error=str(exc))
            raise

    base = stage(
        "baseline", "evaluate", baseline, lambda child, log: evaluate(baseline, log)
    )
    training = c.model_copy(update={"parent": "base", "models": ["base"]})
    fit = stage(
        "training",
        "sft",
        training,
        lambda child, log: train(child, training, "sft", log),
    )
    tuned = c.model_copy(update={"models": fit["result"]["checkpoints"]})
    after = stage(
        "checkpoints", "evaluate", tuned, lambda child, log: evaluate(tuned, log)
    )
    trajectory = []
    for summary in base["result"]["summary"] + after["result"]["summary"]:
        if summary["n_scored"]:
            model = summary["model"]
            trajectory.append(
                dict(step=0 if model == "base" else int(model.split(".")[1]), **summary)
            )
    return dict(
        records=records,
        trajectory=trajectory,
        categories=sorted({r["category"] for r in trajectory}),
        comparisons=[
            dict(step=int(m.split(".")[1]), **paired(base, after, "base", m))
            for m in tuned.models
        ],
    )
