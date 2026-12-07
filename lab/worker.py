import os
import sys
import threading
import time
import traceback
from . import store
from .config import Settings


def run(key):
    from .engine import compare_one, token_one, inspect
    from .evaluate import evaluate
    from .mini import miniature
    from .train import train

    rec = store.record(key)
    c = Settings(**rec["config"])
    kind = rec["kind"]

    def notify(**data):
        store.event(key, **data)

    if kind == "compare":
        return dict(rows=[compare_one(k, c, notify) for k in c.models])
    if kind == "tokens":
        return dict(rows=[token_one(k, c, notify) for k in c.models])
    if kind == "weights":
        return inspect(c, notify)
    if kind == "study":
        from .study import study

        return study(key, c, notify)
    if kind == "sensitivity":
        from .study import sensitivity

        return sensitivity(c, notify)
    if kind == "evaluate":
        return evaluate(c, notify)
    if kind in ["sft", "dpo"]:
        return train(key, c, kind, notify)
    if kind == "mini":
        return miniature(key, c, notify)
    raise ValueError("Unknown job")


if __name__ == "__main__":
    key = sys.argv[1]
    parent = int(sys.argv[2])

    def watch():
        while True:
            if os.getppid() != parent:
                os._exit(1)
            time.sleep(1)

    threading.Thread(target=watch, daemon=True).start()
    try:
        store.finish(key, "completed", run(key))
    except Exception as exc:
        traceback.print_exc()
        store.finish(key, "failed", error=str(exc))
