import fcntl
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from . import store


class Queue:
    def __init__(self):
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.process = None
        self.current = None
        self.closing = False
        self.lease = (store.ROOT / "server.lock").open("a+")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another laboratory server owns this storage directory")
        with store.db() as c:
            c.execute(
                "UPDATE runs SET status='interrupted',error='Server stopped before completion' WHERE status IN ('running','queued')"
            )

    def submit(self, kind, config):
        with self.lock:
            key = store.create(kind, config)
            self.pool.submit(self.execute, key)
            return key

    def execute(self, key):
        with self.lock:
            if self.closing or store.record(key)["status"] != "queued":
                return
            store.finish(key, "running")
            self.current = key
            logdir = store.ROOT / "logs"
            logdir.mkdir(exist_ok=True)
            try:
                with (logdir / (key + ".log")).open("w") as log:
                    self.process = subprocess.Popen(
                        [sys.executable, "-m", "lab.worker", key, str(os.getpid())],
                        stdout=log,
                        stderr=log,
                    )
            except OSError as exc:
                store.finish(key, "failed", error=str(exc))
                self.current = None
                return
            child = self.process
        code = child.wait()
        with self.lock:
            store.finish(
                key, "failed", error=f"Worker exited ({code}). See logs/{key}.log"
            )
            rec = store.record(key)
            for ev in rec["events"]:
                if "child" in ev:
                    store.finish(ev["child"], "interrupted", error="Parent study ended")
            self.current = self.process = None

    def cancel(self, key):
        with self.lock:
            target = store.record(key)
            if target["status"] not in ("queued", "running"):
                return
            if self.current and self.current != key:
                parent = store.record(self.current)
                if any(e.get("child") == key for e in parent["events"]):
                    store.finish(key, "canceled", error="Canceled by operator")
                    key = self.current
            store.finish(key, "canceled", error="Canceled by operator")
            if self.current == key and self.process:
                self.process.terminate()

    def close(self):
        with self.lock:
            self.closing = True
            if self.process:
                self.process.terminate()
            with store.db() as c:
                c.execute(
                    "UPDATE runs SET status='interrupted' WHERE status IN ('running','queued')"
                )
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.lease.close()
