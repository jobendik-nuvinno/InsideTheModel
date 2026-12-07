"""SQLite handles records; tensor artifacts live under immutable experiment IDs."""

import json
import hashlib
import os
import platform
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(
    os.environ.get("INSIDE_HOME", Path(__file__).resolve().parents[1] / ".lab")
).resolve()


def now():
    return datetime.now(timezone.utc).isoformat()


def db():
    ROOT.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(ROOT / "experiments.sqlite", timeout=20)
    conn.row_factory = sqlite3.Row
    return conn


def init():
    with db() as c:
        c.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, kind TEXT, created TEXT,
          status TEXT, config TEXT, environment TEXT, result TEXT, error TEXT);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, run TEXT, time TEXT, data TEXT);
        CREATE INDEX IF NOT EXISTS run_events ON events(run,id);
        CREATE TABLE IF NOT EXISTS datasets(id TEXT PRIMARY KEY, data TEXT);
        CREATE TABLE IF NOT EXISTS preferences(id TEXT PRIMARY KEY, data TEXT);
        CREATE TABLE IF NOT EXISTS reviews(id TEXT PRIMARY KEY, data TEXT);
        """)


def environment():
    code = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob("*.py")):
        code.update(file.name.encode() + file.read_bytes())
    return dict(
        engine_sha256=code.hexdigest(),
        python=sys.version.split()[0],
        platform=platform.platform(),
        machine=platform.machine(),
        packages={
            k: version(k)
            for k in ["mlx", "mlx-lm", "transformers", "tokenizers", "numpy", "fastapi"]
        },
    )


def create(kind, config):
    key = uuid.uuid4().hex
    with db() as c:
        c.execute(
            "INSERT INTO runs VALUES(?,?,?,?,?,?,NULL,NULL)",
            (key, kind, now(), "queued", json.dumps(config), json.dumps(environment())),
        )
    return key


def finish(key, status, result=None, error=None):
    with db() as c:
        c.execute(
            "UPDATE runs SET status=?,result=?,error=? WHERE id=? AND status IN ('queued','running')",
            (status, json.dumps(result) if result is not None else None, error, key),
        )


def event(key, **data):
    with db() as c:
        c.execute(
            "INSERT INTO events(run,time,data) VALUES(?,?,?)",
            (key, now(), json.dumps(data, allow_nan=False)),
        )


def record(key):
    with db() as c:
        row = c.execute("SELECT * FROM runs WHERE id=?", (key,)).fetchone()
        if not row:
            raise ValueError("Unknown experiment")
        run = dict(row)
        for field in ["config", "environment", "result"]:
            if run[field]:
                run[field] = json.loads(run[field])
        run["events"] = [
            dict(time=r["time"], **json.loads(r["data"]))
            for r in c.execute("SELECT * FROM events WHERE run=? ORDER BY id", (key,))
        ]
        return run


def history():
    with db() as c:
        return [
            dict(r)
            for r in c.execute(
                "SELECT id,kind,created,status,error FROM runs ORDER BY created DESC"
            )
        ]


def save_item(table, key, data):
    assert table in {"datasets", "preferences", "reviews"}
    with db() as c:
        c.execute(f"INSERT OR IGNORE INTO {table} VALUES(?,?)", (key, json.dumps(data)))


def items(table):
    assert table in {"datasets", "preferences", "reviews"}
    with db() as c:
        return [
            json.loads(r[0])
            for r in c.execute(f"SELECT data FROM {table} ORDER BY rowid DESC")
        ]


def item(table, key):
    assert table in {"datasets", "preferences", "reviews"}
    with db() as c:
        row = c.execute(f"SELECT data FROM {table} WHERE id=?", (key,)).fetchone()
        if not row:
            raise ValueError(f"Unknown {table} version")
        return json.loads(row[0])
