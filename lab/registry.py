"""Immutable upstream revisions. Local adapters always refer to an entry here."""

import json
import os
import re
from pathlib import Path
from huggingface_hub import snapshot_download

MODELS = {
    "base": ("HuggingFaceTB/SmolLM2-1.7B", "effd688a12921b4cc83e3312b6feb579f70f9c71"),
    "instruct": (
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "31b70e2e869a7173562077fd711b654946d38674",
    ),
}
FAMILY = "SmolLM2 1.7B"
CONTEXT = 8192
VOCAB = 49152
LAYERS = 24
WIDTH = 2048
# A profile describes a verified, unquantized Llama-compatible sibling pair.
if os.getenv("INSIDE_PROFILE"):
    profile = json.loads(Path(os.environ["INSIDE_PROFILE"]).read_text())
    FAMILY = profile["family"]
    CONTEXT, VOCAB, LAYERS, WIDTH = (
        int(profile[k]) for k in ("context", "vocab", "layers", "width")
    )
    MODELS = {
        k: (profile[k]["repo"], profile[k]["revision"]) for k in ("base", "instruct")
    }
    if not all(re.fullmatch(r"[0-9a-f]{40}", rev) for _, rev in MODELS.values()):
        raise ValueError(
            "Family profiles require immutable full upstream commit hashes"
        )
    if not os.getenv("INSIDE_HOME"):
        raise ValueError("Select a separate INSIDE_HOME for an additional model family")
FILES = [
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "merges.txt",
    "vocab.json",
]


def snapshot(key, download=False):
    repo, revision = MODELS[key]
    path = Path(
        snapshot_download(
            repo, revision=revision, allow_patterns=FILES, local_files_only=not download
        )
    )
    for name in [
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]:
        if not (path / name).is_file():
            raise FileNotFoundError(f"Missing {key}/{name}. Run ./setup.sh models")
    config = json.loads((path / "config.json").read_text())
    expected = {
        "model_type": "llama",
        "max_position_embeddings": CONTEXT,
        "vocab_size": VOCAB,
        "num_hidden_layers": LAYERS,
        "hidden_size": WIDTH,
    }
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Checkpoint architecture differs from the family profile")
    return path


if __name__ == "__main__":
    for key in MODELS:
        print(key, snapshot(key, True), flush=True)
