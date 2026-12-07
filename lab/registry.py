"""Immutable upstream revisions. Local adapters always refer to an entry here."""
from pathlib import Path
from huggingface_hub import snapshot_download

MODELS = {
    "base": ("HuggingFaceTB/SmolLM2-1.7B", "effd688a12921b4cc83e3312b6feb579f70f9c71"),
    "instruct": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674"),
}
FILES = ["model.safetensors", "config.json", "generation_config.json", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json"]

def snapshot(key, download=False):
    repo, revision = MODELS[key]
    path = Path(snapshot_download(repo, revision=revision, allow_patterns=FILES,
                                  local_files_only=not download))
    for name in ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"]:
        if not (path / name).is_file():
            raise FileNotFoundError(f"Missing {key}/{name}. Run ./setup.sh models")
    return path

if __name__ == "__main__":
    for key in MODELS:
        print(key, snapshot(key, True), flush=True)
