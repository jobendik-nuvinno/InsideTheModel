from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, model_validator

from .registry import VOCAB, LAYERS


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    models: list[str] = Field(
        default_factory=lambda: ["base", "instruct"], min_length=1, max_length=16
    )
    prompt: str = Field(
        default="Explain why a shadow changes length during the day.",
        min_length=1,
        max_length=12000,
    )
    mode: Literal["natural", "controlled", "few-shot", "benchmark"] = "natural"
    temperature: float = Field(0, ge=0, le=2)
    top_p: float = Field(1, gt=0, le=1)
    max_tokens: int = Field(64, ge=1, le=1024)
    seed: int = Field(42, ge=0, le=2147483647)
    stops: list[str] = Field(default_factory=list, max_length=12)
    seeds: list[int] = Field(default_factory=lambda: [42], min_length=1, max_length=8)
    dataset: str = ""
    steps: int = Field(4, ge=1, le=10000)
    batch: int = Field(1, ge=1, le=8)
    accumulation: int = Field(1, ge=1, le=32)
    lr: float = Field(0.0002, gt=0, le=0.05)
    layers: int = Field(2, ge=1, le=LAYERS)
    rank: int = Field(4, ge=1, le=64)
    scale: float = Field(4, gt=0, le=128)
    every: int = Field(2, ge=1, le=10000)
    beta: float = Field(0.1, gt=0, le=2)
    preferences: list[str] = Field(default_factory=list, max_length=1024)
    layer: int = Field(LAYERS - 1, ge=0, le=LAYERS - 1)
    group: Literal[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    ] = "q_proj"
    selected: int | None = Field(None, ge=0, lt=VOCAB)
    prefix_ids: list[int] = Field(default_factory=list, max_length=1024)
    parent: str = ""
    mini_stage: Literal["initialize", "pretrain", "sft", "inspect"] = "initialize"
    corpus: Literal["pattern", "prose"] = "pattern"
    vocab: int = Field(96, ge=96, le=256)
    context: int = Field(32, ge=4, le=128)
    width: int = Field(32, ge=4, le=128)
    heads: int = Field(4, ge=1, le=16)
    depth: int = Field(2, ge=1, le=6)
    ff: int = Field(64, ge=4, le=512)

    @model_validator(mode="after")
    def consistent(self):
        if self.width % self.heads:
            raise ValueError("Embedding width must divide evenly into heads")
        if any(not x for x in self.stops):
            raise ValueError("Stop strings must contain text")
        if len(set(self.models)) != len(self.models):
            raise ValueError("Select distinct models")
        if len(set(self.seeds)) != len(self.seeds) or any(
            not 0 <= x <= 2147483647 for x in self.seeds
        ):
            raise ValueError(
                "Evaluation seeds must be unique nonnegative 32-bit integers"
            )
        if any(not 0 <= x < VOCAB for x in self.prefix_ids):
            raise ValueError("Invalid token ID")
        return self
