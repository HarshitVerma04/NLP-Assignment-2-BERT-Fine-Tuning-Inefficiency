"""
config.py
---------
Central configuration for all Part 4 experiments.
Modify values here to tune experiments without touching other files.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class TrainingConfig:
    # ── Model ────────────────────────────────────────
    model_name: str = "bert-base-uncased"
    num_labels: int = 2

    # ── Dataset ──────────────────────────────────────
    dataset: str = "sst2"       # "sst2" (fast) or "imdb" (larger)
    max_length: int = 128

    # ── Training ─────────────────────────────────────
    batch_size: int = 8
    num_epochs: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1   # fraction of steps used for LR warmup
    max_grad_norm: float = 1.0
    seed: int = 42

    # ── LoRA ─────────────────────────────────────────
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["query", "value"]
    )

    # ── Adapter ──────────────────────────────────────
    adapter_hidden_size: int = 64   # bottleneck dimension

    # ── Extensions ───────────────────────────────────
    # Number of bottom BERT layers to freeze in extension experiments
    freeze_bottom_layers: int = 8   # out of 12 total

    # ── Output ───────────────────────────────────────
    output_dir: str = "./outputs"
    device: str = "cpu"             # overridden at runtime in main.py
