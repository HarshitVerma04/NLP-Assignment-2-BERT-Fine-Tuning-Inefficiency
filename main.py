"""
main.py
------

Runs three core experiments + two extensions on BERT (bert-base-uncased):
  1. Baseline        – full fine-tuning (all params trainable)
  2. LoRA            – Low-Rank Adaptation (PEFT)
  3. Adapter         – bottleneck adapter layers (frozen BERT)
  4. Frozen Layers   – [Extension] top-4 layers + classifier trained
  5. Attention-Only  – [Extension] only attention sub-layers trained

Dataset: SST-2 (default) or IMDb — set in config.py

Usage:
    pip install -r requirements.txt
    python main.py
"""

import os
import random
import torch
import numpy as np
import pandas as pd

from config import TrainingConfig
from data_utils import get_data_loaders
from models import (
    get_baseline_bert,
    get_lora_bert,
    get_adapter_bert,
    get_frozen_layers_bert,
    get_attention_only_bert,
    count_params,
)
from train_eval import run_experiment


# ── Reproducibility ───────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Experiment registry ───────────────────────────────────────────
# (label, model_factory_fn, include_in_run)
EXPERIMENTS = [
    ("Baseline BERT (Full FT)",   get_baseline_bert,       False),
    ("LoRA BERT",                 get_lora_bert,            True),
    ("Adapter BERT",              get_adapter_bert,         True),
    ("[Ext] Frozen Bottom Layers",get_frozen_layers_bert,   True),
    ("[Ext] Attention-Only FT",   get_attention_only_bert,  True),
]


def run_all():
    config = TrainingConfig()
    config.device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("Fine-Tuning Inefficiency")
    print(f"  Model   : {config.model_name}")
    print(f"  Dataset : {config.dataset.upper()}")
    print(f"  Device  : {config.device.upper()}")
    print(f"  Epochs  : {config.num_epochs}")
    print("=" * 60)

    os.makedirs(config.output_dir, exist_ok=True)

    # Data is loaded once and shared across experiments
    print("\nLoading dataset …")
    train_loader, val_loader, _ = get_data_loaders(config)
    print(f"  Train batches : {len(train_loader)}")
    print(f"  Val   batches : {len(val_loader)}")

    rows = []

    for label, model_fn, active in EXPERIMENTS:
        if not active:
            continue

        print(f"\n{'─' * 60}")
        print(f"  Experiment: {label}")
        print(f"{'─' * 60}")

        set_seed(config.seed)
        model = model_fn(config).to(config.device)

        total_p, train_p = count_params(model)
        pct = 100.0 * train_p / total_p
        print(f"  Params → Total: {total_p:,} | Trainable: {train_p:,} ({pct:.2f}%)")

        best_acc, best_f1, elapsed = run_experiment(
            model, train_loader, val_loader, config, label=label
        )

        rows.append({
            "Model":             label,
            "Accuracy":          round(best_acc, 4),
            "F1 Score (macro)":  round(best_f1,  4),
            "Training Time (s)": round(elapsed,   1),
            "Trainable Params":  f"{train_p:,}",
            "Total Params":      f"{total_p:,}",
            "% Trainable":       f"{pct:.2f}%",
        })

        # Deregister hooks (AdapterBert) and free GPU memory
        if hasattr(model, "remove_hooks"):
            model.remove_hooks()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Print and save results ────────────────────────────────────
    df = pd.DataFrame(rows)
    print(f"\n\n{'=' * 60}")
    print("  FINAL RESULTS")
    print("=" * 60)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    print(df.to_string(index=False))

    out_csv = os.path.join(config.output_dir, "results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nResults saved to: {out_csv}")


if __name__ == "__main__":
    run_all()
