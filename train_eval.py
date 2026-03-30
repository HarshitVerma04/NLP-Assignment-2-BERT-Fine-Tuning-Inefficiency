"""
train_eval.py
-------------
Training loop and evaluation utilities shared across all experiments.
"""

import time
import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score


def train_epoch(model, loader, optimizer, scheduler, config):
    """Run one training epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    device = config.device

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)

        optimizer.zero_grad()
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        # Handles both HF ModelOutput and plain dicts
        loss = out.loss if hasattr(out, "loss") else out["loss"]
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            filter(lambda p: p.requires_grad, model.parameters()),
            config.max_grad_norm,
        )
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, config):
    """Evaluate on a DataLoader. Returns (accuracy, macro-F1)."""
    model.eval()
    device = config.device
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].cpu().numpy()

        out    = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = out.logits if hasattr(out, "logits") else out["logits"]
        preds  = logits.argmax(dim=-1).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labels)

    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="macro")
    return acc, f1


def run_experiment(model, train_loader, val_loader, config, label: str = ""):
    """
    Full training loop for one experiment.

    Returns:
        best_acc (float), best_f1 (float), elapsed_seconds (float)
    """
    num_steps    = len(train_loader) * config.num_epochs
    warmup_steps = int(num_steps * config.warmup_ratio)

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_steps,
    )

    best_acc = best_f1 = 0.0
    start = time.time()

    for epoch in range(1, config.num_epochs + 1):
        avg_loss       = train_epoch(model, train_loader, optimizer, scheduler, config)
        acc, f1        = evaluate(model, val_loader, config)
        elapsed_so_far = time.time() - start
        print(
            f"  [{label}] Epoch {epoch}/{config.num_epochs} | "
            f"loss={avg_loss:.4f}  acc={acc:.4f}  f1={f1:.4f}  "
            f"({elapsed_so_far:.0f}s elapsed)"
        )
        if acc > best_acc:
            best_acc, best_f1 = acc, f1

    total_elapsed = time.time() - start
    return best_acc, best_f1, total_elapsed
