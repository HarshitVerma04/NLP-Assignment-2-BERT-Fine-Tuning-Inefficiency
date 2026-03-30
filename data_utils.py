"""
data_utils.py
-------------
Dataset loading, tokenization, and DataLoader construction.
Supports SST-2 (via GLUE) and IMDb.
"""

from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


def get_data_loaders(config):
    """
    Returns:
        train_loader, val_loader, tokenizer
    """
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    if config.dataset == "sst2":
        raw = load_dataset("glue", "sst2")
        text_col = "sentence"
        train_split, val_split = "train", "validation"
    elif config.dataset == "imdb":
        raw = load_dataset("imdb")
        text_col = "text"
        train_split, val_split = "train", "test"
    else:
        raise ValueError(f"Unsupported dataset: {config.dataset}")

    def tokenize_fn(batch):
        return tokenizer(
            batch[text_col],
            padding="max_length",
            truncation=True,
            max_length=config.max_length,
        )


    remove_cols = [c for c in raw[train_split].column_names if c not in ("label",)]

    train_ds = raw[train_split].map(tokenize_fn, batched=True, remove_columns=remove_cols)
    val_ds   = raw[val_split].map(tokenize_fn,   batched=True, remove_columns=remove_cols)

    # SST-2 limit
    if config.dataset == "sst2":
        train_ds = train_ds.select(range(min(8000, len(train_ds))))
        val_ds   = val_ds.select(range(min(1000, len(val_ds))))

    # IMDb limit
    if config.dataset == "imdb":
        train_ds = train_ds.select(range(min(5000, len(train_ds))))
        val_ds   = val_ds.select(range(min(1000, len(val_ds))))

    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    val_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,   
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    return train_loader, val_loader, tokenizer