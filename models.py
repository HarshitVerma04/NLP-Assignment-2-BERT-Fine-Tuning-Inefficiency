"""
models.py
---------
Three BERT variants for Part 4 (Fine-Tuning Inefficiency):

  1. BaselineBert   – standard full fine-tuning (all 110M params trainable)
  2. LoraBert       – LoRA applied to Q and V attention projections via PEFT
  3. AdapterBert    – bottleneck adapter layers injected after each encoder layer
                      via forward hooks; only adapters + classifier trained

Each model exposes a consistent interface:
    model(input_ids, attention_mask, labels)  →  HuggingFace ModelOutput
    model.parameters()                        →  standard PyTorch iterator

Helper: count_params(model)  →  (total, trainable)
"""


import torch
import torch.nn as nn
from transformers import BertForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType


# ══════════════════════════════════════════════════════════════════
# 1. Baseline – full fine-tuning
# ══════════════════════════════════════════════════════════════════

def get_baseline_bert(config):
    """All 110M parameters are trainable."""
    model = BertForSequenceClassification.from_pretrained(
        config.model_name, num_labels=config.num_labels
    )
    return model


# ══════════════════════════════════════════════════════════════════
# 2. LoRA – Low-Rank Adaptation via PEFT
# ══════════════════════════════════════════════════════════════════

def get_lora_bert(config):
    """
    Adds trainable low-rank matrices (rank r) alongside the frozen Q and V
    weight matrices in every attention layer.

    ΔW = BA  where B ∈ R^{d×r}, A ∈ R^{r×d}, r << d

    Trainable params ≈ 2 × num_layers × 2 × (d × r + r × d)
    For bert-base (d=768, r=8, 12 layers): ~295k trainable vs 110M total
    """
    model = BertForSequenceClassification.from_pretrained(
        config.model_name, num_labels=config.num_labels
    )
    peft_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        bias="none",
    )
    model = get_peft_model(model, peft_cfg)
    return model


# ══════════════════════════════════════════════════════════════════
# 3. Adapter – bottleneck adapter layers
# ══════════════════════════════════════════════════════════════════

class BertAdapter(nn.Module):
    """
    Bottleneck adapter (Houlsby et al., 2019):
        x → LayerNorm → Linear(d, m) → GELU → Linear(m, d) → + residual

    Near-identity initialization ensures stable early training.
    Trainable params per adapter: 2 × (d × m + m) ≈ 2dm
    """

    def __init__(self, hidden_size: int, adapter_size: int):
        super().__init__()
        self.norm    = nn.LayerNorm(hidden_size)
        self.down    = nn.Linear(hidden_size, adapter_size)
        self.act     = nn.GELU()
        self.up      = nn.Linear(adapter_size, hidden_size)

        # Near-identity initialization
        nn.init.normal_(self.down.weight, std=1e-3)
        nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.up.weight,   std=1e-3)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.act(self.down(self.norm(x)))) + x


class AdapterBert(nn.Module):
    """
    BERT-base with one bottleneck adapter inserted after each of the
    12 encoder layers via PyTorch forward hooks.

    Frozen:   bert.embeddings, bert.encoder.layer[*] (all 12 layers)
    Trainable: adapters[*] (12 adapters) + bert_clf.classifier
    """

    def __init__(self, config):
        super().__init__()
        self.bert_clf = BertForSequenceClassification.from_pretrained(
            config.model_name, num_labels=config.num_labels
        )
        hidden_size = self.bert_clf.config.hidden_size         # 768
        num_layers  = self.bert_clf.config.num_hidden_layers   # 12

        # ── Freeze all BERT parameters ────────────────────────
        for p in self.bert_clf.bert.parameters():
            p.requires_grad = False

        # ── Unfreeze classifier head ──────────────────────────
        for p in self.bert_clf.classifier.parameters():
            p.requires_grad = True

        # ── Create one adapter per encoder layer ──────────────
        self.adapters = nn.ModuleList([
            BertAdapter(hidden_size, config.adapter_hidden_size)
            for _ in range(num_layers)
        ])

        # ── Register forward hooks ────────────────────────────
        # Each hook runs immediately after the BertLayer forward and
        # passes the hidden states through the corresponding adapter.
        self._hooks: list = []
        encoder_layers = self.bert_clf.bert.encoder.layer
        for i, bert_layer in enumerate(encoder_layers):
            hook = bert_layer.register_forward_hook(self._make_hook(i))
            self._hooks.append(hook)

    def _make_hook(self, layer_idx: int):
        """Returns a hook that applies adapter[layer_idx] to hidden states."""
        def hook(module, inputs, output):
            # Handle both tuple and tensor outputs
            if isinstance(output, tuple):
                adapted = self.adapters[layer_idx](output[0])
                return (adapted,) + output[1:]
            else:
                return self.adapters[layer_idx](output)
        return hook
    

    def forward(self, input_ids, attention_mask, labels=None):
        return self.bert_clf(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

    def remove_hooks(self):
        """Call this after training to deregister all forward hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def __del__(self):
        self.remove_hooks()


def get_adapter_bert(config):
    return AdapterBert(config)


# ══════════════════════════════════════════════════════════════════
# Extension A – Freeze bottom N layers of full fine-tuning
# ══════════════════════════════════════════════════════════════════

def get_frozen_layers_bert(config):
    """
    Extension: freeze the bottom `freeze_bottom_layers` encoder layers.
    Only top layers + classifier are trained.
    """
    model = BertForSequenceClassification.from_pretrained(
        config.model_name, num_labels=config.num_labels
    )
    # Freeze embeddings
    for p in model.bert.embeddings.parameters():
        p.requires_grad = False

    # Freeze bottom N encoder layers
    n = config.freeze_bottom_layers
    for i, layer in enumerate(model.bert.encoder.layer):
        if i < n:
            for p in layer.parameters():
                p.requires_grad = False
    return model


# ══════════════════════════════════════════════════════════════════
# Extension B – Train only attention layers (freeze FFN)
# ══════════════════════════════════════════════════════════════════

def get_attention_only_bert(config):
    """
    Extension: freeze everything except the attention sub-layers and
    the final classifier.
    """
    model = BertForSequenceClassification.from_pretrained(
        config.model_name, num_labels=config.num_labels
    )
    # Freeze all first
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze attention projections (query, key, value, output) in each layer
    for layer in model.bert.encoder.layer:
        for p in layer.attention.parameters():
            p.requires_grad = True

    # Unfreeze classifier
    for p in model.classifier.parameters():
        p.requires_grad = True

    return model


# ══════════════════════════════════════════════════════════════════
# Utility
# ══════════════════════════════════════════════════════════════════

def count_params(model) -> tuple:
    """Returns (total_params, trainable_params)."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
