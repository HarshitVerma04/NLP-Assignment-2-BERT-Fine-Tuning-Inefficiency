#NLP Assignment 2: Fine-Tuning Inefficiency


---

## Problem
Full fine-tuning of BERT is computationally expensive — it updates all ~110M parameters for every task, requiring significant memory and time.

## Objective
Implement and compare parameter-efficient fine-tuning (PEFT) methods against full fine-tuning.

---

## Project Structure

```
bert/
├── config.py        # All hyperparameters in one place
├── data_utils.py    # Dataset loading (SST-2 / IMDb)
├── models.py        # Baseline, LoRA, Adapter, + Extension models
├── train_eval.py    # Shared training loop and evaluation
├── main.py          # Entry point — runs all experiments
├── requirements.txt
└── outputs/
    └── results.csv  # Auto-generated after training
```

---

## Setup

```bash
pip install -r requirements.txt
```

Python 3.9+ recommended. A GPU (CUDA) will significantly speed up training.

---

## Run

```bash
python main.py
```

By default this runs on **SST-2** (GLUE). To switch to **IMDb**, open `config.py` and set:
```python
dataset: str = "imdb"
```

---

## Experiments

| # | Model                    | Description                                            |
|---|--------------------------|--------------------------------------------------------|
| 1 | Baseline BERT (Full FT)  | All 110M params trainable — standard fine-tuning       |
| 2 | LoRA BERT                | Frozen base; low-rank ΔW on Q and V attention matrices |
| 3 | Adapter BERT             | Frozen base; bottleneck adapters after each layer      |
| 4 | [Ext] Frozen Bottom Layers | Top 4 layers + classifier trained                    |
| 5 | [Ext] Attention-Only FT  | Only attention sub-layers + classifier trained         |

---

## Key Concepts

### LoRA (Low-Rank Adaptation)
Instead of fine-tuning W ∈ ℝ^{d×d}, LoRA learns two small matrices:
```
ΔW = B · A    where B ∈ ℝ^{d×r}, A ∈ ℝ^{r×d}, r ≪ d
```
For r=8 on bert-base: ~295k trainable params vs 110M (0.27%).

### Adapter Layers
Bottleneck layers inserted after each transformer encoder layer:
```
x → LayerNorm → Linear(d→m) → GELU → Linear(m→d) → + residual
```
For m=64 on bert-base (12 layers): ~1.2M trainable params (1.1%).

---

## Configuration

All hyperparameters live in `config.py`:

| Parameter              | Default | Description                      |
|------------------------|---------|----------------------------------|
| `dataset`              | `sst2`  | Dataset: `sst2` or `imdb`        |
| `batch_size`           | 16      | Samples per batch                |
| `num_epochs`           | 3       | Training epochs                  |
| `learning_rate`        | 2e-5    | AdamW learning rate              |
| `lora_r`               | 8       | LoRA rank                        |
| `lora_alpha`           | 16      | LoRA scaling factor              |
| `adapter_hidden_size`  | 64      | Adapter bottleneck dimension     |
| `freeze_bottom_layers` | 8       | Layers frozen in extension A     |
