"""Fine-tuning a multilingual transformer for binary sentiment.

Needs the optional `gpu` extra (torch, transformers). Imported lazily so the tests and
CI, which do not install torch, never import this module's heavy dependencies.
The epoch is chosen on validation macro-F1 only; the test set is scored at every epoch
for logging but never used for selection.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .metrics import macro_f1

MODEL_NAME = "xlm-roberta-base"


@dataclass
class FineTuneResult:
    model_name: str
    best_epoch: int
    val_macro_f1_per_epoch: list[float]
    test_proba_pos: np.ndarray
    train_seconds: float
    gpu: str
    peak_gpu_mem_gb: float
    config: dict = field(default_factory=dict)


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fine_tune(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    model_name: str = MODEL_NAME,
    epochs: int = 2,
    lr: float = 2e-5,
    batch_size: int = 32,
    max_len: int = 96,
    seed: int = 42,
    warmup_ratio: float = 0.06,
) -> FineTuneResult:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. This run is meant for the local GPU.")
    _set_seed(seed)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)

    def encode(df: pd.DataFrame) -> dict[str, torch.Tensor]:
        enc = tokenizer(
            df["text"].tolist(),
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    tr_enc, va_enc, te_enc = encode(train), encode(val), encode(test)
    tr_y = torch.tensor(train["y"].to_numpy(), dtype=torch.long)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = (len(train) + batch_size - 1) // batch_size
    sched = get_linear_schedule_with_warmup(
        optim,
        num_warmup_steps=int(warmup_ratio * steps_per_epoch * epochs),
        num_training_steps=steps_per_epoch * epochs,
    )

    @torch.no_grad()
    def predict_proba(enc: dict[str, torch.Tensor]) -> np.ndarray:
        model.eval()
        out = []
        for i in range(0, enc["input_ids"].shape[0], 256):
            ids = enc["input_ids"][i : i + 256].to(device)
            mask = enc["attention_mask"][i : i + 256].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask).logits
            out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu())
        model.train()
        return torch.cat(out).numpy()

    gen = torch.Generator().manual_seed(seed)
    val_f1: list[float] = []
    test_probs: list[np.ndarray] = []
    start = time.time()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for _epoch in range(epochs):
        perm = torch.randperm(len(train), generator=gen)
        for s in range(steps_per_epoch):
            idx = perm[s * batch_size : (s + 1) * batch_size]
            ids = tr_enc["input_ids"][idx].to(device)
            mask = tr_enc["attention_mask"][idx].to(device)
            labels = tr_y[idx].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
        val_p = predict_proba(va_enc)
        val_f1.append(macro_f1(val["y"].to_numpy(), (val_p >= 0.5).astype(int)))
        test_probs.append(predict_proba(te_enc))

    best_epoch = int(np.argmax(val_f1))
    return FineTuneResult(
        model_name=model_name,
        best_epoch=best_epoch + 1,
        val_macro_f1_per_epoch=val_f1,
        test_proba_pos=test_probs[best_epoch],
        train_seconds=time.time() - start,
        gpu=torch.cuda.get_device_name(0),
        peak_gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
        config={
            "epochs": epochs,
            "lr": lr,
            "batch_size": batch_size,
            "max_len": max_len,
            "seed": seed,
            "warmup_ratio": warmup_ratio,
            "precision": "bf16 autocast",
        },
    )
