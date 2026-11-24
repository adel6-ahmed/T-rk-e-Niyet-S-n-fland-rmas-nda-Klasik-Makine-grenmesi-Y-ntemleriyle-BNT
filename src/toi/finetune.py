"""Fine-tuned BERTurk neural reference baseline (known intents only).

Protocol (fixed in advance, no tuning on test or on unknowns):
  * checkpoint dbmdz/bert-base-turkish-cased, max_len 64, AdamW lr 3e-5, wd 0.01, batch 32,
    linear schedule with 10% warmup, 5 epochs, fp16 on GPU.
  * 10% of KNOWN train (stratified, seeded) is an internal holdout; the epoch with the best holdout
    macro-F1 is kept (early stopping by model selection).
  * official KNOWN dev is used only for conformal calibration (same as the classical pipelines).
  * unknown score = 1 - max softmax probability (directly comparable with the LR pipelines).
"""
from __future__ import annotations

import time

import numpy as np

CHECKPOINT = "dbmdz/bert-base-turkish-cased"
HP = {"max_len": 64, "lr": 3e-5, "weight_decay": 0.01, "batch_size": 32, "epochs": 5, "warmup": 0.1,
      "holdout_frac": 0.1}


def _set_seed(seed: int):
    import random

    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_and_score(train_texts, train_labels, score_sets: dict, seed: int = 0, device: str | None = None,
                    epochs: int | None = None, log=print):
    """Fine-tune on known train; return (classes, {name: (pred_labels, scores)}, info)."""
    import torch
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    _set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    epochs = epochs or HP["epochs"]
    classes = np.array(sorted(set(train_labels)))
    cidx = {c: i for i, c in enumerate(classes)}
    y = np.array([cidx[c] for c in train_labels])
    X = np.asarray(train_texts, dtype=object)
    tr_i, ho_i = train_test_split(np.arange(len(X)), test_size=HP["holdout_frac"], stratify=y, random_state=seed)

    tok = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, num_labels=len(classes)).to(device)

    def batches(idx_texts, labels=None, shuffle=False, rng=None):
        order = np.arange(len(idx_texts))
        if shuffle:
            rng.shuffle(order)
        for i in range(0, len(order), HP["batch_size"]):
            b = order[i:i + HP["batch_size"]]
            enc = tok(list(idx_texts[b]), padding=True, truncation=True, max_length=HP["max_len"],
                      return_tensors="pt").to(device)
            yield enc, (torch.tensor(labels[b], dtype=torch.long, device=device) if labels is not None else None)

    def predict_proba(texts):
        model.eval()
        out = []
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=(device == "cuda")):
            for enc, _ in batches(np.asarray(texts, dtype=object)):
                out.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
        return np.concatenate(out)

    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    steps = epochs * int(np.ceil(len(tr_i) / HP["batch_size"]))
    sched = get_linear_schedule_with_warmup(opt, int(HP["warmup"] * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    rng = np.random.default_rng(seed)
    best_f1, best_state, best_epoch = -1.0, None, -1
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for enc, lab in batches(X[tr_i], y[tr_i], shuffle=True, rng=rng):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
                loss = model(**enc, labels=lab).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        f1 = f1_score(y[ho_i], predict_proba(X[ho_i]).argmax(1), average="macro")
        log(f"  epoch {ep + 1}/{epochs} holdout macro-F1 {f1:.4f} ({time.time() - t0:.0f}s)")
        if f1 > best_f1:
            best_f1, best_epoch = f1, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    results = {}
    for name, texts in score_sets.items():
        P = predict_proba(texts)
        results[name] = (classes[P.argmax(1)], 1.0 - P.max(1))
    info = {"best_epoch": best_epoch, "holdout_macro_f1": float(best_f1), "train_seconds": round(time.time() - t0, 1),
            "n_train": int(len(tr_i)), "n_holdout": int(len(ho_i)), "seed": seed, "checkpoint": CHECKPOINT, **HP}
    del model
    torch.cuda.empty_cache()
    return classes, results, info
