"""Frozen sentence embeddings (no fine-tuning, no MASSIVE labels involved).

ENCODERS
  e5    : intfloat/multilingual-e5-base (non-instruct). Input "query: <utt>", mean pooling, L2.
          Used as a REPRESENTATION for the classical classifiers.
  labse : sentence-transformers/LaBSE. CLS pooler output + L2 (as in the original model).
          Used ONLY as the independent DIAGNOSTIC encoder for the difficulty curve.
Neither encoder's documented training data includes MASSIVE (checked 2026-11-24 against the
model cards / mE5 technical report); this cannot be fully verified for web-scale pre-training data.
"""
from __future__ import annotations

import numpy as np

ENCODERS = {
    "e5": {"name": "intfloat/multilingual-e5-base", "prefix": "query: ", "pooling": "mean"},
    "labse": {"name": "sentence-transformers/LaBSE", "prefix": "", "pooling": "pooler"},
}


def encode(texts: list[str], encoder: str, batch_size: int = 128, device: str | None = None,
           max_length: int = 64) -> tuple[np.ndarray, str]:
    """Return (L2-normalised float32 embeddings, model revision sha)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    cfg = ENCODERS[encoder]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg["name"])
    model = AutoModel.from_pretrained(cfg["name"]).to(device).eval()
    if device == "cuda":
        model = model.half()
    revision = getattr(model.config, "_commit_hash", None) or "unknown"

    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = [cfg["prefix"] + t for t in texts[i:i + batch_size]]
            enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            o = model(**enc)
            if cfg["pooling"] == "mean":
                mask = enc["attention_mask"].unsqueeze(-1).to(o.last_hidden_state.dtype)
                v = (o.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            else:
                v = o.pooler_output
            v = torch.nn.functional.normalize(v.float(), dim=-1)
            out.append(v.cpu().numpy())
    return np.concatenate(out).astype(np.float32), revision
