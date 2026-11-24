"""Loading MASSIVE tr-TR and Turkish-aware text normalisation."""
from __future__ import annotations

import hashlib
import json
import tarfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

LOCALE = "tr-TR"
TARBALL_MEMBER = f"1.1/data/{LOCALE}.jsonl"
PARTITIONS = ("train", "dev", "test")


@dataclass(frozen=True)
class Example:
    id: str
    partition: str  # train | dev | test
    scenario: str
    intent: str
    utt: str  # raw utterance; annot_utt is never loaded (it leaks slot labels)


def turkish_lower(text: str) -> str:
    """Lowercase with Turkish dotted/dotless I rules, after NFC normalisation."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("I", "ı").replace("İ", "i")
    return text.lower()


def norm_for_dedup(text: str) -> str:
    """Normalisation used only for duplicate detection (not for features)."""
    return " ".join(turkish_lower(text).split())


def extract_locale(tarball: Path, out_path: Path) -> Path:
    """Extract only the tr-TR jsonl from the official MASSIVE 1.1 tarball.

    Reads the single member into memory and writes it to out_path, so no path
    from inside the archive is ever used on disk.
    """
    with tarfile.open(tarball, "r:gz") as tf:
        member = tf.getmember(TARBALL_MEMBER)
        if not member.isfile():
            raise ValueError(f"{TARBALL_MEMBER} is not a regular file")
        data = tf.extractfile(member).read()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    return out_path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_examples(jsonl_path: Path) -> list[Example]:
    out: list[Example] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["locale"] != LOCALE:
                raise ValueError(f"unexpected locale {r['locale']}")
            if r["partition"] not in PARTITIONS:
                raise ValueError(f"unexpected partition {r['partition']}")
            out.append(Example(str(r["id"]), r["partition"], r["scenario"], r["intent"], r["utt"]))
    return out


def taxonomy(examples: list[Example]) -> dict[str, list[str]]:
    """scenario -> sorted intents, taken from the data itself."""
    tax: dict[str, set[str]] = {}
    intent_to_scen: dict[str, str] = {}
    for e in examples:
        prev = intent_to_scen.setdefault(e.intent, e.scenario)
        if prev != e.scenario:
            raise ValueError(f"intent {e.intent} appears under {prev} and {e.scenario}")
        tax.setdefault(e.scenario, set()).add(e.intent)
    return {s: sorted(v) for s, v in sorted(tax.items())}
