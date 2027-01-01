"""Immutable audited captions. No fallback to the original teacher data."""
import json, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INDEX = ROOT.parent / "data" / "audited_indexes"
HASHES = {
    "train.jsonl":"e76ad3acc21a256d5a26ff8596ae15d4ae8ff4ac0966f3fffac6beb91d50c6cb",
    "val.jsonl":"dd0b5e00b2c999b1e8bb0a1237afddb977569f1349e225098bb29c76b1c5b5a7",
    "sfsd-train-caption-index.json":"f3700e01520e4dcd6098c0b9a1e70a0d98eb9d119866e85da94237184fb99595",
}
for name, digest in HASHES.items():
    assert hashlib.sha256((INDEX/name).read_bytes()).hexdigest()==digest, name
CAPTION_INDEX=json.loads((INDEX/"sfsd-train-caption-index.json").read_text())

def records(split):
    assert split in ("train","val")
    with (INDEX/(split+".jsonl")).open(encoding="utf-8") as f:
        for line in f:
            row=json.loads(line)
            assert row["split"]==split
            yield row

def teacher_caption(row):
    k=CAPTION_INDEX.get(row["sample_id"],0) if row["split"]=="train" and row["dataset"]=="sfsd" else 0
    return row["captions"][k]
