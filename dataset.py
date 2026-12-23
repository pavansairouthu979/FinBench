"""Download and verify FinQA files. Only the first numeric examples are sampled."""

import hashlib, json, os
from pathlib import Path
import requests

hashes = {
    "train": "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6",
    "test": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
}


def load(split, n):
    folder = Path(".data")
    folder.mkdir(exist_ok=True)
    path = folder / (split + ".json")
    if not path.exists():
        res = requests.get(
            "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/" + path.name,
            timeout=180,
        )
        res.raise_for_status()
        if hashlib.sha256(res.content).hexdigest() != hashes[split]:
            raise ValueError(
                "FinQA upstream changed. Inspect the new data before updating hashes."
            )
        path.write_bytes(res.content)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != hashes[split]:
        raise ValueError("Unexpected dataset hash")
    examples = []
    for record in json.loads(raw):
        qa = record["qa"]
        if type(qa["exe_ans"]) not in (int, float):
            continue
        examples.append(
            (
                qa["question"],
                " ".join(qa["gold_inds"].values())[:600],
                str(qa["exe_ans"]),
            )
        )
        if len(examples) == n:
            break
    return examples


def prepared(split, n):
    if n < 0:
        raise ValueError("Use 0 for all rows or a positive count")
    path = Path(".data") / (split + ".numeric.json")
    rows = (
        json.loads(path.read_text(encoding="utf8")) if path.exists() else load(split, 0)
    )
    return rows[: n or None]
