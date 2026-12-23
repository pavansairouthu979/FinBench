from dataset import load
from pathlib import Path
import json

if __name__ == "__main__":
    for split in ["train", "test"]:
        examples = [row for row in load(split, 0) if row[0].strip() and row[1].strip()]
        path = Path(".data") / (split + ".numeric.json")
        path.write_text(json.dumps(examples), encoding="utf8")
        print(path, len(examples))
