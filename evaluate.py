import argparse, json
from pathlib import Path
import engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    engine.setup()
    count = args.limit or len(engine.data)
    if not 1 <= count <= len(engine.data):
        parser.error(f"Choose 0 through {len(engine.data)}")
    modes = engine.modes if engine.adapted else engine.modes[:-1]
    result = dict(questions=count, corpus=len(engine.data), runs={})
    for mode in modes:
        result["runs"][mode] = engine.evaluate(mode, count)
        print(result["runs"][mode][0], flush=True)
        Path("data").mkdir(exist_ok=True)
        Path("data/report.json").write_text(
            json.dumps(result, indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    main()
