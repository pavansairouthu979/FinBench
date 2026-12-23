import math, re, threading, time, json
from pathlib import Path
from contextlib import nullcontext
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from peft import PeftModel
from dataset import prepared
from modeling import load_model, prompt, torch

name = "FinBench"
modes = ["Zero-shot", "One-shot", "Retrieval", "LoRA"]
info = dict(
    heading="Financial reasoning lab",
    desc="Compare model outputs against public FinQA numerical answers.",
    task="Benchmark settings",
    action="Run benchmark",
    note="Runs locally on CPU. The first request downloads data and weights. LoRA requires python train.py.",
    fields=[
        ["mode", "Experiment", modes + ["All available"]],
        ["count", "Test questions (1–16)", "2"],
    ],
)


class Input(BaseModel):
    count: int = Field(ge=1, le=16)
    mode: str = Field(pattern="^(Zero-shot|One-shot|Retrieval|LoRA|All available)$")


lock = threading.Lock()
model = None


def correct(output, target):
    match = re.fullmatch(
        r"\s*\$?([-+]?(?:\d+(?:\.\d*)?|\.\d+))(%?)\s*", output.replace(",", "")
    )
    if not match:
        return False
    value = float(match[1]) / (100 if match[2] else 1)
    return math.isclose(value, float(target), rel_tol=0.001, abs_tol=1e-5)


def setup():
    global model, tok, data, index, documents, adapted
    if model is not None:
        return
    data = prepared("test", 0)
    index = TfidfVectorizer(stop_words="english")
    documents = index.fit_transform([row[1] for row in data])
    base, tok = load_model()
    adapted = Path("adapter/adapter_config.json").exists()
    model = PeftModel.from_pretrained(base, "adapter").eval() if adapted else base


def evaluate(mode, count):
    rows = []
    hits = tokens = found = 0
    start = time.perf_counter()
    with (
        torch.inference_mode(),
        model.disable_adapter() if adapted and mode != "LoRA" else nullcontext(),
    ):
        for i, (q, context, target) in enumerate(data[:count]):
            demo = ""
            if mode == "Retrieval":
                rank = (
                    (documents @ index.transform([q]).T)
                    .toarray()
                    .ravel()
                    .argsort()[::-1][:2]
                )
                context = " ".join(data[j][1] for j in rank)
                found += int(i in rank)
            if mode == "One-shot":
                demo = "Evidence: Revenue was 40 then 65.\nQuestion: What was the net increase?\nAnswer: 25\n"
            ids = tok.encode(prompt(q, context, demo), return_tensors="pt")
            out = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=12,
                min_new_tokens=2,
                pad_token_id=tok.eos_token_id,
            )
            tokens += out.size(1)
            answer = (
                tok.decode(out[0, ids.size(1) :], skip_special_tokens=True)
                .strip()
                .split("\n")[0]
            )
            ok = correct(answer, target)
            hits += int(ok)
            rows.append(
                [
                    q,
                    f"Predicted {answer or '(empty)'} · expected {target} · {'pass' if ok else 'miss'}",
                ]
            )
    seconds = time.perf_counter() - start
    detail = f"{hits}/{count} correct · {seconds / count:.2f}s/question · {tokens} total tokens"
    if mode == "Retrieval":
        detail += f" · evidence recall@2 {found / count:.0%}"
    return [[mode, detail, hits / count]] + rows


def run(d):
    with lock:
        setup()
        chosen = (
            (modes if adapted else modes[:-1])
            if d.mode == "All available"
            else [d.mode]
        )
        if "LoRA" in chosen and not adapted:
            from fastapi import HTTPException

            raise HTTPException(
                409, "Run python train.py and restart the server first."
            )
        rows = []
        for mode in chosen:
            rows.extend(evaluate(mode, d.count))
        return dict(
            label=d.mode,
            title=f"{len(chosen)} strategies × {d.count} questions",
            summary="Numeric match on a small ordered sample. Expand the run before drawing conclusions.",
            rows=rows,
        )


if __name__ == "__main__":
    print(json.dumps(run(Input(count=3, mode="All available")), indent=2))
