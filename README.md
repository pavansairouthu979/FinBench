# FinBench
## Run the dataset pipeline

Use Python 3.12 in the repository root. In Windows Command Prompt use `py -3.12 -m venv .venv` then `.venv\Scripts\activate.bat`. On Linux use `python3.12 -m venv .venv` then `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python download_dataset.py
python preprocess.py
python train.py
python evaluate.py
python -m uvicorn app:app --port 8003
```

Open http://localhost:8003. Stop the server before retraining and restart it to reload the checkpoint. Use only locally generated checkpoints. Keep downloaded data and model files out of Git. Docker builds exclude these local artifacts.
### Choosing experiment size
The downloader verifies both raw splits. Preprocessing saves numeric examples under .data. Defaults train on eight examples and evaluate three, for a quick CPU check. Use `python train.py --limit 100` and `python evaluate.py --limit 20` to expand. Set either limit to 0 for its entire numeric split (6,127 train and 1,127 test in the verified version). Full CPU runs can be very slow. Training starts from the base model and replaces the adapter on completion. Evaluation writes data/report.json after each strategy. The web form remains capped at 16 questions per request.

Run small financial question-answering experiments in a browser, inspect individual predictions and export a reproducible report.

FinQA → verified train/test files → evidence selection → SmolLM2-135M-Instruct → numeric scoring and timing.

## Experiments
- Zero-shot supplies the annotated evidence directly.
- One-shot adds a single original worked example.
- Retrieval indexes the annotated evidence blocks of all numeric test questions with TF-IDF and retrieves the two highest-scoring blocks from the question alone. This restricted retrieval task is easier than searching raw filings. It reports evidence recall at two.
- LoRA updates rank-four adapters on query and value projections. Only answer tokens and the end token contribute to the training loss. By default eight numeric training examples are used once. No test examples are used for training.

Run `python train.py` before starting the app to enable LoRA. Restart after changing adapters. Run `python engine.py > report.json` to benchmark all available modes on the first three numeric test examples. Change LOCAL_MODEL to compare compatible Hugging Face causal models in separate working copies. Retrain the adapter for each base model.

Downloads [FinQA](https://github.com/czyssrs/FinQA) and [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) on first use. Allow around 400 MB of downloads beyond Python dependencies. LOCAL_MODEL also accepts a downloaded model directory. The train and test files are cached under .data with SHA-256 checks. Model weights and dataset files are excluded from Git.

### Reading results
Generation is greedy with a 12-token cap. Only the first nonempty line is scored. Numeric answers allow 0.1% relative or 0.00001 absolute error, including normalized percentages. This is a custom diagnostic, not the official FinQA score. Token totals include input and output. Times exclude model loading. Local CPU runs make no paid inference requests. Electricity and hardware cost are not measured. An incorrect answer is not necessarily a hallucination. The included report is a small smoke run and cannot establish generalization.

## Local setup
Use Linux x86-64 and Python 3.12. Run from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn app:app --port 8000
```

Open http://localhost:8000 and submit the prefilled example. Open /docs for interactive API requests. GET /api/state returns field choices and recent runs. POST /api/run accepts JSON. Only requests with a session cookie persist results.

Alternatively build with `docker build -t local-lab .` and run with `docker run --rm -p 127.0.0.1:8000:8000 local-lab`. Container history disappears on removal.

## Scope
Single-machine portfolio prototype. Browser sessions separate recent results using random cookies. SQLite retains results locally in history.db until removed. Use synthetic data only. No identity management, access controls for public hosting, billing or production monitoring. Keep bound to localhost.

### Browser verification
With the API running, install Playwright in the same environment and run the browser smoke test.
```sh
python -m pip install playwright
python -m playwright install chromium
python browser_smoke.py 8000
```
The check submits the example, reloads the session and checks for horizontal overflow at 390px.

## Historical 16-document reference run and error analysis
All four modes scored 0/3. Retrieval included the correct evidence in the top two blocks for every question. The model often copied table text or the example answer instead of calculating a result. A 12-token budget also truncated some outputs. Eight LoRA updates did not correct these failures. The small ordered sample cannot establish a reliable model ranking. The observed runtimes include CPU contention and are unsuitable for comparing infrastructure.

A useful follow-up experiment would hold out a larger random set, evaluate arithmetic tool use separately from evidence selection, and track output-format validity alongside numeric correctness.
