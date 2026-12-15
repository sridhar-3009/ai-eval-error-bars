# AI eval error bars

**Question:** how many benchmark questions and how many repeated runs do you need before you can trust that model A beats model B?

Most leaderboards report one score from one run. This project measures how much of a score is question-to-question variation and how much is run-to-run noise, compares ways of putting error bars on scores (CLT, Wilson, paired, clustered, bootstrap, hierarchical Bayesian), checks their coverage by simulation, and turns the result into a power-analysis tool.

## Data

4 small open models (Qwen 2.5 1.5B, Gemma 2 2B, Llama 3.2 3B, Qwen 2.5 7B) run locally with Ollama on a fixed random sample of 200 GSM8K test questions: 10 runs at temperature 0.7 and 5 at temperature 0. One row per (model, question, run) in `data/raw/`.

## Reproduce

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
ollama pull qwen2.5:1.5b gemma2:2b llama3.2 qwen2.5:7b
./run_all.sh          # resumable; about 12 hours on an Apple M5
```

## Layout

```
data/raw/        one CSV per model and temperature
data/processed/  combined table
src/run_eval.py  asks models, grades answers
notebooks/       exploration and figures
notes/           reading notes
paper/           write-up
```

Work in progress (Dec 2026 – Jan 2027).
