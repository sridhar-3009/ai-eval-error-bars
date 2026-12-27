"""Run Ollama models on a fixed GSM8K sample, several times, and grade each answer.

One row per (model, question, run) is appended to data/raw/<model>_T<temp>.csv.
The script is resumable: rows already in the file are skipped, so you can stop it
with Ctrl-C and start it again.

Example:
    python src/run_eval.py --models qwen2.5:1.5b llama3.2 --runs 10 --temperature 0.7
"""

import argparse
import csv
import re
import time
from pathlib import Path

import requests
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OLLAMA = "http://localhost:11434/api/generate"

PROMPT = (
    "Solve the maths problem. Think step by step, then give the final answer "
    "on the last line in the form 'Answer: <number>'.\n\n"
    "Problem: {question}\n"
)

FIELDS = ["model", "question_id", "run", "temperature", "seed", "correct",
          "pred", "gold", "seconds", "output_tokens", "response"]


def load_questions(n, sample_seed):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    ds = ds.shuffle(seed=sample_seed).select(range(n))
    out = []
    for i, row in enumerate(ds):
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"question_id": i, "question": row["question"], "gold": gold})
    return out


NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def extract_number(text):
    """Take the number after 'Answer:' if present, otherwise the last number in the text."""
    m = re.findall(r"[Aa]nswer\s*[:：]?\s*\**\s*(" + NUM + ")", text)
    if not m:
        m = re.findall(NUM, text)
    if not m:
        return None
    return m[-1].replace("$", "").replace(",", "").rstrip(".")


def is_correct(pred, gold):
    if pred is None:
        return 0
    try:
        return int(abs(float(pred) - float(gold)) < 1e-6)
    except ValueError:
        return 0


def ask(model, question, temperature, seed, max_tokens):
    r = requests.post(OLLAMA, json={
        "model": model,
        "prompt": PROMPT.format(question=question),
        "stream": False,
        "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens},
    }, timeout=600)
    r.raise_for_status()
    j = r.json()
    return j["response"], j.get("eval_count", 0)


def done_keys(path):
    if not path.exists():
        return set()
    with path.open() as f:
        return {(int(r["question_id"]), int(r["run"])) for r in csv.DictReader(f)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--n", type=int, default=200, help="number of questions")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--sample-seed", type=int, default=2026, help="which questions are chosen")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--out-dir", default=str(RAW), help="where the CSVs go (data/raw_full for the 1,319-question run)")
    a = p.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(a.n, a.sample_seed)

    for model in a.models:
        path = out_dir / f"{model.replace(':', '-').replace('/', '-')}_T{a.temperature}.csv"
        done = done_keys(path)
        new = not path.exists()
        total = a.n * a.runs
        print(f"{model} T={a.temperature}: {len(done)}/{total} already done", flush=True)
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            # loop runs on the outside so stopping early still leaves complete runs
            for run in range(a.runs):
                hits = 0
                t_run = time.time()
                for q in questions:
                    if (q["question_id"], run) in done:
                        continue
                    seed = 1000 * run + q["question_id"]
                    t0 = time.time()
                    text, ntok = ask(model, q["question"], a.temperature, seed, a.max_tokens)
                    pred = extract_number(text)
                    c = is_correct(pred, q["gold"])
                    hits += c
                    w.writerow({"model": model, "question_id": q["question_id"], "run": run,
                                "temperature": a.temperature, "seed": seed, "correct": c,
                                "pred": pred, "gold": q["gold"],
                                "seconds": round(time.time() - t0, 2),
                                "output_tokens": ntok, "response": text})
                    f.flush()
                print(f"  run {run}: {hits} new correct, {time.time() - t_run:.0f}s", flush=True)


if __name__ == "__main__":
    main()
