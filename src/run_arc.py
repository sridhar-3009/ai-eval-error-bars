"""Second benchmark: ARC-Challenge, multiple choice, same models and set-up as GSM8K.

One row per (model, question, run) is appended to data/raw_arc/<model>_T<temp>.csv,
in the same format as run_eval.py, so the same analysis code works on it.
Resumable: rows already in the file are skipped.

Example:
    python src/run_arc.py --models qwen2.5:1.5b --n 400 --runs 5
"""

import argparse
import csv
import re
import time
from pathlib import Path

from datasets import load_dataset

from run_eval import FIELDS, OLLAMA, done_keys  # noqa: F401  (same CSV format and resume logic)

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw_arc"
LETTERS = "ABCDE"

PROMPT = (
    "Answer the multiple-choice science question. Think step by step, then give the "
    "final answer on the last line in the form 'Answer: <letter>'.\n\n"
    "Question: {question}\n{options}\n"
)


def load_questions(n, sample_seed):
    """Fixed random sample of the ARC-Challenge test set (1,172 questions).

    Some questions label their options 1-4 instead of A-D, and a few have 3 or 5
    options. Options are relabelled A, B, C, ... by position, and the key with them.
    """
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    ds = ds.shuffle(seed=sample_seed).select(range(n))
    out = []
    for i, row in enumerate(ds):
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        gold = LETTERS[labels.index(row["answerKey"])]
        options = "\n".join(f"{LETTERS[j]}. {t}" for j, t in enumerate(texts))
        out.append({"question_id": i, "question": row["question"], "options": options,
                    "gold": gold, "n_options": len(texts)})
    return out


def extract_letter(text, n_options=5):
    """The letter after 'Answer:' (last one if repeated); None if there is none.

    No guessing from stray capital letters: 'A' is also an English word, so an
    answer without an 'Answer: X' line is graded wrong. The share of such
    answers is reported by the analysis.
    """
    valid = LETTERS[:n_options]
    m = re.findall(r"[Aa]nswer\s*(?:is)?\s*[:：]?\s*\**\s*\(?([A-E])\)?(?![A-Za-z])", text)
    m = [x for x in m if x in valid]
    return m[-1] if m else None


def ask(model, prompt, temperature, seed, max_tokens):
    r = requests.post(OLLAMA, json={
        "model": model, "prompt": prompt, "stream": False,
        "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens},
    }, timeout=600)
    r.raise_for_status()
    j = r.json()
    return j["response"], j.get("eval_count", 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--n", type=int, default=400, help="number of questions")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--sample-seed", type=int, default=2026, help="which questions are chosen")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--out-dir", default=str(OUT))
    a = p.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(a.n, a.sample_seed)

    for model in a.models:
        path = out_dir / f"{model.replace(':', '-').replace('/', '-')}_T{a.temperature}.csv"
        done = done_keys(path)
        new = not path.exists()
        print(f"{model} T={a.temperature}: {len(done)}/{a.n * a.runs} already done", flush=True)
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            for run in range(a.runs):  # runs outside, so stopping early leaves complete runs
                hits, t_run = 0, time.time()
                for q in questions:
                    if (q["question_id"], run) in done:
                        continue
                    seed = 1000 * run + q["question_id"]
                    t0 = time.time()
                    prompt = PROMPT.format(question=q["question"], options=q["options"])
                    text, ntok = ask(model, prompt, a.temperature, seed, a.max_tokens)
                    pred = extract_letter(text, q["n_options"])
                    c = int(pred == q["gold"])
                    hits += c
                    w.writerow({"model": model, "question_id": q["question_id"], "run": run,
                                "temperature": a.temperature, "seed": seed, "correct": c,
                                "pred": pred, "gold": q["gold"], "seconds": round(time.time() - t0, 2),
                                "output_tokens": ntok, "response": text})
                    f.flush()
                print(f"  run {run}: {hits} new correct, {time.time() - t_run:.0f}s", flush=True)


if __name__ == "__main__":
    main()
