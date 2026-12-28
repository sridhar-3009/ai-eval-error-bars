# AI eval error bars

> **How many test questions, and how many repeated runs, do you need before you can trust that model A is better than model B?**

## The problem

AI models are random. Ask the same model the same question twice and it can get it right once and wrong the next time. Yet most leaderboards report a single score from a single run, with no error bar. So when one model scores 62% and another 60%, it is often unclear whether the gap is real or just noise.

This project measures that noise and shows how to report scores honestly.

## What this project does

1. **Collects data.** Several small open models answer the same maths questions many times each.
2. **Splits the noise.** Separates how much a score varies because *questions* differ from how much it varies because *runs* differ.
3. **Compares error bars.** Tests the usual formula against better methods:

   | Method | Idea |
   | --- | --- |
   | Naive CLT | The textbook ± 1.96 × standard error |
   | Wilson interval | A more accurate interval for small samples |
   | Paired difference | Compares two models question by question |
   | Clustered SE | Accounts for repeated runs of the same question |
   | Bootstrap | Resamples questions and runs |
   | Hierarchical Bayesian | Models ability, question difficulty and run noise together |

4. **Checks them by simulation.** Uses fake data where the true answer is known, to see which methods' 95% intervals really contain the truth 95% of the time.
5. **Builds a planning tool.** Given the noise levels and the size of gap you care about, it tells you how many questions and runs you need.

## Data

| | |
| --- | --- |
| **Benchmark** | 200 questions from the [GSM8K](https://huggingface.co/datasets/openai/gsm8k) test set (school maths word problems), chosen at random with a fixed seed |
| **Models** | Qwen 2.5 1.5B · Gemma 2 2B · Llama 3.2 3B · Qwen 2.5 7B, run locally with [Ollama](https://ollama.com) |
| **Runs** | 10 per model at temperature 0.7, plus 5 at temperature 0 |
| **Grading** | The final number in the answer is compared with the correct one: 1 = right, 0 = wrong |
| **Format** | One CSV row per model, question and run, in `data/raw/` |

## Status

Work in progress, December 2026 to January 2027.

- [x] Evaluation script and repo set-up
- [x] Full dataset: 4 models × 200 questions × 15 runs (12,000 graded answers)
- [x] First analysis: accuracy and pass/fail flips across runs
- [x] Error-bar comparison and hierarchical model
- [x] Coverage simulation
- [x] Power-analysis tool (`python src/power.py --gap 3 --pool 1319`)
- [x] Full GSM8K test set: 4 models × 1,319 questions × 3 runs, real-data coverage and power check (`python src/real_coverage.py coverage`)
- [x] Bayesian model repair: default priors were the cause; weak priors + Bayesian bootstrap fix it (`python src/bayes_fix.py sim`)
- [x] Second benchmark: ARC-Challenge, 4 models × 400 questions × 5 runs; same checks repeat, and the Qwen 1.5B / Gemma ranking flips (`python src/arc_analysis.py summary`)
- [ ] Write-up

## Reproduce

Needs Python 3.11, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
# 1. Set up Python
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Download the models
for m in qwen2.5:1.5b gemma2:2b llama3.2 qwen2.5:7b; do ollama pull $m; done

# 3. Quick test: one model, 10 questions, one run
.venv/bin/python src/run_eval.py --models qwen2.5:1.5b --n 10 --runs 1

# 4. Full dataset (about 12 hours on an Apple M5; safe to stop and restart)
./run_all.sh
```

## Repository layout

```
├── src/
│   └── run_eval.py    asks the models, grades the answers, saves results
├── data/
│   ├── raw/           one CSV per model and temperature (200 questions)
│   ├── raw_full/      full test set, 1,319 questions × 3 runs
│   ├── raw_arc/       ARC-Challenge, 400 questions × 5 runs
│   └── processed/     combined table for analysis
├── notebooks/         exploration and figures
├── notes/             reading notes
├── paper/             write-up
└── run_all.sh         runs the full dataset
```

## Key references

- Evan Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024)
- Bowyer, Aitchison and Ivanova, [Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints](https://arxiv.org/abs/2503.01747) (ICML 2025)
