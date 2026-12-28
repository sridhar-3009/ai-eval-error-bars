# AI eval error bars

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25729494.svg)](https://doi.org/10.5281/zenodo.25729494)

> **How many test questions, and how many repeated runs, do you need before you can trust that model A is better than model B?**

![Coverage of a 95% error bar: the naive interval covers 60–83%, the clustered interval about 95%](docs/coverage.png)

*When a score averages several runs per question, the usual error bar treats every answer as independent and is far too narrow: its "95%" interval contains the true accuracy only 60–83% of the time. Clustering by question brings it back to 95%. Dots: average over four models; bars: range across them; grey band: simulation noise around 95%. Made by `src/readme_chart.py`.*

## Main findings

- **The naive error bar fails as soon as runs are averaged**, and more runs make it worse. Clustering by question fixes it.
- **Compare models question by question.** Paired intervals are 22–51% narrower and still cover 95%.
- **Default Bayesian priors bias accuracy.** A popular package's defaults pull scores towards 50%; weak priors and a Bayesian bootstrap fix it.
- **More questions beat more runs.** A 3-point gap needs about 2,350 questions with one run, and never fewer than 510 however many runs you add.
- **Rankings can flip between benchmarks.** Qwen 2.5 1.5B beats Gemma 2 2B on GSM8K by 5.0 points [3.0, 6.9]; Gemma wins on ARC-Challenge by 5.6 [2.1, 9.1].

Paper: [Zenodo preprint, DOI 10.5281/zenodo.25729494](https://doi.org/10.5281/zenodo.25729494) · source in [`paper/`](paper/). Plan your own eval with `python src/power.py --gap 3`.

## The problem

AI models are random. Ask the same model the same question twice and it can get it right once and wrong the next time. Yet most leaderboards report a single score from a single run, with no error bar. So when one model scores 62% and another 60%, it is often unclear whether the gap is real or just noise.

This project measures that noise and shows how to report scores honestly.

## What this project does

1. **Collects data.** Four small open models answer the same maths and science questions many times each.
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
| **Benchmarks** | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) test set (school maths word problems) and [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) test set (multiple-choice science) |
| **Models** | Qwen 2.5 1.5B · Gemma 2 2B · Llama 3.2 3B · Qwen 2.5 7B, run locally with [Ollama](https://ollama.com) in 4-bit |
| **Main study** | 200 GSM8K questions × 10 runs at temperature 0.7, plus 5 runs at temperature 0 (`data/raw/`) |
| **Full test set** | all 1,319 GSM8K questions × 3 runs (`data/raw_full/`) |
| **Second benchmark** | 400 ARC-Challenge questions × 5 runs (`data/raw_arc/`) |
| **Grading** | GSM8K: the final number is compared with the answer. ARC: the letter after "Answer:". 1 = right, 0 = wrong |
| **Size** | 33,428 graded answers with the full model outputs, one CSV row per model, question and run |

## Status

Done in December 2026.

- [x] Evaluation script and repo set-up
- [x] Full dataset: 4 models × 200 questions × 15 runs (12,000 graded answers)
- [x] First analysis: accuracy and pass/fail flips across runs
- [x] Error-bar comparison and hierarchical model
- [x] Coverage simulation
- [x] Power-analysis tool (`python src/power.py --gap 3 --pool 1319`)
- [x] Full GSM8K test set: 4 models × 1,319 questions × 3 runs, real-data coverage and power check (`python src/real_coverage.py coverage`)
- [x] Bayesian model repair: default priors were the cause; weak priors + Bayesian bootstrap fix it (`python src/bayes_fix.py sim`)
- [x] Second benchmark: ARC-Challenge, 4 models × 400 questions × 5 runs; same checks repeat, and the Qwen 1.5B / Gemma ranking flips (`python src/arc_analysis.py summary`)
- [x] Write-up (`paper/`)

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
│   ├── run_eval.py        asks the models GSM8K questions, grades the answers
│   ├── run_arc.py         the same for ARC-Challenge
│   ├── stats.py           error-bar methods and the variance split
│   ├── simulate.py        coverage simulation
│   ├── real_coverage.py   coverage and power on real answers
│   ├── bayes_fix.py       the Bayesian model and its repair
│   ├── arc_analysis.py    all checks on ARC-Challenge
│   ├── power.py           questions-and-runs calculator
│   └── readme_chart.py    the chart above
├── data/
│   ├── raw/           one CSV per model and temperature (200 questions)
│   ├── raw_full/      full test set, 1,319 questions × 3 runs
│   ├── raw_arc/       ARC-Challenge, 400 questions × 5 runs
│   └── processed/     combined table for analysis
├── docs/              README chart
├── notebooks/         exploration and figures
├── notes/             reading notes
├── paper/             the paper (LaTeX, figures, tables)
└── run_all.sh         runs the full dataset
```

## Key references

- Evan Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024)
- Bowyer, Aitchison and Ivanova, [Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints](https://arxiv.org/abs/2503.01747) (ICML 2025)

## Cite

If you use the data, code or power calculator, please cite:

> Tarra, S. S. (2026). *How Many Questions and How Many Runs? Error Bars for Repeated-Run LLM Evals* (Version v1). Zenodo. https://doi.org/10.5281/zenodo.25729494

```bibtex
@misc{tarra2026errorbars,
  author    = {Tarra, Sai Sridhar},
  title     = {How Many Questions and How Many Runs? Error Bars for Repeated-Run {LLM} Evals},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1},
  doi       = {10.5281/zenodo.25729494},
  url       = {https://doi.org/10.5281/zenodo.25729494}
}
```

## Licence

The code is released under the [MIT licence](LICENSE). The benchmark questions keep their own licences: GSM8K (MIT) and ARC-Challenge (CC BY-SA 4.0). The model outputs in `data/` are subject to the licences of the models that produced them (Qwen 2.5, Gemma 2, Llama 3.2).
