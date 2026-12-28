# Next experiments (before the 1 Feb 2027 SciEval deadline)

## Why these, and not others

Work since Nov 2024 already covers parts of this project:
- Miller (2024): clustered SEs, pairing, power.
- Bowyer et al. (ICML 2025): the CLT fails at small n; use Bayes.
- Zhou et al. (2606.00920): on 99 code problems, the run-variance ceiling means 2–3 runs suffice.
- Cheng et al. (2609.29140): allocating a fixed budget between tasks and repeats.

What we add is the **coverage audit on real repeated-run data**, plus the **Bayesian misspecification result**. A reviewer's first objection will be "one benchmark, 200 questions, small models", so the improvements target exactly that.

## Priority 1: all 1,319 GSM8K test questions, K = 3 (about 18 h of laptop time)

**Done 27 Dec 2026.** Data in `data/raw_full/`, check in `src/real_coverage.py` and notebook 06, Section 7 of the paper. Real-data coverage matches the simulation. The power predicted from the pilot is within 2.6 points of the observed power on the 1,119 new questions.

- Adds the 1,119 questions not yet run, for all 4 models, at T = 0.7 with 3 runs each. Runtime estimate comes from the measured seconds per answer: Qwen 7B is about 10.5 s per answer, the others 2.3–3.6 s.
- This allows a **real-data coverage check, with no simulation**:
  - Treat the 1,319-question mean as the truth.
  - Draw random subsets of n = 25 to 400 questions and compute each interval.
  - Count how often the intervals contain the full-set mean.
  - This answers the "plasmode population is itself estimated" limitation.
- It also allows a **check of the power prediction on fresh data**:
  - Fit the variance components on the original 200 questions.
  - Test whether the predicted power holds on the other 1,119.
- `run_eval.py` would need an option to skip the 200 questions already done. Its resume logic handles the rest.

## Priority 2: a second, different benchmark (about 12–18 h)

**Done 27 Dec 2026.** 400 ARC-Challenge test questions × 5 runs in `data/raw_arc/` (`src/run_arc.py`, about 10 h), analysis in `src/arc_analysis.py`, Section 8 and Appendix B of the paper. Coverage and the Bayes prior bias repeat. ICCs 0.50–0.68, close to GSM8K. Gemma 2 2B beats Qwen 2.5 1.5B by 5.6 [2.1, 9.1], the reverse of GSM8K. Power predicted from the first 200 questions is 2–9 points too low on the other 200 (safe side).

- Use a multiple-choice benchmark such as ARC-Challenge (1,172 test questions) or an MMLU subset.
- Gives a different answer format and a different difficulty spread.
- Same 4 models, n = 200 or more, K = 5.
- This shows whether the variance split (ICC) and the Bayes misfit generalise beyond math word problems.

## Priority 3: a fix for the Bayesian model (about 1–2 h of compute)

**Done 27 Dec 2026.** `src/bayes_fix.py` and notebook 07. Result: the under-coverage came mainly from Bambi's default N(0, 1) prior on each model's intercept, which shrinks accuracy towards 50%, not from the normal shape. With weak priors the normal model covers 94–98%. Longer chains, Student-t effects and an exact integral give little. A Bayesian bootstrap over questions removes most of the remaining bias. The paper's Section 5 has been corrected to match.

- Refit with a heavier-tailed or skewed question effect, for example Student-t, or a two-component mixture on u_i.
- Re-run the 200-eval Bayesian coverage with longer chains (4 × 1000).
- If coverage returns to 95%, the paper can say *why* the model failed and *how to fix it*, which is a stronger result than the failure alone.

## Not worth it before the deadline

- Bigger models (13B+): too slow on this laptop, and they don't change the statistics.
- More temperatures or prompts: interesting, but a separate paper.

Total: about 30–36 h of laptop time, i.e. 3–4 overnight runs, with 30-minute rests between models if wanted.
