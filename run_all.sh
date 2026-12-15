#!/bin/bash
# Full dataset: 4 models x 200 GSM8K questions, 10 runs at T=0.7 and 5 runs at T=0.
# Resumable: re-run this script and it continues where it stopped.
# caffeinate keeps the Mac awake (plug in the charger).
cd "$(dirname "$0")"
MODELS="qwen2.5:1.5b gemma2:2b llama3.2 qwen2.5:7b"
caffeinate -i .venv/bin/python src/run_eval.py --models $MODELS --runs 10 --temperature 0.7
caffeinate -i .venv/bin/python src/run_eval.py --models $MODELS --runs 5 --temperature 0
