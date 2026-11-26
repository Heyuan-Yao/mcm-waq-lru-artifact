# Qwen3-32B + ShareGPT

This experiment uses one TP=4 Prefiller and one TP=4 Decoder, 128-token KV blocks, 36 GiB of Prefiller KV memory per rank, and logical HBM capacity `N=4608`. The Decoder uses TP=4 at every point. Each request generates one token with thinking disabled and retains the original ShareGPT assistant history for subsequent prompts.

The workload is the same 1,000-warm-up/5,000-measurement ShareGPT split used by the Qwen3-8B experiment. Rebuild it locally with `dataset/rebuild_workload.py` and an official ShareGPT source copy.

The reported grids are:

- fixed conversation arrival rate 1.0/s with mean inter-turn times 90--200 s in increments of 10 s;
- fixed mean inter-turn time 160 s with conversation arrival rates 0.4--1.6/s in increments of 0.2/s.

Set `MODEL_PATH`, optionally set `EXPERIMENT_ROOT` and `RESULT_ROOT`, then launch `code/start_tp4_sharegpt_services.sh` and run `code/run_fixed_ar1_and_fixed_mit160.sh`. This experiment reuses the benchmark and exact-hit utilities shipped with the Qwen3-8B experiment and the public proxy at `WAQ-LRU/code/runtime/proxy.py`. Run `code/analysis/E_2 Analysis.ipynb` from `code/analysis/` to regenerate the estimator tables and figures.
