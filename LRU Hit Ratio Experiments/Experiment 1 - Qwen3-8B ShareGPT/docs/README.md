# Qwen3-8B + ShareGPT

This experiment uses one TP=1 Prefiller and four TP=1 Decoders on five Ascend NPUs, 128-token KV blocks, and Prefiller capacity `N=2275`. Each run starts with an empty cache and submits 1,000 warm-up conversations followed by 5,000 measurement conversations. The arrival, inter-turn, and generation seeds are recorded in the released scripts and summaries.

The paper metric is the Prefiller-local HBM block hit ratio, `sum(hbm_hit_blocks) / sum(physical_blocks)`, computed over successfully joined measurement requests. The measurement window opens at the first measurement-conversation submission and closes at the last submission, so later turns can be right-censored.

Reconstruct the workload with `dataset/rebuild_workload.py`, generate rate-sweep traces with `code/exp1_qwen3_8b_sharegpt/workload/prepare_arrival_rate_sweep.py`, launch the serving stack under `code/exp1_qwen3_8b_sharegpt/system/`, and run `code/E_1 Analysis.ipynb` from its containing directory to regenerate the estimator tables and figures.
