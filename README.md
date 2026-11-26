# MCM and WAQ-LRU Reproduction Artifact

This public artifact contains message-free materials for the LRU hit-ratio estimator and WAQ-LRU experiments. It includes source-row identifiers, stable hashes, token/block statistics, frozen numeric traces, serving code, and measured results. Raw prompts, assistant replies, generated text, credentials, SSH configuration, private host addresses, and cluster scheduling scripts are excluded.

## Layout

- `LRU Hit Ratio Experiments/`: three estimator evaluation experiments:
  1. Qwen3-8B + ShareGPT;
  2. Qwen3-32B + ShareGPT;
  3. Qwen3-4B + WildChat.
- `WAQ-LRU/`: workflow mixtures A, B, and C, including dataset IDs, practical-MCM statistics, frozen traces, quota optimization, analysis code, figures, and tables.

The experiment directories are not fully independent. The Qwen3-32B experiment reuses the benchmark and exact-hit utilities under the Qwen3-8B experiment and the public proxy under `WAQ-LRU/code/runtime/proxy.py`.

## Environment

The serving scripts target Linux with Ascend NPUs, vLLM-Ascend, Mooncake P/D transfer, Python 3.11+, and locally available Qwen3 weights. Set `MODEL_PATH`, `WORKSPACE`, and `RESULT_ROOT` for the local installation. Sanitized result metadata uses `<WORKSPACE>` and `<MODEL_DIR>` placeholders.

Install the public analysis and reconstruction dependencies with:

```bash
python -m pip install -r analysis-requirements.txt
```

The public datasets, Qwen3 model weights, Ascend driver/CANN stack, and serving images are not redistributed. Obtain them from their official sources. The exact Qwen3-32B model-file hashes used by the WAQ-LRU experiments are recorded in `WAQ-LRU/code/runtime/source_model.sha256`.

## Build the serving images

The instrumentation layer uses the official `quay.io/ascend/vllm-ascend:v0.22.1rc1` base. Build neutral local tags from the shipped Dockerfiles:

```bash
docker build -t vllm-ascend-instrumented:latest \
  'LRU Hit Ratio Experiments/Experiment 1 - Qwen3-8B ShareGPT/code/instrumentation/mru-episode-v0221'

docker build \
  --build-arg BASE_IMAGE=vllm-ascend-instrumented:latest \
  -t vllm-ascend-lru-exp:latest \
  'LRU Hit Ratio Experiments/Experiment 1 - Qwen3-8B ShareGPT/code/exp1_qwen3_8b_sharegpt/system'
```

The Qwen3-4B instrumentation directory contains the same public patch for use with its serving setup.

## Reproduce the LRU estimator experiments

1. Obtain ShareGPT or WildChat from the official source named in the corresponding `dataset/` directory.
2. Run `dataset/rebuild_workload.py`. It verifies each reconstructed conversation against the published SHA-256 hash; keep reconstructed text outside the repository.
3. Follow the experiment README to launch the serving stack and execute the two parameter sweeps.
4. Aggregate Prefiller-local HBM block hits. The paper metric is `sum(local_hbm_hit_blocks) / sum(physical_blocks)` over successfully joined measurement requests.
5. Run the experiment notebook from a clean kernel to regenerate the tables and figures.

The Qwen3-8B and Qwen3-32B experiments use the same ShareGPT split. Their dataset records are duplicated, while the Qwen3-32B serving runner reuses the public utilities noted above.

## Reproduce the WAQ-LRU experiments

The physical pool contains 4,608 blocks. vLLM reserves one null block, leaving 4,607 allocatable blocks, so each WAQ-LRU quota pair sums to 4,607. In the paper notation, `b` equals the code field `beta = aR - aH`. The auxiliary `b_final` field reports the final-turn footprint and is not an optimization input.

| Group | workflow 1 / workflow 2 | workflow rates | MIT at total AR `r` | hard quota `w1/w2` | published ARs |
|---|---|---|---|---|---|
| A | ShareGPT Creative / Legal | `0.4r / 0.6r` | `210/r / 1050/r` | `3585/1022` | 2.4--6.4 by 0.4 |
| B | WildChat Code / Legal | `0.6r / 0.4r` | `1200/r / 300/r` | `1097/3510` | 2.4--9.6 by 0.4 |
| C | WildChat Legal / Math | `0.4r / 0.6r` | `320/r / 1280/r` | `3575/1032` | 2.4--10.4 by 0.4 |

1. Reconstruct the local workloads with `WAQ-LRU/code/dataset/rebuild_workload.py` and an official source copy. Keep text outside the repository.
2. Use the frozen arrivals and turn plans under `WAQ-LRU/<group>/traces/`, or regenerate them with `WAQ-LRU/code/runtime/prepare_mixed_trace.py`.
3. Run `python -B WAQ-LRU/code/analysis/analyze_A.py` (or `analyze_B.py`/`analyze_C.py`). Each entry point exhaustively enumerates every integer quota split and writes analysis outputs to `WAQ-LRU/analysis_outputs/<group>/`.
4. Install `WAQ-LRU/code/runtime/waq_runtime_patch.py` through `sitecustomize.py`. WAQ-LRU assigns a static block quota to each workflow and applies native block-level near-LRU within each quota.
5. Launch a fresh serving stack for each policy and rate. Use the same frozen traces and seeds for the LRU/WAQ-LRU pair.
6. Run `python -B WAQ-LRU/code/runtime/audit.py summary RUN_DIR --output OUTPUT.json` and compare the output with the corresponding `results_summary.csv`.

The WAQ-LRU runs use Qwen3-32B BF16 on eight NPUs in a 1P1D deployment (Prefiller TP=4 and Decoder TP=4), 128-token blocks, and 4,607 allocatable Prefiller KV blocks. Each policy/rate pair starts from an empty cache and uses 1,000 warm-up plus 5,000 measurement conversations. Arrival, inter-turn, and generation seeds are `20260911`, `20260812`, and `20260721`, respectively.

## Full WAQ-LRU result archives

Request-level results are distributed with the [`v1.0.0` GitHub Release](https://github.com/Heyuan-Yao/mcm-waq-lru-artifact/releases/tag/v1.0.0), not committed to Git history. Download `waq-results-A-v1.0.0.tar.gz`, `waq-results-B-v1.0.0.tar.gz`, `waq-results-C-v1.0.0.tar.gz`, and `SHA256SUMS`. Each archive expands to a `results/` directory under the corresponding group.

## Result conventions

- HBM hit ratio is block weighted and uses Prefiller-local hits only.
- CPU KV hits are reported separately and are zero in the retained WAQ-LRU runs.
- TTFT is measured from HTTP dispatch to the first nonempty streamed token. The client limits in-flight requests to 512; time waiting for this cap is recorded as `client_queue_ms` and is excluded from TTFT. Missing TTFT values are not replaced by zero.
- High-load latency comparisons should also report failed and incomplete responses because the completed request sets can differ.

## Licenses

Original code is released under the Apache License 2.0; see [`LICENSE`](LICENSE). Derived numeric workload metadata, traces, measurements, tables, and figures are released under CC BY 4.0; see [`LICENSE-DATA`](LICENSE-DATA). Third-party files retain their original copyright and license notices, as summarized in [`NOTICE`](NOTICE).


## Acknowledgements

I would like to thank my supervisor Izzy Grosof, for fruitful discussions on the design of the empirical experiments. I would also thank OpenAI Codex for assistance in setting up the vLLM–Mooncake serving architecture, running the experiments, and modifying the figures for better visualizations.
