# Qwen3-4B + WildChat

This experiment uses one TP=1 Prefiller and four TP=1 Decoders on five Ascend NPUs, 128-token KV blocks, and maximum context length 40,960 tokens. The vLLM-Ascend serving image implements `VLLM_KV_EVICTION_POLICY=near_lru`. AscendStoreConnector provides a CPU KV store; CPU hits are recorded separately and excluded from the Prefiller-local HBM block hit ratio.

The workload contains 1,000 warm-up and 5,000 measurement conversations. Measurement conversations have `session_order` 1000--5999. Forty-seven conversations exceeding the 40,960-token context were replaced as recorded in `dataset/native40960_rebuild_manifest.json`.

The reported grids are:

- fixed conversation arrival rate 2.0/s with mean inter-turn times 10, 12.5, 15, 17.5, and 20 s;
- fixed mean inter-turn time 12.5 s with conversation arrival rates 1.0, 1.5, 2.0, 2.5, and 3.0/s.

The directories `outputs/fixed_mia12p5/rate3p5` and `rate4` are overload observations with approximately 98--99% IAT clipping and are not reported in the paper.

Set `SERVING_IMAGE`, `HOST_PACKAGE_DIR`, and `HOST_MODEL_DIR`, create the container with `code/final_qwen3_4b_runner/create_container.sh`, and run `run_experiment_3_sweeps.sh` for the reported grid. The exact-hit metric is `sum(hbm_hit_blocks) / sum(physical_blocks)` over successfully joined measurement requests. Run `code/E_3 Analysis.ipynb` from `code/` to regenerate the estimator tables and figures.
