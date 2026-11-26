# LRU Hit-Ratio Estimator Experiments

The three subdirectories contain message-free publication artifacts. ShareGPT and WildChat text is represented only by source locations, stable conversation hashes, and token/block statistics. Use each `dataset/rebuild_workload.py` with an officially obtained source copy to recreate the local workload.

Each experiment provides serving or instrumentation code under `code/`, source identifiers and estimator inputs under `dataset/`, measured block-hit summaries under `outputs/`, and concise experiment instructions under `docs/`.

Run each notebook from its containing directory after reconstructing the workload and installing the dependencies listed in the root README. The Qwen3-32B experiment reuses benchmark and exact-hit utilities from the Qwen3-8B directory and the proxy under `WAQ-LRU/code/runtime/`.
