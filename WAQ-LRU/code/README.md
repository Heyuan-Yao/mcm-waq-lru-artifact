# WAQ-LRU code

`runtime/` contains the public proxy, runtime patch, benchmark driver, audit tools, and launch scripts shared by groups A, B, and C. `analysis/` contains `analyze_A.py`, `analyze_B.py`, and `analyze_C.py`; each entry point exhaustively enumerates every integer quota split and regenerates the practical-MCM statistics, quota output, figures, and result tables from message-free metadata under `numeric/`. The checked-in `quota_optimization_result.json` files are archived outputs of this same computation.

The `dataset_ids.jsonl` files contain source identifiers, source positions, workflow labels, phases, and conversation SHA-256 digests, but no conversation text. Use `dataset/rebuild_workload.py` with an official source copy and keep reconstructed text outside the repository.

TTFT is measured from HTTP dispatch to the first nonempty streamed token. The client limits in-flight requests to 512; waiting time for this cap is recorded as `client_queue_ms` and is not included in TTFT. The allocatable Prefiller capacity is 4,607 blocks (4,608 physical blocks minus one null block). The paper's `b` is the code field `beta = aR - aH`; `b_final` is the final-turn footprint and is not used for quota optimization.

To regenerate a summary without modifying a released file, run:

```bash
python -B WAQ-LRU/code/runtime/audit.py summary RUN_DIR --output /tmp/summary.json
```
