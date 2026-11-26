# WAQ-LRU analysis scripts

This directory contains one entry point for each two-workflow experiment:

```bash
python analyze_A.py
python analyze_B.py
python analyze_C.py
```

The scripts use numeric conversation metadata only; original conversation text
is not required. In this public package, they automatically discover the
enclosing `WAQ-LRU/` directory, read the frozen metadata from `numeric/`, and
write generated files under `analysis_outputs/<group>/`. Portable locations
can also be supplied explicitly:

```bash
python analyze_A.py \
  --abc-root "/path/to/WAQ-LRU" \
  --numeric-root "/path/to/WAQ-LRU/numeric" \
  --output-root "/path/to/output/A"
```

Python 3.10 or newer and the packages listed in the release-root
`analysis-requirements.txt` are required. Each entry point produces:

- one workload-distribution figure and one turn-level CSV for each workflow;
- `workflow_statistics.csv` with the practical-MCM estimator inputs;
- `theory_by_arrival_rate.csv` with the estimated LRU and optimized WAQ-LRU
  hit ratios, TTLs, integer quota, and alpha;
- `hit_ratio_vs_arrival_rate.png` and `ttft_vs_arrival_rate.png`;
- `results_table.csv`, `results_table.md`, and `analysis_summary.json`.

The optimizer exhaustively searches every integer two-workflow hard quota.  It
uses `beta = aR - aH_hash` as the linear practical displacement coefficient and
checks its recomputed statistics and optimum against the archived experiment
metadata before writing any result.
