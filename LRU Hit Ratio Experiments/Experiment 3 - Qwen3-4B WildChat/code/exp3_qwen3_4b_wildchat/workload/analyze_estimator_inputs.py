#!/usr/bin/env python3
"""Regenerate Experiment 3 estimator inputs from released numeric records."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--turn-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def describe(values):
    return {
        "count": len(values), "mean": statistics.fmean(values),
        "variance": statistics.pvariance(values), "min": min(values), "max": max(values),
    }


def main():
    args = parse_args()
    rows = [json.loads(x) for x in args.turn_records.read_text().splitlines() if x]
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["phase"], row["sample_id"])].append(row)
    summary = {"source": "released numeric turn records", "block_size_tokens": 128}
    for phase in ("warmup", "measurement", "combined"):
        selected = rows if phase == "combined" else [r for r in rows if r["phase"] == phase]
        keys = list(grouped) if phase == "combined" else [k for k in grouped if k[0] == phase]
        totals = {"B": 0, "M": 0, "A_R": 0, "A_H_hash": 0}
        turn_counts = []
        for key in keys:
            turns = sorted(grouped[key], key=lambda r: r["turn_index"])
            requested = [int(r["physical_prompt_blocks"]) for r in turns]
            totals["M"] += len(requested)
            totals["A_R"] += sum(requested)
            totals["A_H_hash"] += sum(max(x - 1, 0) for x in requested[:-1])
            totals["B"] += requested[-1] + len(requested) - 1
            turn_counts.append(len(requested))
        count = len(keys)
        summary[phase] = {
            "conversations": count, "turns": len(selected),
            "turn_count": describe(turn_counts),
            "physical_prompt_blocks": describe([int(r["physical_prompt_blocks"]) for r in selected]),
            "exact_new_prefill_blocks": describe([int(r["exact_new_prefill_blocks"]) for r in selected]),
            "estimator_inputs": {
                "conversations": count,
                "hat_E_B_mean_lifetime_physical_blocks": totals["B"] / count,
                "hat_E_M_mean_turns": totals["M"] / count,
                "hat_A_R_mean_total_block_exposure": totals["A_R"] / count,
                "hat_A_H_hash_mean_hashable_reuse_exposure": totals["A_H_hash"] / count,
                "raw_sums": totals,
            },
        }
    m = summary["measurement"]["estimator_inputs"]
    actual = (m["hat_A_R_mean_total_block_exposure"],
              m["hat_A_H_hash_mean_hashable_reuse_exposure"],
              m["hat_E_B_mean_lifetime_physical_blocks"], m["hat_E_M_mean_turns"])
    assert tuple(round(x, 4) for x in actual) == (76.8834, 55.4054, 21.4780, 4.3814)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
