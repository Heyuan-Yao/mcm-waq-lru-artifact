#!/usr/bin/env python3
"""Compute practical-MCM inputs from released numeric turn records."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--turn-records", type=Path, required=True)
    parser.add_argument("--source-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_rows = [json.loads(x) for x in args.source_records.read_text().splitlines() if x]
    measurement_ids = {
        row["sample_id"] for row in source_rows if row.get("phase") == "measurement"
    }
    grouped: dict[int, list[dict]] = defaultdict(list)
    for line in args.turn_records.read_text().splitlines():
        if not line:
            continue
        row = json.loads(line)
        if row["sample_id"] in measurement_ids:
            grouped[row["sample_id"]].append(row)

    totals = {"B": 0, "M": 0, "A_R": 0, "A_H_hash": 0}
    for sample_id in sorted(measurement_ids):
        turns = sorted(grouped[sample_id], key=lambda row: row["turn_index"])
        if not turns:
            raise ValueError(f"missing numeric turns for sample_id={sample_id}")
        requested = [int(row["physical_prompt_blocks"]) for row in turns]
        totals["M"] += len(requested)
        totals["A_R"] += sum(requested)
        totals["A_H_hash"] += sum(max(blocks - 1, 0) for blocks in requested[:-1])
        totals["B"] += requested[-1] + len(requested) - 1

    count = len(measurement_ids)
    result = {
        "definition": {
            "population": "measurement conversations only",
            "R_i_j": "physical_prompt_blocks at turn j",
            "A_R_i": "sum_j R_i_j",
            "A_H_hash_i": "sum over non-final turns of max(R_i_j - 1, 0)",
            "B_i": "R_i_M_i + M_i - 1 = A_R_i - A_H_hash_i",
        },
        "measurement": {
            "conversations": count,
            "hat_E_B": totals["B"] / count,
            "hat_E_M": totals["M"] / count,
            "hat_A_R": totals["A_R"] / count,
            "hat_A_H_hash": totals["A_H_hash"] / count,
            "raw_sums": totals,
        },
    }
    expected = (26.9746, 14.1140, 12.8606, 4.4694)
    actual = (
        result["measurement"]["hat_A_R"],
        result["measurement"]["hat_A_H_hash"],
        result["measurement"]["hat_E_B"],
        result["measurement"]["hat_E_M"],
    )
    assert tuple(round(x, 4) for x in actual) == expected
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
