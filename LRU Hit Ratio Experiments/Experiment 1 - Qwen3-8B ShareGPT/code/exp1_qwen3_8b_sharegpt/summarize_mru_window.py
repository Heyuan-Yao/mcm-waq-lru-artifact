#!/usr/bin/env python3
"""Summarize valid MRU-to-eviction episodes inside one arrival window."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--run-metadata", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * probability
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def describe(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean_seconds": statistics.fmean(values) if values else None,
        "population_variance_seconds_squared": (
            statistics.pvariance(values) if values else None
        ),
        "p50_seconds": percentile(values, 0.50),
        "p90_seconds": percentile(values, 0.90),
        "p95_seconds": percentile(values, 0.95),
        "p99_seconds": percentile(values, 0.99),
    }


def main() -> None:
    args = parse_args()
    metadata = json.loads(args.run_metadata.read_text(encoding="utf-8"))
    measurement = metadata["measurement"]
    start_ns = int(measurement["window_start_unix"] * 1_000_000_000)
    end_ns = int(measurement["window_end_unix"] * 1_000_000_000)

    complete: list[float] = []
    counts = {
        "valid_episodes_total": 0,
        "complete_inside_window": 0,
        "left_boundary_excluded": 0,
        "right_boundary_excluded": 0,
        "spans_both_boundaries": 0,
        "outside_window": 0,
    }

    for trace in args.traces:
        with trace.open(encoding="utf-8") as stream:
            for line in stream:
                record: dict[str, Any] = json.loads(line)
                if not record.get("valid_for_characteristic_time", False):
                    continue
                counts["valid_episodes_total"] += 1
                episode_end = int(record["end_unix_ns"])
                episode_start = episode_end - int(record["duration_ns"])
                if episode_start >= start_ns and episode_end <= end_ns:
                    counts["complete_inside_window"] += 1
                    complete.append(record["duration_ns"] / 1_000_000_000)
                elif episode_start < start_ns <= episode_end <= end_ns:
                    counts["left_boundary_excluded"] += 1
                elif start_ns <= episode_start <= end_ns < episode_end:
                    counts["right_boundary_excluded"] += 1
                elif episode_start < start_ns and episode_end > end_ns:
                    counts["spans_both_boundaries"] += 1
                else:
                    counts["outside_window"] += 1

    summary = {
        "definition": (
            "Valid, non-reused MRU-to-eviction episodes whose MRU timestamp "
            "and eviction timestamp are both inside the conversation-arrival "
            "measurement window. Boundary-crossing episodes are reported but "
            "excluded from the arithmetic mean."
        ),
        "measurement_window": {
            "start_unix": measurement["window_start_unix"],
            "end_unix": measurement["window_end_unix"],
            "duration_s": (
                measurement["window_end_unix"]
                - measurement["window_start_unix"]
            ),
            "start_session_order": measurement["window_start_session_order"],
            "end_session_order": measurement["window_end_session_order"],
        },
        "counts": counts,
        "complete_episode_duration": describe(complete),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
