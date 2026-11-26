#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean


def percentile(sorted_values: list[float], probability: float) -> float | None:
    if not sorted_values:
        return None
    index = (len(sorted_values) - 1) * probability
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return sorted_values[lower]
    weight = index - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize valid MRU-to-eviction characteristic-time episodes."
    )
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--histogram-csv", type=Path)
    parser.add_argument("--bin-width-seconds", type=float, default=1.0)
    args = parser.parse_args()

    if args.bin_width_seconds <= 0:
        parser.error("--bin-width-seconds must be positive")

    durations_seconds: list[float] = []
    end_reason_counts: dict[str, int] = {}
    total_records = 0
    invalid_records = 0

    for path in args.inputs:
        with path.open(encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                if not line.strip():
                    continue
                total_records += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
                reason = str(record.get("end_reason", "unknown"))
                end_reason_counts[reason] = end_reason_counts.get(reason, 0) + 1
                if not (
                    record.get("event") == "mru_episode_end"
                    and record.get("valid_for_characteristic_time") is True
                    and reason == "eviction"
                ):
                    invalid_records += 1
                    continue
                durations_seconds.append(float(record["duration_ns"]) / 1e9)

    durations_seconds.sort()
    summary = {
        "inputs": [str(path) for path in args.inputs],
        "total_records": total_records,
        "valid_eviction_episodes": len(durations_seconds),
        "excluded_records": invalid_records,
        "end_reason_counts": end_reason_counts,
        "duration_seconds": {
            "mean": fmean(durations_seconds) if durations_seconds else None,
            "min": durations_seconds[0] if durations_seconds else None,
            "p50": percentile(durations_seconds, 0.50),
            "p90": percentile(durations_seconds, 0.90),
            "p95": percentile(durations_seconds, 0.95),
            "p99": percentile(durations_seconds, 0.99),
            "max": durations_seconds[-1] if durations_seconds else None,
        },
    }

    rendered = json.dumps(summary, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")

    if args.histogram_csv:
        bins: dict[int, int] = {}
        for duration in durations_seconds:
            bin_index = math.floor(duration / args.bin_width_seconds)
            bins[bin_index] = bins.get(bin_index, 0) + 1
        args.histogram_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.histogram_csv.open("w", encoding="utf-8") as output_file:
            output_file.write("bin_start_s,bin_end_s,count\n")
            for bin_index in sorted(bins):
                start = bin_index * args.bin_width_seconds
                end = start + args.bin_width_seconds
                output_file.write(f"{start},{end},{bins[bin_index]}\n")


if __name__ == "__main__":
    main()
