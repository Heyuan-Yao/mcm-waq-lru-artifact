#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--session-trace", type=Path, required=True)
    parser.add_argument("--turn-plan", type=Path, required=True)
    parser.add_argument("--turn-block-records", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup-sessions", type=int, default=1000)
    parser.add_argument("--measurement-sessions", type=int, default=5000)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def describe(values: list[int | float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": statistics.fmean(values) if values else None,
        "variance": statistics.pvariance(values) if values else None,
        "min": min(values) if values else None,
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values) if values else None,
    }


def phase_summary(
    sessions: list[dict[str, Any]],
    block_records_by_sample: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    records = [
        record
        for session in sessions
        for record in block_records_by_sample[session["sample_id"]]
    ]
    keys = (
        "user_message_tokens",
        "source_assistant_tokens",
        "full_chat_prompt_tokens",
        "physical_prompt_blocks",
        "full_hashed_prompt_blocks",
        "partial_no_hash_tail_tokens",
        "reusable_full_prefix_blocks",
        "exact_new_prefill_tokens",
        "exact_new_prefill_blocks",
        "approximate_new_prefill_blocks",
    )
    return {
        "sessions": len(sessions),
        "turns": len(records),
        "turn_count": describe([session["turn_count"] for session in sessions]),
        **{key: describe([record[key] for record in records]) for key in keys},
        "turns_with_partial_no_hash_tail": sum(
            record["has_partial_no_hash_tail"] for record in records
        ),
        "exact_vs_approximate_block_match_ratio": sum(
            record["exact_new_prefill_blocks"]
            == record["approximate_new_prefill_blocks"]
            for record in records
        )
        / len(records),
    }


def write_value_pmf(
    path: Path, records: list[dict[str, Any]], field: str
) -> None:
    counter = Counter(record[field] for record in records)
    total = len(records)
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow([field, "count", "probability"])
        for value in sorted(counter):
            writer.writerow([value, counter[value], counter[value] / total])


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    workload_rows = read_jsonl(args.workload)
    workload_by_sample = {row["sample_id"]: row for row in workload_rows}
    all_sessions = read_jsonl(args.session_trace)
    warmup_sessions = [
        row for row in all_sessions if row["phase"] == "warmup"
    ][: args.warmup_sessions]
    measurement_sessions = [
        row for row in all_sessions if row["phase"] == "measurement"
    ][: args.measurement_sessions]
    selected_sessions = warmup_sessions + measurement_sessions
    selected_session_ids = {row["session_id"] for row in selected_sessions}
    selected_sample_ids = {row["sample_id"] for row in selected_sessions}
    if len(selected_sample_ids) != len(selected_sessions):
        raise ValueError("Selected sessions do not map one-to-one to conversations")

    warmup_workload = [
        workload_by_sample[row["sample_id"]] for row in warmup_sessions
    ]
    measurement_workload = [
        workload_by_sample[row["sample_id"]] for row in measurement_sessions
    ]
    combined_workload = warmup_workload + measurement_workload
    selected_turn_plan = [
        row
        for row in read_jsonl(args.turn_plan)
        if row["session_id"] in selected_session_ids
    ]

    block_records_by_sample: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in read_jsonl(args.turn_block_records):
        if record["sample_id"] in selected_sample_ids:
            block_records_by_sample[record["sample_id"]].append(record)
    for records in block_records_by_sample.values():
        records.sort(key=lambda row: row["turn_index"])

    paths = {
        "warmup_workload": args.output_dir / "warmup_conversations_1000.jsonl",
        "measurement_workload": args.output_dir
        / "measurement_conversations_5000.jsonl",
        "combined_workload": args.output_dir
        / "workload_1000w_5000m.jsonl",
        "session_trace": args.output_dir
        / "session_trace_rate1p5_1000w_5000m.jsonl",
        "turn_plan": args.output_dir / "turn_structure_1000w_5000m.jsonl",
        "turn_block_records": args.output_dir
        / "turn_token_block_records_1000w_5000m.jsonl",
    }
    write_jsonl(paths["warmup_workload"], warmup_workload)
    write_jsonl(paths["measurement_workload"], measurement_workload)
    write_jsonl(paths["combined_workload"], combined_workload)
    write_jsonl(paths["session_trace"], selected_sessions)
    write_jsonl(paths["turn_plan"], selected_turn_plan)
    selected_block_records = [
        record
        for session in selected_sessions
        for record in block_records_by_sample[session["sample_id"]]
    ]
    write_jsonl(paths["turn_block_records"], selected_block_records)

    for field in (
        "user_message_tokens",
        "source_assistant_tokens",
        "full_chat_prompt_tokens",
        "physical_prompt_blocks",
        "full_hashed_prompt_blocks",
        "partial_no_hash_tail_tokens",
        "reusable_full_prefix_blocks",
        "exact_new_prefill_blocks",
        "approximate_new_prefill_blocks",
    ):
        write_value_pmf(
            args.output_dir / f"{field}_pmf_1000w_5000m.csv",
            selected_block_records,
            field,
        )

    records_by_turn_number: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in selected_block_records:
        records_by_turn_number[record["turn_number"]].append(record)
    with (args.output_dir / "per_turn_number_summary_1000w_5000m.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output_file:
        fields = (
            "user_message_tokens",
            "source_assistant_tokens",
            "full_chat_prompt_tokens",
            "physical_prompt_blocks",
            "full_hashed_prompt_blocks",
            "reusable_full_prefix_blocks",
            "exact_new_prefill_blocks",
            "approximate_new_prefill_blocks",
        )
        writer = csv.writer(output_file)
        writer.writerow(
            ["turn_number", "surviving_conversations"]
            + [f"mean_{field}" for field in fields]
            + [f"variance_{field}" for field in fields]
        )
        for turn_number in sorted(records_by_turn_number):
            records = records_by_turn_number[turn_number]
            writer.writerow(
                [turn_number, len(records)]
                + [statistics.fmean(record[field] for record in records) for field in fields]
                + [statistics.pvariance(record[field] for record in records) for field in fields]
            )

    turn_count_counter = Counter(row["turn_count"] for row in selected_sessions)
    with (args.output_dir / "turn_count_pmf_and_tail_1000w_5000m.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            ["turn_count_j", "count", "pmf_P_J_eq_j", "tail_S_j_P_J_ge_j"]
        )
        total = len(selected_sessions)
        for turn_count in range(1, max(turn_count_counter) + 1):
            count = turn_count_counter.get(turn_count, 0)
            tail_count = sum(
                frequency
                for value, frequency in turn_count_counter.items()
                if value >= turn_count
            )
            writer.writerow(
                [turn_count, count, count / total, tail_count / total]
            )

    summary = {
        "warmup": phase_summary(warmup_sessions, block_records_by_sample),
        "measurement": phase_summary(
            measurement_sessions, block_records_by_sample
        ),
        "combined": phase_summary(selected_sessions, block_records_by_sample),
    }
    (args.output_dir / "selected_distribution_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "selection_semantics": (
            "first 1000 warmup and first 5000 measurement sessions in the "
            "fixed rate-1.5 session trace, exactly matching runner limits"
        ),
        "warmup_sessions": len(warmup_sessions),
        "measurement_sessions": len(measurement_sessions),
        "unique_conversations": len(selected_sample_ids),
        "warmup_turns": sum(row["turn_count"] for row in warmup_sessions),
        "measurement_turns": sum(
            row["turn_count"] for row in measurement_sessions
        ),
        "source_files": {
            "workload": str(args.workload),
            "session_trace": str(args.session_trace),
            "turn_plan": str(args.turn_plan),
            "turn_block_records": str(args.turn_block_records),
        },
        "files": {
            name: {
                "path": str(path),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for name, path in paths.items()
        },
    }
    (args.output_dir / "selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
