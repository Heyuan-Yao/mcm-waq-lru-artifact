#!/usr/bin/env python3
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


EXPERIMENT_REQUEST_ID_RE = re.compile(r"exp2-s\d{5}-t\d{3}")


def canonical_request_id(request_id: str) -> str:
    match = EXPERIMENT_REQUEST_ID_RE.search(request_id)
    return match.group(0) if match else request_id


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()
            if line:
                yield line_number, json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--trace", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--measurement-start-order", type=int, default=1000)
    parser.add_argument("--measurement-end-order", type=int, default=5999)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace_by_id = defaultdict(list)
    for trace_path in args.trace:
        for _, row in load_jsonl(trace_path):
            if row.get("event") == "prefill_block_stats":
                trace_by_id[canonical_request_id(row["request_id"])].append(row)

    request_rows = []
    for _, row in load_jsonl(args.requests):
        order = row.get("session_order")
        if (
            row.get("phase") == "measurement"
            and row.get("status") == "ok"
            and isinstance(order, int)
            and args.measurement_start_order <= order <= args.measurement_end_order
        ):
            request_rows.append(row)

    merged = []
    missing = []
    duplicate_ids = []
    validation_errors = []
    for request in request_rows:
        request_id = request.get("experiment_request_id")
        traces = trace_by_id.get(request_id, [])
        if not traces:
            missing.append(request_id)
            continue
        if len(traces) > 1:
            duplicate_ids.append(request_id)
        trace = traces[0]
        prompt_tokens = request.get("prompt_tokens")
        if prompt_tokens != trace["num_prompt_tokens"]:
            validation_errors.append(
                f"{request_id}: request prompt_tokens={prompt_tokens}, "
                f"trace={trace['num_prompt_tokens']}"
            )
        expected_physical = (trace["num_prompt_tokens"] + args.block_size - 1) // args.block_size
        if trace["physical_blocks"] != expected_physical:
            validation_errors.append(
                f"{request_id}: physical_blocks={trace['physical_blocks']}, "
                f"expected={expected_physical}"
            )
        if trace["local_hbm_hit_token_remainder"] != 0:
            validation_errors.append(
                f"{request_id}: non-block-aligned HBM hit token count"
            )
        if trace["local_hbm_hit_blocks"] > trace["physical_blocks"]:
            validation_errors.append(
                f"{request_id}: HBM hit blocks exceed physical blocks"
            )
        merged.append(
            {
                "experiment_request_id": request_id,
                "session_id": request["session_id"],
                "session_order": request["session_order"],
                "turn_index": request["turn_index"],
                "sample_id": request["sample_id"],
                "request_arrival_unix": request.get("request_arrival_unix"),
                "prompt_tokens": trace["num_prompt_tokens"],
                "block_size_tokens": trace["block_size_tokens"],
                "physical_blocks": trace["physical_blocks"],
                "full_hashed_blocks": trace["full_hashed_blocks"],
                "partial_no_hash_tail": trace["partial_no_hash_tail"],
                "hbm_hit_blocks": trace["local_hbm_hit_blocks"],
                "hbm_hit_tokens": trace["local_hbm_hit_tokens"],
                "cpu_hit_blocks": trace["external_cpu_hit_blocks"],
                "cpu_hit_tokens": trace["external_cpu_hit_tokens"],
                "tokens_requiring_compute": trace["tokens_requiring_compute"],
                "prefill_latency_ms": request.get("prefill_latency_ms"),
                "ttft_ms": request.get("first_token_latency_ms"),
                "e2el_ms": request.get("e2el_ms"),
            }
        )

    fieldnames = list(merged[0]) if merged else []
    csv_path = args.output_dir / "turn_block_hits.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(merged)
    jsonl_path = args.output_dir / "turn_block_hits.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as file:
        for row in merged:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_physical = sum(row["physical_blocks"] for row in merged)
    total_hbm_hits = sum(row["hbm_hit_blocks"] for row in merged)
    total_cpu_hits = sum(row["cpu_hit_blocks"] for row in merged)
    summary = {
        "definition": {
            "denominator": "sum ceil(prompt_tokens / 128) over successful measurement turns actually sent",
            "numerator": "sum Prefiller-local HBM hit blocks reported by Scheduler",
            "partial_no_hash_tail": "counts as one physical denominator block and cannot contribute an HBM hit",
            "decoder_cache": "excluded",
        },
        "measurement_session_order": [
            args.measurement_start_order,
            args.measurement_end_order,
        ],
        "successful_measurement_turns": len(request_rows),
        "merged_turns": len(merged),
        "total_physical_blocks": total_physical,
        "total_hbm_hit_blocks": total_hbm_hits,
        "prefiller_hbm_block_hit_ratio": (
            total_hbm_hits / total_physical if total_physical else None
        ),
        "diagnostic_total_cpu_hit_blocks": total_cpu_hits,
        "diagnostic_cpu_block_ratio_over_physical": (
            total_cpu_hits / total_physical if total_physical else None
        ),
        "partial_no_hash_tail_turns": sum(
            bool(row["partial_no_hash_tail"]) for row in merged
        ),
        "missing_trace_count": len(missing),
        "missing_trace_ids": missing[:100],
        "duplicate_trace_request_count": len(duplicate_ids),
        "duplicate_trace_ids": duplicate_ids[:100],
        "trace_events_by_request_multiplicity": dict(
            sorted(Counter(len(rows) for rows in trace_by_id.values()).items())
        ),
        "validation_error_count": len(validation_errors),
        "validation_errors": validation_errors[:100],
    }
    summary_path = args.output_dir / "turn_block_hit_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if missing or validation_errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
