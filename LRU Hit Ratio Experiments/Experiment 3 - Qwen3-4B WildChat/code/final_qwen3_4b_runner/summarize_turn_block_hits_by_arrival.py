#!/usr/bin/env python3
import argparse
import glob
import json
import math
from collections import defaultdict, deque
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", required=True)
    parser.add_argument("--trace", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def load_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    args = parse_args()
    requests = [row for row in load_jsonl(args.requests) if row.get("status") == "ok"]
    requests.sort(key=lambda row: row["request_arrival_unix"])

    trace_paths = []
    for pattern in args.trace:
        trace_paths.extend(glob.glob(pattern))
    traces = [row for path in trace_paths for row in load_jsonl(path)]
    traces.sort(key=lambda row: row["timestamp_unix_ns"])

    waiting = defaultdict(deque)
    request_index = 0
    matched = []
    for trace in traces:
        trace_time = trace["timestamp_unix_ns"] / 1e9
        while request_index < len(requests) and requests[request_index]["request_arrival_unix"] <= trace_time:
            request = requests[request_index]
            waiting[request["prompt_tokens"]].append(request)
            request_index += 1
        token_count = trace["num_prompt_tokens"]
        if not waiting[token_count]:
            raise RuntimeError(f"No arrived request matches trace token count {token_count} at {trace_time}")
        matched.append((waiting[token_count].popleft(), trace))

    unmatched_requests = len(requests) - len(matched)
    measurement = [
        (request, trace)
        for request, trace in matched
        if 1000 <= request["session_order"] <= 5999
    ]
    physical_blocks = sum(trace["physical_blocks"] for _, trace in measurement)
    expected_physical_blocks = sum(math.ceil(request["prompt_tokens"] / 128) for request, _ in measurement)
    hbm_hit_blocks = sum(trace["local_hbm_hit_blocks"] for _, trace in measurement)
    cpu_hit_blocks = sum(trace["external_cpu_hit_blocks"] for _, trace in measurement)

    summary = {
        "matching_method": "chronological arrival matching by exact prompt-token count",
        "successful_requests": len(requests),
        "trace_events": len(traces),
        "matched_events": len(matched),
        "unmatched_requests": unmatched_requests,
        "measurement_turns": len(measurement),
        "total_physical_blocks": physical_blocks,
        "expected_physical_blocks_from_requests": expected_physical_blocks,
        "physical_block_validation_passed": physical_blocks == expected_physical_blocks,
        "total_hbm_hit_blocks": hbm_hit_blocks,
        "prefiller_hbm_block_hit_ratio": hbm_hit_blocks / physical_blocks,
        "diagnostic_total_cpu_hit_blocks": cpu_hit_blocks,
    }
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
