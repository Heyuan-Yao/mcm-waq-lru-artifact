#!/usr/bin/env python3
"""Build a deterministic superposition of two workflow Poisson streams."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument(
        "--rate-scale",
        type=float,
        default=1.0,
        help="Multiply every workflow's conversation arrival rate by this factor.",
    )
    parser.add_argument("--mit-w1", type=float, default=None)
    parser.add_argument("--mit-w2", type=float, default=None)
    parser.add_argument("--lambda-w1", type=float, default=None)
    parser.add_argument("--lambda-w2", type=float, default=None)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            stream.write("\n")


def main() -> None:
    args = parse_args()
    if args.rate_scale <= 0:
        raise SystemExit("rate scale must be positive")
    conversations = load_jsonl(args.workload)
    if not conversations:
        raise SystemExit("empty workload")
    required = {"phase", "workflow_id", "turn_count"}
    if any(not required <= row.keys() for row in conversations):
        raise SystemExit(f"workload rows need fields {sorted(required)}")

    rngs: dict[tuple[str, str], random.Random] = {}
    elapsed: dict[tuple[str, str], float] = {}
    arrivals: list[tuple[str, float, int, float, dict]] = []
    for sample_id, conversation in enumerate(conversations):
        phase = conversation["phase"]
        workflow_id = conversation["workflow_id"]
        key = (phase, workflow_id)
        if key not in rngs:
            key_seed = args.seed + sum(ord(ch) for ch in f"{phase}:{workflow_id}") * 1009
            rngs[key] = random.Random(key_seed)
            elapsed[key] = 0.0
        lambda_override = args.lambda_w1 if workflow_id == "w1" else args.lambda_w2
        source_lambda = lambda_override if lambda_override is not None else conversation.get("lambda")
        if source_lambda is None:
            raise SystemExit(
                f"workload row for {workflow_id} lacks lambda; pass --lambda-{workflow_id}"
            )
        rate = float(source_lambda) * args.rate_scale
        if rate <= 0:
            raise SystemExit("lambda must be positive")
        elapsed[key] += rngs[key].expovariate(rate)
        arrivals.append((phase, elapsed[key], sample_id, rate, conversation))

    phase_rank = {"warmup": 0, "measurement": 1}
    arrivals.sort(key=lambda item: (phase_rank[item[0]], item[1], item[2]))
    session_rows: list[dict] = []
    turn_rows: list[dict] = []
    phase_counts = {"warmup": 0, "measurement": 0}
    previous_arrival = {"warmup": 0.0, "measurement": 0.0}
    for session_order, (phase, phase_arrival_s, sample_id, rate, conversation) in enumerate(arrivals):
        workflow_id = conversation["workflow_id"]
        mit_override = args.mit_w1 if workflow_id == "w1" else args.mit_w2
        effective_mit = (
            float(mit_override)
            if mit_override is not None
            else float(conversation["mit_seconds"])
            if conversation.get("mit_seconds") is not None
            else None
        )
        if effective_mit is None:
            raise SystemExit(
                f"workload row for {workflow_id} lacks MIT; pass --mit-{workflow_id}"
            )
        if effective_mit <= 0:
            raise SystemExit("MIT must be positive")
        session_id = f"waq-{workflow_id}-{phase[0]}-{phase_counts[phase]:05d}"
        session_rows.append(
            {
                "session_id": session_id,
                "sample_id": sample_id,
                "session_order": session_order,
                "phase": phase,
                "phase_order": phase_counts[phase],
                "turn_count": conversation["turn_count"],
                "workflow_id": workflow_id,
                "session_rate": rate,
                "mit_seconds": effective_mit,
                "interarrival_s": phase_arrival_s - previous_arrival[phase],
                "phase_arrival_s": phase_arrival_s,
            }
        )
        previous_arrival[phase] = phase_arrival_s
        phase_counts[phase] += 1
        for turn_index in range(conversation["turn_count"]):
            turn_rows.append(
                {
                    "session_id": session_id,
                    "sample_id": sample_id,
                    "session_order": session_order,
                    "phase": phase,
                    "workflow_id": workflow_id,
                    "turn_index": turn_index,
                    "user_message_index": turn_index * 2,
                    "think_time_after_previous_s": 0.0,
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "session_trace.jsonl", session_rows)
    write_jsonl(args.output_dir / "turn_plan.jsonl", turn_rows)
    manifest = {
        "seed": args.seed,
        "rate_scale": args.rate_scale,
        "mit_seconds": {"w1": args.mit_w1, "w2": args.mit_w2},
        "base_lambda": {"w1": args.lambda_w1, "w2": args.lambda_w2},
        "session_arrival_process": "independent Poisson stream per workflow, then superposed",
        "interturn_process": "workflow-specific target exponential",
        "phase_counts": phase_counts,
        "sessions": len(session_rows),
        "turns": len(turn_rows),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
