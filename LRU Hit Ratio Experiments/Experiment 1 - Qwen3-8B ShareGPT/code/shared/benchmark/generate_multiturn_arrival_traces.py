#!/usr/bin/env python3
"""Generate reproducible session-arrival and per-turn think-time traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--session-rates",
        nargs="+",
        type=float,
        default=[0.5, 2.0, 4.0],
    )
    parser.add_argument(
        "--think-times",
        nargs="+",
        type=float,
        default=[10.0, 60.0, 300.0],
    )
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--warmup-sessions", type=int, default=1000)
    parser.add_argument(
        "--think-time-process",
        choices=("fixed", "exponential"),
        default="fixed",
    )
    return parser.parse_args()


def load_workload(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError(f"No conversations found in {path}")
    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("sample_id values must be unique")
    for row in rows:
        messages = row.get("messages") or []
        expected_turns = len(messages) // 2
        if expected_turns < 2 or len(messages) % 2:
            raise ValueError(f"sample_id={row['sample_id']} is not a complete multi-turn dialog")
        if row.get("turn_count") != expected_turns:
            raise ValueError(f"sample_id={row['sample_id']} has inconsistent turn_count")
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def number_label(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> None:
    args = parse_args()
    if any(rate <= 0 for rate in args.session_rates):
        raise SystemExit("All --session-rates must be positive")
    if any(think_time < 0 for think_time in args.think_times):
        raise SystemExit("All --think-times must be non-negative")

    conversations = load_workload(args.workload)
    if not 0 <= args.warmup_sessions < len(conversations):
        raise SystemExit("--warmup-sessions must be in [0, number of conversations)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    order_rng = random.Random(args.seed)
    arrival_rng = random.Random(args.seed + 1)
    think_rng = random.Random(args.seed + 2)
    order_rng.shuffle(conversations)

    ordered_sessions: list[dict[str, Any]] = []
    for session_order, conversation in enumerate(conversations):
        phase = "warmup" if session_order < args.warmup_sessions else "measurement"
        phase_order = (
            session_order
            if phase == "warmup"
            else session_order - args.warmup_sessions
        )
        ordered_sessions.append(
            {
                "session_id": f"sg9k-{session_order:05d}",
                "sample_id": conversation["sample_id"],
                "source_index": conversation["source_index"],
                "session_order": session_order,
                "phase": phase,
                "phase_order": phase_order,
                "turn_count": conversation["turn_count"],
            }
        )

    session_order_path = args.output_dir / "session_order.jsonl"
    write_jsonl(session_order_path, ordered_sessions)

    unit_interarrivals = [0.0]
    unit_interarrivals.extend(
        arrival_rng.expovariate(1.0) for _ in range(len(ordered_sessions) - 1)
    )
    arrival_files: list[str] = []
    for rate in args.session_rates:
        phase_elapsed = {"warmup": 0.0, "measurement": 0.0}
        arrival_rows: list[dict[str, Any]] = []
        previous_phase: str | None = None
        for session, unit_interarrival in zip(ordered_sessions, unit_interarrivals):
            phase = session["phase"]
            if phase != previous_phase:
                interarrival = 0.0
                phase_elapsed[phase] = 0.0
                previous_phase = phase
            else:
                interarrival = unit_interarrival / rate
                phase_elapsed[phase] += interarrival
            arrival_rows.append(
                {
                    **session,
                    "session_rate": rate,
                    "unit_rate_interarrival_s": unit_interarrival,
                    "interarrival_s": interarrival,
                    "phase_arrival_s": phase_elapsed[phase],
                }
            )
        path = args.output_dir / f"session_arrivals_rate{number_label(rate)}.jsonl"
        write_jsonl(path, arrival_rows)
        arrival_files.append(path.name)

    unit_think_times: dict[tuple[str, int], float] = {}
    for session in ordered_sessions:
        for turn_index in range(1, session["turn_count"]):
            unit_think_times[(session["session_id"], turn_index)] = (
                think_rng.expovariate(1.0)
                if args.think_time_process == "exponential"
                else 1.0
            )

    turn_files: list[str] = []
    total_turns = 0
    for think_time in args.think_times:
        turn_rows: list[dict[str, Any]] = []
        for session in ordered_sessions:
            for turn_index in range(session["turn_count"]):
                scaled_think_time = (
                    0.0
                    if turn_index == 0
                    else think_time
                    * unit_think_times[(session["session_id"], turn_index)]
                )
                turn_rows.append(
                    {
                        "session_id": session["session_id"],
                        "sample_id": session["sample_id"],
                        "session_order": session["session_order"],
                        "phase": session["phase"],
                        "turn_index": turn_index,
                        "user_message_index": turn_index * 2,
                        "think_time_after_previous_s": scaled_think_time,
                    }
                )
        total_turns = len(turn_rows)
        path = args.output_dir / f"turn_plan_think{number_label(think_time)}.jsonl"
        write_jsonl(path, turn_rows)
        turn_files.append(path.name)

    manifest = {
        "workload": str(args.workload),
        "workload_sha256": sha256(args.workload),
        "selection_seed": args.seed,
        "arrival_seed": args.seed + 1,
        "session_order": "fixed seeded shuffle",
        "session_arrival_process": "homogeneous Poisson; shared unit-rate exponential variates scaled by session rate",
        "turn_arrival_process": (
            "previous turn completion + fixed per-turn think time"
            if args.think_time_process == "fixed"
            else "previous turn completion + exponential per-turn think time"
        ),
        "think_time_process": args.think_time_process,
        "think_time_seed": args.seed + 2,
        "warmup_semantics": "warmup phase drains completely before measurement phase starts; cache is retained",
        "conversations": len(ordered_sessions),
        "warmup_sessions": args.warmup_sessions,
        "measurement_sessions": len(ordered_sessions) - args.warmup_sessions,
        "turns": total_turns,
        "session_rates": args.session_rates,
        "think_times_s": args.think_times,
        "files": {
            "session_order": session_order_path.name,
            "session_arrivals": arrival_files,
            "turn_plans": turn_files,
        },
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Wrote traces to: {args.output_dir}")


if __name__ == "__main__":
    main()
