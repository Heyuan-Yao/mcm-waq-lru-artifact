#!/usr/bin/env python3
"""Create frozen session-arrival traces by rescaling one unit-rate trace."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rates", nargs="+", type=float, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def number_label(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def main() -> None:
    args = parse_args()
    if any(rate <= 0 for rate in args.rates):
        raise SystemExit("All rates must be positive")

    source_rows = load_jsonl(args.input)
    if len(source_rows) != 6000:
        raise ValueError(f"Expected 6000 sessions, found {len(source_rows)}")
    if any(row.get("unit_rate_interarrival_s") is None for row in source_rows):
        raise ValueError("Input trace does not contain frozen unit-rate variates")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[dict[str, Any]] = []
    for rate in args.rates:
        phase_elapsed = {"warmup": 0.0, "measurement": 0.0}
        previous_phase: str | None = None
        rows: list[dict[str, Any]] = []
        for source in source_rows:
            row = dict(source)
            phase = row["phase"]
            unit_interarrival = float(row["unit_rate_interarrival_s"])
            if phase != previous_phase:
                interarrival = 0.0
                phase_elapsed[phase] = 0.0
                previous_phase = phase
            else:
                interarrival = unit_interarrival / rate
                phase_elapsed[phase] += interarrival
            row["session_rate"] = rate
            row["interarrival_s"] = interarrival
            row["phase_arrival_s"] = phase_elapsed[phase]
            rows.append(row)

        output_path = (
            args.output_dir
            / f"session_trace_rate{number_label(rate)}_1000w_5000m.jsonl"
        )
        write_jsonl(output_path, rows)
        outputs.append(
            {
                "rate": rate,
                "path": output_path.name,
                "sha256": sha256(output_path),
            }
        )

    manifest = {
        "source_trace": str(args.input),
        "source_sha256": sha256(args.input),
        "construction": (
            "same session order and unit-rate exponential variates as the "
            "frozen Experiment 2 trace; arrival increments are unit variates/rate"
        ),
        "sessions": len(source_rows),
        "warmup_sessions": sum(row["phase"] == "warmup" for row in source_rows),
        "measurement_sessions": sum(
            row["phase"] == "measurement" for row in source_rows
        ),
        "outputs": outputs,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
