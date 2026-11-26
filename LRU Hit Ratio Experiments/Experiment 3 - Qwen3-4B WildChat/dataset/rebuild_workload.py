#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def normalize_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return "\n".join(line.rstrip() for line in value.strip().splitlines()).strip()


def complete_pairs(raw_messages: Any) -> list[dict[str, str]]:
    if not isinstance(raw_messages, list):
        return []
    messages: list[dict[str, str]] = []
    waiting_user: str | None = None
    for raw_message in raw_messages:
        if not isinstance(raw_message, dict):
            continue
        if bool(raw_message.get("redacted")):
            return []
        role = str(raw_message.get("role", "")).lower()
        content = normalize_text(raw_message.get("content"))
        if not content:
            continue
        if role == "user":
            waiting_user = content
        elif role == "assistant" and waiting_user is not None:
            messages.extend([
                {"role": "user", "content": waiting_user},
                {"role": "assistant", "content": content},
            ])
            waiting_user = None
    return messages


def digest(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet-dir", type=Path, required=True)
    parser.add_argument("--source-records", type=Path, default=Path("source_records.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selected = [json.loads(line) for line in args.source_records.read_text(encoding="utf-8").splitlines() if line]
    by_shard: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        by_shard[row["source_shard"]].append(row)

    rebuilt: dict[int, dict[str, Any]] = {}
    columns = ["conversation_hash", "model", "timestamp", "conversation", "turn", "language", "redacted"]
    for shard, targets in by_shard.items():
        rows = pq.read_table(args.parquet_dir / shard, columns=columns).to_pylist()
        for expected in targets:
            raw = rows[expected["source_row_index"]]
            messages = complete_pairs(raw.get("conversation"))
            actual_digest = digest(messages)
            if actual_digest != expected["conversation_sha256"]:
                raise RuntimeError(f"hash mismatch at {shard}:{expected['source_row_index']}")
            rebuilt[expected["experiment_order"]] = {
                "source": expected["source"],
                "source_shard": shard,
                "source_row_index": expected["source_row_index"],
                "source_conversation_hash": raw.get("conversation_hash"),
                "source_model": str(raw.get("model") or ""),
                "source_timestamp": raw["timestamp"].isoformat() if hasattr(raw.get("timestamp"), "isoformat") else str(raw.get("timestamp") or ""),
                "language": expected["language"],
                "conversation_sha256": actual_digest,
                "turn_count": len(messages) // 2,
                "messages": messages,
                "sample_id": expected["sample_id"],
                "phase": expected["phase"],
                "phase_index": expected["phase_index"],
            }
    if len(rebuilt) != len(selected):
        raise RuntimeError(f"rebuilt {len(rebuilt)} of {len(selected)} conversations")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for order in range(len(selected)):
            output.write(json.dumps(rebuilt[order], ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
