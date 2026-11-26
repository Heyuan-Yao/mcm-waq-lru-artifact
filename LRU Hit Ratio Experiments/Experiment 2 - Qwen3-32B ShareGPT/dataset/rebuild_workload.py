#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator


def normalize_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return "\n".join(line.rstrip() for line in value.strip().splitlines()).strip()


def complete_pairs(record: dict[str, Any]) -> list[dict[str, str]]:
    raw_messages = record.get("conversations") or record.get("messages")
    if not isinstance(raw_messages, list):
        return []
    messages: list[dict[str, str]] = []
    waiting_user: str | None = None
    for raw_message in raw_messages:
        if not isinstance(raw_message, dict):
            continue
        role = str(raw_message.get("from", raw_message.get("role", ""))).lower()
        content = normalize_text(raw_message.get("value", raw_message.get("content")))
        if not content:
            continue
        if role in {"human", "user"}:
            waiting_user = content
        elif role in {"gpt", "assistant"} and waiting_user is not None:
            messages.extend([
                {"role": "user", "content": waiting_user},
                {"role": "assistant", "content": content},
            ])
            waiting_user = None
    return messages


def digest(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stream_json_array(path: Path) -> Iterator[Any]:
    decoder = json.JSONDecoder()
    buffer = ""
    with path.open(encoding="utf-8") as source:
        while chunk := source.read(1024 * 1024):
            buffer += chunk
            while True:
                buffer = buffer.lstrip(" \r\n\t,[")
                if not buffer or buffer.startswith("]"):
                    break
                try:
                    record, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    break
                yield record
                buffer = buffer[end:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-json", type=Path, required=True)
    parser.add_argument("--source-records", type=Path, default=Path("source_records.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selected = [json.loads(line) for line in args.source_records.read_text(encoding="utf-8").splitlines() if line]
    by_index = {row["source_index"]: row for row in selected}
    rebuilt: dict[int, dict[str, Any]] = {}
    for source_index, record in enumerate(stream_json_array(args.source_json)):
        expected = by_index.get(source_index)
        if expected is None:
            continue
        messages = complete_pairs(record)
        actual_digest = digest(messages)
        if actual_digest != expected["conversation_sha256"]:
            raise RuntimeError(f"hash mismatch at source index {source_index}")
        rebuilt[expected["experiment_order"]] = {
            "source": expected["source"],
            "source_index": source_index,
            "source_id": expected["source_id"],
            "conversation_sha256": actual_digest,
            "turn_count": len(messages) // 2,
            "messages": messages,
            "sample_id": expected["sample_id"],
        }
    if len(rebuilt) != len(selected):
        raise RuntimeError(f"rebuilt {len(rebuilt)} of {len(selected)} conversations")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for order in range(len(selected)):
            output.write(json.dumps(rebuilt[order], ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
