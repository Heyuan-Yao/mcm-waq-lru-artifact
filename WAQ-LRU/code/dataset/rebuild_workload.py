#!/usr/bin/env python3
"""Rebuild a local workload from the released source identifiers.

The release intentionally excludes conversation text. This script joins the
released IDs to a researcher-provided ShareGPT JSON file and/or directory of
WildChat-AQA Parquet shards, verifies each normalized conversation against its
released SHA-256 digest, and writes a local JSONL workload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def normalize_text(value: str) -> str:
    return "\n".join(line.rstrip() for line in value.strip().splitlines()).strip()


def normalize_messages(raw_messages: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    # Pair each assistant response with the most recent unmatched user prompt.
    # This is intentionally identical to the sampling pipeline.
    paired: list[dict[str, str]] = []
    waiting_user: str | None = None
    for message in raw_messages:
        role = str(message.get("from", message.get("role", ""))).lower()
        content = message.get("value", message.get("content"))
        if not isinstance(content, str):
            continue
        content = normalize_text(content)
        if not content:
            continue
        if role in {"human", "user"}:
            waiting_user = content
        elif role in {"gpt", "assistant"}:
            if waiting_user is not None:
                paired.extend(
                    (
                        {"role": "user", "content": waiting_user},
                        {"role": "assistant", "content": content},
                    )
                )
                waiting_user = None
    return paired


def conversation_sha256(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_release_ids(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                record = json.loads(line)
                record["_line_number"] = line_number
                records.append(record)
    return records


def verify_hash(item: dict[str, Any], messages: list[dict[str, str]]) -> None:
    observed = conversation_sha256(messages)
    expected = str(item["conversation_sha256"])
    if observed != expected:
        raise ValueError(
            f"Conversation hash mismatch for {item['sample_id']}: "
            f"expected {expected}, observed {observed}. "
            "Check the dataset version and preprocessing format."
        )


def reconstruct_sharegpt(
    wanted: list[dict[str, Any]], source_path: Path
) -> dict[str, list[dict[str, str]]]:
    with source_path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON array in {source_path}")

    recovered: dict[str, list[dict[str, str]]] = {}
    for item in wanted:
        position = int(item["source_position"])
        if position < 0 or position >= len(rows):
            raise IndexError(f"ShareGPT source_position {position} is outside {source_path}")
        row = rows[position]
        source_id = str(row.get("id", ""))
        if source_id != str(item["source_id"]):
            raise ValueError(
                f"ShareGPT source ID mismatch at position {position}: "
                f"expected {item['source_id']!r}, found {source_id!r}"
            )
        messages = normalize_messages(row.get("conversations", row.get("messages", [])))
        verify_hash(item, messages)
        recovered[item["sample_id"]] = messages
    return recovered


def reconstruct_wildchat(
    wanted: list[dict[str, Any]], parquet_dir: Path
) -> dict[str, list[dict[str, str]]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError("WildChat reconstruction requires pyarrow") from exc

    by_shard: dict[str, list[tuple[dict[str, Any], int]]] = {}
    for item in wanted:
        shard_name, row_text = str(item["source_position"]).rsplit(":", 1)
        by_shard.setdefault(shard_name, []).append((item, int(row_text)))

    recovered: dict[str, list[dict[str, str]]] = {}
    for shard_name, selections in by_shard.items():
        shard_path = parquet_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing WildChat shard: {shard_path}")
        table = pq.read_table(shard_path, columns=["conversation", "hash"])
        conversations = table.column("conversation")
        hashes = table.column("hash")
        for item, row_number in selections:
            if row_number < 0 or row_number >= table.num_rows:
                raise IndexError(f"Row {row_number} is outside {shard_path}")
            source_id = str(hashes[row_number].as_py())
            if source_id != str(item["source_id"]):
                raise ValueError(
                    f"WildChat source ID mismatch at {shard_name}:{row_number}: "
                    f"expected {item['source_id']!r}, found {source_id!r}"
                )
            messages = normalize_messages(conversations[row_number].as_py() or [])
            verify_hash(item, messages)
            recovered[item["sample_id"]] = messages
    return recovered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-ids", type=Path, required=True)
    parser.add_argument("--sharegpt-json", type=Path)
    parser.add_argument("--wildchat-parquet-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    released = load_release_ids(args.dataset_ids)
    sharegpt = [item for item in released if item["source"] == "sharegpt"]
    wildchat = [item for item in released if item["source"] == "wildchat"]
    unsupported = sorted({item["source"] for item in released} - {"sharegpt", "wildchat"})
    if unsupported:
        raise ValueError(f"Unsupported source values: {unsupported}")

    recovered: dict[str, list[dict[str, str]]] = {}
    if sharegpt:
        if args.sharegpt_json is None:
            parser.error("This ID file requires --sharegpt-json")
        recovered.update(reconstruct_sharegpt(sharegpt, args.sharegpt_json))
    if wildchat:
        if args.wildchat_parquet_dir is None:
            parser.error("This ID file requires --wildchat-parquet-dir")
        recovered.update(reconstruct_wildchat(wildchat, args.wildchat_parquet_dir))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for item in released:
            output = {key: value for key, value in item.items() if not key.startswith("_")}
            output["messages"] = recovered[item["sample_id"]]
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")

    print(f"Reconstructed and verified {len(released)} conversations in {args.output}")


if __name__ == "__main__":
    main()
