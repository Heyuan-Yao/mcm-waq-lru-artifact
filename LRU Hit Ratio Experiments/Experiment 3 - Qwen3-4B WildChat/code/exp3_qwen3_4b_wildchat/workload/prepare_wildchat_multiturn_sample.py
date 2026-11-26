#!/usr/bin/env python3
"""Build a reproducible English multi-turn workload from WildChat-4.8M."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


DEFAULT_DATASET = "allenai/WildChat-4.8M"
DEFAULT_PARQUET_API = "https://datasets-server.huggingface.co/parquet"
EXCLUDED_MODELS = {"o1-mini", "o1-preview"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample complete, non-redacted English multi-turn conversations from "
            "the public non-toxic WildChat-4.8M Parquet export."
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=6000)
    parser.add_argument("--warmup-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-turns", type=int, default=2)
    parser.add_argument(
        "--sampled-shards",
        type=int,
        default=8,
        help="Number of deterministic random Parquet shards used as the sampling frame.",
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--keep-parquet", action="store_true")
    return parser.parse_args()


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
            messages.extend(
                [
                    {"role": "user", "content": waiting_user},
                    {"role": "assistant", "content": content},
                ]
            )
            waiting_user = None
    return messages


def canonical_digest(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def fetch_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "wildchat-kv-sampler/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def parquet_manifest(dataset: str) -> list[dict[str, Any]]:
    from urllib.parse import urlencode

    payload = fetch_json(f"{DEFAULT_PARQUET_API}?{urlencode({'dataset': dataset})}")
    files = [
        row
        for row in payload.get("parquet_files", [])
        if row.get("config") == "default" and row.get("split") == "train"
    ]
    if not files:
        raise RuntimeError(f"No train Parquet files returned for {dataset}")
    return sorted(files, key=lambda row: str(row.get("filename", "")))


def download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "wildchat-kv-sampler/1.0"})
    with urllib.request.urlopen(request, timeout=300) as response:
        with destination.open("wb") as output_file:
            shutil.copyfileobj(response, output_file, length=1024 * 1024)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0:
        raise SystemExit("--num-samples must be positive")
    if not 0 < args.warmup_samples < args.num_samples:
        raise SystemExit("--warmup-samples must be between 1 and num-samples - 1")
    if args.min_turns < 2:
        raise SystemExit("--min-turns must be at least 2")

    started_at = time.time()
    shard_rng = random.Random(args.seed)
    sample_rng = random.Random(args.seed ^ 0x57494C44)
    split_rng = random.Random(args.seed ^ 0x53504C49)

    manifest_rows = parquet_manifest(args.dataset)
    if not 0 < args.sampled_shards <= len(manifest_rows):
        raise SystemExit(
            f"--sampled-shards must be between 1 and {len(manifest_rows)}"
        )
    selected = shard_rng.sample(manifest_rows, args.sampled_shards)
    selected.sort(key=lambda row: str(row["filename"]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir = args.output_dir / "source_parquet"
    parquet_dir.mkdir(exist_ok=True)

    reservoir: list[dict[str, Any]] = []
    seen_digests: set[str] = set()
    scanned = 0
    eligible = 0
    duplicates = 0
    rejected = {
        "non_english": 0,
        "too_few_turns": 0,
        "redacted": 0,
        "excluded_model": 0,
        "incomplete_or_empty": 0,
    }
    processed_shards: list[dict[str, Any]] = []

    columns = [
        "conversation_hash",
        "model",
        "timestamp",
        "conversation",
        "turn",
        "language",
        "redacted",
    ]

    for shard_number, shard in enumerate(selected, start=1):
        filename = str(shard["filename"])
        local_path = parquet_dir / filename
        print(
            f"[{shard_number}/{len(selected)}] downloading {filename} "
            f"({int(shard.get('size', 0)) / 1024**2:.1f} MiB)",
            file=sys.stderr,
            flush=True,
        )
        download(str(shard["url"]), local_path)
        table = pq.read_table(local_path, columns=columns)
        shard_eligible = 0

        for source_row_index, raw in enumerate(table.to_pylist()):
            scanned += 1
            if raw.get("language") != "English":
                rejected["non_english"] += 1
                continue
            if int(raw.get("turn") or 0) < args.min_turns:
                rejected["too_few_turns"] += 1
                continue
            if bool(raw.get("redacted")):
                rejected["redacted"] += 1
                continue
            model = str(raw.get("model") or "")
            if model in EXCLUDED_MODELS:
                rejected["excluded_model"] += 1
                continue

            messages = complete_pairs(raw.get("conversation"))
            turn_count = len(messages) // 2
            if turn_count < args.min_turns:
                rejected["incomplete_or_empty"] += 1
                continue

            digest = canonical_digest(messages)
            if digest in seen_digests:
                duplicates += 1
                continue
            seen_digests.add(digest)

            row = {
                "source": "allenai/WildChat-4.8M",
                "source_shard": filename,
                "source_row_index": source_row_index,
                "source_conversation_hash": raw.get("conversation_hash"),
                "source_model": model,
                "source_timestamp": (
                    raw["timestamp"].isoformat()
                    if hasattr(raw.get("timestamp"), "isoformat")
                    else str(raw.get("timestamp") or "")
                ),
                "language": "English",
                "conversation_sha256": digest,
                "turn_count": turn_count,
                "messages": messages,
            }
            eligible += 1
            shard_eligible += 1
            if len(reservoir) < args.num_samples:
                reservoir.append(row)
            else:
                replacement_index = sample_rng.randrange(eligible)
                if replacement_index < args.num_samples:
                    reservoir[replacement_index] = row

        processed_shards.append(
            {
                "filename": filename,
                "url": shard["url"],
                "size_bytes": int(shard.get("size", 0)),
                "rows": table.num_rows,
                "eligible_unique_rows": shard_eligible,
            }
        )
        print(
            f"[{shard_number}/{len(selected)}] rows={table.num_rows} "
            f"eligible_unique={shard_eligible} cumulative_eligible={eligible}",
            file=sys.stderr,
            flush=True,
        )
        if not args.keep_parquet:
            local_path.unlink()

    if not args.keep_parquet:
        parquet_dir.rmdir()
    if len(reservoir) < args.num_samples:
        raise SystemExit(
            f"Only found {len(reservoir)} eligible unique conversations; "
            "increase --sampled-shards."
        )

    split_rng.shuffle(reservoir)
    warmup = reservoir[: args.warmup_samples]
    measurement = reservoir[args.warmup_samples :]
    for sample_id, row in enumerate(reservoir):
        row["sample_id"] = sample_id
        row["phase"] = "warmup" if sample_id < args.warmup_samples else "measurement"
        row["phase_index"] = (
            sample_id if sample_id < args.warmup_samples else sample_id - args.warmup_samples
        )

    stem = f"wildchat_english_multiturn_{args.num_samples}_seed{args.seed}"
    combined_path = args.output_dir / f"{stem}.jsonl"
    warmup_path = args.output_dir / f"warmup_{len(warmup)}.jsonl"
    measurement_path = args.output_dir / f"measurement_{len(measurement)}.jsonl"
    write_jsonl(combined_path, reservoir)
    write_jsonl(warmup_path, warmup)
    write_jsonl(measurement_path, measurement)

    def split_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        turns = [int(row["turn_count"]) for row in rows]
        model_counts: dict[str, int] = {}
        for row in rows:
            model = str(row["source_model"])
            model_counts[model] = model_counts.get(model, 0) + 1
        return {
            "conversations": len(rows),
            "total_turns": sum(turns),
            "mean_turns": sum(turns) / len(turns),
            "min_turns": min(turns),
            "max_turns": max(turns),
            "source_model_counts": dict(sorted(model_counts.items())),
        }

    manifest = {
        "created_at_unix": int(time.time()),
        "dataset": args.dataset,
        "dataset_variant": "public non-toxic WildChat-4.8M",
        "selection": (
            "uniform reservoir sample of eligible unique conversations within "
            "a deterministic random sample of official Parquet shards"
        ),
        "seed": args.seed,
        "sampling_frame": {
            "available_train_shards": len(manifest_rows),
            "sampled_train_shards": len(selected),
            "processed_shards": processed_shards,
            "scanned_rows": scanned,
            "eligible_unique_rows": eligible,
            "duplicate_eligible_rows_skipped": duplicates,
            "rejected_rows": rejected,
        },
        "filters": {
            "top_level_language": "English",
            "minimum_complete_user_assistant_turns": args.min_turns,
            "top_level_redacted": False,
            "any_message_redacted": False,
            "excluded_source_models": sorted(EXCLUDED_MODELS),
        },
        "privacy": (
            "Only message roles/content and experiment-relevant provenance are kept; "
            "IP hashes, geography, headers, user agents, moderation payloads, and "
            "per-message identifiers are ignored."
        ),
        "split": {
            "combined_file": combined_path.name,
            "warmup_file": warmup_path.name,
            "measurement_file": measurement_path.name,
            "warmup_semantics": "first 1000 combined rows",
            "measurement_semantics": "remaining 5000 combined rows",
        },
        "statistics": {
            "all": split_stats(reservoir),
            "warmup": split_stats(warmup),
            "measurement": split_stats(measurement),
        },
        "elapsed_seconds": time.time() - started_at,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote combined workload: {combined_path}")
    print(f"Wrote warm-up split: {warmup_path}")
    print(f"Wrote measurement split: {measurement_path}")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
