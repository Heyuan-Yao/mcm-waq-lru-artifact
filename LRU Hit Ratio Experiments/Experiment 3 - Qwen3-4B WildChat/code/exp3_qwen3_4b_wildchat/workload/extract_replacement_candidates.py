#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prepare_wildchat_multiturn_sample import (
    EXCLUDED_MODELS,
    canonical_digest,
    complete_pairs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--existing-workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download-dir", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    existing = {
        json.loads(line)["conversation_sha256"]
        for line in args.existing_workload.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    args.download_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict] = []

    columns = [
        "conversation_hash",
        "model",
        "timestamp",
        "conversation",
        "turn",
        "language",
        "redacted",
    ]
    for shard in manifest["sampling_frame"]["processed_shards"]:
        filename = shard["filename"]
        local_path = args.download_dir / filename
        if not local_path.exists():
            request = urllib.request.Request(
                shard["url"], headers={"User-Agent": "wildchat-kv-replacement/1.0"}
            )
            with urllib.request.urlopen(request, timeout=300) as response:
                local_path.write_bytes(response.read())

        table = pq.read_table(local_path, columns=columns)
        for source_row_index, raw in enumerate(table.to_pylist()):
            if raw.get("language") != "English":
                continue
            if int(raw.get("turn") or 0) < 2 or bool(raw.get("redacted")):
                continue
            model = str(raw.get("model") or "")
            if model in EXCLUDED_MODELS:
                continue
            messages = complete_pairs(raw.get("conversation"))
            if len(messages) < 4:
                continue
            digest = canonical_digest(messages)
            if digest in existing:
                continue
            existing.add(digest)
            candidates.append(
                {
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
                    "turn_count": len(messages) // 2,
                    "messages": messages,
                }
            )
            if len(candidates) >= args.candidate_count:
                break
        if len(candidates) >= args.candidate_count:
            break

    if len(candidates) < args.candidate_count:
        raise SystemExit(
            f"found only {len(candidates)} unseen candidates; inspect more shards"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        for row in candidates:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(candidates)} candidates to {args.output}")


if __name__ == "__main__":
    main()
