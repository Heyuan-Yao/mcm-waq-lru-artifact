#!/usr/bin/env python3
"""Stream ShareGPT and reproducibly sample complete multi-turn conversations."""

from __future__ import annotations

import argparse
import codecs
import hashlib
import json
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterator


DEFAULT_SHAREGPT_URL = (
    "https://huggingface.co/datasets/anon8231489123/"
    "ShareGPT_Vicuna_unfiltered/resolve/main/"
    "ShareGPT_V3_unfiltered_cleaned_split.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Uniformly sample complete ShareGPT conversations with at least two "
            "user/assistant turns using reservoir sampling."
        )
    )
    parser.add_argument("--url", default=DEFAULT_SHAREGPT_URL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=9000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-turns", type=int, default=2)
    parser.add_argument("--progress-every", type=int, default=10000)
    return parser.parse_args()


def normalize_text(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines()).strip()


def role_and_content(message: dict[str, Any]) -> tuple[str, str] | None:
    role = str(message.get("from", message.get("role", ""))).lower()
    content = message.get("value", message.get("content"))
    if not isinstance(content, str):
        return None
    content = normalize_text(content)
    if not content:
        return None
    if role in {"human", "user"}:
        return "user", content
    if role in {"gpt", "assistant"}:
        return "assistant", content
    return None


def complete_pairs(record: dict[str, Any]) -> list[dict[str, str]]:
    """Return chronological, complete user/assistant pairs only."""
    raw_messages = record.get("conversations") or record.get("messages")
    if not isinstance(raw_messages, list):
        return []

    paired_messages: list[dict[str, str]] = []
    waiting_user: str | None = None
    for raw_message in raw_messages:
        if not isinstance(raw_message, dict):
            continue
        parsed = role_and_content(raw_message)
        if parsed is None:
            continue
        role, content = parsed
        if role == "user":
            waiting_user = content
        elif waiting_user is not None:
            paired_messages.extend(
                [
                    {"role": "user", "content": waiting_user},
                    {"role": "assistant", "content": content},
                ]
            )
            waiting_user = None
    return paired_messages


def canonical_digest(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def skip_array_separators(buffer: str, position: int) -> int:
    while position < len(buffer) and buffer[position] in " \r\n\t,[":
        position += 1
    return position


def stream_json_array(url: str) -> Iterator[Any]:
    decoder = json.JSONDecoder()
    utf8_decoder = codecs.getincrementaldecoder("utf-8")()
    buffer = ""
    position = 0

    request = urllib.request.Request(url, headers={"User-Agent": "sharegpt-sampler/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                buffer += utf8_decoder.decode(b"", final=True)
                break
            buffer += utf8_decoder.decode(chunk)
            while True:
                position = skip_array_separators(buffer, position)
                if position >= len(buffer):
                    buffer = ""
                    position = 0
                    break
                if buffer[position] == "]":
                    return
                try:
                    record, end = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    if position > 0:
                        buffer = buffer[position:]
                        position = 0
                    break
                yield record
                position = end

    position = skip_array_separators(buffer, position)
    while position < len(buffer) and buffer[position] != "]":
        record, position = decoder.raw_decode(buffer, position)
        yield record
        position = skip_array_separators(buffer, position)


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0 or args.min_turns < 2:
        raise SystemExit("--num-samples must be positive and --min-turns must be >= 2")

    rng = random.Random(args.seed)
    reservoir: list[dict[str, Any]] = []
    seen_digests: set[str] = set()
    scanned = 0
    eligible = 0
    duplicate_eligible = 0
    started_at = time.time()

    print(f"Streaming ShareGPT from: {args.url}", file=sys.stderr)
    print(
        f"Reservoir-sampling {args.num_samples} conversations with seed={args.seed}",
        file=sys.stderr,
    )

    for source_index, record in enumerate(stream_json_array(args.url)):
        scanned = source_index + 1
        if not isinstance(record, dict):
            continue
        messages = complete_pairs(record)
        turn_count = len(messages) // 2
        if turn_count < args.min_turns:
            continue

        digest = canonical_digest(messages)
        if digest in seen_digests:
            duplicate_eligible += 1
            continue
        seen_digests.add(digest)

        row = {
            "source": "ShareGPT_V3_unfiltered_cleaned_split",
            "source_index": source_index,
            "source_id": record.get("id", record.get("conversation_id")),
            "conversation_sha256": digest,
            "turn_count": turn_count,
            "messages": messages,
        }
        eligible += 1
        if len(reservoir) < args.num_samples:
            reservoir.append(row)
        else:
            replacement_index = rng.randrange(eligible)
            if replacement_index < args.num_samples:
                reservoir[replacement_index] = row

        if scanned % args.progress_every == 0:
            print(
                f"scanned={scanned} eligible_unique={eligible} "
                f"reservoir={len(reservoir)} elapsed={time.time() - started_at:.1f}s",
                file=sys.stderr,
                flush=True,
            )

    if len(reservoir) < args.num_samples:
        raise SystemExit(
            f"Only found {len(reservoir)} unique conversations with >= "
            f"{args.min_turns} turns after scanning {scanned} records."
        )

    reservoir.sort(key=lambda row: row["source_index"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        for sample_id, row in enumerate(reservoir):
            row["sample_id"] = sample_id
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "created_at_unix": int(time.time()),
        "source_url": args.url,
        "output_path": str(args.output),
        "selection": "uniform_reservoir_sample_of_unique_eligible_conversations",
        "seed": args.seed,
        "num_samples": args.num_samples,
        "min_complete_user_assistant_turns": args.min_turns,
        "scanned_source_records": scanned,
        "eligible_unique_conversations": eligible,
        "duplicate_eligible_conversations_skipped": duplicate_eligible,
        "turn_definition": "one complete user message followed by one assistant message",
    }
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote dataset: {args.output}")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
