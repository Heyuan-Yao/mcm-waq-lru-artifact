#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=128)
    return parser.parse_args()


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def describe(values: list[int]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": statistics.fmean(values) if values else None,
        "variance": statistics.pvariance(values) if values else None,
        "min": min(values) if values else None,
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values) if values else None,
    }


def common_prefix_length(left: list[int], right: list[int]) -> int:
    length = 0
    for left_token, right_token in zip(left, right):
        if left_token != right_token:
            break
        length += 1
    return length


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def write_counter(path: Path, counter: Counter[int], total: int) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["value", "count", "probability"])
        for value in sorted(counter):
            writer.writerow([value, counter[value], counter[value] / total])


def main() -> None:
    args = parse_args()
    if args.block_size <= 0:
        raise ValueError("--block-size must be positive")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer), trust_remote_code=False
    )
    conversations = [
        json.loads(line)
        for line in args.workload.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    turn_count_counter: Counter[int] = Counter()
    prompt_token_counter: Counter[int] = Counter()
    prompt_block_counter: Counter[int] = Counter()
    exact_new_block_counter: Counter[int] = Counter()
    approximate_new_block_counter: Counter[int] = Counter()
    user_token_counter: Counter[int] = Counter()
    assistant_token_counter: Counter[int] = Counter()
    records: list[dict[str, Any]] = []

    for conversation in conversations:
        turn_count = int(conversation["turn_count"])
        turn_count_counter[turn_count] += 1
        messages = conversation["messages"]
        previous_prompt_ids: list[int] | None = None
        previous_assistant_tokens = 0

        for turn_index in range(turn_count):
            user_message_index = turn_index * 2
            assistant_message_index = user_message_index + 1
            user_text = messages[user_message_index]["content"]
            assistant_text = messages[assistant_message_index]["content"]
            user_tokens = len(tokenizer.encode(user_text, add_special_tokens=False))
            assistant_tokens = len(
                tokenizer.encode(assistant_text, add_special_tokens=False)
            )
            prompt_messages = messages[: user_message_index + 1]
            prompt_encoding = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompt_ids = (
                prompt_encoding["input_ids"]
                if hasattr(prompt_encoding, "keys")
                and "input_ids" in prompt_encoding
                else prompt_encoding
            )
            prompt_tokens = len(prompt_ids)
            physical_prompt_blocks = ceil_div(prompt_tokens, args.block_size)
            full_hashed_prompt_blocks = prompt_tokens // args.block_size
            partial_tail_tokens = prompt_tokens % args.block_size

            if previous_prompt_ids is None:
                common_prefix_tokens = 0
                reusable_full_prefix_blocks = 0
                exact_new_prefill_tokens = prompt_tokens
                approximate_new_prefill_tokens = prompt_tokens
            else:
                common_prefix_tokens = common_prefix_length(
                    previous_prompt_ids, prompt_ids
                )
                reusable_full_prefix_blocks = (
                    common_prefix_tokens // args.block_size
                )
                exact_new_prefill_tokens = (
                    prompt_tokens - reusable_full_prefix_blocks * args.block_size
                )
                previous_tail_tokens = len(previous_prompt_ids) % args.block_size
                approximate_new_prefill_tokens = (
                    previous_tail_tokens + previous_assistant_tokens + user_tokens
                )

            exact_new_prefill_blocks = ceil_div(
                exact_new_prefill_tokens, args.block_size
            )
            approximate_new_prefill_blocks = ceil_div(
                approximate_new_prefill_tokens, args.block_size
            )
            record = {
                "sample_id": conversation["sample_id"],
                "conversation_sha256": conversation["conversation_sha256"],
                "turn_index": turn_index,
                "turn_number": turn_index + 1,
                "turn_count": turn_count,
                "user_message_tokens": user_tokens,
                "source_assistant_tokens": assistant_tokens,
                "full_chat_prompt_tokens": prompt_tokens,
                "physical_prompt_blocks": physical_prompt_blocks,
                "full_hashed_prompt_blocks": full_hashed_prompt_blocks,
                "partial_no_hash_tail_tokens": partial_tail_tokens,
                "has_partial_no_hash_tail": partial_tail_tokens > 0,
                "common_prefix_tokens_with_previous_turn": common_prefix_tokens,
                "reusable_full_prefix_blocks": reusable_full_prefix_blocks,
                "exact_new_prefill_tokens": exact_new_prefill_tokens,
                "exact_new_prefill_blocks": exact_new_prefill_blocks,
                "approximate_new_prefill_tokens": approximate_new_prefill_tokens,
                "approximate_new_prefill_blocks": approximate_new_prefill_blocks,
            }
            records.append(record)
            prompt_token_counter[prompt_tokens] += 1
            prompt_block_counter[physical_prompt_blocks] += 1
            exact_new_block_counter[exact_new_prefill_blocks] += 1
            approximate_new_block_counter[approximate_new_prefill_blocks] += 1
            user_token_counter[user_tokens] += 1
            assistant_token_counter[assistant_tokens] += 1
            previous_prompt_ids = prompt_ids
            previous_assistant_tokens = assistant_tokens

    turn_records_path = args.output_dir / "turn_level_token_block_records.jsonl"
    with turn_records_path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    total_conversations = len(conversations)
    maximum_turn_count = max(turn_count_counter)
    with (args.output_dir / "turn_count_pmf_and_tail.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["turn_count_j", "count", "pmf_P_J_eq_j", "tail_S_j_P_J_ge_j"])
        for turn_count in range(1, maximum_turn_count + 1):
            count = turn_count_counter.get(turn_count, 0)
            tail_count = sum(
                frequency
                for value, frequency in turn_count_counter.items()
                if value >= turn_count
            )
            writer.writerow(
                [
                    turn_count,
                    count,
                    count / total_conversations,
                    tail_count / total_conversations,
                ]
            )

    write_counter(
        args.output_dir / "full_chat_prompt_tokens_pmf.csv",
        prompt_token_counter,
        len(records),
    )
    write_counter(
        args.output_dir / "physical_prompt_blocks_pmf.csv",
        prompt_block_counter,
        len(records),
    )
    write_counter(
        args.output_dir / "exact_new_prefill_blocks_pmf.csv",
        exact_new_block_counter,
        len(records),
    )
    write_counter(
        args.output_dir / "approximate_new_prefill_blocks_pmf.csv",
        approximate_new_block_counter,
        len(records),
    )

    summary = {
        "workload": str(args.workload),
        "tokenizer": str(args.tokenizer),
        "block_size_tokens": args.block_size,
        "conversation_count": total_conversations,
        "turn_count": describe(
            [record["turn_count"] for record in conversations]
        ),
        "total_turns": len(records),
        "user_message_tokens": describe(list(user_token_counter.elements())),
        "source_assistant_tokens": describe(
            list(assistant_token_counter.elements())
        ),
        "full_chat_prompt_tokens": describe(list(prompt_token_counter.elements())),
        "physical_prompt_blocks": describe(list(prompt_block_counter.elements())),
        "full_hashed_prompt_blocks": describe(
            [record["full_hashed_prompt_blocks"] for record in records]
        ),
        "partial_no_hash_tail_tokens": describe(
            [record["partial_no_hash_tail_tokens"] for record in records]
        ),
        "turns_with_partial_no_hash_tail": sum(
            record["has_partial_no_hash_tail"] for record in records
        ),
        "reusable_full_prefix_blocks": describe(
            [record["reusable_full_prefix_blocks"] for record in records]
        ),
        "exact_new_prefill_tokens": describe(
            [record["exact_new_prefill_tokens"] for record in records]
        ),
        "exact_new_prefill_blocks": describe(
            [record["exact_new_prefill_blocks"] for record in records]
        ),
        "approximate_new_prefill_blocks": describe(
            [record["approximate_new_prefill_blocks"] for record in records]
        ),
        "exact_vs_approximate_block_match_ratio": sum(
            record["exact_new_prefill_blocks"]
            == record["approximate_new_prefill_blocks"]
            for record in records
        )
        / len(records),
    }
    (args.output_dir / "distribution_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
