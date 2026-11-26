#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def is_native_context_valid(
    conversation: dict, tokenizer, max_model_len: int, max_output_tokens: int
) -> bool:
    messages = conversation["messages"]
    for turn_index in range(int(conversation["turn_count"])):
        user_index = turn_index * 2
        assistant_index = user_index + 1
        prompt = tokenizer.apply_chat_template(
            messages[: user_index + 1],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = (
            prompt["input_ids"]
            if hasattr(prompt, "keys") and "input_ids" in prompt
            else prompt
        )
        output_tokens = min(
            len(
                tokenizer.encode(
                    messages[assistant_index]["content"], add_special_tokens=False
                )
            ),
            max_output_tokens,
        )
        if len(prompt_ids) + output_tokens > max_model_len:
            return False
    return True


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), trust_remote_code=False)
    original = load_jsonl(args.workload)
    candidates = load_jsonl(args.candidates)
    warmup = [row for row in original if row["phase"] == "warmup"]
    measurement = [row for row in original if row["phase"] == "measurement"]

    valid_warmup = [
        row
        for row in warmup
        if is_native_context_valid(
            row, tokenizer, args.max_model_len, args.max_output_tokens
        )
    ]
    valid_measurement = [
        row
        for row in measurement
        if is_native_context_valid(
            row, tokenizer, args.max_model_len, args.max_output_tokens
        )
    ]
    moved_count = 5000 - len(valid_measurement)
    moved_to_measurement = valid_warmup[-moved_count:]
    retained_warmup = valid_warmup[:-moved_count]
    valid_candidates: list[dict] = []
    for row in candidates:
        if is_native_context_valid(
            row, tokenizer, args.max_model_len, args.max_output_tokens
        ):
            valid_candidates.append(row)
        if len(retained_warmup) + len(valid_candidates) == 1000:
            break

    new_warmup = retained_warmup + valid_candidates
    new_measurement = valid_measurement + moved_to_measurement
    if len(new_warmup) != 1000 or len(new_measurement) != 5000:
        raise SystemExit(
            f"split sizes are {len(new_warmup)} warmup and "
            f"{len(new_measurement)} measurement"
        )

    combined = new_warmup + new_measurement
    if len({row["conversation_sha256"] for row in combined}) != 6000:
        raise SystemExit("duplicate conversations in rebuilt split")
    for sample_id, row in enumerate(combined):
        row["sample_id"] = sample_id
        row["phase"] = "warmup" if sample_id < 1000 else "measurement"
        row["phase_index"] = sample_id if sample_id < 1000 else sample_id - 1000

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "warmup_1000.jsonl", new_warmup)
    write_jsonl(args.output_dir / "measurement_5000.jsonl", new_measurement)
    write_jsonl(
        args.output_dir / "wildchat_english_multiturn_6000_seed42_native40960.jsonl",
        combined,
    )
    manifest = {
        "source_workload": str(args.workload),
        "max_model_len": args.max_model_len,
        "max_output_tokens": args.max_output_tokens,
        "original_invalid_warmup": len(warmup) - len(valid_warmup),
        "original_invalid_measurement": len(measurement) - len(valid_measurement),
        "valid_original_warmup_moved_to_measurement": moved_count,
        "replacement_candidates_added_to_warmup": len(valid_candidates),
        "warmup_conversations": len(new_warmup),
        "measurement_conversations": len(new_measurement),
        "selection_rule": (
            "remove conversations with any prompt-plus-capped-target above the "
            "native context limit; move the last valid original warmup rows to "
            "measurement; fill warmup deterministically from unseen candidates"
        ),
        "moved_conversation_sha256": [
            row["conversation_sha256"] for row in moved_to_measurement
        ],
        "replacement_conversation_sha256": [
            row["conversation_sha256"] for row in valid_candidates
        ],
    }
    (args.output_dir / "native40960_rebuild_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
