#!/usr/bin/env python3
import argparse
import json
import time
import urllib.request
from pathlib import Path


def choose_conversation(workload: Path, minimum_turns: int, maximum_characters: int):
    with workload.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            messages = row.get("messages", [])
            user_turns = sum(message.get("role") == "user" for message in messages)
            total_characters = sum(len(message.get("content", "")) for message in messages)
            if user_turns >= minimum_turns and total_characters <= maximum_characters:
                return row
    raise RuntimeError("No suitable multi-turn conversation was found")


def send_turn(base_url: str, model: str, messages: list[dict]):
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 1,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.load(response)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return result, elapsed_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen3-32b")
    parser.add_argument("--minimum-turns", type=int, default=3)
    parser.add_argument("--maximum-characters", type=int, default=12000)
    args = parser.parse_args()

    conversation = choose_conversation(
        args.workload,
        args.minimum_turns,
        args.maximum_characters,
    )
    source_messages = conversation["messages"]
    request_messages = []
    completed_turns = 0

    print(
        json.dumps(
            {
                "sample_id": conversation.get("sample_id"),
                "source_index": conversation.get("source_index"),
                "declared_turn_count": conversation.get("turn_count"),
            },
            ensure_ascii=False,
        )
    )

    for message in source_messages:
        if message["role"] == "assistant":
            request_messages.append(message)
            continue
        if message["role"] != "user":
            request_messages.append(message)
            continue

        request_messages.append(message)
        result, elapsed_ms = send_turn(args.base_url, args.model, request_messages)
        completed_turns += 1
        usage = result.get("usage", {})
        choice = result.get("choices", [{}])[0]
        print(
            json.dumps(
                {
                    "turn": completed_turns,
                    "status": "ok",
                    "e2el_ms": elapsed_ms,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "finish_reason": choice.get("finish_reason"),
                    "generated_text": choice.get("message", {}).get("content"),
                },
                ensure_ascii=False,
            )
        )

    print(json.dumps({"completed_turns": completed_turns, "status": "ok"}))


if __name__ == "__main__":
    main()
