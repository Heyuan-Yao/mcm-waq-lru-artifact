#!/usr/bin/env python3
"""Replay fixed multi-turn traces with causal, completion-gated turn arrivals."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--session-trace", type=Path, required=True)
    parser.add_argument("--turn-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--endpoint", default="/v1/chat/completions")
    parser.add_argument("--model", default="qwen3-8b")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--reply-length-mode",
        choices=("fixed", "source"),
        default="fixed",
        help=(
            "Use one fixed --max-tokens value, or derive each turn's target "
            "length from the corresponding source assistant message."
        ),
    )
    parser.add_argument(
        "--history-mode",
        choices=("generated", "source"),
        default="generated",
        help=(
            "Append generated assistant text or the fixed source assistant "
            "message to the next turn's history."
        ),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Tokenizer required by --reply-length-mode source.",
    )
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--generation-seed", type=int, default=20260721)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--max-connections", type=int, default=None)
    parser.add_argument("--max-concurrency", type=int, default=None)
    parser.add_argument("--limit-sessions", type=int, default=None)
    parser.add_argument("--limit-warmup-sessions", type=int, default=None)
    parser.add_argument("--limit-measurement-sessions", type=int, default=None)
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument(
        "--continuous-arrival-window",
        action="store_true",
        help=(
            "Replay warmup and measurement sessions on one continuous arrival "
            "timeline. Open the measurement window when the first measurement "
            "session arrives and close it when the final selected measurement "
            "session arrives, without draining warmup sessions first."
        ),
    )
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument(
        "--waq-cache-salt-from-session-id",
        action="store_true",
        help=(
            "Send cache_salt=waq|<workflow_id>|<session_id>. Session IDs must "
            "start with 'waq-<workflow_id>-'. This keeps hashes conversation-local "
            "and supplies the WAQ-LRU workflow tag."
        ),
    )
    parser.add_argument("--think-time-scale", type=float, default=1.0)
    parser.add_argument(
        "--inter-turn-arrival-mode",
        choices=(
            "fixed-after-completion",
            "target-exponential",
            "target-uniform",
            "workflow-exponential",
        ),
        default="fixed-after-completion",
        help=(
            "Preserve the legacy post-completion turn-plan delay, or sample "
            "a target prompt-to-prompt interval W and wait max(0, W-E2E)."
        ),
    )
    parser.add_argument(
        "--target-interarrival-mean-s",
        type=float,
        default=None,
        help="Mean of W in target-exponential mode.",
    )
    parser.add_argument(
        "--target-interarrival-uniform-low-s",
        type=float,
        default=None,
        help="Lower bound of W in target-uniform mode.",
    )
    parser.add_argument(
        "--target-interarrival-uniform-high-s",
        type=float,
        default=None,
        help="Upper bound of W in target-uniform mode.",
    )
    parser.add_argument("--interarrival-seed", type=int, default=20260812)
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def stats(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": statistics.fmean(values) if values else None,
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
    }


def parse_sse_payload(line: str) -> dict[str, Any] | None:
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line.removeprefix("data:").strip()
    if not payload or payload == "[DONE]":
        return None
    return json.loads(payload)


def parse_float_header(headers: httpx.Headers, name: str) -> float | None:
    value = headers.get(name)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


async def send_turn(
    client: httpx.AsyncClient,
    url: str,
    messages: list[dict[str, Any]],
    args: argparse.Namespace,
    session_id: str,
    experiment_request_id: str,
    is_final_turn: bool,
    target_output_tokens: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": messages,
        "temperature": args.temperature,
        "max_tokens": target_output_tokens,
        "seed": args.generation_seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if args.ignore_eos:
        payload["ignore_eos"] = True
    if args.waq_cache_salt_from_session_id:
        parts = session_id.split("-", 3)
        if len(parts) < 4 or parts[0] != "waq" or not parts[1]:
            raise ValueError(
                "WAQ session_id must start with 'waq-<workflow_id>-'"
            )
        payload["cache_salt"] = f"waq|{parts[1]}|{session_id}"

    start = time.perf_counter()
    start_unix_ns = time.time_ns()
    first_byte: float | None = None
    first_token: float | None = None
    output_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    usage: dict[str, Any] = {}
    status_code: int | None = None
    finish_reason: str | None = None
    error: str | None = None
    prefill_latency_ms: float | None = None
    prefiller_key: str | None = None
    decoder_key: str | None = None
    session_affinity_hit: bool | None = None
    request_headers = {
        "X-Session-Id": session_id,
        "X-Experiment-Request-Id": experiment_request_id,
        "X-Session-End": "true" if is_final_turn else "false",
        "X-Client-Request-Start-Unix-Ns": str(start_unix_ns),
    }

    try:
        async with client.stream(
            "POST", url, json=payload, headers=request_headers
        ) as response:
            status_code = response.status_code
            prefill_latency_ms = parse_float_header(response.headers, "x-prefill-latency-ms")
            prefiller_key = response.headers.get("x-prefiller-key")
            decoder_key = response.headers.get("x-decoder-key")
            affinity_header = response.headers.get("x-session-affinity-hit")
            if affinity_header is not None:
                session_affinity_hit = affinity_header.lower() == "true"
            response.raise_for_status()
            async for line in response.aiter_lines():
                now = time.perf_counter()
                if first_byte is None:
                    first_byte = now
                event = parse_sse_payload(line)
                if not event:
                    continue
                if event.get("usage"):
                    usage = event["usage"]
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                content = delta.get("content")
                reasoning = delta.get("reasoning_content")
                if content:
                    if first_token is None:
                        first_token = now
                    output_chunks.append(content)
                if reasoning:
                    if first_token is None:
                        first_token = now
                    reasoning_chunks.append(reasoning)
    except Exception as exc:
        error = repr(exc)

    end = time.perf_counter()
    output_text = "".join(output_chunks)
    reasoning_text = "".join(reasoning_chunks)
    post_prefill_to_first_token_ms = (
        (first_token - start) * 1000 - prefill_latency_ms
        if first_token is not None and prefill_latency_ms is not None
        else None
    )
    return {
        "status": "ok" if error is None else "error",
        "error": error,
        "http_status": status_code,
        "request_start_perf": start,
        "request_end_perf": end,
        "time_to_first_byte_ms": (first_byte - start) * 1000 if first_byte else None,
        "first_token_latency_ms": (first_token - start) * 1000 if first_token else None,
        "prefill_latency_ms": prefill_latency_ms,
        "post_prefill_to_first_token_ms": post_prefill_to_first_token_ms,
        "prefiller_key": prefiller_key,
        "decoder_key": decoder_key,
        "session_affinity_hit": session_affinity_hit,
        "e2el_ms": (end - start) * 1000,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "finish_reason": finish_reason,
        "hit_max_tokens": finish_reason == "length",
        "target_output_tokens": target_output_tokens,
        "output_text": output_text,
        "reasoning_text": reasoning_text,
        "output_sha256": hashlib.sha256(output_text.encode("utf-8")).hexdigest(),
    }


async def run_benchmark(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.think_time_scale < 0:
        raise ValueError("--think-time-scale must be non-negative")
    if args.limit_sessions is not None and (
        args.limit_warmup_sessions is not None
        or args.limit_measurement_sessions is not None
    ):
        raise ValueError(
            "--limit-sessions cannot be combined with phase-specific limits"
        )
    if args.reply_length_mode == "source" and args.tokenizer is None:
        raise ValueError("--tokenizer is required by --reply-length-mode source")
    if args.inter_turn_arrival_mode == "target-exponential":
        if (
            args.target_interarrival_mean_s is None
            or args.target_interarrival_mean_s <= 0
        ):
            raise ValueError(
                "--target-interarrival-mean-s must be positive in "
                "target-exponential mode"
            )
    if args.inter_turn_arrival_mode == "target-uniform":
        low = args.target_interarrival_uniform_low_s
        high = args.target_interarrival_uniform_high_s
        if low is None or high is None or low <= 0 or high <= low:
            raise ValueError(
                "target-uniform mode requires 0 < "
                "--target-interarrival-uniform-low-s < "
                "--target-interarrival-uniform-high-s"
            )
    workload = {row["sample_id"]: row for row in load_jsonl(args.workload)}
    source_reply_lengths: dict[tuple[int, int], int] = {}
    if args.reply_length_mode == "source":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(args.tokenizer), trust_remote_code=False
        )
        for sample_id, conversation in workload.items():
            for message_index in range(1, len(conversation["messages"]), 2):
                source_text = conversation["messages"][message_index]["content"]
                source_tokens = tokenizer.encode(source_text, add_special_tokens=False)
                source_reply_lengths[(sample_id, message_index)] = len(source_tokens)
    session_rows = load_jsonl(args.session_trace)
    turn_rows = load_jsonl(args.turn_plan)
    turns_by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in turn_rows:
        turns_by_session[row["session_id"]].append(row)
    for rows in turns_by_session.values():
        rows.sort(key=lambda row: row["turn_index"])

    if args.skip_warmup:
        session_rows = [row for row in session_rows if row["phase"] == "measurement"]
    if args.skip_warmup:
        measurement_limit = (
            args.limit_measurement_sessions
            if args.limit_measurement_sessions is not None
            else args.limit_sessions
        )
        if measurement_limit is not None:
            session_rows = session_rows[:measurement_limit]
    else:
        warmup = [row for row in session_rows if row["phase"] == "warmup"]
        measurement = [row for row in session_rows if row["phase"] == "measurement"]
        warmup_limit = (
            args.limit_warmup_sessions
            if args.limit_warmup_sessions is not None
            else args.limit_sessions
        )
        measurement_limit = (
            args.limit_measurement_sessions
            if args.limit_measurement_sessions is not None
            else args.limit_sessions
        )
        if warmup_limit is not None:
            warmup = warmup[:warmup_limit]
        if measurement_limit is not None:
            measurement = measurement[:measurement_limit]
        session_rows = warmup + measurement

    if args.continuous_arrival_window:
        session_rows.sort(key=lambda row: row["session_order"])
        run_arrival_s = 0.0
        for index, row in enumerate(session_rows):
            if index:
                if row.get("unit_rate_interarrival_s") is not None:
                    run_arrival_s += (
                        row["unit_rate_interarrival_s"] / row["session_rate"]
                    )
                else:
                    run_arrival_s += row["interarrival_s"]
            row["run_arrival_s"] = run_arrival_s

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("", encoding="utf-8")
    url = args.base_url.rstrip("/") + args.endpoint
    timeout = httpx.Timeout(args.timeout) if args.timeout else None
    limits = httpx.Limits(
        max_connections=args.max_connections,
        max_keepalive_connections=args.max_connections,
    )
    semaphore = asyncio.Semaphore(args.max_concurrency) if args.max_concurrency else None
    write_lock = asyncio.Lock()
    progress_lock = asyncio.Lock()
    results: list[dict[str, Any]] = []
    completed_sessions = 0
    session_first_arrival_unix: dict[int, float] = {}
    cutoff_event = asyncio.Event()
    final_session_order = max(row["session_order"] for row in session_rows)

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:

        async def run_session(
            session: dict[str, Any], phase_start: float, phase_session_count: int
        ) -> None:
            nonlocal completed_sessions
            scheduled_arrival_s = (
                session["run_arrival_s"]
                if args.continuous_arrival_window
                else session["phase_arrival_s"]
            )
            target = phase_start + scheduled_arrival_s
            await asyncio.sleep(max(0.0, target - time.perf_counter()))

            conversation = workload[session["sample_id"]]
            source_messages = conversation["messages"]
            history: list[dict[str, Any]] = []
            session_failed = False
            previous_arrival_perf: float | None = None
            queued_post_completion_wait_s = 0.0
            session_seed_material = (
                f"{args.interarrival_seed}:{session['session_id']}".encode("utf-8")
            )
            session_seed = int.from_bytes(
                hashlib.sha256(session_seed_material).digest()[:8], "big"
            )
            interarrival_rng = random.Random(session_seed)

            for turn_plan in turns_by_session[session["session_id"]]:
                if turn_plan["turn_index"] > 0:
                    if args.inter_turn_arrival_mode in (
                        "target-exponential",
                        "target-uniform",
                        "workflow-exponential",
                    ):
                        wait_s = queued_post_completion_wait_s
                    else:
                        wait_s = (
                            turn_plan["think_time_after_previous_s"]
                            * args.think_time_scale
                        )
                    if args.continuous_arrival_window:
                        sleep_task = asyncio.create_task(asyncio.sleep(wait_s))
                        cutoff_task = asyncio.create_task(cutoff_event.wait())
                        done, waiting = await asyncio.wait(
                            (sleep_task, cutoff_task),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in waiting:
                            task.cancel()
                        if cutoff_task in done and cutoff_event.is_set():
                            break
                    else:
                        await asyncio.sleep(wait_s)

                user_message = source_messages[turn_plan["user_message_index"]]
                if user_message["role"] != "user":
                    raise ValueError(
                        f"Unexpected role for sample={session['sample_id']} "
                        f"turn={turn_plan['turn_index']}"
                    )
                history.append({"role": "user", "content": user_message["content"]})
                assistant_message_index = turn_plan["user_message_index"] + 1
                source_assistant_message = source_messages[assistant_message_index]
                if source_assistant_message["role"] != "assistant":
                    raise ValueError(
                        f"Unexpected assistant role for sample={session['sample_id']} "
                        f"turn={turn_plan['turn_index']}"
                    )
                source_reply_tokens = source_reply_lengths.get(
                    (session["sample_id"], assistant_message_index)
                )
                target_output_tokens = (
                    min(args.max_tokens, max(1, source_reply_tokens))
                    if source_reply_tokens is not None
                    else args.max_tokens
                )
                arrival_perf = time.perf_counter()
                arrival_unix = time.time()
                if turn_plan["turn_index"] == 0:
                    session_first_arrival_unix[session["session_order"]] = arrival_unix
                    if (
                        args.continuous_arrival_window
                        and session["session_order"] == final_session_order
                    ):
                        cutoff_event.set()
                is_final_turn = (
                    turn_plan["turn_index"] == session["turn_count"] - 1
                )
                actual_interarrival_s = (
                    arrival_perf - previous_arrival_perf
                    if previous_arrival_perf is not None
                    else None
                )
                previous_arrival_perf = arrival_perf
                sampled_next_interarrival_s = None
                if (
                    not is_final_turn
                    and args.inter_turn_arrival_mode in (
                        "target-exponential",
                        "target-uniform",
                        "workflow-exponential",
                    )
                ):
                    if args.inter_turn_arrival_mode == "workflow-exponential":
                        workflow_mean_s = session.get("mit_seconds")
                        if workflow_mean_s is None or workflow_mean_s <= 0:
                            raise ValueError(
                                "workflow-exponential requires positive "
                                "mit_seconds in every session-trace row"
                            )
                        sampled_next_interarrival_s = interarrival_rng.expovariate(
                            1.0 / workflow_mean_s
                        )
                    elif args.inter_turn_arrival_mode == "target-exponential":
                        assert args.target_interarrival_mean_s is not None
                        sampled_next_interarrival_s = interarrival_rng.expovariate(
                            1.0 / args.target_interarrival_mean_s
                        )
                    else:
                        assert args.target_interarrival_uniform_low_s is not None
                        assert args.target_interarrival_uniform_high_s is not None
                        sampled_next_interarrival_s = interarrival_rng.uniform(
                            args.target_interarrival_uniform_low_s,
                            args.target_interarrival_uniform_high_s,
                        )

                experiment_request_id = (
                    f"exp2-s{session['session_order']:05d}"
                    f"-t{turn_plan['turn_index']:03d}"
                )
                if semaphore:
                    semaphore_wait_start = time.perf_counter()
                    async with semaphore:
                        client_queue_ms = (time.perf_counter() - semaphore_wait_start) * 1000
                        response = await send_turn(
                            client,
                            url,
                            history,
                            args,
                            session["session_id"],
                            experiment_request_id,
                            is_final_turn,
                            target_output_tokens,
                        )
                else:
                    client_queue_ms = 0.0
                    response = await send_turn(
                        client,
                        url,
                        history,
                        args,
                        session["session_id"],
                        experiment_request_id,
                        is_final_turn,
                        target_output_tokens,
                    )

                turn_completion_elapsed_s = time.perf_counter() - arrival_perf
                interarrival_clipped = None
                planned_post_completion_wait_s = None
                planned_next_interarrival_s = None
                if sampled_next_interarrival_s is not None:
                    interarrival_clipped = (
                        sampled_next_interarrival_s <= turn_completion_elapsed_s
                    )
                    planned_post_completion_wait_s = max(
                        0.0,
                        sampled_next_interarrival_s - turn_completion_elapsed_s,
                    )
                    planned_next_interarrival_s = (
                        turn_completion_elapsed_s + planned_post_completion_wait_s
                    )
                    queued_post_completion_wait_s = planned_post_completion_wait_s

                result = {
                    "experiment_request_id": experiment_request_id,
                    "session_id": session["session_id"],
                    "sample_id": session["sample_id"],
                    "session_order": session["session_order"],
                    "phase": session["phase"],
                    "is_warmup": session["phase"] == "warmup",
                    "turn_index": turn_plan["turn_index"],
                    "turn_count": session["turn_count"],
                    "session_rate": session["session_rate"],
                    "workflow_id": session.get("workflow_id"),
                    "workflow_mit_seconds": session.get("mit_seconds"),
                    "scheduled_session_arrival_s": session["phase_arrival_s"],
                    "scheduled_run_arrival_s": scheduled_arrival_s,
                    "request_arrival_unix": arrival_unix,
                    "inter_turn_arrival_mode": args.inter_turn_arrival_mode,
                    "target_interarrival_mean_s": args.target_interarrival_mean_s,
                    "target_interarrival_uniform_low_s": (
                        args.target_interarrival_uniform_low_s
                    ),
                    "target_interarrival_uniform_high_s": (
                        args.target_interarrival_uniform_high_s
                    ),
                    "interarrival_seed": args.interarrival_seed,
                    "sampled_next_interarrival_s": sampled_next_interarrival_s,
                    "actual_interarrival_since_previous_s": actual_interarrival_s,
                    "turn_completion_elapsed_s": turn_completion_elapsed_s,
                    "planned_post_completion_wait_s": planned_post_completion_wait_s,
                    "planned_next_interarrival_s": planned_next_interarrival_s,
                    "interarrival_clipped": interarrival_clipped,
                    "think_time_s": (
                        planned_post_completion_wait_s
                        if args.inter_turn_arrival_mode in (
                            "target-exponential",
                            "target-uniform",
                            "workflow-exponential",
                        )
                        else turn_plan["think_time_after_previous_s"]
                        * args.think_time_scale
                    ),
                    "actual_turn_arrival_s": arrival_perf - phase_start,
                    "client_queue_ms": client_queue_ms,
                    "history_message_count": len(history),
                    "history_mode": args.history_mode,
                    "reply_length_mode": args.reply_length_mode,
                    "source_reply_tokens": source_reply_tokens,
                    **response,
                }
                result.pop("request_start_perf")
                result.pop("request_end_perf")
                results.append(result)
                async with write_lock:
                    with args.output.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(result, ensure_ascii=False) + "\n")

                if response["status"] != "ok":
                    session_failed = True
                    break
                if args.history_mode == "source":
                    assistant_message = {
                        "role": "assistant",
                        "content": source_assistant_message["content"],
                    }
                else:
                    assistant_message = {
                        "role": "assistant",
                        "content": response["output_text"],
                    }
                    if response["reasoning_text"]:
                        assistant_message["reasoning_content"] = response[
                            "reasoning_text"
                        ]
                history.append(assistant_message)

            completed_sessions += 1
            if args.progress_every:
                async with progress_lock:
                    if (
                        completed_sessions == 1
                        or completed_sessions % args.progress_every == 0
                        or completed_sessions == phase_session_count
                    ):
                        print(
                            f"completed_sessions={completed_sessions}/{phase_session_count} "
                            f"phase={session['phase']} failed={int(session_failed)}",
                            flush=True,
                        )

        async def run_phase(phase: str, rows: list[dict[str, Any]]) -> dict[str, float]:
            nonlocal completed_sessions
            completed_sessions = 0
            phase_start = time.perf_counter()
            await asyncio.gather(
                *(run_session(row, phase_start, len(rows)) for row in rows)
            )
            return {
                "phase_start_unix": time.time() - (time.perf_counter() - phase_start),
                "phase_duration_s": time.perf_counter() - phase_start,
            }

        phase_metadata: dict[str, dict[str, float]] = {}
        if args.continuous_arrival_window:
            print(
                f"Starting continuous phase with {len(session_rows)} sessions",
                flush=True,
            )
            continuous = await run_phase("continuous", session_rows)
            measurement_orders = [
                row["session_order"]
                for row in session_rows
                if row["phase"] == "measurement"
            ]
            first_measurement_order = min(measurement_orders)
            last_measurement_order = max(measurement_orders)
            start_unix = session_first_arrival_unix[first_measurement_order]
            end_unix = session_first_arrival_unix[last_measurement_order]
            phase_metadata["continuous"] = continuous
            phase_metadata["measurement"] = {
                "phase_start_unix": start_unix,
                "phase_duration_s": end_unix - start_unix,
                "window_start_unix": start_unix,
                "window_end_unix": end_unix,
                "window_start_session_order": first_measurement_order,
                "window_end_session_order": last_measurement_order,
                "window_semantics": (
                    "first measurement conversation arrival through final "
                    "measurement conversation arrival; no warmup drain"
                ),
            }
        else:
            for phase in ("warmup", "measurement"):
                phase_rows = [row for row in session_rows if row["phase"] == phase]
                if not phase_rows:
                    continue
                print(
                    f"Starting {phase} phase with {len(phase_rows)} sessions",
                    flush=True,
                )
                phase_metadata[phase] = await run_phase(phase, phase_rows)

    metadata_path = args.output.with_suffix(args.output.suffix + ".run_metadata.json")
    metadata_path.write_text(
        json.dumps(phase_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return results


def write_summary(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    measured = [row for row in results if not row["is_warmup"]]
    successful = [row for row in measured if row["status"] == "ok"]
    session_ids = {row["session_id"] for row in measured}
    successful_session_ids = {
        session_id
        for session_id in session_ids
        if all(
            row["status"] == "ok"
            for row in measured
            if row["session_id"] == session_id
        )
    }
    turn_arrivals = [row["actual_turn_arrival_s"] for row in measured]
    arrival_span = (
        max(turn_arrivals) - min(turn_arrivals) if len(turn_arrivals) > 1 else 0.0
    )
    summary = {
        "workload": str(args.workload),
        "session_trace": str(args.session_trace),
        "turn_plan": str(args.turn_plan),
        "output": str(args.output),
        "model": args.model,
        "max_tokens": args.max_tokens,
        "reply_length_mode": args.reply_length_mode,
        "history_mode": args.history_mode,
        "ignore_eos": args.ignore_eos,
        "tokenizer": str(args.tokenizer) if args.tokenizer else None,
        "temperature": args.temperature,
        "generation_seed": args.generation_seed,
        "disable_thinking": args.disable_thinking,
        "waq_cache_salt_from_session_id": args.waq_cache_salt_from_session_id,
        "think_time_scale": args.think_time_scale,
        "inter_turn_arrival_mode": args.inter_turn_arrival_mode,
        "target_interarrival_mean_s": args.target_interarrival_mean_s,
        "target_interarrival_uniform_low_s": args.target_interarrival_uniform_low_s,
        "target_interarrival_uniform_high_s": args.target_interarrival_uniform_high_s,
        "interarrival_seed": args.interarrival_seed,
        "limit_warmup_sessions": args.limit_warmup_sessions,
        "limit_measurement_sessions": args.limit_measurement_sessions,
        "continuous_arrival_window": args.continuous_arrival_window,
        "measured_sessions": len(session_ids),
        "successful_sessions": len(successful_session_ids),
        "measured_turns": len(measured),
        "successful_turns": len(successful),
        "failed_turns": len(measured) - len(successful),
        "session_affinity_hits": sum(
            row.get("session_affinity_hit") is True for row in successful
        ),
        "session_affinity_misses": sum(
            row.get("session_affinity_hit") is False for row in successful
        ),
        "actual_turn_arrival_span_s": arrival_span,
        "actual_turn_arrival_rate": (
            (len(turn_arrivals) - 1) / arrival_span if arrival_span > 0 else None
        ),
        "sampled_target_interarrival_s": stats(
            [
                row["sampled_next_interarrival_s"]
                for row in successful
                if row.get("sampled_next_interarrival_s") is not None
            ]
        ),
        "actual_interarrival_s": stats(
            [
                row["actual_interarrival_since_previous_s"]
                for row in successful
                if row.get("actual_interarrival_since_previous_s") is not None
            ]
        ),
        "post_completion_wait_s": stats(
            [
                row["planned_post_completion_wait_s"]
                for row in successful
                if row.get("planned_post_completion_wait_s") is not None
            ]
        ),
        "interarrival_clipping": {
            "count": sum(
                row.get("interarrival_clipped") is True for row in successful
            ),
            "eligible_intervals": sum(
                row.get("interarrival_clipped") is not None for row in successful
            ),
            "ratio": (
                sum(row.get("interarrival_clipped") is True for row in successful)
                / sum(
                    row.get("interarrival_clipped") is not None
                    for row in successful
                )
                if any(
                    row.get("interarrival_clipped") is not None
                    for row in successful
                )
                else None
            ),
        },
        "ttft_ms": stats(
            [row["first_token_latency_ms"] for row in successful if row["first_token_latency_ms"] is not None]
        ),
        "prefill_time_ms": stats(
            [row["prefill_latency_ms"] for row in successful if row["prefill_latency_ms"] is not None]
        ),
        "post_prefill_to_first_token_ms": stats(
            [
                row["post_prefill_to_first_token_ms"]
                for row in successful
                if row["post_prefill_to_first_token_ms"] is not None
            ]
        ),
        "e2el_ms": stats([row["e2el_ms"] for row in successful]),
        "prompt_tokens": stats(
            [row["prompt_tokens"] for row in successful if row["prompt_tokens"] is not None]
        ),
        "completion_tokens": stats(
            [row["completion_tokens"] for row in successful if row["completion_tokens"] is not None]
        ),
        "source_reply_tokens": stats(
            [
                row["source_reply_tokens"]
                for row in successful
                if row["source_reply_tokens"] is not None
            ]
        ),
        "target_output_tokens": stats(
            [row["target_output_tokens"] for row in successful]
        ),
        "target_length_completion_ratio": (
            sum(
                row["completion_tokens"] == row["target_output_tokens"]
                for row in successful
                if row["completion_tokens"] is not None
            )
            / sum(row["completion_tokens"] is not None for row in successful)
            if any(row["completion_tokens"] is not None for row in successful)
            else None
        ),
    }
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote results: {args.output}")
    print(f"Wrote summary: {summary_path}")


def main() -> None:
    args = parse_args()
    results = asyncio.run(run_benchmark(args))
    write_summary(args, results)


if __name__ == "__main__":
    main()
