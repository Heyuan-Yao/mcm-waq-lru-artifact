#!/usr/bin/env python3
"""Shared analysis for the three two-workflow WAQ-LRU experiments.

The analysis intentionally consumes numeric metadata only.  In particular, it
never needs the original conversation text.  The practical-MCM quantities are
recomputed from per-turn physical and reusable block counts and audited against
the archived experiment statistics before any prediction is produced.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


POLICY_LABELS = {"pooled": "LRU", "waq": "WAQ-LRU"}
COLORS = {"pooled": "#4C78A8", "waq": "#E45756", "theory": "#333333"}


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})


def parse_scaled_value(expression: str, variable: str) -> float:
    """Parse expressions such as ``0.4*r`` or ``210/r``."""
    compact = expression.replace(" ", "")
    if variable == "lambda":
        match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\*?r", compact)
    elif variable == "mit":
        match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)/r", compact)
    else:
        raise ValueError(f"unknown scaled variable: {variable}")
    if match is None:
        raise ValueError(f"cannot parse {variable} expression: {expression!r}")
    return float(match.group(1))


def displacement(time_seconds: float, item: dict[str, float]) -> float:
    return item["rate"] * (
        item["beta"] * time_seconds
        + item["aH"]
        * item["mit"]
        * (-math.expm1(-time_seconds / item["mit"]))
    )


def solve_time(capacity: float, items: list[dict[str, float]]) -> float:
    if capacity <= 0:
        return 0.0
    low, high = 0.0, 1.0
    while sum(displacement(high, item) for item in items) < capacity:
        high *= 2.0
        if not math.isfinite(high):
            raise RuntimeError("failed to bracket the displacement equation")
    for _ in range(100):
        middle = (low + high) / 2.0
        if sum(displacement(middle, item) for item in items) < capacity:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def hit_ratio(times: list[float], items: list[dict[str, float]]) -> float:
    denominator = sum(item["rate"] * item["aR"] for item in items)
    numerator = sum(
        item["rate"]
        * item["aH"]
        * (-math.expm1(-time_seconds / item["mit"]))
        for time_seconds, item in zip(times, items)
    )
    return numerator / denominator


def integer_optimum(
    capacity: int, items: list[dict[str, float]]
) -> tuple[int, list[float], float]:
    """Exhaustively optimize the two-workflow integer hard quota."""
    if len(items) != 2:
        raise ValueError("this experiment analyzer expects exactly two workflows")
    best_quota = -1
    best_times: list[float] = []
    best_ratio = -1.0
    for quota_1 in range(capacity + 1):
        times = [
            solve_time(quota_1, [items[0]]),
            solve_time(capacity - quota_1, [items[1]]),
        ]
        ratio = hit_ratio(times, items)
        if ratio > best_ratio:
            best_quota = quota_1
            best_times = times
            best_ratio = ratio
    return best_quota, best_times, best_ratio


def workflow_label(workflow: dict[str, Any]) -> str:
    source = str(workflow["source"]).replace("sharegpt", "ShareGPT").replace(
        "wildchat", "WildChat"
    )
    category = str(workflow["category"]).replace("_", " ").title()
    return f"{source} {category}"


def summarize_workflow(
    rows: list[dict[str, Any]], workflow: dict[str, Any], mit_product: float
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    expected_id = int(str(workflow["workflow_id"]).removeprefix("w"))
    selected = [row for row in rows if int(row["mixture_type_index"]) == expected_id]
    if not selected:
        raise ValueError(f"no numeric rows found for workflow w{expected_id}")

    a_r_values: list[int] = []
    a_h_values: list[int] = []
    beta_values: list[int] = []
    b_final_values: list[int] = []
    turn_counts: list[int] = []
    new_blocks_by_turn: dict[int, list[int]] = {}

    for row in selected:
        physical = [int(value) for value in row["physical_prompt_blocks_by_turn"]]
        reusable = [
            int(value) for value in row["actual_reusable_full_blocks_by_turn"]
        ]
        exact_new = [int(value) for value in row["exact_new_blocks_by_turn"]]
        if not (len(physical) == len(reusable) == len(exact_new) == row["turn_count"]):
            raise ValueError("inconsistent per-turn array lengths in numeric metadata")
        recomputed_new = [requested - hit for requested, hit in zip(physical, reusable)]
        if exact_new != recomputed_new:
            raise ValueError(
                "exact_new_blocks_by_turn does not equal physical minus reusable blocks"
            )
        a_r_values.append(sum(physical))
        a_h_values.append(sum(reusable))
        beta_values.append(sum(exact_new))
        b_final_values.append(physical[-1])
        turn_counts.append(int(row["turn_count"]))
        for turn_number, value in enumerate(exact_new, start=1):
            new_blocks_by_turn.setdefault(turn_number, []).append(value)

    count = len(selected)
    a_r = statistics.fmean(a_r_values)
    a_h = statistics.fmean(a_h_values)
    beta = statistics.fmean(beta_values)
    b_final = statistics.fmean(b_final_values)
    if not math.isclose(beta, a_r - a_h, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError("beta must equal aR-aH under the practical-MCM count")

    archived = {
        "aR": float(workflow["aR"]),
        "aH": float(workflow["aH"]),
        "beta": float(workflow["beta"]),
        "b_final": float(workflow["b_final"]),
    }
    recomputed = {"aR": a_r, "aH": a_h, "beta": beta, "b_final": b_final}
    for name in archived:
        if not math.isclose(archived[name], recomputed[name], rel_tol=0.0, abs_tol=1e-9):
            raise AssertionError(
                f"workflow {workflow['workflow_id']} {name} mismatch: "
                f"archive={archived[name]}, recomputed={recomputed[name]}"
            )

    counts = Counter(turn_counts)
    maximum_turn = max(turn_counts)
    turn_rows: list[dict[str, Any]] = []
    for turn_number in range(1, maximum_turn + 1):
        samples = new_blocks_by_turn.get(turn_number, [])
        turn_rows.append(
            {
                "turn_number": turn_number,
                "conversation_count_exactly_this_many_turns": counts.get(turn_number, 0),
                "turn_count_pmf": counts.get(turn_number, 0) / count,
                "conversation_count_reaching_turn": len(samples),
                "turn_count_tail_probability": len(samples) / count,
                "mean_exact_new_blocks_at_turn": (
                    statistics.fmean(samples) if samples else None
                ),
            }
        )

    summary = {
        "workflow_id": workflow["workflow_id"],
        "label": workflow_label(workflow),
        "source": workflow["source"],
        "category": workflow["category"],
        "measurement_conversations": count,
        "single_turn_fraction": counts.get(1, 0) / count,
        "mean_turns": statistics.fmean(turn_counts),
        "max_turns": maximum_turn,
        "lambda_fraction": parse_scaled_value(workflow["lambda"], "lambda"),
        "mit_product_seconds": mit_product,
        "aR": a_r,
        "aH_hash": a_h,
        "beta_aR_minus_aH": beta,
        "b_final": b_final,
        "aH_over_aR": a_h / a_r,
    }
    return summary, turn_rows


def make_items(
    total_arrival_rate: float,
    workflow_summaries: list[dict[str, Any]],
) -> list[dict[str, float]]:
    if total_arrival_rate <= 0:
        raise ValueError("arrival rate must be positive")
    return [
        {
            "rate": float(workflow["lambda_fraction"]) * total_arrival_rate,
            "mit": float(workflow["mit_product_seconds"]) / total_arrival_rate,
            "aR": float(workflow["aR"]),
            "aH": float(workflow["aH_hash"]),
            "beta": float(workflow["beta_aR_minus_aH"]),
        }
        for workflow in workflow_summaries
    ]


def configure_matplotlib(output_root: Path) -> Any:
    cache_root = Path(tempfile.gettempdir()) / "waq_lru_matplotlib"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 220,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "legend.frameon": False,
        }
    )
    return plt


def plot_workflow_distribution(
    plt: Any,
    output: Path,
    summary: dict[str, Any],
    turn_rows: list[dict[str, Any]],
) -> None:
    turns = [row["turn_number"] for row in turn_rows]
    pmf = [100.0 * row["turn_count_pmf"] for row in turn_rows]
    mean_new = [row["mean_exact_new_blocks_at_turn"] for row in turn_rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.65))
    axes[0].bar(turns, pmf, width=0.78, color="#72B7B2")
    axes[0].set_xlabel("Number of turns in a conversation")
    axes[0].set_ylabel("Conversations (%)")
    axes[0].set_title("Turn-count distribution")
    axes[0].set_xlim(0.3, max(turns) + 0.7)

    axes[1].plot(turns, mean_new, color="#F58518", marker="o", markersize=3.2)
    axes[1].set_xlabel("Turn number")
    axes[1].set_ylabel("Mean newly computed blocks")
    axes[1].set_title("New blocks by turn")
    axes[1].set_xlim(0.3, max(turns) + 0.7)
    fig.suptitle(
        f"{summary['label']} (n={summary['measurement_conversations']:,})",
        y=1.02,
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def plot_hit_ratios(plt: Any, output: Path, rows: list[dict[str, Any]]) -> None:
    arrival_rates = [row["arrival_rate"] for row in rows]
    fig, axis = plt.subplots(figsize=(7.4, 4.4))
    axis.plot(
        arrival_rates,
        [100.0 * row["measured_lru_hit_ratio"] for row in rows],
        color=COLORS["pooled"],
        marker="o",
        label="Measured LRU",
    )
    axis.plot(
        arrival_rates,
        [100.0 * row["measured_waq_hit_ratio"] for row in rows],
        color=COLORS["waq"],
        marker="s",
        label="Measured WAQ-LRU",
    )
    axis.plot(
        arrival_rates,
        [100.0 * row["estimated_lru_hit_ratio"] for row in rows],
        color=COLORS["pooled"],
        linestyle="--",
        linewidth=1.5,
        label="Estimated LRU",
    )
    axis.plot(
        arrival_rates,
        [100.0 * row["estimated_optimal_waq_hit_ratio"] for row in rows],
        color=COLORS["waq"],
        linestyle="--",
        linewidth=1.5,
        label="Estimated optimal WAQ-LRU",
    )
    axis.set_xlabel("Total conversation arrival rate")
    axis.set_ylabel("HBM hit ratio (%)")
    axis.set_title("Hit ratio versus arrival rate")
    axis.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def plot_ttft(plt: Any, output: Path, rows: list[dict[str, Any]]) -> None:
    arrival_rates = [row["arrival_rate"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharex=True)
    for policy, color in (("lru", COLORS["pooled"]), ("waq", COLORS["waq"])):
        label = "LRU" if policy == "lru" else "WAQ-LRU"
        axes[0].plot(
            arrival_rates,
            [row[f"{policy}_ttft_mean_ms"] for row in rows],
            marker="o" if policy == "lru" else "s",
            color=color,
            label=label,
        )
        axes[1].plot(
            arrival_rates,
            [row[f"{policy}_ttft_p95_ms"] for row in rows],
            marker="o" if policy == "lru" else "s",
            color=color,
            label=label,
        )
    axes[0].set_title("Mean TTFT")
    axes[1].set_title("P95 TTFT")
    for axis in axes:
        axis.set_xlabel("Total conversation arrival rate")
        axis.set_ylabel("TTFT (ms)")
        axis.legend()
    fig.suptitle("TTFT versus arrival rate", y=1.02, fontsize=12)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def markdown_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| AR | Est. LRU HR | Est. WAQ HR | alpha (w1) | Meas. LRU HR | "
        "Meas. WAQ HR | HR gain | LRU mean TTFT | WAQ mean TTFT | TTFT reduction |\n"
    )
    divider = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    body = []
    for row in rows:
        body.append(
            "| {arrival_rate:.1f} | {estimated_lru_hit_ratio:.2%} | "
            "{estimated_optimal_waq_hit_ratio:.2%} | {optimal_alpha_w1:.4f} | "
            "{measured_lru_hit_ratio:.2%} | {measured_waq_hit_ratio:.2%} | "
            "{measured_hit_relative_gain_percent:.2f}% | {lru_ttft_mean_ms:.1f} ms | "
            "{waq_ttft_mean_ms:.1f} ms | {ttft_mean_reduction_percent:.2f}% |\n".format(
                **row
            )
        )
    return header + divider + "".join(body)


def discover_waq_root(script_root: Path) -> Path:
    """Find either a self-contained public WAQ-LRU tree or the local archive."""
    for candidate in (script_root, *script_root.parents):
        if all(
            (candidate / group / "practical_mcm_statistics.json").is_file()
            for group in ("A", "B", "C")
        ):
            return candidate
    desktop_archive = script_root.parents[1] / "ABC Results"
    if all(
        (desktop_archive / group / "practical_mcm_statistics.json").is_file()
        for group in ("A", "B", "C")
    ):
        return desktop_archive
    raise FileNotFoundError(
        "cannot discover the WAQ-LRU A/B/C archive; pass --abc-root explicitly"
    )


def discover_numeric_root(script_root: Path, waq_root: Path) -> Path:
    candidates = (
        waq_root / "numeric",
        script_root.parent
        / "new project 1"
        / "dataset_workflow_statistics"
        / "three_5000_measurement_mixtures",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "cannot discover numeric measurement metadata; pass --numeric-root explicitly"
    )


def analyze_group(group: str, argv: list[str] | None = None) -> None:
    script_root = Path(__file__).resolve().parent
    default_waq_root = discover_waq_root(script_root)
    default_numeric_root = discover_numeric_root(script_root, default_waq_root)
    try:
        script_root.relative_to(default_waq_root)
        default_output_root = default_waq_root / "analysis_outputs" / group
    except ValueError:
        default_output_root = script_root / "outputs" / group
    parser = argparse.ArgumentParser(
        description=f"Generate all public WAQ-LRU analysis artifacts for group {group}."
    )
    parser.add_argument("--abc-root", type=Path, default=default_waq_root)
    parser.add_argument(
        "--numeric-root",
        type=Path,
        default=default_numeric_root,
    )
    parser.add_argument(
        "--output-root", type=Path, default=default_output_root
    )
    args = parser.parse_args(argv)

    group_dir = args.abc_root / group
    stats = load_json(group_dir / "practical_mcm_statistics.json")
    archived_optimum = load_json(
        group_dir / "code" / "quota_optimization" / "quota_optimization_result.json"
    )
    if stats["group"] != group:
        raise ValueError(f"expected group {group}, found {stats['group']}")
    if len(stats["workflows"]) != 2:
        raise ValueError("the requested analysis supports exactly two workflows")
    scenario = archived_optimum["scenario"]
    numeric_path = args.numeric_root / f"{scenario}_numeric_measurements.jsonl"
    numeric_rows = load_jsonl(numeric_path)
    mit_products = [
        parse_scaled_value(workflow["mit_seconds"], "mit")
        for workflow in stats["workflows"]
    ]
    if any(
        not math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12)
        for left, right in zip(mit_products, archived_optimum["products"])
    ):
        raise AssertionError("MIT products disagree with the archived optimization")

    args.output_root.mkdir(parents=True, exist_ok=True)
    workflow_summaries: list[dict[str, Any]] = []
    workflow_turn_rows: list[list[dict[str, Any]]] = []
    for workflow, product in zip(stats["workflows"], mit_products):
        summary, turn_rows = summarize_workflow(numeric_rows, workflow, product)
        workflow_summaries.append(summary)
        workflow_turn_rows.append(turn_rows)

    result_rows = read_csv(group_dir / "results_summary.csv")
    by_arrival: dict[float, dict[str, dict[str, str]]] = {}
    for raw in result_rows:
        arrival_rate = float(raw["ar"])
        policy = raw["policy"]
        if policy not in POLICY_LABELS:
            continue
        if policy in by_arrival.setdefault(arrival_rate, {}):
            raise ValueError(f"duplicate {group}/AR={arrival_rate}/{policy} result")
        by_arrival[arrival_rate][policy] = raw
    arrival_rates = sorted(
        rate
        for rate, policies in by_arrival.items()
        if {"pooled", "waq"}.issubset(policies)
    )
    if not arrival_rates:
        raise ValueError("no paired LRU/WAQ-LRU results found")

    capacity = int(stats["capacity_blocks"])
    reference_items = make_items(arrival_rates[0], workflow_summaries)
    optimal_quota_1, reference_optimal_times, reference_optimal_hit = integer_optimum(
        capacity, reference_items
    )
    optimal_quota = [optimal_quota_1, capacity - optimal_quota_1]
    if optimal_quota != [int(value) for value in archived_optimum["quota"]]:
        raise AssertionError(
            f"optimized quota {optimal_quota} disagrees with archive "
            f"{archived_optimum['quota']}"
        )

    for index, summary in enumerate(workflow_summaries):
        summary["optimal_quota_blocks"] = optimal_quota[index]
        summary["optimal_alpha"] = optimal_quota[index] / capacity

    combined_rows: list[dict[str, Any]] = []
    theory_rows: list[dict[str, Any]] = []
    for arrival_rate in arrival_rates:
        items = make_items(arrival_rate, workflow_summaries)
        pooled_time = solve_time(capacity, items)
        estimated_lru = hit_ratio([pooled_time, pooled_time], items)
        optimal_times = [
            solve_time(optimal_quota[0], [items[0]]),
            solve_time(optimal_quota[1], [items[1]]),
        ]
        estimated_waq = hit_ratio(optimal_times, items)
        if not math.isclose(
            estimated_waq, reference_optimal_hit, rel_tol=0.0, abs_tol=2e-12
        ):
            raise AssertionError("scaled-load WAQ hit ratio unexpectedly changed with AR")

        raw_lru = by_arrival[arrival_rate]["pooled"]
        raw_waq = by_arrival[arrival_rate]["waq"]
        measured_lru = float(raw_lru["hbm_hit_ratio"])
        measured_waq = float(raw_waq["hbm_hit_ratio"])
        lru_ttft_mean = float(raw_lru["ttft_mean_ms"])
        waq_ttft_mean = float(raw_waq["ttft_mean_ms"])
        lru_ttft_p95 = float(raw_lru["ttft_p95_ms"])
        waq_ttft_p95 = float(raw_waq["ttft_p95_ms"])

        theory_row = {
            "arrival_rate": arrival_rate,
            "lambda_w1": items[0]["rate"],
            "lambda_w2": items[1]["rate"],
            "mit_w1_seconds": items[0]["mit"],
            "mit_w2_seconds": items[1]["mit"],
            "estimated_lru_ttl_seconds": pooled_time,
            "optimal_quota_w1_blocks": optimal_quota[0],
            "optimal_quota_w2_blocks": optimal_quota[1],
            "optimal_alpha_w1": optimal_quota[0] / capacity,
            "optimal_ttl_w1_seconds": optimal_times[0],
            "optimal_ttl_w2_seconds": optimal_times[1],
            "estimated_lru_hit_ratio": estimated_lru,
            "estimated_optimal_waq_hit_ratio": estimated_waq,
            "estimated_relative_gain_percent": 100.0
            * (estimated_waq / estimated_lru - 1.0),
        }
        theory_rows.append(theory_row)
        combined_rows.append(
            {
                **theory_row,
                "measured_lru_hit_ratio": measured_lru,
                "measured_waq_hit_ratio": measured_waq,
                "measured_hit_relative_gain_percent": 100.0
                * (measured_waq / measured_lru - 1.0),
                "lru_ttft_mean_ms": lru_ttft_mean,
                "waq_ttft_mean_ms": waq_ttft_mean,
                "ttft_mean_reduction_percent": 100.0
                * (lru_ttft_mean - waq_ttft_mean)
                / lru_ttft_mean,
                "lru_ttft_p95_ms": lru_ttft_p95,
                "waq_ttft_p95_ms": waq_ttft_p95,
                "ttft_p95_reduction_percent": 100.0
                * (lru_ttft_p95 - waq_ttft_p95)
                / lru_ttft_p95,
                "lru_attempted": int(raw_lru["attempted"]),
                "waq_attempted": int(raw_waq["attempted"]),
                "lru_failed": int(raw_lru["failed"]),
                "waq_failed": int(raw_waq["failed"]),
                "lru_incomplete_client_success": int(
                    raw_lru["incomplete_client_success"]
                ),
                "waq_incomplete_client_success": int(
                    raw_waq["incomplete_client_success"]
                ),
                "lru_validation_error_count": int(
                    raw_lru["validation_error_count"]
                ),
                "waq_validation_error_count": int(
                    raw_waq["validation_error_count"]
                ),
            }
        )

    if not math.isclose(
        theory_rows[0]["estimated_lru_hit_ratio"],
        float(archived_optimum["pooled_hr"]),
        rel_tol=0.0,
        abs_tol=2e-12,
    ):
        raise AssertionError("LRU estimate disagrees with the archived optimization")
    if not math.isclose(
        reference_optimal_hit,
        float(archived_optimum["optimal_hr"]),
        rel_tol=0.0,
        abs_tol=2e-12,
    ):
        raise AssertionError("WAQ estimate disagrees with the archived optimization")

    workflow_fields = [
        "workflow_id",
        "label",
        "source",
        "category",
        "measurement_conversations",
        "single_turn_fraction",
        "mean_turns",
        "max_turns",
        "lambda_fraction",
        "mit_product_seconds",
        "aR",
        "aH_hash",
        "beta_aR_minus_aH",
        "b_final",
        "aH_over_aR",
        "optimal_quota_blocks",
        "optimal_alpha",
    ]
    write_csv(
        args.output_root / "workflow_statistics.csv",
        workflow_summaries,
        workflow_fields,
    )
    for summary, turn_rows in zip(workflow_summaries, workflow_turn_rows):
        workflow_id = summary["workflow_id"]
        write_csv(
            args.output_root / f"{workflow_id}_turn_statistics.csv",
            turn_rows,
            list(turn_rows[0]),
        )

    theory_fields = list(theory_rows[0])
    result_fields = list(combined_rows[0])
    write_csv(args.output_root / "theory_by_arrival_rate.csv", theory_rows, theory_fields)
    write_csv(args.output_root / "results_table.csv", combined_rows, result_fields)
    (args.output_root / "results_table.md").write_text(
        f"# Group {group}: WAQ-LRU results\n\n"
        f"Optimal integer quota: `{optimal_quota[0]}/{optimal_quota[1]}` blocks; "
        f"$\\alpha_1={optimal_quota[0] / capacity:.6f}$.\n\n"
        + markdown_table(combined_rows),
        encoding="utf-8",
    )

    summary_output = {
        "group": group,
        "scenario": scenario,
        "capacity_blocks": capacity,
        "block_size_tokens": int(stats["block_size_tokens"]),
        "workflows": workflow_summaries,
        "optimal_integer_quota_blocks": optimal_quota,
        "optimal_alpha_w1": optimal_quota[0] / capacity,
        "estimated_lru_hit_ratio": theory_rows[0]["estimated_lru_hit_ratio"],
        "estimated_optimal_waq_hit_ratio": reference_optimal_hit,
        "estimated_relative_gain_percent": theory_rows[0][
            "estimated_relative_gain_percent"
        ],
        "paired_arrival_rates": arrival_rates,
        "audits": {
            "numeric_statistics_match_archive": True,
            "integer_optimum_matches_archive": True,
            "scaled_hit_ratios_invariant_across_arrival_rates": True,
            "uses_beta_equal_aR_minus_aH_not_final_footprint": True,
        },
    }
    (args.output_root / "analysis_summary.json").write_text(
        json.dumps(summary_output, indent=2) + "\n", encoding="utf-8"
    )

    plt = configure_matplotlib(args.output_root)
    for summary, turn_rows in zip(workflow_summaries, workflow_turn_rows):
        plot_workflow_distribution(
            plt,
            args.output_root / f"{summary['workflow_id']}_workload_distributions.png",
            summary,
            turn_rows,
        )
    plot_hit_ratios(plt, args.output_root / "hit_ratio_vs_arrival_rate.png", combined_rows)
    plot_ttft(plt, args.output_root / "ttft_vs_arrival_rate.png", combined_rows)

    print(
        json.dumps(
            {
                "group": group,
                "output_root": str(args.output_root),
                "optimal_quota_blocks": optimal_quota,
                "optimal_alpha_w1": optimal_quota[0] / capacity,
                "estimated_lru_hit_ratio": theory_rows[0][
                    "estimated_lru_hit_ratio"
                ],
                "estimated_optimal_waq_hit_ratio": reference_optimal_hit,
                "paired_arrival_rates": arrival_rates,
            },
            indent=2,
        )
    )
