#!/usr/bin/env python3
"""Recompute the fixed-MIT estimator table from released measurements."""
import json
import math
from pathlib import Path

import pandas as pd


DATA_ROOT = Path(__file__).resolve().parent
EXPERIMENT_ROOT = DATA_ROOT.parents[1]
INPUTS = json.loads(
    (EXPERIMENT_ROOT / "dataset/lru_empirical_estimator_1000w_5000m.json").read_text()
)["measurement"]
TARGET_MEAN_INTERARRIVAL_S = 135.0
RATE_DIRECTORIES = {
    0.50: "rate0p5", 0.75: "rate0p75", 1.00: "rate1", 1.25: "rate1p25",
    1.50: "rate1p5", 1.75: "rate1p75", 2.00: "rate2",
}
CAPACITY_BLOCKS = 2275
MEAN_LIFETIME_BLOCKS = INPUTS["hat_E_B"]
MEAN_TOTAL_BLOCK_EXPOSURE = INPUTS["hat_A_R"]
MEAN_HASHABLE_REUSE_EXPOSURE = INPUTS["hat_A_H_hash"]


def estimate_hit_ratio(lambda_0, r, capacity_blocks, mean_lifetime_blocks,
                       mean_total_block_exposure, mean_hashable_reuse_exposure):
    def reuse_probability(characteristic_time):
        return -math.expm1(-r * characteristic_time)
    def equation(characteristic_time):
        return (
            lambda_0 * mean_lifetime_blocks * characteristic_time
            + lambda_0 / r * mean_hashable_reuse_exposure
            * reuse_probability(characteristic_time) - capacity_blocks
        )
    lower, upper = 0.0, capacity_blocks / (lambda_0 * mean_lifetime_blocks)
    for _ in range(200):
        midpoint = (lower + upper) / 2
        if equation(midpoint) > 0:
            upper = midpoint
        else:
            lower = midpoint
    characteristic_time = (lower + upper) / 2
    hit_ratio = (
        mean_hashable_reuse_exposure / mean_total_block_exposure
        * reuse_probability(characteristic_time)
    )
    return characteristic_time, hit_ratio


rows = []
for session_arrival_rate, directory_name in RATE_DIRECTORIES.items():
    experiment_dir = DATA_ROOT / directory_name
    block_hits = pd.read_csv(experiment_dir / "turn_block_hits.csv")
    total_physical_blocks = int(block_hits["physical_blocks"].sum())
    total_hbm_hit_blocks = int(block_hits["hbm_hit_blocks"].sum())
    actual_hit_ratio = total_hbm_hit_blocks / total_physical_blocks
    saved = json.loads((experiment_dir / "turn_block_hit_summary.json").read_text())
    assert math.isclose(actual_hit_ratio, saved["prefiller_hbm_block_hit_ratio"], abs_tol=1e-12)
    request_summary = json.loads((experiment_dir / "requests.jsonl.summary.json").read_text())
    actual_mean_interarrival_s = request_summary["actual_interarrival_s"]["mean"]
    r_prior = 1 / TARGET_MEAN_INTERARRIVAL_S
    prior_t, prior_h = estimate_hit_ratio(
        session_arrival_rate, r_prior, CAPACITY_BLOCKS, MEAN_LIFETIME_BLOCKS,
        MEAN_TOTAL_BLOCK_EXPOSURE, MEAN_HASHABLE_REUSE_EXPOSURE,
    )
    r_posterior = 1 / actual_mean_interarrival_s
    posterior_t, posterior_h = estimate_hit_ratio(
        session_arrival_rate, r_posterior, CAPACITY_BLOCKS, MEAN_LIFETIME_BLOCKS,
        MEAN_TOTAL_BLOCK_EXPOSURE, MEAN_HASHABLE_REUSE_EXPOSURE,
    )
    rows.append({
        "session_arrival_rate": session_arrival_rate,
        "target_mean_interarrival_s": TARGET_MEAN_INTERARRIVAL_S,
        "actual_mean_interarrival_s": actual_mean_interarrival_s,
        "r_prior": r_prior, "r_posterior": r_posterior,
        "total_physical_blocks": total_physical_blocks,
        "total_hbm_hit_blocks": total_hbm_hit_blocks,
        "actual_hit_ratio": actual_hit_ratio,
        "prior_characteristic_time_s": prior_t, "prior_hit_ratio": prior_h,
        "posterior_characteristic_time_s": posterior_t,
        "posterior_hit_ratio": posterior_h,
        "prior_absolute_error_pp": abs(prior_h - actual_hit_ratio) * 100,
        "prior_relative_error_percent": abs(prior_h - actual_hit_ratio) / actual_hit_ratio * 100,
        "posterior_absolute_error_pp": abs(posterior_h - actual_hit_ratio) * 100,
        "posterior_relative_error_percent": abs(posterior_h - actual_hit_ratio) / actual_hit_ratio * 100,
    })

results = pd.DataFrame(rows).sort_values("session_arrival_rate").reset_index(drop=True)
output_file = DATA_ROOT / "arrival_rate_actual_prior_posterior.csv"
results.to_csv(output_file, index=False)
print(results.to_string(index=False))
