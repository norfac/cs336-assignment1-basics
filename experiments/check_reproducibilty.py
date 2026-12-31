import json
import torch
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

RUN_A = ROOT_DIR / "checkpoints/repro_A"
RUN_B = ROOT_DIR / "checkpoints/repro_B"


def load_metrics(run_dir: Path):

    metrics = {}

    with open(run_dir / "metrics.jsonl", "r") as f:
        for line in f:
            record = json.loads(line)
            metrics[record["step"]] = record

    return metrics

import numpy as np
def compare_metrics(metrics_a, metrics_b):
    common_steps = sorted(metrics_a.keys() & metrics_b.keys())

    for metrics in [metrics_a, metrics_b]:
        speeds = np.array([
            metrics[step]["speed"]
            for step in common_steps
        ])

        print(f"Mean:   {speeds.mean():.3f}")
        print(f"Median: {np.median(speeds):.3f}")
        print(f"Std:    {speeds.std():.3f}")
        print(f"CV:     {speeds.std()/speeds.mean():.2%}")
        print("----------------------------------------")

    for step in common_steps:
        record_a = metrics_a[step]
        record_b = metrics_b[step]

        for key in sorted(record_a.keys()):
            if key in ['speed', 'tokens_per_sec']:
                continue

            if record_a[key] is None or record_b[key] is None:
                assert (record_a[key] is None) and (record_b[key] is None), f"step {step}: {key}, inconsistent None"
            else:
                absdiff_pct =  abs(record_a[key] - record_b[key]) / abs(record_a[key])
                print(f"Step {step} | {key} | pct_diff={100 * absdiff_pct:.3e}%")
                assert absdiff_pct < 0.1, f"step {step}: {key}, disagree numerical value"

            print(f"step {step}: {key} OK")


def compare_model_parameters(ckpt_a, ckpt_b):
    state_a = ckpt_a["model_state_dict"]
    state_b = ckpt_b["model_state_dict"]

    assert state_a.keys() == state_b.keys()

    for key in state_a:
        a = state_a[key]
        b = state_b[key]

        # Calculate maximum absolute difference

        # Calculate relative L2 difference

        # Check exact equality

        # Print results
        
metrics_a = load_metrics(RUN_A)
metrics_b = load_metrics(RUN_B)
compare_metrics(metrics_a, metrics_b)
