# SPDX-FileCopyrightText: Copyright (c) 2026 Majdi Ahmad Shokri
# SPDX-License-Identifier: Apache-2.0
"""Run the frozen SDDE-GC estimator using the shared Sionna benchmark."""
from __future__ import annotations

import argparse
from dataclasses import replace
from inspect import signature
from pathlib import Path

from sionna.bench.mimo_ofdm_chest.benchmarking import evaluate_channel_estimator
from sionna.bench.mimo_ofdm_chest.benchmarking.result_store import (
    prepare_paper_result_dir,
    record_result,
)
from sionna.bench.mimo_ofdm_chest.configs import smoke_config, umi_3gpp_config

from .estimator import SDDEGC

PAPER_SLUG = "shokri2026"


def run_benchmark(cfg=umi_3gpp_config, *, result_name="SDDEGC", smoke=False):
    """Evaluate and record the exact fixed inference parameters."""
    params = signature(SDDEGC.__init__).parameters
    effective = {
        key: p.default for key, p in params.items()
        if key not in ("self", "resource_grid", "precision", "device")
    }
    output = Path(prepare_paper_result_dir(cfg, PAPER_SLUG, smoke=smoke))
    result = evaluate_channel_estimator(
        SDDEGC, cfg, output / f"{result_name}.npz", estimator_kwargs=effective
    )
    record_result(
        cfg, PAPER_SLUG, SDDEGC, result_name=result_name,
        constructor_arguments=effective, smoke=smoke,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--precision", choices=("single", "double"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-mc-batches", type=int)
    args = parser.parse_args()
    cfg = smoke_config if args.smoke else umi_3gpp_config
    overrides = {
        key: value for key, value in vars(args).items()
        if key != "smoke" and value is not None
    }
    run_benchmark(replace(cfg, **overrides), smoke=args.smoke)


if __name__ == "__main__":
    main()
