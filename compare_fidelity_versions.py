#!/usr/bin/env python3
"""Create a compact, reproducible comparison of simulator fidelity runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", default="simulation_fidelity")
    parser.add_argument("--new", default="simulation_enhanced_v2")
    parser.add_argument("--output", default="simulation_model_comparison.csv")
    args = parser.parse_args()

    rows = []
    for version, directory in (("legacy", Path(args.old)), ("enhanced", Path(args.new))):
        data = pd.read_csv(directory / "fidelity_raw_rmse.csv")
        for group, values in data.groupby("feature_group"):
            rows.append(
                {
                    "version": version,
                    "feature_group": group,
                    "mean_nearest_rmse": values.nearest_rmse.mean(),
                    "mean_k5_rmse": values.kth_neighbor_rmse.mean(),
                    "events_outside_95pct": int(values.outside_simulation_95pct.sum()),
                    "event_count": len(values),
                }
            )
    comparison = pd.DataFrame(rows)
    legacy = comparison[comparison.version == "legacy"].set_index("feature_group")
    enhanced = comparison[comparison.version == "enhanced"].set_index("feature_group")
    improvement = 100 * (
        legacy.mean_nearest_rmse - enhanced.mean_nearest_rmse
    ) / legacy.mean_nearest_rmse
    comparison["nearest_rmse_improvement_pct_vs_legacy"] = comparison.feature_group.map(improvement)
    comparison.loc[comparison.version == "legacy", "nearest_rmse_improvement_pct_vs_legacy"] = 0.0
    comparison.to_csv(args.output, index=False)
    report = {
        "comparison": "same real features, 256 simulations per version, same seed",
        "mean_nearest_rmse_improvement_pct": improvement.to_dict(),
        "note": "RMSE is an observational similarity metric, not microscopic-physics accuracy.",
    }
    Path(args.output).with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
