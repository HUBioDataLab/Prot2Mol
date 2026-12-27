#!/usr/bin/env python3
"""Plot length-filtered ChEMBL-37 RewardModel dataset distributions.

The three train/validation/test parquets are concatenated before plotting so
the same ``protein_length <= 1024`` row filter is applied to both histograms.
The visual settings intentionally match the existing Papyrus figures.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns


# Prevent a user's local matplotlibrc or notebook style from changing the
# poster-matched fonts, white background, axes, or colors.
plt.rcdefaults()


DEFAULT_DATASET_DIR = Path(
    "dataset/processed/chembl_37/target_aware_random_assay_activity_balanced"
)
DEFAULT_OUTPUT_DIR = Path("analysis/chembl37_reward_model_distributions")
SPLITS = ("train", "val", "test")
REQUIRED_COLUMNS = ("protein_length", "pchembl_value")
DEFAULT_PROTEIN_LENGTH_LIMIT = 1024
TARGET_LENGTH_BIN_WIDTH = 10.0
PCHEMBL_BIN_WIDTH = 0.08


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot combined train+validation+test target-length and pChEMBL "
            "distributions for the ChEMBL-37 RewardModel dataset."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing train.parquet, val.parquet, and test.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory in which the two filtered plots and summary JSON are written",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=100,
        help="PNG resolution; 100 reproduces the original figure dimensions",
    )
    parser.add_argument(
        "--protein-length-limit",
        type=int,
        default=DEFAULT_PROTEIN_LENGTH_LIMIT,
        help=(
            "Exclude every interaction whose raw amino-acid sequence is longer "
            "than this value before producing either plot"
        ),
    )
    return parser.parse_args()


def load_combined_distributions(dataset_dir: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    frames: list[pd.DataFrame] = []
    split_rows: dict[str, int] = {}

    for split in SPLITS:
        path = dataset_dir / f"{split}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing RewardModel split parquet: {path}")

        available_columns = set(pq.ParquetFile(path).schema.names)
        missing_columns = sorted(set(REQUIRED_COLUMNS).difference(available_columns))
        if missing_columns:
            raise ValueError(f"{path} is missing required columns: {missing_columns}")

        frame = pd.read_parquet(path, columns=list(REQUIRED_COLUMNS))
        split_rows[split] = len(frame)
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    for column in REQUIRED_COLUMNS:
        combined[column] = pd.to_numeric(combined[column], errors="raise")
        if combined[column].isna().any():
            raise ValueError(f"{column} contains missing values")
        if not combined[column].map(math.isfinite).all():
            raise ValueError(f"{column} contains non-finite values")

    return combined, split_rows


def save_distribution_plot(
    values: Iterable[float],
    *,
    title: str,
    xlabel: str,
    output_path: Path,
    dpi: int,
    bin_width: float,
) -> None:
    values = pd.Series(values)
    figure, axis = plt.subplots(figsize=(10, 6))
    sns.histplot(values, binwidth=bin_width, kde=True, color="blue", ax=axis)
    axis.axvline(values.mean(), color="red", linestyle="--")
    axis.set_title(title, fontsize=16)
    axis.set_xlabel(xlabel, fontsize=14)
    axis.set_ylabel("Frequency", fontsize=14)
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi)
    plt.close(figure)


def distribution_summary(values: pd.Series) -> dict[str, float | int]:
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


def main() -> None:
    args = parse_args()
    if args.dpi <= 0:
        raise ValueError("--dpi must be greater than zero")
    if args.protein_length_limit <= 0:
        raise ValueError("--protein-length-limit must be greater than zero")

    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    combined, split_rows = load_combined_distributions(dataset_dir)
    filtered = combined.loc[
        combined["protein_length"].le(args.protein_length_limit)
    ].copy()
    if filtered.empty:
        raise ValueError("No rows remain after the protein-length filter")

    target_plot = output_dir / "chembl37_target_length_distribution.png"
    pchembl_plot = output_dir / "chembl37_pchembl_distribution.png"

    save_distribution_plot(
        filtered["protein_length"],
        title="Distribution of Target Lengths",
        xlabel="Target Length",
        output_path=target_plot,
        dpi=args.dpi,
        bin_width=TARGET_LENGTH_BIN_WIDTH,
    )
    save_distribution_plot(
        filtered["pchembl_value"],
        title="Distribution of pChEMBL Values",
        xlabel="pChEMBL Value",
        output_path=pchembl_plot,
        dpi=args.dpi,
        bin_width=PCHEMBL_BIN_WIDTH,
    )

    summary = {
        "dataset": "ChEMBL 37 RewardModel train+validation+test, length-filtered",
        "dataset_dir": str(dataset_dir),
        "split_rows": split_rows,
        "combined_rows_before_filter": int(len(combined)),
        "protein_length_filter": {
            "rule": f"protein_length <= {args.protein_length_limit}",
            "maximum_amino_acids_included": args.protein_length_limit,
            "rows_after_filter": int(len(filtered)),
            "rows_excluded": int(len(combined) - len(filtered)),
            "rows_excluded_percent": float(
                100.0 * (len(combined) - len(filtered)) / len(combined)
            ),
        },
        "plot_style": {
            "figure_size_inches": [10, 6],
            "dpi": args.dpi,
            "target_length_bin_width": TARGET_LENGTH_BIN_WIDTH,
            "pchembl_bin_width": PCHEMBL_BIN_WIDTH,
            "histogram_and_kde_color": "blue",
            "mean_line_color": "red",
            "mean_line_style": "--",
        },
        "target_length": distribution_summary(filtered["protein_length"]),
        "pchembl_value": distribution_summary(filtered["pchembl_value"]),
        "outputs": {
            "target_length": str(target_plot),
            "pchembl_value": str(pchembl_plot),
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
