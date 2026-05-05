"""Generate result tables, t-tests, and plots from experiment outputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import ttest_rel

matplotlib.use("Agg")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def paired_ttest_table(results: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for dataset_name, dataset_frame in results.groupby("dataset"):
        pivot = dataset_frame.pivot_table(
            index=["run", "fold"],
            columns="model",
            values="accuracy",
        )
        if "hnb" not in pivot.columns:
            continue
        hnb_scores = pivot["hnb"]
        for model_name in pivot.columns:
            if model_name == "hnb":
                continue
            comparison_scores = pivot[model_name]
            aligned = pd.concat([hnb_scores, comparison_scores], axis=1).dropna()
            if len(aligned) < 2:
                continue
            statistic, p_value = ttest_rel(aligned.iloc[:, 0], aligned.iloc[:, 1])
            mean_diff = aligned.iloc[:, 0].mean() - aligned.iloc[:, 1].mean()
            if p_value < 0.05 and mean_diff > 0:
                outcome = "win"
            elif p_value < 0.05 and mean_diff < 0:
                outcome = "loss"
            else:
                outcome = "tie"
            records.append(
                {
                    "dataset": dataset_name,
                    "baseline": model_name,
                    "t_statistic": statistic,
                    "p_value": p_value,
                    "mean_difference": mean_diff,
                    "outcome": outcome,
                }
            )
    return pd.DataFrame.from_records(records)


def win_tie_loss_table(ttest_results: pd.DataFrame) -> pd.DataFrame:
    if ttest_results.empty:
        return pd.DataFrame(columns=["baseline", "win", "tie", "loss"])

    summary = (
        ttest_results.groupby(["baseline", "outcome"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for column in ["win", "tie", "loss"]:
        if column not in summary.columns:
            summary[column] = 0
    return summary[["baseline", "win", "tie", "loss"]]


def plot_average_accuracy(summary: pd.DataFrame, output_dir: Path) -> None:
    average_accuracy = summary.groupby("model", as_index=False)["accuracy_mean"].mean()
    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=average_accuracy,
        x="model",
        y="accuracy_mean",
        hue="model",
        palette="crest",
        legend=False,
    )
    plt.ylabel("Average Accuracy")
    plt.xlabel("Model")
    plt.title("Average Accuracy by Model")
    plt.tight_layout()
    plt.savefig(output_dir / "average_accuracy.png", dpi=200)
    plt.close()


def plot_hnb_vs_nb(summary: pd.DataFrame, output_dir: Path) -> None:
    pivot = summary.pivot(index="dataset", columns="model", values="accuracy_mean")
    if "hnb" not in pivot.columns or "naive_bayes" not in pivot.columns:
        return

    scatter = pivot[["hnb", "naive_bayes"]].dropna().reset_index()
    plt.figure(figsize=(6, 6))
    sns.scatterplot(data=scatter, x="naive_bayes", y="hnb", s=90)
    lower = float(min(scatter["naive_bayes"].min(), scatter["hnb"].min()))
    upper = float(max(scatter["naive_bayes"].max(), scatter["hnb"].max()))
    plt.plot([lower, upper], [lower, upper], linestyle="--", color="gray")
    for _, row in scatter.iterrows():
        plt.text(row["naive_bayes"], row["hnb"], row["dataset"], fontsize=8)
    plt.xlabel("Naive Bayes Accuracy")
    plt.ylabel("HNB Accuracy")
    plt.title("HNB vs. Naive Bayes")
    plt.tight_layout()
    plt.savefig(output_dir / "hnb_vs_nb_scatter.png", dpi=200)
    plt.close()


def plot_weight_heatmaps(results_dir: Path, output_dir: Path) -> None:
    weight_files = sorted(results_dir.glob("*_hnb_weights.csv"))
    if not weight_files:
        return

    for weight_file in weight_files:
        dataset_name = weight_file.stem.replace("_hnb_weights", "")
        weights = pd.read_csv(weight_file)
        plt.figure(figsize=(7, 6))
        sns.heatmap(weights, cmap="mako")
        plt.title(f"HNB Weight Matrix - {dataset_name}")
        plt.tight_layout()
        plt.savefig(output_dir / f"{dataset_name}_hnb_weights_heatmap.png", dpi=200)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results" / "tables",
        help="Directory containing experiment CSV outputs.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=ROOT / "results" / "plots",
        help="Directory for generated plots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.plots_dir.mkdir(parents=True, exist_ok=True)

    fold_results = pd.read_csv(args.results_dir / "fold_results.csv")
    summary_results = pd.read_csv(args.results_dir / "summary_results.csv")

    ttest_results = paired_ttest_table(fold_results)
    win_tie_loss = win_tie_loss_table(ttest_results)

    ttest_results.to_csv(args.results_dir / "ttest_results.csv", index=False)
    win_tie_loss.to_csv(args.results_dir / "win_tie_loss.csv", index=False)

    plot_average_accuracy(summary_results, args.plots_dir)
    plot_hnb_vs_nb(summary_results, args.plots_dir)
    plot_weight_heatmaps(args.results_dir, args.plots_dir)

    print("Summary results")
    print(summary_results)
    print()
    print("Paired t-test results")
    print(ttest_results)
    print()
    print("Win/Tie/Loss")
    print(win_tie_loss)


if __name__ == "__main__":
    main()
