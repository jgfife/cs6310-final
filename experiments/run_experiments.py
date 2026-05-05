"""Run repeated cross-validation experiments for Hidden Naive Bayes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import HiddenNaiveBayes, NaiveBayes  # noqa: E402
from src.preprocessing import preprocess  # noqa: E402


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    source: str


DATASETS: dict[str, DatasetSpec] = {
    "iris": DatasetSpec("iris", "sklearn"),
    "breast_cancer": DatasetSpec("breast_cancer", "sklearn"),
    "wine": DatasetSpec("wine", "sklearn"),
    "glass": DatasetSpec("glass", "openml"),
    "ionosphere": DatasetSpec("ionosphere", "openml"),
}


def load_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name == "iris":
        dataset = load_iris(as_frame=True)
        return dataset.data.to_numpy(dtype=object), dataset.target.astype(str).to_numpy()
    if name == "breast_cancer":
        dataset = load_breast_cancer(as_frame=True)
        return dataset.data.to_numpy(dtype=object), dataset.target.astype(str).to_numpy()
    if name == "wine":
        dataset = load_wine(as_frame=True)
        return dataset.data.to_numpy(dtype=object), dataset.target.astype(str).to_numpy()
    if name in {"glass", "ionosphere"}:
        dataset = fetch_openml(name=name, version=1, as_frame=True)
        frame = dataset.data.copy()
        target = pd.Series(dataset.target, dtype="string")
        return frame.to_numpy(dtype=object), target.astype(str).to_numpy()
    raise ValueError(f"Unsupported dataset: {name}")


def build_models(random_state: int) -> dict[str, object]:
    return {
        "hnb": HiddenNaiveBayes(),
        "naive_bayes": NaiveBayes(),
        "decision_tree": DecisionTreeClassifier(random_state=random_state),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
        ),
    }


def save_hnb_weights(dataset_name: str, model: HiddenNaiveBayes, output_dir: Path) -> None:
    weights = pd.DataFrame(model.weights_)
    weights.to_csv(output_dir / f"{dataset_name}_hnb_weights.csv", index=False)


def run_experiments(
    dataset_names: list[str],
    runs: int,
    folds: int,
    random_seed: int,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    saved_weight_datasets: set[str] = set()

    for dataset_name in dataset_names:
        X, y = load_dataset(dataset_name)
        for run in range(runs):
            splitter = StratifiedKFold(
                n_splits=folds,
                shuffle=True,
                random_state=random_seed + run,
            )
            for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y), start=1):
                X_train_raw, X_test_raw = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]

                X_train, preprocessor = preprocess(X_train_raw, y_train)
                X_test, _ = preprocess(X_test_raw, preprocessor=preprocessor)

                models = build_models(random_state=random_seed + run)
                for model_name, model in models.items():
                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)
                    accuracy = accuracy_score(y_test, predictions)
                    records.append(
                        {
                            "dataset": dataset_name,
                            "model": model_name,
                            "run": run,
                            "fold": fold,
                            "accuracy": accuracy,
                        }
                    )
                    if model_name == "hnb" and dataset_name not in saved_weight_datasets:
                        save_hnb_weights(dataset_name, model, output_dir)
                        saved_weight_datasets.add(dataset_name)

    results = pd.DataFrame.from_records(records)
    summary = (
        results.groupby(["dataset", "model"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
        )
    )

    results.to_csv(output_dir / "fold_results.csv", index=False)
    summary.to_csv(output_dir / "summary_results.csv", index=False)
    return results, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASETS.keys()),
        choices=sorted(DATASETS.keys()),
        help="Datasets to evaluate.",
    )
    parser.add_argument("--runs", type=int, default=10, help="Number of repeated CV runs.")
    parser.add_argument("--folds", type=int, default=10, help="Number of CV folds.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "tables",
        help="Directory for result tables.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, summary = run_experiments(
        dataset_names=args.datasets,
        runs=args.runs,
        folds=args.folds,
        random_seed=args.seed,
        output_dir=args.output_dir,
    )
    pd.set_option("display.max_columns", None)
    print(summary)


if __name__ == "__main__":
    main()
