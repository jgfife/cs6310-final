"""Quick single-dataset comparison between HNB and baseline models."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_experiments import build_models, load_dataset  # noqa: E402
from src.preprocessing import preprocess  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="iris",
        choices=["iris", "breast_cancer", "wine", "glass", "ionosphere"],
        help="Dataset to compare on.",
    )
    parser.add_argument("--test-size", type=float, default=0.3, help="Test set proportion.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    X, y = load_dataset(args.dataset)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )

    X_train, preprocessor = preprocess(X_train_raw, y_train)
    X_test, _ = preprocess(X_test_raw, preprocessor=preprocessor)

    records = []
    for model_name, model in build_models(random_state=args.seed).items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        records.append(
            {
                "dataset": args.dataset,
                "model": model_name,
                "accuracy": accuracy_score(y_test, predictions),
            }
        )

    print(pd.DataFrame.from_records(records).sort_values("accuracy", ascending=False))


if __name__ == "__main__":
    main()
