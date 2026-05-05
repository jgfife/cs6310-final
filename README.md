# Hidden Naive Bayes (HNB) - CS6310 Course Project

This project implements Hidden Naive Bayes from scratch in Python and compares
it against standard categorical Naive Bayes and tree-based baselines on UCI-style
classification datasets.

## Paper

Zhang, Jiang, and Su. "Hidden Naive Bayes" (AAAI 2005)

## Setup

Create a virtual environment and install the project dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Project Layout

```text
.
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── hnb.py
│   ├── naive_bayes.py
│   └── preprocessing.py
├── experiments/
│   ├── run_experiments.py
│   ├── compare_baselines.py
│   └── analysis.py
├── tests/
│   ├── test_models.py
│   └── test_preprocessing.py
├── data/
│   └── README.md
└── results/
    ├── tables/
    └── plots/
```

## Models

- `HiddenNaiveBayes`: from-scratch Hidden Naive Bayes for categorical data
- `NaiveBayes`: from-scratch Laplace-smoothed categorical Naive Bayes baseline

## Preprocessing

The preprocessing pipeline follows the course plan:

- fill missing categorical values with the column mode
- fill missing numeric values with the column median
- discretize numeric features into 10 equal-width bins
- remove high-cardinality "useless" attributes where the number of unique values
  is approximately the number of rows

Use the convenience helper:

```python
from src.preprocessing import preprocess

X_processed, fitted_preprocessor = preprocess(X_train, y_train)
X_test_processed = fitted_preprocessor.transform(X_test)
```

## Run Experiments

Run a full experiment sweep:

```bash
python3 experiments/run_experiments.py
```

Useful options:

```bash
python3 experiments/run_experiments.py --datasets iris breast_cancer glass
python3 experiments/run_experiments.py --runs 3 --folds 5
```

This writes per-fold results and summary tables under `results/tables/`.

## Compare Baselines Quickly

```bash
python3 experiments/compare_baselines.py --dataset iris
```

## Analyze Results

After experiments finish:

```bash
python3 experiments/analysis.py
```

This generates:

- accuracy summary tables
- win/tie/loss tables from paired t-tests
- average-accuracy bar charts
- HNB vs. NB scatter plots
- HNB weight heatmaps when saved matrices are available

Plots are saved under `results/plots/`.

## Run Tests

```bash
python3 -m unittest discover -s tests
```

## Notes

- The custom models expect categorical/discretized features.
- OpenML-backed datasets require network access the first time they are fetched.
- Results directories are created automatically by the experiment scripts.
