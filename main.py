
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset import split_dataset
from src.models import BayesianVowels
from src.evaluate import evaluate
from src.visualize import plots


DATA_PATH = Path("data/processed/formants.csv")
OUTPUT_DIR = Path("outputs")

LANGUAGES = ["italian", "greek", "indonesian"]
VOWELS = ["i", "o", "u"]

SEEDS = list(range(10))
NOISE_LEVELS = [0, 25, 50, 100, 200, 400]

TEST_SIZE = 0.2
PRIOR_ALPHA = 1.0

MODELS = {
    "M1": ("pooled", "uniform"),
    "M2": ("pooled", "empirical"),
    "M3": ("language", "uniform"),
    "M4": ("language", "empirical")
}


def load_data():
    data = pd.read_csv(DATA_PATH)

    return data[
        data["language"].isin(LANGUAGES)
        & data["vowel"].isin(VOWELS)
    ].reset_index(drop=True)


def fit_models(train):
    models = {}

    for name, (likelihood, prior) in MODELS.items():
        model = BayesianVowels(
            vowels=VOWELS,
            conditioned=(likelihood == "language"),
            empirical=(prior == "empirical"),
            alpha=PRIOR_ALPHA
        )

        models[name] = model.fit(train)

    return models


def run_experiment(data):
    results = []
    predictions = []

    for seed in SEEDS:
        print(f"Running seed {seed + 1}/{len(SEEDS)}")

        rng = np.random.default_rng(seed)

        train, test = split_dataset(
            data,
            test_size=TEST_SIZE,
            seed=seed
        )

        models = fit_models(train)

        X = test[["f1", "f2"]].to_numpy(dtype=float)
        languages = test["language"].to_numpy()

        # Shared noise realization across models and levels
        epsilon = rng.standard_normal(X.shape)

        for noise in NOISE_LEVELS:

            X_noisy = X + noise * epsilon

            for name, model in models.items():

                p = model.predict_proba(
                    X_noisy,
                    languages,
                    noise=noise
                )

                assert np.isfinite(p).all()
                assert np.allclose(p.sum(axis=1), 1)

                # Evaluation
                scores = evaluate(test, p, VOWELS)

                scores["seed"] = seed
                scores["noise"] = noise
                scores["model"] = name
                scores["likelihood"] = MODELS[name][0]
                scores["prior"] = MODELS[name][1]

                results.append(scores)

                # Save individual predictions
                pred = test.copy()

                pred["seed"] = seed
                pred["noise"] = noise
                pred["model"] = name

                pred["f1_noisy"] = X_noisy[:, 0]
                pred["f2_noisy"] = X_noisy[:, 1]

                pred["prediction"] = np.asarray(VOWELS)[
                    p.argmax(axis=1)
                ]

                pred["confidence"] = p.max(axis=1)

                pred["correct"] = (
                    pred["prediction"] == pred["vowel"]
                )

                for j, vowel in enumerate(VOWELS):
                    pred[f"p_{vowel}"] = p[:, j]

                predictions.append(pred)

    return (
        pd.concat(results, ignore_index=True),
        pd.concat(predictions, ignore_index=True)
    )


def summarize_results(results):
    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "nll",
        "brier"
    ]

    summary = (
        results.groupby([
            "model",
            "likelihood",
            "prior",
            "language",
            "weighting",
            "noise"
        ])[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.columns = [
        "_".join(filter(None, col))
        for col in summary.columns
    ]

    return summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()

    print("Dataset:")
    print(data.groupby(["language", "vowel"]).size())
    print(f"Total observations: {len(data)}")

    results, predictions = run_experiment(data)
    summary = summarize_results(results)

    results.to_csv(
        OUTPUT_DIR / "metrics.csv", index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "metrics_summary.csv", index=False
    )

    predictions.to_csv(
        OUTPUT_DIR / "predictions.csv", index=False
    )

    # Display clean-condition macro-averaged results
    baseline = summary[
        (summary["language"] == "macro")
        & (summary["noise"] == 0)
    ]

    print("\nBaseline results:")
    print(baseline[[
        "model",
        "weighting",
        "accuracy_mean",
        "balanced_accuracy_mean",
        "nll_mean",
        "brier_mean"
    ]].round(4).to_string(index=False))

    print(f"\nResults saved to {OUTPUT_DIR}")

    plots(
        data,
        results,
        predictions,
        OUTPUT_DIR / "figures"
    )


if __name__ == "__main__":
    main()
