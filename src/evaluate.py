
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    log_loss
)


def metrics(y, p, vowels, weights=None):
    """Compute multiclass classification metrics."""
    vowels = list(vowels)
    y = np.asarray(y)
    p = np.asarray(p)

    idx = np.array([vowels.index(v) for v in y])
    pred = np.argmax(p, axis=1)

    # Multiclass Brier score per observation
    one_hot = np.eye(len(vowels))[idx]
    brier = np.sum((p - one_hot)**2, axis=1)

    return {
        "accuracy": accuracy_score(
            idx, pred, sample_weight=weights
        ),
        "balanced_accuracy": balanced_accuracy_score(
            idx, pred, sample_weight=weights
        ),
        "nll": log_loss(
            idx, p,
            labels=np.arange(len(vowels)),
            sample_weight=weights
        ),
        "brier": np.average(brier, weights=weights)
    }


def evaluate(test, p, vowels):
    """Evaluate by language and weighting scheme."""
    test = test.reset_index(drop=True)
    p = np.asarray(p)

    rows = []

    for weighted in [False, True]:
        weighting = (
            "token" if weighted else "unweighted"
        )

        language_rows = []

        for language, group in test.groupby("language"):
            indices = group.index.to_numpy()

            weights = (
                group["count"].to_numpy(dtype=float)
                if weighted else None
            )

            result = metrics(
                y=group["vowel"].to_numpy(),
                p=p[indices],
                vowels=vowels,
                weights=weights
            )

            language_rows.append({
                "language": language,
                "weighting": weighting,
                "n_observations": len(group),
                "n_tokens": group["count"].sum(),
                **result
            })

        rows.extend(language_rows)

        # Equal contribution from each language
        macro = pd.DataFrame(language_rows)

        rows.append({
            "language": "macro",
            "weighting": weighting,
            "n_observations": len(test),
            "n_tokens": test["count"].sum(),
            **{
                key: macro[key].mean()
                for key in [
                    "accuracy",
                    "balanced_accuracy",
                    "nll",
                    "brier"
                ]
            }
        })

    return pd.DataFrame(rows)
