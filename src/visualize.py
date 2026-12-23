
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_LABELS = {
    "M1": "Pooled + Uniform",
    "M2": "Pooled + Empirical",
    "M3": "Language + Uniform",
    "M4": "Language + Empirical"
}

MODEL_COLORS = {
    "M1": "#4C78A8",
    "M2": "#F58518",
    "M3": "#54A24B",
    "M4": "#E45756"
}

VOWEL_COLORS = {
    "i": "#4C78A8",
    "o": "#F58518",
    "u": "#54A24B"
}

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "nll": "Negative log-likelihood",
    "brier": "Brier score"
}


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_vowel_distributions(data, out):
    """Compare acoustic distributions across languages."""

    languages = sorted(data["language"].unique())

    fig, axes = plt.subplots(
        1, len(languages),
        figsize=(12, 4),
        sharex=True,
        sharey=True,
        squeeze=False
    )

    for ax, language in zip(axes.ravel(), languages):
        group = data[data["language"] == language]

        for vowel, h in group.groupby("vowel"):
            sample = h.sample(
                min(1000, len(h)),
                random_state=42
            )

            color = VOWEL_COLORS.get(vowel)

            ax.scatter(
                sample["f2"],
                sample["f1"],
                s=8,
                alpha=0.2,
                color=color,
                label=f"/{vowel}/"
            )

            ax.scatter(
                h["f2"].mean(),
                h["f1"].mean(),
                marker="X",
                s=100,
                color=color,
                edgecolor="black",
                linewidth=0.8
            )

        ax.set_title(language.capitalize())
        ax.set_xlabel("F2 (Hz)")
        ax.grid(alpha=0.15)

    axes[0, 0].invert_xaxis()
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_ylabel("F1 (Hz)")
    axes[0, -1].legend()

    save_figure(fig, out / "vowel_distributions.png")


def plot_priors(data, out):
    """Visualize descriptive corpus token frequencies."""

    counts = data.pivot_table(
        index="language",
        columns="vowel",
        values="count",
        aggfunc="sum",
        fill_value=0
    )

    priors = counts.div(counts.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(7, 4))

    priors.plot(
        kind="bar",
        ax=ax,
        color=[VOWEL_COLORS.get(v) for v in priors.columns]
    )

    ax.axhline(
        1 / len(priors.columns),
        color="black",
        linestyle="--",
        label="Uniform prior"
    )

    ax.set(
        xlabel="Language",
        ylabel="Vowel probability",
        ylim=(0, 1)
    )

    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Vowel")

    save_figure(fig, out / "vowel_priors.png")


def plot_noise_curves(metrics, out):
    """Plot mean performance ± one SD across seeds."""

    macro = metrics[metrics["language"] == "macro"]

    for weighting in ["unweighted", "token"]:
        subset = macro[macro["weighting"] == weighting]

        for metric, ylabel in METRIC_LABELS.items():
            fig, ax = plt.subplots(figsize=(7, 4.5))

            for name, group in subset.groupby("model"):
                summary = (
                    group.groupby("noise")[metric]
                    .agg(["mean", "std"])
                    .reset_index()
                    .sort_values("noise")
                )

                x = summary["noise"].to_numpy()
                mean = summary["mean"].to_numpy()
                std = summary["std"].fillna(0).to_numpy()

                color = MODEL_COLORS[name]

                ax.plot(
                    x, mean,
                    marker="o",
                    color=color,
                    label=MODEL_LABELS[name]
                )

                ax.fill_between(
                    x,
                    mean - std,
                    mean + std,
                    color=color,
                    alpha=0.15
                )

            ax.set(
                xlabel="Added noise SD (Hz)",
                ylabel=ylabel,
                title=f"{ylabel}: {weighting}"
            )

            if metric in ["accuracy", "balanced_accuracy"]:
                ax.set_ylim(0, 1)

            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)

            save_figure(
                fig,
                out / f"{metric}_{weighting}.png"
            )


def plot_calibration(pred, out, noise=0, n_bins=10):
    """Plot reliability diagrams with equal language weights."""

    subset = pred[pred["noise"] == noise].copy()

    if subset.empty:
        return

    fig, ax = plt.subplots(figsize=(5.5, 5.5))

    ax.plot(
        [0, 1], [0, 1],
        "--",
        color="gray",
        label="Perfect calibration"
    )

    bins = np.linspace(0, 1, n_bins + 1)

    for name, group in subset.groupby("model"):
        group = group.copy()

        # Each language contributes equal total weight
        group["weight"] = (
            1 / group.groupby("language")["language"]
            .transform("size")
        )

        xs, ys = [], []

        for i in range(n_bins):
            lower = bins[i]
            upper = bins[i + 1]

            if i == n_bins - 1:
                mask = (
                    (group["confidence"] >= lower)
                    & (group["confidence"] <= upper)
                )
            else:
                mask = (
                    (group["confidence"] >= lower)
                    & (group["confidence"] < upper)
                )

            h = group[mask]

            if len(h):
                xs.append(np.average(
                    h["confidence"],
                    weights=h["weight"]
                ))

                ys.append(np.average(
                    h["correct"],
                    weights=h["weight"]
                ))

        ax.plot(
            xs, ys,
            "o-",
            color=MODEL_COLORS[name],
            label=MODEL_LABELS[name]
        )

    ax.set(
        xlabel="Predicted confidence",
        ylabel="Observed accuracy",
        title=f"Calibration: noise = {noise} Hz",
        xlim=(0, 1),
        ylim=(0, 1)
    )

    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    save_figure(fig, out / f"calibration_{noise}.png")


def plot_confusion_matrices(pred, out, noise=0):
    """Plot language-specific, row-normalized confusion matrices."""

    subset = pred[pred["noise"] == noise]
    vowels = ["i", "o", "u"]

    languages = sorted(subset["language"].unique())
    models = sorted(subset["model"].unique())

    if subset.empty:
        return

    fig, axes = plt.subplots(
        len(languages),
        len(models),
        figsize=(12, 9),
        squeeze=False
    )

    for i, language in enumerate(languages):
        for j, model in enumerate(models):
            ax = axes[i, j]

            group = subset[
                (subset["language"] == language)
                & (subset["model"] == model)
            ]

            cm = pd.crosstab(
                group["vowel"],
                group["prediction"]
            ).reindex(
                index=vowels,
                columns=vowels,
                fill_value=0
            )

            cm = cm.div(
                cm.sum(axis=1).replace(0, np.nan),
                axis=0
            ).fillna(0).to_numpy()

            ax.imshow(
                cm,
                cmap="Blues",
                vmin=0,
                vmax=1
            )

            for r in range(len(vowels)):
                for c in range(len(vowels)):
                    ax.text(
                        c, r,
                        f"{cm[r, c]:.2f}",
                        ha="center",
                        va="center",
                        color="white" if cm[r, c] > 0.5
                        else "black"
                    )

            ax.set_xticks(range(len(vowels)), vowels)
            ax.set_yticks(range(len(vowels)), vowels)

            if i == 0:
                ax.set_title(model)

            if j == 0:
                ax.set_ylabel(
                    f"{language.capitalize()}\nTrue vowel"
                )

            if i == len(languages) - 1:
                ax.set_xlabel("Predicted vowel")

    fig.suptitle(
        f"Normalized confusion matrices: noise = {noise} Hz"
    )

    save_figure(
        fig,
        out / f"confusion_matrices_{noise}.png"
    )


def plots(data, metrics, pred, out):
    """Generate all experimental figures."""

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    plot_vowel_distributions(data, out)
    plot_priors(data, out)
    plot_noise_curves(metrics, out)

    available_noise = set(pred["noise"].unique())

    for noise in [0, 100, 400]:
        if noise in available_noise:
            plot_calibration(pred, out, noise)
            plot_confusion_matrices(pred, out, noise)

    print(f"Figures saved to {out}")
