
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==================================================
# Paths
# ==================================================

TEMPORAL_DIR = Path("results/temporal_ablation")
HISTORY_DIR = Path("results/history_length")
OUTPUT = Path("results/extended_figures")

OUTPUT.mkdir(parents=True, exist_ok=True)


# ==================================================
# Plot settings
# ==================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def save_figure(fig, name):

    fig.savefig(
        OUTPUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT / f"{name}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {name}.png and {name}.pdf")


# ==================================================
# Figure 1: Temporal information ablation
# ==================================================

def plot_temporal_ablation():

    df = pd.read_csv(
        TEMPORAL_DIR / "temporal_summary.csv"
    )

    order = [
        "Full history",
        "Latest visit",
        "Shuffled history",
        "No timestamps",
    ]

    df = df.set_index("Experiment").loc[order]

    means = df["Mean_Cindex"].to_numpy()
    stds = df["Std_Cindex"].to_numpy()

    labels = [
        "Full\nhistory",
        "Latest\nvisit",
        "Shuffled\nhistory",
        "No\ntimestamps",
    ]

    colors = [
        "#59A14F",
        "#76B7B2",
        "#4C78A8",
        "#F28E2B",
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        labels,
        means,
        yerr=stds,
        capsize=6,
        color=colors,
        width=0.60,
        alpha=0.90,
        error_kw={
            "elinewidth": 1.5,
            "capthick": 1.5,
        },
    )

    for bar, mean, std in zip(bars, means, stds):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + std + 0.015,
            f"{mean:.4f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_title(
        "Effect of Temporal Information on LSTM-Survival",
        pad=16,
    )

    ax.set_ylabel("Mean Test C-index")
    ax.set_xlabel("LSTM Input Configuration")

    ax.set_ylim(0, 1.0)

    ax.axhline(
        0.5,
        color="gray",
        linestyle="--",
        linewidth=1,
        alpha=0.7,
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.text(
        0.5,
        0.01,
        "Error bars represent ±1 standard deviation "
        "across five random seeds.",
        ha="center",
        fontsize=10,
        color="dimgray",
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])

    save_figure(fig, "temporal_ablation")


# ==================================================
# Figure 2: Paired differences by history length
# ==================================================

def plot_paired_differences():

    history = pd.read_csv(
        HISTORY_DIR / "paired_differences.csv"
    )

    temporal = pd.read_csv(
        TEMPORAL_DIR / "paired_differences.csv"
    )

    groups = []

    for visits in [1, 2, 3]:

        values = history.loc[
            history["Visits"] == visits,
            "Full_minus_latest",
        ].dropna().to_numpy()

        groups.append(values)

    overall = temporal[
        "Full_minus_latest"
    ].dropna().to_numpy()

    groups.append(overall)

    labels = [
        "1 visit",
        "2 visits",
        "3 visits",
        "Overall",
    ]

    means = np.array([
        np.mean(values) if len(values) else np.nan
        for values in groups
    ])

    stds = np.array([
        np.std(values, ddof=1)
        if len(values) > 1 else np.nan
        for values in groups
    ])

    positions = np.arange(len(labels))

    colors = [
        "#59A14F" if mean >= 0 else "#E15759"
        for mean in means
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        positions,
        means,
        height=0.50,
        color=colors,
        alpha=0.75,
    )

    # Show individual paired differences.
    for i, values in enumerate(groups):

        jitter = np.linspace(
            -0.14, 0.14, len(values)
        )

        ax.scatter(
            values,
            i + jitter,
            color="#333333",
            s=30,
            alpha=0.75,
            zorder=4,
        )

        if np.isfinite(stds[i]):

            ax.errorbar(
                means[i],
                i,
                xerr=stds[i],
                fmt="D",
                color="black",
                markersize=5,
                capsize=5,
                linewidth=1.5,
                zorder=5,
            )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1.2,
    )

    # Determine axis limits from observed differences.
    limits = [0.0]

    for values, mean, std in zip(
        groups, means, stds
    ):

        limits.extend(values.tolist())

        if np.isfinite(std):
            limits.extend([
                mean - std,
                mean + std,
            ])

    max_abs = max(abs(v) for v in limits)
    axis_limit = max(0.05, max_abs * 1.35)

    ax.set_xlim(-axis_limit, axis_limit)

    # Display mean differences and valid seed counts.
    for i, (mean, values) in enumerate(
        zip(means, groups)
    ):

        ax.text(
            1.03,
            i,
            f"{mean:+.4f} (n={len(values)})",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=10,
            fontweight="bold",
            clip_on=False,
        )

    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlabel(
        "C-index Difference (Full History − Latest Visit)"
    )

    ax.set_title(
        "Predictive Benefit of Longitudinal Clinical History",
        pad=16,
    )

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    fig.text(
        0.5,
        0.055,
        "Positive differences favor full-history LSTM.",
        ha="center",
        fontsize=10,
        color="dimgray",
    )

    fig.text(
        0.5,
        0.015,
        "Dots: individual seeds; diamonds: means; "
        "error bars: ±1 standard deviation.",
        ha="center",
        fontsize=10,
        color="dimgray",
    )

    fig.tight_layout(rect=[0, 0.10, 0.83, 1])

    save_figure(fig, "paired_differences")


# ==================================================
# Statistical uncertainty summary
# ==================================================

def summarize_differences(values, analysis, comparison, group):

    values = pd.Series(values).dropna().to_numpy(
        dtype=float
    )

    n = len(values)

    if n == 0:
        return None

    mean = np.mean(values)

    std = (
        np.std(values, ddof=1)
        if n > 1 else np.nan
    )

    median = np.median(values)

    wins = int(np.sum(values > 1e-10))
    losses = int(np.sum(values < -1e-10))
    ties = n - wins - losses

    return {
        "Analysis": analysis,
        "Comparison": comparison,
        "Group": group,
        "Valid_Seeds": n,
        "Mean_Difference": mean,
        "Std_Difference": std,
        "Median_Difference": median,
        "Min_Difference": np.min(values),
        "Max_Difference": np.max(values),
        "Wins": wins,
        "Losses": losses,
        "Ties": ties,
        "Win_Rate": wins / n,
    }


def generate_statistical_summary():

    temporal = pd.read_csv(
        TEMPORAL_DIR / "paired_differences.csv"
    )

    history = pd.read_csv(
        HISTORY_DIR / "paired_differences.csv"
    )

    rows = []

    # ----------------------------------------------
    # Temporal ablation comparisons
    # ----------------------------------------------

    temporal_comparisons = {
        "Full_minus_latest":
            "Full history vs Latest visit",

        "Full_minus_shuffled":
            "Full history vs Shuffled history",

        "Full_minus_no_timestamps":
            "Full history vs No timestamps",
    }

    for column, label in temporal_comparisons.items():

        row = summarize_differences(
            temporal[column],
            "Temporal ablation",
            label,
            "Overall",
        )

        if row is not None:
            rows.append(row)

    # ----------------------------------------------
    # History-length subgroup comparisons
    # ----------------------------------------------

    history_comparisons = {
        "Full_minus_latest":
            "Full LSTM vs Latest LSTM",

        "Full_minus_cox":
            "Full LSTM vs Cox PH",

        "Full_minus_deepsurv":
            "Full LSTM vs DeepSurv",
    }

    for visits in [1, 2, 3]:

        subset = history[
            history["Visits"] == visits
        ]

        for column, label in history_comparisons.items():

            row = summarize_differences(
                subset[column],
                "History-length analysis",
                label,
                f"{visits} visit(s)",
            )

            if row is not None:
                rows.append(row)

    # ----------------------------------------------
    # Save summary
    # ----------------------------------------------

    summary = pd.DataFrame(rows)

    summary.to_csv(
        OUTPUT / "statistical_summary.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("STATISTICAL UNCERTAINTY SUMMARY")
    print("=" * 75)

    display_columns = [
        "Comparison",
        "Group",
        "Valid_Seeds",
        "Mean_Difference",
        "Std_Difference",
        "Wins",
        "Losses",
        "Ties",
    ]

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nNote: These are descriptive statistics. "
        "Repeated train/test splits may overlap, "
        "so seeds are not independent statistical samples."
    )

    print("\nSaved: statistical_summary.csv")


# ==================================================
# Main
# ==================================================

def main():

    print("=" * 65)
    print("GENERATING EXTENDED FINAL PROJECT FIGURES")
    print("=" * 65)

    plot_temporal_ablation()

    plot_paired_differences()

    generate_statistical_summary()

    print("\n" + "=" * 65)
    print("ALL FIGURES AND STATISTICS GENERATED")
    print("=" * 65)

    print(f"\nOutput directory: {OUTPUT}")


if __name__ == "__main__":
    main()

