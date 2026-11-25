
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path("results")
OUTPUT = RESULTS / "final_figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "Cox PH": "#64748b",
    "DeepSurv": "#3b82f6",
    "LSTM-Survival": "#16a34a",
}

ORDER = ["Cox PH", "DeepSurv", "LSTM-Survival"]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})


def save_figure(name):
    plt.tight_layout()
    plt.savefig(OUTPUT / f"{name}.png", bbox_inches="tight")
    plt.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved: {name}.png and {name}.pdf")


def plot_metric(summary, mean_col, std_col, ylabel,
                title, filename, ylim=None):
    data = summary.set_index("Model").loc[ORDER]

    means = data[mean_col].to_numpy()
    stds = data[std_col].to_numpy()
    colors = [COLORS[m] for m in ORDER]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ORDER, means,
        yerr=stds,
        capsize=6,
        color=colors,
        edgecolor="white",
        width=0.6,
        error_kw={"elinewidth": 1.5},
    )

    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + std + 0.008,
            f"{mean:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    if ylim is not None:
        ax.set_ylim(*ylim)

    save_figure(filename)


def plot_seed_comparison(df):
    fig, ax = plt.subplots(figsize=(9, 5))

    for model in ORDER:
        subset = (
            df[df["Model"] == model]
            .sort_values("Seed")
        )

        ax.plot(
            subset["Seed"].astype(str),
            subset["Test C-index"],
            marker="o",
            linewidth=2,
            label=model,
            color=COLORS[model],
        )

    ax.set_xlabel("Random seed")
    ax.set_ylabel("Test C-index")
    ax.set_title("Test C-index Across Five Random Seeds")
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure("cindex_across_seeds")


def plot_ablation():
    path = RESULTS / "ablation" / "ablation_summary.csv"

    if not path.exists():
        print(
            "Ablation summary not found at:",
            path,
            "\nSkipping ablation figure."
        )
        return

    df = pd.read_csv(path)
    print("\nAblation columns:", df.columns.tolist())

    required = {
        "Experiment", "Mean_Cindex", "Std_Cindex"
    }

    if not required.issubset(df.columns):
        print("Ablation CSV has different columns.")
        print("Skipping ablation figure.")
        return

    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.bar(
        df["Experiment"],
        df["Mean_Cindex"],
        yerr=df["Std_Cindex"],
        capsize=6,
        color=["#16a34a", "#94a3b8"][:len(df)],
        width=0.55,
    )

    for bar, mean, std in zip(
        bars, df["Mean_Cindex"], df["Std_Cindex"]
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + std + 0.012,
            f"{mean:.4f}",
            ha="center",
        )

    ax.set_ylabel("Mean test C-index")
    ax.set_title("LSTM Longitudinal History Ablation")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure("lstm_ablation")


def main():
    summary = pd.read_csv(
        RESULTS / "ibs" / "ibs_summary.csv"
    )

    all_seeds = pd.read_csv(
        RESULTS / "ibs" / "ibs_all_seeds.csv"
    )

    print("Loaded final IBS results:")
    print(summary.to_string(index=False))

    plot_metric(
        summary,
        "Mean_Cindex",
        "Std_Cindex",
        "Mean test C-index",
        "Survival Model Discrimination",
        "cindex_comparison",
        ylim=(0, 1),
    )

    plot_metric(
        summary,
        "Mean_IBS",
        "Std_IBS",
        "Integrated Brier Score",
        "Survival Probability Prediction (2-6 Years)",
        "ibs_comparison",
        ylim=(0, 0.15),
    )

    plot_seed_comparison(all_seeds)
    plot_ablation()

    print("\nAll available figures generated.")


if __name__ == "__main__":
    main()
