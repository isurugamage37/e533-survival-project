import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines.utils import concordance_index
from . import config as cfg


def calculate_cindex(split, risk_scores):
    # lifelines expects larger predicted values to mean longer survival.
    return concordance_index(
        split["durations"], -np.asarray(risk_scores), split["events"]
    )


def save_results(results):
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results).sort_values("Test C-index", ascending=False)
    path = cfg.RESULTS_DIR / "comparison.csv"
    df.to_csv(path, index=False)
    print("\nMODEL COMPARISON")
    print(df.to_string(index=False))
    print(f"\nSaved: {path}")
    return df


def plot_comparison(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(df["Model"], df["Test C-index"])
    ax.set_ylabel("Test C-index")
    ax.set_title("Survival Model Comparison")
    ax.set_ylim(0, 1)
    for i, score in enumerate(df["Test C-index"]):
        ax.text(i, min(score + 0.02, 0.98), f"{score:.3f}", ha="center")
    fig.tight_layout()
    fig.savefig(cfg.RESULTS_DIR / "comparison.png", dpi=200)
    plt.close(fig)


def plot_training(history, name):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["train_loss"], label="Training loss")
    ax.plot(history["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cox loss")
    ax.set_title(f"{name} Training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.RESULTS_DIR / f"{name}_training.png", dpi=200)
    plt.close(fig)
