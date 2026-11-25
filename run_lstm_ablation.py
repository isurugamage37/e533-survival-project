
import random

import numpy as np
import pandas as pd
import torch

from src import config as cfg
from src.preprocessing import prepare_data
from src.lstm_survival import run_lstm


SEEDS = [42, 123, 2026, 7, 99]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def latest_visit_only(split):
    """Keep only the latest observation for each patient."""
    new_split = split.copy()

    new_split["sequences"] = [
        sequence[-1:].copy()
        for sequence in split["sequences"]
    ]

    return new_split


def main():
    output_dir = cfg.RESULTS_DIR / "ablation"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for seed in SEEDS:
        print(f"\n{'=' * 55}")
        print(f"LSTM ABLATION: SEED {seed}")
        print("=" * 55)

        cfg.SEED = seed

        data = prepare_data()

        for experiment in ["Full history", "Latest visit"]:
            print(f"\nExperiment: {experiment}")

            # Reset initialization for a fair comparison.
            set_seed(seed)

            if experiment == "Full history":
                train = data["train"]
                val = data["val"]
                test = data["test"]
            else:
                train = latest_visit_only(data["train"])
                val = latest_visit_only(data["val"])
                test = latest_visit_only(data["test"])

            result = run_lstm(
                train,
                val,
                test,
                data["sequence_feature_count"]
            )

            all_results.append({
                "Seed": seed,
                "Experiment": experiment,
                "Validation C-index": result["Validation C-index"],
                "Test C-index": result["Test C-index"],
            })

            # Preserve each experiment's checkpoint and plot.
            suffix = (
                f"{seed}_"
                + experiment.lower().replace(" ", "_")
            )

            checkpoint = cfg.RESULTS_DIR / "lstm_survival.pt"
            training_plot = (
                cfg.RESULTS_DIR / "lstm_survival_training.png"
            )

            if checkpoint.exists():
                checkpoint.rename(
                    output_dir / f"lstm_{suffix}.pt"
                )

            if training_plot.exists():
                training_plot.rename(
                    output_dir / f"lstm_{suffix}_training.png"
                )

    df = pd.DataFrame(all_results)

    df.to_csv(
        output_dir / "ablation_results.csv",
        index=False
    )

    summary = (
        df.groupby("Experiment")
        .agg(
            Mean_Cindex=("Test C-index", "mean"),
            Std_Cindex=("Test C-index", "std"),
            Mean_Validation_Cindex=(
                "Validation C-index", "mean"
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        output_dir / "ablation_summary.csv",
        index=False
    )

    print("\nFINAL LSTM ABLATION RESULTS")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
