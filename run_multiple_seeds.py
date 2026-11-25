
import random

import numpy as np
import pandas as pd
import torch

from src import config as cfg
from src.preprocessing import prepare_data
from src.cox_ph import run_cox
from src.deepsurv import run_deepsurv
from src.lstm_survival import run_lstm


SEEDS = [42, 123, 2026, 7, 99]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    cfg.RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    all_results = []

    for seed in SEEDS:
        print("\\n" + "=" * 55)
        print(f"RUNNING EXPERIMENT WITH SEED {seed}")
        print("=" * 55)

        # Controls patient splitting in preprocessing.
        cfg.SEED = seed

        # Controls model initialization and dropout.
        set_seed(seed)

        data = prepare_data()

        train = data["train"]
        val = data["val"]
        test = data["test"]

        results = [
            run_cox(train, val, test),
            run_deepsurv(
                train, val, test,
                data["feature_count"]
            ),
            run_lstm(
                train, val, test,
                data["sequence_feature_count"]
            ),
        ]

        for result in results:
            all_results.append({
                "Seed": seed,
                **result,
            })

    # Save results for each seed.
    df = pd.DataFrame(all_results)

    df.to_csv(
        cfg.RESULTS_DIR / "all_seeds.csv",
        index=False,
    )

    # Calculate mean and standard deviation.
    summary = (
        df.groupby("Model")
        .agg(
            Mean_Cindex=("Test C-index", "mean"),
            Std_Cindex=("Test C-index", "std"),
            Mean_Validation_Cindex=(
                "Validation C-index", "mean"
            ),
        )
        .reset_index()
        .sort_values(
            "Mean_Cindex", ascending=False
        )
    )

    summary.to_csv(
        cfg.RESULTS_DIR / "seed_summary.csv",
        index=False,
    )

    print("\\n" + "=" * 55)
    print("FINAL RESULTS: FIVE RANDOM SEEDS")
    print("=" * 55)

    print(summary.to_string(index=False))

    print("\\nSaved:")
    print("results/all_seeds.csv")
    print("results/seed_summary.csv")


if __name__ == "__main__":
    main()
