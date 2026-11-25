
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import config as cfg
from src.preprocessing import prepare_data
from src.models import LSTMSurvival
from src.training import train_model, predict_risk
from src.evaluation import calculate_cindex


SEEDS = [42, 123, 2026, 7, 99]

EXPERIMENTS = [
    "Full history",
    "Latest visit",
    "Shuffled history",
    "No timestamps",
]

OUTPUT = Path("results/temporal_ablation")
OUTPUT.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def transform_split(split, experiment, seed):
    """
    Return a copy of a split with transformed LSTM sequences.
    Never modify the original split.
    """
    result = copy.copy(split)
    sequences = []

    for patient_id, sequence in zip(
        split["ids"], split["sequences"]
    ):
        sequence = np.array(sequence, copy=True)

        if experiment == "Latest visit":
            sequence = sequence[-1:, :]

        elif experiment == "Shuffled history":
            # Deterministic permutation for each patient.
            # Keep each clinical visit and its timestamp together.
            rng = np.random.default_rng(
                np.random.SeedSequence([
                    seed,
                    int(patient_id),
                    13579,
                ])
            )
            order = rng.permutation(len(sequence))
            sequence = sequence[order]

        elif experiment == "No timestamps":
            # Last feature is normalized visit time.
            sequence = sequence[:, :-1]

        elif experiment == "Full history":
            pass

        else:
            raise ValueError(
                f"Unknown experiment: {experiment}"
            )

        sequences.append(
            np.ascontiguousarray(
                sequence, dtype=np.float32
            )
        )

    result["sequences"] = sequences
    return result


def run_experiment(data, seed, experiment):
    train = transform_split(
        data["train"], experiment, seed
    )
    val = transform_split(
        data["val"], experiment, seed
    )
    test = transform_split(
        data["test"], experiment, seed
    )

    input_dim = train["sequences"][0].shape[1]

    # Reset initialization and dropout randomness
    # for a reproducible comparison.
    set_seed(seed)

    model = LSTMSurvival(
        input_dim,
        cfg.HIDDEN_SIZE,
        cfg.DROPOUT,
    )

    model, history = train_model(
        model,
        train,
        val,
        use_lstm=True,
    )

    val_risk = predict_risk(
        model, val, use_lstm=True
    )

    test_risk = predict_risk(
        model, test, use_lstm=True
    )

    val_cindex = calculate_cindex(
        val, val_risk
    )

    test_cindex = calculate_cindex(
        test, test_risk
    )

    print(
        f"{experiment} | Seed {seed} | "
        f"Validation: {val_cindex:.4f} | "
        f"Test: {test_cindex:.4f}",
        flush=True,
    )

    return {
        "Seed": seed,
        "Experiment": experiment,
        "Validation_Cindex": val_cindex,
        "Test_Cindex": test_cindex,
        "Epochs": len(history["train_loss"]),
    }


def main():
    results = []

    for seed in SEEDS:
        print("\n" + "=" * 60)
        print(f"TEMPORAL ABLATION — SEED {seed}")
        print("=" * 60, flush=True)

        cfg.SEED = seed
        set_seed(seed)

        data = prepare_data()

        for experiment in EXPERIMENTS:
            print(
                f"\nRunning: {experiment}",
                flush=True,
            )

            row = run_experiment(
                data, seed, experiment
            )

            results.append(row)

            # Save progress after every run.
            pd.DataFrame(results).to_csv(
                OUTPUT / "temporal_results.csv",
                index=False,
            )

    df = pd.DataFrame(results)

    summary = (
        df.groupby("Experiment")
        .agg(
            Mean_Cindex=("Test_Cindex", "mean"),
            Std_Cindex=("Test_Cindex", "std"),
            Mean_Validation_Cindex=(
                "Validation_Cindex", "mean"
            ),
        )
        .reset_index()
        .sort_values(
            "Mean_Cindex", ascending=False
        )
    )

    summary.to_csv(
        OUTPUT / "temporal_summary.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("FINAL TEMPORAL ABLATION RESULTS")
    print("=" * 60)
    print(summary.to_string(index=False))

    # Paired comparisons against full history
    pivot = df.pivot(
        index="Seed",
        columns="Experiment",
        values="Test_Cindex",
    )

    differences = pd.DataFrame({
        "Full_minus_latest":
            pivot["Full history"] - pivot["Latest visit"],
        "Full_minus_shuffled":
            pivot["Full history"] - pivot["Shuffled history"],
        "Full_minus_no_timestamps":
            pivot["Full history"] - pivot["No timestamps"],
    })

    differences.to_csv(
        OUTPUT / "paired_differences.csv"
    )

    print("\nPAIRED C-INDEX DIFFERENCES")
    print(differences.to_string())
    print("\nMean differences:")
    print(differences.mean().to_string())

    print(f"\nResults saved to: {OUTPUT}")


if __name__ == "__main__":
    main()

