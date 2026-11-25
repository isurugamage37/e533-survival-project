
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from lifelines.utils import concordance_index

from src import config as cfg
from src.preprocessing import prepare_data
from src.models import DeepSurv, LSTMSurvival
from src.training import train_model, predict_risk
from src.evaluation import calculate_cindex
from src.cox_ph import train_cox_ph, make_cox_dataframe


SEEDS = [42, 123, 2026, 7, 99]

MODELS = [
    "Cox PH",
    "DeepSurv",
    "LSTM - Latest visit",
    "LSTM - Full history",
]

OUTPUT = Path("results/history_length")
OUTPUT.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def latest_visit_only(split):
    """Keep only the latest visit for each patient."""
    new_split = split.copy()

    new_split["sequences"] = [
        sequence[-1:].copy()
        for sequence in split["sequences"]
    ]

    return new_split


def safe_cindex(durations, events, risks):
    """
    Calculate C-index safely.

    Return NaN if the subgroup has no comparable pairs.
    Higher risk corresponds to shorter survival.
    """
    if len(durations) < 2 or np.sum(events) == 0:
        return np.nan

    try:
        return float(
            concordance_index(
                durations,
                -np.asarray(risks).reshape(-1),
                events,
            )
        )
    except ZeroDivisionError:
        return np.nan


def train_and_predict(data, model_name, seed):
    """Train one model and return held-out test risk scores."""

    train = data["train"]
    val = data["val"]
    test = data["test"]

    set_seed(seed)

    # ------------------------------------------
    # Cox Proportional Hazards
    # ------------------------------------------
    if model_name == "Cox PH":

        model, selected_features = train_cox_ph(train)

        test_df = make_cox_dataframe(test)

        risks = model.predict_partial_hazard(
            test_df[selected_features]
        ).to_numpy()

    # ------------------------------------------
    # DeepSurv
    # ------------------------------------------
    elif model_name == "DeepSurv":

        model = DeepSurv(
            data["feature_count"],
            cfg.HIDDEN_SIZE,
            cfg.DROPOUT,
        )

        model, history = train_model(
            model,
            train,
            val,
            use_lstm=False,
        )

        risks = predict_risk(
            model,
            test,
            use_lstm=False,
        )

    # ------------------------------------------
    # LSTM - Latest visit
    # ------------------------------------------
    elif model_name == "LSTM - Latest visit":

        train = latest_visit_only(train)
        val = latest_visit_only(val)
        test = latest_visit_only(test)

        model = LSTMSurvival(
            data["sequence_feature_count"],
            cfg.HIDDEN_SIZE,
            cfg.DROPOUT,
        )

        model, history = train_model(
            model,
            train,
            val,
            use_lstm=True,
        )

        risks = predict_risk(
            model,
            test,
            use_lstm=True,
        )

    # ------------------------------------------
    # LSTM - Full history
    # ------------------------------------------
    elif model_name == "LSTM - Full history":

        model = LSTMSurvival(
            data["sequence_feature_count"],
            cfg.HIDDEN_SIZE,
            cfg.DROPOUT,
        )

        model, history = train_model(
            model,
            train,
            val,
            use_lstm=True,
        )

        risks = predict_risk(
            model,
            test,
            use_lstm=True,
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    if torch.is_tensor(risks):
        risks = risks.detach().cpu().numpy()

    risks = np.asarray(risks).reshape(-1)

    if len(risks) != len(test["ids"]):
        raise ValueError("Prediction count does not match test patients.")

    if not np.isfinite(risks).all():
        raise ValueError("Non-finite risk predictions detected.")

    return risks


def evaluate_subgroups(test, risks, model_name, seed):
    """Evaluate performance separately by original visit count."""

    # Always use original full-history sequences.
    visit_counts = np.array([
        len(sequence)
        for sequence in test["sequences"]
    ])

    durations = test["durations"]
    events = test["events"]

    rows = []

    for n_visits in sorted(np.unique(visit_counts)):

        mask = visit_counts == n_visits

        subgroup_durations = durations[mask]
        subgroup_events = events[mask]
        subgroup_risks = risks[mask]

        cindex = safe_cindex(
            subgroup_durations,
            subgroup_events,
            subgroup_risks,
        )

        rows.append({
            "Seed": seed,
            "Model": model_name,
            "Visits": int(n_visits),
            "Patients": int(mask.sum()),
            "Events": int(subgroup_events.sum()),
            "Censored": int(
                len(subgroup_events) - subgroup_events.sum()
            ),
            "Cindex": cindex,
        })

        print(
            f"  Visits={n_visits} | "
            f"Patients={mask.sum()} | "
            f"Events={subgroup_events.sum()} | "
            f"C-index={cindex:.4f}"
        )

    return rows


def generate_figure(summary):

    visit_groups = sorted(summary["Visits"].unique())
    x = np.arange(len(visit_groups))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11, 6))

    colors = [
        "#4C78A8",
        "#F58518",
        "#72B7B2",
        "#54A24B",
    ]

    for i, model_name in enumerate(MODELS):

        subset = (
            summary[summary["Model"] == model_name]
            .set_index("Visits")
            .reindex(visit_groups)
        )

        means = subset["Mean_Cindex"].to_numpy()
        stds = subset["Std_Cindex"].to_numpy()

        # No SD is available if only one seed is valid.
        plot_stds = np.nan_to_num(stds, nan=0.0)

        positions = x + (i - 1.5) * width

        bars = ax.bar(
            positions,
            means,
            width,
            yerr=plot_stds,
            capsize=4,
            label=model_name,
            color=colors[i],
            alpha=0.9,
        )

        for bar, mean, std in zip(
            bars, means, plot_stds
        ):
            if np.isfinite(mean):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    mean + std + 0.012,
                    f"{mean:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([
        f"{n} visit" if n == 1 else f"{n} visits"
        for n in visit_groups
    ])

    ax.set_xlabel("Number of Clinical Visits")
    ax.set_ylabel("Mean Test C-index")
    ax.set_title(
        "Survival Model Performance by Clinical History Length"
    )

    ax.set_ylim(0, 1.18)

    ax.axhline(
        0.5,
        color="gray",
        linestyle="--",
        linewidth=1,
        alpha=0.6,
    )

    ax.legend(loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "history_length_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT / "history_length_comparison.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def main():

    subgroup_results = []
    patient_predictions = []
    overall_results = []

    for seed in SEEDS:

        print("\n" + "=" * 65)
        print(f"HISTORY-LENGTH ANALYSIS: SEED {seed}")
        print("=" * 65)

        cfg.SEED = seed
        set_seed(seed)

        data = prepare_data()
        test = data["test"]

        visit_counts = np.array([
            len(sequence)
            for sequence in test["sequences"]
        ])

        for model_name in MODELS:

            print(f"\nTraining: {model_name}")

            risks = train_and_predict(
                data,
                model_name,
                seed,
            )

            overall_cindex = calculate_cindex(
                test,
                risks,
            )

            print(
                f"Overall test C-index: "
                f"{overall_cindex:.4f}"
            )

            overall_results.append({
                "Seed": seed,
                "Model": model_name,
                "Test_Cindex": overall_cindex,
            })

            # Evaluate each visit-count subgroup.
            rows = evaluate_subgroups(
                test,
                risks,
                model_name,
                seed,
            )

            subgroup_results.extend(rows)

            # Save individual held-out predictions.
            for i, patient_id in enumerate(test["ids"]):

                patient_predictions.append({
                    "Seed": seed,
                    "Model": model_name,
                    "Patient_ID": patient_id,
                    "Visits": int(visit_counts[i]),
                    "Duration": float(test["durations"][i]),
                    "Event": int(test["events"][i]),
                    "Risk": float(risks[i]),
                })

            # Save progress after every model.
            pd.DataFrame(subgroup_results).to_csv(
                OUTPUT / "subgroup_results.csv",
                index=False,
            )

            pd.DataFrame(patient_predictions).to_csv(
                OUTPUT / "patient_predictions.csv",
                index=False,
            )

            pd.DataFrame(overall_results).to_csv(
                OUTPUT / "overall_results.csv",
                index=False,
            )

    # ------------------------------------------
    # Summarize subgroup performance
    # ------------------------------------------
    df = pd.DataFrame(subgroup_results)

    summary = (
        df.groupby(["Visits", "Model"])
        .agg(
            Mean_Cindex=("Cindex", "mean"),
            Std_Cindex=("Cindex", "std"),
            Valid_Seeds=("Cindex", "count"),
            Mean_Patients=("Patients", "mean"),
            Mean_Events=("Events", "mean"),
            Min_Patients=("Patients", "min"),
            Max_Patients=("Patients", "max"),
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT / "subgroup_summary.csv",
        index=False,
    )

    # ------------------------------------------
    # Paired comparisons within each subgroup
    # ------------------------------------------
    pivot = df.pivot(
        index=["Seed", "Visits"],
        columns="Model",
        values="Cindex",
    )

    paired = pd.DataFrame({
        "Full_minus_latest":
            pivot["LSTM - Full history"]
            - pivot["LSTM - Latest visit"],

        "Full_minus_cox":
            pivot["LSTM - Full history"]
            - pivot["Cox PH"],

        "Full_minus_deepsurv":
            pivot["LSTM - Full history"]
            - pivot["DeepSurv"],
    }).reset_index()

    paired.to_csv(
        OUTPUT / "paired_differences.csv",
        index=False,
    )

    paired_summary = (
        paired.groupby("Visits")[
            [
                "Full_minus_latest",
                "Full_minus_cox",
                "Full_minus_deepsurv",
            ]
        ]
        .agg(["mean", "std", "count"])
    )

    paired_summary.columns = [
        f"{name}_{stat}"
        for name, stat in paired_summary.columns
    ]

    paired_summary = paired_summary.reset_index()

    paired_summary.to_csv(
        OUTPUT / "paired_summary.csv",
        index=False,
    )

    # ------------------------------------------
    # Overall performance consistency check
    # ------------------------------------------
    overall_summary = (
        pd.DataFrame(overall_results)
        .groupby("Model")
        .agg(
            Mean_Cindex=("Test_Cindex", "mean"),
            Std_Cindex=("Test_Cindex", "std"),
        )
        .reset_index()
    )

    overall_summary.to_csv(
        OUTPUT / "overall_summary.csv",
        index=False,
    )

    generate_figure(summary)

    print("\n" + "=" * 65)
    print("OVERALL MODEL PERFORMANCE")
    print("=" * 65)
    print(overall_summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("HISTORY-LENGTH SUBGROUP RESULTS")
    print("=" * 65)
    print(summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("PAIRED DIFFERENCES")
    print("=" * 65)
    print(paired_summary.to_string(index=False))

    print(f"\nAll results saved to: {OUTPUT}")


if __name__ == "__main__":
    main()

