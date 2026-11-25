
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lifelines import KaplanMeierFitter

from src import config as cfg
from src.preprocessing import prepare_data
from src.cox_ph import train_cox_ph, make_cox_dataframe
from src.models import DeepSurv, LSTMSurvival
from src.training import train_model, predict_risk
from src.evaluation import calculate_cindex


SEEDS = [42, 123, 2026, 7, 99]
OUTPUT_DIR = Path("results/ibs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def breslow_baseline(durations, events, log_risks):
    """Estimate baseline cumulative hazard from training patients."""
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)
    log_risks = np.asarray(log_risks, dtype=float).reshape(-1)

    event_times = np.sort(np.unique(durations[events == 1]))
    if len(event_times) == 0:
        raise ValueError("Training data has no observed events.")

    # Numerical stabilization: shift log risks and restore the
    # corresponding baseline hazard scale.
    shift = np.max(log_risks)
    relative_risks = np.exp(log_risks - shift)

    increments = []
    for t in event_times:
        deaths = np.sum((durations == t) & (events == 1))
        risk_set = np.sum(relative_risks[durations >= t])
        increments.append(deaths / risk_set)

    cumulative_hazard = np.cumsum(increments)

    return event_times, cumulative_hazard, shift


def neural_survival_probabilities(
    train, test, model, times, use_lstm=False
):
    train_risk = predict_risk(
        model, train, use_lstm=use_lstm
    ).reshape(-1)

    test_risk = predict_risk(
        model, test, use_lstm=use_lstm
    ).reshape(-1)

    event_times, cumulative_hazard, shift = breslow_baseline(
        train["durations"],
        train["events"],
        train_risk,
    )

    indices = np.searchsorted(
        event_times, times, side="right"
    ) - 1

    baseline = np.zeros(len(times))
    valid = indices >= 0
    baseline[valid] = cumulative_hazard[indices[valid]]

    survival = np.exp(
        -np.exp(test_risk - shift)[:, None]
        * baseline[None, :]
    )

    return survival, test_risk


def censoring_survival(train):
    """Fit censoring distribution using training patients only."""
    km = KaplanMeierFitter()
    km.fit(
        train["durations"],
        event_observed=1 - train["events"],
    )
    return km


def integrated_brier_score(train, test, survival, times):
    """
    IPCW Brier score integrated over the supplied time grid.

    G(t) is estimated using training data.
    G(T_i-) is used for observed events.
    """
    km = censoring_survival(train)

    durations = np.asarray(test["durations"], dtype=float)
    events = np.asarray(test["events"], dtype=int)

    censor_times = km.survival_function_.index.to_numpy()
    censor_values = (
        km.survival_function_.iloc[:, 0].to_numpy()
    )

    def G(t, left_limit=False):
        side = "left" if left_limit else "right"
        idx = np.searchsorted(
            censor_times, t, side=side
        ) - 1

        if idx < 0:
            return 1.0

        return float(censor_values[idx])

    scores = []

    for j, t in enumerate(times):
        weights = np.zeros(len(durations))
        targets = (durations > t).astype(float)

        for i, (duration, event) in enumerate(
            zip(durations, events)
        ):
            if duration > t:
                g = G(t)
                if g <= 1e-8:
                    raise ValueError(
                        "Censoring survival reached zero."
                    )
                weights[i] = 1.0 / g

            elif event == 1:
                g = G(duration, left_limit=True)
                if g <= 1e-8:
                    raise ValueError(
                        "Censoring survival reached zero."
                    )
                weights[i] = 1.0 / g

            # Censored before t: weight remains zero.

        error = (targets - survival[:, j]) ** 2
        scores.append(np.mean(weights * error))

    return float(
        np.trapezoid(scores, times)
        / (times[-1] - times[0])
    )


def choose_times(train, test):
    """
    Fixed IBS evaluation interval for all models and seeds.
    Times are measured from the one-year landmark.
    """
    lower = 2.0
    upper = 6.0

    km = censoring_survival(train)

    if float(km.predict(upper)) <= 0.05:
        raise ValueError(
            "Insufficient censoring survival at 6 years."
        )

    if np.max(train["durations"]) <= upper:
        raise ValueError(
            "Training follow-up does not cover 6 years."
        )

    if np.max(test["durations"]) <= upper:
        raise ValueError(
            "Test follow-up does not cover 6 years."
        )

    return np.linspace(lower, upper, 50)

def main():
    results = []

    for seed in SEEDS:
        print(f"\n{'=' * 55}", flush=True)
        print(f"IBS EXPERIMENT: SEED {seed}", flush=True)
        print("=" * 55, flush=True)

        cfg.SEED = seed
        data = prepare_data()

        train = data["train"]
        val = data["val"]
        test = data["test"]

        times = choose_times(train, test)
        print(
            f"IBS interval: {times[0]:.3f} "
            f"to {times[-1]:.3f} years",
            flush=True,
        )

        # Cox PH
        print("\nTraining Cox PH...", flush=True)
        cox, selected = train_cox_ph(train)

        test_df = make_cox_dataframe(test)
        cox_survival = (
            cox.predict_survival_function(
                test_df[selected], times=times
            ).to_numpy().T
        )

        cox_risk = (
            cox.predict_partial_hazard(
                test_df[selected]
            ).to_numpy().reshape(-1)
        )

        cox_ibs = integrated_brier_score(
            train, test, cox_survival, times
        )

        results.append({
            "Seed": seed,
            "Model": "Cox PH",
            "Test C-index": calculate_cindex(test, cox_risk),
            "IBS": cox_ibs,
            "IBS_start": times[0],
            "IBS_end": times[-1],
        })

        print(f"Cox PH IBS: {cox_ibs:.4f}", flush=True)

        # DeepSurv
        print("\nTraining DeepSurv...", flush=True)
        set_seed(seed)

        deep = DeepSurv(
            data["feature_count"],
            cfg.HIDDEN_SIZE,
            cfg.DROPOUT,
        )

        deep, _ = train_model(deep, train, val)

        deep_survival, deep_risk = (
            neural_survival_probabilities(
                train, test, deep, times
            )
        )

        deep_ibs = integrated_brier_score(
            train, test, deep_survival, times
        )

        results.append({
            "Seed": seed,
            "Model": "DeepSurv",
            "Test C-index": calculate_cindex(test, deep_risk),
            "IBS": deep_ibs,
            "IBS_start": times[0],
            "IBS_end": times[-1],
        })

        print(f"DeepSurv IBS: {deep_ibs:.4f}", flush=True)

        # LSTM-Survival
        print("\nTraining LSTM-Survival...", flush=True)
        set_seed(seed)

        lstm = LSTMSurvival(
            data["sequence_feature_count"],
            cfg.HIDDEN_SIZE,
            cfg.DROPOUT,
        )

        lstm, _ = train_model(
            lstm, train, val, use_lstm=True
        )

        lstm_survival, lstm_risk = (
            neural_survival_probabilities(
                train, test, lstm, times,
                use_lstm=True,
            )
        )

        lstm_ibs = integrated_brier_score(
            train, test, lstm_survival, times
        )

        results.append({
            "Seed": seed,
            "Model": "LSTM-Survival",
            "Test C-index": calculate_cindex(test, lstm_risk),
            "IBS": lstm_ibs,
            "IBS_start": times[0],
            "IBS_end": times[-1],
        })

        print(f"LSTM IBS: {lstm_ibs:.4f}", flush=True)

        # Save after every seed to preserve progress.
        pd.DataFrame(results).to_csv(
            OUTPUT_DIR / "ibs_all_seeds.csv",
            index=False,
        )

    df = pd.DataFrame(results)

    summary = (
        df.groupby("Model")
        .agg(
            Mean_Cindex=("Test C-index", "mean"),
            Std_Cindex=("Test C-index", "std"),
            Mean_IBS=("IBS", "mean"),
            Std_IBS=("IBS", "std"),
        )
        .reset_index()
        .sort_values("Mean_IBS")
    )

    summary.to_csv(
        OUTPUT_DIR / "ibs_summary.csv",
        index=False,
    )

    print("\nFINAL IBS RESULTS")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
