
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as cfg
from src.preprocessing import prepare_data
from src.cox_ph import train_cox_ph, make_cox_dataframe
from src.models import DeepSurv, LSTMSurvival
from src.training import train_model, predict_risk

from run_ibs import (
    set_seed,
    breslow_baseline,
)

OUTPUT = Path("results/single_patient")
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
PATIENT_INDEX = 0
TIMES = np.linspace(0, 6, 121)
REPORT_TIMES = [2.0, 4.0, 6.0]


def neural_survival(model, train, patient, times, use_lstm=False):
    train_risks = predict_risk(
        model, train, use_lstm=use_lstm
    ).reshape(-1)

    patient_risk = predict_risk(
        model, patient, use_lstm=use_lstm
    ).reshape(-1)[0]

    event_times, cumulative_hazard, shift = breslow_baseline(
        train["durations"],
        train["events"],
        train_risks,
    )

    indices = np.searchsorted(
        event_times, times, side="right"
    ) - 1

    baseline = np.zeros(len(times))
    valid = indices >= 0
    baseline[valid] = cumulative_hazard[indices[valid]]

    return np.exp(
        -baseline * np.exp(patient_risk - shift)
    )


def select_patient(test, index):
    return {
        "ids": test["ids"][index:index + 1],
        "x": test["x"][index:index + 1],
        "sequences": [test["sequences"][index]],
        "durations": test["durations"][index:index + 1],
        "events": test["events"][index:index + 1],
    }


def main():
    cfg.SEED = SEED
    set_seed(SEED)

    data = prepare_data()
    train = data["train"]
    val = data["val"]
    test = data["test"]

    patient = select_patient(test, PATIENT_INDEX)

    patient_id = patient["ids"][0]
    duration = float(patient["durations"][0])
    event = int(patient["events"][0])
    visits = len(patient["sequences"][0])

    print("\nSELECTED TEST PATIENT")
    print(f"Patient ID: {patient_id}")
    print(f"Number of clinical visits: {visits}")
    print(f"Follow-up after landmark: {duration:.2f} years")
    print(f"Observed death event: {event}")

    # 1. Cox PH
    print("\nTraining Cox PH...")
    cox, selected = train_cox_ph(train)

    patient_df = make_cox_dataframe(patient)

    cox_survival = (
        cox.predict_survival_function(
            patient_df[selected],
            times=TIMES,
        )
        .to_numpy()
        .reshape(-1)
    )

    # 2. DeepSurv
    print("\nTraining DeepSurv...")
    set_seed(SEED)

    deep = DeepSurv(
        data["feature_count"],
        cfg.HIDDEN_SIZE,
        cfg.DROPOUT,
    )

    deep, _ = train_model(deep, train, val)

    deep_survival = neural_survival(
        deep, train, patient, TIMES
    )

    # 3. LSTM
    print("\nTraining LSTM-Survival...")
    set_seed(SEED)

    lstm = LSTMSurvival(
        data["sequence_feature_count"],
        cfg.HIDDEN_SIZE,
        cfg.DROPOUT,
    )

    lstm, _ = train_model(
        lstm, train, val, use_lstm=True
    )

    lstm_survival = neural_survival(
        lstm, train, patient, TIMES,
        use_lstm=True,
    )

    # Save complete survival curves
    curves = pd.DataFrame({
        "Time": TIMES,
        "Cox PH": cox_survival,
        "DeepSurv": deep_survival,
        "LSTM-Survival": lstm_survival,
    })

    curves.to_csv(
        OUTPUT / "survival_curves.csv",
        index=False,
    )

    # Report predictions at selected times
    rows = []

    for t in REPORT_TIMES:
        rows.append({
            "Years after landmark": t,
            "Cox PH": np.interp(t, TIMES, cox_survival),
            "DeepSurv": np.interp(t, TIMES, deep_survival),
            "LSTM-Survival": np.interp(
                t, TIMES, lstm_survival
            ),
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(
        OUTPUT / "patient_predictions.csv",
        index=False,
    )

    print("\nSURVIVAL PROBABILITY PREDICTIONS")
    print(summary.to_string(index=False, float_format="%.4f"))

    # Plot survival curves
    plt.figure(figsize=(9, 6))

    plt.plot(
        TIMES, cox_survival,
        label="Cox PH", linewidth=2,
    )

    plt.plot(
        TIMES, deep_survival,
        label="DeepSurv", linewidth=2,
    )

    plt.plot(
        TIMES, lstm_survival,
        label="LSTM-Survival", linewidth=2,
    )

    plt.xlabel("Years After One-Year Landmark")
    plt.ylabel("Predicted Survival Probability")
    plt.title("Single-Patient Survival Prediction")
    plt.ylim(0, 1.05)
    plt.xlim(0, 6)
    plt.grid(alpha=0.25)
    # Mark the actual observed event time
    if event == 1:
        plt.axvline(
            x=duration,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=f"Observed death ({duration:.2f} years)",
        )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "patient_survival_curves.png",
        dpi=300,
    )

    plt.savefig(
        OUTPUT / "patient_survival_curves.pdf"
    )

    plt.close()

    print("\nResults saved in:", OUTPUT)


if __name__ == "__main__":
    main()

