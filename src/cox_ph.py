
import numpy as np
import pandas as pd

from lifelines import CoxPHFitter

from .evaluation import calculate_cindex


def make_cox_dataframe(split):
    """Convert prepared features to a Cox PH DataFrame."""

    feature_names = [
        f"feature_{i}"
        for i in range(split["x"].shape[1])
    ]

    df = pd.DataFrame(
        split["x"],
        columns=feature_names
    )

    df["duration"] = split["durations"]
    df["event"] = split["events"]

    return df


def train_cox_ph(train_split, penalizer=0.1):
    """Train Cox PH with low-variance feature filtering."""

    train_df = make_cox_dataframe(train_split)

    feature_cols = [
        col for col in train_df.columns
        if col not in ["duration", "event"]
    ]

    # Calculate variance using training data only.
    variances = train_df[feature_cols].var()

    # Remove constant or near-constant features.
    selected_features = variances[
        variances > 1e-6
    ].index.tolist()

    removed_features = sorted(
        set(feature_cols) - set(selected_features)
    )

    if removed_features:
        print(
            "Removed low-variance features:",
            removed_features
        )

    if not selected_features:
        raise ValueError(
            "No usable features remain for Cox PH."
        )

    model = CoxPHFitter(
        penalizer=penalizer
    )

    model.fit(
        train_df[
            selected_features + ["duration", "event"]
        ],
        duration_col="duration",
        event_col="event"
    )

    return model, selected_features


def evaluate_cox_ph(model, split, selected_features):
    """Evaluate Cox PH using the same selected features."""

    df = make_cox_dataframe(split)

    risk_scores = model.predict_partial_hazard(
        df[selected_features]
    ).to_numpy().ravel()

    return calculate_cindex(split, risk_scores)


def run_cox(train, val, test):
    print("\\n========== COX PH ==========")

    model, selected_features = train_cox_ph(train)

    val_cindex = evaluate_cox_ph(
        model, val, selected_features
    )

    test_cindex = evaluate_cox_ph(
        model, test, selected_features
    )

    print(f"Validation C-index: {val_cindex:.4f}")
    print(f"Test C-index: {test_cindex:.4f}")

    return {
        "Model": "Cox PH",
        "Validation C-index": val_cindex,
        "Test C-index": test_cindex
    }
