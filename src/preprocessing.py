import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from . import config as cfg


def load_data():
    if not cfg.DATA_PATH.exists():
        raise FileNotFoundError(
            f"Place your PBC2 CSV at {cfg.DATA_PATH}. "
            "The dataset is not included in this ZIP."
        )
    df = pd.read_csv(cfg.DATA_PATH)
    required = {
        "id", "year", "years", "status",
        *cfg.NUMERIC_FEATURES, *cfg.CATEGORICAL_FEATURES,
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df.copy()
    for col in ["year", "years", *cfg.NUMERIC_FEATURES]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["status"] = df["status"].astype("string").str.strip().str.lower()

    allowed = {"alive", "dead", "transplanted"}
    if not df["status"].isin(allowed).all():
        raise ValueError(
            f"Unexpected status values: {df['status'].unique().tolist()}. "
            "Check the PBC2 coding before running."
        )
    if df[["id", "year", "years"]].isna().any().any():
        raise ValueError("Missing patient IDs, visit times, or follow-up times.")

    consistency = df.groupby("id").agg(
        n_years=("years", "nunique"),
        n_status=("status", "nunique"),
    )
    if (consistency["n_years"] > 1).any() or (consistency["n_status"] > 1).any():
        raise ValueError("Inconsistent outcomes for some patients.")

    outcome = df.groupby("id").agg(
        followup=("years", "first"),
        status=("status", "first"),
    )
    outcome = outcome[outcome["followup"] > cfg.LANDMARK_YEARS].copy()
    outcome["duration"] = outcome["followup"] - cfg.LANDMARK_YEARS
    outcome["event"] = (outcome["status"] == "dead").astype(int)

    df = df[
        df["id"].isin(outcome.index)
        & df["year"].between(0, cfg.LANDMARK_YEARS)
    ].copy()
    df = df.sort_values(["id", "year"]).reset_index(drop=True)
    outcome = outcome.loc[df["id"].unique()]
    if len(outcome) < 20:
        raise ValueError("Too few eligible patients for this landmark experiment.")
    print(f"Eligible patients: {len(outcome)}")
    print(f"Observed deaths: {outcome['event'].sum()}")
    print(f"Clinical observations: {len(df)}")
    return df, outcome


def split_patients(outcome):
    ids = outcome.index.to_numpy()
    events = outcome["event"].to_numpy()
    train_ids, test_ids = train_test_split(
        ids, test_size=cfg.TEST_SIZE, random_state=cfg.SEED,
        stratify=events,
    )
    train_ids, val_ids = train_test_split(
        train_ids, test_size=cfg.VAL_SIZE, random_state=cfg.SEED,
        stratify=outcome.loc[train_ids, "event"].to_numpy(),
    )
    return train_ids, val_ids, test_ids


def build_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, cfg.NUMERIC_FEATURES),
        ("cat", categorical, cfg.CATEGORICAL_FEATURES),
    ])


def prepare_data():
    df, outcome = load_data()
    train_ids, val_ids, test_ids = split_patients(outcome)
    features = cfg.NUMERIC_FEATURES + cfg.CATEGORICAL_FEATURES

    # Convert categorical fields to strings; preserve missingness.
    for col in cfg.CATEGORICAL_FEATURES:
        df[col] = df[col].where(df[col].notna(), "missing").astype(str)

    preprocessor = build_preprocessor()
    preprocessor.fit(df.loc[df["id"].isin(train_ids), features])
    all_features = preprocessor.transform(df[features]).astype(np.float32)
    times = (df["year"].to_numpy(dtype=np.float32)
             / cfg.LANDMARK_YEARS).reshape(-1, 1)
    sequence_features = np.concatenate([all_features, times], axis=1)

    patients = {}
    for patient_id, group in df.groupby("id", sort=False):
        idx = group.index.to_numpy()
        patients[patient_id] = {
            "static": all_features[idx[-1]],
            "sequence": sequence_features[idx],
            "duration": float(outcome.loc[patient_id, "duration"]),
            "event": int(outcome.loc[patient_id, "event"]),
        }

    def make_split(ids):
        ps = [patients[i] for i in ids]
        return {
            "ids": np.asarray(ids),
            "x": np.stack([p["static"] for p in ps]),
            "sequences": [p["sequence"] for p in ps],
            "durations": np.array([p["duration"] for p in ps], dtype=np.float32),
            "events": np.array([p["event"] for p in ps], dtype=np.int64),
        }

    return {
        "train": make_split(train_ids),
        "val": make_split(val_ids),
        "test": make_split(test_ids),
        "feature_count": all_features.shape[1],
        "sequence_feature_count": sequence_features.shape[1],
    }
