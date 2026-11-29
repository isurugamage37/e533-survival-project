import argparse
import sys
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

from src import config as cfg

JM_PBC2_URL = "https://raw.githubusercontent.com/cran/JM/master/data/pbc2.rda"
PBCSEQ_URL = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
    "master/csv/survival/pbcseq.csv"
)
DAYS_PER_YEAR = 365.25

COLUMNS = [
    "id", "years", "status", "drug", "age", "sex", "year",
    "ascites", "hepatomegaly", "spiders", "edema",
    "serBilir", "serChol", "albumin", "alkaline", "SGOT",
    "platelets", "prothrombin", "histologic",
]


def from_jm():
    """Original JM::pbc2 (requires `pip install pyreadr`)."""
    import pyreadr

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pbc2.rda"
        urllib.request.urlretrieve(JM_PBC2_URL, path)
        df = pyreadr.read_r(str(path))["pbc2"]

    df = df[COLUMNS].copy()
    df["id"] = df["id"].astype(int)
    for col in ["serChol", "alkaline", "platelets"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def from_pbcseq():
    """survival::pbcseq converted to the JM::pbc2 schema."""
    raw = pd.read_csv(PBCSEQ_URL)
    yes_no = {0: "No", 1: "Yes"}

    df = pd.DataFrame({
        "id": raw["id"].astype(int),
        "years": raw["futime"] / DAYS_PER_YEAR,
        "status": raw["status"].map({0: "alive", 1: "transplanted", 2: "dead"}),
        # Rdatasets codes placebo as 0; the R package itself uses 2.
        "drug": raw["trt"].map({1: "D-penicil", 0: "placebo", 2: "placebo"}),
        "age": raw["age"],
        "sex": raw["sex"].map({"m": "male", "f": "female"}),
        "year": raw["day"] / DAYS_PER_YEAR,
        "ascites": raw["ascites"].map(yes_no),
        "hepatomegaly": raw["hepato"].map(yes_no),
        "spiders": raw["spiders"].map(yes_no),
        "edema": raw["edema"].map({
            0.0: "No edema",
            0.5: "edema no diuretics",
            1.0: "edema despite diuretics",
        }),
        "serBilir": raw["bili"],
        "serChol": raw["chol"],
        "albumin": raw["albumin"],
        "alkaline": raw["alk.phos"],
        "SGOT": raw["ast"],
        "platelets": raw["platelet"],
        "prothrombin": raw["protime"],
        "histologic": raw["stage"],
    })
    if df[["status", "drug", "sex", "edema"]].isna().any().any():
        raise ValueError("Unexpected coding in pbcseq; check the source.")
    return df


def validate(df):
    """Fail if the file does not look like PBC2."""
    problems = []
    if df["id"].nunique() != 312:
        problems.append(f"expected 312 patients, got {df['id'].nunique()}")
    if len(df) != 1945:
        problems.append(f"expected 1,945 rows, got {len(df)}")
    bad_status = set(df["status"].dropna()) - {"alive", "dead", "transplanted"}
    if bad_status:
        problems.append(f"unexpected status values {sorted(bad_status)}")
    if df.groupby("id")["years"].nunique().max() > 1:
        problems.append("follow-up time differs within a patient")
    if (df["year"] > df["years"] + 1e-6).any():
        problems.append("some visits occur after end of follow-up")
    if problems:
        raise ValueError("PBC2 validation failed: " + "; ".join(problems))


def main():
    parser = argparse.ArgumentParser(description="Download the PBC2 dataset to data/pbc2.csv")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing data/pbc2.csv")
    args = parser.parse_args()

    out = cfg.DATA_PATH  # data/pbc2.csv -- the path preprocessing reads
    if out.exists() and not args.force:
        print(f"{out} already exists; use --force to re-download.")
        return

    try:
        df, source = from_jm(), "JM::pbc2"
    except Exception as err:  # missing pyreadr, network, etc.
        print(f"JM::pbc2 unavailable ({err}); using survival::pbcseq.",
              file=sys.stderr)
        df, source = from_pbcseq(), "survival::pbcseq (converted)"

    df = df.sort_values(["id", "year"]).reset_index(drop=True)
    validate(df)

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows / {df['id'].nunique()} patients "
          f"from {source} to {out}")


if __name__ == "__main__":
    main()