import random
import numpy as np
import torch

from src import config as cfg
from src.preprocessing import prepare_data
from src.cox_ph import run_cox
from src.deepsurv import run_deepsurv
from src.lstm_survival import run_lstm
from src.evaluation import save_results, plot_comparison


def main():
    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.SEED)

    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("E533 SURVIVAL PREDICTION PROJECT")
    data = prepare_data()
    train, val, test = data["train"], data["val"], data["test"]
    print(
        f"Training: {len(train['ids'])}, "
        f"Validation: {len(val['ids'])}, "
        f"Testing: {len(test['ids'])}"
    )

    results = [
        run_cox(train, val, test),
        run_deepsurv(train, val, test, data["feature_count"]),
        run_lstm(train, val, test, data["sequence_feature_count"]),
    ]
    comparison = save_results(results)
    plot_comparison(comparison)
    print("\nExperiment completed. Outputs are in results/")


if __name__ == "__main__":
    main()
