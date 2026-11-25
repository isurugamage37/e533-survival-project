import torch
from . import config as cfg
from .models import DeepSurv
from .training import train_model, predict_risk
from .evaluation import calculate_cindex, plot_training


def run_deepsurv(train, val, test, input_dim):
    print("\n========== DEEPSURV ==========")
    model = DeepSurv(input_dim, cfg.HIDDEN_SIZE, cfg.DROPOUT)
    model, history = train_model(model, train, val)
    val_cindex = calculate_cindex(val, predict_risk(model, val))
    test_cindex = calculate_cindex(test, predict_risk(model, test))
    print(f"Validation C-index: {val_cindex:.4f}")
    print(f"Test C-index: {test_cindex:.4f}")
    torch.save(model.cpu().state_dict(), cfg.RESULTS_DIR / "deepsurv.pt")
    plot_training(history, "deepsurv")
    return {
        "Model": "DeepSurv",
        "Validation C-index": val_cindex,
        "Test C-index": test_cindex,
    }
