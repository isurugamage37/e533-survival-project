import torch
from . import config as cfg
from .models import LSTMSurvival
from .training import train_model, predict_risk
from .evaluation import calculate_cindex, plot_training


def run_lstm(train, val, test, input_dim):
    print("\n========== LSTM SURVIVAL ==========")
    model = LSTMSurvival(input_dim, cfg.HIDDEN_SIZE, cfg.DROPOUT)
    model, history = train_model(model, train, val, use_lstm=True)
    val_cindex = calculate_cindex(
        val, predict_risk(model, val, use_lstm=True)
    )
    test_cindex = calculate_cindex(
        test, predict_risk(model, test, use_lstm=True)
    )
    print(f"Validation C-index: {val_cindex:.4f}")
    print(f"Test C-index: {test_cindex:.4f}")
    torch.save(model.cpu().state_dict(), cfg.RESULTS_DIR / "lstm_survival.pt")
    plot_training(history, "lstm_survival")
    return {
        "Model": "LSTM-Survival",
        "Validation C-index": val_cindex,
        "Test C-index": test_cindex,
    }
