import copy
import torch
from . import config as cfg


def cox_loss(scores, durations, events):
    # Breslow approximation for tied event times.
    order = torch.argsort(durations, descending=True)
    scores = scores[order]
    durations = durations[order]
    events = events[order].float()
    n_events = events.sum()
    if n_events.item() == 0:
        raise ValueError("No observed events in training or validation data.")
    log_risk_sum = torch.logcumsumexp(scores, dim=0)
    _, counts = torch.unique_consecutive(durations, return_counts=True)
    group_ends = torch.cumsum(counts, dim=0) - 1
    group_ids = torch.repeat_interleave(
        torch.arange(len(counts), device=scores.device), counts
    )
    group_events = torch.zeros(len(counts), device=scores.device)
    group_events.scatter_add_(0, group_ids, events)
    log_likelihood = (
        (scores * events).sum()
        - (group_events * log_risk_sum[group_ends]).sum()
    )
    return -log_likelihood / n_events


def to_tensors(split, device):
    x = torch.as_tensor(split["x"], dtype=torch.float32, device=device)
    durations = torch.as_tensor(
        split["durations"], dtype=torch.float32, device=device
    )
    events = torch.as_tensor(
        split["events"], dtype=torch.float32, device=device
    )
    sequences = [
        torch.as_tensor(s, dtype=torch.float32, device=device)
        for s in split["sequences"]
    ]
    return x, sequences, durations, events


def train_model(model, train_split, val_split, use_lstm=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY
    )
    train_x, train_seq, train_t, train_e = to_tensors(train_split, device)
    val_x, val_seq, val_t, val_e = to_tensors(val_split, device)

    best_loss, best_state, stale = float("inf"), None, 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, cfg.EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        scores = model(train_seq if use_lstm else train_x)
        loss = cox_loss(scores, train_t, train_e)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_scores = model(val_seq if use_lstm else val_x)
            val_loss = cox_loss(val_scores, val_t, val_e).item()

        history["train_loss"].append(loss.item())
        history["val_loss"].append(val_loss)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1

        if epoch % 20 == 0:
            print(f"Epoch {epoch:3d} | Train: {loss.item():.4f} | Val: {val_loss:.4f}")
        if stale >= cfg.PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError("Training failed to produce a valid checkpoint.")
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_risk(model, split, use_lstm=False):
    device = next(model.parameters()).device
    x, sequences, _, _ = to_tensors(split, device)
    model.eval()
    return model(sequences if use_lstm else x).cpu().numpy()
