
import time
import random
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from src import config as cfg
from src.preprocessing import prepare_data
from src.models import DeepSurv, LSTMSurvival
from src.training import train_model, predict_risk
from src.evaluation import calculate_cindex
from src.cox_ph import train_cox_ph, make_cox_dataframe


# ==================================================
# Configuration
# ==================================================

SEEDS = [42, 123, 2026, 7, 99]

MODELS = [
    "Cox PH",
    "DeepSurv",
    "LSTM - Latest visit",
    "LSTM - Full history",
]

WARMUP_RUNS = 10
INFERENCE_REPEATS = 100

OUTPUT = Path("results/computational_benchmark")
OUTPUT.mkdir(parents=True, exist_ok=True)


# ==================================================
# Utility functions
# ==================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device):

    device = torch.device(device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elif device.type == "mps":
        torch.mps.synchronize()


def latest_visit_only(split):

    new_split = split.copy()

    new_split["sequences"] = [
        sequence[-1:].copy()
        for sequence in split["sequences"]
    ]

    return new_split


def single_patient_split(split, index):

    return {
        "ids": split["ids"][index:index + 1],

        "x": split["x"][index:index + 1],

        "sequences": [
            split["sequences"][index]
        ],

        "durations":
            split["durations"][index:index + 1],

        "events":
            split["events"][index:index + 1],
    }


def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def to_numpy(values):

    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()

    return np.asarray(values).reshape(-1)


# ==================================================
# Hardware information
# ==================================================

def save_hardware_information():

    info = {
        "Platform": platform.platform(),
        "Processor": platform.processor(),
        "Architecture": platform.machine(),
        "Python": sys.version.split()[0],
        "PyTorch": torch.__version__,
        "PyTorch_CPU_Threads": torch.get_num_threads(),
        "CUDA_Available": torch.cuda.is_available(),
        "MPS_Available": torch.backends.mps.is_available(),
        "Inference_Warmup_Runs": WARMUP_RUNS,
        "Inference_Repeats": INFERENCE_REPEATS,
    }

    if torch.cuda.is_available():

        info["GPU"] = torch.cuda.get_device_name(0)

    with open(OUTPUT / "hardware_info.txt", "w") as f:

        for key, value in info.items():

            line = f"{key}: {value}"

            print(line)
            f.write(line + "\n")


# ==================================================
# Inference benchmark
# ==================================================

def benchmark_inference(predict_fn, device):

    # Warm-up runs are excluded from measurements.
    for _ in range(WARMUP_RUNS):

        predict_fn()

    synchronize(device)

    timings = []

    for _ in range(INFERENCE_REPEATS):

        synchronize(device)

        start = time.perf_counter()

        predict_fn()

        synchronize(device)

        elapsed = time.perf_counter() - start

        timings.append(elapsed * 1000)

    timings = np.asarray(timings)

    return {
        "Mean_ms": float(np.mean(timings)),
        "Median_ms": float(np.median(timings)),
        "Std_ms": float(np.std(timings, ddof=1)),
        "P95_ms": float(np.percentile(timings, 95)),
    }


# ==================================================
# Train and benchmark one model
# ==================================================

def benchmark_model(data, model_name, seed):

    set_seed(seed)

    train = data["train"]
    val = data["val"]
    test = data["test"]

    epochs = np.nan

    # ----------------------------------------------
    # Cox Proportional Hazards
    # ----------------------------------------------

    if model_name == "Cox PH":

        device = torch.device("cpu")

        start = time.perf_counter()

        model, selected_features = train_cox_ph(train)

        training_seconds = time.perf_counter() - start

        parameters = len(model.params_)

        def predict(split):

            df = make_cox_dataframe(split)

            return model.predict_partial_hazard(
                df[selected_features]
            ).to_numpy().reshape(-1)

    # ----------------------------------------------
    # Neural survival models
    # ----------------------------------------------

    else:

        use_lstm = model_name.startswith("LSTM")

        if model_name == "LSTM - Latest visit":

            train = latest_visit_only(train)
            val = latest_visit_only(val)
            test = latest_visit_only(test)

        if use_lstm:

            model = LSTMSurvival(
                data["sequence_feature_count"],
                cfg.HIDDEN_SIZE,
                cfg.DROPOUT,
            )

        else:

            model = DeepSurv(
                data["feature_count"],
                cfg.HIDDEN_SIZE,
                cfg.DROPOUT,
            )

        parameters = count_parameters(model)

        # Use the device configured by the
        # existing training implementation.
        device = torch.device(
            getattr(cfg, "DEVICE", "cpu")
        )

        synchronize(device)

        start = time.perf_counter()

        model, history = train_model(
            model,
            train,
            val,
            use_lstm=use_lstm,
        )

        device = next(model.parameters()).device

        synchronize(device)

        training_seconds = time.perf_counter() - start

        model.eval()

        # Support common training-history formats.
        if isinstance(history, dict):

            for key in [
                "train_loss",
                "train_losses",
                "train",
                "Train Loss",
                "epoch",
                "epochs",
            ]:

                if key in history:

                    try:
                        epochs = len(history[key])
                    except TypeError:
                        pass

                    break

        elif isinstance(history, (list, tuple, pd.DataFrame)):

            epochs = len(history)

        def predict(split):

            with torch.no_grad():

                return to_numpy(
                    predict_risk(
                        model,
                        split,
                        use_lstm=use_lstm,
                    )
                )

    # ----------------------------------------------
    # Predictive performance
    # ----------------------------------------------

    risks = to_numpy(predict(test))

    test_cindex = calculate_cindex(test, risks)

    # ----------------------------------------------
    # Single-patient inference benchmark
    # ----------------------------------------------

    # Cycle through all held-out test patients
    # to include different clinical history lengths.

    patient_splits = [
        single_patient_split(test, i)
        for i in range(len(test["ids"]))
    ]

    patient_index = 0

    def predict_one():

        nonlocal patient_index

        split = patient_splits[
            patient_index % len(patient_splits)
        ]

        patient_index += 1

        return predict(split)

    single_stats = benchmark_inference(
        predict_one,
        device,
    )

    # ----------------------------------------------
    # Batch inference benchmark
    # ----------------------------------------------

    batch_stats = benchmark_inference(
        lambda: predict(test),
        device,
    )

    batch_size = len(test["ids"])

    throughput = (
        batch_size /
        (batch_stats["Mean_ms"] / 1000)
    )

    result = {
        "Seed": seed,
        "Model": model_name,
        "Device": str(device),

        "Train_Patients": len(train["ids"]),
        "Validation_Patients": len(val["ids"]),
        "Test_Patients": batch_size,

        "Parameters": parameters,
        "Epochs": epochs,

        "Training_Time_s": training_seconds,

        "Single_Inference_Mean_ms":
            single_stats["Mean_ms"],

        "Single_Inference_Median_ms":
            single_stats["Median_ms"],

        "Single_Inference_P95_ms":
            single_stats["P95_ms"],

        "Batch_Inference_Mean_ms":
            batch_stats["Mean_ms"],

        "Batch_Inference_Median_ms":
            batch_stats["Median_ms"],

        "Batch_Per_Patient_ms":
            batch_stats["Mean_ms"] / batch_size,

        "Throughput_Patients_per_s":
            throughput,

        "Test_Cindex": test_cindex,
    }

    print(f"\nModel: {model_name}")
    print(f"Device: {device}")
    print(f"Parameters: {parameters:,}")
    print(f"Epochs: {epochs}")
    print(f"Training time: {training_seconds:.4f} s")

    print(
        "Single-patient inference: "
        f"{single_stats['Mean_ms']:.4f} ms"
    )

    print(
        f"Batch inference ({batch_size} patients): "
        f"{batch_stats['Mean_ms']:.4f} ms"
    )

    print(f"Throughput: {throughput:.2f} patients/s")
    print(f"Test C-index: {test_cindex:.4f}")

    return result


# ==================================================
# Generate benchmark figures
# ==================================================

def generate_figures(summary):

    df = summary.set_index("Model").loc[MODELS]

    labels = [
        "Cox PH",
        "DeepSurv",
        "LSTM\nLatest visit",
        "LSTM\nFull history",
    ]

    colors = [
        "#4C78A8",
        "#F28E2B",
        "#76B7B2",
        "#59A14F",
    ]

    configurations = [
        (
            "Mean_Training_Time_s",
            "Std_Training_Time_s",
            "Training Time Comparison",
            "Training time (seconds)",
            "training_time_comparison",
        ),
        (
            "Mean_Single_Inference_ms",
            "Std_Single_Inference_ms",
            "Single-Patient Inference Latency",
            "Inference latency (milliseconds)",
            "inference_latency_comparison",
        ),
        (
            "Mean_Parameters",
            None,
            "Model Parameter Comparison",
            "Number of fitted parameters",
            "parameter_comparison",
        ),
    ]

    for mean_col, std_col, title, ylabel, name in configurations:

        means = df[mean_col].to_numpy()

        if std_col is not None:

            stds = df[std_col].to_numpy()

        else:

            stds = np.zeros(len(means))

        fig, ax = plt.subplots(figsize=(9, 6))

        bars = ax.bar(
            labels,
            means,
            yerr=stds if std_col else None,
            capsize=5,
            color=colors,
            width=0.6,
            alpha=0.9,
        )

        upper = max(means + stds)

        for bar, mean, std in zip(bars, means, stds):

            label = (
                f"{mean:,.0f}"
                if std_col is None
                else f"{mean:.4f}"
            )

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                mean + std + upper * 0.025,
                label,
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        ax.set_title(title, fontsize=15)
        ax.set_ylabel(ylabel, fontsize=12)

        ax.set_ylim(0, upper * 1.25)

        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        note = (
            "Error bars represent ±1 standard deviation "
            "across five random seeds."
            if std_col
            else "Mean fitted parameter count across five seeds."
        )

        fig.text(
            0.5,
            0.015,
            note,
            ha="center",
            fontsize=9,
            color="dimgray",
        )

        fig.tight_layout(rect=[0, 0.05, 1, 1])

        fig.savefig(
            OUTPUT / f"{name}.png",
            dpi=300,
            bbox_inches="tight",
        )

        fig.savefig(
            OUTPUT / f"{name}.pdf",
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"Saved figure: {name}")


# ==================================================
# Main experiment
# ==================================================

def main():

    print("=" * 65)
    print("COMPUTATIONAL EFFICIENCY BENCHMARK")
    print("=" * 65)

    save_hardware_information()

    all_results = []

    for seed in SEEDS:

        print("\n" + "=" * 65)
        print(f"BENCHMARK SEED: {seed}")
        print("=" * 65)

        cfg.SEED = seed

        set_seed(seed)

        # Preprocessing is performed before timing.
        data = prepare_data()

        for model_name in MODELS:

            print(f"\nBenchmarking: {model_name}")

            result = benchmark_model(
                data,
                model_name,
                seed,
            )

            all_results.append(result)

            # Save progress after every model.
            pd.DataFrame(all_results).to_csv(
                OUTPUT / "benchmark_all_seeds.csv",
                index=False,
            )

    df = pd.DataFrame(all_results)

    summary = (
        df.groupby("Model")
        .agg(
            Device=("Device", "first"),

            Mean_Parameters=("Parameters", "mean"),

            Mean_Epochs=("Epochs", "mean"),

            Mean_Training_Time_s=(
                "Training_Time_s", "mean"
            ),

            Std_Training_Time_s=(
                "Training_Time_s", "std"
            ),

            Mean_Single_Inference_ms=(
                "Single_Inference_Mean_ms", "mean"
            ),

            Std_Single_Inference_ms=(
                "Single_Inference_Mean_ms", "std"
            ),

            Mean_Single_P95_ms=(
                "Single_Inference_P95_ms", "mean"
            ),

            Mean_Batch_Inference_ms=(
                "Batch_Inference_Mean_ms", "mean"
            ),

            Mean_Batch_Per_Patient_ms=(
                "Batch_Per_Patient_ms", "mean"
            ),

            Mean_Throughput=(
                "Throughput_Patients_per_s", "mean"
            ),

            Mean_Cindex=("Test_Cindex", "mean"),

            Std_Cindex=("Test_Cindex", "std"),
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT / "benchmark_summary.csv",
        index=False,
    )

    generate_figures(summary)

    print("\n" + "=" * 65)
    print("FINAL COMPUTATIONAL BENCHMARK RESULTS")
    print("=" * 65)

    columns = [
        "Model",
        "Device",
        "Mean_Parameters",
        "Mean_Epochs",
        "Mean_Training_Time_s",
        "Std_Training_Time_s",
        "Mean_Single_Inference_ms",
        "Mean_Batch_Inference_ms",
        "Mean_Throughput",
        "Mean_Cindex",
    ]

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print(f"\nAll results saved to: {OUTPUT}")


if __name__ == "__main__":
    main()

