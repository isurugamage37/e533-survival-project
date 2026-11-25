# E533 Survival Prediction Project

## Overview

This project investigates whether longitudinal clinical information improves survival prediction using traditional statistical and deep learning approaches.

We compare three survival prediction models:

- **Cox Proportional Hazards (Cox PH):** Traditional statistical baseline.
- **DeepSurv:** Feed-forward neural network for nonlinear survival prediction.
- **LSTM-Survival:** Recurrent neural network that processes longitudinal clinical measurements.

The project also investigates the effects of clinical history length, chronological ordering, and explicit visit timestamps on predictive performance.

## Dataset

We use the PBC2 longitudinal clinical dataset.

| Dataset characteristic | Count |
|---|---:|
| Original patients | 312 |
| Original clinical observations | 1,945 |
| Eligible patients | 290 |
| Eligible clinical observations | 642 |
| Observed deaths | 118 |
| Training patients per split | 185 |
| Validation patients per split | 47 |
| Test patients per split | 58 |

The dataset is not included in this repository. Obtain the PBC2 dataset from its original distribution, verify its coding, and place the CSV file at:

`data/pbc2.csv`

Required columns:

`id`, `year`, `years`, `status`, `age`, `serBilir`, `serChol`, `albumin`, `alkaline`, `SGOT`, `platelets`, `prothrombin`, `sex`, `drug`, `ascites`, `hepatomegaly`, `spiders`, `edema`.

Expected status values: `alive`, `dead`, `transplanted`.

## Methodology

- One-year landmark survival prediction.
- Patients must have follow-up beyond the landmark.
- Only clinical observations recorded through the landmark are used as model inputs.
- Death is the event of interest.
- Alive and transplanted patients are treated as censored.
- Patient-level stratified training, validation, and test splits.
- Feature preprocessing fitted using training data only.
- Cox PH and DeepSurv use the latest available clinical visit.
- LSTM-Survival uses the available longitudinal clinical history.
- Neural models use Cox partial-likelihood loss with Breslow handling of tied events.
- Adam optimization, dropout, weight decay, and early stopping.
- Repeated experiments across five random seeds: 42, 123, 2026, 7, and 99.

## Evaluation Metrics

- **Concordance Index (C-index):** Measures survival risk-ranking performance. Higher is better.
- **Integrated Brier Score (IBS):** Measures survival probability prediction error over time. Lower is better.

IBS is evaluated over a fixed interval of two to six years after the landmark.

## Main Results

Results are reported as mean ± standard deviation across five random seeds.

| Model | C-index ↑ | IBS ↓ |
|---|---:|---:|
| Cox PH | 0.8409 ± 0.0261 | 0.0940 ± 0.0207 |
| DeepSurv | 0.8463 ± 0.0304 | 0.0951 ± 0.0166 |
| LSTM-Survival | **0.8540 ± 0.0337** | **0.0886 ± 0.0176** |

LSTM-Survival achieves the highest average C-index and lowest average IBS. However, the improvements are modest, and statistical superiority has not been established.

## Temporal Ablation

| LSTM configuration | Mean C-index |
|---|---:|
| Full chronological history | 0.8540 |
| Latest visit only | 0.8513 |
| Shuffled history | 0.8506 |
| Without explicit timestamps | 0.8553 |

The results suggest that the average predictive benefit of temporal information is limited in this dataset, potentially because patients have relatively short clinical histories.

## History-Length Analysis

Additional experiments evaluate predictive performance separately for patients with one, two, and three clinical visits.

Full-history LSTM achieves higher average C-index than latest-visit LSTM in the two-visit and three-visit subgroups. These findings are exploratory because of the limited subgroup sample sizes and variability across random seeds.

## Project Structure

    e533-survival-project/
    ├── src/
    │   ├── config.py
    │   ├── preprocessing.py
    │   ├── models.py
    │   ├── training.py
    │   ├── evaluation.py
    │   ├── cox_ph.py
    │   ├── deepsurv.py
    │   └── lstm_survival.py
    ├── main.py
    ├── run_multiple_seeds.py
    ├── run_ibs.py
    ├── run_lstm_ablation.py
    ├── run_temporal_ablation.py
    ├── run_history_length_analysis.py
    ├── run_computational_benchmark.py
    ├── predict_single_patient.py
    ├── generate_final_figures.py
    ├── generate_extended_figures.py
    ├── requirements.txt
    ├── results/
    └── README.md

## Environment Setup

Create and activate a Python virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

Create the dataset directory:

    mkdir -p data

Place the PBC2 dataset at `data/pbc2.csv`.

## Running the Experiments

### 1. Baseline model comparison

    python main.py

### 2. Multiple random-seed experiments

    python run_multiple_seeds.py

### 3. LSTM history ablation

    python run_lstm_ablation.py

### 4. Integrated Brier Score evaluation

    python run_ibs.py

### 5. Temporal ablation

    python run_temporal_ablation.py

### 6. History-length analysis

    python run_history_length_analysis.py

### 7. Generate final figures

    python generate_final_figures.py
    python generate_extended_figures.py

### Optional: Computational benchmark

    python run_computational_benchmark.py

### Optional: Individual patient survival prediction

    python predict_single_patient.py

## Results and Figures

Aggregate experimental results and generated figures are available in the following directories:

- `results/final_figures/`
- `results/extended_figures/`
- `results/ibs/`
- `results/ablation/`
- `results/temporal_ablation/`
- `results/history_length/`
- `results/computational_benchmark/`

Raw datasets, patient-level predictions, model checkpoints, and temporary files are excluded from the repository.

## Limitations

- Relatively small patient population.
- Short longitudinal clinical histories.
- Limited subgroup sample sizes.
- Evaluation on a single clinical dataset.
- Repeated random splits are not independent external validation datasets.
- Statistical superiority of the neural models has not been established.
- Treating transplantation as censoring may introduce informative censoring.

Future work could evaluate the models using larger longitudinal clinical datasets with longer patient histories.

## Course

ENGR-E533: Deep Learning Systems

Indiana University Bloomington


