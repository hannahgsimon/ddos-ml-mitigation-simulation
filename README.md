# DDoS Attack Mitigation Using Machine Learning and Adaptive Defense Strategies

## 📖 Overview

This project implements a Python-based simulation framework for evaluating Distributed Denial-of-Service (DDoS) attack mitigation using machine learning and adaptive load balancing. A multi-server network environment is simulated under three attack scenarios and four defense strategies to evaluate both attack detection accuracy and system-level performance.

The project compares a Random Forest classifier against Logistic Regression and a majority-class baseline using stratified cross-validation, held-out test evaluation, and feature ablation. It investigates whether strong classification performance translates into improved network resilience, measured through throughput, latency, packet loss, and server health.

## ✨ Features

- Discrete-time simulation of a 4-server network with dynamic server health and effective capacity
- Three simulated DDoS attack scenarios: targeted, distributed, and random burst
- Four defense strategies: no defense, static load balancing, adaptive load balancing, and ML-based defense
- Automatic synthetic dataset generation and CSV export
- Feature extraction from server load, change in load, capacity, and health
- Random Forest, Logistic Regression, and majority-class baseline classification
- Stratified 80/20 train-test split and five-fold stratified cross-validation
- Classification reports, confusion matrix, ROC and precision-recall curves
- Feature importance analysis and ablation study
- System-level performance comparison and automated visualization generation
- Configurable simulation length and random seed through command-line arguments

## 🛠️ Technologies Used

- Python
- NumPy
- pandas
- scikit-learn
- Matplotlib
- Seaborn
- argparse

## ⚙️ Simulation Methodology

The default simulation consists of four servers, each initialized with a nominal capacity of 100 units and a health score of 100. Each simulation runs for 60 time steps, with normal traffic generated randomly between 120 and 180 units per step. Attacks occur during time steps 20–45.

Server health decreases by 8 points when traffic exceeds effective capacity and recovers by 3 points when operating within capacity. Effective capacity scales with server health.

### Attack Scenarios

| Attack | Description |
| --- | --- |
| Targeted | Concentrates malicious traffic on a single server. |
| Distributed | Spreads malicious traffic across all four servers. |
| Random Burst | Directs bursts of malicious traffic toward randomly selected servers. |

### Defense Strategies

| Defense | Description |
| --- | --- |
| No Defense | Routes all normal traffic to the first server without mitigation. |
| Static Load Balancing | Distributes normal traffic equally across all servers. |
| Adaptive Load Balancing | Distributes normal traffic proportionally to current server health. |
| ML-Based Defense | Uses Random Forest predictions to reduce assigned normal traffic by 50% when an attack is predicted. |

## 🧠 Machine Learning Pipeline

The synthetic dataset contains 2,160 server-level observations generated from 9 simulation runs (3 attack scenarios × 3 baseline defense strategies × 4 servers × 60 time steps).

### Input Features

| Feature | Description |
| --- | --- |
| `load` | Total server traffic recorded during data generation. |
| `delta_load` | Change in server load from the previous time step. |
| `capacity` | Nominal server capacity. |
| `health` | Current server health score. |

The target variable, `attack`, indicates normal traffic (`0`) or the presence of attack traffic (`1`).

### Classification Models

- **Random Forest:** Ensemble classifier with 100 decision trees.
- **Logistic Regression:** Linear classification baseline with standardized input features.
- **Dummy Classifier:** Majority-class baseline for contextualizing model performance.

Models are evaluated using weighted precision, recall, F1-score, and five-fold stratified cross-validation. ROC-AUC and precision-recall curves are used to compare Random Forest and Logistic Regression. An ablation study evaluates the contribution of temporal load information by removing `delta_load`.

## 📊 Experimental Results

### Classification Performance

| Model | Cross-Validation F1 | Standard Deviation | Test F1 |
| --- | ---: | ---: | ---: |
| Random Forest | **0.962** | 0.006 | **0.967** |
| Logistic Regression | 0.867 | 0.017 | 0.901 |
| Dummy Classifier | 0.688 | 0.002 | 0.687 |

Random Forest achieved the highest weighted F1-score and a reported ROC-AUC of 1.00 (rounded to two decimal places) on the synthetic held-out test set. It correctly classified 332 of 338 normal observations and 86 of 94 attack observations.

<p align="center">
  <img src="plots/model_comparison.png" alt="Model Comparison" width="65%">
</p>

### Confusion Matrix and ROC Curve

<p align="center">
  <img src="plots/confusion_matrix.png" alt="Confusion Matrix" width="45%">
  <img src="plots/roc_curve.png" alt="ROC Curve" width="45%">
</p>

### Precision-Recall Curve and Feature Importance

<p align="center">
  <img src="plots/pr_curve.png" alt="Precision-Recall Curve" width="45%">
  <img src="plots/feature_importance.png" alt="Feature Importance" width="45%">
</p>

Server load was the most influential feature, followed by change in load. Removing `delta_load` reduced attack-class recall from approximately 91% to 82%, demonstrating the value of temporal features in the simulated classification task.

### System-Level Performance

Average throughput (simulated units per time step):

| Attack Scenario | No Defense | Static | Adaptive | ML-Based |
| --- | ---: | ---: | ---: | ---: |
| Targeted | 11.27 | 134.14 | **161.10** | 133.65 |
| Distributed | 97.32 | **121.00** | 120.04 | 116.79 |
| Random Burst | 43.02 | 173.21 | 168.69 | **174.38** |

<p align="center">
  <img src="plots/throughput_bar.png" alt="Throughput Comparison" width="65%">
</p>

<p align="center">
  <img src="plots/system_performance.png" alt="System Performance" width="75%">
</p>

<p align="center">
  <img src="plots/improvement.png" alt="ML Improvement Over No Defense" width="65%">
</p>

### Key Findings

- Random Forest outperformed both classification baselines on the synthetic dataset.
- Adaptive load balancing achieved the highest average throughput under targeted attacks.
- Static load balancing achieved the highest average throughput under distributed attacks.
- ML-based defense achieved the highest average throughput under random burst attacks in the reported runs.
- ML-based defense improved simulated throughput by approximately 1,086% over the no-defense baseline under targeted attacks.
- High detection accuracy does not necessarily guarantee superior system-level resilience.

## 📂 Project Structure

```text
.
├── ddos_simulation.py           # Simulation, model training, evaluation, and visualization
├── README.md
├── LICENSE
├── data/
│   └── generated_dataset.csv   # Synthetic server-level traffic dataset
├── plots/
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── improvement.png
│   ├── model_comparison.png
│   ├── pr_curve.png
│   ├── roc_curve.png
│   ├── system_performance.png
│   └── throughput_bar.png
└── results/
    └── results_summary.csv     # Average throughput by attack and defense strategy
```

## ▶️ Installation and Usage

### Prerequisites

- Python 3
- pip

### Install Dependencies

```bash
python -m pip install numpy pandas scikit-learn matplotlib seaborn
```

### Run the Simulation

```bash
python ddos_simulation.py
```

### Customize Simulation Parameters

```bash
python ddos_simulation.py --steps 100 --seed 42
```

| Argument | Default | Description |
| --- | ---: | --- |
| `--steps` | 60 | Number of simulation time steps. |
| `--seed` | 42 | Random seed for reproducibility. |

The attack window remains fixed at time steps 20–45. Running the script generates two CSV files, eight PNG visualizations, and console reports containing classification metrics, cross-validation results, ablation results, and throughput comparisons.

Generated files are saved in the current working directory. Pre-generated datasets, visualizations, and summary results are organized in the `data/`, `plots/`, and `results/` directories of this repository.
## ⚠️ Limitations

- Training and evaluation use synthetic traffic rather than real-world network traces; classification results should not be interpreted as production detection performance.
- The simulation uses a simplified network with homogeneous servers and abstract traffic units.
- Throughput includes processed malicious and legitimate traffic, rather than measuring legitimate traffic alone.
- The ML defense uses assigned normal load for inference, whereas training features include total traffic. This feature mismatch limits interpretation of the mitigation results.
- Cross-validation currently uses row-level splits and globally scaled Logistic Regression features; stronger validation would fit preprocessing within each fold and separate simulation runs between training and evaluation.
- Defense strategies are evaluated on separate stochastic runs, rather than identical traffic traces across all strategies.

## 🔮 Future Work

- Validate classification performance using real-world datasets such as CICDDoS2019 or CAIDA traffic traces.
- Incorporate richer temporal and network-flow features, including packet rates and inter-arrival times.
- Align training and inference features and distinguish legitimate throughput from malicious traffic.
- Evaluate defenses using repeated, matched traffic traces and independent simulation runs.
- Implement confidence-based mitigation responses and hybrid ML/adaptive load balancing.
- Extend the simulation to larger, heterogeneous network environments.

---

## 📜 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 👩‍💻 Author

[Hannah G. Simon](https://github.com/hannahgsimon)
