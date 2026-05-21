# Anomaly Transformer

This project is a reproduction and adaptation of the paper:

> **Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy**
> Xu, J., Wu, H., Wang, J., & Long, M.
> ICLR 2022

The project focuses on multivariate time series anomaly detection using the Anomaly Transformer architecture. The implementation was adapted from the official repository and reorganized for a course-based deep learning project setting.

---

# Project Objective

The goal of this project is to reproduce the core methodology of Anomaly Transformer and analyze its anomaly detection behavior under limited computational resources.

The project specifically investigates:

* Transformer-based anomaly detection
* Temporal association modeling
* Association discrepancy
* Minimax learning
* Threshold sensitivity
* Evaluation protocol effects

---

# Original Paper

Xu, J., Wu, H., Wang, J., Long, M. (2022).
*Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy.*
International Conference on Learning Representations (ICLR 2022).

---

# Original Repository

Official Anomaly Transformer implementation:
https://github.com/thuml/Anomaly-Transformer

---

# Dataset

This implementation uses only the:

* **SMD (Server Machine Dataset)**
* **machine-1-1 subset**

The dataset represents a multivariate server monitoring time series anomaly detection task.

---

# Repository Structure

```bash
project/
│
├── checkpoints/            # Saved model checkpoints
├── data/                   # Dataset files
├── logs/                   # CSV training and evaluation logs
├── models/                 # Anomaly Transformer model implementation
├── data_loader.py          # Data loading utilities
├── main.py                 # Main experiment runner
├── parameters.py           # Hyperparameter configuration
├── train.py                # Training pipeline
├── test.py                 # Evaluation pipeline
├── utils.py                # Logging and helper utilities
├── visualize_results.py    # Experiment visualization script
└── README.md
```

---

# Project Overview

This implementation focuses on reproducing the core ideas of the paper:

* Prior-Association vs Series-Association
* Association Discrepancy
* Minimax Association Learning
* Reconstruction-based anomaly scoring

Experiments were conducted under CPU-only constraints while preserving the overall methodology proposed in the original paper.

---

# Training

Run training and evaluation using:

```bash
python main.py --mode all
```

Training-only:

```bash
python main.py --mode train
```

Evaluation-only:

```bash
python main.py --mode test
```

Experiments were performed using configurable hyperparameter settings including:

* hidden dimension size
* number of layers
* learning rate
* anomaly ratio threshold
* association parameters

---

# Evaluation

Evaluation includes:

* Accuracy
* Precision
* Recall
* F1-score

The implementation also supports:

* point-adjust evaluation
* raw evaluation without adjustment
* threshold sensitivity experiments
* ablation analysis

---

# Experimental Setup

Main experimental configuration:

* Hidden dimension: 64
* Number of layers: 3
* Learning rate: 1e-4
* Batch size: 16
* Training epochs: 5
* CPU-only training

Additional experiments included:

* threshold ablations
* reduced model capacity
* weakened association modeling
* learning rate variations
* protocol ablation without point-adjust

---

# Experiment Configurations

The following experiment settings were evaluated:

| Configuration        | Description                         |
| -------------------- | ----------------------------------- |
| Reference            | Main baseline configuration         |
| Tight Threshold      | Lower anomaly threshold             |
| Loose Threshold      | Higher anomaly threshold            |
| Reduced Capacity     | Smaller model dimension             |
| Weakened Association | Reduced association strength        |
| Increased LR         | Higher learning rate                |
| Raw Evaluation       | Evaluation without point adjustment |

---

# Experimental Results

## Training vs Validation Loss

The training process shows stable convergence over 5 epochs.

![Training Curve](training_curve.png)

---

## Precision vs Recall Comparison

Different ablation settings affect the balance between precision and recall.

![Precision Recall Comparison](precision_recall_comparison.png)

---

## Runtime vs Performance Tradeoff

This figure compares training runtime and F1-score across experiment configurations.

![Runtime vs F1](runtime_vs_f1.png)

---

# Results Summary

The reproduced implementation achieved strong anomaly detection performance on the SMD machine-1-1 subset.

Key observations:

* Threshold selection significantly affects the precision–recall balance.
* Point-adjust evaluation substantially increases segment-level F1-score.
* Association discrepancy contributes to anomaly distinguishability.
* Reduced model capacity preserved competitive performance.
* The core behavior of Anomaly Transformer can be reproduced under CPU-only constraints.

---

# Limitations

Due to computational limitations:

* only a subset of the SMD dataset was used
* experiments were conducted entirely on CPU
* large-scale hyperparameter searches were not performed

This project focuses primarily on methodological reproduction and experimental analysis rather than full-scale benchmark replication.

---

# References

Xu, J., Wu, H., Wang, J., Long, M. (2022).
*Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy.*
ICLR 2022.

Official Repository:
https://github.com/thuml/Anomaly-Transformer

