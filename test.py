
"""
test.py

Evaluate trained Anomaly Transformer models on multivariate
time series anomaly detection tasks.

This module handles:
- anomaly score computation
- threshold estimation
- point-adjust evaluation
- metric calculation
- evaluation result logging
"""

import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

import parameters as P
from data_loader import get_loader_segment
from models.AnomalyTransformer import AnomalyTransformer
from utils import append_csv_row, timestamp


def my_kl_loss(p, q):
    """
    Compute KL-divergence between two association distributions.
    """
    # Association discrepancy based on KL-divergence
    res = p * (
        torch.log(p + 0.0001) -
        torch.log(q + 0.0001)
    )

    return torch.mean(
        torch.sum(res, dim=-1),
        dim=1
    )


def adjustment(gt, pred):
    """
    Apply point-adjust evaluation protocol used in the original paper.

    If one point inside an anomaly segment is detected,
    the entire segment is considered correctly detected.
    """
    # Track whether current position belongs to an anomaly segment
    anomaly_state = False

    for i in range(len(gt)):

        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:

            anomaly_state = True
            # Extend detection backward within the anomaly segment
            for j in range(i, 0, -1):

                if gt[j] == 0:
                    break

                else:
                    if pred[j] == 0:
                        pred[j] = 1
            # Extend detection forward within the anomaly segment
            for j in range(i, len(gt)):

                if gt[j] == 0:
                    break

                else:
                    pred[j] = 1

        elif gt[i] == 0:
            anomaly_state = False

        if anomaly_state:
            pred[i] = 1

    return gt, pred


def evaluate_model(device, run_name):
    """
    Evaluate trained Anomaly Transformer model on test data.
    """

    save_path = os.path.join(
        P.MODEL_SAVE_PATH,
        f"anomaly_transformer_{run_name}.pt"
    )

    # Rebuild model architecture and load trained checkpoint
    model = AnomalyTransformer(
        win_size=P.WIN_SIZE,
        enc_in=P.INPUT_C,
        c_out=P.OUTPUT_C,
        d_model=P.D_MODEL,
        n_heads=P.N_HEADS,
        e_layers=P.E_LAYERS,
        d_ff=P.D_FF,
        dropout=0.0,
        activation='gelu',
        output_attention=True
    ).to(device)

    model.load_state_dict(
        torch.load(save_path, map_location=device)
    )

    model.eval()

    criterion = nn.MSELoss(reduction='none')

    # Load data used for anomaly threshold estimation
    thre_loader = get_loader_segment(
        P.DATA_PATH,
        batch_size=P.BATCH_SIZE,
        win_size=P.WIN_SIZE,
        step=1,
        mode='thre',
        dataset=P.DATASET
    )

    attens_energy = []

    # Disable gradient computation during evaluation
    with torch.no_grad():

        for input_data, _ in thre_loader:

            x = input_data.float().to(device)

            output, series, prior, _ = model(x)

            # Reconstruction error between input and reconstructed sequence
            loss = torch.mean(
                criterion(x, output),
                dim=-1
            )
            # Association discrepancy losses
            series_loss = 0.0
            prior_loss = 0.0

            for u in range(len(prior)):

                series_loss += (
                    torch.mean(
                        my_kl_loss(
                            series[u],
                            (
                                prior[u] /   # Normalize Gaussian prior-association distribution
                                torch.unsqueeze(
                                    torch.sum(prior[u], dim=-1),
                                    dim=-1
                                ).repeat(
                                    1, 1, 1, P.WIN_SIZE
                                )
                            ).detach()
                        )
                    )
                    +
                    torch.mean(
                        my_kl_loss(
                            (
                                prior[u] /
                                torch.unsqueeze(
                                    torch.sum(prior[u], dim=-1),
                                    dim=-1
                                ).repeat(
                                    1, 1, 1, P.WIN_SIZE
                                )
                            ).detach(),
                            series[u]
                        )
                    )
                )

                prior_loss += (
                    torch.mean(
                        my_kl_loss(
                            (
                                prior[u] /
                                torch.unsqueeze(
                                    torch.sum(prior[u], dim=-1),
                                    dim=-1
                                ).repeat(
                                    1, 1, 1, P.WIN_SIZE
                                )
                            ),
                            series[u].detach()
                        )
                    )
                    +
                    torch.mean(
                        my_kl_loss(
                            series[u].detach(),
                            (
                                prior[u] /
                                torch.unsqueeze(
                                    torch.sum(prior[u], dim=-1),
                                    dim=-1
                                ).repeat(
                                    1, 1, 1, P.WIN_SIZE
                                )
                            )
                        )
                    )
                )

            series_loss = series_loss / len(prior)
            prior_loss = prior_loss / len(prior)

            # Final anomaly score combining association discrepancy and reconstruction error
            metric = torch.softmax(
                (-series_loss - prior_loss),
                dim=-1
            ) * loss

            attens_energy.append(
                metric.detach().cpu().numpy()
            )

    attens_energy = np.concatenate(
        attens_energy,
        axis=0
    ).reshape(-1)

    # Determine anomaly threshold using anomaly ratio percentile
    threshold = np.percentile(
        attens_energy,
        100 - P.ANORMLY_RATIO
    )

    # Load test dataset for final evaluation
    test_loader = get_loader_segment(
        P.DATA_PATH,
        batch_size=P.BATCH_SIZE,
        win_size=P.WIN_SIZE,
        step=1,
        mode='test',
        dataset=P.DATASET
    )

    test_energy = []
    test_labels = []

    with torch.no_grad():

        for input_data, labels in test_loader:

            x = input_data.float().to(device)

            output, series, prior, _ = model(x)

            loss = torch.mean(
                criterion(x, output),
                dim=-1
            )

            series_loss = 0.0
            prior_loss = 0.0

            for u in range(len(prior)):

                series_loss += (
                    torch.mean(
                        my_kl_loss(
                            series[u],
                            (
                                prior[u] /
                                torch.unsqueeze(
                                    torch.sum(prior[u], dim=-1),
                                    dim=-1
                                ).repeat(
                                    1, 1, 1, P.WIN_SIZE
                                )
                            ).detach()
                        )
                    )
                    +
                    torch.mean(
                        my_kl_loss(
                            (
                                prior[u] /
                                torch.unsqueeze(
                                    torch.sum(prior[u], dim=-1),
                                    dim=-1
                                ).repeat(
                                    1, 1, 1, P.WIN_SIZE
                                )
                            ).detach(),
                            series[u]
                        )
                    )
                )

                prior_loss += (
                    torch.mean(
                        my_kl_loss(
                            (
                                prior[u] /
                                torch.unsqueeze(
                                    torch.sum(prior[u], dim=-1),
                                    dim=-1
                                ).repeat(
                                    1, 1, 1, P.WIN_SIZE
                                )
                            ),
                            series[u].detach()
                        )
                    )
                    +
                    torch.mean(
                        my_kl_loss(
                            series[u].detach(),
                            (
                                prior[u] /
                                torch.unsqueeze(
                                    torch.sum(prior[u], dim=-1),
                                    dim=-1
                                ).repeat(
                                    1, 1, 1, P.WIN_SIZE
                                )
                            )
                        )
                    )
                )

            series_loss = series_loss / len(prior)
            prior_loss = prior_loss / len(prior)

            metric = torch.softmax(
                (-series_loss - prior_loss),
                dim=-1
            ) * loss

            test_energy.append(
                metric.detach().cpu().numpy()
            )

            test_labels.append(
                labels.numpy()
            )

    test_energy = np.concatenate(
        test_energy,
        axis=0
    ).reshape(-1)

    test_labels = np.concatenate(
        test_labels,
        axis=0
    ).reshape(-1)

    # Convert anomaly scores into binary predictions
    pred = (test_energy > threshold).astype(int)
    gt = test_labels.astype(int)

    n = min(len(pred), len(gt))

    pred = pred[:n]
    gt = gt[:n]

    # Apply segment-level point-adjust evaluation
    gt, pred = adjustment(gt, pred)

    # Compute evaluation metrics
    accuracy = accuracy_score(gt, pred)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            gt,
            pred,
            average='binary'
        )
    )

    eval_csv = os.path.join(
        P.LOG_PATH,
        "eval_results.csv"
    )

    # Save evaluation results for experiment tracking
    append_csv_row(
        eval_csv,
        {
            "timestamp": timestamp(),
            "run_name": run_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "threshold": threshold,
            "checkpoint_path": save_path
        }
    )

    print("\n  Results — Anomaly Transformer")
    print(f"  Accuracy : {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall   : {recall:.4f}")
    print(f"  F1       : {f1:.4f}")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "threshold": threshold
    }
