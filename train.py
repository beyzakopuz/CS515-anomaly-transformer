
"""
train.py

Train the Anomaly Transformer model for multivariate
time series anomaly detection.

This module handles:
- model training
- minimax optimization
- association discrepancy learning
- validation evaluation
- checkpoint saving
- experiment logging
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn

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


def adjust_learning_rate(optimizer, epoch, lr_):
    """
    Apply step-wise learning rate decay during training.
    """
    # Reduce learning rate every 5 epochs
    lr = lr_ * (0.5 ** ((epoch - 1) // 5))

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


def train_model(device, run_name):
    """
    Train Anomaly Transformer using minimax optimization.
    """

    print("=" * 60)
    print("  Training: Anomaly Transformer")
    print("=" * 60)

    os.makedirs(P.MODEL_SAVE_PATH, exist_ok=True)
    os.makedirs(P.LOG_PATH, exist_ok=True)

    # Load training dataset using sliding-window segmentation
    train_loader = get_loader_segment(
        P.DATA_PATH,
        batch_size=P.BATCH_SIZE,
        win_size=P.WIN_SIZE,
        step=1,
        mode="train",
        dataset=P.DATASET
    )

    # Load validation dataset for model selection
    val_loader = get_loader_segment(
        P.DATA_PATH,
        batch_size=P.BATCH_SIZE,
        win_size=P.WIN_SIZE,
        step=1,
        mode="val",
        dataset=P.DATASET
    )

    # Initialize Anomaly Transformer architecture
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

    # Adam optimizer used in the original paper
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=P.LR
    )

    # Reconstruction loss
    criterion = nn.MSELoss()

    best_val_loss = float("inf")

    save_path = os.path.join(
        P.MODEL_SAVE_PATH,
        f"anomaly_transformer_{run_name}.pt"
    )

    log_csv = os.path.join(
        P.LOG_PATH,
        "train_log.csv"
    )

    # Main training loop
    for epoch in range(1, P.NUM_EPOCHS + 1):

        model.train()

        train_losses = []

        start = time.time()

        # Update learning rate schedule
        adjust_learning_rate(
            optimizer,
            epoch,
            P.LR
        )

        for input_data, _ in train_loader:

            x = input_data.float().to(device)

            # Clear gradients from previous optimization step
            optimizer.zero_grad()

            # Forward pass through Anomaly Transformer
            output, series, prior, _ = model(x)

            # Association discrepancy losses
            series_loss = 0.0
            prior_loss = 0.0

            for u in range(len(prior)):

                series_loss += (
                    torch.mean(
                        my_kl_loss(
                            series[u],
                            (
                                prior[u] /  # Normalize Gaussian prior-association distribution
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

            # Reconstruction error between input and reconstructed sequence
            rec_loss = criterion(output, x)

            # Minimize phase:
            # Prior-association attempts to approximate
            # learned series-association patterns
            loss1 = rec_loss - P.K * series_loss
            loss1.backward()  # Backpropagation for minimize phase
            optimizer.step()

            optimizer.zero_grad()

            # Second forward pass for maximize phase
            output, series, prior, _ = model(x)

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

            rec_loss = criterion(output, x)

            # Maximize phase:
            # Enlarge association discrepancy under reconstruction constraints
            loss2 = rec_loss + P.K * prior_loss
            loss2.backward()  # Backpropagation for maximize phase
            optimizer.step()

            train_losses.append(rec_loss.item())
        
        # Evaluate model on validation dataset
        model.eval()

        val_losses = []

        # Disable gradient computation during validation
        with torch.no_grad():

            for input_data, _ in val_loader:

                x = input_data.float().to(device)

                output, _, _, _ = model(x)

                val_loss = criterion(output, x)

                val_losses.append(val_loss.item())

        # Compute average epoch losses
        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)

        elapsed = time.time() - start

        print(
            f"  Epoch {epoch:3d}/{P.NUM_EPOCHS}  "
            f"train={train_loss:.5f}  "
            f"val={val_loss:.5f}  "
            f"({elapsed:.0f}s)"
        )

        # Save training metrics for experiment tracking
        append_csv_row(
            log_csv,
            {
                "timestamp": timestamp(),
                "run_name": run_name,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "checkpoint_path": save_path
            }
        )

        # Save checkpoint with best validation performance
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                save_path
            )

            print(
                f"             ✓ Best model saved → {save_path}"
            )

    print("Training complete.\n")

    return model
