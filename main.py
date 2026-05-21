
"""
main.py

Entry point for training and evaluating the Anomaly Transformer.

This module handles:
- command-line experiment configuration
- hyperparameter overrides
- reproducibility setup
- training execution
- evaluation execution
"""

import argparse
import random
import numpy as np
import torch

import parameters as P
from train import train_model
from test import evaluate_model

# Ensure reproducibility across training runs
def set_seed(seed):

    """
    Set random seeds for reproducible experiments.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# Parse configurable experiment parameters from command line
def parse_args():
    """
    Override default hyperparameters using command-line inputs.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["train", "test", "all"],
        default="all"
    )

    parser.add_argument("--d_model", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--k", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--e_layers", type=int)
    parser.add_argument("--d_ff", type=int)

    return parser.parse_args()

# Override default hyperparameters defined in parameters.py
def apply_overrides(args):
    """
    Override default hyperparameters using command-line inputs.
    """
    if args.d_model is not None:
        P.D_MODEL = args.d_model

    if args.batch_size is not None:
        P.BATCH_SIZE = args.batch_size

    if args.lr is not None:
        P.LR = args.lr

    if args.k is not None:
        P.K = args.k

    if args.epochs is not None:
        P.NUM_EPOCHS = args.epochs

    if args.e_layers is not None:
        P.E_LAYERS = args.e_layers

    if args.d_ff is not None:
        P.D_FF = args.d_ff

# Generate unique experiment identifier for checkpoints and logs
def get_run_name():
    """
    Generate a unique identifier for checkpoints and logs.
    """
    return (
        f"d{P.D_MODEL}_"
        f"bs{P.BATCH_SIZE}_"
        f"lr{P.LR}_"
        f"k{P.K}_"
        f"el{P.E_LAYERS}_"
        f"df{P.D_FF}"
    )


def main():
    """
    Execute training and evaluation pipeline.
    """
    args = parse_args()

    apply_overrides(args)

    # Automatically select GPU if available, otherwise use CPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    run_name = get_run_name()

    print("\n" + "=" * 60)
    print("  Anomaly Transformer — Time Series Anomaly Detection")
    print(f"  Dataset : {P.DATASET}  |  Device : {device}")
    print(f"  Mode    : {args.mode}")
    print(f"  Run     : {run_name}")
    print("=" * 60 + "\n")

    set_seed(P.SEED)

    # Execute training and/or evaluation pipeline
    if args.mode in ("train", "all"):
        train_model(device, run_name)

    if args.mode in ("test", "all"):
        evaluate_model(device, run_name)


if __name__ == "__main__":
    main()
