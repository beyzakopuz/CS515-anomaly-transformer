
"""
parameters.py

Central configuration file for dataset settings,
model architecture, training hyperparameters,
and experiment paths used throughout the project.
"""

DATA_PATH = "data/SMD" # Dataset configuration
DATASET = "SMD"

# Sliding window and feature dimensions
WIN_SIZE = 100 
INPUT_C = 38
OUTPUT_C = 38

# Training hyperparameters
NUM_EPOCHS = 5
BATCH_SIZE = 64
LR = 1e-4
K = 3

# Anomaly Transformer architecture parameters
D_MODEL = 64
N_HEADS = 8
E_LAYERS = 3
D_FF = 64

# Percentage of points labeled as anomalies during threshold selection
ANORMLY_RATIO = 4.0

# Output directories for checkpoints and experiment logs
MODEL_SAVE_PATH = "checkpoints"
LOG_PATH = "logs"

# Random seed for reproducibility
SEED = 42
