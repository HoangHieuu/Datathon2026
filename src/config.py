"""
Configuration for Datathon 2026 competition.
All random operations must use SEED for reproducibility.
"""

SEED = 42
DATA_DIR = "data/"
OUTPUT_DIR = "output/"

import numpy as np
import random
import os

def set_seed():
    """Set all random seeds for reproducibility."""
    np.random.seed(SEED)
    random.seed(SEED)
    os.environ["PYTHONHASHSEED"] = str(SEED)
