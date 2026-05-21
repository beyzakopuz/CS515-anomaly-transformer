
"""
utils.py

Utility helper functions used for:
- CSV experiment logging
- timestamp generation
- experiment tracking
"""

import csv
import os
from datetime import datetime


def append_csv_row(csv_path, row_dict):

    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(row_dict.keys())
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row_dict)


def timestamp():
    """
    Generate formatted timestamp for experiment logs.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
