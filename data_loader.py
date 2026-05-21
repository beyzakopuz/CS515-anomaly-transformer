"""
data_loader.py
==============
SMD data loader adapted from the official Anomaly Transformer repo.
Source: https://github.com/thuml/Anomaly-Transformer

Changes from original:
  - Kept only SMDSegLoader (we use SMD dataset only)
  - StandardScaler normalization preserved (same as official)
  - Four modes: 'train', 'val', 'test', 'thre'
      train : training windows (shuffled)
      val   : last 20% of training data (for early stopping)
      test  : test windows with labels
      thre  : non-overlapping test windows (for threshold selection)
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

import parameters as P


class SMDSegLoader(Dataset):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode     = mode
        self.step     = step
        self.win_size = win_size
        self.scaler   = StandardScaler()

        # Load and normalise training data
        data = np.load(data_path + "/SMD_train.npy")
        self.scaler.fit(data)
        data       = self.scaler.transform(data)

        # Load and normalise test data using train scaler (no leakage)
        test_data  = np.load(data_path + "/SMD_test.npy")
        self.test  = self.scaler.transform(test_data)
        self.train = data

        # Validation = last 20 % of training data
        data_len  = len(self.train)
        self.val  = self.train[int(data_len * 0.8):]

        self.test_labels = np.load(data_path + "/SMD_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif self.mode == "val":
            return (self.val.shape[0]   - self.win_size) // self.step + 1
        elif self.mode == "test":
            return (self.test.shape[0]  - self.win_size) // self.step + 1
        else:  # 'thre' — non-overlapping windows over test set
            return (self.test.shape[0]  - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return (np.float32(self.train[index : index + self.win_size]),
                    np.float32(self.test_labels[0 : self.win_size]))
        elif self.mode == "val":
            return (np.float32(self.val[index : index + self.win_size]),
                    np.float32(self.test_labels[0 : self.win_size]))
        elif self.mode == "test":
            return (np.float32(self.test[index : index + self.win_size]),
                    np.float32(self.test_labels[index : index + self.win_size]))
        else:  # 'thre'
            start = index // self.step * self.win_size
            return (np.float32(self.test[start : start + self.win_size]),
                    np.float32(self.test_labels[start : start + self.win_size]))


def get_loader_segment(data_path, batch_size, win_size=100, step=100,
                       mode='train', dataset='SMD'):
    """
    Returns a DataLoader for the requested mode.

    mode options:
      'train' — overlapping windows, shuffled
      'val'   — overlapping windows, not shuffled
      'test'  — overlapping windows, not shuffled, includes labels
      'thre'  — non-overlapping windows for threshold selection
    """
    ds      = SMDSegLoader(data_path, win_size, step, mode)
    shuffle = (mode == 'train')
    loader  = DataLoader(dataset=ds, batch_size=batch_size,
                         shuffle=shuffle, num_workers=0)
    return loader
