#!/usr/bin/env python3
"""Run method/train_ticon.py unchanged, but pretrain on every slide's features (labels zeroed)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_ticon  # noqa: E402


class AllSlidesFeatureGrid(train_ticon.FeatureGridDataset):
    def __init__(self, npz_path, split):  # split ignored on purpose
        data = np.load(npz_path)
        n = data["labels"].shape[0]
        self.labels = torch.zeros((n, data["labels"].shape[1]), dtype=torch.long)  # labels never used
        self.coords = torch.from_numpy(data["coords"]).float()
        self.features = [torch.from_numpy(data[f"features_{i}"]).float() for i in range(len(data["encoder_dims"]))]


train_ticon.FeatureGridDataset = AllSlidesFeatureGrid
if __name__ == "__main__":
    train_ticon.main()
