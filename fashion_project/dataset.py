"""
Data loading, preprocessing, encoding, and dataloader creation.
All constants are imported from `config.py`.
"""

import os
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import torchvision.transforms as T

from config import (
    CSV_PATH,
    IMAGE_DIR,
    TABULAR_COLS,
    TARGET_COL,
    ENCODER_PATH,
    TEST_SIZE,
    RANDOM_STATE,
    IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    BATCH_SIZE,
    NUM_WORKERS,
)


def _load_and_prepare() -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Load CSV, filter missing images, fill NaNs, encode categorical features.

    Returns:
        paths, X_tab, y, num_tabular_features, num_classes
    """
    df = pd.read_csv(CSV_PATH, on_bad_lines="skip")

    # build image path and filter missing files
    df["img_path"] = df["id"].apply(lambda x: os.path.join(IMAGE_DIR, f"{x}.jpg"))
    df = df[df["img_path"].apply(os.path.exists)].reset_index(drop=True)
    print(f"Valid rows: {len(df)}")

    # fill NaNs BEFORE encoding
    for col in TABULAR_COLS:
        df[col] = df[col].fillna("Unknown")

    # Remove classes with fewer than 2 samples first (can't stratify split)
    counts = df[TARGET_COL].value_counts()
    keep_classes = counts[counts >= 2].index.tolist()
    if len(keep_classes) < counts.size:
        df = df[df[TARGET_COL].isin(keep_classes)].reset_index(drop=True)
        print(f"Filtered rare classes. New rows: {len(df)}")

    # Now fit encoders on the filtered dataset so labels are contiguous
    encoders = {}

    target_le = LabelEncoder()
    df[TARGET_COL] = target_le.fit_transform(df[TARGET_COL].astype(str))
    encoders["target"] = target_le

    for col in TABULAR_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    joblib.dump(encoders, ENCODER_PATH)
    print(f"Encoders saved to {ENCODER_PATH}")

    X_tab = df[TABULAR_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.int64)
    paths = df["img_path"].values

    num_tabular_features = X_tab.shape[1]
    num_classes = len(np.unique(y))
    return paths, X_tab, y, num_tabular_features, num_classes


def _build_transforms():
    train_transform = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    val_transform = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return train_transform, val_transform


class FashionDataset(Dataset):
    """Dataset that returns (image_tensor, tabular_tensor, label)."""

    def __init__(self, img_paths, tabular_data, labels, transform=None):
        self.img_paths = img_paths
        self.tabular_data = tabular_data
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        img = self.transform(img)
        tab = torch.tensor(self.tabular_data[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, tab, label


def get_dataloaders():
    """Return train and test dataloaders and dataset metadata.

    Returns:
        train_loader, test_loader, num_tabular_features, num_classes
    """
    paths, X_tab, y, num_tabular_features, num_classes = _load_and_prepare()

    # stratified split
    (
        paths_train,
        paths_test,
        X_tab_train,
        X_tab_test,
        y_train,
        y_test,
    ) = train_test_split(
        paths,
        X_tab,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_transform, val_transform = _build_transforms()

    train_ds = FashionDataset(paths_train, X_tab_train, y_train, transform=train_transform)
    test_ds = FashionDataset(paths_test, X_tab_test, y_test, transform=val_transform)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    return train_loader, test_loader, num_tabular_features, num_classes

