"""Training script for FusionModel using image + tabular data."""

import os
import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from torch.optim import Adam

from config import (
    LR,
    EPOCHS,
    WEIGHT_DECAY,
    MODEL_PATH,
    CONFUSION_IMG_PATH,
    CURVES_IMG_PATH,
    MASTER_CATEGORIES,
)

# determine device at runtime (keep config.py clean)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)
from dataset import get_dataloaders
from model import FusionModel


def train():
    train_loader, test_loader, num_tab, num_cls = get_dataloaders()
    model = FusionModel(num_tab, num_cls).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    train_losses = []
    train_accs = []
    val_accs = []
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        start = time.time()

        for images, tabular, labels in train_loader:
            images = images.to(DEVICE)
            tabular = tabular.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images, tabular)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_acc = 100.0 * correct / total

        # validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, tabular, labels in test_loader:
                images = images.to(DEVICE)
                tabular = tabular.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(images, tabular)
                preds = outputs.argmax(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = 100.0 * correct / total

        scheduler.step()

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {train_loss:.4f} |"
            f" Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  Best model saved! Val Acc: {val_acc:.2f}%")

    # After training: evaluation using best model
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()

        all_preds = []
        all_labels = []
        with torch.no_grad():
            for images, tabular, labels in test_loader:
                images = images.to(DEVICE)
                tabular = tabular.to(DEVICE)
                outputs = model(images, tabular)
                preds = outputs.argmax(1).cpu().numpy()
                all_preds.extend(preds.tolist())
                all_labels.extend(labels.numpy().tolist())

        print(classification_report(all_labels, all_preds, target_names=MASTER_CATEGORIES))

        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=MASTER_CATEGORIES, yticklabels=MASTER_CATEGORIES)
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(CONFUSION_IMG_PATH)
        print(f"Saved: {CONFUSION_IMG_PATH}")

        # training curves
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(train_losses, label="Train Loss")
        ax1.set_title("Loss vs Epochs")
        ax2.plot(train_accs, label="Train Acc")
        ax2.plot(val_accs, label="Val Acc")
        ax2.set_title("Accuracy vs Epochs")
        ax2.legend()
        plt.savefig(CURVES_IMG_PATH)
        print(f"Saved: {CURVES_IMG_PATH}")


if __name__ == "__main__":
    train()
