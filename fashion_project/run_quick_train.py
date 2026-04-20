import time
import torch
import torch.nn as nn
from torch.optim import Adam
from itertools import islice

from dataset import get_dataloaders
from model import FusionModel
from config import LR, WEIGHT_DECAY, MODEL_PATH


def run_quick(max_batches=50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_loader, test_loader, num_tab, num_cls = get_dataloaders()
    model = FusionModel(num_tab, num_cls).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    model.train()
    total_loss = 0.0
    total = 0
    correct = 0
    start = time.time()

    for i, (images, tabs, labels) in enumerate(train_loader):
        if i >= max_batches:
            break
        images = images.to(device)
        tabs = tabs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images, tabs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = total_loss / total
    train_acc = 100.0 * correct / total
    elapsed = time.time() - start
    print(f"Quick Train -> batches: {min(i+1, max_batches)} | loss: {train_loss:.4f} | acc: {train_acc:.2f}% | time: {elapsed:.1f}s")

    # save a checkpoint
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Saved quick model to {MODEL_PATH}")

    # quick eval on a few test batches
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for j, (images, tabs, labels) in enumerate(islice(test_loader, 20)):
            images = images.to(device)
            tabs = tabs.to(device)
            labels = labels.to(device)
            outputs = model(images, tabs)
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    val_acc = 100.0 * correct / total if total > 0 else 0.0
    print(f"Quick Eval -> batches: {j+1} | val_acc: {val_acc:.2f}%")


if __name__ == '__main__':
    run_quick(50)
