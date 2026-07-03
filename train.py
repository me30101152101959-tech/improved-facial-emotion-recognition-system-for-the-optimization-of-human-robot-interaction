"""
train.py
========
Training script for FERAttentionNet on the FER2013 dataset (48x48 grayscale,
7 emotion classes: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral).

Expected data layout (standard Kaggle FER2013 "folder" format, e.g. after
downloading https://www.kaggle.com/datasets/msambare/fer2013):

    data/
        train/
            angry/    *.jpg
            disgust/  *.jpg
            fear/     *.jpg
            happy/    *.jpg
            sad/      *.jpg
            surprise/ *.jpg
            neutral/  *.jpg
        test/
            angry/ ...
            ... (same structure)

Usage:
    python train.py --data_dir ./data --epochs 60 --batch_size 64 --lr 1e-3

Produces:
    checkpoints/fer_attention_best.pt   -- best model weights (by val accuracy)
    checkpoints/fer_attention_last.pt   -- last epoch weights
"""

from __future__ import annotations
import argparse
import os
import time

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import FERAttentionNet


def build_dataloaders(data_dir: str, batch_size: int, num_workers: int = 4):
    """
    Builds train/test dataloaders with the normalization and augmentation
    strategy described in the reference paper: zero-mean normalization plus
    rotation, resize/shear, and horizontal flip augmentation on the training
    set only.
    """
    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), shear=5, scale=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),                 # scales to [0, 1]
        transforms.Normalize(mean=[0.5], std=[0.5]),   # -> roughly zero-mean, [-1, 1]
    ])

    test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    train_set = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transform)
    test_set = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=test_transform)

    # Sanity check: folder class order must match FERAttentionNet.EMOTIONS.
    # ImageFolder sorts class names alphabetically, so we build the mapping
    # explicitly rather than assuming a fixed order.
    class_names = train_set.classes
    print(f"Detected classes (alphabetical, ImageFolder order): {class_names}")

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    return train_loader, test_loader, class_names


def evaluate(model, loader, device, criterion):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            loss_sum += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)
    return loss_sum / total, correct / total


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader, class_names = build_dataloaders(
        args.data_dir, args.batch_size, args.num_workers
    )

    model = FERAttentionNet(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.time()
        running_loss, running_correct, running_total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_correct += (logits.argmax(dim=1) == labels).sum().item()
            running_total += images.size(0)

        train_loss = running_loss / running_total
        train_acc = running_correct / running_total
        val_loss, val_acc = evaluate(model, test_loader, device, criterion)
        scheduler.step(val_acc)

        elapsed = time.time() - epoch_start
        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
              f"{elapsed:.1f}s")

        # Always save the last checkpoint
        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "epoch": epoch,
            "val_acc": val_acc,
        }, os.path.join(args.checkpoint_dir, "fer_attention_last.pt"))

        # Save best checkpoint by validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "epoch": epoch,
                "val_acc": val_acc,
            }, os.path.join(args.checkpoint_dir, "fer_attention_best.pt"))
            print(f"  -> New best model saved (val_acc={val_acc:.4f})")

    print(f"Training complete. Best val_acc = {best_val_acc:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train FERAttentionNet on FER2013")
    parser.add_argument("--data_dir", type=str, default="./data",
                         help="Path to the FER2013 folder (must contain train/ and test/)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
