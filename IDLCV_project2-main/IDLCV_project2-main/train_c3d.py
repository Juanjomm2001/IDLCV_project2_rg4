#!/usr/bin/env python3
"""
train_c3d.py

3D CNN baseline using torchvision.models.video.r3d_18
FrameVideoDataset must return [B, C, T, H, W] (stack_frames=True).
"""

import os
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.models.video import r3d_18

from datasets import FrameVideoDataset

def get_loaders(root_dir, batch_size, num_workers, img_size):
    # r3d_18 pretrained uses some slightly different normalization; these are common.
    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.43216, 0.394666, 0.37645],
                    std=[0.22803, 0.22145, 0.216989]),
    ])

    train_ds = FrameVideoDataset(root_dir=root_dir, split='train', transform=transform, stack_frames=True)
    val_ds   = FrameVideoDataset(root_dir=root_dir, split='val',   transform=transform, stack_frames=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader

def build_model(num_classes=10, pretrained=False):
    model = r3d_18(pretrained=pretrained)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def evaluate(model, loader, device, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for frames, labels in loader:
            frames = frames.to(device)
            labels = labels.to(device, dtype=torch.long)
            outputs = model(frames)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * frames.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += frames.size(0)
    return running_loss / total, correct / total

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training 3D CNN on", device)

    train_loader, val_loader = get_loaders(args.root_dir, args.batch_size, args.num_workers, args.img_size)
    model = build_model(num_classes=args.num_classes, pretrained=args.pretrained).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0
        t0 = time.time()

        for frames, labels in train_loader:
            frames = frames.to(device)
            labels = labels.to(device, dtype=torch.long)

            optimizer.zero_grad()
            outputs = model(frames)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * frames.size(0)
            preds = outputs.argmax(dim=1)
            epoch_correct += (preds == labels).sum().item()
            epoch_total += frames.size(0)

        scheduler.step()
        train_loss = epoch_loss / epoch_total
        train_acc = epoch_correct / epoch_total

        val_loss, val_acc = evaluate(model, val_loader, device, criterion)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:03d}/{args.epochs:03d}  "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}  "
              f"time={elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = save_dir / f"c3d_best_ep{epoch:03d}_acc{val_acc:.4f}.pth"
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_acc': val_acc,
                'args': vars(args)
            }, ckpt_path)
            print("Saved best model to", ckpt_path)

    print("Training complete. Best val accuracy:", best_val_acc)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--img_size", type=int, default=112)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--pretrained", action="store_true")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    train(args)
