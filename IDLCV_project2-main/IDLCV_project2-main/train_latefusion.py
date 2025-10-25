#!/usr/bin/env python3
"""
train_latefusion.py

Late-fusion training script:
- Uses FrameVideoDataset with stack_frames=True -> frames tensor shape:
  [batch, channels, n_frames, H, W]
- Applies a shared CNN backbone to each frame, averages logits across frames,
  and computes CrossEntropyLoss on the video-level prediction.

Usage (example):
python train_latefusion.py \
  --root_dir /zhome/0c/9/212141/project2/ufc10 \
  --epochs 20 --batch_size 8 --lr 1e-2 --save_dir ./checkpoints
"""

import os
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms as T, models

# import your dataset (assumes datasets.py is in same folder or PYTHONPATH contains project dir)
from datasets import FrameVideoDataset

class LateFusionModel(nn.Module):
    def __init__(self, num_classes=10, pretrained=False):
        super().__init__()
        # Use ResNet18 as per-frame backbone
        backbone = models.resnet18(pretrained=pretrained)
        # remove final fc and keep backbone up to the penultimate layer
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])  # outputs [B, 512, 1, 1]
        feat_dim = backbone.fc.in_features  # 512 for resnet18
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        # x: [B, C, F, H, W]
        B, C, F, H, W = x.shape
        # reshape to process frames: (B*F, C, H, W)
        x = x.permute(0, 2, 1, 3, 4).reshape(B * F, C, H, W)
        feats = self.feature_extractor(x)          # [B*F, feat_dim, 1, 1]
        feats = feats.view(B, F, -1)              # [B, F, feat_dim]
        logits = self.classifier(feats)           # [B, F, num_classes]
        # late fusion: average logits (or average probs)
        logits_mean = logits.mean(dim=1)          # [B, num_classes]
        return logits_mean, logits  # return per-video logits and per-frame logits (optional)

def get_loaders(root_dir, batch_size, num_workers, img_size=(112,112), split_names=('train','val')):
    transform = T.Compose([
        T.Resize(img_size),
        T.ToTensor()
    ])

    train_ds = FrameVideoDataset(root_dir=root_dir, split=split_names[0], transform=transform, stack_frames=True)
    val_ds   = FrameVideoDataset(root_dir=root_dir, split=split_names[1], transform=transform, stack_frames=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader

def evaluate(model, loader, device, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for frames, labels in loader:
            frames = frames.to(device)   # [B, C, F, H, W]
            labels = labels.to(device, dtype=torch.long)
            outputs, _ = model(frames)   # [B, num_classes]
            loss = criterion(outputs, labels)
            running_loss += loss.item() * frames.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += frames.size(0)
    avg_loss = running_loss / total
    acc = correct / total
    return avg_loss, acc

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader = get_loaders(args.root_dir, args.batch_size, args.num_workers,
                                           img_size=(args.img_size, args.img_size),
                                           split_names=(args.split, args.val_split))

    model = LateFusionModel(num_classes=args.num_classes, pretrained=args.pretrained)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    best_val_acc = 0.0
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0
        t0 = time.time()

        for frames, labels in train_loader:
            # frames: [B, C, F, H, W]
            frames = frames.to(device)
            labels = labels.to(device, dtype=torch.long)

            optimizer.zero_grad()
            outputs, _ = model(frames)  # [B, num_classes]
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
            ckpt_path = save_dir / f"best_latefusion_ep{epoch:03d}_acc{val_acc:.4f}.pth"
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
    parser.add_argument("--root_dir", type=str, required=True, help="dataset root dir (contains metadata/ and videos/ and frames/)")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--val_split", type=str, default="val")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--img_size", type=int, default=112, help="resize short side to this (square)")
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--pretrained", action="store_true")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    train(args)
