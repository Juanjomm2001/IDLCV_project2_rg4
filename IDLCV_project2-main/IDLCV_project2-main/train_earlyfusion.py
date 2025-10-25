#!/usr/bin/env python3
"""
train_earlyfusion.py

Early-fusion 2D CNN: stack T frames as channels and train a modified ResNet18.
Uses FrameVideoDataset(stack_frames=True) -> tensors shaped [B, C, T, H, W].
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

from datasets import FrameVideoDataset

def get_loaders(root_dir, batch_size, num_workers, img_size):
    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        # ImageNet normalization (good when using pretrained)
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = FrameVideoDataset(root_dir=root_dir, split='train', transform=transform, stack_frames=True)
    val_ds   = FrameVideoDataset(root_dir=root_dir, split='val',   transform=transform, stack_frames=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader

class EarlyFusionResNet(nn.Module):
    def __init__(self, num_classes=10, num_frames=10, pretrained=False):
        super().__init__()
        self.num_frames = num_frames
        base = models.resnet18(pretrained=pretrained)
        # original conv1 weight shape: [64, 3, 7, 7]
        orig_conv1 = base.conv1
        new_in_ch = 3 * num_frames
        # create new conv1
        new_conv1 = nn.Conv2d(new_in_ch, orig_conv1.out_channels,
                              kernel_size=orig_conv1.kernel_size,
                              stride=orig_conv1.stride,
                              padding=orig_conv1.padding,
                              bias=(orig_conv1.bias is not None))
        # initialize new_conv1
        if pretrained:
            # initialize by repeating pretrained weights across time and scaling
            with torch.no_grad():
                w = orig_conv1.weight.data  # [64,3,7,7]
                # repeat along channel dim: (3 -> 3*num_frames)
                w_rep = w.repeat(1, num_frames, 1, 1) / num_frames**0.5
                # if new_conv1 has different in_channels, trim or pad (should match)
                new_conv1.weight.data.copy_(w_rep)
                if orig_conv1.bias is not None:
                    new_conv1.bias.data.copy_(orig_conv1.bias.data)
        else:
            # Kaiming init
            nn.init.kaiming_normal_(new_conv1.weight, mode='fan_out', nonlinearity='relu')
            if new_conv1.bias is not None:
                nn.init.constant_(new_conv1.bias, 0)

        base.conv1 = new_conv1
        # replace final fc
        base.fc = nn.Linear(base.fc.in_features, num_classes)
        self.backbone = base

    def forward(self, x):
        # x: [B, C, T, H, W] -> convert to [B, C*T, H, W]
        B, C, T, H, W = x.shape
        x = x.view(B, C * T, H, W)
        return self.backbone(x)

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
    print("Training early-fusion on", device)

    train_loader, val_loader = get_loaders(args.root_dir, args.batch_size, args.num_workers, args.img_size)

    model = EarlyFusionResNet(num_classes=args.num_classes, num_frames=args.num_frames, pretrained=args.pretrained)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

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

        # save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = save_dir / f"earlyfusion_best_ep{epoch:03d}_acc{val_acc:.4f}.pth"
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
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--num_frames", type=int, default=10)
    parser.add_argument("--img_size", type=int, default=112)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--pretrained", action="store_true")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    train(args)
