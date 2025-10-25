# use dataloaders from datasets.py to load frames
# then use the frames to train a model to predict the action with a per-frame model

# train_per_frame.py
import os
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms as T, models

# import your dataset classes from datasets.py (assumes same folder or adjust PYTHONPATH)
from datasets import FrameImageDataset

def get_loaders(root_dir, batch_size, num_workers):
    transform = T.Compose([
        T.Resize((64, 64)),
        T.ToTensor(),
        # optionally normalize if desired (uncomment and set correct mean/std)
        # T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = FrameImageDataset(root_dir=root_dir, split='train', transform=transform)
    val_ds   = FrameImageDataset(root_dir=root_dir, split='val',   transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader

def build_model(num_classes=10, pretrained=False):
    # Use resnet18 but adapt input/size (ResNet expects 224x224 by default but works with 64x64 too)
    model = models.resnet18(pretrained=pretrained)
    # Replace final layer
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def evaluate(model, loader, device, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device, dtype=torch.long)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)
    avg_loss = running_loss / total
    acc = correct / total
    return avg_loss, acc

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader = get_loaders(args.root_dir, args.batch_size, args.num_workers)

    model = build_model(num_classes=args.num_classes, pretrained=args.pretrained)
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

        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device, dtype=torch.long)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            epoch_correct += (preds == labels).sum().item()
            epoch_total += imgs.size(0)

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
            ckpt_path = save_dir / f"best_model_ep{epoch:03d}_acc{val_acc:.4f}.pth"
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_acc': val_acc,
            }, ckpt_path)
            print("Saved best model to", ckpt_path)

    print("Training complete. Best val accuracy:", best_val_acc)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default="/work3/ppar/data/ucf101", help="dataset root dir")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--pretrained", action="store_true", help="use pretrained resnet18")
    args = parser.parse_args()

    train(args)
