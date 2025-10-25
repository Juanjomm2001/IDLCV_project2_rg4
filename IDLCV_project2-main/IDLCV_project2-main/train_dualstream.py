#!/usr/bin/env python3
"""
train_dualstream.py

Train a dual-stream (RGB + optical flow) CNN on UCF101-no-leakage dataset.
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
from torchvision.models import resnet18
import logging

from datasets_dualstream import DualStreamDataset


# ---------------------------------------------------------------------------
# 🧩 Custom transform for tensor-based optical flow
# ---------------------------------------------------------------------------
class ResizeTensorFlow:
    """Resize a flow tensor (C, H, W) using bilinear interpolation."""
    def __init__(self, size):
        self.size = size

    def __call__(self, tensor):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(tensor)}")
        tensor = tensor.unsqueeze(0)  # add batch dim
        tensor = torch.nn.functional.interpolate(
            tensor, size=self.size, mode='bilinear', align_corners=False
        )
        return tensor.squeeze(0)


# ---------------------------------------------------------------------------
# 🧠 Dual-Stream Network Definition
# ---------------------------------------------------------------------------
class DualStreamModel(nn.Module):
    """Late-fusion two-stream ResNet18 network with optical flow support."""
    def __init__(self, num_classes=10, pretrained=True, flow_channels=2, verbose=False):
        super().__init__()
        self.verbose = verbose

        # Support both old and new torchvision API for weights/pretrained
        try:
            # Newer torchvision uses enum weights
            from torchvision.models import ResNet18_Weights
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            self.rgb_stream = resnet18(weights=weights)
            self.flow_stream = resnet18(weights=weights)
        except Exception:
            # Fallback to older API
            logging.debug("Resnet weights enum not available, using legacy pretrained flag")
            self.rgb_stream = resnet18(pretrained=pretrained)
            self.flow_stream = resnet18(pretrained=pretrained)

        # Modify the first conv layer of the flow stream to accept variable channels
        self.flow_stream.conv1 = nn.Conv2d(
            in_channels=flow_channels,  # usually 2 for (u,v) optical flow
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        # Replace classifiers
        self.rgb_stream.fc = nn.Linear(self.rgb_stream.fc.in_features, num_classes)
        self.flow_stream.fc = nn.Linear(self.flow_stream.fc.in_features, num_classes)

    def forward(self, rgb, flow):
        # Dataset returns [C, T, H, W] per sample
        # DataLoader batches to [B, C, T, H, W]
        
        # Basic validation: expect 5D tensors [B, C, T, H, W]
        if rgb.dim() != 5 or flow.dim() != 5:
            raise ValueError(f"Expected 5D input, got RGB: {rgb.dim()}D, Flow: {flow.dim()}D")
        
        # Unpack dimensions - input should be [B, C, T, H, W]
        B = rgb.size(0)
        C_rgb = rgb.size(1)
        T = rgb.size(2)
        H = rgb.size(3)
        W = rgb.size(4)
        
        C_flow = flow.size(1)
        
        if self.verbose:
            print(f"Unpacked dimensions: B={B}, C_rgb={C_rgb}, C_flow={C_flow}, T={T}, H={H}, W={W}")

        # Sanity warnings when verbose
        if self.verbose and C_rgb != 3:
            print(f"WARNING: C_rgb={C_rgb}, expected 3. Dimension order might be wrong!")
        if self.verbose and C_flow not in [2, 20]:  # 20 would be T*C if stacked wrong
            print(f"WARNING: C_flow={C_flow}, expected 2. Dimension order might be wrong!")
        
        # Permute to [B, T, C, H, W]
        rgb = rgb.permute(0, 2, 1, 3, 4).contiguous()
        flow = flow.permute(0, 2, 1, 3, 4).contiguous()

        # Use the permuted shapes (more robust if flow/rgb have different H/W)
        B_r, T_r, C_r, H_r, W_r = rgb.shape
        B_f, T_f, C_f, H_f, W_f = flow.shape

        if self.verbose:
            print(f"After permute: RGB={rgb.shape}, Flow={flow.shape}")

        # Basic consistency checks
        if B_r != B_f:
            raise RuntimeError(f"Batch size mismatch after permute: RGB B={B_r} vs Flow B={B_f}")
        if T_r != T_f:
            raise RuntimeError(f"Temporal length mismatch after permute: RGB T={T_r} vs Flow T={T_f}")
        if H_r != H_f or W_r != W_f:
            raise RuntimeError(f"Spatial size mismatch after permute: RGB HxW={H_r}x{W_r} vs Flow HxW={H_f}x{W_f}")

        # Reshape to [B*T, C, H, W] for batch processing using the permuted dims
        rgb = rgb.view(B_r * T_r, C_r, H_r, W_r)
        flow = flow.view(B_f * T_f, C_f, H_f, W_f)

        if self.verbose:
            print(f"After reshape: RGB={rgb.shape}, Flow={flow.shape}")
        
        # Process through streams
        rgb_logits = self.rgb_stream(rgb)
        flow_logits = self.flow_stream(flow)
        
        # Reshape back and average over time
        num_classes = rgb_logits.shape[1]
        rgb_logits = rgb_logits.view(B, T, num_classes).mean(dim=1)
        flow_logits = flow_logits.view(B, T, num_classes).mean(dim=1)
        
        return (rgb_logits + flow_logits) / 2



# ---------------------------------------------------------------------------
# 🧰 Data loaders
# ---------------------------------------------------------------------------
def get_loaders(root_dir, batch_size, num_workers, img_size, n_frames):
    transform_rgb = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])

    # ❗ Fix: No ToTensor() or Normalize() for tensor-based flow inputs
    transform_flow = ResizeTensorFlow((img_size, img_size))

    train_ds = DualStreamDataset(root_dir, "train", transform_rgb, transform_flow, n_frames)
    val_ds = DualStreamDataset(root_dir, "val", transform_rgb, transform_flow, n_frames)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# 🧮 Evaluation loop
# ---------------------------------------------------------------------------
def evaluate(model, loader, device, criterion):
    model.eval()
    total, correct, running_loss = 0, 0, 0.0
    with torch.no_grad():
        for rgb, flow, labels in loader:
            rgb, flow, labels = rgb.to(device), flow.to(device), labels.to(device)
            outputs = model(rgb, flow)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * rgb.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += rgb.size(0)
    return running_loss / total, correct / total


# ---------------------------------------------------------------------------
# 🚀 Training loop
# ---------------------------------------------------------------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training Dual-Stream on", device)

    train_loader, val_loader = get_loaders(
        args.root_dir, args.batch_size, args.num_workers,
        args.img_size, args.num_frames
    )

    model = DualStreamModel(num_classes=args.num_classes, pretrained=args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        t0 = time.time()

        for rgb, flow, labels in train_loader:
            rgb, flow, labels = rgb.to(device), flow.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(rgb, flow)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * rgb.size(0)
            total_correct += (outputs.argmax(1) == labels).sum().item()
            total_samples += rgb.size(0)

        scheduler.step()
        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples
        val_loss, val_acc = evaluate(model, val_loader, device, criterion)

        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = save_dir / f"dualstream_best_ep{epoch:03d}_acc{val_acc:.4f}.pth"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_acc": val_acc,
            }, ckpt_path)
            print("✅ Saved best model to", ckpt_path)

    print("\nTraining complete. 🏁 Best val acc:", best_val_acc)


# ---------------------------------------------------------------------------
# ⚙️ CLI Arguments
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root_dir", type=str, required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--num_classes", type=int, default=10)
    p.add_argument("--img_size", type=int, default=112)
    p.add_argument("--num_frames", type=int, default=10)
    p.add_argument("--save_dir", type=str, default="./checkpoints")
    p.add_argument("--pretrained", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    args = parse_args()
    train(args)
