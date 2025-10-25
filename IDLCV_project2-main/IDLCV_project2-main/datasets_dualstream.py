#!/usr/bin/env python3
"""
datasets_dualstream.py

Dataset for Dual-Stream (RGB + Optical Flow) models.
- RGB frames: from /frames/
- Optical flows: from /flows/ (npy files with 2 channels: [u,v])
"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class DualStreamDataset(Dataset):
    def __init__(self, root_dir, split="train", transform_rgb=None, transform_flow=None, n_frames=10):
        self.root_dir = root_dir
        self.split = split
        self.transform_rgb = transform_rgb
        self.transform_flow = transform_flow
        self.n_frames = n_frames

        self.rgb_root = os.path.join(root_dir, "frames", split)
        self.flow_root = os.path.join(root_dir, "flows", split)

        self.samples = []
        classes = sorted(os.listdir(self.rgb_root))
        self.class_to_idx = {cls: i for i, cls in enumerate(classes)}

        for cls in classes:
            rgb_cls_dir = os.path.join(self.rgb_root, cls)
            flow_cls_dir = os.path.join(self.flow_root, cls)
            if not os.path.isdir(rgb_cls_dir):
                continue
            for video in sorted(os.listdir(rgb_cls_dir)):
                rgb_video_dir = os.path.join(rgb_cls_dir, video)
                flow_video_dir = os.path.join(flow_cls_dir, video)
                if os.path.isdir(rgb_video_dir) and os.path.isdir(flow_video_dir):
                    self.samples.append((rgb_video_dir, flow_video_dir, self.class_to_idx[cls]))

        print(f"[DualStreamDataset] {split} split: {len(self.samples)} videos across {len(classes)} classes.")

    def __len__(self):
        return len(self.samples)

    def _load_rgb_frames(self, folder):
        frame_files = sorted([f for f in os.listdir(folder) if f.endswith(".jpg")])
        selected = frame_files[:self.n_frames]
        frames = []
        for f in selected:
            img = Image.open(os.path.join(folder, f)).convert("RGB")
            if self.transform_rgb:
                img = self.transform_rgb(img)
            frames.append(img)
        return torch.stack(frames, dim=1)  # [C, T, H, W]

    def _load_flow_frames(self, folder):
        flow_files = sorted([f for f in os.listdir(folder) if f.endswith(".npy")])
        flow_files = flow_files[:self.n_frames]
        flows = []

        if len(flow_files) == 0:
            raise RuntimeError(f"No flow files found in {folder}")

        for f in flow_files:
            arr = np.load(os.path.join(folder, f))  # shape (H, W, 2)
            # convert to tensor, permute to [C, H, W]
            flow_tensor = torch.from_numpy(arr).permute(2, 0, 1).float()
            # normalize roughly to [-1,1] if needed
            flow_tensor = (flow_tensor - flow_tensor.mean()) / (flow_tensor.std() + 1e-5)
            # optional resize using transform_flow
            if self.transform_flow:
                flow_tensor = self.transform_flow(flow_tensor)
            flows.append(flow_tensor)
        return torch.stack(flows, dim=1)  # [C, T, H, W]

    def __getitem__(self, idx):
        rgb_path, flow_path, label = self.samples[idx]
        rgb = self._load_rgb_frames(rgb_path)
        flow = self._load_flow_frames(flow_path)
        return rgb, flow, label
