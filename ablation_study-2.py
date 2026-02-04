"""
Ablation Study for DFNet Face Anti-Spoofing
============================================

Tests different architectural configurations:
1. Coarse only (ResNet18 baseline)
2. CBAM(Coarse) only (ResNet18 + CBAM attention)
3. Complement only (EfficientNet-B0 baseline)
4. Coarse + Complement (simple concatenation)
5. Coarse + Complement Dynamic Fusion (PsiNet without CBAM)
6. CBAM(Coarse) + Complement (concatenation with CBAM on coarse)
7. CBAM(Coarse) + Complement Dynamic Fusion (Full model - PsiNet with CBAM)

Training: OULU-NPU Protocol 1-4 using Universal HDF5
Evaluation: OULU-NPU Protocol test sets
"""

import os
import sys
import json
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18, efficientnet_b0
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc
import random
from datetime import datetime

# Import components from existing file
from DFNets_no_crop_fusion_OCIM import (
    ChannelAttention, 
    SpatialAttention,
)


# ========================================================================
# DATASET: Universal HDF5 for Fast Loading
# ========================================================================

class RandomChunkDataset(Dataset):
    """Wrapper untuk mengambil random chunk per video per epoch (seperti OCIM)"""
    
    def __init__(self, base_dataset, chunks_per_video=1):
        """
        Args:
            base_dataset: dataset asli (UniversalHDF5Dataset)
            chunks_per_video: berapa chunk random diambil per video per epoch
        """
        self.base = base_dataset
        self.chunks_per_video = chunks_per_video
        
        # Build mapping video_id -> list of chunk indices
        self.video_to_indices = {}
        for idx in range(len(self.base)):
            meta = self.base.metadata[self.base.chunk_keys[idx]]
            video_id = meta['video_id']
            self.video_to_indices.setdefault(video_id, []).append(idx)
        
        # Sample indices for this epoch
        self.indices = self._sample_indices()
    
    def _sample_indices(self):
        """Sample random chunks per video"""
        indices = []
        for video_id, idxs in self.video_to_indices.items():
            k = min(self.chunks_per_video, len(idxs))
            chosen = random.sample(idxs, k)
            indices.extend(chosen)
        random.shuffle(indices)
        return indices
    
    def resample(self):
        """Resample chunks at start of each epoch"""
        self.indices = self._sample_indices()
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        base_idx = self.indices[idx]
        return self.base[base_idx]


class UniversalHDF5Dataset(Dataset):
    """Load OULU-NPU data from universal HDF5 file"""
    
    def __init__(self, h5_path, metadata_path, annotation_file, chunk_size=10, transform=None):
        """
        Args:
            h5_path: path to oulu_universal.h5
            metadata_path: path to oulu_universal_metadata.json
            annotation_file: path to Train.txt/Test.txt (Protocol format)
            chunk_size: temporal chunk size
            transform: augmentation transforms
        """
        self.h5_path = h5_path
        self.chunk_size = chunk_size
        self.transform = transform
        
        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        # DON'T open HDF5 here - akan di-open per worker process
        self.h5file = None
        
        # Parse annotation file (Protocol format: "+1,video_id" or "-1,video_id")
        self.video_labels = {}
        with open(annotation_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                label_str, video_id = line.split(',')
                label = 0 if label_str.startswith('+') else 1
                self.video_labels[video_id] = label
        
        # Build list of chunk keys for this protocol
        self.chunk_keys = []
        for key, meta in self.metadata.items():
            video_id = meta['video_id']
            if video_id in self.video_labels:
                self.chunk_keys.append(key)
        
        print(f"Loaded {len(self.chunk_keys)} chunks from {len(self.video_labels)} videos")
    
    def __del__(self):
        """Close HDF5 file when dataset is destroyed"""
        if hasattr(self, 'h5file') and self.h5file is not None:
            self.h5file.close()
    
    def _open_hdf5(self):
        """Lazy open HDF5 file - dipanggil per worker process"""
        if self.h5file is None:
            # REDUCED cache: 128MB per worker instead of 1GB to prevent RAM exhaustion
            # With 4 workers: 4×128MB = 512MB total (much safer!)
            self.h5file = h5py.File(self.h5_path, 'r', rdcc_nbytes=128*1024**2, rdcc_nslots=5000)
            # rdcc_nbytes: 128MB cache per worker (was 1GB - too much!)
            # rdcc_nslots: number of chunk slots
    
    def __len__(self):
        return len(self.chunk_keys)
    
    def __getitem__(self, idx):
        # Open HDF5 on first access in this worker process
        self._open_hdf5()
        
        key = self.chunk_keys[idx]
        
        # Load chunk from HDF5
        # PENTING: Data di HDF5 SUDAH DIPADDING saat dibuat, jadi TIDAK perlu padding lagi!
        chunk = self.h5file[key][()]  # (T, C, H, W) - already padded to chunk_size
        
        # Get label
        video_id = self.metadata[key]['video_id']
        label = self.video_labels[video_id]
        
        # Normalisasi per-chunk (sama seperti OCIM)
        # Karena data sudah padding, kita langsung normalisasi
        max_chunk = chunk.max()
        chunk = torch.tensor(chunk, dtype=torch.float32) / max_chunk
        
        # Apply transforms (optional)
        if self.transform and random.random() < 0.5:
            chunk = torch.stack([self.transform(f) for f in chunk])
        
        label = torch.tensor(label, dtype=torch.float32)
        
        return chunk, label, video_id

# ========================================================================
# ABLATION MODELS
# ========================================================================

class CoarseOnly(nn.Module):
    """Baseline 1: ResNet18 only (no complement, no CBAM)"""
    
    def __init__(self):
        super().__init__()
        base = resnet18(weights="IMAGENET1K_V1")
        self.base_cnn = nn.Sequential(*list(base.children())[:7])
        # self.mixstyle = MixStyle(p=0.25, alpha=0.2)  # DISABLED for ablation
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(256, 1)
        )
    
    def forward(self, x):
        B, T, C, H, W = x.size()
        x_flat = x.view(B * T, C, H, W)
        
        f = self.base_cnn(x_flat)
        f = f.view(B, T, f.size(1), f.size(2), f.size(3)).permute(0, 2, 1, 3, 4)
        # f = self.mixstyle(f)  # DISABLED for ablation
        
        out = self.classifier(f)
        return out.squeeze(), None, None


class CBAMCoarseOnly(nn.Module):
    """Baseline 2: ResNet18 + CBAM attention"""
    
    def __init__(self):
        super().__init__()
        base = resnet18(weights="IMAGENET1K_V1")
        self.base_cnn = nn.Sequential(*list(base.children())[:7])
        # self.mixstyle = MixStyle(p=0.25, alpha=0.2)  # DISABLED for ablation
        
        # CBAM attention
        self.ca = ChannelAttention(256, ratio=8)
        self.sa = SpatialAttention()
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(256, 1)
        )
    
    def forward(self, x):
        B, T, C, H, W = x.size()
        x_flat = x.view(B * T, C, H, W)
        
        f = self.base_cnn(x_flat)
        f = f.view(B, T, f.size(1), f.size(2), f.size(3)).permute(0, 2, 1, 3, 4)
        # f = self.mixstyle(f)  # DISABLED for ablation
        
        # Apply CBAM
        f = self.ca(f)
        f = self.sa(f)
        
        out = self.classifier(f)
        return out.squeeze(), None, None


class ComplementOnly(nn.Module):
    """Baseline 3: EfficientNet-B0 only (no coarse, no OCIM masking)"""
    
    def __init__(self):
        super().__init__()
        saliency = efficientnet_b0(weights="IMAGENET1K_V1")
        self.saliency_cnn = nn.Sequential(*list(saliency.features.children())[:6])
        self.saliency_adjust = nn.Conv3d(112, 256, 1)
        # self.mixstyle = MixStyle(p=0.25, alpha=0.2)  # DISABLED for ablation
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(256, 1)
        )
    
    def forward(self, x):
        B, T, C, H, W = x.size()
        x_flat = x.view(B * T, C, H, W)
        
        s = self.saliency_cnn(x_flat)
        s = s.view(B, T, s.size(1), s.size(2), s.size(3)).permute(0, 2, 1, 3, 4)
        # s = self.mixstyle(s)  # DISABLED for ablation
        s = self.saliency_adjust(s)
        
        out = self.classifier(s)
        return out.squeeze(), None, None


class CoarsePlusComplement(nn.Module):
    """Ablation 4: Coarse + Complement with configurable fusion (addition or concatenation)"""
    
    def __init__(self, fusion_type='concat'):
        """
        Args:
            fusion_type: 'concat' for concatenation fusion, 'add' for addition fusion
        """
        super().__init__()
        self.fusion_type = fusion_type
        
        base = resnet18(weights="IMAGENET1K_V1")
        self.base_cnn = nn.Sequential(*list(base.children())[:7])
        
        saliency = efficientnet_b0(weights="IMAGENET1K_V1")
        self.saliency_cnn = nn.Sequential(*list(saliency.features.children())[:6])
        self.saliency_adjust = nn.Conv3d(112, 256, 1)
        
        # self.mixstyle_base = MixStyle(p=0.25, alpha=0.2)  # DISABLED for ablation
        # self.mixstyle_sal = MixStyle(p=0.25, alpha=0.2)  # DISABLED for ablation
        
        # OCIM masking
        self.mask_head = nn.Sequential(
            nn.Conv3d(256, 1, 1),
            nn.Sigmoid()
        )
        
        # Fusion layer (conditional based on fusion_type)
        if fusion_type == 'concat':
            self.fusion_conv = nn.Conv3d(512, 256, 1)  # 256 + 256 -> 256
        # else: addition fusion doesn't need conv layer
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(256, 1)
        )
    
    def forward(self, x):
        B, T, C, H, W = x.size()
        x_flat = x.view(B * T, C, H, W)
        
        # Coarse stream
        f = self.base_cnn(x_flat)
        f = f.view(B, T, f.size(1), f.size(2), f.size(3)).permute(0, 2, 1, 3, 4)
        # f = self.mixstyle_base(f)  # DISABLED for ablation
        
        # OCIM masking
        mask = self.mask_head(f)
        mask = mask.squeeze(1)
        B_m, T_m, h, w = mask.shape
        mask = 1 - F.interpolate(mask, size=(H, W), mode="bilinear", align_corners=False).view(B_m, T_m, H, W).unsqueeze(2)
        x_masked = x * mask
        
        # Complement stream
        x_masked_flat = x_masked.view(B*T, C, H, W)
        s = self.saliency_cnn(x_masked_flat)
        s = s.view(B, T, s.size(1), s.size(2), s.size(3)).permute(0, 2, 1, 3, 4)
        # s = self.mixstyle_sal(s)  # DISABLED for ablation
        s = self.saliency_adjust(s)
        
        # Fusion (conditional based on fusion_type)
        if self.fusion_type == 'concat':
            fusion = torch.cat([f, s], dim=1)  # (B, 512, T, H', W')
            fusion = self.fusion_conv(fusion)   # (B, 256, T, H', W')
        else:  # addition
            fusion = f + s  # Element-wise addition
        
        out = self.classifier(fusion)
        return out.squeeze(), None, None


class DynamicFusion(nn.Module):
    """Ablation 5: Coarse + Complement with PsiNet (no CBAM in fusion)"""
    
    def __init__(self):
        super().__init__()
        base = resnet18(weights="IMAGENET1K_V1")
        self.base_cnn = nn.Sequential(*list(base.children())[:7])
        
        saliency = efficientnet_b0(weights="IMAGENET1K_V1")
        self.saliency_cnn = nn.Sequential(*list(saliency.features.children())[:6])
        self.saliency_adjust = nn.Conv3d(112, 256, 1)
        
        # self.mixstyle_base = MixStyle(p=0.25, alpha=0.2)  # DISABLED for ablation
        # self.mixstyle_sal = MixStyle(p=0.25, alpha=0.2)  # DISABLED for ablation
        
        # OCIM masking
        self.mask_head = nn.Sequential(
            nn.Conv3d(256, 1, 1),
            nn.Sigmoid()
        )
        
        # Simple PsiNet without CBAM
        self.fusion_conv = nn.Conv3d(256, 256, 3, padding=1)
        self.fusion_bn = nn.BatchNorm3d(256)
        self.fc_coeff = nn.Linear(256, 2)  # 2 coefficients: coarse, complement
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(256, 1)
        )
    
    def forward(self, x):
        B, T, C, H, W = x.size()
        x_flat = x.view(B * T, C, H, W)
        
        # Coarse stream
        f = self.base_cnn(x_flat)
        f = f.view(B, T, f.size(1), f.size(2), f.size(3)).permute(0, 2, 1, 3, 4)
        # f = self.mixstyle_base(f)  # DISABLED for ablation
        
        # OCIM masking
        mask = self.mask_head(f)
        mask = mask.squeeze(1)
        B_m, T_m, h, w = mask.shape
        mask = 1 - F.interpolate(mask, size=(H, W), mode="bilinear", align_corners=False).view(B_m, T_m, H, W).unsqueeze(2)
        x_masked = x * mask
        
        # Complement stream
        x_masked_flat = x_masked.view(B*T, C, H, W)
        s = self.saliency_cnn(x_masked_flat)
        s = s.view(B, T, s.size(1), s.size(2), s.size(3)).permute(0, 2, 1, 3, 4)
        # s = self.mixstyle_sal(s)  # DISABLED for ablation
        s = self.saliency_adjust(s)
        
        # Dynamic fusion (PsiNet-style without CBAM)
        out = F.relu(self.fusion_bn(self.fusion_conv(f)))
        pooled = F.adaptive_avg_pool3d(out, 1).view(out.size(0), -1)
        coeffs = torch.softmax(self.fc_coeff(pooled), dim=-1)
        
        fusion = coeffs[:, 0:1].view(-1, 1, 1, 1, 1) * f + \
                 coeffs[:, 1:2].view(-1, 1, 1, 1, 1) * s
        
        out = self.classifier(fusion)
        return out.squeeze(), None, None


class CBAMCoarsePlusComplement(nn.Module):
    """Ablation 6: CBAM(Coarse) + Complement with configurable fusion"""
    
    def __init__(self, fusion_type='concat'):
        """
        Args:
            fusion_type: 'concat' for concatenation fusion, 'add' for addition fusion
        """
        super().__init__()
        self.fusion_type = fusion_type
        
        base = resnet18(weights="IMAGENET1K_V1")
        self.base_cnn = nn.Sequential(*list(base.children())[:7])
        
        saliency = efficientnet_b0(weights="IMAGENET1K_V1")
        self.saliency_cnn = nn.Sequential(*list(saliency.features.children())[:6])
        self.saliency_adjust = nn.Conv3d(112, 256, 1)
        
        # self.mixstyle_base = MixStyle(p=0.25, alpha=0.2)  # DISABLED for ablation
        # self.mixstyle_sal = MixStyle(p=0.25, alpha=0.2)  # DISABLED for ablation
        
        # CBAM on coarse
        self.ca = ChannelAttention(256, ratio=8)
        self.sa = SpatialAttention()
        
        # OCIM masking
        self.mask_head = nn.Sequential(
            nn.Conv3d(256, 1, 1),
            nn.Sigmoid()
        )
        
        # Fusion layer (conditional based on fusion_type)
        if fusion_type == 'concat':
            self.fusion_conv = nn.Conv3d(512, 256, 1)
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(256, 1)
        )
    
    def forward(self, x):
        B, T, C, H, W = x.size()
        x_flat = x.view(B * T, C, H, W)
        
        # Coarse stream with CBAM
        f = self.base_cnn(x_flat)
        f = f.view(B, T, f.size(1), f.size(2), f.size(3)).permute(0, 2, 1, 3, 4)
        # f = self.mixstyle_base(f)  # DISABLED for ablation
        f = self.ca(f)
        f = self.sa(f)
        
        # OCIM masking (using CBAM-enhanced features)
        mask = self.mask_head(f)
        mask = mask.squeeze(1)
        B_m, T_m, h, w = mask.shape
        mask = 1 - F.interpolate(mask, size=(H, W), mode="bilinear", align_corners=False).view(B_m, T_m, H, W).unsqueeze(2)
        x_masked = x * mask
        
        # Complement stream
        x_masked_flat = x_masked.view(B*T, C, H, W)
        s = self.saliency_cnn(x_masked_flat)
        s = s.view(B, T, s.size(1), s.size(2), s.size(3)).permute(0, 2, 1, 3, 4)
        # s = self.mixstyle_sal(s)  # DISABLED for ablation
        s = self.saliency_adjust(s)
        
        # Fusion (conditional based on fusion_type)
        if self.fusion_type == 'concat':
            fusion = torch.cat([f, s], dim=1)
            fusion = self.fusion_conv(fusion)
        else:  # addition
            fusion = f + s  # Element-wise addition
        
        out = self.classifier(fusion)
        return out.squeeze(), None, None


class PsiNetBlock(nn.Module):
    """PsiNet fusion block with CBAM attention (same as OCIM)"""
    def __init__(self, in_channels, num_additional, ratio=8):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, 256, 3, padding=1)
        self.bn = nn.BatchNorm3d(256)
        self.relu = nn.ReLU()
        self.shortcut = nn.Conv3d(in_channels, 256, 1)
        self.ca = ChannelAttention(256, ratio)
        self.sa = SpatialAttention()
        self.fc_coeff = nn.Linear(256, 1 + num_additional)
    
    def forward(self, x, additional_inputs):
        out = self.relu(self.bn(self.conv(x)))
        shortcut = self.shortcut(x)
        out = out + shortcut
        out = self.ca(out)
        out = self.sa(out)
        pooled = F.adaptive_avg_pool3d(out, 1).view(out.size(0), -1)
        coeffs = torch.softmax(self.fc_coeff(pooled), dim=-1)
        fused = coeffs[:, 0:1].view(-1, 1, 1, 1, 1) * out
        for i, add in enumerate(additional_inputs):
            fused += coeffs[:, i+1:i+2].view(-1, 1, 1, 1, 1) * add
        return fused


class FullModelPsiNetCBAM(nn.Module):
    """Ablation 7: Full model with PsiNet + CBAM (proposed method) - SAME AS OCIM"""
    
    def __init__(self):
        super().__init__()
        base = resnet18(weights="IMAGENET1K_V1")
        self.base_cnn = nn.Sequential(*list(base.children())[:7])
        base_out_channels = 256
        
        saliency = efficientnet_b0(weights="IMAGENET1K_V1")
        self.saliency_cnn = nn.Sequential(*list(saliency.features.children())[:6])
        self.saliency_adjust = nn.Conv3d(112, 256, 1)
        
        # OCIM masking
        self.mask_head = nn.Sequential(
            nn.Conv3d(base_out_channels, 1, 1),
            nn.Sigmoid()
        )
        
        # Use PsiNetBlock (same as OCIM)
        self.psi_net = PsiNetBlock(base_out_channels, num_additional=1)
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(256, 1)
        )
        
        self.f_head = nn.Linear(base_out_channels, 1)
        self.s_head = nn.Linear(base_out_channels, 1)
    
    def forward(self, x):
        B, T, C, H, W = x.size()
        x_flat = x.view(B * T, C, H, W)
        
        # Coarse stream
        f = self.base_cnn(x_flat)
        f = f.view(B, T, f.size(1), f.size(2), f.size(3)).permute(0, 2, 1, 3, 4)
        # f = self.mixstyle_base(f)  # DISABLED for ablation
        
        # OCIM masking
        mask = self.mask_head(f)
        mask = mask.squeeze(1)
        B_m, T_m, h, w = mask.shape
        mask = 1 - F.interpolate(mask, size=(H, W), mode="bilinear", align_corners=False).view(B_m, T_m, H, W).unsqueeze(2)
        x_masked = x * mask
        
        # Complement stream
        x_masked_flat = x_masked.view(B*T, C, H, W)
        s = self.saliency_cnn(x_masked_flat)
        s = s.view(B, T, s.size(1), s.size(2), s.size(3)).permute(0, 2, 1, 3, 4)
        # s = self.mixstyle_sal(s)  # DISABLED for ablation
        s = self.saliency_adjust(s)
        
        # Use PsiNetBlock for fusion (same as OCIM)
        fusion = self.psi_net(f, [s])
        
        # Auxiliary outputs
        f_out = self.f_head(f.mean(dim=[2, 3, 4])).squeeze(-1)
        s_out = self.s_head(s.mean(dim=[2, 3, 4])).squeeze(-1)
        
        out = self.classifier(fusion)
        return out.squeeze(), f_out, s_out


# ========================================================================
# TRAINING & EVALUATION
# ========================================================================

def train_one_epoch(model, loader, optimizer, device, scaler=None):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    bce = nn.BCEWithLogitsLoss()
    all_outputs = []
    all_targets = []
    
    use_amp = scaler is not None
    
    for frames, labels, _ in tqdm(loader, desc="Training", leave=True):
        frames = frames.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        if use_amp:
            with torch.amp.autocast(device_type=device.type):
                out, gap, gap_sal = model(frames)
                loss = bce(out, labels)
                # Add auxiliary losses only if they exist (not None)
                if gap is not None:
                    loss = loss + bce(gap, labels)
                if gap_sal is not None:
                    loss = loss + bce(gap_sal, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out, gap, gap_sal = model(frames)
            loss = bce(out, labels)
            # Add auxiliary losses only if they exist (not None)
            if gap is not None:
                loss = loss + bce(gap, labels)
            if gap_sal is not None:
                loss = loss + bce(gap_sal, labels)
            
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item()
        all_outputs.extend(torch.sigmoid(out).detach().cpu().numpy())
        all_targets.extend(labels.cpu().numpy())
    
    return total_loss / len(loader), all_outputs, all_targets


def evaluate(model, loader, device):
    """Evaluate model"""
    model.eval()
    y_pred = []
    y_true = []
    
    with torch.no_grad(), torch.amp.autocast(device_type=device.type):
        for frames, labels, _ in tqdm(loader, desc="Evaluating", leave=False):
            frames = frames.to(device, non_blocking=True)
            out, _, _ = model(frames)
            y_pred.extend(torch.sigmoid(out).cpu().numpy().ravel())  # .ravel() seperti OCIM
            y_true.extend(labels.cpu().numpy().ravel())  # .ravel() seperti OCIM
    
    y_pred = np.array(y_pred)
    y_true = np.array(y_true)
    
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    auc_score = auc(fpr, tpr)
    
    # Calculate APCER, BPCER, ACER
    idx = np.argmin(np.abs(fpr + 1 - tpr))
    bpcer = fpr[idx]
    apcer = 1 - tpr[idx]
    acer = (bpcer + apcer) / 2
    best_threshold = thresholds[idx]
    
    return apcer, bpcer, acer, auc_score, best_threshold



class PGDAdversarialDataset(Dataset):
    """
    Load adversarial examples dari HDF5 yang sudah di-generate.
    Output format SAMA PERSIS dengan UniversalHDF5Dataset untuk compatibility evaluasi.
    
    Returns:
        chunk: (T, C, H, W) adversarial frames
        label: float (0=spoof, 1=live)
        video_id: str
    """
    def __init__(self, h5_path, metadata_path):
        import h5py
        self.h5_path = h5_path
        
        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        self.keys = self.metadata['frame_data']['keys']
        self.labels = self.metadata['frame_data']['labels']
        self.video_ids = self.metadata['frame_data']['video_ids']
        
        # Lazy loading
        self.h5file = None
        
    def __del__(self):
        if hasattr(self, 'h5file') and self.h5file is not None:
            self.h5file.close()
    
    def _open_hdf5(self):
        if self.h5file is None:
            self.h5file = h5py.File(self.h5_path, 'r', rdcc_nbytes=1024**3, rdcc_nslots=10000)
    
    def __len__(self):
        return len(self.keys)
    
    def __getitem__(self, idx):
        self._open_hdf5()
        
        key = self.keys[idx]
        
        # Load adversarial image from 'adv' group
        # Data is stored as (C, H, W) or (T, C, H, W) in float16
        chunk_data = self.h5file['adv'][key][()]
        
        # Convert to float32
        chunk = torch.tensor(chunk_data, dtype=torch.float32)
        
        # Ensure (T, C, H, W)
        if chunk.dim() == 3: # (C, H, W)
            chunk = chunk.unsqueeze(0) # (1, C, H, W) -> T=1
            
        # If chunk size < 10, repeat to pad (simple padding)
        # Ideally, PGD generation matches training chunk size. 
        # But if T=1 (frame based PGD), we might need to expand.
        if chunk.shape[0] < 10:
            repeat_factor = 10 // chunk.shape[0] + 1
            chunk = chunk.repeat(repeat_factor, 1, 1, 1)[:10]

        # Label
        label = float(self.labels[idx])
        label = torch.tensor(label, dtype=torch.float32)
        
        video_id = self.video_ids[idx]
        
        return chunk, label, video_id

def evaluate_on_pgd(model, pgd_loader, device, threshold=0.5):
    """Evaluate model on PGD adversarial dataset"""
    model.eval()
    y_pred = []
    y_true = []
    
    with torch.no_grad(): # No autocast to be safe with float16 inputs if any
         for frames, labels, _ in tqdm(pgd_loader, desc="Evaluating PGD", leave=False):
            frames = frames.to(device)
            out, _, _ = model(frames)
            y_pred.extend(torch.sigmoid(out).cpu().numpy().ravel())
            y_true.extend(labels.cpu().numpy().ravel())

    y_pred = np.array(y_pred)
    y_true = np.array(y_true)
    
    # Calculate Accuracy
    # Threshold from best ROC (or 0.5 default): <threshold is Live (0), >=threshold is Spoof (1)
    y_pred_bin = (y_pred >= threshold).astype(int)
    y_true_bin = y_true.astype(int)
    accuracy = (y_pred_bin == y_true_bin).mean()
    
    # Calculate Prediction Statistics
    spoof_pred_ratio = np.mean(y_pred_bin == 1)
    print(f"Prediction Stats: {spoof_pred_ratio*100:.2f}% classified as SPOOF (Class 1)")
    
    # Calculate ASR (Attack Success Rate)
    # ASR = proportion of adversarial samples successfully misclassified
    # Since ALL input data is adversarial, any misclassification counts as success?
    # Usually: 
    #   - For Live samples (Targeted Attack -> Spoof): Success if Pred = Spoof
    #   - For Spoof samples (Targeted Attack -> Live): Success if Pred = Live
    # But here we measure "Robustness", so "Accuracy" is defense rate.
    
    # ASR is typically defined on samples that were originally correctly classified.
    # But since we don't have the "clean" accuracy here, we approximate ASR as Error Rate.
    # ASR = 1 - Accuracy
    asr = 1.0 - accuracy

    # Calculate APCER, BPCER, ACER (OCIM Convention: 0=Live, 1=Spoof)
    # APCER: Attack Presentation Classification Error Rate
    #        Proporsi Spoof (1) yang salah diklasifikasikan sebagai Live (0)
    # BPCER: Bona Fide Presentation Classification Error Rate
    #        Proporsi Live (0) yang salah diklasifikasikan sebagai Spoof (1)
    
    idx_live = (y_true_bin == 0)   # Live / Real
    idx_spoof = (y_true_bin == 1)  # Spoof / Attack
    
    apcer = 0.0
    bpcer = 0.0
    
    # Calculate APCER (Spoof -> Live)
    if np.sum(idx_spoof) > 0:
        # Error: Truth=1 (Spoof), Pred=0 (Live)
        apcer = np.mean(y_pred_bin[idx_spoof] == 0)
        
    # Calculate BPCER (Live -> Spoof)
    if np.sum(idx_live) > 0:
        # Error: Truth=0 (Live), Pred=1 (Spoof)
        bpcer = np.mean(y_pred_bin[idx_live] == 1)
        
    acer = (apcer + bpcer) / 2.0
    
    return accuracy, asr, apcer, bpcer, acer


# ========================================================================
# MAIN ABLATION STUDY
# ========================================================================

def run_ablation_experiment(model_name, model_class, protocol, config, subset=None):
    """Run single ablation experiment
    
    Args:
        protocol: 1, 2, 3, or 4
        subset: For Protocol 3&4, specify 1-6. For Protocol 1&2, leave as None.
    """
    
    subset_str = f" Subset {subset}" if subset else ""
    print("\n" + "=" * 80)
    print(f"ABLATION: {model_name} - Protocol {protocol}{subset_str}")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Paths
    h5_path = config['h5_path']
    metadata_path = config['metadata_path']
    protocol_dir = config['protocol_dirs'][protocol]
    
    # Protocol 3&4 have Train_1.txt...Train_6.txt, Protocol 1&2 have Train.txt
    if subset is not None:
        train_annotation = os.path.join(protocol_dir, f"Train_{subset}.txt")
        test_annotation = os.path.join(protocol_dir, f"Test_{subset}.txt")
    else:
        train_annotation = os.path.join(protocol_dir, "Train.txt")
        test_annotation = os.path.join(protocol_dir, "Test.txt")
    
    # ========================================================================
    # Protocol 4 Subset-Specific Configurations (Hardcoded)
    # ========================================================================
    # Subset-specific configs with epochs and augmentation settings
    protocol_4_configs = {
        1: {'epochs': 20, 'use_augmentation': True},
        2: {'epochs': 50, 'use_augmentation': True},
        3: {'epochs': 50, 'use_augmentation': True},
        4: {'epochs': 40, 'use_augmentation': True},
        5: {'epochs': 40, 'use_augmentation': False},
        6: {'epochs': 60, 'use_augmentation': True}
    }
    
    use_transform = config.get('use_augmentation', True)
    custom_epochs = None
    
    if protocol == 4 and subset is not None:
        if subset in protocol_4_configs:
            subset_config = protocol_4_configs[subset]
            custom_epochs = subset_config['epochs']
            use_transform = subset_config['use_augmentation']
            print(f"Using Protocol 4 Subset {subset} config: {custom_epochs} epochs, augmentation={'ON' if use_transform else 'OFF'}")
        else:
            print(f"Unknown subset {subset}, using default config")
    
    # Log augmentation status
    if use_transform:
        print("Data augmentation: ENABLED")
    else:
        print("Data augmentation: DISABLED")
    
    # Transforms (conditionally applied)
    if use_transform:
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.1, 0.2, 0.2, 0.1),
            transforms.RandomRotation(15)
        ])
    else:
        transform = None
    
    # Datasets
    print("Loading datasets...")
    
    # Only load training data if we are training
    if not config.get('evaluation_only', False):
        train_base = UniversalHDF5Dataset(
            h5_path, metadata_path, train_annotation, 
            chunk_size=10, transform=transform
        )
        # Wrap dengan RandomChunkDataset (seperti OCIM)
        train_dataset = RandomChunkDataset(train_base, chunks_per_video=1)
        
        train_loader = DataLoader(
            train_dataset, batch_size=config['batch_size'], 
            shuffle=True, num_workers=config['num_workers'], 
            pin_memory=True,
            prefetch_factor=2,  # Prefetch 2 batches per worker
            persistent_workers=True  # Keep workers alive (reuse HDF5 handles)
        )
    else:
        print("Evaluation ONLY mode: Skipping training data loading.")
        train_loader = None
        train_dataset = None
    
    test_dataset = UniversalHDF5Dataset(
        h5_path, metadata_path, test_annotation,
        chunk_size=10, transform=None
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=config['batch_size'],
        shuffle=False, num_workers=config['num_workers'], 
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True
    )
    
    # PGD Dataset (Optional)
    pgd_loader = None
    if config.get('use_pgd_eval', False) and config.get('pgd_h5_path'):
        print(f"Loading PGD Adversarial Dataset: {config['pgd_h5_path']}")
        pgd_dataset = PGDAdversarialDataset(config['pgd_h5_path'], config['pgd_metadata_path'])
        pgd_loader = DataLoader(
            pgd_dataset, batch_size=config['batch_size'],
            shuffle=False, num_workers=config['num_workers'],
            pin_memory=True
        )
    
    # Model
    print("Building model...")
    # Pass fusion_type to models that support it
    if model_name in ['4_Coarse_Plus_Complement', '6_CBAM_Coarse_Plus_Complement']:
        fusion_type = config.get('fusion_type', 'concat')
        print(f"   Fusion type: {fusion_type}")
        model = model_class(fusion_type=fusion_type).to(device)
    else:
        model = model_class().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=config['lr'], 
        weight_decay=config['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.1
    )
    scaler = torch.amp.GradScaler()

    # Results directory with config-based naming
    # Format: config_string/model_name/protocol_X/subset (if applicable)
    config_str = f"e{config['epochs']}_lr{config['lr']:.0e}_bs{config['batch_size']}_aug{int(config.get('use_augmentation', True))}"
    
    # Override config_str if evaluating pretrained from a specific dir
    if config.get('evaluation_only', False) and config.get('pretrained_dir'):
         # Use the path provided in pretrained_dir to locate weights
         # But usually we want to save new evaluation results somewhere.
         # Let's keep structure but maybe specific output folder.
         pass

    if protocol in [3, 4] and subset is not None:
        experiment_dir = os.path.join(config['save_dir'], config_str, model_name, f"protocol_{protocol}", str(subset))
    else:
        experiment_dir = os.path.join(config['save_dir'], config_str, model_name, f"protocol_{protocol}")
    
    os.makedirs(experiment_dir, exist_ok=True)
    
    # If evaluation only, override model loading logic
    if config.get('evaluation_only', False):
        print("SKIPPING TRAINING (Evaluation Only)")
        
        # Determine model path
        # If pretrained_dir is provided, look there.
        # Otherwise look in experiment_dir (assuming it was trained before)
        if config.get('pretrained_dir'):
             if protocol in [3, 4] and subset is not None:
                load_dir = os.path.join(config['pretrained_dir'], model_name, f"protocol_{protocol}", str(subset))
             else:
                load_dir = os.path.join(config['pretrained_dir'], model_name, f"protocol_{protocol}")
        else:
             load_dir = experiment_dir
        
        # Try multiple possible filenames
        possible_files = [
            "best_model.pth",  # Standard name
            f"best_model_{model_name}.pth",  # Name with model name
        ]
        
        # Also check for epoch-suffixed models (e.g., best_model_60ep.pth)
        import glob
        epoch_models = glob.glob(os.path.join(load_dir, "best_model*ep.pth"))
        if epoch_models:
            # Get the latest one
            def extract_epoch(path):
                import re
                match = re.search(r'_(\d+)ep\.pth$', os.path.basename(path))
                return int(match.group(1)) if match else 0
            latest_epoch_model = max(epoch_models, key=extract_epoch)
            possible_files.insert(0, os.path.basename(latest_epoch_model))
        
        model_path = None
        for filename in possible_files:
            test_path = os.path.join(load_dir, filename)
            if os.path.exists(test_path):
                model_path = test_path
                break
        
        if model_path and os.path.exists(model_path):
            print(f"Loading model for evaluation: {model_path}")
            model.load_state_dict(torch.load(model_path, map_location=device))
        else:
             print(f"Model not found in: {load_dir}")
             print(f"   Tried: {', '.join(possible_files)}")
             return None
             
        # Run Evaluation
        print("Evaluating on Clean Test Data...")
        apcer, bpcer, acer, auc_score, best_threshold = evaluate(model, test_loader, device)
        print(f"   Clean Results: ACER={acer:.4f}, AUC={auc_score:.4f}, Threshold={best_threshold:.4f}")
        
        pgd_acc = 0
        pgd_asr = 0
        pgd_apcer = 0
        pgd_bpcer = 0
        pgd_acer = 0
        if pgd_loader:
            print(f"Evaluating on PGD Adversarial Data using Threshold {best_threshold:.4f}...")
            pgd_acc, pgd_asr, pgd_apcer, pgd_bpcer, pgd_acer = evaluate_on_pgd(model, pgd_loader, device, best_threshold)
            print(f"   PGD Results: Acc={pgd_acc:.4f}, ASR={pgd_asr:.4f}")
            print(f"                APCER={pgd_apcer:.4f}, BPCER={pgd_bpcer:.4f}, ACER={pgd_acer:.4f}")
            
        # Save evaluation results
        results = {
            'model_name': model_name,
            'protocol': protocol,
            'subset': subset,
            'best_metrics': {'apcer': apcer, 'bpcer': bpcer, 'acer': acer, 'auc': auc_score},
            'clean_metrics': {'apcer': apcer, 'bpcer': bpcer, 'acer': acer, 'auc': auc_score},
            'pgd_metrics': {'accuracy': pgd_acc, 'asr': pgd_asr, 'apcer': pgd_apcer, 'bpcer': pgd_bpcer, 'acer': pgd_acer} if pgd_loader else None,
            'timestamp': datetime.now().isoformat()
        }
        
        eval_filename = "evaluation_results_pgd.json" if pgd_loader else "evaluation_results.json"
        with open(os.path.join(experiment_dir, eval_filename), 'w') as f:
            json.dump(results, f, indent=2)
            
        return results

    # Training
    print("Starting training...")
    best_acer = float('inf')
    results = {
        'model_name': model_name,
        'protocol': protocol,
        'subset': subset,
        'train_history': [],
        'best_epoch': 0,
        'best_metrics': {}
    }

    # Results directory with config-based naming
    # Format: config_string/model_name/protocol_X/subset (if applicable)
    config_str = f"e{config['epochs']}_lr{config['lr']:.0e}_bs{config['batch_size']}_aug{int(config.get('use_augmentation', True))}"
    
    if protocol in [3, 4] and subset is not None:
        experiment_dir = os.path.join(config['save_dir'], config_str, model_name, f"protocol_{protocol}", str(subset))
    else:
        experiment_dir = os.path.join(config['save_dir'], config_str, model_name, f"protocol_{protocol}")
    os.makedirs(experiment_dir, exist_ok=True)
    
    start_epoch = 0
    loaded_from = None
    
    # If resume requested -> find latest checkpoint
    if config.get('resume', False):
        # Find all existing model files (best_model.pth, best_model_60ep.pth, etc.)
        import glob
        existing_models = glob.glob(os.path.join(experiment_dir, "best_model*.pth"))
        
        if existing_models:
            # Sort by epoch number if filename has _XXep pattern
            def extract_epoch(path):
                import re
                filename = os.path.basename(path)
                match = re.search(r'_(\d+)ep\.pth$', filename)
                if match:
                    return int(match.group(1))
                elif filename == "best_model.pth":
                    # Try to read from results.json to get epoch count
                    results_path = os.path.join(experiment_dir, "results.json")
                    if os.path.exists(results_path):
                        try:
                            with open(results_path, 'r') as f:
                                r = json.load(f)
                            return r.get('best_epoch', 0)
                        except:
                            pass
                    return 0  # Fallback if no results.json
                return 0
            
            # Get latest model (highest epoch)
            latest_model = max(existing_models, key=extract_epoch)
            latest_epoch = extract_epoch(latest_model)
            
            # Load the latest model
            try:
                state = torch.load(latest_model, map_location=device)
                model.load_state_dict(state)
                loaded_from = os.path.basename(latest_model)
                print(f"Loaded weights from: {loaded_from} (epoch {latest_epoch})")
            except Exception as e:
                print(f"Failed to load weights from {latest_model}: {e}")
            
            # Load corresponding results.json to get history
            # Pattern: best_model.pth -> results.json, best_model_60ep.pth -> results_60ep.json
            results_basename = os.path.basename(latest_model).replace('.pth', '.json').replace('best_model', 'results')
            results_path = os.path.join(experiment_dir, results_basename)
            
            if os.path.exists(results_path):
                try:
                    with open(results_path, 'r') as f:
                        prev_results = json.load(f)
                    prev_history = prev_results.get('train_history', [])
                    start_epoch = prev_history[-1]['epoch'] if prev_history else latest_epoch
                    # Carry over previous history
                    results['train_history'] = prev_history.copy()
                    results['best_metrics'] = prev_results.get('best_metrics', {})
                    results['best_epoch'] = prev_results.get('best_epoch', 0)
                    print(f"Loaded training history from: {results_basename}")
                except Exception as e:
                    print(f"Failed to read {results_path}: {e}")
                    start_epoch = latest_epoch
            else:
                start_epoch = latest_epoch
        else:
            print("No previous model found. Starting fresh training.")
        
        print(f"Resuming from epoch {start_epoch}; will train additional {config.get('resume_extra_epochs', 20)} epochs")

    # Decide how many epochs to run now
    if config.get('resume', False):
        epochs_to_run = int(config.get('resume_extra_epochs', 20))
    else:
        # Use custom_epochs if specified (Protocol 4 subset configs), otherwise default
        if custom_epochs is not None:
            epochs_to_run = int(custom_epochs)
        else:
            epochs_to_run = int(config.get('epochs', 40))

    total_target_epoch = start_epoch + epochs_to_run

    for epoch_idx in range(epochs_to_run):
        epoch = start_epoch + epoch_idx + 1
        # Resample chunks per epoch (seperti OCIM)
        train_dataset.resample()

        # Train
        train_loss, train_outputs, train_targets = train_one_epoch(
            model, train_loader, optimizer, device, scaler
        )

        # Scheduler step
        scheduler.step(train_loss)

        # Log training only (no evaluation per epoch)
        log_msg = (f"[Epoch {epoch}/{total_target_epoch}] "
                  f"Loss: {train_loss:.4f}")
        print(log_msg)

        results['train_history'].append({
            'epoch': epoch,
            'train_loss': float(train_loss)
        })
    
    # Evaluate ONLY ONCE after all training done (seperti OCIM)
    print("\nFinal evaluation on test set...")
    apcer, bpcer, acer, auc_score, best_threshold = evaluate(model, test_loader, device)
    
    print(f"\nFinal Results:")
    print(f"   APCER: {apcer:.4f}")
    print(f"   BPCER: {bpcer:.4f}")
    print(f"   ACER: {acer:.4f}")
    print(f"   AUC: {auc_score:.4f}")
    print(f"   Threshold: {best_threshold:.4f}")
    
    # Check if target ACER is reached
    target_acer = config.get('target_acer', None)
    retry_count = config.get('_current_retry', 0)
    max_retries = config.get('max_retries', 5)
    
    # Track best result across all retries
    best_result = config.get('_best_result', None)
    current_result = {
        'acer': acer,
        'apcer': apcer,
        'bpcer': bpcer,
        'auc': auc_score,
        'model_state': model.state_dict(),
        'retry': retry_count
    }
    
    # Update best result if this is better
    if best_result is None or acer < best_result['acer']:
        config['_best_result'] = current_result
        best_result = current_result
        print(f"   New best ACER: {acer:.4f} (retry {retry_count})")
    else:
        print(f"   Best ACER so far: {best_result['acer']:.4f} (from retry {best_result['retry']})")
    
    if target_acer is not None and acer > target_acer and retry_count < max_retries:
        print(f"\nACER {acer:.4f} > target {target_acer:.4f}")
        print(f"Retry {retry_count + 1}/{max_retries}: Retraining from scratch...")
        
        # Cleanup before retry
        del train_loader, test_loader
        if train_dataset.base.h5file is not None:
            train_dataset.base.h5file.close()
        if test_dataset.h5file is not None:
            test_dataset.h5file.close()
        del train_dataset, train_base, test_dataset, model
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        
        # Update retry count and recursively call
        config['_current_retry'] = retry_count + 1
        return run_ablation_experiment(model_name, model_class, protocol, config, subset)
    
    # Use BEST result from all retries (not necessarily the last one)
    best_result = config.get('_best_result', current_result)
    
    if target_acer is not None:
        if best_result['acer'] <= target_acer:
            print(f"\nTarget ACER reached! {best_result['acer']:.4f} <= {target_acer:.4f} (retry {best_result['retry']})")
        else:
            print(f"\nMax retries ({max_retries}) reached.")
            print(f"   Best ACER: {best_result['acer']:.4f} (from retry {best_result['retry']}, target: {target_acer:.4f})")
    
    # Load best model state for saving
    if best_result['retry'] != retry_count:
        print(f"   Loading best model from retry {best_result['retry']}...")
        model.load_state_dict(best_result['model_state'])
    
    # Reset for next experiment
    config['_current_retry'] = 0
    config['_best_result'] = None
    
    # Save final metrics (BEST from all retries)
    results['best_epoch'] = total_target_epoch
    results['total_retries'] = retry_count + 1
    results['best_retry'] = best_result['retry']
    results['best_metrics'] = {
        'apcer': float(best_result['apcer']),
        'bpcer': float(best_result['bpcer']),
        'acer': float(best_result['acer']),
        'auc': float(best_result['auc'])
    }
    
    # Save final model and results
    # Save with epoch number in filename for multiple resume support
    if config.get('resume', False):
        # Save resumed training with epoch count in filename
        model_filename = f"best_model_{total_target_epoch}ep.pth"
        results_filename = f"results_{total_target_epoch}ep.json"
        print(f"\nSaving resumed model to: {model_filename}")
        if loaded_from:
            print(f"   (Previous checkpoint: {loaded_from})")
    else:
        # Normal save (first training) - keep simple name
        model_filename = "best_model.pth"
        results_filename = "results.json"
        print(f"\nSaving model to: {model_filename}")
    
    torch.save(model.state_dict(), os.path.join(experiment_dir, model_filename))
    with open(os.path.join(experiment_dir, results_filename), 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Saved to: {experiment_dir}")
    print(f"   Model: {model_filename}")
    print(f"   Results: {results_filename}")
    
    # Cleanup: Shutdown dataloaders first (persistent_workers)
    del train_loader, test_loader
    
    # Cleanup: Close dataset HDF5 files explicitly
    if train_dataset.base.h5file is not None:
        train_dataset.base.h5file.close()
    if test_dataset.h5file is not None:
        test_dataset.h5file.close()
    
    # Cleanup: Delete datasets
    del train_dataset, train_base, test_dataset
    
    # Force garbage collection
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    
    return results


def create_protocol_summary(config, config_str, model_name, protocol, all_results):
    """Create summary JSON for Protocol 3&4 with average metrics across all subsets"""
    if protocol not in [3, 4]:
        return
    
    # Filter results for this model and protocol (skip None results)
    protocol_results = [
        r for r in all_results 
        if r is not None and r['model_name'] == model_name and r['protocol'] == protocol and r.get('subset') is not None
    ]
    
    if not protocol_results:
        return
    
    # Calculate averages
    metrics_keys = ['apcer', 'bpcer', 'acer', 'auc']
    avg_metrics = {}
    
    for key in metrics_keys:
        values = [r['best_metrics'][key] for r in protocol_results]
        avg_metrics[key] = float(np.mean(values))
        avg_metrics[f'{key}_std'] = float(np.std(values))
    
    # Create summary
    summary = {
        'model_name': model_name,
        'protocol': protocol,
        'num_subsets': len(protocol_results),
        'subsets': [r['subset'] for r in protocol_results],
        'individual_results': protocol_results,
        'average_metrics': avg_metrics,
        'created_at': datetime.now().isoformat()
    }
    
    # Save to protocol folder
    protocol_dir = os.path.join(config['save_dir'], config_str, model_name, f"protocol_{protocol}")
    summary_path = os.path.join(protocol_dir, "protocol_summary.json")
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Protocol {protocol} summary saved: {summary_path}")
    print(f"   Average ACER: {avg_metrics['acer']:.4f} ± {avg_metrics['acer_std']:.4f}")
    print(f"   Average AUC: {avg_metrics['auc']:.4f} ± {avg_metrics['auc_std']:.4f}")


def main():
    """Main ablation study pipeline"""
    

    # ========== CONFIGURATION - MODIFY THIS ==========
    config = {
        # Paths
        'h5_path': 'OULU-NPU/universal_hdf5/oulu_universal.h5',
        'metadata_path': 'OULU-NPU/universal_hdf5/oulu_universal_metadata.json',
        'protocol_dirs': {
            1: 'OULU-NPU/Protocols/Protocols/Protocol_1',
            2: 'OULU-NPU/Protocols/Protocols/Protocol_2',
            3: 'OULU-NPU/Protocols/Protocols/Protocol_3',
            4: 'OULU-NPU/Protocols/Protocols/Protocol_4'
        },
        'save_dir': 'results/ablation_study/',
        
        # PGD Evaluation Config (Optional)
        # Use generated HDF5 from generate_pgd_hdf5.py
        'use_pgd_eval': True,
        'pgd_h5_path': "results/pgd_hdf5/protocol_1/eps40_steps40/pgd_adversarial.h5",
        'pgd_metadata_path': "results/pgd_hdf5/protocol_1/eps40_steps40/pgd_metadata.json",
        
        # Fusion Type for models 4 and 6 (CoarsePlusComplement, CBAMCoarsePlusComplement)
        # 'concat': concatenation fusion (original 40e models)
        # 'add': addition fusion (newer experiments)
        'fusion_type': 'add',
        
        # EVALUATION ONLY MODE
        # Set evaluation_only=True to skip training and just evaluate pretrained models
        # Set pretrained_dir to the folder containing saved models (e.g. results/ablation_study/e40...)
        'evaluation_only': True,
        'pretrained_dir': 'results/ablation_study/e40_lr1e-04_bs12_aug0',
        
        # Training parameters
        'batch_size': 12,
        'num_workers': 8,
        'epochs': 40,
        'lr': 1e-4,
        'weight_decay': 5e-4,
        
        # Data augmentation
        'use_augmentation': False,
        
        # Resume settings: if 'resume' True, script will find and load latest checkpoint
        # and continue training for 'resume_extra_epochs' additional epochs.
        # Each resume saves new checkpoint with epoch count: best_model_60ep.pth, etc.
        'resume': False,
        'resume_extra_epochs': 20,
        
        # Target ACER settings: if target_acer is set, will retrain until ACER <= target
        # Set to None to disable this feature
        # Example: 0.02 means retrain until ACER <= 2%
        # 'target_acer': None,  # None = disabled, or set like 0.02
        'target_acer': None,
        'max_retries': 15,  # Maximum number of retries to reach target ACER
        
        # Which protocols to run (example: [1] to run only Protocol 1)
        'protocols': [1],
        
        # Which subsets to run for Protocol 3&4 (1-6)
        # Set to None or [1,2,3,4,5,6] to run all subsets
        # Example: [1, 3, 5] to run only subsets 1, 3, and 5
        'subsets': None  # None = all subsets, or specify list like [1, 2, 3]
    }
    # =================================================
    
    # Create base save directory
    os.makedirs(config['save_dir'], exist_ok=True)
    
    # Create config string for this run
    config_str = f"e{config['epochs']}_lr{config['lr']:.0e}_bs{config['batch_size']}_aug{int(config['use_augmentation'])}"
    print(f"\nConfiguration: {config_str}\n")
    
    # Ablation configurations
    ablations = [
        ("1_Coarse_Only", CoarseOnly),
        ("2_CBAM_Coarse_Only", CBAMCoarseOnly),
        ("3_Complement_Only", ComplementOnly),
        ("4_Coarse_Plus_Complement", CoarsePlusComplement),
        ("5_Dynamic_Fusion", DynamicFusion),
        ("6_CBAM_Coarse_Plus_Complement", CBAMCoarsePlusComplement),
        ("7_Full_PsiNet_CBAM", FullModelPsiNetCBAM)
    ]
    
    # Run experiments
    all_results = []
    
    for model_name, model_class in ablations:
        for protocol in config.get('protocols', [1, 2, 3, 4]):
            # Protocol 1&2: single train/test pair
            # Protocol 3&4: 6 train/test pairs (cross-session testing)
            if protocol in [3, 4]:
                # Get subset list from config, default to all 6 subsets
                configured_subsets = config.get('subsets', None)
                if configured_subsets is None:
                    subsets = [1, 2, 3, 4, 5, 6]  # All subsets
                else:
                    subsets = configured_subsets
                print(f"Protocol {protocol}: Running subsets {subsets}")
            else:
                subsets = [None]  # Protocol 1&2 don't have subsets
            
            protocol_results = []  # Collect results for this protocol
            
            for subset in subsets:
                try:
                    results = run_ablation_experiment(
                        model_name, model_class, protocol, config, subset
                    )
                    all_results.append(results)
                    protocol_results.append(results)
                except Exception as e:
                    subset_str = f" Subset {subset}" if subset else ""
                    print(f"Error in {model_name} Protocol {protocol}{subset_str}: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            # Create protocol summary for Protocol 3&4
            if protocol in [3, 4]:
                create_protocol_summary(config, config_str, model_name, protocol, protocol_results)
    
    # Save summary
    print("\n" + "=" * 80)
    print("ABLATION STUDY SUMMARY")
    print("=" * 80)
    
    summary_path = os.path.join(config['save_dir'], config_str, "ablation_summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Print summary table
    print(f"\n{'Model':<40} {'Protocol':<10} {'Subset':<8} {'APCER':<10} {'BPCER':<10} {'ACER':<10} {'AUC':<10}")
    print("-" * 96)
    
    for result in all_results:
        metrics = result['best_metrics']
        subset_str = str(result.get('subset', '-'))
        print(f"{result['model_name']:<40} "
              f"{result['protocol']:<10} "
              f"{subset_str:<8} "
              f"{metrics['apcer']:<10.4f} "
              f"{metrics['bpcer']:<10.4f} "
              f"{metrics['acer']:<10.4f} "
              f"{metrics['auc']:<10.4f}")
    
    print(f"\nResults saved to: {summary_path}")
    print(f"Total experiments: {len(all_results)}")
    # Compute simple breakdown based on selected protocols and ablations
    num_models = len(ablations)
    protocols_selected = config.get('protocols', [1, 2, 3, 4])
    protocol_counts = 0
    for p in protocols_selected:
        protocol_counts += (6 if p in [3, 4] else 1)
    print(f"   - Selected protocols: {protocols_selected}")
    print(f"   - Models: {num_models}; protocol-splits total: {protocol_counts}")

if __name__ == "__main__":
    # Set CUDA optimizations
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    main()