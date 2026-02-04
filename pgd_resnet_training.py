"""
PGD Adversarial Attack Experiment for Face Anti-Spoofing
=========================================================

Implementasi berdasarkan metodologi IlluAttack:
1. ResNet-152 dilatih sebagai face anti-spoofing classifier (binary: live vs spoof)
2. Model diuji pada clean test data untuk memperoleh baseline performance
3. Adversarial examples dihasilkan menggunakan PGD-style iterative attacks 
   dalam white-box setting, dengan ResNet-152 sebagai surrogate model
4. Serangan dianggap berhasil apabila adversarial samples menyebabkan model 
   salah mengklasifikasikan input (misalnya spoof → live)
5. Attack Success Rate (ASR) dihitung berdasarkan kondisi tersebut

Reference: IlluAttack - Generating Adversarial Examples via Illumination 
           Transformation for Face Anti-Spoofing (IEEE TIFS 2026)

Author: Seviko
"""

import os
import json
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet152, ResNet152_Weights
import numpy as np
import random
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc, roc_auc_score, accuracy_score
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from collections import defaultdict

# ======== Normalization Constants ========
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ======== Dataset Loaders (sama persis dengan OCIM) ========

class RandomChunkDataset(Dataset):
    def __init__(self, base_dataset, chunks_per_video=1):
        """
        base_dataset: dataset asli yang mengembalikan (frames, label, video_id)
        chunks_per_video: int, berapa chunk random diambil per video per epoch
        """
        self.base = base_dataset
        self.chunks_per_video = chunks_per_video

        # Build mapping video_id -> list of indices WITHOUT loading data
        self.video_to_indices = {}
        
        # Optimasi: gunakan metadata dari base_dataset, jangan load data
        if hasattr(self.base, 'video_list'):
            use_samples_mode = getattr(self.base, 'use_samples_mode', False)
            if use_samples_mode and hasattr(self.base, 'samples'):
                # Mode samples: gunakan self.samples
                for idx in range(len(self.base)):
                    _, _, vid = self.base.samples[idx]
                    self.video_to_indices.setdefault(vid, []).append(idx)
            elif hasattr(self.base, 'cum_chunks_arr'):
                # Mode metadata: gunakan cum_chunks_arr
                for idx in range(len(self.base)):
                    vid_idx = np.searchsorted(self.base.cum_chunks_arr, idx, side='right')
                    vid = self.base.video_list[vid_idx]
                    self.video_to_indices.setdefault(vid, []).append(idx)
            elif hasattr(self.base, 'video_index_of_key') and hasattr(self.base, 'keys'):
                # Untuk ChunkDatasetOULU_H5 (HDF5 loader)
                for idx in range(len(self.base.keys)):
                    vid_idx = self.base.video_index_of_key[idx]
                    vid = self.base.video_list[vid_idx]
                    self.video_to_indices.setdefault(vid, []).append(idx)
            else:
                # Fallback: sampling langsung base dataset
                print("Warning: video_list detected but no fast index; using direct scan")
                for idx in range(len(self.base)):
                    _, _, vid = self.base[idx]
                    self.video_to_indices.setdefault(vid, []).append(idx)
        elif hasattr(self.base, 'keys'):
            # Untuk ChunkDatasetMSU/IDIAP
            for idx, key in enumerate(self.base.keys):
                vid = key.split("_")[0]
                self.video_to_indices.setdefault(vid, []).append(idx)
        else:
            # Fallback ke metode lama (lambat tapi aman)
            print("Warning: Using slow initialization method")
            for idx in range(len(self.base)):
                _, _, vid = self.base[idx]
                self.video_to_indices.setdefault(vid, []).append(idx)

        # current sampled indices for this epoch
        self.indices = self._sample_indices()

    def _sample_indices(self):
        indices = []
        for vid, idxs in self.video_to_indices.items():
            # jika jumlah chunk di video < chunks_per_video -> ambil semuanya
            k = min(self.chunks_per_video, len(idxs))
            chosen = random.sample(idxs, k)
            indices.extend(chosen)
        random.shuffle(indices)
        return indices

    def resample(self):
        """Panggil di awal setiap epoch untuk memilih chunk baru per video."""
        self.indices = self._sample_indices()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        base_idx = self.indices[idx]
        return self.base[base_idx]  # (frames, label, vid) or whatever base returns


class ChunkDatasetOULU_H5(Dataset):
    """Load OULU chunks from OULU-NPU/universal_hdf5 (oulu_universal.h5 + metadata json).
    Keeps the same output contract as other chunk datasets: (chunk_tensor, label, video_id)
    Accepts the original annotation_file to get labels (protocol or standard), but reads frames
    from the HDF5 file. This preserves label handling while sourcing data from universal_hdf5.
    
    Optimized for multiprocessing DataLoader:
       - Lazy HDF5 opening per worker process
       - Proper cleanup with __del__
       - HDF5 chunk cache tuning
    """
    def __init__(self, root_dir, annotation_file, chunk_size=10, transform=None, use_mtcnn=True):
        self.root_dir = root_dir
        self.chunk_size = chunk_size
        self.transform = transform
        self.use_mtcnn = use_mtcnn
        
        # Store paths based on dataset type
        if use_mtcnn:
            self.h5_path = os.path.join(root_dir, "oulu_universal_mtcnn.h5")
            metadata_path = os.path.join(root_dir, "oulu_metadata_mtcnn.json")
        else:
            self.h5_path = os.path.join(root_dir, "oulu_universal.h5")
            metadata_path = os.path.join(root_dir, "oulu_universal_metadata.json")

        # load metadata mapping
        with open(metadata_path, "r") as f:
            self.metadata = json.load(f)

        # DON'T open HDF5 here - will be opened per worker process
        self.h5file = None

        # parse annotation_file to build video list and labels (same logic as ChunkDatasetOULU)
        first_entry = str(annotation_file.iloc[0, 0])
        if ',' in first_entry:
            # protocol format
            self.is_protocol_format = True
            self.video_list = [entry.split(',')[1] for entry in annotation_file[0].tolist()]
            self.label_list = [0 if entry.startswith('+') else 1 for entry in annotation_file[0].tolist()]
        else:
            self.is_protocol_format = False
            self.video_list = [os.path.basename(str(v)) for v in annotation_file[0].tolist()]
            self.label_list = annotation_file[3].tolist()

        # Build mapping video_id -> list of metadata keys (sorted by chunk_idx)
        self.video_to_keys = defaultdict(list)
        for key, meta in self.metadata.items():
            vid = meta.get("video_id")
            if vid is None:
                continue
            self.video_to_keys[vid].append((int(meta.get("chunk_idx", 0)), key))

        # sort keys per video by chunk_idx
        for vid, lst in list(self.video_to_keys.items()):
            lst_sorted = sorted(lst, key=lambda x: x[0])
            self.video_to_keys[vid] = [k for _, k in lst_sorted]

        # build keys list in the same order as video_list
        self.keys = []
        self.video_index_of_key = []  # parallel array for mapping key -> video_idx
        for vid_idx, vid_name in enumerate(self.video_list):
            if self.is_protocol_format:
                vid_id = vid_name
            else:
                vid_id = vid_name[:-4]  # remove .avi

            if vid_id in self.video_to_keys:
                klist = self.video_to_keys[vid_id]
                self.keys.extend(klist)
                self.video_index_of_key.extend([vid_idx] * len(klist))
            else:
                # warn if missing
                print(f"Warning: no HDF5 chunks found for video '{vid_id}' in {root_dir}")
        
        print(f"Loaded {len(self.keys)} chunks from {len(self.video_list)} videos")
    
    def __del__(self):
        """Close HDF5 file when dataset is destroyed"""
        if hasattr(self, 'h5file') and self.h5file is not None:
            self.h5file.close()
    
    def _open_hdf5(self):
        """Lazy open HDF5 file - called per worker process"""
        if self.h5file is None:
            self.h5file = h5py.File(
                self.h5_path, 'r',
                rdcc_nbytes=1024**3,      # 1GB cache per worker
                rdcc_nslots=10000         # number of chunk slots
            )

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        # Open HDF5 on first access in this worker process
        self._open_hdf5()
        
        key = self.keys[idx]
        vid_idx = self.video_index_of_key[idx]

        frames = self.h5file[key][()]
        # if frames stored as (T,H,W,C)
        if frames.ndim == 4 and frames.shape[-1] in [1, 3]:
            frames = np.transpose(frames, (0, 3, 1, 2))  # (T,C,H,W)

        T = frames.shape[0]
        chunk = frames

        # padding
        if chunk.shape[0] < self.chunk_size:
            pad_len = self.chunk_size - chunk.shape[0]
            pad = np.zeros((pad_len, chunk.shape[1], chunk.shape[2], chunk.shape[3]), dtype=np.float32)
            chunk = np.concatenate([chunk, pad], axis=0)

        max_chunk = chunk.max()
        chunk = torch.tensor(chunk, dtype=torch.float32) / (max_chunk if max_chunk > 0 else 1.0)
        
        # Apply ImageNet normalization: (x - mean) / std
        # chunk is (T, C, H, W), mean/std is (1, 3, 1, 1) -> broadcast to (T, 3, 1, 1)
        mean_val = mean.squeeze(0)  # (3, 1, 1)
        std_val = std.squeeze(0)    # (3, 1, 1)
        chunk = (chunk - mean_val) / std_val

        if self.transform:
            if random.random() < 0.5:
                chunk = torch.stack([self.transform(f) for f in chunk])

        # label handling
        if self.is_protocol_format:
            label = float(self.label_list[vid_idx])
        else:
            label_raw = self.label_list[vid_idx]
            label = 0.0 if label_raw == 0 else 1.0
        label = torch.tensor(label, dtype=torch.float32)

        # video id return (without extension)
        if self.is_protocol_format:
            video_id = self.video_list[vid_idx]
        else:
            video_id = self.video_list[vid_idx][:-4]
        return chunk, label, video_id


# ======== ResNet-152 FAS Classifier ========

class ResNet152FAS(nn.Module):
    """
    ResNet-152 untuk Face Anti-Spoofing classification.
    Pretrained pada ImageNet, fine-tuned untuk binary classification (live vs spoof).
    """
    def __init__(self, num_classes=1, pretrained=True):
        super().__init__()
        
        if pretrained:
            self.backbone = resnet152(weights=ResNet152_Weights.IMAGENET1K_V2)
        else:
            self.backbone = resnet152(weights=None)
        
        # Replace final FC layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, num_classes)
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) atau (B, T, C, H, W)
        Returns:
            logits: (B,) or (B, T)
        """
        if x.dim() == 5:
            # Temporal input: (B, T, C, H, W)
            B, T, C, H, W = x.shape
            x = x.view(B * T, C, H, W)
            out = self.backbone(x)
            out = out.view(B, T)
            out = out.mean(dim=1)  # Average over time
        else:
            # Single frame: (B, C, H, W)
            out = self.backbone(x)
        
        # Ensure output is always 1D with shape [B]
        if out.dim() == 2:
            out = out.squeeze(-1)
        return out
    
    def get_features(self, x):
        """Extract features before final FC layer."""
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x = x.view(B * T, C, H, W)
        
        # Forward through backbone except FC
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        
        return x


# ======== PGD Attack ========

class PGDAttack:
    """
    Projected Gradient Descent (PGD) Attack untuk Face Anti-Spoofing.
    
    Implementasi sesuai metodologi IlluAttack:
    - White-box attack dengan surrogate model (ResNet-152)
    - Iterative gradient-based perturbation
    - Tujuan: memaksimalkan loss untuk menyebabkan misclassification
    
    Args:
        model: trained FAS classifier (frozen)
        eps: maximum perturbation magnitude (L-infinity)
        alpha: step size per iteration
        num_steps: number of PGD iterations
        random_start: whether to use random initialization
    """
    def __init__(self, model, eps=40/255, alpha=2/255, num_steps=40, 
                 random_start=True, targeted=False):
        self.model = model
        self.eps = eps
        self.alpha = alpha
        self.num_steps = num_steps
        self.random_start = random_start
        self.targeted = targeted
        
        # Loss function
        self.criterion = nn.BCEWithLogitsLoss()
    
    def attack(self, images, labels):
        """
        Generate adversarial examples.
        
        Args:
            images: (B, C, H, W) clean images, normalized
            labels: (B,) ground truth labels (0=spoof, 1=live)
        
        Returns:
            adv_images: (B, C, H, W) adversarial images
        """
        images = images.clone().detach()
        labels = labels.clone().detach()
        
        # Denormalize untuk perturbation (agar eps dalam pixel space)
        mean_tensor = mean.to(images.device)
        std_tensor = std.to(images.device)
        
        # Compute bounds in normalized space
        # x_norm = (x - mean) / std
        # x = x_norm * std + mean
        # Lower bound: 0 -> (0 - mean) / std
        # Upper bound: 1 -> (1 - mean) / std
        lower_bound = (0 - mean_tensor) / std_tensor
        upper_bound = (1 - mean_tensor) / std_tensor
        
        # Convert eps to normalized space
        eps_norm = self.eps / std_tensor
        alpha_norm = self.alpha / std_tensor
        
        # Initialize adversarial images
        if self.random_start:
            # Random start within eps ball
            delta = torch.empty_like(images).uniform_(-1, 1)
            delta = delta * eps_norm
            adv_images = images + delta
            adv_images = torch.clamp(adv_images, lower_bound, upper_bound)
        else:
            adv_images = images.clone()
        
        adv_images.requires_grad_(True)
        
        # PGD iterations
        for _ in range(self.num_steps):
            adv_images.requires_grad_(True)
            
            # Forward pass
            outputs = self.model(adv_images)
            
            # Compute loss
            if self.targeted:
                # Targeted attack: minimize loss towards target
                loss = -self.criterion(outputs, labels)
            else:
                # Untargeted attack: maximize loss (cause misclassification)
                loss = self.criterion(outputs, labels)
            
            # Backward pass
            self.model.zero_grad()
            loss.backward()
            
            # Get gradient sign
            grad_sign = adv_images.grad.sign()
            
            # Update adversarial images
            if self.targeted:
                adv_images = adv_images.detach() - alpha_norm * grad_sign
            else:
                adv_images = adv_images.detach() + alpha_norm * grad_sign
            
            # Project back to eps ball
            delta = adv_images - images
            delta = torch.clamp(delta, -eps_norm, eps_norm)
            adv_images = images + delta
            
            # Clamp to valid range
            adv_images = torch.clamp(adv_images, lower_bound, upper_bound)
        
        return adv_images.detach()
    
    def attack_batch(self, dataloader, device, desc="PGD Attack"):
        """
        Attack entire dataset.
        
        Returns:
            results: dict with clean/adv predictions, labels, ASR, etc.
        """
        self.model.eval()
        
        all_clean_preds = []
        all_adv_preds = []
        all_labels = []
        all_video_ids = []
        
        for batch in tqdm(dataloader, desc=desc):
            if len(batch) == 3:
                images, labels, video_ids = batch
            else:
                images, labels = batch
                video_ids = ['unknown'] * len(labels)
            
            images = images.to(device)
            labels = labels.float().to(device)
            
            # Clean predictions
            with torch.no_grad():
                clean_outputs = self.model(images)
                clean_preds = torch.sigmoid(clean_outputs)
            
            # Generate adversarial examples
            adv_images = self.attack(images, labels)
            
            # Adversarial predictions
            with torch.no_grad():
                adv_outputs = self.model(adv_images)
                adv_preds = torch.sigmoid(adv_outputs)
            
            all_clean_preds.extend(clean_preds.cpu().numpy())
            all_adv_preds.extend(adv_preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            if isinstance(video_ids, torch.Tensor):
                all_video_ids.extend(video_ids.cpu().numpy())
            else:
                all_video_ids.extend(video_ids)
        
        # Convert to arrays
        clean_preds = np.array(all_clean_preds)
        adv_preds = np.array(all_adv_preds)
        labels = np.array(all_labels)
        
        # Binary predictions (threshold = 0.5)
        clean_binary = (clean_preds >= 0.5).astype(int)
        adv_binary = (adv_preds >= 0.5).astype(int)
        labels_binary = labels.astype(int)
        
        # Calculate metrics
        results = self._calculate_metrics(clean_preds, adv_preds, labels, 
                                          clean_binary, adv_binary, labels_binary)
        results['video_ids'] = all_video_ids
        results['clean_preds'] = clean_preds
        results['adv_preds'] = adv_preds
        results['labels'] = labels
        
        return results
    
    def _calculate_metrics(self, clean_preds, adv_preds, labels, 
                           clean_binary, adv_binary, labels_binary):
        """Calculate attack metrics."""
        
        # Clean accuracy
        clean_correct = (clean_binary == labels_binary)
        clean_acc = clean_correct.mean()
        
        # Adversarial accuracy
        adv_correct = (adv_binary == labels_binary)
        adv_acc = adv_correct.mean()
        
        # Attack Success Rate (ASR)
        # ASR = proporsi sampel yang SEBELUMNYA benar, SEKARANG salah
        originally_correct = clean_binary == labels_binary
        now_wrong = adv_binary != labels_binary
        attack_success = originally_correct & now_wrong
        
        if originally_correct.sum() > 0:
            asr = attack_success.sum() / originally_correct.sum()
        else:
            asr = 0.0
        
        # ASR per class
        # Spoof -> Live (spoof berhasil lolos)
        spoof_mask = labels_binary == 0  # spoof
        spoof_correct = clean_binary[spoof_mask] == 0
        spoof_flipped = adv_binary[spoof_mask] == 1  # diprediksi live
        if spoof_correct.sum() > 0:
            asr_spoof_to_live = (spoof_correct & spoof_flipped).sum() / spoof_correct.sum()
        else:
            asr_spoof_to_live = 0.0
        
        # Live -> Spoof
        live_mask = labels_binary == 1  # live
        live_correct = clean_binary[live_mask] == 1
        live_flipped = adv_binary[live_mask] == 0  # diprediksi spoof
        if live_correct.sum() > 0:
            asr_live_to_spoof = (live_correct & live_flipped).sum() / live_correct.sum()
        else:
            asr_live_to_spoof = 0.0
        
        # AUC scores
        try:
            clean_auc = roc_auc_score(labels_binary, clean_preds)
        except:
            clean_auc = 0.5
        
        try:
            adv_auc = roc_auc_score(labels_binary, adv_preds)
        except:
            adv_auc = 0.5
        
        # ACER metrics
        # Clean
        fpr, tpr, _ = roc_curve(labels_binary, clean_preds)
        eer_idx = np.argmin(np.abs(fpr + tpr - 1))
        clean_apcer = fpr[eer_idx]
        clean_bpcer = 1 - tpr[eer_idx]
        clean_acer = (clean_apcer + clean_bpcer) / 2
        
        # Adversarial
        fpr, tpr, _ = roc_curve(labels_binary, adv_preds)
        eer_idx = np.argmin(np.abs(fpr + tpr - 1))
        adv_apcer = fpr[eer_idx]
        adv_bpcer = 1 - tpr[eer_idx]
        adv_acer = (adv_apcer + adv_bpcer) / 2
        
        return {
            'clean_accuracy': clean_acc,
            'clean_auc': clean_auc,
            'clean_apcer': clean_apcer,
            'clean_bpcer': clean_bpcer,
            'clean_acer': clean_acer,
            'adv_accuracy': adv_acc,
            'adv_auc': adv_auc,
            'adv_apcer': adv_apcer,
            'adv_bpcer': adv_bpcer,
            'adv_acer': adv_acer,
            'asr': asr,
            'asr_spoof_to_live': asr_spoof_to_live,
            'asr_live_to_spoof': asr_live_to_spoof,
            'n_samples': len(labels),
            'n_correct_clean': clean_correct.sum(),
            'n_correct_adv': adv_correct.sum(),
            'n_attack_success': attack_success.sum(),
        }


# ======== Training Functions ========

def train_resnet152(model, train_loader, device, config):
    """
    Train ResNet-152 untuk Face Anti-Spoofing.
    """
    model.train()
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5
    )
    
    # Mixed precision
    scaler = torch.amp.GradScaler() if config['use_amp'] else None
    
    best_loss = float('inf')
    best_model_state = None
    history = {'train_loss': [], 'train_auc': []}
    
    for epoch in range(config['epochs']):
        # Resample dataset di awal epoch (sama dengan OCIM)
        if hasattr(train_loader.dataset, 'resample'):
            train_loader.dataset.resample()
        
        model.train()
        epoch_loss = 0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}")
        for batch in pbar:
            if len(batch) == 3:
                images, labels, _ = batch
            else:
                images, labels = batch
            
            images = images.to(device)
            labels = labels.float().to(device)
            
            optimizer.zero_grad(set_to_none=True)
            
            if scaler is not None:
                with torch.amp.autocast(device_type=device.type):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            epoch_loss += loss.item()
            
            with torch.no_grad():
                preds = torch.sigmoid(outputs).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': loss.item()})
        
        # Epoch metrics
        epoch_loss /= len(train_loader)
        try:
            train_auc = roc_auc_score(all_labels, all_preds)
        except:
            train_auc = 0.5
        
        scheduler.step(epoch_loss)
        
        # Log
        print(f"Epoch {epoch+1}: Loss={epoch_loss:.4f}, Train AUC={train_auc:.4f}")
        
        history['train_loss'].append(epoch_loss)
        history['train_auc'].append(train_auc)
        
        # Save best model (berdasarkan train loss)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_model_state = model.state_dict().copy()
            print(f"  -> New best model (Loss={best_loss:.4f})")
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, history


def evaluate_model(model, dataloader, device, threshold=None):
    """Evaluate model on dataset."""
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 3:
                images, labels, _ = batch
            else:
                images, labels = batch
            
            images = images.to(device)
            labels = labels.float().to(device)
            
            with torch.amp.autocast(device_type=device.type):
                outputs = model(images)
            
            preds = torch.sigmoid(outputs).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    
    preds = np.array(all_preds)
    labels = np.array(all_labels)
    
    # Calculate best threshold from ROC (EER)
    fpr, tpr, thresholds = roc_curve(labels.astype(int), preds)
    eer_idx = np.argmin(np.abs(fpr + tpr - 1))
    best_threshold = thresholds[eer_idx]
    
    # Use provided threshold or best_threshold or 0.5
    if threshold is None:
        threshold = best_threshold
        
    # Binary predictions
    binary_preds = (preds >= threshold).astype(int)
    binary_labels = labels.astype(int)
    
    # Metrics
    accuracy = (binary_preds == binary_labels).mean()
    
    try:
        auc_score = roc_auc_score(binary_labels, preds)
    except:
        auc_score = 0.5
    
    # ACER
    apcer = fpr[eer_idx]
    bpcer = 1 - tpr[eer_idx]
    acer = (apcer + bpcer) / 2
    
    return {
        'accuracy': accuracy,
        'threshold': threshold,
        'best_threshold': best_threshold,

        'auc': auc_score,
        'apcer': apcer,
        'bpcer': bpcer,
        'acer': acer,
    }


# ======== Visualization ========

def plot_attack_results(results, save_path):
    """Plot attack results visualization."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Accuracy comparison
    ax = axes[0, 0]
    metrics = ['Accuracy', 'AUC', 'ACER']
    clean_vals = [results['clean_accuracy'], results['clean_auc'], results['clean_acer']]
    adv_vals = [results['adv_accuracy'], results['adv_auc'], results['adv_acer']]
    
    x = np.arange(len(metrics))
    width = 0.35
    ax.bar(x - width/2, clean_vals, width, label='Clean', color='green', alpha=0.7)
    ax.bar(x + width/2, adv_vals, width, label='Adversarial', color='red', alpha=0.7)
    ax.set_ylabel('Score')
    ax.set_title('Performance Comparison: Clean vs Adversarial')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_ylim(0, 1)
    
    # 2. ASR breakdown
    ax = axes[0, 1]
    asr_metrics = ['Overall ASR', 'Spoof→Live', 'Live→Spoof']
    asr_vals = [results['asr'], results['asr_spoof_to_live'], results['asr_live_to_spoof']]
    colors = ['orange', 'red', 'blue']
    ax.bar(asr_metrics, asr_vals, color=colors, alpha=0.7)
    ax.set_ylabel('Attack Success Rate')
    ax.set_title('Attack Success Rate Breakdown')
    ax.set_ylim(0, 1)
    for i, v in enumerate(asr_vals):
        ax.text(i, v + 0.02, f'{v:.2%}', ha='center', fontsize=10)
    
    # 3. Prediction distribution - Clean
    ax = axes[1, 0]
    clean_preds = results['clean_preds']
    labels = results['labels']
    live_preds = clean_preds[labels == 1]
    spoof_preds = clean_preds[labels == 0]
    ax.hist(live_preds, bins=30, alpha=0.7, label='Live', color='green')
    ax.hist(spoof_preds, bins=30, alpha=0.7, label='Spoof', color='red')
    ax.axvline(x=0.5, color='black', linestyle='--', label='Threshold')
    ax.set_xlabel('Prediction Score')
    ax.set_ylabel('Count')
    ax.set_title('Clean Predictions Distribution')
    ax.legend()
    
    # 4. Prediction distribution - Adversarial
    ax = axes[1, 1]
    adv_preds = results['adv_preds']
    live_preds_adv = adv_preds[labels == 1]
    spoof_preds_adv = adv_preds[labels == 0]
    ax.hist(live_preds_adv, bins=30, alpha=0.7, label='Live', color='green')
    ax.hist(spoof_preds_adv, bins=30, alpha=0.7, label='Spoof', color='red')
    ax.axvline(x=0.5, color='black', linestyle='--', label='Threshold')
    ax.set_xlabel('Prediction Score')
    ax.set_ylabel('Count')
    ax.set_title('Adversarial Predictions Distribution')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Attack results plot saved to: {save_path}")


def save_results(results, config, save_dir):
    """Save experiment results to files."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Save config
    config_path = os.path.join(save_dir, 'config.json')
    with open(config_path, 'w') as f:
        # Convert non-serializable items
        config_save = {k: str(v) if not isinstance(v, (int, float, str, bool, list, dict, type(None))) 
                       else v for k, v in config.items()}
        json.dump(config_save, f, indent=2)
    
    # Save metrics
    metrics_path = os.path.join(save_dir, 'attack_metrics.json')
    metrics = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v 
               for k, v in results.items() 
               if k not in ['video_ids', 'clean_preds', 'adv_preds', 'labels']}
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save detailed results
    results_path = os.path.join(save_dir, 'detailed_results.json')
    detailed = {
        'clean_preds': results['clean_preds'].tolist(),
        'adv_preds': results['adv_preds'].tolist(),
        'labels': results['labels'].tolist(),
        'video_ids': results['video_ids'],
    }
    with open(results_path, 'w') as f:
        json.dump(detailed, f)
    
    # Save summary text
    summary_path = os.path.join(save_dir, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("PGD ADVERSARIAL ATTACK EXPERIMENT RESULTS\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("CONFIGURATION:\n")
        f.write("-" * 40 + "\n")
        for k, v in config.items():
            f.write(f"  {k}: {v}\n")
        f.write("\n")
        
        f.write("BASELINE (CLEAN DATA):\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Accuracy: {results['clean_accuracy']:.4f} ({results['clean_accuracy']*100:.2f}%)\n")
        f.write(f"  AUC:      {results['clean_auc']:.4f}\n")
        f.write(f"  APCER:    {results['clean_apcer']:.4f}\n")
        f.write(f"  BPCER:    {results['clean_bpcer']:.4f}\n")
        f.write(f"  ACER:     {results['clean_acer']:.4f}\n")
        f.write("\n")
        
        f.write("ADVERSARIAL (AFTER PGD ATTACK):\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Accuracy: {results['adv_accuracy']:.4f} ({results['adv_accuracy']*100:.2f}%)\n")
        f.write(f"  AUC:      {results['adv_auc']:.4f}\n")
        f.write(f"  APCER:    {results['adv_apcer']:.4f}\n")
        f.write(f"  BPCER:    {results['adv_bpcer']:.4f}\n")
        f.write(f"  ACER:     {results['adv_acer']:.4f}\n")
        f.write("\n")
        
        f.write("ATTACK SUCCESS RATE (ASR):\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Overall ASR:    {results['asr']:.4f} ({results['asr']*100:.2f}%)\n")
        f.write(f"  Spoof → Live:   {results['asr_spoof_to_live']:.4f} ({results['asr_spoof_to_live']*100:.2f}%)\n")
        f.write(f"  Live → Spoof:   {results['asr_live_to_spoof']:.4f} ({results['asr_live_to_spoof']*100:.2f}%)\n")
        f.write("\n")
        
        f.write("STATISTICS:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Total samples:           {results['n_samples']}\n")
        f.write(f"  Correct (clean):         {results['n_correct_clean']}\n")
        f.write(f"  Correct (adversarial):   {results['n_correct_adv']}\n")
        f.write(f"  Attack successes:        {results['n_attack_success']}\n")
        f.write("\n")
        
        f.write("=" * 70 + "\n")
        f.write("Experiment completed successfully.\n")
        f.write("=" * 70 + "\n")
    
    print(f"\nResults saved to: {save_dir}")
    print(f"  - Config: {config_path}")
    print(f"  - Metrics: {metrics_path}")
    print(f"  - Detailed: {results_path}")
    print(f"  - Summary: {summary_path}")


# ======== Main Training Function ========

def main():
    """Main function to train ResNet-152 for FAS."""
    config = {
        # Dataset settings
        'oulu_base_dir': 'OULU-NPU',
        'results_base_dir': 'results',
        'protocol': 1,
        'use_mtcnn': False,
        
        # Training settings
        'epochs': 20,
        'batch_size': 12,
        'lr': 1e-4,
        'weight_decay': 1e-4,
        'num_workers': 8,
        'use_amp': True,
    }

    print("=" * 70)
    print("ResNet-152 FAS Training")
    print("=" * 70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # CUDA optimizations
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    
    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(
        config['results_base_dir'],
        'resnet152_training',
        f"protocol_{config['protocol']}_{timestamp}"
    )
    os.makedirs(results_dir, exist_ok=True)
    
    # Save config
    with open(os.path.join(results_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # Load datasets
    print("\n[Step 1] Loading datasets...")
    oulu_h5_root = os.path.join(config['oulu_base_dir'], "universal_hdf5")
    protocol_dir = os.path.join(
        config['oulu_base_dir'], 
        "Protocols", "Protocols", 
        f"Protocol_{config['protocol']}"
    )
    
    train_ann = pd.read_csv(os.path.join(protocol_dir, "Train.txt"), sep=" ", header=None)
    
    train_base = ChunkDatasetOULU_H5(
        root_dir=oulu_h5_root,
        annotation_file=train_ann,
        chunk_size=10,
        transform=None,
        use_mtcnn=config['use_mtcnn']
    )
    train_dataset = RandomChunkDataset(train_base, chunks_per_video=1)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True
    )
    
    # Train model
    print("\n[Step 2] Training ResNet-152...")
    model = ResNet152FAS(pretrained=True).to(device)
    
    model, history = train_resnet152(
        model, train_loader, device, config
    )
    
    # Save model
    model_path = os.path.join(results_dir, 'resnet152_fas.pth')
    torch.save(model.state_dict(), model_path)
    print(f"  Model saved to: {model_path}")
    
    # Save history
    history_path = os.path.join(results_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    print("\nTraining completed.")
    print(f"Results saved to: {results_dir}")


if __name__ == "__main__":
    main()
