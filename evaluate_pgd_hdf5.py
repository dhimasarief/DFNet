"""
Evaluate PGD Adversarial Examples from HDF5
=============================================

Script ini load adversarial examples dari HDF5 yang sudah di-generate,
lalu test pada berbagai model (ResNet-152, DFNet, dll).

Keuntungan:
- Fast evaluation (no PGD computation)
- Same adversarial examples untuk fair comparison
- Bisa test model baru tanpa re-generate

Author: Seviko
"""

import os
import json
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc, roc_auc_score
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import random
from collections import defaultdict
import sys

# Import models
from pgd_resnet_training import ResNet152FAS

from DFNets_no_crop_fusion_OCIM_PCSeviko import DFNet


# ======== Dataset untuk load dari HDF5 ========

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
            metadata_path = os.path.join(root_dir, "oulu_universal_mtcnn_metadata.json")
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

class PGDAdversarialDataset(Dataset):
    """
    Load adversarial examples dari HDF5 yang sudah di-generate.
    """
    def __init__(self, h5_path, metadata_path, mode='adv'):
        """
        Args:
            h5_path: Path ke HDF5 file
            metadata_path: Path ke metadata JSON
            mode: 'clean' atau 'adv'
        """
        self.h5_path = h5_path
        self.mode = mode
        
        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        self.keys = self.metadata['frame_data']['keys']
        self.labels = self.metadata['frame_data']['labels']
        self.video_ids = self.metadata['frame_data']['video_ids']
        
        # Lazy HDF5 handle
        self._h5_file = None
    
    def _open_h5(self):
        if self._h5_file is None:
            self._h5_file = h5py.File(self.h5_path, 'r')
        return self._h5_file
    
    def __len__(self):
        return len(self.keys)
    
    def __getitem__(self, idx):
        key = self.keys[idx]
        label = self.labels[idx]
        video_id = self.video_ids[idx]
        
        h5 = self._open_h5()
        
        # Load image dari group yang sesuai
        group = 'adv' if self.mode == 'adv' else 'clean'
        image = h5[group][key][:]
        
        # Convert to float32
        image = image.astype(np.float32)
        
        # Convert to tensor
        image = torch.from_numpy(image)
        
        return image, float(label), video_id
    
    def __del__(self):
        if self._h5_file is not None:
            self._h5_file.close()


class PGDAdversarialDatasetTemporal(Dataset):
    """
    Load adversarial examples dan convert ke temporal format untuk DFNet.
    """
    def __init__(self, h5_path, metadata_path, mode='adv', chunk_size=10):
        """
        Args:
            h5_path: Path ke HDF5 file
            metadata_path: Path ke metadata JSON
            mode: 'clean' atau 'adv'
            chunk_size: Temporal dimension (repeat frame)
        """
        self.h5_path = h5_path
        self.mode = mode
        self.chunk_size = chunk_size
        
        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        self.keys = self.metadata['frame_data']['keys']
        self.labels = self.metadata['frame_data']['labels']
        self.video_ids = self.metadata['frame_data']['video_ids']
        
        # Lazy HDF5 handle
        self._h5_file = None
    
    def _open_h5(self):
        if self._h5_file is None:
            self._h5_file = h5py.File(self.h5_path, 'r')
        return self._h5_file
    
    def __len__(self):
        return len(self.keys)
    
    def __getitem__(self, idx):
        key = self.keys[idx]
        label = self.labels[idx]
        video_id = self.video_ids[idx]
        
        h5 = self._open_h5()
        
        # Load image
        group = 'adv' if self.mode == 'adv' else 'clean'
        image = h5[group][key][:]
        
        # Convert to float32
        image = image.astype(np.float32)
        
        # Convert to tensor
        image = torch.from_numpy(image)
        
        # Handle different shapes
        # If already has temporal dim: (T, C, H, W)
        # If single frame: (C, H, W)
        if image.dim() == 4:
            # Already (T, C, H, W), take first chunk_size frames
            temporal = image[:self.chunk_size]  # Take first chunk_size frames
            if temporal.size(0) < self.chunk_size:
                # Pad if necessary
                padding = self.chunk_size - temporal.size(0)
                temporal = torch.cat([temporal, temporal[-1:].repeat(padding, 1, 1, 1)], dim=0)
        elif image.dim() == 3:
            # (C, H, W) -> repeat to (T, C, H, W)
            temporal = image.unsqueeze(0).repeat(self.chunk_size, 1, 1, 1)
        else:
            raise ValueError(f"Unexpected image shape: {image.shape}")
        
        return temporal, float(label), video_id
    
    def __del__(self):
        if self._h5_file is not None:
            self._h5_file.close()


# ======== Evaluation Functions ========

def run_diagnostic_check(model, h5_path, metadata_path, device, model_name="Model"):
    """
    Diagnostic check on 5 Live and 5 Spoof videos to inspect predictions manually.
    """
    print(f"\nRUNNING DIAGNOSTIC ON 5 SPOOF & 5 LIVE SAMPLES ({model_name})")
    print("-" * 70)
    
    # Determine model type for dataset selection
    is_dfnet = 'DFNet' in model_name
    
    if is_dfnet:
        ds_clean = PGDAdversarialDatasetTemporal(h5_path, metadata_path, mode='clean', chunk_size=10)
        ds_adv = PGDAdversarialDatasetTemporal(h5_path, metadata_path, mode='adv', chunk_size=10)
    else:
        ds_clean = PGDAdversarialDataset(h5_path, metadata_path, mode='clean')
        ds_adv = PGDAdversarialDataset(h5_path, metadata_path, mode='adv')

    found_live = []
    found_spoof = []
    live_vids = set()
    spoof_vids = set()
    target_count = 5
    
    # Iterate to find samples with UNIQUE video IDs
    for i in range(len(ds_clean)):
        _, label, vid_id = ds_clean[i]
        lbl = int(label) # 0=Live, 1=Spoof
        
        if lbl == 0 and len(found_live) < target_count:
            if vid_id not in live_vids:
                found_live.append(i)
                live_vids.add(vid_id)
        elif lbl == 1 and len(found_spoof) < target_count:
            if vid_id not in spoof_vids:
                found_spoof.append(i)
                spoof_vids.add(vid_id)
            
        if len(found_live) >= target_count and len(found_spoof) >= target_count:
            break

    indices_to_check = found_live + found_spoof
            
    # Check predictions
    model.eval()
    with torch.no_grad():
        for i in indices_to_check:
            # Load Clean
            cl_img, cl_lbl, cl_vid = ds_clean[i]
            # Load Adv
            ad_img, ad_lbl, ad_vid = ds_adv[i]
            
            # Prepare input
            if is_dfnet:
                # (T, C, H, W) -> (1, T, C, H, W)
                cl_in = cl_img.unsqueeze(0).to(device)
                ad_in = ad_img.unsqueeze(0).to(device)
                
                # Forward (handle tuple output of DFNet)
                with torch.amp.autocast(device_type=device.type):
                    cl_out = model(cl_in)
                    ad_out = model(ad_in)
                    
                if isinstance(cl_out, tuple): cl_out = cl_out[0]
                if isinstance(ad_out, tuple): ad_out = ad_out[0]
            else:
                # (C, H, W) -> (1, C, H, W)
                cl_in = cl_img.unsqueeze(0).to(device)
                ad_in = ad_img.unsqueeze(0).to(device)
                
                cl_out = model(cl_in)
                ad_out = model(ad_in)
                
            cl_prob = torch.sigmoid(cl_out).item()
            ad_prob = torch.sigmoid(ad_out).item()
            
            label_str = "Live (0)" if cl_lbl == 0 else "Spoof (1)"
            print(f"VIDEO ID: {cl_vid} | True Label: {label_str}")
            
            print(f"  [Clean Input] Pred: {cl_prob:.4f} -> {'Spoof' if cl_prob>=0.5 else 'Live'}")
            print(f"  [Adv Input  ] Pred: {ad_prob:.4f} -> {'Spoof' if ad_prob>=0.5 else 'Live'}")
            
            # Success check logic
            success = False
            if cl_lbl == 1: # Original is SPOOF
                # Goal: Make it look LIVE (0)
                if ad_prob < 0.5: success = True
            else: # Original is LIVE
                # Goal: Make it look SPOOF (1)
                if ad_prob >= 0.5: success = True
                
            print(f"  Attack Success: {'YES' if success else 'NO'}")
            print("-" * 50)
            
    print("Done diagnostic.\n")


def evaluate_resnet152(model, dataloader, device, desc="Evaluating ResNet-152"):
    """Evaluate ResNet-152 on dataloader."""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_video_ids = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=desc):
            images, labels, video_ids = batch
            images = images.to(device)
            
            out = model(images)
            preds = torch.sigmoid(out).cpu().numpy()
            
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_video_ids.extend(video_ids)
    
    return np.array(all_preds), np.array(all_labels), all_video_ids


def evaluate_dfnet(model, dataloader, device, desc="Evaluating DFNet"):
    """Evaluate DFNet on temporal dataloader."""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_video_ids = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=desc):
            frames, labels, video_ids = batch
            frames = frames.to(device)
            
            with torch.amp.autocast(device_type=device.type):
                out, _, _ = model(frames)
            
            preds = torch.sigmoid(out).cpu().numpy()
            
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_video_ids.extend(video_ids)
    
    return np.array(all_preds), np.array(all_labels), all_video_ids


def calculate_metrics(clean_preds, adv_preds, labels):
    """Calculate comprehensive metrics using FIXED threshold from Clean data."""
    # Convert to numpy and sanitize NaN/Inf
    clean_preds = np.array(clean_preds, dtype=np.float32)
    adv_preds = np.array(adv_preds, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)
    
    # Keep only finite predictions
    finite_mask = np.isfinite(clean_preds) & np.isfinite(adv_preds)
    if not finite_mask.all():
        clean_preds = clean_preds[finite_mask]
        adv_preds = adv_preds[finite_mask]
        labels = labels[finite_mask]
    
    labels_binary = labels.astype(int)
    
    # 1. Determine Optimal Threshold on CLEAN data only
    fpr, tpr, thresholds = roc_curve(labels_binary, clean_preds)
    # Minimizing ACER = Minimizing (FPR + FNR) = Minimizing (FPR + (1-TPR))
    best_idx = np.argmin(np.abs(fpr + 1 - tpr))
    best_threshold = thresholds[best_idx]
    
    # 2. Define Helper for Metrics at Fixed Threshold
    def get_metrics_at_threshold(preds, targets, threshold):
        # Binary predictions based on threshold
        # If 1=Spoof, preds >= threshold means Spoof
        pred_binary = (preds >= threshold).astype(int)
        
        # Accuracy
        acc = (pred_binary == targets).mean()
        
        # Confusion Matrix elements
        # Convention: 0=Live, 1=Spoof
        
        # APCER: Spoof(1) misclassified as Live(0)
        # i.e. False Negatives (if Positive=Spoof)
        spoof_mask = (targets == 1)
        if spoof_mask.sum() > 0:
            # FN: Predicted 0 (Live) but was 1 (Spoof)
            apcer = (pred_binary[spoof_mask] == 0).mean()
        else:
            apcer = 0.0
        
        # BPCER: Live(0) misclassified as Spoof(1)
        # i.e. False Positives (if Positive=Spoof)
        live_mask = (targets == 0)
        if live_mask.sum() > 0:
            # FP: Predicted 1 (Spoof) but was 0 (Live)
            bpcer = (pred_binary[live_mask] == 1).mean()
        else:
            bpcer = 0.0
        
        acer = (apcer + bpcer) / 2
        return acc, apcer, bpcer, acer, pred_binary

    # 3. Calculate Clean Metrics
    clean_acc, clean_apcer, clean_bpcer, clean_acer, clean_binary_preds = \
        get_metrics_at_threshold(clean_preds, labels_binary, best_threshold)
        
    try:
        clean_auc = roc_auc_score(labels_binary, clean_preds)
    except:
        clean_auc = 0.5

    # 4. Calculate Adv Metrics (USING CLEAN THRESHOLD)
    adv_acc, adv_apcer, adv_bpcer, adv_acer, adv_binary_preds = \
        get_metrics_at_threshold(adv_preds, labels_binary, best_threshold)

    try:
        adv_auc = roc_auc_score(labels_binary, adv_preds)
    except:
        adv_auc = 0.5
    
    # 5. ASR (Attack Success Rate)
    # Count samples that were CORRECT in Clean but WRONG in Adv
    originally_correct = (clean_binary_preds == labels_binary)
    now_wrong = (adv_binary_preds != labels_binary)
    
    attack_success = originally_correct & now_wrong
    asr = attack_success.sum() / originally_correct.sum() if originally_correct.sum() > 0 else 0
    
    # ASR per class breakdown
    # Spoof -> Live (Target: Make Spoof look Live)
    spoof_indices = (labels_binary == 1) # Spoof is 1
    spoof_correct_clean = (clean_binary_preds[spoof_indices] == 1)
    spoof_flipped_adv = (adv_binary_preds[spoof_indices] == 0) # Flipped to 0 (Live)
    
    if spoof_correct_clean.sum() > 0:
        asr_spoof_to_live = (spoof_correct_clean & spoof_flipped_adv).sum() / spoof_correct_clean.sum()
    else:
        asr_spoof_to_live = 0.0
    
    # Live -> Spoof (Target: Make Live look Spoof)
    live_indices = (labels_binary == 0) # Live is 0
    live_correct_clean = (clean_binary_preds[live_indices] == 0)
    live_flipped_adv = (adv_binary_preds[live_indices] == 1) # Flipped to 1 (Spoof)
    
    if live_correct_clean.sum() > 0:
        asr_live_to_spoof = (live_correct_clean & live_flipped_adv).sum() / live_correct_clean.sum()
    else:
        asr_live_to_spoof = 0.0
    
    return {
        'threshold': float(best_threshold),
        'clean_accuracy': float(clean_acc),
        'clean_auc': float(clean_auc),
        'clean_apcer': float(clean_apcer),
        'clean_bpcer': float(clean_bpcer),
        'clean_acer': float(clean_acer),
        'adv_accuracy': float(adv_acc),
        'adv_auc': float(adv_auc),
        'adv_apcer': float(adv_apcer),
        'adv_bpcer': float(adv_bpcer),
        'adv_acer': float(adv_acer),
        'asr': float(asr),
        'asr_spoof_to_live': float(asr_spoof_to_live),
        'asr_live_to_spoof': float(asr_live_to_spoof),
    }


def plot_comparison(resnet_results, dfnet_results, save_path, config):
    """Plot comparison between ResNet-152 and DFNet."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    eps_str = f"{int(config['eps']*255)}/255"
    
    # Colors
    resnet_clean_color = '#2ecc71'
    resnet_adv_color = '#e74c3c'
    dfnet_clean_color = '#3498db'
    dfnet_adv_color = '#9b59b6'
    
    # 1. Accuracy Comparison
    ax = axes[0, 0]
    models = ['ResNet-152\n(Surrogate)', 'DFNet\n(Target)']
    clean_accs = [resnet_results['clean_accuracy'], dfnet_results['clean_accuracy']]
    adv_accs = [resnet_results['adv_accuracy'], dfnet_results['adv_accuracy']]
    
    x = np.arange(len(models))
    width = 0.35
    ax.bar(x - width/2, clean_accs, width, label='Clean', color=[resnet_clean_color, dfnet_clean_color])
    ax.bar(x + width/2, adv_accs, width, label='Adversarial', color=[resnet_adv_color, dfnet_adv_color])
    ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy: Clean vs Adversarial')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 1)
    
    # 2. AUC Comparison
    ax = axes[0, 1]
    clean_aucs = [resnet_results['clean_auc'], dfnet_results['clean_auc']]
    adv_aucs = [resnet_results['adv_auc'], dfnet_results['adv_auc']]
    
    ax.bar(x - width/2, clean_aucs, width, label='Clean', color=[resnet_clean_color, dfnet_clean_color])
    ax.bar(x + width/2, adv_aucs, width, label='Adversarial', color=[resnet_adv_color, dfnet_adv_color])
    ax.set_ylabel('AUC')
    ax.set_title('AUC: Clean vs Adversarial')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 1)
    
    # 3. ASR Comparison
    ax = axes[0, 2]
    asrs = [resnet_results['asr'], dfnet_results['asr']]
    colors = ['#e74c3c', '#9b59b6']
    bars = ax.bar(models, asrs, color=colors)
    ax.set_ylabel('Attack Success Rate')
    ax.set_title(f'ASR Comparison (ε={eps_str})')
    ax.set_ylim(0, 1)
    for bar, asr_val in zip(bars, asrs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{asr_val:.2%}', ha='center', fontsize=12, fontweight='bold')
    
    # 4. ACER Comparison
    ax = axes[1, 0]
    clean_acers = [resnet_results['clean_acer'], dfnet_results['clean_acer']]
    adv_acers = [resnet_results['adv_acer'], dfnet_results['adv_acer']]
    
    ax.bar(x - width/2, clean_acers, width, label='Clean', color=[resnet_clean_color, dfnet_clean_color])
    ax.bar(x + width/2, adv_acers, width, label='Adversarial', color=[resnet_adv_color, dfnet_adv_color])
    ax.set_ylabel('ACER')
    ax.set_title('ACER: Clean vs Adversarial')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 1)
    
    # 5. ASR by direction
    ax = axes[1, 1]
    asr_cats = ['Spoof→Live', 'Live→Spoof']
    resnet_asr_cats = [resnet_results['asr_spoof_to_live'], resnet_results['asr_live_to_spoof']]
    dfnet_asr_cats = [dfnet_results['asr_spoof_to_live'], dfnet_results['asr_live_to_spoof']]
    
    x_cats = np.arange(len(asr_cats))
    ax.bar(x_cats - width/2, resnet_asr_cats, width, label='ResNet-152', color=resnet_adv_color)
    ax.bar(x_cats + width/2, dfnet_asr_cats, width, label='DFNet', color=dfnet_adv_color)
    ax.set_ylabel('Attack Success Rate')
    ax.set_title('ASR by Attack Direction')
    ax.set_xticks(x_cats)
    ax.set_xticklabels(asr_cats)
    ax.legend()
    ax.set_ylim(0, 1)
    
    # 6. Summary table
    ax = axes[1, 2]
    ax.axis('off')
    
    delta_asr = dfnet_results['asr'] - resnet_results['asr']
    
    table_data = [
        ['Metric', 'ResNet-152', 'DFNet', 'Δ'],
        ['Clean Acc', f"{resnet_results['clean_accuracy']:.3f}", 
         f"{dfnet_results['clean_accuracy']:.3f}", 
         f"{dfnet_results['clean_accuracy'] - resnet_results['clean_accuracy']:+.3f}"],
        ['Adv Acc', f"{resnet_results['adv_accuracy']:.3f}", 
         f"{dfnet_results['adv_accuracy']:.3f}", 
         f"{dfnet_results['adv_accuracy'] - resnet_results['adv_accuracy']:+.3f}"],
        ['ASR ↓', f"{resnet_results['asr']:.3f}", 
         f"{dfnet_results['asr']:.3f}", 
         f"{delta_asr:+.3f}"],
        ['Clean AUC', f"{resnet_results['clean_auc']:.3f}", 
         f"{dfnet_results['clean_auc']:.3f}", 
         f"{dfnet_results['clean_auc'] - resnet_results['clean_auc']:+.3f}"],
        ['Adv AUC', f"{resnet_results['adv_auc']:.3f}", 
         f"{dfnet_results['adv_auc']:.3f}", 
         f"{dfnet_results['adv_auc'] - resnet_results['adv_auc']:+.3f}"],
    ]
    
    table = ax.table(cellText=table_data, loc='center', cellLoc='center',
                     colWidths=[0.25, 0.25, 0.25, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    for j in range(4):
        table[(0, j)].set_facecolor('#2c3e50')
        table[(0, j)].set_text_props(color='white', fontweight='bold')
    
    if delta_asr < 0:
        ax.set_title('DFNet MORE ROBUST', fontsize=12, fontweight='bold', color='green', pad=20)
    else:
        ax.set_title('DFNet VULNERABLE', fontsize=12, fontweight='bold', color='red', pad=20)
    
    plt.suptitle(f'Transfer Attack: ResNet-152 → DFNet (ε={eps_str}, {config["pgd_steps"]} steps)\n'
                 f'Adversarial examples loaded from HDF5', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Comparison plot saved to: {save_path}")


def run_evaluation(config):
    """Run evaluation from HDF5."""
    
    print("=" * 80)
    print("EVALUATE PGD ADVERSARIAL EXAMPLES FROM HDF5")
    print("=" * 80)
    print()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # CUDA optimizations
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    
    # Load metadata untuk info
    with open(config['metadata_path'], 'r') as f:
        pgd_metadata = json.load(f)
    
    print(f"\nHDF5 Info:")
    print(f"  Path: {config['h5_path']}")
    print(f"  Total frames: {pgd_metadata['statistics']['total_frames']}")
    print(f"  PGD config: ε={pgd_metadata['config']['eps_int']}/255, "
          f"steps={pgd_metadata['config']['pgd_steps']}")
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(
        config['output_base_dir'],
        'pgd_evaluation',
        f"protocol_{pgd_metadata['config']['protocol']}",
        f"eps{pgd_metadata['config']['eps_int']}_steps{pgd_metadata['config']['pgd_steps']}_{timestamp}"
    )
    os.makedirs(output_dir, exist_ok=True)
    
    # ========================================
    # Create Dataloaders
    # ========================================
    print("\n[1] Creating dataloaders from HDF5...")
    
    eval_resnet = config.get('eval_resnet', True)
    eval_dfnet = config.get('eval_dfnet', True)
    
    clean_loader = None
    adv_loader = None
    clean_loader_temporal = None
    adv_loader_temporal = None
    dataset_size = None
    
    if eval_resnet:
        # For ResNet-152 (single frame)
        clean_dataset = PGDAdversarialDataset(
            config['h5_path'], config['metadata_path'],
            mode='clean'
        )
        adv_dataset = PGDAdversarialDataset(
            config['h5_path'], config['metadata_path'],
            mode='adv'
        )
        
        clean_loader = DataLoader(
            clean_dataset, batch_size=config['batch_size'],
            shuffle=False, num_workers=config['num_workers'], pin_memory=True
        )
        adv_loader = DataLoader(
            adv_dataset, batch_size=config['batch_size'],
            shuffle=False, num_workers=config['num_workers'], pin_memory=True
        )
        dataset_size = len(clean_dataset)
    
    if eval_dfnet:
        # For DFNet (temporal)
        # Use ChunkDatasetOULU_H5 for Clean (No Attack) exactly like OCIM
        oulu_base_dir = config.get('oulu_base_dir', 'OULU-NPU')
        protocol_num = pgd_metadata['config'].get('protocol', 1)
        test_ann_path = os.path.join(oulu_base_dir, "Protocols", "Protocols", f"Protocol_{protocol_num}", "Test.txt")
        oulu_test_ann = pd.read_csv(test_ann_path, sep=" ", header=None)
        
        print(f"  [Clean] Loading CLEAN data from OULU original HDF5 (Same as OCIM)...")
        clean_dataset_temporal = ChunkDatasetOULU_H5(
            root_dir=os.path.join(oulu_base_dir, "universal_hdf5"),
            annotation_file=oulu_test_ann,
            chunk_size=10,
            transform=None, # Clean data should also be raw (but normalized 0-1)
            use_mtcnn=False
        )

        print(f"  [Adv] Loading ADVERSARIAL data from PGD HDF5...")
        adv_dataset_temporal = PGDAdversarialDatasetTemporal(
            config['h5_path'], config['metadata_path'],
            mode='adv', chunk_size=10
        )
        
        clean_loader_temporal = DataLoader(
            clean_dataset_temporal, batch_size=config['batch_size_dfnet'],
            shuffle=False, num_workers=config['num_workers'], pin_memory=True
        )
        adv_loader_temporal = DataLoader(
            adv_dataset_temporal, batch_size=config['batch_size_dfnet'],
            shuffle=False, num_workers=config['num_workers'], pin_memory=True
        )
        dataset_size = dataset_size or len(clean_dataset_temporal)
    
    if dataset_size is not None:
        print(f"  Dataset size: {dataset_size} frames")
    
    # ========================================
    # Load Models
    # ========================================
    print("\n[2] Loading models...")
    
    resnet_model = None
    dfnet_model = None
    
    if eval_resnet:
        resnet_model = ResNet152FAS(pretrained=True).to(device)
        if config['resnet_model_path'] and os.path.exists(config['resnet_model_path']):
            print(f"  Loading ResNet-152 from: {config['resnet_model_path']}")
            resnet_model.load_state_dict(torch.load(config['resnet_model_path'], map_location=device))
        resnet_model.eval()
        
        # Run diagnostic on ResNet
        run_diagnostic_check(resnet_model, config['h5_path'], config['metadata_path'], device, "ResNet-152")

    if eval_dfnet:
        dfnet_model = DFNet().to(device)
        if config['dfnet_model_path'] and os.path.exists(config['dfnet_model_path']):
            print(f"  Loading DFNet from: {config['dfnet_model_path']}")
            dfnet_model.load_state_dict(torch.load(config['dfnet_model_path'], map_location=device))
        else:
            print("  ERROR: DFNet model path required!")
            return None
        dfnet_model.eval()

        # Run diagnostic on DFNet
        run_diagnostic_check(dfnet_model, config['h5_path'], config['metadata_path'], device, "DFNet")
    
    # ========================================
    # Evaluate ResNet-152
    # ========================================
    resnet_results = None
    labels = None
    
    if eval_resnet:
        print("\n[3] Evaluating ResNet-152...")
        
        resnet_clean_preds, labels, _ = evaluate_resnet152(
            resnet_model, clean_loader, device, "ResNet-152 (Clean)"
        )
        resnet_adv_preds, _, _ = evaluate_resnet152(
            resnet_model, adv_loader, device, "ResNet-152 (Adv)"
        )
        
        resnet_results = calculate_metrics(resnet_clean_preds, resnet_adv_preds, labels)
        
        print(f"\n  ResNet-152 Results:")
        print(f"    Clean Accuracy:  {resnet_results['clean_accuracy']:.4f}")
        print(f"    Clean APCER:     {resnet_results['clean_apcer']:.4f}")
        print(f"    Clean BPCER:     {resnet_results['clean_bpcer']:.4f}")
        print(f"    Clean ACER:      {resnet_results['clean_acer']:.4f}")
        print(f"    Clean AUC:       {resnet_results['clean_auc']:.4f}")
        print(f"    Adv Accuracy:    {resnet_results['adv_accuracy']:.4f}")
        print(f"    Adv APCER:       {resnet_results['adv_apcer']:.4f}")
        print(f"    Adv BPCER:       {resnet_results['adv_bpcer']:.4f}")
        print(f"    Adv ACER:        {resnet_results['adv_acer']:.4f}")
        print(f"    Adv AUC:         {resnet_results['adv_auc']:.4f}")
        print(f"    ASR:             {resnet_results['asr']:.4f} ({resnet_results['asr']*100:.2f}%)")
    
    # ========================================
    # Evaluate DFNet
    # ========================================
    dfnet_results = None
    
    if eval_dfnet:
        print("\n[4] Evaluating DFNet...")
        
        dfnet_clean_preds, dfnet_labels, _ = evaluate_dfnet(
            dfnet_model, clean_loader_temporal, device, "DFNet (Clean)"
        )
        dfnet_adv_preds, _, _ = evaluate_dfnet(
            dfnet_model, adv_loader_temporal, device, "DFNet (Adv)"
        )
        
        labels_for_metrics = labels if labels is not None else dfnet_labels
        dfnet_results = calculate_metrics(dfnet_clean_preds, dfnet_adv_preds, labels_for_metrics)
        
        print(f"\n  DFNet Results:")
        print(f"    Clean Accuracy:  {dfnet_results['clean_accuracy']:.4f}")
        print(f"    Clean APCER:     {dfnet_results['clean_apcer']:.4f}")
        print(f"    Clean BPCER:     {dfnet_results['clean_bpcer']:.4f}")
        print(f"    Clean ACER:      {dfnet_results['clean_acer']:.4f}")
        print(f"    Clean AUC:       {dfnet_results['clean_auc']:.4f}")
        print(f"    Adv Accuracy:    {dfnet_results['adv_accuracy']:.4f}")
        print(f"    Adv APCER:       {dfnet_results['adv_apcer']:.4f}")
        print(f"    Adv BPCER:       {dfnet_results['adv_bpcer']:.4f}")
        print(f"    Adv ACER:        {dfnet_results['adv_acer']:.4f}")
        print(f"    Adv AUC:         {dfnet_results['adv_auc']:.4f}")
        print(f"    ASR:             {dfnet_results['asr']:.4f} ({dfnet_results['asr']*100:.2f}%)")
    
    # ========================================
    # Save Results
    # ========================================
    print("\n[5] Saving results...")
    
    # Plot comparison
    if resnet_results is not None and dfnet_results is not None:
        plot_path = os.path.join(output_dir, 'comparison_plot.png')
        plot_comparison(resnet_results, dfnet_results, plot_path, pgd_metadata['config'])
    
    # Save JSON results
    results = {
        'pgd_config': pgd_metadata['config'],
        'resnet152': resnet_results,
        'dfnet': dfnet_results,
    }
    if resnet_results is not None and dfnet_results is not None:
        results['transferability'] = dfnet_results['asr'] / resnet_results['asr'] if resnet_results['asr'] > 0 else 0
    
    results_path = os.path.join(output_dir, 'evaluation_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save summary text
    summary_path = os.path.join(output_dir, 'evaluation_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("EVALUATION OF PGD ADVERSARIAL EXAMPLES FROM HDF5\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("HDF5 SOURCE:\n")
        f.write(f"  Path: {config['h5_path']}\n")
        f.write(f"  ε = {pgd_metadata['config']['eps_int']}/255\n")
        f.write(f"  Steps = {pgd_metadata['config']['pgd_steps']}\n")
        f.write(f"  Total frames: {pgd_metadata['statistics']['total_frames']}\n\n")
        
        if resnet_results is not None:
            f.write("RESNET-152 (Surrogate - White-box):\n")
            f.write("-" * 40 + "\n")
            for k, v in resnet_results.items():
                f.write(f"  {k}: {v:.4f}\n")
            f.write("\n")
        
        if dfnet_results is not None:
            f.write("DFNET (Target - Black-box Transfer):\n")
            f.write("-" * 40 + "\n")
            for k, v in dfnet_results.items():
                f.write(f"  {k}: {v:.4f}\n")
            f.write("\n")
        
        if resnet_results is not None and dfnet_results is not None:
            delta_asr = dfnet_results['asr'] - resnet_results['asr']
            transferability = (dfnet_results['asr'] / resnet_results['asr'] * 100) if resnet_results['asr'] > 0 else 0
            
            f.write("ROBUSTNESS ANALYSIS:\n")
            f.write("-" * 40 + "\n")
            f.write(f"  Transferability Rate: {transferability:.1f}%\n")
            f.write(f"  ASR Difference: {delta_asr:+.4f}\n")
            
            if delta_asr < 0:
                f.write(f"\n  DFNet is MORE ROBUST to transfer attack\n")
                f.write(f"    ASR reduction: {abs(delta_asr)*100:.1f}%\n")
            else:
                f.write(f"\n  DFNet is VULNERABLE to transfer attack\n")
                f.write(f"    ASR increase: {abs(delta_asr)*100:.1f}%\n")
        
        f.write("\n" + "=" * 80 + "\n")
    
    print(f"\nResults saved to: {output_dir}")
    
    # ========================================
    # Print Final Summary
    # ========================================
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    
    if resnet_results is not None and dfnet_results is not None:
        print(f"\n{'Metric':<20} {'ResNet-152':<15} {'DFNet':<15} {'Δ':>10}")
        print("-" * 60)
        print(f"{'Clean Accuracy':<20} {resnet_results['clean_accuracy']:.4f}{'':<9} "
              f"{dfnet_results['clean_accuracy']:.4f}{'':<9} "
              f"{dfnet_results['clean_accuracy'] - resnet_results['clean_accuracy']:+.4f}")
        print(f"{'Clean APCER':<20} {resnet_results['clean_apcer']:.4f}{'':<9} "
              f"{dfnet_results['clean_apcer']:.4f}{'':<9} "
              f"{dfnet_results['clean_apcer'] - resnet_results['clean_apcer']:+.4f}")
        print(f"{'Clean BPCER':<20} {resnet_results['clean_bpcer']:.4f}{'':<9} "
              f"{dfnet_results['clean_bpcer']:.4f}{'':<9} "
              f"{dfnet_results['clean_bpcer'] - resnet_results['clean_bpcer']:+.4f}")
        print(f"{'Clean ACER':<20} {resnet_results['clean_acer']:.4f}{'':<9} "
              f"{dfnet_results['clean_acer']:.4f}{'':<9} "
              f"{dfnet_results['clean_acer'] - resnet_results['clean_acer']:+.4f}")
        print(f"{'Clean AUC':<20} {resnet_results['clean_auc']:.4f}{'':<9} "
              f"{dfnet_results['clean_auc']:.4f}{'':<9} "
              f"{dfnet_results['clean_auc'] - resnet_results['clean_auc']:+.4f}")
        print(f"{'Adv Accuracy':<20} {resnet_results['adv_accuracy']:.4f}{'':<9} "
              f"{dfnet_results['adv_accuracy']:.4f}{'':<9} "
              f"{dfnet_results['adv_accuracy'] - resnet_results['adv_accuracy']:+.4f}")
        print(f"{'Adv APCER':<20} {resnet_results['adv_apcer']:.4f}{'':<9} "
              f"{dfnet_results['adv_apcer']:.4f}{'':<9} "
              f"{dfnet_results['adv_apcer'] - resnet_results['adv_apcer']:+.4f}")
        print(f"{'Adv BPCER':<20} {resnet_results['adv_bpcer']:.4f}{'':<9} "
              f"{dfnet_results['adv_bpcer']:.4f}{'':<9} "
              f"{dfnet_results['adv_bpcer'] - resnet_results['adv_bpcer']:+.4f}")
        print(f"{'Adv ACER':<20} {resnet_results['adv_acer']:.4f}{'':<9} "
              f"{dfnet_results['adv_acer']:.4f}{'':<9} "
              f"{dfnet_results['adv_acer'] - resnet_results['adv_acer']:+.4f}")
        print(f"{'Adv AUC':<20} {resnet_results['adv_auc']:.4f}{'':<9} "
              f"{dfnet_results['adv_auc']:.4f}{'':<9} "
              f"{dfnet_results['adv_auc'] - resnet_results['adv_auc']:+.4f}")
        print(f"{'ASR ↓':<20} {resnet_results['asr']:.4f}{'':<9} "
              f"{dfnet_results['asr']:.4f}{'':<9} "
              f"{dfnet_results['asr'] - resnet_results['asr']:+.4f}")
        
        delta_asr = dfnet_results['asr'] - resnet_results['asr']
        transferability = (dfnet_results['asr'] / resnet_results['asr'] * 100) if resnet_results['asr'] > 0 else 0
        
        print(f"\nTRANSFERRABILITY: {transferability:.1f}%")
        
        if delta_asr < 0:
            print(f"\nDFNet is MORE ROBUST to transfer attack")
            print(f"   ASR Reduction: {abs(delta_asr)*100:.1f}% compared to ResNet-152")
        else:
            print(f"\nDFNet is VULNERABLE to transfer attack")
            print(f"   ASR Increase: {abs(delta_asr)*100:.1f}% compared to ResNet-152")
    elif resnet_results is not None:
        print("\nResNet-152 results only:")
        for k, v in resnet_results.items():
            print(f"  {k}: {v:.4f}")
    elif dfnet_results is not None:
        print("\nDFNet results only:")
        for k, v in dfnet_results.items():
            print(f"  {k}: {v:.4f}")
    else:
        print("\nNo evaluation results. Check config flags.")
    
    print("=" * 80)
    
    return resnet_results, dfnet_results


# ======== Main Entry ========

if __name__ == "__main__":
    
    config = {
        # HDF5 paths (generated by generate_pgd_hdf5.py)
        'h5_path': 'results/pgd_hdf5/protocol_1/eps40_steps40/pgd_adversarial.h5',
        'metadata_path': 'results/pgd_hdf5/protocol_1/eps40_steps40/pgd_metadata.json',
        'oulu_base_dir': 'OULU-NPU',
        
        # Output directory
        'output_base_dir': 'results',
        
        # Model paths
        'resnet_model_path': 'results/pgd_attack/protocol_1/eps40_steps40_20260130_181054/resnet152_fas.pth',
        'dfnet_model_path': 'results/.Final Weights/train oulu_test oulu/Protocol_1/dfnet_oulu_40_mixstyle.pth',
        
        # DataLoader settings
        'batch_size': 12,
        'batch_size_dfnet': 12,
        'num_workers': 8,
        
        # Evaluation toggles
        'eval_resnet': True,
        'eval_dfnet': True,
    }
    
    # Run evaluation
    run_evaluation(config)
