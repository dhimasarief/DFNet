"""
Generate PGD Adversarial Examples to HDF5
==========================================

Script ini generate adversarial examples menggunakan ResNet-152 sebagai surrogate,
lalu simpan ke HDF5 file untuk testing offline pada model lain.

Keuntungan:
- Generate sekali, test berkali-kali
- Tidak perlu re-compute PGD setiap run
- Bisa test pada berbagai model (DFNet, dll) tanpa overhead PGD
- Reproducible experiments

Output HDF5 structure:
    /clean/{video_id}_{frame_idx}  -> clean image (C, H, W)
    /adv/{video_id}_{frame_idx}    -> adversarial image (C, H, W)
    /metadata                       -> labels, video_ids, attack config

Author: Seviko
"""

import os
import json
import h5py
import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

# Import dari script yang ada
from pgd_resnet_training import (
    PGDAttack, 
    ChunkDatasetOULU_H5,
    ResNet152FAS,
    mean,
    std
)


def denormalize_imagenet(images):
    """
    Denormalize images from ImageNet normalization back to [0, 1] range.
    
    Args:
        images: (B, C, H, W) or (B, T, C, H, W) normalized images
    
    Returns:
        images: same shape as input, in [0, 1] range
    """
    mean_tensor = mean.to(images.device)
    std_tensor = std.to(images.device)
    
    # Handle both 4D (B, C, H, W) and 5D (B, T, C, H, W) inputs
    if images.dim() == 5:
        # Reshape mean/std to (1, 1, 3, 1, 1) for broadcasting to (B, T, C, H, W)
        mean_tensor = mean_tensor.view(1, 1, 3, 1, 1)
        std_tensor = std_tensor.view(1, 1, 3, 1, 1)
    
    # x_norm = (x - mean) / std
    # x = x_norm * std + mean
    images = images * std_tensor + mean_tensor
    images = torch.clamp(images, 0, 1)
    
    return images


def normalize_by_max(images, eps=1e-6):
    """
    Normalize images by per-sample max to [0, 1].
    Supports 4D (B, C, H, W) and 5D (B, T, C, H, W) tensors.
    """
    if images.dim() == 5:
        # (B, T, C, H, W) -> reduce over T,C,H,W
        max_vals = images.amax(dim=(1, 2, 3, 4), keepdim=True)
    else:
        # (B, C, H, W) -> reduce over C,H,W
        max_vals = images.amax(dim=(1, 2, 3), keepdim=True)

    max_vals = torch.clamp(max_vals, min=eps)
    return images / max_vals


def preview_single_example(config):
    """
    Preview 1 PGD adversarial example sebelum generate full HDF5.
    Returns True jika user mau lanjut, False jika tidak.
    """
    print("\n" + "=" * 80)
    print("PREVIEW MODE - Generating 1 Example")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load dataset (ambil 1 sample)
    oulu_h5_root = os.path.join(config['oulu_base_dir'], "universal_hdf5")
    protocol_dir = os.path.join(
        config['oulu_base_dir'], 
        "Protocols", "Protocols", 
        f"Protocol_{config['protocol']}"
    )
    
    test_ann = pd.read_csv(os.path.join(protocol_dir, "Test.txt"), sep=" ", header=None)
    
    test_base = ChunkDatasetOULU_H5(
        root_dir=oulu_h5_root,
        annotation_file=test_ann,
        chunk_size=10,
        transform=None,
        use_mtcnn=config['use_mtcnn']
    )
    
    test_loader = DataLoader(test_base, batch_size=1, shuffle=False, num_workers=2)
    
    # Load model
    print("\n[Preview] Loading ResNet-152...")
    resnet_model = ResNet152FAS(pretrained=True).to(device)
    
    if config['resnet_model_path'] and os.path.exists(config['resnet_model_path']):
        resnet_model.load_state_dict(torch.load(config['resnet_model_path'], map_location=device))
        print(f"  Model loaded from: {config['resnet_model_path']}")
    else:
        print("  WARNING: Using untrained ResNet-152 (random weights)!")
        print("  This will result in poor attack performance!")
        response = input("  Continue anyway? (y/n): ").strip().lower()
        if response != 'y':
            return False
    
    resnet_model.eval()
    for param in resnet_model.parameters():
        param.requires_grad = False
    
    # Setup attacker
    print("\n[Preview] Setting up PGD attacker...")
    print(f"  ε = {config['eps']} ({int(config['eps']*255)}/255)")
    print(f"  α = {config['alpha']} ({int(config['alpha']*255)}/255)")
    print(f"  Steps = {config['pgd_steps']}")
    
    attacker = PGDAttack(
        model=resnet_model,
        eps=config['eps'],
        alpha=config['alpha'],
        num_steps=config['pgd_steps'],
        random_start=config['random_start']
    )
    
    # Generate 1 example
    print("\n[Preview] Generating adversarial example...")
    
    for batch in test_loader:
        if len(batch) == 3:
            images, labels, video_ids = batch
        else:
            images, labels = batch
            video_ids = ['sample']
        
        images = images.to(device)  # (B, T, C, H, W)
        labels_gpu = labels.float().to(device)
        
        # Handle temporal dimension: Flatten to (B*T, C, H, W)
        # We attack each frame individually to maximize attack success rate.
        if images.dim() == 5:  # (B, T, C, H, W)
            B, T, C, H, W = images.shape
            images_flat = images.view(B * T, C, H, W)
            labels_flat = labels_gpu.repeat_interleave(T)
        else:
            images_flat = images
            labels_flat = labels_gpu
        
        # Clean prediction
        with torch.no_grad():
            clean_out = resnet_model(images_flat)
            clean_pred = torch.sigmoid(clean_out).mean().item()
        
        # Generate adversarial on flattened frames
        # Implement Random Restarts for Preview
        adv_images_flat = attacker.attack(images_flat, labels_flat)
        
        # Check success
        with torch.no_grad():
            adv_out = resnet_model(adv_images_flat)
            adv_probs = torch.sigmoid(adv_out).squeeze()
            adv_preds_binary = (adv_probs >= 0.5).long()
            labels_binary = labels_flat.long()
            if adv_probs.ndim == 0: # Handle scalar case
                 is_success = (adv_preds_binary != labels_binary).unsqueeze(0)
            else:
                 is_success = (adv_preds_binary != labels_binary)
        
        # Retry logic
        restart_count = 0
        MAX_RESTARTS = 10
        while (~is_success).any() and restart_count < MAX_RESTARTS:
            restart_count += 1
            print(f"  [Preview] Retry {restart_count}/{MAX_RESTARTS} for { (~is_success).sum() } failed frames...")
            failed_indices = torch.where(~is_success)[0]
            retry_adv = attacker.attack(images_flat[failed_indices], labels_flat[failed_indices])
            
            with torch.no_grad():
                retry_out = resnet_model(retry_adv)
                retry_probs = torch.sigmoid(retry_out).squeeze()
                
            # Update
            adv_images_flat[failed_indices] = retry_adv
            
            # Re-check
            if retry_probs.ndim == 0:
                 retry_success = ((retry_probs >= 0.5).long() != labels_flat[failed_indices].long()).unsqueeze(0)
            else:
                 retry_success = ((retry_probs >= 0.5).long() != labels_flat[failed_indices].long())
            
            is_success[failed_indices] = retry_success

        # Adversarial prediction (final)
        with torch.no_grad():
            adv_out = resnet_model(adv_images_flat)
            adv_pred = torch.sigmoid(adv_out).mean().item()
            
        # Reshape back to (B, T, C, H, W) for visualization and storage
        if images.dim() == 5:
            adv_images_full = adv_images_flat.view(B, T, C, H, W)
            perturbation = adv_images_full - images
        else:
            adv_images_full = adv_images_flat
            perturbation = adv_images_full - images
        
        # Denormalize
        clean_denorm = denormalize_imagenet(images)
        adv_denorm = denormalize_imagenet(adv_images_full)
        
        # Optional: normalize by max (DFNet-style)
        if config.get('use_max_normalization', True):
            clean_denorm = normalize_by_max(clean_denorm)
            adv_denorm = normalize_by_max(adv_denorm)
        
        perturbation = adv_denorm - clean_denorm
        
        # Handle temporal dimension: (B, T, C, H, W) -> take first frame
        # If 5D, take [0, 0] (first batch, first frame)
        # If 4D, take [0] (first batch)
        if clean_denorm.dim() == 5:
            clean_frame = clean_denorm[0, 0]  # (C, H, W)
            adv_frame = adv_denorm[0, 0]
            pert_frame = perturbation[0, 0]
        else:
            clean_frame = clean_denorm[0]
            adv_frame = adv_denorm[0]
            pert_frame = perturbation[0]
        
        # Convert to numpy (C,H,W) -> (H,W,C)
        clean_np = clean_frame.cpu().numpy().transpose(1, 2, 0)
        adv_np = adv_frame.cpu().numpy().transpose(1, 2, 0)
        pert_np = pert_frame.cpu().numpy().transpose(1, 2, 0)
        
        clean_np = np.clip(clean_np, 0, 1)
        adv_np = np.clip(adv_np, 0, 1)
        
        # Visualize
        label_name = "Live" if labels[0].item() == 1 else "Spoof"
        vid_id = video_ids[0] if isinstance(video_ids, list) else str(video_ids[0])
        attack_success = (clean_pred >= 0.5) != (adv_pred >= 0.5)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        
        # Clean
        axes[0, 0].imshow(clean_np)
        axes[0, 0].set_title(f'Clean Image\nLabel: {label_name}\nPrediction: {clean_pred:.4f}',
                            fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        # Adversarial
        axes[0, 1].imshow(adv_np)
        axes[0, 1].set_title(f'Adversarial Image\nLabel: {label_name}\nPrediction: {adv_pred:.4f}',
                            fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        # Perturbation (x20)
        pert_vis = pert_np * 20 + 0.5
        pert_vis = np.clip(pert_vis, 0, 1)
        axes[1, 0].imshow(pert_vis)
        axes[1, 0].set_title(f'Perturbation (×20)\nL∞ = {np.abs(pert_np).max():.4f}\nε = {config["eps"]:.4f}',
                            fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        
        # Stats
        stats_text = f"""PGD Configuration:
━━━━━━━━━━━━━━━━━━━━━
ε:           {config['eps']:.4f} ({int(config['eps']*255)}/255)
α:           {config['alpha']:.4f} ({int(config['alpha']*255)}/255)
Steps:       {config['pgd_steps']}
Random:      {config['random_start']}

Results:
━━━━━━━━━━━━━━━━━━━━━
Video:       {vid_id}
Label:       {label_name}
Clean:       {clean_pred:.4f}
Adversarial: {adv_pred:.4f}
Success:     {'YES' if attack_success else 'NO'}

RGB Statistics:
━━━━━━━━━━━━━━━━━━━━━
Clean mean:  ({clean_np[:,:,0].mean():.3f}, {clean_np[:,:,1].mean():.3f}, {clean_np[:,:,2].mean():.3f})
Adv mean:    ({adv_np[:,:,0].mean():.3f}, {adv_np[:,:,1].mean():.3f}, {adv_np[:,:,2].mean():.3f})

Clean range: [{clean_np.min():.3f}, {clean_np.max():.3f}]
Adv range:   [{adv_np.min():.3f}, {adv_np.max():.3f}]"""
        
        axes[1, 1].text(0.05, 0.95, stats_text,
                       transform=axes[1, 1].transAxes,
                       fontsize=10, verticalalignment='top',
                       fontfamily='monospace',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        axes[1, 1].axis('off')
        
        plt.suptitle(f'PGD Attack Preview - ResNet-152 Surrogate\n'
                    f'Attack: {"SUCCESS" if attack_success else "FAILED"}',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save
        preview_dir = "results/pgd_preview"
        os.makedirs(preview_dir, exist_ok=True)
        preview_path = os.path.join(preview_dir, f'pgd_preview_{vid_id}.png')
        plt.savefig(preview_path, dpi=150, bbox_inches='tight')
        print(f"\n  Preview saved: {preview_path}")
        
        plt.show() 
        
        # Print summary
        print("\n" + "=" * 80)
        print("PREVIEW RESULTS")
        print("=" * 80)
        print(f"Video:             {vid_id}")
        print(f"Label:             {label_name}")
        print(f"Clean Prediction:  {clean_pred:.4f}")
        print(f"Adv Prediction:    {adv_pred:.4f}")
        print(f"Attack Success:    {'YES' if attack_success else 'NO'}")
        print(f"\nRGB means (clean): ({clean_np[:,:,0].mean():.3f}, {clean_np[:,:,1].mean():.3f}, {clean_np[:,:,2].mean():.3f})")
        print(f"RGB means (adv):   ({adv_np[:,:,0].mean():.3f}, {adv_np[:,:,1].mean():.3f}, {adv_np[:,:,2].mean():.3f})")
        print(f"\nPerturbation L∞:   {np.abs(pert_np).max():.4f} (limit: {config['eps']:.4f})")
        print("=" * 80)
        
        break  # Only 1 sample
    
    # Ask user
    print("\n" + "-" * 80)
    response = input("\nLanjut generate full HDF5? (y/n): ").strip().lower()
    print("-" * 80 + "\n")
    
    return response == 'y'


def generate_and_save_pgd_hdf5(config):
    """
    Generate PGD adversarial examples dan simpan ke HDF5.
    """
    
    print("=" * 80)
    print("GENERATE PGD ADVERSARIAL EXAMPLES TO HDF5")
    print("Surrogate Model: ResNet-152")
    print("=" * 80)
    print()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # CUDA optimizations
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(
        config['output_base_dir'],
        'pgd_hdf5',
        f"protocol_{config['protocol']}",
        f"eps{int(config['eps']*255)}_steps{config['pgd_steps']}"
    )
    os.makedirs(output_dir, exist_ok=True)
    
    # ========================================
    # Load Dataset
    # ========================================
    print("\n[1] Loading dataset...")
    
    oulu_h5_root = os.path.join(config['oulu_base_dir'], "universal_hdf5")
    protocol_dir = os.path.join(
        config['oulu_base_dir'], 
        "Protocols", "Protocols", 
        f"Protocol_{config['protocol']}"
    )
    
    test_ann = pd.read_csv(os.path.join(protocol_dir, "Test.txt"), sep=" ", header=None)
    print(f"  Test samples: {len(test_ann)}")
    
    # Dataset sama dengan OCIM
    test_base = ChunkDatasetOULU_H5(
        root_dir=oulu_h5_root,
        annotation_file=test_ann,
        chunk_size=10,
        transform=None,
        use_mtcnn=config['use_mtcnn']
    )
    
    test_loader = DataLoader(
        test_base,
        batch_size=config['batch_size'],
        shuffle=False,  # PENTING: jangan shuffle untuk reproducibility
        num_workers=config['num_workers'],
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True
    )
    
    print(f"  Total chunks: {len(test_base)}")
    
    # ========================================
    # Load ResNet-152 Surrogate Model
    # ========================================
    print("\n[2] Loading ResNet-152 surrogate model...")
    
    resnet_model = ResNet152FAS(pretrained=True).to(device)
    
    if config['resnet_model_path'] and os.path.exists(config['resnet_model_path']):
        print(f"  Loading from: {config['resnet_model_path']}")
        resnet_model.load_state_dict(torch.load(config['resnet_model_path'], map_location=device))
    else:
        print("  ERROR: ResNet-152 model path required!")
        print("  Please train ResNet-152 first using pgd_adversarial_experiment.py")
        return None
    
    resnet_model.eval()
    
    # Freeze model
    for param in resnet_model.parameters():
        param.requires_grad = False
    
    # ========================================
    # Setup PGD Attacker
    # ========================================
    print("\n[3] Setting up PGD attacker...")
    print(f"  ε = {config['eps']} ({int(config['eps']*255)}/255)")
    print(f"  α = {config['alpha']} ({int(config['alpha']*255)}/255)")
    print(f"  Steps = {config['pgd_steps']}")
    print(f"  Random Start = {config['random_start']}")
    
    attacker = PGDAttack(
        model=resnet_model,
        eps=config['eps'],
        alpha=config['alpha'],
        num_steps=config['pgd_steps'],
        random_start=config['random_start']
    )
    
    # ========================================
    # Generate Adversarial Examples & Save to HDF5
    # ========================================
    print("\n[4] Generating adversarial examples and saving to HDF5...")
    
    # Output paths
    h5_suffix = "_mtcnn" if config['use_mtcnn'] else ""
    h5_path = os.path.join(output_dir, f"pgd_adversarial{h5_suffix}.h5")
    metadata_path = os.path.join(output_dir, f"pgd_metadata{h5_suffix}.json")
    
    # Storage untuk metadata
    all_keys = []
    all_labels = []
    all_video_ids = []
    all_clean_preds = []
    all_adv_preds = []
    
    # Hitung total frames untuk progress bar
    total_batches = len(test_loader)
    
    # Open HDF5 file
    with h5py.File(h5_path, 'w') as h5f:
        # Create groups
        clean_grp = h5f.create_group('clean')
        adv_grp = h5f.create_group('adv')
        
        # Set chunk cache untuk write performance
        frame_idx = 0
        
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Generating PGD")):
            if len(batch) == 3:
                images, labels, video_ids = batch
            else:
                images, labels = batch
                video_ids = [f'frame_{i}' for i in range(len(labels))]
            
            images = images.to(device)  # (B, T, C, H, W)
            labels_gpu = labels.float().to(device)
            
            # Handle temporal dimension: Flatten to (B*T, C, H, W)
            # We attack each frame individually to maximize attack success rate.
            if images.dim() == 5:  # (B, T, C, H, W)
                B, T, C, H, W = images.shape
                images_flat = images.view(B * T, C, H, W)
                labels_flat = labels_gpu.repeat_interleave(T)
            else:
                images_flat = images
                labels_flat = labels_gpu
                B, C, H, W = images.shape
            
            # Get clean predictions (before attack)
            with torch.no_grad():
                # ResNet model handles flattened input naturally
                clean_out = resnet_model(images_flat)
                # Reshape back to (B, T) to get mean pred per video for logs
                if images.dim() == 5:
                    clean_preds_flat = torch.sigmoid(clean_out)
                    clean_preds_video = clean_preds_flat.view(B, T).mean(dim=1).cpu().numpy()
                else:
                    clean_preds_video = torch.sigmoid(clean_out).cpu().numpy()
            
            # Generate adversarial examples on flattened frames
            # Implement Random Restarts for 100% ASR
            # If attack fails, retry with new random start
            MAX_RESTARTS = 20
            
            # 1. Initial Attack
            adv_images_flat = attacker.attack(images_flat, labels_flat)
            
            # 2. Check success
            with torch.no_grad():
                adv_out = resnet_model(adv_images_flat)
                adv_probs = torch.sigmoid(adv_out).squeeze() # Shape (N,)
                
                # Success condition:
                # Label 1 (Live) -> Want prob < 0.5 (Spoof)
                # Label 0 (Spoof) -> Want prob >= 0.5 (Live)
                # Misclassified == Success
                adv_preds_binary = (adv_probs >= 0.5).long()
                labels_binary = labels_flat.long()
                
                if adv_probs.ndim == 0:
                     is_success = (adv_preds_binary != labels_binary).unsqueeze(0)
                else:
                     is_success = (adv_preds_binary != labels_binary)
            
            # 3. Retry loop for failed samples
            num_failed = (~is_success).sum().item()
            restart_count = 0
            
            if num_failed > 0:
                # Optimized retry loop
                while num_failed > 0 and restart_count < MAX_RESTARTS:
                    restart_count += 1
                    failed_indices = torch.where(~is_success)[0]
                    
                    # Attack only failed samples
                    # Note: We must re-extract failed images/labels
                    retry_images = images_flat[failed_indices]
                    retry_labels = labels_flat[failed_indices]
                    
                    # Run PGD again (random_start=True in config ensures new noise)
                    retry_adv = attacker.attack(retry_images, retry_labels)
                    
                    # Check new results
                    with torch.no_grad():
                        retry_out = resnet_model(retry_adv)
                        retry_probs = torch.sigmoid(retry_out).squeeze()
                        
                        if retry_probs.ndim == 0:
                            retry_preds_binary = (retry_probs >= 0.5).long()
                            retry_success = (retry_preds_binary != retry_labels.long()).unsqueeze(0)
                        else:
                            retry_preds_binary = (retry_probs >= 0.5).long()
                            retry_success = (retry_preds_binary != retry_labels.long())
                    
                    # Update the main adv_images_flat with successful retries
                    adv_images_flat[failed_indices] = retry_adv
                    
                    # Update success mask - using boolean indexing carefully
                    # retry_success corresponds to indices in failed_indices
                    # We want to update is_success at failed_indices
                    is_success[failed_indices] = retry_success
                    
                    num_failed = (~is_success).sum().item()
            
            # Final prediction check for logging
            with torch.no_grad():
                adv_out = resnet_model(adv_images_flat)
                if images.dim() == 5:
                    adv_preds_flat = torch.sigmoid(adv_out)
                    adv_preds_video = adv_preds_flat.view(B, T).mean(dim=1).cpu().numpy()
                else:
                    adv_preds_video = torch.sigmoid(adv_out).cpu().numpy()
            
            # Reshape back to (B, T, C, H, W)
            if images.dim() == 5:
                adv_images_full = adv_images_flat.view(B, T, C, H, W)
            else:
                adv_images_full = adv_images_flat
            
            # Denormalize untuk storage (simpan dalam [0, 1] range)
            clean_denorm = denormalize_imagenet(images)
            adv_denorm = denormalize_imagenet(adv_images_full)
            
            # Optional: normalize by max (DFNet-style)
            if config.get('use_max_normalization', True):
                clean_denorm = normalize_by_max(clean_denorm)
                adv_denorm = normalize_by_max(adv_denorm)
            
            clean_denorm = clean_denorm.cpu().numpy()
            adv_denorm = adv_denorm.cpu().numpy()
            
            # Save each chunk (with temporal dimension preserved)
            for i in range(B):
                vid_id = video_ids[i] if isinstance(video_ids, list) else str(video_ids[i])
                key = f"{vid_id}_{frame_idx}"
                
                # Save clean image (T, C, H, W) in float16 untuk hemat space
                clean_grp.create_dataset(
                    key, 
                    data=clean_denorm[i].astype(np.float16),  # (T, C, H, W) or (C, H, W)
                    compression='gzip',
                    compression_opts=4
                )
                
                # Save adversarial image  
                adv_grp.create_dataset(
                    key, 
                    data=adv_denorm[i].astype(np.float16),  # (T, C, H, W) or (C, H, W)
                    compression='gzip',
                    compression_opts=4
                )
                
                # Store metadata (1 entry per chunk, not per frame)
                all_keys.append(key)
                all_labels.append(float(labels[i]))
                all_video_ids.append(vid_id)
                all_clean_preds.append(float(clean_preds_video[i]))
                all_adv_preds.append(float(adv_preds_video[i]))
                
                frame_idx += 1
            
            # Progress update setiap 10 batch
            if (batch_idx + 1) % 10 == 0:
                tqdm.write(f"  Processed {frame_idx} frames...")
        
        # Save attack statistics sebagai dataset attributes
        h5f.attrs['eps'] = config['eps']
        h5f.attrs['alpha'] = config['alpha']
        h5f.attrs['pgd_steps'] = config['pgd_steps']
        h5f.attrs['random_start'] = config['random_start']
        h5f.attrs['protocol'] = config['protocol']
        h5f.attrs['use_mtcnn'] = config['use_mtcnn']
        h5f.attrs['total_frames'] = frame_idx
        h5f.attrs['surrogate_model'] = 'ResNet-152'
        h5f.attrs['created_at'] = timestamp
    
    print(f"\n  Saved {frame_idx} adversarial examples to: {h5_path}")
    
    # ========================================
    # Save Metadata JSON
    # ========================================
    print("\n[5] Saving metadata...")
    
    # Calculate attack metrics
    clean_preds_arr = np.array(all_clean_preds)
    adv_preds_arr = np.array(all_adv_preds)
    labels_arr = np.array(all_labels)
    labels_binary = labels_arr.astype(int)
    
    # Calculate best threshold from CLEAN data
    fpr, tpr, thresholds = roc_curve(labels_binary, clean_preds_arr)
    # Check if NaN appears in FPR/TPR (can happen if only one class present)
    if np.isnan(fpr).any() or np.isnan(tpr).any():
        print("Warning: NaN in ROC curve. Defaulting to threshold 0.5")
        best_threshold = 0.5
    else:
        eer_idx = np.argmin(np.abs(fpr + tpr - 1))
        best_threshold = thresholds[eer_idx]
        
    print(f"Optimal Threshold (EER) from clean data: {best_threshold:.4f}")
    
    clean_binary = (clean_preds_arr >= best_threshold).astype(int)
    adv_binary = (adv_preds_arr >= best_threshold).astype(int)
    
    clean_acc = (clean_binary == labels_binary).mean()
    adv_acc = (adv_binary == labels_binary).mean()
    
    # ASR calculation
    originally_correct = clean_binary == labels_binary
    now_wrong = adv_binary != labels_binary
    attack_success = originally_correct & now_wrong
    asr = attack_success.sum() / originally_correct.sum() if originally_correct.sum() > 0 else 0
    
    metadata = {
        'config': {
            'eps': config['eps'],
            'eps_int': int(config['eps'] * 255),
            'alpha': config['alpha'],
            'alpha_int': int(config['alpha'] * 255),
            'pgd_steps': config['pgd_steps'],
            'random_start': config['random_start'],
            'protocol': config['protocol'],
            'use_mtcnn': config['use_mtcnn'],
            'surrogate_model': 'ResNet-152',
            'resnet_model_path': config['resnet_model_path'],
        },
        'statistics': {
            'total_frames': frame_idx,
            'clean_accuracy': float(clean_acc),
            'adv_accuracy': float(adv_acc),
            'attack_success_rate': float(asr),
            'threshold': float(best_threshold),
            'n_live': int((labels_arr == 1).sum()),
            'n_spoof': int((labels_arr == 0).sum()),
        },
        'frame_data': {
            'keys': all_keys,
            'labels': all_labels,
            'video_ids': all_video_ids,
            'clean_preds': all_clean_preds,
            'adv_preds': all_adv_preds,
        },
        'created_at': timestamp,
    }
    
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"  Metadata saved to: {metadata_path}")
    
    # ========================================
    # Print Summary
    # ========================================
    print("\n" + "=" * 80)
    print("GENERATION COMPLETE")
    print("=" * 80)
    
    print(f"\nOutput files:")
    print(f"  HDF5:     {h5_path}")
    print(f"  Metadata: {metadata_path}")
    
    print(f"\nStatistics:")
    print(f"  Total frames:     {frame_idx}")
    print(f"  Clean accuracy:   {clean_acc:.4f} ({clean_acc*100:.2f}%)")
    print(f"  Adv accuracy:     {adv_acc:.4f} ({adv_acc*100:.2f}%)")
    print(f"  ASR (ResNet-152): {asr:.4f} ({asr*100:.2f}%)")
    
    # File size
    h5_size = os.path.getsize(h5_path) / (1024 * 1024)  # MB
    print(f"\n  HDF5 file size: {h5_size:.1f} MB")
    
    print("\n" + "=" * 80)
    print("You can now use 'evaluate_pgd_hdf5.py' to test on any model!")
    print("=" * 80)
    
    return h5_path, metadata_path


# ======== Main Entry ========

if __name__ == "__main__":
    
    config = {
        # Dataset settings
        'oulu_base_dir': 'OULU-NPU',
        'output_base_dir': 'results',
        'protocol': 1,
        'use_mtcnn': False,
        
        # DataLoader settings
        'batch_size': 7,
        'num_workers': 10,
        
        # Pretrained ResNet-152 path (REQUIRED)
        'resnet_model_path': 'results/pgd_attack/protocol_1/eps40_steps40_20260130_181054/resnet152_fas.pth',
        
        # PGD Attack settings (IlluAttack paper)
        'eps': 40/255,          # ε = 40/255 (maximum perturbation)
        'alpha': 2/255,         # α = 2/255 (step size)
        'pgd_steps': 40,        # 40 iterations
        'random_start': True,
        
        # Storage normalization
        'use_max_normalization': True,
    }
    
    print("\n" + "=" * 80)
    print("PGD ATTACK CONFIGURATION (IlluAttack Paper)")
    print("=" * 80)
    print(f"  ε (epsilon):    {config['eps']:.4f} = {int(config['eps']*255)}/255")
    print(f"  α (alpha):      {config['alpha']:.4f} = {int(config['alpha']*255)}/255")
    print(f"  Steps:          {config['pgd_steps']}")
    print(f"  Random Start:   {config['random_start']}")
    print(f"  Surrogate:      ResNet-152")
    print("=" * 80)
    
    # Preview dulu 1 example
    if preview_single_example(config):
        print("\nUser approved! Generating full HDF5...\n")
        generate_and_save_pgd_hdf5(config)
    else:
        print("\nUser cancelled. No HDF5 generated.")
        print("Tip: Adjust eps/alpha/pgd_steps in config if needed.\n")
