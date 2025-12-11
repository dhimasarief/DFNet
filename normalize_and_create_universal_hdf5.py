"""
Script untuk normalize semua format annotation OULU ke format Protocol
dan membuat satu HDF5 universal yang bisa diakses oleh semua protocol

Format Output: +1,video_id (real) atau -1,video_id (spoof)

Usage: python normalize_and_create_universal_hdf5.py
"""
import os
import json
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path

def normalize_annotation(annotation_path, output_path):
    """
    Normalize annotation file ke format protocol: +1,video_id atau -1,video_id
    
    Args:
        annotation_path: path ke annotation file asli
        output_path: path untuk save normalized annotation
    
    Returns:
        list of tuples: [(video_id, label), ...]
    """
    print(f"\n📄 Processing: {annotation_path}")
    
    # Load annotation
    with open(annotation_path, 'r') as f:
        first_line = f.readline().strip()
    
    # Detect delimiter
    if ',' in first_line:
        delimiter = ','
    else:
        delimiter = ' '
    
    annotation_file = pd.read_csv(annotation_path, sep=delimiter, header=None)
    first_entry = str(annotation_file.iloc[0, 0])
    
    normalized_data = []
    
    # Check format
    if ',' in first_entry and (first_entry.startswith('+') or first_entry.startswith('-')):
        # Already in protocol format: +1,video_id or -1,video_id
        print("   Format: Protocol (already normalized)")
        for entry in annotation_file[0].tolist():
            parts = entry.split(',')
            label = 0 if parts[0].startswith('+') else 1  # +1 = real (0), -1 = spoof (1)
            video_id = parts[1]
            normalized_data.append((video_id, label))
    
    elif annotation_file.shape[1] >= 4:
        # Standard format: video_name frame_start frame_end label
        print("   Format: Standard (converting...)")
        for idx, row in annotation_file.iterrows():
            video_name = str(row[0])
            label = int(row[3])  # 0 = real, 1/2 = spoof
            
            # Remove .avi extension if present
            if video_name.endswith('.avi'):
                video_id = video_name[:-4]
            else:
                video_id = video_name
            
            # Normalize label: 0 = real, anything else = spoof
            normalized_label = 0 if label == 0 else 1
            normalized_data.append((video_id, normalized_label))
    
    else:
        raise ValueError(f"Unknown format: {annotation_file.shape[1]} columns, first entry: {first_entry}")
    
    # Write normalized annotation
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        for video_id, label in normalized_data:
            prefix = '+1' if label == 0 else '-1'
            f.write(f"{prefix},{video_id}\n")
    
    print(f"   ✅ Normalized: {len(normalized_data)} entries")
    print(f"   💾 Saved to: {output_path}")
    
    return normalized_data

def create_universal_hdf5(npy_dir_train, npy_dir_test, output_dir, h5_filename="oulu_universal.h5"):
    """
    Create one universal HDF5 file containing ALL OULU videos (train + test)
    
    Args:
        npy_dir_train: folder dengan .npy files untuk train set
        npy_dir_test: folder dengan .npy files untuk test set
        output_dir: folder untuk save HDF5 dan metadata
        h5_filename: nama file HDF5 output
    """
    h5_path = os.path.join(output_dir, h5_filename)
    metadata_path = os.path.join(output_dir, h5_filename.replace('.h5', '_metadata.json'))
    
    print(f"\n📦 Creating Universal HDF5: {h5_path}")
    print(f"   Train NPY: {npy_dir_train}")
    print(f"   Test NPY: {npy_dir_test}")
    
    # Get all .npy files from both train and test
    train_npy_files = [f for f in os.listdir(npy_dir_train) if f.endswith('.npy')]
    test_npy_files = [f for f in os.listdir(npy_dir_test) if f.endswith('.npy')]
    
    all_npy_info = []
    for npy_file in train_npy_files:
        all_npy_info.append((os.path.join(npy_dir_train, npy_file), npy_file[:-4]))
    for npy_file in test_npy_files:
        all_npy_info.append((os.path.join(npy_dir_test, npy_file), npy_file[:-4]))
    
    print(f"   Total videos: {len(all_npy_info)} (Train: {len(train_npy_files)}, Test: {len(test_npy_files)})")
    
    metadata = {}
    
    with h5py.File(h5_path, 'w') as h5f:
        for npy_path, video_id in tqdm(all_npy_info, desc="Converting to Universal HDF5"):
            if not os.path.exists(npy_path):
                print(f"   ⚠️ File not found: {npy_path}")
                continue
            
            try:
                # Load frames
                frames = np.load(npy_path).astype(np.float32)
                
                # Transpose if needed (H,W,C,T) -> (T,C,H,W)
                if frames.shape[-1] in [1, 3]:
                    frames = np.transpose(frames, (0, 3, 1, 2))
                
                T = frames.shape[0]
                
                # Split into chunks of 10 frames
                chunk_size = 10
                num_chunks = T // chunk_size + (1 if T % chunk_size > 0 else 0)
                
                for chunk_idx in range(num_chunks):
                    start = chunk_idx * chunk_size
                    end = min(start + chunk_size, T)
                    chunk = frames[start:end]
                    
                    # Padding if needed
                    if chunk.shape[0] < chunk_size:
                        pad_len = chunk_size - chunk.shape[0]
                        pad = np.zeros((pad_len, chunk.shape[1], chunk.shape[2], chunk.shape[3]), dtype=np.float32)
                        chunk = np.concatenate([chunk, pad], axis=0)
                    
                    # Create key: video_id_chunkIdx
                    key = f"{video_id}_{chunk_idx}"
                    
                    # Save to HDF5 with compression
                    h5f.create_dataset(
                        key,
                        data=chunk,
                        compression="gzip",
                        compression_opts=4
                    )
                    
                    # Save metadata (label will be filled later based on annotation)
                    metadata[key] = {
                        "video_id": video_id,
                        "chunk_idx": chunk_idx,
                        "T": chunk.shape[0],
                        "label": None  # Will be filled when loading with specific annotation
                    }
                
                # Free memory
                del frames
            
            except Exception as e:
                print(f"   ⚠️ Error processing {npy_path}: {e}")
                continue
    
    # Save metadata
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"   ✅ Universal HDF5 created!")
    print(f"      HDF5: {h5_path}")
    print(f"      Metadata: {metadata_path}")
    print(f"      Total chunks: {len(metadata)}")

def main():
    base_dir = "/home/seviko/Seviko_C/SKRIPSI/OULU-NPU"
    
    print("=" * 70)
    print("OULU NORMALIZATION & UNIVERSAL HDF5 CREATION")
    print("=" * 70)
    
    # =====================================================
    # STEP 1: Normalize all annotations
    # =====================================================
    print("\n" + "🔄" * 35)
    print("STEP 1: NORMALIZING ALL ANNOTATIONS")
    print("🔄" * 35)
    
    normalized_dir = os.path.join(base_dir, "normalized_annotations")
    os.makedirs(normalized_dir, exist_ok=True)
    
    annotations_to_normalize = []
    
    # 1.1 Train/Test standard format
    annotations_to_normalize.append({
        "input": os.path.join(base_dir, "Train_files/Train_files/output/annotation.txt"),
        "output": os.path.join(normalized_dir, "train_normalized.txt")
    })
    annotations_to_normalize.append({
        "input": os.path.join(base_dir, "Test_files/Test_files/output/annotation.txt"),
        "output": os.path.join(normalized_dir, "test_normalized.txt")
    })
    
    # Protocol files already in correct format, no need to normalize!
    
    # Normalize all annotations
    for ann_info in annotations_to_normalize:
        if os.path.exists(ann_info["input"]):
            normalize_annotation(ann_info["input"], ann_info["output"])
        else:
            print(f"   ⚠️ File not found: {ann_info['input']}")
    
    # =====================================================
    # STEP 2: Create Universal HDF5
    # =====================================================
    print("\n" + "📦" * 35)
    print("STEP 2: CREATING UNIVERSAL HDF5")
    print("📦" * 35)
    
    npy_dir_train = os.path.join(base_dir, "Train_files/Train_files/output")
    npy_dir_test = os.path.join(base_dir, "Test_files/Test_files/output")
    output_dir = os.path.join(base_dir, "universal_hdf5")
    os.makedirs(output_dir, exist_ok=True)
    
    create_universal_hdf5(npy_dir_train, npy_dir_test, output_dir, "oulu_universal.h5")
    
    # =====================================================
    # SUMMARY
    # =====================================================
    print("\n" + "🎉" * 35)
    print("COMPLETE!")
    print("🎉" * 35)
    
    print("\n📋 Summary:")
    print(f"   ✅ Normalized annotations (standard format only) saved to: {normalized_dir}/")
    print(f"   ✅ Universal HDF5 saved to: {output_dir}/oulu_universal.h5")
    print(f"   ✅ Protocol annotations: Sudah format protocol, pakai file asli langsung!")
    
    print("\n💡 How to use:")
    print("   1. All annotations now in same format: +1,video_id or -1,video_id")
    print("   2. Use oulu_universal.h5 for ALL protocols")
    print("   3. Load specific protocol/dataset:")
    print("      - Standard Train: use train_normalized.txt + oulu_universal.h5")
    print("      - Standard Test: use test_normalized.txt + oulu_universal.h5")
    print("      - Protocol 1 Train: use Protocols/Protocol_1/Train.txt + oulu_universal.h5")
    print("      - Protocol 3 Train_2: use Protocols/Protocol_3/Train_2.txt + oulu_universal.h5")
    print("   4. Protocol files sudah dalam format yang benar, langsung pakai aja!")
    
    print("\n📁 File structure:")
    print(f"   {base_dir}/")
    print(f"   ├── normalized_annotations/         # Hanya standard format yang dinormalisasi")
    print(f"   │   ├── train_normalized.txt")
    print(f"   │   └── test_normalized.txt")
    print(f"   ├── Protocols/Protocol_X/           # Sudah format protocol, pakai langsung")
    print(f"   │   ├── Train.txt (Protocol 1-2)")
    print(f"   │   └── Train_X.txt (Protocol 3-4)")
    print(f"   └── universal_hdf5/")
    print(f"       ├── oulu_universal.h5")
    print(f"       └── oulu_universal_metadata.json")

if __name__ == "__main__":
    main()
