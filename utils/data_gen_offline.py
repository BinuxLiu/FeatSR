import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from tqdm import tqdm

import os
from typing import Dict, List, Tuple, Optional, Set
from pathlib import Path
from glob import glob
import json
import hashlib

from model.dv3_model import DINOv3, make_transform


class FeatureFileDataset(Dataset):
    """Dataset that lazily loads precomputed features from disk.

    Expects an index.json with entries containing file paths for lr/hr features.
    """

    def __init__(self, index_path: str):
        super().__init__()
        self.index_path = Path(index_path)
        if not self.index_path.exists():
            raise FileNotFoundError(f"Index file not found: {index_path}")

        with open(self.index_path, 'r') as f:
            data = json.load(f)

        self.meta = data.get('meta', {})
        self.entries = data['entries']
        self.lr_transform = make_transform(
            self.meta['vit_small_model'], 
            resize_size=self.meta['lr_size']
            )

        # Resolve feature base directory for relative paths
        self.base_dir = self.index_path.parent

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        e = self.entries[idx]
        lr_path = self.base_dir / e['lr_path']
        hr_path = self.base_dir / e['hr_path']

        lr_features = torch.load(lr_path, map_location='cpu')
        hr_features = torch.load(hr_path, map_location='cpu')
        
        # Load image for guidance
        img = Image.open(e['image_path']).convert('RGB')
        lr_image = self.lr_transform(img)

        return {
            'lr_features': lr_features,
            'hr_features': hr_features,
            'lr_image': lr_image,
            'image_path': e['image_path'],
        }

    def get_feature_shapes(self) -> Dict[str, Tuple]:
        # Prefer shapes in meta if present, else read first item
        lr_shape = self.meta.get('lr_feature_shape')
        hr_shape = self.meta.get('hr_feature_shape')
        if lr_shape is not None and hr_shape is not None:
            return {'lr_features': tuple(lr_shape), 'hr_features': tuple(hr_shape)}
        sample = self[0]
        return {
            'lr_features': tuple(sample['lr_features'].shape),
            'hr_features': tuple(sample['hr_features'].shape),
        }


def _safe_rel_path(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except Exception:
        return str(path.name)


def _hash_string(s: str) -> str:
    return hashlib.sha1(s.encode('utf-8')).hexdigest()


class BaseDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('RGB')
        img_tensor = self.transform(img)
        return img_tensor, str(img_path)


def compute_and_save_resolution_features(
    image_paths: List[Path],
    output_dir_path: Path,
    subdir: str,
    model,
    transform,
    device: str,
    precompute_batch_size: int,
    num_workers: int,
    used_names_by_dir: Dict[str, Set[str]],
    image_dir_path: Path
) -> Tuple[List[str], Optional[Tuple[int, ...]]]:
    output_subdir = output_dir_path / subdir
    output_subdir.mkdir(parents=True, exist_ok=True)

    output_paths = []
    for img_path in image_paths:
        rel = _safe_rel_path(img_path, image_dir_path)
        rel_path = Path(rel)
        rel_dir = str(rel_path.parent) if str(rel_path.parent) != '.' else ''
        base_stem = img_path.stem
        dir_used = used_names_by_dir.setdefault(rel_dir, set())
        candidate_name = base_stem
        if candidate_name in dir_used:
            short_hash = _hash_string(rel)[:8]
            candidate_name = f"{base_stem}_{short_hash}"
        dir_used.add(candidate_name)

        res_dir = output_subdir / rel_dir
        res_dir.mkdir(parents=True, exist_ok=True)
        out_path = res_dir / f"{candidate_name}_{subdir}.pt"
        output_paths.append(out_path)

    feature_shape = None
    existing_count = 0

    for out_path in output_paths:
        if out_path.exists():
            existing_count += 1
            if feature_shape is None:
                feature = torch.load(out_path, map_location='cpu')
                feature_shape = tuple(feature.shape)

    to_compute_indices = [i for i, out in enumerate(output_paths) if not out.exists()]

    if to_compute_indices:
        to_compute_paths = [image_paths[i] for i in to_compute_indices]
        dataset = BaseDataset(to_compute_paths, transform)
        dataloader = DataLoader(
            dataset,
            batch_size=precompute_batch_size,
            num_workers=num_workers,
            pin_memory=(device == 'cuda'),
        )
        pbar = tqdm(dataloader, desc=f'Computing {subdir.upper()} features')
        flat_idx = 0
        for batch in pbar:
            img_tensors, paths = batch
            img_tensors = img_tensors.to(device, non_blocking=True)
            with torch.no_grad():
                features_batch = model(img_tensors)
            for i in range(len(paths)):
                global_idx = to_compute_indices[flat_idx]
                feature = features_batch[i].cpu()
                out_path = output_paths[global_idx]
                torch.save(feature, out_path)
                if feature_shape is None:
                    feature_shape = tuple(feature.shape)
                flat_idx += 1

    rel_paths = [str(p.relative_to(output_dir_path)) for p in output_paths]

    return rel_paths, feature_shape


def precompute_and_save_features(
    image_dir: str,
    output_dir: str,
    lr_size: int = 224,
    hr_size: int = 448,
    vit_small_model: str = "vits_lvd",
    vit_large_model: str = "vits_lvd",
    device: str = "cuda",
    image_extensions: Optional[List[str]] = None,
    max_images: Optional[int] = None,
    precompute_batch_size: int = 64,
    num_workers: int = 16
) -> str:
    """Extract features for all images and save to disk with an index.

    Returns the path to the generated index.json.
    """
    image_dir_path = Path(image_dir)
    output_dir_path = Path(output_dir)

    if image_extensions is None:
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_paths: List[Path] = []
    for ext in image_extensions:
        image_paths.extend(sorted(glob(os.path.join(str(image_dir_path), "**", ext), recursive=True)))
        image_paths.extend(sorted(glob(os.path.join(str(image_dir_path), "**", ext.upper()), recursive=True)))
    image_paths = [Path(p) for p in image_paths]
    image_paths.sort()
    if max_images and len(image_paths) > max_images:
        image_paths = image_paths[:max_images]
    if len(image_paths) == 0:
        raise ValueError(f"No images found in {image_dir}")

    lr_transform = make_transform(vit_small_model, resize_size=lr_size)
    model_lr = DINOv3(vit_small_model, device=device)

    used_names_by_dir: Dict[str, Set[str]] = {}

    lr_paths, lr_feature_shape = compute_and_save_resolution_features(
        image_paths=image_paths,
        output_dir_path=output_dir_path,
        subdir='lr',
        model=model_lr,
        transform=lr_transform,
        device=device,
        precompute_batch_size=precompute_batch_size,
        num_workers=num_workers,
        used_names_by_dir=used_names_by_dir,
        image_dir_path=image_dir_path
    )

    hr_transform = make_transform(vit_large_model, resize_size=hr_size)
    if vit_large_model != vit_small_model:
        del model_lr
        model_hr = DINOv3(vit_large_model, device=device)
    else:
        model_hr = model_lr
    if torch.cuda.device_count() > 1:
        model_hr = nn.DataParallel(model_hr)

    hr_paths, hr_feature_shape = compute_and_save_resolution_features(
        image_paths=image_paths,
        output_dir_path=output_dir_path,
        subdir='hr',
        model=model_hr,
        transform=hr_transform,
        device=device,
        precompute_batch_size=precompute_batch_size,
        num_workers=num_workers,
        used_names_by_dir=used_names_by_dir,
        image_dir_path=image_dir_path
    )
    
    entries = []
    for i in range(len(image_paths)):
        entries.append({
            'image_path': str(image_paths[i]),
            'lr_path': lr_paths[i],
            'hr_path': hr_paths[i],
        })

    index = {
        'meta': {
            'image_dir': str(image_dir_path),
            'lr_size': lr_size,
            'hr_size': hr_size,
            'vit_small_model': vit_small_model,
            'vit_large_model': vit_large_model,
            'device': device,
            'num_items': len(entries),
            'lr_feature_shape': lr_feature_shape,
            'hr_feature_shape': hr_feature_shape,
        },
        'entries': entries,
    }

    index_path = output_dir_path / 'index.json'
    with open(index_path, 'w') as f:
        json.dump(index, f)

    print(f"Saved feature index to {index_path}")
    return str(index_path)


def create_dataloaders(
    image_dir: str,
    batch_size: int = 8,
    lr_size: int = 224,
    hr_size: int = 448,
    num_workers: int = 8,
    train_split: float = 0.8,
    device: str = "cuda",
    use_fp16: bool = True,
    max_images: Optional[int] = None,
    precomputed_index: Optional[str] = None,
    vit_small_model: str = "vits_lvd",
    vit_large_model: str = "vits_lvd",
    precomputed_train_index: Optional[str] = None,
    precomputed_val_index: Optional[str] = None,
    use_predefined_split: bool = False
) -> Tuple[DataLoader, DataLoader, Dict]:
    """Create train and validation dataloaders
    
    Args:
        image_dir: Directory containing images
        batch_size: Batch size for training
        lr_size: Size for low-resolution images
        hr_size: Size for high-resolution images
        num_workers: Number of workers for data loading
        train_split: Fraction of data to use for training
        device: Device for feature extraction
        use_fp16: Whether to use FP16 for faster inference
        max_images: Maximum number of images to use
        
    Returns:
        train_loader, val_loader, info_dict
    """

    if precomputed_train_index and precomputed_val_index:
        train_dataset = FeatureFileDataset(precomputed_train_index)
        val_dataset = FeatureFileDataset(precomputed_val_index)
        effective_num_workers = num_workers
        feature_info = train_dataset.get_feature_shapes()
        train_size = len(train_dataset)
        val_size = len(val_dataset)
    elif precomputed_index is not None:
        full_dataset = FeatureFileDataset(precomputed_index)
        effective_num_workers = num_workers
        total_size = len(full_dataset)
        train_size_calc = int(total_size * train_split)
        val_size_calc = total_size - train_size_calc
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size_calc, val_size_calc]
        )
        feature_info = full_dataset.get_feature_shapes()
        train_size = len(train_dataset)
        val_size = len(val_dataset)

    # Optimize num_workers based on available resources
    if effective_num_workers > 0:
        # Limit workers to prevent resource exhaustion
        import multiprocessing
        cpu_count = multiprocessing.cpu_count()
        effective_num_workers = min(effective_num_workers, cpu_count // 2, 8)

    print(f"Using {effective_num_workers} data loading workers")

    # Create dataloaders with improved resource management
    # Note: persistent_workers=False to avoid semaphore leaks
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=effective_num_workers,
        pin_memory=True if device == "cuda" else False,
        persistent_workers=True,  # Disable to prevent semaphore leaks
        prefetch_factor=2 if effective_num_workers > 0 else None,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=effective_num_workers,
        pin_memory=True if device == "cuda" else False,
        persistent_workers=True,  # Disable to prevent semaphore leaks
        prefetch_factor=2 if effective_num_workers > 0 else None,
    )
    
    info = {
        'train_size': train_size,
        'val_size': val_size,
        'feature_shapes': feature_info,
        'lr_size': lr_size,
        'hr_size': hr_size
    }
    
    print(f"\nDataset Info:")
    print("┌─────────────────┬──────────────────────────────┐")
    print("│ Metric          │ Value                        │")
    print("├─────────────────┼──────────────────────────────┤")
    print(f"│ Train samples   │ {train_size:28} │")
    print(f"│ Val samples     │ {val_size:28} │")
    print(f"│ LR features     │ {str(feature_info['lr_features']):28} │")
    print(f"│ HR features     │ {str(feature_info['hr_features']):28} │")
    print("└─────────────────┴──────────────────────────────┘")
    
    return train_loader, val_loader, info


def precompute_for_predefined_splits(
    image_dir: str,
    output_dir: str,
    train_subdir: str = 'train',
    val_subdir: str = 'val',
    **kwargs
) -> Dict[str, str]:
    train_dir = Path(image_dir) / train_subdir
    val_dir = Path(image_dir) / val_subdir
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise ValueError("Train or val directory not found")
    output_train = Path(output_dir) / train_subdir
    output_val = Path(output_dir) / val_subdir
    train_index = precompute_and_save_features(str(train_dir), str(output_train), **kwargs)
    val_index = precompute_and_save_features(str(val_dir), str(output_val), **kwargs)
    return {'train': train_index, 'val': val_index}


if __name__ == "__main__":
    print("SuperFeat Dataset Test")
    print("-" * 50)
    
    import tempfile
    import shutil
    
    temp_dir = tempfile.mkdtemp()
    print(f"Creating test images in {temp_dir}")
    
    try:
        for i in range(5):
            img = Image.fromarray(np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8))
            img.save(os.path.join(temp_dir, f"test_{i:03d}.jpg"))
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        train_loader, val_loader, info = create_dataloaders(
            image_dir=temp_dir,
            batch_size=2,
            lr_size=224,
            hr_size=448,
            num_workers=16,
            train_split=0.8,
            device=device,
            use_fp16=False
        )
        
        for batch in train_loader:
            print(f"\nBatch LR features shape: {batch['lr_features'].shape}")
            print(f"Batch HR features shape: {batch['hr_features'].shape}")
            break
            
    finally:
        # Cleanup
        shutil.rmtree(temp_dir)
        print(f"\nCleaned up temporary directory")