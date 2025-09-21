import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

import os
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from glob import glob

from model.dv3_model import DINOv3, make_transform


class SuperFeatDataset(Dataset):
    """Dataset that only loads images, feature extraction happens in trainer
    
    This dataset loads images and applies transforms, but defers feature extraction
    to the trainer where it can be batched for better GPU utilization.
    """
    
    def __init__(
        self,
        image_dir: str,
        lr_size: int = 224,
        hr_size: int = 448,
        vit_small_model: str = "vits_lvd",
        vit_large_model: str = "vits_lvd",
        image_extensions: List[str] = None,
        max_images: Optional[int] = None
    ):
        """
        Args:
            image_dir: Directory containing images
            lr_size: Size for low-resolution images
            hr_size: Size for high-resolution images
            vit_small_model: Name of ViT-small model for LR features (for transform)
            vit_large_model: Name of ViT-large model for HR features (for transform)
            image_extensions: List of valid image extensions
            max_images: Maximum number of images to use (for debugging)
        """
        self.image_dir = Path(image_dir)
        self.lr_size = lr_size
        self.hr_size = hr_size
        self.vit_small_model = vit_small_model
        self.vit_large_model = vit_large_model

        if image_extensions is None:
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']

        # Collect all image paths recursively (case-insensitive by duplicating upper-case variants)
        self.image_paths = []
        for ext in image_extensions:
            self.image_paths.extend(sorted(glob(os.path.join(str(self.image_dir), "**", ext), recursive=True)))
            self.image_paths.extend(sorted(glob(os.path.join(str(self.image_dir), "**", ext.upper()), recursive=True)))
        # Convert to Path objects
        self.image_paths = [Path(p) for p in self.image_paths]

        # Sort for consistency
        self.image_paths.sort()

        if max_images and len(self.image_paths) > max_images:
            self.image_paths = self.image_paths[:max_images]

        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {image_dir}")

        print(f"Found {len(self.image_paths)} images")

        # Create transforms for different resolutions
        self.lr_transform = make_transform(vit_small_model, resize_size=lr_size, use_colorjitter=True)
        self.hr_transform = make_transform(vit_large_model, resize_size=hr_size, use_colorjitter=True)

    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path = self.image_paths[idx]
        
        # Load image once and transform for both resolutions
        img = Image.open(img_path).convert('RGB')
        img_lr = self.lr_transform(img)
        img_hr = self.hr_transform(img)
        
        return {
            'img_lr': img_lr,      # For feature extraction
            'img_hr': img_hr,      # For feature extraction
            'lr_image': img_lr,    # For guidance (same as img_lr)
            'image_path': str(img_path)
        }


class BatchFeatureExtractor:
    """Efficient batch feature extraction for training"""
    
    def __init__(
        self,
        vit_small_model: str = "vits_lvd",
        vit_large_model: str = "vits_lvd", 
        device: str = "cuda",
        use_fp16: bool = True
    ):
        self.device = device
        self.use_fp16 = use_fp16 and device == "cuda"
        
        # Initialize DINOv3 models
        print("Loading ViT-small model for LR features...")
        self.model_lr = DINOv3(vit_small_model, device=device)
        if vit_small_model != vit_large_model:
            print("Loading ViT-large model for HR features...")
            self.model_hr = DINOv3(vit_large_model, device=device)
        else:
            self.model_hr = self.model_lr
        
        # Enable FP16 if requested
        if self.use_fp16:
            self.model_lr.model.half()
            if hasattr(self, 'model_hr') and self.model_hr != self.model_lr:
                self.model_hr.model.half()
            print("Enabled FP16 for faster batch inference")
    
    def extract_batch_features(self, img_lr_batch: torch.Tensor, img_hr_batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract features from a batch of preprocessed images"""
        
        # Ensure inputs are on the right device
        img_lr_batch = img_lr_batch.to(self.device, non_blocking=True)
        img_hr_batch = img_hr_batch.to(self.device, non_blocking=True)
        
        # Extract features with mixed precision if enabled
        with torch.no_grad():
            if self.use_fp16:
                # Use autocast with enabled=True to handle CUDNN compatibility
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=True):
                    try:
                        lr_features = self.model_lr(img_lr_batch)  # [B, H, W, C]
                        hr_features = self.model_hr(img_hr_batch)  # [B, H, W, C]
                    except RuntimeError as e:
                        # Fallback to FP32 if FP16 fails
                        if "CUDNN_STATUS_NOT_SUPPORTED" in str(e) or "cudnn" in str(e).lower():
                            print("Warning: FP16 not supported, falling back to FP32")
                            lr_features = self.model_lr(img_lr_batch)
                            hr_features = self.model_hr(img_hr_batch)
                        else:
                            raise e
            else:
                lr_features = self.model_lr(img_lr_batch)
                hr_features = self.model_hr(img_hr_batch)
            
            # Ensure float32 for training compatibility
            lr_features = lr_features.float()
            hr_features = hr_features.float()
        
        return lr_features, hr_features


def create_dataloaders(
    image_dir: str,
    batch_size: int = 8,
    lr_size: int = 224,
    hr_size: int = 448,
    num_workers: int = 8,
    train_split: float = 0.95,
    max_images: Optional[int] = None,
    vit_small_model: str = "vits_lvd",
    vit_large_model: str = "vits_lvd",
    use_predefined_split: bool = False
) -> Tuple[DataLoader, DataLoader, Dict]:
    """Create dataloaders that defer feature extraction to training time
    
    Returns:
        train_loader, val_loader, info_dict
    """
    
    if use_predefined_split:
        train_dir = Path(image_dir) / 'train'
        val_dir = Path(image_dir) / 'val'
        if not train_dir.is_dir() or not val_dir.is_dir():
            raise ValueError("Train or val directory not found")
        
        train_dataset = SuperFeatDataset(
            image_dir=str(train_dir),
            lr_size=lr_size,
            hr_size=hr_size,
            vit_small_model=vit_small_model,
            vit_large_model=vit_large_model,
            max_images=max_images
        )
        val_dataset = SuperFeatDataset(
            image_dir=str(val_dir),
            lr_size=lr_size,
            hr_size=hr_size,
            vit_small_model=vit_small_model,
            vit_large_model=vit_large_model,
            max_images=max_images
        )
        train_size = len(train_dataset)
        val_size = len(val_dataset)
    else:
        full_dataset = SuperFeatDataset(
            image_dir=image_dir,
            lr_size=lr_size,
            hr_size=hr_size,
            vit_small_model=vit_small_model,
            vit_large_model=vit_large_model,
            max_images=max_images
        )
        total_size = len(full_dataset)
        train_size_calc = int(total_size * train_split)
        val_size_calc = total_size - train_size_calc
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size_calc, val_size_calc]
        )
        train_size = len(train_dataset)
        val_size = len(val_dataset)

    # Optimize num_workers based on available resources
    effective_num_workers = num_workers
    if effective_num_workers > 0:
        import multiprocessing
        cpu_count = multiprocessing.cpu_count()
        effective_num_workers = min(effective_num_workers, cpu_count // 2, 8)

    print(f"Using {effective_num_workers} data loading workers")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=effective_num_workers,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=2 if effective_num_workers > 0 else None,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=effective_num_workers,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=2 if effective_num_workers > 0 else None,
    )
    
    # Get feature shapes by extracting features from one sample
    from model.dv3_model import DINOv3
    temp_model_lr = DINOv3(vit_small_model, device="cpu")
    temp_model_hr = DINOv3(vit_large_model, device="cpu") if vit_large_model != vit_small_model else temp_model_lr
    
    sample = train_dataset[0] if hasattr(train_dataset, '__getitem__') else train_dataset.dataset[0]
    with torch.no_grad():
        lr_features = temp_model_lr(sample['img_lr'].unsqueeze(0))
        hr_features = temp_model_hr(sample['img_hr'].unsqueeze(0))
        feature_info = {
            'lr_features': tuple(lr_features.squeeze(0).shape),
            'hr_features': tuple(hr_features.squeeze(0).shape),
        }
    
    # Cleanup temporary models
    del temp_model_lr, temp_model_hr
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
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


if __name__ == "__main__":
    print("SuperFeat Data Generation Test")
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
        
        # Test dataloader
        train_loader, val_loader, info = create_dataloaders(
            image_dir=temp_dir,
            batch_size=2,
            lr_size=224,
            hr_size=448,
            num_workers=0,  # Use 0 for testing
            train_split=0.8,
            max_images=5
        )
        
        # Test batch feature extraction
        extractor = BatchFeatureExtractor(device=device, use_fp16=False)
        
        for batch in train_loader:
            print(f"Batch img_lr shape: {batch['img_lr'].shape}")
            print(f"Batch img_hr shape: {batch['img_hr'].shape}")
            
            # Extract features
            lr_features, hr_features = extractor.extract_batch_features(
                batch['img_lr'], batch['img_hr']
            )
            
            print(f"Batch LR features shape: {lr_features.shape}")
            print(f"Batch HR features shape: {hr_features.shape}")
            break
            
    finally:
        # Cleanup
        shutil.rmtree(temp_dir)
        print(f"\nCleaned up temporary directory")
