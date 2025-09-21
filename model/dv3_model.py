import os
import math
from typing import Optional
from PIL import Image
import torch
from torch import nn
from torchvision import transforms

from model.dinov3.models.vision_transformer import vit_small, vit_base, vit_large


CHECKPOINT_NAME = {
    "vitl_sat": "dinov3_vitl16_pretrain_sat493m-eadcf0ff",
    "vitl_lvd": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd",
    "vitb_lvd": "dinov3_vitb16_pretrain_lvd1689m-73cec8be",
    "vits_lvd": "dinov3_vits16_pretrain_lvd1689m-08c60483",
}


BACKBONE_NAME = {
    "vitl_sat": vit_large,
    "vitl_lvd": vit_large,
    "vitb_lvd": vit_base,
    "vits_lvd": vit_small,
}


# Transform configurations for different model types
TRANSFORM_CONFIGS = {
    "lvd": {  # For LVD-1689M weights (web images)
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    },
    "sat": {  # For SAT-493M weights (satellite imagery)
        "mean": (0.430, 0.411, 0.296),
        "std": (0.213, 0.156, 0.143),
    }
}


class PadToMultiple:
    def __init__(self, patch_size, fill=0):
        self.patch_size = patch_size
        self.fill = fill

    def __call__(self, img: Image.Image):
        W, H = img.size
        H_pad = int(math.ceil(H / self.patch_size) * self.patch_size)
        W_pad = int(math.ceil(W / self.patch_size) * self.patch_size)

        if (H_pad, W_pad) == (H, W):
            return img
        
        img_padded = Image.new("RGB", (W_pad, H_pad), (self.fill,)*3)
        img_padded.paste(img, (0, 0))
        return img_padded


def make_transform(model_name: str, resize_size: Optional[int] = None, use_colorjitter: bool = False):
    """Create appropriate transform based on model type"""
    
    transform_type = "sat" if "sat" in model_name else "lvd"
    config = TRANSFORM_CONFIGS[transform_type]
    
    transform_list = []
    if resize_size != None:
        # transform_list.append(transforms.Resize((resize_size, resize_size*2), antialias=True))
        transform_list.append(transforms.Resize((resize_size, resize_size), antialias=True))
    else:
        transform_list.append(PadToMultiple(16))

    if use_colorjitter:
        transform_list.append(transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1))
    
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=config["mean"], std=config["std"]),
    ])
    
    return transforms.Compose(transform_list)


class DINOv3(nn.Module):
    def __init__(self, model_name: str, device: str = "cuda"):
        super().__init__()
        self.device = device
        self.model_name = model_name
        self.model = BACKBONE_NAME[model_name]()
        
        # Try to load from cache or current directory
        checkpoint_paths = [
            f"/home/ubuntu/.cache/torch/hub/checkpoints/{CHECKPOINT_NAME[model_name]}.pth",
            f"./{CHECKPOINT_NAME[model_name]}.pth",
            f"./checkpoints/{CHECKPOINT_NAME[model_name]}.pth"
        ]
        
        loaded = False
        for path in checkpoint_paths:
            if os.path.exists(path):
                print(f"Loading checkpoint from: {path}")
                state_dict = torch.load(path, map_location=device)
                self.model.load_state_dict(state_dict)
                loaded = True
                break
        
        if not loaded:
            print(f"Warning: No checkpoint found for {model_name}. Using random initialization.")
        
        self.model.to(device)
        self.model.eval()
    
    def forward(self, x, return_all_features: bool = False):
        """
        Forward pass for preprocessed tensor input
        Args:
            x: torch.Tensor (batch of preprocessed images)
            return_all_features: If True, return all intermediate features
        """
        # Ensure input is tensor and has correct shape
        if not isinstance(x, torch.Tensor):
            raise ValueError("Input must be torch.Tensor.")
        
        if x.dim() == 3:  # Single image
            x = x.unsqueeze(0)
        
        x = x.to(self.device)        
        b, _, h, w = x.shape

        with torch.no_grad():
            features = self.model.forward_features(x)
            
            b, _, c = features['x_norm_patchtokens'].shape
            features['x_norm_patchtokens'] = features['x_norm_patchtokens'].view(b, h//16, w//16, c)

        if return_all_features:
            return features
        else:
            # Return only patch tokens (most commonly used)
            return features.get('x_norm_patchtokens', features)


if __name__ == "__main__":
    # Example usage
    print("DINOv3 Model Test")
    print("-" * 50)

    # Create dummy image for testing
    import numpy as np
    dummy_img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    
    # Test model loading (will use random init if no checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")

    # Test ViT-small model
    transform_small = make_transform("vits_lvd", resize_size=None, use_colorjitter=True)
    model_small = DINOv3(model_name="vits_lvd", device=device)
    # Preprocess image externally
    processed_img_small = transform_small(dummy_img)
    features_small = model_small(processed_img_small, return_all_features=True)
    print(f"\nViT-Small features:")
    if isinstance(features_small, dict):
        print(f"  Available keys: {list(features_small.keys())}")
        if 'x_norm_patchtokens' in features_small:
            print(f"  Patch tokens shape: {features_small['x_norm_patchtokens'].shape}")
    
    # Test ViT-large model
    transform_large = make_transform("vitl_lvd", resize_size=448, use_colorjitter=True)
    model_large = DINOv3(model_name="vitl_lvd", device=device)
    # Preprocess image externally
    processed_img_large = transform_large(dummy_img)
    features_large = model_large(processed_img_large, return_all_features=True)
    print(f"\nViT-Large features:")
    if isinstance(features_large, dict):
        print(f"  Available keys: {list(features_large.keys())}")
        if 'x_norm_patchtokens' in features_large:
            print(f"  Patch tokens shape: {features_large['x_norm_patchtokens'].shape}")
    print(f"DINOv3 parameters: {sum(p.numel() for p in model_small.parameters()) / 1e6:.2f}M")
