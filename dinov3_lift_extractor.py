"""
DINOv3 + LiFT Feature Extractor for evaluation tasks.

Code by: Bingxi Liu
"""
import torch
import torch.nn as nn
from typing import Optional

from model.dv3_model import DINOv3, make_transform
from model.lift import LiFT
from model.sf_model import UpSampler_Model


class DINOv3LiFTExtractor(nn.Module):
    """
    Feature extractor combining DINOv3 backbone with LiFT upsampling
    """
    def __init__(
        self,
        model_type: str = "vits_lvd",
        upsampler_path: Optional[str] = None,
        channel: int = 384,
        patch_size: int = 16,
        stride: int = 16,
        device: str = "cuda"
    ):
        super().__init__()
        self.model_type = model_type
        self.channel = channel
        self.patch_size = patch_size
        self.stride = stride
        self.device = device
        
        # Initialize DINOv3 backbone
        self.backbone = DINOv3(model_name=model_type, device=device)
        
        # Initialize LiFT upsampler if path provided
        if upsampler_path is not None:
            
            self.lift = LiFT(
                in_channels=channel,
                patch_size=patch_size
            )
            self.lift = UpSampler_Model(
                in_channels=channel,
                scale_factor=2,
                residual=False,
            )
            checkpoint = torch.load(upsampler_path, map_location=torch.device('cpu'))
            self.lift.load_state_dict(checkpoint['upsampler_state_dict'])
            self.lift.to(device)
        else:
            self.lift = None
        
        # Create transform for preprocessing
        self.transform = make_transform(model_type)
    
    def extract_descriptors(self, x: torch.Tensor, return_all: bool = False):
        """
        Extract descriptors from input tensor
        
        Args:
            x: Input tensor [B, C, H, W]
            return_all: Whether to return all intermediate features
            
        Returns:
            Descriptors tensor
        """
        x = x.to(self.device)
        
        with torch.no_grad():
            # Extract features using DINOv3
            features = self.backbone(x, return_all_features=True)
            
            # Get patch tokens
            if isinstance(features, dict):
                patch_tokens = features.get('x_norm_patchtokens', features)
            else:
                patch_tokens = features
            
            # Apply LiFT upsampling if available
            if self.lift is not None:
                # LiFT expects [B, H, W, C] format
                if patch_tokens.dim() == 4:  # [B, H, W, C]
                    upsampled_features = self.lift(x, patch_tokens)
                else:
                    # Reshape if needed
                    B, H, W, C = patch_tokens.shape
                    upsampled_features = self.lift(x, patch_tokens)
                
                descriptors = upsampled_features
            else:
                descriptors = patch_tokens
            
            # Ensure output is in correct format [B, H*W, C] for compatibility
            if descriptors.dim() == 4:  # [B, H, W, C]
                B, H, W, C = descriptors.shape
                descriptors = descriptors.view(B, H*W, C)
            
            if return_all:
                return descriptors, features
            else:
                return descriptors
    
    def forward(self, x: torch.Tensor):
        """Forward pass for compatibility"""
        return self.extract_descriptors(x)
    
    def eval(self):
        """Set model to evaluation mode"""
        self.backbone.eval()
        if self.lift is not None:
            self.lift.eval()
        return super().eval()
    
    def to(self, device):
        """Move model to device"""
        self.device = device
        self.backbone.to(device)
        if self.lift is not None:
            self.lift.to(device)
        return super().to(device)


if __name__ == "__main__":
    # Test the extractor
    import numpy as np
    from PIL import Image
    
    print("Testing DINOv3LiFTExtractor")
    print("-" * 50)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create dummy image
    dummy_img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    
    # Test without LiFT
    extractor = DINOv3LiFTExtractor(
        model_type="vits_lvd",
        lift_path=None,
        device=device
    )
    
    # Preprocess image
    transform = make_transform("vits_lvd", resize_size=224)
    processed_img = transform(dummy_img).unsqueeze(0)
    
    # Extract features
    descriptors = extractor.extract_descriptors(processed_img)
    print(f"Descriptors shape (without LiFT): {descriptors.shape}")
    
    print("DINOv3LiFTExtractor test completed successfully!")
