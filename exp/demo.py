import torch
import torch.nn as nn
from torch import Tensor
import time
from PIL import Image
import argparse
import os
from sklearn.decomposition import PCA
import numpy as np

# Optional imports for analysis
try:
    from thop import profile, clever_format
    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False
    print("Warning: thop not available, FLOPs calculation disabled")

try:
    from torchinfo import summary
    TORCHINFO_AVAILABLE = True
except ImportError:
    TORCHINFO_AVAILABLE = False

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.dv3_model import DINOv3, make_transform
from model.sf_model import UpSampler_Model
from model.lift import LiFT


def visualize_features(features: Tensor, save_path: str, output_size: int = 448, pca=None):
    # features: (1, h, w, c)
    feat = features.squeeze(0).reshape(-1, features.shape[-1]).cpu().numpy()
    
    if pca is None:
        pca = PCA(n_components=3)
        feat_pca = pca.fit_transform(feat)
    else:
        feat_pca = pca.transform(feat)
    
    # Normalize to [0, 255]
    feat_pca -= feat_pca.min(axis=0)
    feat_pca /= (feat_pca.max(axis=0) + 1e-8)
    feat_pca = feat_pca * 255
    
    # Reshape to image
    h, w = features.shape[1:3]
    img_pca = feat_pca.reshape(h, w, 3).astype('uint8')
    img = Image.fromarray(img_pca)
    
    # Resize to output size for better visualization
    img = img.resize((output_size, output_size), Image.NEAREST)
    img.save(save_path)
    print(f"Saved visualization to {save_path}")

def main():
    parser = argparse.ArgumentParser(description='SuperFeat Visualization Demo')
    parser.add_argument('--image_path', type=str, required=True, help='Path to input image')
    parser.add_argument('--sf_checkpoint', type=str, default='./logs/models/upsampler_best_model.pth', 
                        help='Path to SuperFeat checkpoint')
    parser.add_argument('--model_name', type=str, default='vits_lvd', 
                        help='DINOv3 model name')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use')
    parser.add_argument('--runs', type=int, default=10, help='Number of runs for timing')
    parser.add_argument('--num_blocks', type=int, default=1, help='Number of blocks in the upsampler')
    args = parser.parse_args()
    
    print(f"Using device: {args.device}")
    
    # Load DINOv3 model
    model = DINOv3(args.model_name, device=args.device)
    model.eval()
    
    # Load Upsampler
    lr_channels = model.model.embed_dim  # For vit-small
    upsampler = UpSampler_Model(
        in_channels=lr_channels,
        scale_factor=2,
        num_blocks=args.num_blocks,
        residual=False,
    ).to(args.device)
    
    # upsampler = LiFT(
    #     in_channels=lr_channels,
    #     patch_size=16
    # ).to(args.device)

    # Initialize lazy parameters
    dummy_img = torch.randn(1, 3, 224, 224, device=args.device)
    dummy = torch.randn(1, 14, 14, lr_channels, device=args.device)
    _ = upsampler(dummy_img, dummy)

    checkpoint = torch.load(args.sf_checkpoint, map_location=args.device)
    upsampler.load_state_dict(checkpoint['upsampler_state_dict'])
    upsampler.eval()
    
    # Load image
    img = Image.open(args.image_path).convert('RGB')
    
    # Transforms
    transform_hr = make_transform(args.model_name, resize_size=448)
    transform_lr = make_transform(args.model_name, resize_size=224)
    
    img_hr = transform_hr(img).unsqueeze(0).to(args.device)
    img_lr = transform_lr(img).unsqueeze(0).to(args.device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(img_hr)
            feat_lr = model(img_lr)
            _ = upsampler(img_lr, feat_lr)
    if args.device == 'cuda':
        torch.cuda.synchronize()
    
    # Time direct HR extraction
    times_hr = []
    for _ in range(args.runs):
        start = time.time()
        with torch.no_grad():
            feat_hr = model(img_hr)
        if args.device == 'cuda':
            torch.cuda.synchronize()
        end = time.time()
        times_hr.append(end - start)
    avg_hr = sum(times_hr) / args.runs * 1000  # ms
    
    # Time LR + upsample
    times_sf = []
    for _ in range(args.runs):
        start = time.time()
        with torch.no_grad():
            feat_lr = model(img_lr)
            feat_sf = upsampler(img_lr, feat_lr)
        if args.device == 'cuda':
            torch.cuda.synchronize()
        end = time.time()
        times_sf.append(end - start)
    avg_sf = sum(times_sf) / args.runs * 1000  # ms
    
    print(f"Average time for direct 448 extraction: {avg_hr:.3f} ms")
    print(f"Average time for 224 + upsample: {avg_sf:.3f} ms")

    
    # Fit PCA on reference (feat_hr)
    ref_feat = feat_hr.squeeze(0).reshape(-1, feat_hr.shape[-1]).cpu().numpy()
    ref_pca = PCA(n_components=3)
    ref_pca.fit(ref_feat)
    
    # Visualize with consistent PCA for 384-dim features
    visualize_features(feat_hr, 'exp/hr_features_pca.png', pca=ref_pca)
    visualize_features(feat_lr, 'exp/lr_features_pca.png', pca=ref_pca)
    visualize_features(feat_sf, 'exp/sf_features_pca.png', pca=ref_pca)


def analyze_model_performance():
    """Analyze model performance for different configurations"""

    print("=" * 80)
    print("MODEL PERFORMANCE ANALYSIS")
    print("=" * 80)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Test configurations
    configs = [
        {"name": "ViT-Large @ 512x1024", "model": "vitl_lvd", "size": 512},
        # {"name": "ViT-Large @ 1024x2048", "model": "vitl_lvd", "size": 1024},
        # {"name": "ViT-Large @ 512x512", "model": "vitl_lvd", "size": 512},
        {"name": "ViT-Large + Upsampler @ 512x1024", "model": "vitl_lvd", "size": 512, "upsampler": True}
        # {"name": "ViT-Small @ 224x224", "model": "vits_lvd", "size": 224},
        # {"name": "ViT-Small @ 448x448", "model": "vits_lvd", "size": 448},
        # {"name": "ViT-Large @ 224x224", "model": "vitl_lvd", "size": 224},
        # {"name": "ViT-Small + Upsampler @ 224x224", "model": "vits_lvd", "size": 224, "upsampler": True}
    ]

    for config in configs:
        print(f"\n{'-'*60}")
        print(f"Configuration: {config['name']}")
        print(f"{'-'*60}")

        # Create model
        model = DINOv3(config['model'], device=device)
        model.eval()

        # Create input tensor based on size
        h, w = config['size'], config['size'] * 2  # Assuming landscape orientation
        batch_size = 1

        # Adjust size to be divisible by patch size (16)
        h = (h // 16) * 16
        w = (w // 16) * 16

        input_tensor = torch.randn(batch_size, 3, h, w, device=device)

        print(f"Input size: {h}x{w} (adjusted to fit patch size)")

        # Calculate parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")

        # Calculate FLOPs
        flops = None
        if THOP_AVAILABLE:
            try:
                with torch.no_grad():
                    if not config.get('upsampler', False):
                        # For 224x224 without upsampler, include interpolation in FLOPs
                        vit_output = model(input_tensor)
                        # Interpolate to 28x28 (same as upsampler output)
                        interpolated = torch.nn.functional.interpolate(vit_output, size=(28, 28), mode='bilinear', align_corners=False)
                        flops, params = profile(model, inputs=(input_tensor,))
                        # Add interpolation FLOPs (approximate)
                        interp_flops = input_tensor.numel() * 4  # Rough estimate for bilinear interpolation
                        flops += interp_flops
                        flops_formatted, params_formatted = clever_format([flops, params], "%.3f")
                        print(f"FLOPs (with interpolation): {flops_formatted}")
                    else:
                        flops, params = profile(model, inputs=(input_tensor,))
                        flops_formatted, params_formatted = clever_format([flops, params], "%.3f")
                        print(f"FLOPs: {flops_formatted}")
            except Exception as e:
                print(f"FLOPs calculation failed: {e}")
                flops = None
        else:
            print("FLOPs: thop not available, skipping calculation")

        # Measure inference time
        if device == 'cuda':
            torch.cuda.synchronize()

        # Warmup
        with torch.no_grad():
            for _ in range(100):
                if config['size'] == 224 and not config.get('upsampler', False):
                    # Include interpolation for 224x224 baseline
                    vit_output = model(input_tensor)
                    _ = torch.nn.functional.interpolate(vit_output, size=(28, 28), mode='bilinear', align_corners=False)
                else:
                    _ = model(input_tensor)

        if device == 'cuda':
            torch.cuda.synchronize()

        # Time measurement
        num_runs = 1000
        times = []

        with torch.no_grad():
            for _ in range(num_runs):
                start_time = time.time()
                if config['size'] == 224 and not config.get('upsampler', False):
                    # Include interpolation for 224x224 baseline
                    vit_output = model(input_tensor)
                    _ = torch.nn.functional.interpolate(vit_output, size=(28, 28), mode='bilinear', align_corners=False)
                else:
                    _ = model(input_tensor)
                if device == 'cuda':
                    torch.cuda.synchronize()
                end_time = time.time()
                times.append(end_time - start_time)

        avg_time = sum(times) / len(times) * 1000  # ms
        if config['size'] == 224 and not config.get('upsampler', False):
            print(f"Average inference time (with interpolation): {avg_time:.3f} ms")
        else:
            print(f"Average inference time: {avg_time:.3f} ms")

        # Add upsampler analysis if needed
        if config.get('upsampler', False):
            print(f"\n  -- UPSAMPLER ANALYSIS --")

            # Create upsampler
            lr_channels = model.model.embed_dim

            upsampler = UpSampler_Model(
                in_channels=lr_channels,
                scale_factor=2,
                num_blocks=1,
                residual=False,
            ).to(device)

            upsampler = LiFT(
                in_channels=lr_channels,
                patch_size=16
            ).to(device)

            upsampler.eval()

            # Upsampler parameters
            upsampler_params = sum(p.numel() for p in upsampler.parameters())
            print(f"Upsampler parameters: {upsampler_params:,} ({upsampler_params/1e6:.2f}M)")

            # Total parameters (ViT + Upsampler)
            total_combined = total_params + upsampler_params
            print(f"Combined total parameters: {total_combined:,} ({total_combined/1e6:.2f}M)")

            # Upsampler FLOPs
            # LR features from ViT
            lr_h, lr_w = h // 16, w // 16  # ViT patch size 16
            lr_features = torch.randn(batch_size, lr_h, lr_w, lr_channels, device=device)

            if THOP_AVAILABLE:
                try:
                    with torch.no_grad():
                        upsampler_flops, _ = profile(upsampler, inputs=(input_tensor, lr_features))
                        upsampler_flops_formatted, _ = clever_format([upsampler_flops, 0], "%.3f")
                        print(f"Upsampler FLOPs: {upsampler_flops_formatted}")

                        # Combined FLOPs
                        if flops is not None:
                            combined_flops = flops + upsampler_flops
                            combined_flops_formatted, _ = clever_format([combined_flops, 0], "%.3f")
                            print(f"Combined FLOPs: {combined_flops_formatted}")
                except Exception as e:
                    print(f"Upsampler FLOPs calculation failed: {e}")
            else:
                print("Upsampler FLOPs: thop not available, skipping calculation")


            # Warmup
            with torch.no_grad():
                for _ in range(100):
                    vit_features = model(input_tensor)
                    _ = upsampler(input_tensor, vit_features)

            if device == 'cuda':
                torch.cuda.synchronize()

            # Combined timing
            with torch.no_grad():
                combined_times = []
                for _ in range(num_runs):
                    start_time = time.time()
                    vit_features = model(input_tensor)
                    _ = upsampler(input_tensor, vit_features)
                    if device == 'cuda':
                        torch.cuda.synchronize()
                    end_time = time.time()
                    combined_times.append(end_time - start_time)

            combined_avg_time = sum(combined_times) / len(combined_times) * 1000

            print(f"Combined inference time: {combined_avg_time:.3f} ms")
            print(f"Speedup factor: {avg_time/combined_avg_time:.2f}x")

    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*80}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--analyze":
        analyze_model_performance()
    else:
        main()
