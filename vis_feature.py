"""
Visualize DINOv3+UpSampler features through feature self-similarity

Code adapted by: Saksham Suri and Matthew Walmer
Updated for DINOv3 by: Bingxi Liu

Sample Usage:
# Directory mode (multiple images)
python vis_feature.py --dataroot /YOUR/PATH/TO/imagenet/val --model_type vits_lvd --upsampler_path pretrained/upsampler_best_model.pth --output_dir vis/dinov3_upsampler/ --imsize 224
python vis_feature.py --dataroot /YOUR/PATH/TO/imagenet/val --model_type vits_lvd --output_dir vis/dinov3_baseline/ --imsize 224
python vis_feature.py --dataroot /YOUR/PATH/TO/imagenet/val --model_type vitb_lvd --upsampler_path pretrained/upsampler_best_model.pth --output_dir vis/dinov3_upsampler/ --imsize 224

# Single image mode
python vis_feature.py --image_path /path/to/single/image.jpg --model_type vits_lvd --upsampler_path pretrained/upsampler_best_model.pth --output_dir vis/single_image/ --imsize 224
"""
import os
import argparse
import random

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from PIL import Image

from dinov3_lift_extractor import DINOv3LiFTExtractor


def compute_cosine_similarity(feat_center, feat):
    cos_sim = torch.zeros(feat.shape[-2], feat.shape[-1])
    for i in range(feat.shape[-2]):
        for j in range(feat.shape[-1]):
            cos_sim[i, j] = F.cosine_similarity(feat_center, feat[:, :, i, j])
    return cos_sim


def make_vis(feat):
    feat_center = feat[:, :, feat.shape[-1]//2, feat.shape[-1]//2]
    cos_sim_feat = compute_cosine_similarity(feat_center, feat)
    cos_sim_feat = cos_sim_feat.cpu().numpy()
    cos_sim_feat = (cos_sim_feat - np.min(cos_sim_feat)) / (np.max(cos_sim_feat) - np.min(cos_sim_feat))
    return cos_sim_feat


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    # prep extractor
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    extractor = DINOv3LiFTExtractor(args.model_type, args.upsampler_path, args.channel, args.patch, args.stride, device=device)
    extractor.eval()
    extractor_no_lift = DINOv3LiFTExtractor(args.model_type, None, args.channel, args.patch, args.stride, device=device)
    extractor_no_lift.eval()
    extractor_base = DINOv3LiFTExtractor("vitl_lvd", None, args.channel, args.patch, args.stride, device=device)
    extractor_base.eval()
    
    # prep data loader
    from model.dv3_model import make_transform
    lr_transform = make_transform(args.model_type, resize_size=args.imsize)
    hr_transform = make_transform(args.model_type, resize_size=2*args.imsize)

    # Load images based on mode
    if args.image_path is not None:
        # Single image mode (explicitly specified)
        image_path = args.image_path
        print(f"Loading single image: {image_path}")
        mode = "single"
    elif os.path.isfile(args.dataroot):
        # Single image mode (dataroot points to a file)
        image_path = args.dataroot
        print(f"Loading single image: {image_path}")
        mode = "single"
    else:
        # Directory mode
        mode = "directory"

    if mode == "single":
        # Single image mode
        pil_image = Image.open(image_path).convert('RGB')
        # Resize to target size
        pil_image = transforms.Resize((args.imsize, args.imsize))(pil_image)
        # Convert to tensor for batch processing
        image_tensor = transforms.ToTensor()(pil_image).unsqueeze(0)  # Add batch dimension
        images_data = [(image_tensor, 0)]  # Single image with dummy label
        num_images = 1
    else:
        # Directory mode
        train_dataset = torchvision.datasets.ImageFolder(args.dataroot, transform=transforms.Compose([
            transforms.Resize((args.imsize, args.imsize)),
            transforms.ToTensor(),
        ]))
        dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=1)
        images_data = dataloader
        num_images = len(train_dataset) if hasattr(train_dataset, '__len__') else args.limit

    # Process images
    for batch_index, (image_batch, _) in enumerate(images_data):
        if batch_index == args.limit: break
        # Get first image from batch and convert to PIL for display
        image_tensor = image_batch[0]  # [C, H, W] - values in [0,1]
        pil_image = transforms.ToPILImage()(image_tensor)
        # Apply DINOv3 transform for feature extraction
        img_tensor = lr_transform(pil_image).unsqueeze(0).to(device)

        with torch.no_grad():
            # Extract features using DINOv3LiFTExtractor
            features_with_lift = extractor.extract_descriptors(img_tensor)  # [B, H*W, C]
            features_no_lift = extractor_no_lift.extract_descriptors(img_tensor)  # [B, H*W, C]
            features_base = extractor_base.extract_descriptors(img_tensor)  # [B, H*W, C]
        # Convert features to spatial format for visualization
        B, _, C = features_no_lift.shape
        H = W = args.imsize // args.patch
        
        # DINOv3 without LiFT
        feat_no_lift = features_no_lift.view(B, H, W, C).permute(0, 3, 1, 2)  # [B, C, H, W]
        cos_sim_feat_no_lift = make_vis(feat_no_lift)

        # Insert code for 448 input
        pil_image_448 = pil_image.resize((448, 448))
        img_tensor_448 = hr_transform(pil_image_448).unsqueeze(0).to(device)
        features_28 = extractor_no_lift.extract_descriptors(img_tensor_448)
        H28 = W28 = 448 // args.patch
        feat_28 = features_28.view(B, H28, W28, C).permute(0, 3, 1, 2)
        cos_sim_28 = make_vis(feat_28)


        feat_base = features_base.view(B, H, W, 1024).permute(0, 3, 1, 2)  # [B, C, H, W]
        cos_sim_base = make_vis(feat_base)
        
        # DINOv3 with LiFT
        feat_with_lift = features_with_lift.view(B, -1, C)
        # For LiFT, the spatial dimensions are doubled
        H_lift = W_lift = int(np.sqrt(feat_with_lift.shape[1]))
        feat_with_lift = feat_with_lift.view(B, H_lift, W_lift, C).permute(0, 3, 1, 2)  # [B, C, H, W]
        cos_sim_feat_with_lift = make_vis(feat_with_lift)

        ##### PLOT 1 - LiFT and Alternatives

        # visualize cos_sim_feat as heatmap and original image side by side
        fig, ax = plt.subplots(1, 5)
        fig.set_size_inches(25, 10)

        ax[0].imshow(pil_image)
        if not args.hide_marker: ax[0].scatter(pil_image.size[0]//2, pil_image.size[1]//2, s=100, c='r', marker='s')

        ax[1].imshow(cos_sim_feat_no_lift)
        if not args.hide_marker: ax[1].scatter(cos_sim_feat_no_lift.shape[-1]//2, cos_sim_feat_no_lift.shape[-1]//2, s=100, c='r', marker='s')

        ax[2].imshow(cos_sim_28)
        if not args.hide_marker: ax[2].scatter(cos_sim_28.shape[-1]//2, cos_sim_28.shape[-1]//2, s=100, c='r', marker='s')

        ax[3].imshow(cos_sim_base)
        if not args.hide_marker: ax[3].scatter(cos_sim_base.shape[-1]//2, cos_sim_base.shape[-1]//2, s=100, c='r', marker='s')

        ax[4].imshow(cos_sim_feat_with_lift)
        if not args.hide_marker: ax[4].scatter(cos_sim_feat_with_lift.shape[-1]//2, cos_sim_feat_with_lift.shape[-1]//2, s=100, c='r', marker='s')

        # titles
        ax[0].set_title('Original \n image', fontsize=args.fontsize)
        ax[1].set_title(f'DINOv3 \n {H}x{H}', fontsize=args.fontsize)
        ax[2].set_title(f'DINOv3 (448 input) \n 28x28 ', fontsize=args.fontsize)
        ax[3].set_title(f'DINOv3 Large \n {H}x{H}', fontsize=args.fontsize)
        ax[4].set_title(f'DINOv3 + FeatSR \n {H}x{H}→{H*2}x{H*2}', fontsize=args.fontsize)

        # remove ticks
        for i in range(5):
            ax[i].set_xticks([])
            ax[i].set_yticks([])
        fig.tight_layout()
        plt.subplots_adjust(top = 1, bottom = 0, right = 1, left = 0, hspace = 0, wspace = 0.05)

        outname = os.path.join(args.output_dir, 'feature_vis_%05i.png'%batch_index)
        print(outname)
        plt.savefig(outname, bbox_inches='tight', pad_inches=0)
        plt.close()


def parse_args():
    parser = argparse.ArgumentParser('Visual ViT+UpSampler feature maps through self-similarity')
    ### BACKBONE ###
    parser.add_argument('--model_type', default='vits_lvd', type=str,
                        help="""type of model to extract. 
                        Choose from [vits_lvd | vitb_lvd | vitl_lvd | vitl_sat]""")
    parser.add_argument('--channel', default=384, type=int, help='backbone output channels (default: inferred from --model_type)')
    parser.add_argument('--patch', default=16, type=int, help='backbone patch size (default: inferred from --model_type)')
    parser.add_argument('--stride', default=16, type=int, help='stride of first convolution layer. small stride -> higher resolution. (default: equal to --patch)')
    ### LIFT ###
    parser.add_argument('--upsampler_path', default=None, type=str, help='path of pretrained LiFT/Upsampler model to use. If not given, upsampler is not used')
    ### INPUTS / OUTPUTS ###
    parser.add_argument('--dataroot', default='path/to/data/dir')
    parser.add_argument('--image_path', default=None, type=str, help='path to a single image file (if specified, overrides dataroot)')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--output_dir', default='visualizations', help='dir to save metric plots to')
    parser.add_argument('--imsize', default=224, type=int, help='image resize size')
    ### VIS SETTINGS ###
    parser.add_argument('--hide_marker', action='store_true', help='hide red marker in the center of the image')
    parser.add_argument('--fontsize', default=36, type=int, help='label font size in plots')
    parser.add_argument('--limit', default=20, type=int, help='limit visualization count')
    ###
    args = parser.parse_args()
    return args
    

if __name__ == '__main__':
    args = parse_args()
    main(args)
    # print max GPU memory used in GB
    print(f'Max GPU memory used: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')