import torch
from torch import nn
from typing import Optional, Tuple


# -----------------------------
# Utils: RGB -> Gray (no learnable parameters)
# -----------------------------
def rgb_to_gray(x_rgb: torch.Tensor) -> torch.Tensor:
    """
    Convert an RGB image to grayscale using standard weights.
    Args:
        x_rgb: [B, 3, H, W] or [B, 1, H, W]
    Returns:
        gray:  [B, 1, H, W]
    """
    if x_rgb.size(1) == 1:
        return x_rgb
    r = x_rgb[:, 0:1, ...]
    g = x_rgb[:, 1:2, ...]
    b = x_rgb[:, 2:3, ...]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
    return gray


class GraySpatialGate(nn.Module):
    """
    Pure spatial attention module w ∈ [B,1,H',W']:
    1. Apply a learnable 3x3 convolution kernel for anti-aliasing
       and dynamic stride downsampling, to match target resolution (H', W').
    2. If size mismatch remains (due to rounding), apply bilinear interpolation.
    3. Scale with a learnable alpha and pass through sigmoid activation.
    """
    def __init__(self):
        super().__init__()
        # Initialize a learnable 3x3 low-pass kernel (Gaussian-like)
        init_kernel = torch.tensor(
            [[[[1., 2., 1.],
               [2., 4., 2.],
               [1., 2., 1.]]]]
        ) / 16.0
        self.ds_weight = nn.Parameter(init_kernel)     # [1,1,3,3]
        self.ds_bias   = nn.Parameter(torch.zeros(1))  # bias term
        self.alpha     = nn.Parameter(torch.tensor(1.0))
        self.act       = nn.Sigmoid()

    @torch.no_grad()
    def _target_hw(self, x_like: torch.Tensor) -> Tuple[int, int]:
        """Get target spatial size from the reference tensor."""
        return x_like.shape[-2], x_like.shape[-1]

    def _dynamic_stride(self, H: int, W: int, Ht: int, Wt: int) -> Tuple[int, int]:
        """
        Compute stride values along H and W to downsample close to target size.
        Ensures stride >= 1.
        """
        sH = max(1, int(round(H / max(Ht, 1))))
        sW = max(1, int(round(W / max(Wt, 1))))
        return sH, sW

    def forward(self, lr_image: torch.Tensor, x_like: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lr_image: [B, 3/1, H, W]  (input low-resolution image)
            x_like:   [B, C, H', W']  (reference tensor with target size)
        Returns:
            w:        [B, 1, H', W']  (spatial attention map)
        """
        Ht, Wt = self._target_hw(x_like)
        gray = rgb_to_gray(lr_image)   # [B,1,H,W]
        B, _, H, W = gray.shape

        # 1) Downsample with learnable conv + dynamic stride
        sH, sW = self._dynamic_stride(H, W, Ht, Wt)
        gray_ds = torch.nn.functional.conv2d(
            gray, self.ds_weight, bias=self.ds_bias,
            stride=(sH, sW), padding=1
        )

        # 2) Adjust final size if mismatch
        if gray_ds.shape[-2] != Ht or gray_ds.shape[-1] != Wt:
            gray_ds = torch.nn.functional.interpolate(
                gray_ds, size=(Ht, Wt),
                mode="bilinear", align_corners=False
            )

        # 3) Scale + sigmoid
        w = self.act(self.alpha * gray_ds)  # [B,1,H',W']
        return w


class ConvBlock(nn.Module):
    def __init__(self, channels: int, mid_channels: int, kernel_size: int = 3, residual: bool = False) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv_1 = nn.Conv2d(channels, mid_channels, kernel_size, padding=pad, bias=False)
        self.conv_2 = nn.Conv2d(mid_channels, channels, kernel_size, padding=pad, bias=False)
        self.bn_1 = nn.BatchNorm2d(mid_channels)
        self.bn_2 = nn.BatchNorm2d(channels)
        self.gelu = nn.GELU()
        self.residual = residual

    def forward(self, x_bhwc: torch.Tensor) -> torch.Tensor:
        # x_bhwc: [B, H, W, C]
        x = x_bhwc.permute(0, 3, 1, 2)     # -> [B, C, H, W]

        y = self.conv_1(x)
        y = self.bn_1(y)
        y = self.gelu(y)
        y = self.conv_2(y)
        y = self.bn_2(y)
        y = self.gelu(y)

        if self.residual:
            y = y + x

        y = y.permute(0, 2, 3, 1).contiguous()  # -> [B, H, W, C]
        # y = self.layer_norm(y)
        return y

class InceptionBlock(nn.Module):
    """
    Lightweight Inception-style block (BHWC I/O).
    Branches:
      - b1: 1x1
      - b2: 1x1 -> 3x3
      - b3: 1x1 -> 3x3 (dilated, d=2)
      - b4: pool -> 1x1
    Then concat and fuse (1x1) back to `channels`. Optional residual add.
    """
    def __init__(self,
                 channels: int,
                 mid_channels: int,
                 residual: bool = False,
                 use_separable: bool = True,
                 pool_type: str = "avg") -> None:
        """
        Args:
            channels: in/out channels of the block (kept constant)
            mid_channels: total internal width across branches (will be split per-branch)
            residual: if True, add input to fused output (requires same channels)
            use_separable: use depthwise-separable 3x3 for efficiency
            pool_type: "avg" or "max" for the pooling branch
        """
        super().__init__()
        assert pool_type in ("avg", "max")
        self.residual = residual
        self.use_separable = use_separable

        # Split mid_channels over 4 branches (last branch takes the remainder)
        b = max(1, mid_channels)
        c1 = b
        c2 = b
        c3 = b
        c4 = max(1, mid_channels - (c1 + c2 + c3))

        # ---- helpers ----
        def sep3x3(cin, cout, dilation=1):
            """Depthwise-separable 3x3 (dw 3x3 -> pw 1x1)."""
            return nn.Sequential(
                nn.Conv2d(cin, cin, kernel_size=3, padding=dilation, dilation=dilation,
                          groups=cin, bias=False),
                nn.BatchNorm2d(cin),
                nn.GELU(),
                nn.Conv2d(cin, cout, kernel_size=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.GELU(),
            )

        def conv3x3(cin, cout, dilation=1):
            """Standard 3x3 with BN+GELU."""
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
                nn.BatchNorm2d(cout),
                nn.GELU(),
            )

        # ---- branch 1: 1x1 ----
        self.b1 = nn.Sequential(
            nn.Conv2d(channels, c1, kernel_size=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
        )

        # ---- branch 2: 1x1 -> 3x3 ----
        self.b2_pre = nn.Sequential(
            nn.Conv2d(channels, c2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
        )
        self.b2_conv = sep3x3(c2, c2) if use_separable else conv3x3(c2, c2)

        # ---- branch 3: 1x1 -> dilated 3x3 (d=2) ----
        self.b3_pre = nn.Sequential(
            nn.Conv2d(channels, c3, kernel_size=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.GELU(),
        )
        self.b3_conv = sep3x3(c3, c3, dilation=2) if use_separable else conv3x3(c3, c3, dilation=2)

        # ---- branch 4: pool -> 1x1 ----
        self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1) if pool_type == "avg" \
                    else nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.b4 = nn.Sequential(
            nn.Conv2d(channels, c4, kernel_size=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.GELU(),
        )

        # ---- fuse (concat -> 1x1 -> BN -> GELU) ----
        fused_in = c1 + c2 + c3 + c4
        self.fuse = nn.Sequential(
            nn.Conv2d(fused_in, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, x_bhwc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_bhwc: [B, H, W, C]
        Returns:
            y_bhwc: [B, H, W, C]
        """
        x = x_bhwc.permute(0, 3, 1, 2).contiguous()  # BHWC -> BCHW

        # branches
        y1 = self.b1(x)
        y2 = self.b2_conv(self.b2_pre(x))
        y3 = self.b3_conv(self.b3_pre(x))
        y4 = self.b4(self.pool(x))

        # concat & fuse
        y = torch.cat([y1, y2, y3, y4], dim=1)
        y = self.fuse(y)

        # residual
        if self.residual:
            y = y + x

        y = y.permute(0, 2, 3, 1).contiguous()       # BCHW -> BHWC
        return y

class UpSampler_Model(nn.Module):
    def __init__(
        self,
        in_channels: int,
        scale_factor: int = 2,
        num_blocks: int = 1,
        interp_mode: str = "nearest",              # 未使用，保留接口
        align_corners: Optional[bool] = False,     # 未使用，保留接口
        residual: bool = False,
    ) -> None:
        super().__init__()
        assert in_channels % 2 == 0, "in_channels must be even for halving."
        self.in_channels = in_channels
        self.scale_factor = scale_factor
        self.interp_mode = interp_mode
        self.align_corners = align_corners
        self.residual = residual

        # ConvTranspose2d upsampling: C -> C/2, spatial: x scale_factor
        mid_channels = in_channels // 2
        self.upsample = nn.ConvTranspose2d(
            in_channels, in_channels, kernel_size=scale_factor, stride=scale_factor
        )

        # self.spatial_gate = GraySpatialGate()

        # spatial refinement (keep C=mid_channels)   
        blocks = [ConvBlock(in_channels, in_channels, residual=self.residual) for _ in range(num_blocks)]

        # blocks = [InceptionBlock(in_channels, in_channels, residual=self.residual, use_separable=False) for _ in range(num_blocks)]
        
        self.refine_spatial = nn.Sequential(*blocks)

        # channel backprojection (C: mid_channels -> in_channels), can be regarded as channel remapping/fusion
        self.refine_channel = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, lr_image: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        x:         [B, H//s, W//s, C] or [B, C, H//s, W//s], where C == in_channels
        lr_image:  [B, 3, H, W] (convert to grayscale to generate channel attention)
        return:    [B, H//s*scale, W//s*scale, C]
        """
        # unify to BCHW
        if x.dim() == 4 and x.shape[-1] == self.in_channels:
            x = x.permute(0, 3, 1, 2).contiguous()  # BHWC -> BCHW

        # 1) upsample to mid_channels
        x_up = self.upsample(x)                     # [B, C/2, H', W']

        # w = self.spatial_gate(lr_image, x_up)   # [B, 1, H', W']
        # x_up = x_up * w                         # [B, C/2, H', W']

        # 3) spatial refinement (LN is more stable in BHWC)
        x_up_bhwc = x_up.permute(0, 2, 3, 1).contiguous()   # -> [B, H', W', C/2]
        y = self.refine_spatial(x_up_bhwc)                  # [B, H', W', C/2]

        # 4) channel backprojection -> output channels consistent with input channels
        y = self.refine_channel(y.permute(0, 3, 1, 2))      # [B, C, H', W']
        # y = y * w
        y = y.permute(0, 2, 3, 1).contiguous()              # -> [B, H', W', C]

        return y



def test() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    c1 = 384

    up_sampler = UpSampler_Model(
        in_channels=c1,
        scale_factor=2,
        num_blocks=1,
        residual=False,
    ).to(device)

    import time


    img_lr = torch.randn(1, 3, 224, 224, device=device)
    feat_lr = torch.randn(1, 14, 14, c1, device=device)
    # warmup
    for _ in range(10):
        _ = up_sampler(img_lr, feat_lr)
    if device == "cuda":
        torch.cuda.synchronize()
    print(up_sampler)

    start = time.time()
    for _ in range(1000):
        y_hr_c1 = up_sampler(img_lr, feat_lr)
    if device == "cuda":
        torch.cuda.synchronize()
    end = time.time()
    avg_time = (end - start) / 1000
    print("UpSampler out:", tuple(y_hr_c1.shape))
    print(f"UpSampler average time: {avg_time * 1000:.3f} ms")
    print(f"UpSampler parameters: {sum(p.numel() for p in up_sampler.parameters()) / 1e6:.2f}M")
    
if __name__ == "__main__":
    test()
