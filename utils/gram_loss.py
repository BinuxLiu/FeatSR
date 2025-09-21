import torch
import torch.nn as nn
import torch.nn.functional as F

class GramLoss(nn.Module):
    """
    Gram-based loss for feature maps with different channel counts.
    modes:
      - 'spatial': build Gram over positions S=H*W (B, S, S)
      - 'channel_proj': project channels to r, build Gram over channels (B, r, r)

    Args:
        mode: 'spatial' | 'channel_proj'
        proj_dim: int, r for channel_proj mode
        proj_learnable: bool, if True use learnable projection
        center: bool, mean-center before Gram (along the dimension not used for Gram)
        l2norm: bool, L2 normalize before Gram (makes dot product ≈ cosine)
        remove_neg: bool, clamp negative similarities to 0
        teacher_only_neg: bool, only mask entries where teacher sim < 0
        pool_hw: tuple[int,int] | None, if not None, adaptively pool to (Hp,Wp) first for spatial alignment & smaller S
        eps: float, numerical stability
    """
    def __init__(self,
                 mode='spatial',
                 proj_dim=128,
                 proj_learnable=False,
                 center=True,
                 l2norm=True,
                 remove_neg=False,
                 teacher_only_neg=False,
                 pool_hw=None,
                 eps=1e-6):
        super().__init__()
        assert mode in ['spatial', 'channel_proj']
        if remove_neg and teacher_only_neg:
            raise ValueError("remove_neg and teacher_only_neg are mutually exclusive.")

        self.mode = mode
        self.proj_dim = proj_dim
        self.proj_learnable = proj_learnable
        self.center = center
        self.l2norm = l2norm
        self.remove_neg = remove_neg
        self.teacher_only_neg = teacher_only_neg
        self.pool_hw = pool_hw
        self.eps = eps

        # lazy projection matrices/buffers for channel_proj
        if self.mode == 'channel_proj':
            self.register_buffer('_Pt', None, persistent=False)  # r x Ct
            self.register_buffer('_Ps', None, persistent=False)  # r x Cs

    @staticmethod
    def _to_bchw(x):
        # Accept (..., H, W, C) or (B, C, H, W); return (B, C, H, W)
        if x.dim() == 4 and x.shape[-1] != x.shape[1]:
            # assume BHWC
            return x.permute(0, 3, 1, 2).contiguous()
        return x  # already BCHW

    @staticmethod
    def _l2norm(x, dim, eps):
        return x / (x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps))

    def _maybe_pool(self, Ft, Fs):
        if self.pool_hw is None:
            return Ft, Fs
        Hp, Wp = self.pool_hw
        return F.adaptive_avg_pool2d(Ft, (Hp, Wp)), F.adaptive_avg_pool2d(Fs, (Hp, Wp))

    def _spatial_gram(self, Fmap):
        """
        BCHW -> pool -> B C S -> (center/norm along C) -> Gram over positions: B S S
        """
        B, C, H, W = Fmap.shape
        X = Fmap.flatten(2)  # B C S
        if self.center:
            X = X - X.mean(dim=1, keepdim=True)
        if self.l2norm:
            X = self._l2norm(X, dim=1, eps=self.eps)  # normalize along channel
        G = torch.matmul(X.transpose(1, 2), X) / (C + 0.0)  # B S S
        return G

    def _lazy_make_proj(self, Ct, Cs, device, dtype):
        def rand_orth(r, c):
            M = torch.randn(c, r, device=device, dtype=dtype)  # c x r
            Q, _ = torch.linalg.qr(M, mode='reduced')          # c x r (orthonormal cols)
            return Q.T                                          # r x c
        Pt = rand_orth(self.proj_dim, Ct)
        Ps = rand_orth(self.proj_dim, Cs)
        if self.proj_learnable:
            self._Pt = nn.Parameter(Pt)
            self._Ps = nn.Parameter(Ps)
        else:
            self._Pt = Pt
            self._Ps = Ps

    def _channel_proj_gram(self, Ft, Fs):
        """
        Project channels to r then build Gram over channels: (1/S) * ZZ^T with Z: B r S
        """
        B, Ct, Ht, Wt = Ft.shape
        B2, Cs, Hs, Ws = Fs.shape
        assert B == B2
        device, dtype = Ft.device, Ft.dtype
        if (self._Pt is None) or (self._Ps is None) or \
           (self._Pt.shape[1] != Ct) or (self._Ps.shape[1] != Cs):
            self._lazy_make_proj(Ct, Cs, device, dtype)

        Xt = Ft.flatten(2)  # B Ct S
        Xs = Fs.flatten(2)  # B Cs S
        if self.center:
            Xt = Xt - Xt.mean(dim=2, keepdim=True)  # center along positions
            Xs = Xs - Xs.mean(dim=2, keepdim=True)

        Zt = torch.einsum('rc,bcs->brs', self._Pt, Xt)  # B r S
        Zs = torch.einsum('rc,bcs->brs', self._Ps, Xs)  # B r S

        if self.l2norm:
            Zt = self._l2norm(Zt, dim=1, eps=self.eps)  # normalize along r
            Zs = self._l2norm(Zs, dim=1, eps=self.eps)

        S = Zt.shape[-1]
        Gt = torch.matmul(Zt, Zt.transpose(1, 2)) / (S + 0.0)  # B r r
        Gs = torch.matmul(Zs, Zs.transpose(1, 2)) / (S + 0.0)
        return Gt, Gs

    def forward(self, teacher, student):
        """
        teacher: (B,H,W,Ct) or (B,Ct,H,W)
        student: (B,H,W,Cs) or (B,Cs,H,W)
        """
        Ft = self._to_bchw(teacher).float()
        Fs = self._to_bchw(student).float()

        # optional spatial pooling to align sizes & control cost
        Ft, Fs = self._maybe_pool(Ft, Fs)

        if self.mode == 'spatial':
            Gt = self._spatial_gram(Ft)  # B S S
            Gs = self._spatial_gram(Fs)  # B S S
        else:
            Gt, Gs = self._channel_proj_gram(Ft, Fs)  # B r r

        if self.remove_neg or self.teacher_only_neg:
            mask_t = (Gt >= 0)
            if self.remove_neg:
                Gt = torch.where(mask_t, Gt, torch.zeros_like(Gt))
                Gs = torch.where(Gs >= 0, Gs, torch.zeros_like(Gs))
            else:
                # teacher_only_neg: only mask entries where teacher is negative
                Gs = torch.where(mask_t, Gs, torch.zeros_like(Gs))
                Gt = torch.where(mask_t, Gt, torch.zeros_like(Gt))

        return F.mse_loss(Gs, Gt)
