import torch
import torch.nn as nn
import torch.nn.functional as F

from model.dv3_model import DINOv3
from model.sf_model import UpSampler_Model
from model.lift import LiFT

__all__ = ['DenseASPP', 'get_denseaspp']


class DenseASPP(nn.Module):
    def __init__(self, nclass, backbone,
                 pretrained_base=True, dilate_scale=8, use_upsampler=False, **kwargs):
        super(DenseASPP, self).__init__()
        self.nclass = nclass
        self.dilate_scale = dilate_scale
        self.use_upsampler = use_upsampler
        self.scale_factor = 2 if use_upsampler else 1

        self.model_name = backbone[7:]  # e.g., 'vits_lvd'
        self.pretrained = DINOv3(self.model_name)
        self.in_channels = self.pretrained.model.embed_dim
        
        if self.use_upsampler:
            self.upsampler = LiFT(
                in_channels=self.in_channels,
                patch_size=16
            )
            # self.upsampler = UpSampler_Model(
            #         in_channels=self.in_channels,
            #         scale_factor=self.scale_factor,
            #         residual=False,
            #     )
            checkpoint = torch.load(
                "./logs/models/upsampler_best_model_large_lift.pth", 
                map_location=torch.device('cpu')
                )
            self.upsampler.load_state_dict(checkpoint['upsampler_state_dict'])
        else:
            self.upsampler = None

        self.head = _DenseASPPHead(self.in_channels, nclass)

        self.__setattr__('exclusive', ['head'])

    def forward(self, x):
        size = x.size()[2:]
        features = self.pretrained.forward(x).permute(0, 3, 1, 2) # [B, C, H, W]
        if self.dilate_scale > 8:
            features = F.interpolate(features, scale_factor=2, mode='bilinear', align_corners=True)
        
        if self.upsampler is not None:
            features = features.permute(0, 2, 3, 1) # [B, H, W, C]
            features = self.upsampler(x, features).permute(0, 3, 1, 2) # [B, C, H, W]
        
        outputs = []
        x = self.head(features)

        if self.use_upsampler:
            x = F.interpolate(
            x, 
            (self.scale_factor * size[0], self.scale_factor * size[1]), 
            mode='bilinear', 
            align_corners=True
            )
        else:
            x = F.interpolate(x, size, mode='bilinear', align_corners=True)
        # x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)

        outputs.append(x)

        return tuple(outputs)


class _DenseASPPHead(nn.Module):
    def __init__(self, in_channels, nclass, norm_layer=nn.BatchNorm2d, norm_kwargs=None, **kwargs):
        super(_DenseASPPHead, self).__init__()
        self.dense_aspp_block = _DenseASPPBlock(in_channels, 256, 64, norm_layer, norm_kwargs)
        self.block = nn.Sequential(
            nn.Dropout(0.1),
            nn.Conv2d(in_channels + 5 * 64, nclass, 1)
        )

    def forward(self, x):
        x = self.dense_aspp_block(x)
        return self.block(x)


class _DenseASPPConv(nn.Sequential):
    def __init__(self, in_channels, inter_channels, out_channels, atrous_rate,
                 drop_rate=0.1, norm_layer=nn.BatchNorm2d, norm_kwargs=None):
        super(_DenseASPPConv, self).__init__()
        self.add_module('conv1', nn.Conv2d(in_channels, inter_channels, 1)),
        self.add_module('bn1', norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs))),
        self.add_module('relu1', nn.ReLU(True)),
        self.add_module('conv2', nn.Conv2d(inter_channels, out_channels, 3, dilation=atrous_rate, padding=atrous_rate)),
        self.add_module('bn2', norm_layer(out_channels, **({} if norm_kwargs is None else norm_kwargs))),
        self.add_module('relu2', nn.ReLU(True)),
        self.drop_rate = drop_rate

    def forward(self, x):
        features = super(_DenseASPPConv, self).forward(x)
        if self.drop_rate > 0:
            features = F.dropout(features, p=self.drop_rate, training=self.training)
        return features


class _DenseASPPBlock(nn.Module):
    def __init__(self, in_channels, inter_channels1, inter_channels2,
                 norm_layer=nn.BatchNorm2d, norm_kwargs=None):
        super(_DenseASPPBlock, self).__init__()
        self.aspp_3 = _DenseASPPConv(in_channels, inter_channels1, inter_channels2, 3, 0.1,
                                     norm_layer, norm_kwargs)
        self.aspp_6 = _DenseASPPConv(in_channels + inter_channels2 * 1, inter_channels1, inter_channels2, 6, 0.1,
                                     norm_layer, norm_kwargs)
        self.aspp_12 = _DenseASPPConv(in_channels + inter_channels2 * 2, inter_channels1, inter_channels2, 12, 0.1,
                                      norm_layer, norm_kwargs)
        self.aspp_18 = _DenseASPPConv(in_channels + inter_channels2 * 3, inter_channels1, inter_channels2, 18, 0.1,
                                      norm_layer, norm_kwargs)
        self.aspp_24 = _DenseASPPConv(in_channels + inter_channels2 * 4, inter_channels1, inter_channels2, 24, 0.1,
                                      norm_layer, norm_kwargs)

    def forward(self, x):
        aspp3 = self.aspp_3(x)
        x = torch.cat([aspp3, x], dim=1)

        aspp6 = self.aspp_6(x)
        x = torch.cat([aspp6, x], dim=1)

        aspp12 = self.aspp_12(x)
        x = torch.cat([aspp12, x], dim=1)

        aspp18 = self.aspp_18(x)
        x = torch.cat([aspp18, x], dim=1)

        aspp24 = self.aspp_24(x)
        x = torch.cat([aspp24, x], dim=1)

        return x


def get_denseaspp(dataset='citys', backbone='dinov3_vits_lvd', pretrained=False,
                  root='./logs/models', pretrained_base=True, use_upsampler=False, **kwargs):
    r"""DenseASPP

    Parameters
    ----------
    dataset : str, default citys
        The dataset that model pretrained on. (pascal_voc, ade20k)
    pretrained : bool or str
        Boolean value controls whether to load the default pretrained weights for model.
        String value represents the hashtag for a certain version of pretrained weights.
    root : str, default './logs/models'
        Location for keeping the model parameters.
    pretrained_base : bool or str, default True
        This will load pretrained backbone network, that was trained on ImageNet.
    Examples
    --------
    >>> model = get_denseaspp(dataset='citys', backbone='dinov3_vits_lvd', pretrained=False)
    >>> print(model)
    """
    acronyms = {
        'pascal_voc': 'pascal_voc',
        'pascal_aug': 'pascal_aug',
        'ade20k': 'ade',
        'coco': 'coco',
        'citys': 'citys',
    }
    from ..data.dataloader import datasets
    model = DenseASPP(
        datasets[dataset].NUM_CLASS, 
        backbone=backbone, 
        pretrained_base=pretrained_base, 
        use_upsampler=use_upsampler, **kwargs)
    if pretrained:
        print('Loading pretrained weights...')
        from .model_store import get_model_file
        device = torch.device(kwargs['local_rank'])
        model_file_path = get_model_file('denseaspp_%s_%s' % (backbone, acronyms[dataset]), root=root)
        print('Loading model.head from path:', model_file_path)
        checkpoint = torch.load(model_file_path, map_location=device)
        model.head.load_state_dict(checkpoint)
    return model


if __name__ == '__main__':
    img = torch.randn(2, 3, 480, 480)
    model = get_denseaspp(backbone='dinov3_vits_lvd')
    outputs = model(img)
