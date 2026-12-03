"""
modeling_finetune.py

This module provides the implementation of core components for fine-tuning Vision Transformers (ViTs).
It features a Data-Driven, flexible multimodal architecture capable of dynamically handling any
combination of input modalities (video, audio, pose, segmentation maps, etc.) and output
heads based on a TrainingConfig.

Derived from VideoMAE (https://github.com/MCG-NJU/VideoMAE, CC BY-NC 4.0),
by way of InternVideo, which builds on the BEiT (MIT), timm, DeiT and DINO
(Apache 2.0) code bases:
- https://github.com/microsoft/unilm/tree/master/beit
- https://github.com/rwightman/pytorch-image-models/tree/master/timm
- https://github.com/jadore801120/attention-is-all-you-need-pytorch/blob/master/transformer/Models.py#L31
- https://github.com/facebookresearch/deit
- https://github.com/facebookresearch/dino
- https://github.com/OpenGVLab/InternVideo
"""

from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from timm.models.layers import drop_path, to_2tuple, trunc_normal_
from timm.models.registry import register_model
from stromae.config import TrainingConfig
from stromae.modality import get_modality, ModalityConfig
from stromae.heads import create_multi_head

def _cfg(url='', **kwargs):
    return {
        'url': url,
        'num_classes': 400,
        'input_size': (3, 224, 224),
        'pool_size': None,
        'crop_pct': .9,
        'interpolation': 'bicubic',
        'mean': (0.5, 0.5, 0.5),
        'std': (0.5, 0.5, 0.5),
        **kwargs
    }

def _cfgltvu(url='', **kwargs):
    return {
        'url': url,
        'num_classes': 400,
        'input_size': (1, 768),
        'pool_size': None,
        'mean': (0.5, 0.5, 0.5),
        'std': (0.5, 0.5, 0.5),
        **kwargs
    }


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

    def extra_repr(self) -> str:
        return 'p={}'.format(self.drop_prob)


class Mlp(nn.Module):
    """
    Multi-layer perceptron (MLP) module with optional activation and dropout.

    Args:
        in_features (int): Number of input features.
        hidden_features (int, optional): Number of hidden features. Defaults to in_features.
        out_features (int, optional): Number of output features. Defaults to in_features.
        act_layer (nn.Module, optional): Activation layer. Defaults to nn.GELU.
        drop (float, optional): Dropout rate. Defaults to 0.
    """
    def __init__(self,
                 in_features,
                 hidden_features=None,
                 out_features=None,
                 act_layer=nn.GELU,
                 drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        # x = self.drop(x)
        # commit this for the orignal BERT implement
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self,
                 dim,
                 num_heads=8,
                 qkv_bias=False,
                 qk_scale=None,
                 attn_drop=0.,
                 proj_drop=0.,
                 attn_head_dim=None):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        if attn_head_dim is not None:
            head_dim = attn_head_dim
        all_head_dim = head_dim * self.num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.qkv = nn.Linear(dim, all_head_dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(all_head_dim))
            self.v_bias = nn.Parameter(torch.zeros(all_head_dim))
        else:
            self.q_bias = None
            self.v_bias = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(all_head_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat(
                (self.q_bias, torch.zeros_like(self.v_bias,
                                               requires_grad=False),
                 self.v_bias))
        # qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[
            2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self,
                 dim,
                 num_heads,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 init_values=None,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm,
                 attn_head_dim=None):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim,
                              num_heads=num_heads,
                              qkv_bias=qkv_bias,
                              qk_scale=qk_scale,
                              attn_drop=attn_drop,
                              proj_drop=drop,
                              attn_head_dim=attn_head_dim)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim,
                       hidden_features=mlp_hidden_dim,
                       act_layer=act_layer,
                       drop=drop)

        if init_values > 0:
            self.gamma_1 = nn.Parameter(init_values * torch.ones((dim)),
                                        requires_grad=True)
            self.gamma_2 = nn.Parameter(init_values * torch.ones((dim)),
                                        requires_grad=True)
        else:
            self.gamma_1, self.gamma_2 = None, None

    def forward(self, x):
        if self.gamma_1 is None:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        else:
            x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
            x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding for video data.

    Args:
        img_size (int or tuple, optional): Input image size.
        patch_size (int or tuple, optional): Patch size.
        in_chans (int, optional): Number of input channels.
        embed_dim (int, optional): Embedding dimension.
        num_frames (int, optional): Number of video frames.
        tubelet_size (int, optional): Patch size in the temporal dimension.
    """

    def __init__(self,
                 img_size=224,
                 patch_size=16,
                 in_chans=3,
                 embed_dim=768,
                 num_frames=16,
                 tubelet_size=2):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.tubelet_size = int(tubelet_size)
        num_patches = (img_size[1] // patch_size[1]) * (
            img_size[0] // patch_size[0]) * (num_frames // self.tubelet_size)
        # self.patch_shape = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.proj = nn.Conv3d(in_channels=in_chans,
                              out_channels=embed_dim,
                              kernel_size=(self.tubelet_size, patch_size[0],
                                           patch_size[1]),
                              stride=(self.tubelet_size, patch_size[0],
                                      patch_size[1]))

    def forward(self, x, **kwargs):
        B, C, T, H, W = x.shape
        # FIXME look at relaxing size constraints
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        # b, c, l -> b, l, c
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x
    
class AudioEmbed(nn.Module):
    """
    Flexible Image to Patch Embedding for audio data (overlapping patches).

    Adapted from AudioMAE's PatchEmbed_new (https://github.com/facebookresearch/AudioMAE, CC BY-NC 4.0).

    Args:
        img_size (int or tuple, optional): Input spectrogram size.
        patch_size (int or tuple, optional): Patch size.
        in_chans (int, optional): Number of input channels.
        embed_dim (int, optional): Embedding dimension.
        stride (int or tuple, optional): Stride for patch embedding. Defaults to 10.
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, stride=10):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        stride = to_2tuple(stride)

        self.img_size = img_size
        self.patch_size = patch_size


        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride) # with overlapped patches
        #self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

        #self.patch_hw = (img_size[1] // patch_size[1], img_size[0] // patch_size[0])
        #self.num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        _, _, h, w = self.get_output_shape(img_size) # n, emb_dim, h, w
        self.patch_hw = (h, w)
        self.num_patches = h*w

    def get_output_shape(self, img_size):
        # todo: don't be lazy..
        return self.proj(torch.randn(1,1,img_size[0],img_size[1])).shape 

    def forward(self, x):
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        #assert H == self.img_size[0] and W == self.img_size[1], \
        #    f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x

class VideoTokensLTVUEmbed(nn.Module):
    def __init__(self,
                 embed_dim=768):
        super().__init__()
        self.embed_dim = embed_dim


    def forward(self, dt_ci, **kwargs):

        dt_ci_embeddings = get_sinusoid_encoding_table_from_tensor(dt_ci, self.embed_dim, power=10000)

        return dt_ci_embeddings

def get_sinusoid_encoding_table(n_position, d_hid):
    """
    Generate a sinusoidal position encoding table.    

    Args:
        n_position (int): Number of positions.
        d_hid (int): Hidden dimension.

    Returns:
        tensor: Sinusoidal position encoding table.
    """
    def get_position_angle_vec(position):
        return [
            position / np.power(10000, 2 * (hid_j // 2) / d_hid)
            for hid_j in range(d_hid)
        ]

    sinusoid_table = np.array(
        [get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    return torch.tensor(sinusoid_table, dtype=torch.float,
                        requires_grad=False).unsqueeze(0)

def get_sinusoid_encoding_table_from_tensor(positions: torch.Tensor, d_hid:int, power=10000):
    """
    Generate a sinusoidal position encoding table.    

    Args:
        n_position (int): Number of positions.
        d_hid (int): Hidden dimension.

    Returns:
        tensor: Sinusoidal position encoding table.
    """

    def get_position_angle_vec(position):
        return torch.stack([
            position / np.power(power, 2 * (hid_j // 2) / d_hid)
            for hid_j in range(d_hid)
        ])

    sinusoid_table = torch.stack([get_position_angle_vec(pos_i) for pos_i in positions])
    sinusoid_table[:, 0::2] = torch.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = torch.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    sinusoid_table.requires_grad = False
    return sinusoid_table

class SegMapEmbed1H(nn.Module):
    """
    Image to Patch Embedding for segmentation maps with one-hot encoding.

    Args:
        img_size (int or tuple, optional): Input image size.
        patch_size (int or tuple, optional): Patch size.
        in_chans (int, optional): Number of input channels.
        embed_dim (int, optional): Embedding dimension.
        num_frames (int, optional): Number of video frames.
        tubelet_size (int, optional): Patch size in the temporal dimension.
    """

    def __init__(self,
                 img_size=224,
                 patch_size=16,
                 in_chans=10,
                 embed_dim=768,
                 num_frames=16,
                 tubelet_size=2):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.tubelet_size = int(tubelet_size)
        num_patches = (img_size[1] // patch_size[1]) * (
            img_size[0] // patch_size[0]) * (num_frames // self.tubelet_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.pooling = nn.MaxPool3d(kernel_size=(1, self.patch_size[0], self.patch_size[1]), stride=(1, self.patch_size[0], self.patch_size[1]))
        self.proj = nn.Conv3d(in_channels=in_chans,
                              out_channels=embed_dim,
                              kernel_size=(tubelet_size, 1, 1),
                              stride=(tubelet_size, 1, 1))

    def forward(self, x, **kwargs):
        B, C, T, H, W = x.shape
        # FIXME look at relaxing size constraints
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        # b, c, l -> b, l, c
        x = self.pooling(x)
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x    

class VisionTransformer(nn.Module):
    """ 
    Vision Transformer with support for flexible multimodal input stage
    and dynamic output heads based on DatasetConfig.
    """
    def __init__(self,
                 img_size=224,
                 audio_size=(512, 128),
                 patch_size=16,
                 in_chans=3,
                 segmap_chans=10,
                 segmap_one_hot=True,
                 embed_dim=768,
                 depth=12,
                 num_heads=12,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 head_drop_rate=0.,
                 norm_layer=nn.LayerNorm,
                 init_values=0.,
                 use_learnable_pos_emb=True,
                 init_scale=0.001, 
                 all_frames=16, 
                 tubelet_size=2, 
                 segmap_tubelet_size=2, 
                 use_mean_pooling=True,
                 with_cp=False,
                 training_config=None,  # TrainingConfig: modalities/modality_params/heads for this run
                 ):
        super().__init__()

        self.config = training_config or TrainingConfig()
        self.num_features = self.embed_dim = embed_dim
        self.with_cp = with_cp
        self.tubelet_size = tubelet_size # Keep for reference if needed
        
        self.modalities = nn.ModuleDict()
        self.pos_embeds = nn.ParameterDict()
        self.pos_drops = nn.ModuleDict()
        
        for mod_name, mod_type in self.config.get_modality_instances():
            mod_params = self.config.get_instance_params(mod_name, mod_type)

            ModalityClass = get_modality(mod_type)

            mod_config = ModalityConfig(
                name=mod_name,
                modality_type=mod_type,
                embed_dim=embed_dim,
            )

            # Create appropriate embedder based on modality type
            patch_embed = None
            if mod_type == 'video':
                input_size = mod_params.get('input_size', 224)
                patch_embed = PatchEmbed(
                    img_size=input_size,
                    patch_size=16,
                    in_chans=3,
                    embed_dim=embed_dim,
                    num_frames=all_frames,
                    tubelet_size=tubelet_size
                )
            elif mod_type == 'audio':
                # img_size must match the actual fbank shape (audio_length, melbins)
                audio_length = mod_params.get('audio_length', audio_size[0])
                melbins      = mod_params.get('n_mels', mod_params.get('melbins', audio_size[1]))
                patch_embed = AudioEmbed(
                    img_size=(audio_length, melbins),
                    patch_size=16,
                    in_chans=1,
                    embed_dim=embed_dim,
                    stride=10
                )
            elif mod_type == 'segmap':
                input_size = mod_params.get('input_size', 224)
                seg_chans  = mod_params.get('segmap_chans', segmap_chans)
                use_one_hot = mod_params.get('segmap_one_hot', segmap_one_hot)
                if use_one_hot:
                    patch_embed = SegMapEmbed1H(
                        img_size=input_size,
                        patch_size=16,
                        in_chans=seg_chans,
                        embed_dim=embed_dim,
                        num_frames=all_frames,
                        tubelet_size=segmap_tubelet_size
                    )
                else:
                    # RGB video segmaps: treat as regular video with seg_chans channels
                    patch_embed = PatchEmbed(
                        img_size=input_size,
                        patch_size=16,
                        in_chans=seg_chans,
                        embed_dim=embed_dim,
                        num_frames=all_frames,
                        tubelet_size=segmap_tubelet_size
                    )
            elif mod_type == 'pose':
                _pose_type   = mod_params.get('pose_type', 'original')
                _components  = mod_params.get('pose_components', ['body'])
                _joint_count = {'body': 17, 'hand': 42}
                _n_joints    = sum(_joint_count.get(c, 0) for c in _components)
                _n_dims      = 5 if _pose_type == 'wconf' else 3
                patch_embed  = nn.Linear(in_features=_n_joints * _n_dims, out_features=embed_dim)
                patch_embed.num_patches = all_frames  # one token per timestep
            elif mod_type == 'features':
                _features_dim = mod_params.get('features_dim', 768)
                _num_features = mod_params.get('num_features', 1)
                patch_embed   = nn.Linear(in_features=_features_dim, out_features=embed_dim)
                patch_embed.num_patches = _num_features

            # Wrap embedder in modality class using the kwarg name each class expects
            _embed_kwarg = {
                'video':    'patch_embed',
                'audio':    'audio_embed',
                'segmap':   'segmap_embed',
                'pose':     'pose_embed',
                'features': 'features_embed',
            }.get(mod_type, 'patch_embed')

            if patch_embed is not None:
                mod_instance = ModalityClass(config=mod_config, **{_embed_kwarg: patch_embed})
            else:
                mod_instance = ModalityClass(config=mod_config)
            
            self.modalities[mod_name] = mod_instance
            
            num_patches = mod_instance.get_num_patches()
            if num_patches is None:
                # Default fallback
                num_patches = 196  # 14x14 for 224x224 images with 16x16 patches

            if use_learnable_pos_emb:
                self.pos_embeds[mod_name] = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            else:
                pos_emb = get_sinusoid_encoding_table(num_patches, embed_dim)
                self.register_buffer(f'pos_embed_{mod_name}', pos_emb, persistent=False)
                
            self.pos_drops[mod_name] = nn.Dropout(p=drop_rate)


        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim,
                  num_heads=num_heads,
                  mlp_ratio=mlp_ratio,
                  qkv_bias=qkv_bias,
                  qk_scale=qk_scale,
                  drop=drop_rate,
                  attn_drop=attn_drop_rate,
                  drop_path=dpr[i],
                  norm_layer=norm_layer,
                  init_values=init_values) for i in range(depth)
        ])
        
        self.norm = nn.Identity() if use_mean_pooling else norm_layer(embed_dim)
        self.fc_norm = norm_layer(embed_dim) if use_mean_pooling else None
        self.head_dropout = nn.Dropout(head_drop_rate)

        #initialize heads based on config
        self.heads = create_multi_head(
            heads_config=self.config.heads,
            embed_dim=embed_dim,
        )

        # Initialize weights
        self.apply(self._init_weights)

        # Specific initialization for learnable positional embeddings
        if use_learnable_pos_emb:
             for p in self.pos_embeds.values():
                 trunc_normal_(p, std=.02)

        # Specific initialization for heads
        for head_name, head in self.heads.items():
            if hasattr(head, 'head'):
                if isinstance(head.head, nn.Linear):
                    head.head.weight.data.mul_(init_scale)
                    if head.head.bias is not None:
                        head.head.bias.data.mul_(init_scale)
                elif isinstance(head.head, nn.Sequential):
                     for layer in head.head:
                         if isinstance(layer, nn.Linear):
                             layer.weight.data.mul_(init_scale)
                             if layer.bias is not None:
                                 layer.bias.data.mul_(init_scale)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_num_layers(self):
        return len(self.blocks)

    @torch.jit.ignore
    def no_weight_decay(self):
        # We need to return all possible pos_embed keys to skip weight decay
        return set([f"pos_embeds.{k}" for k in self.pos_embeds.keys()] + ['cls_token'])

    def forward_features(self, inputs):
        """
        Extract features from input modalities.
        Args:
            inputs: Dict mapping modality names to tensors (e.g., {'video': tensor, 'audio': tensor})
        """
        embeddings_list = []
        
        for mod_name, _ in self.config.get_modality_instances():
            if mod_name not in inputs:
                raise ValueError(f"Modality '{mod_name}' is required by config but missing from inputs.")

            x = inputs[mod_name]
            x = self.modalities[mod_name](x)

            if isinstance(x, tuple):
                x = x[0]

            B = x.size(0)
            if mod_name in self.pos_embeds:
                x = x + self.pos_embeds[mod_name].expand(B, -1, -1)
            else:
                pos_emb = getattr(self, f'pos_embed_{mod_name}')
                x = x + pos_emb.expand(B, -1, -1).type_as(x)

            x = self.pos_drops[mod_name](x)
            embeddings_list.append(x)
            
        x = torch.cat(embeddings_list, dim=1)
        
        for blk in self.blocks:
            if self.with_cp:
                x = cp.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)

        x = self.norm(x)
        if self.fc_norm is not None:
            return self.fc_norm(x.mean(1))
        else:
            return x[:, 0]

    def forward_check_variance(self, inputs):
        """
        Debugging tool to check variance of activations across transformer blocks.
        """
        embeddings_list = []
        for mod_name, _ in self.config.get_modality_instances():
            if mod_name not in inputs:
                raise ValueError(f"Modality '{mod_name}' is required.")
            x = inputs[mod_name]
            x = self.modalities[mod_name](x)
            B = x.size(0)
            if mod_name in self.pos_embeds:
                x = x + self.pos_embeds[mod_name].expand(B, -1, -1)
            else:
                pos_emb = getattr(self, f'pos_embed_{mod_name}')
                x = x + pos_emb.expand(B, -1, -1).type_as(x)
            x = self.pos_drops[mod_name](x)
            embeddings_list.append(x)
            
        x = torch.cat(embeddings_list, dim=1)

        avg_var_list = []
        for blk in self.blocks:
            if self.with_cp:
                 x = cp.checkpoint(blk, x, use_reentrant=False)
            else:
                 x = blk(x)
            avg_var = torch.mean(torch.var(x, dim=-1))
            avg_var_list.append(avg_var)

        for i, avg_var in enumerate(avg_var_list):
            print(f'avg variance of block {i}: {avg_var}', flush=True)

        x = self.norm(x)
        if self.fc_norm is not None:
            return self.fc_norm(x.mean(1))
        else:
            return x[:, 0]

    def forward(self, inputs):
        """
        Args:
            inputs: Dict mapping modality names to tensors
        Returns:
            Dict mapping head names to output logits (e.g., {'verb': logits, 'noun': logits})
        """
        x = self.forward_features(inputs)
        x = self.head_dropout(x)
        
        # self.heads is a MultiHeadOutput that returns a dictionary
        outputs = self.heads(x)
        
        return outputs
    
    def compute_losses(self, outputs, targets, weights=None):
         """Helper to compute losses across all dynamic heads"""
         return self.heads.compute_losses(outputs, targets, weights)

class SequenceTransformer(nn.Module):

    def __init__(self,
                 num_classes=1000,
                 embed_dim=768,
                 context_len=4096,
                 depth=12,
                 num_heads=12,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 head_drop_rate=0.,
                 norm_layer=nn.LayerNorm,
                 init_values=0.,
                 init_scale=0.,
                 use_mean_pooling=True,
                 use_dt_ci_embeddings: bool=True,
                 with_cp=False):

        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.with_cp = with_cp
        self.mask_token = nn.Parameter(torch.randn((context_len, embed_dim)) * 1e-5)
        self.pad_value = 0

        if use_dt_ci_embeddings:
            self.dt_ci_embedding = VideoTokensLTVUEmbed(embed_dim=embed_dim)
        else:
            self.dt_ci_embedding = None
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim,
                  num_heads=num_heads,
                  mlp_ratio=mlp_ratio,
                  qkv_bias=qkv_bias,
                  qk_scale=qk_scale,
                  drop=drop_rate,
                  attn_drop=attn_drop_rate,
                  drop_path=dpr[i],
                  norm_layer=norm_layer,
                  init_values=init_values) for i in range(depth)
        ])
        self.norm = nn.Identity() if use_mean_pooling else norm_layer(
            embed_dim)
        self.fc_norm = norm_layer(embed_dim) if use_mean_pooling else None
        self.head_dropout = nn.Dropout(head_drop_rate)
        if isinstance(num_classes, int):
            self.head = nn.Linear(
                embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        else:
            self.heads = nn.ModuleList([
                Mlp(self.embed_dim, 128, num_class, drop=head_drop_rate) for num_class in self.num_classes
            ])

        self.apply(self._init_weights)

        if isinstance(num_classes, int):
            self.head.weight.data.mul_(init_scale)
            self.head.bias.data.mul_(init_scale)
        else:
            for head in self.heads:
                head.fc1.weight.data.mul_(init_scale)
                head.fc1.bias.data.mul_(init_scale)
                head.fc2.weight.data.mul_(init_scale)
                head.fc2.bias.data.mul_(init_scale)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_num_layers(self):
        return len(self.blocks)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'dt_ci_embedding', 'cls_token'}

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        if isinstance(num_classes, int):
            self.head = nn.Linear(
                self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        else:
            self.heads = nn.ModuleList([
                Mlp(self.embed_dim, 128, num_class) for num_class in self.num_classes
            ])

    def forward_features(self, video):

        B, _, _ = video.size()
        dt_ci = video[:, :, -2:]

        # Mask padding with mask_token
        video = video[:, :, :-2]
        video = torch.where(video==self.pad_value, self.mask_token, video)

        # Add positionnal embeddings
        if self.dt_ci_embedding is not None:
            video = video + self.dt_ci_embedding(dt_ci)
        video = self.pos_drop(video)

        x = video

        for blk in self.blocks:
            if self.with_cp:
                x = cp.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)

        x = self.norm(x)
        if self.fc_norm is not None:
            return self.fc_norm(x.mean(1))
        else:
            return x[:, 0]

    def forward_check_variance(self, x):

        B, _, _ = x.size()
        x = self.pos_drop(x)

        # x [B, N, C]
        avg_var_list = []
        for blk in self.blocks:
            x = blk(x)
            avg_var = torch.mean(torch.var(x, dim=-1))
            avg_var_list.append(avg_var)

        for i, avg_var in enumerate(avg_var_list):
            print(f'avg variance of block {i}: {avg_var}', flush=True)

        x = self.norm(x)
        if self.fc_norm is not None:
            # return self.fc_norm(x[:, 1:].mean(1))
            return self.fc_norm(x.mean(1))
        else:
            return x[:, 0]

    def forward(self, video):
        x = self.forward_features(video)
        x = self.head_dropout(x)
        if hasattr(self, 'head'):
            x_out = self.head(x)
        else:
            x_out = tuple()
            for head in self.heads:
                x_h = head(x)
                x_out = x_out + (x_h,) 

        return x_out

def _pop_arch_kwargs(kwargs, *extra):
    """Drop caller kwargs that each ViT factory below fixes itself, to avoid
    'got multiple values for keyword argument' in VisionTransformer()."""
    for key in ('patch_size', 'embed_dim', 'depth', 'num_heads', 'num_classes', 'token_type') + extra:
        kwargs.pop(key, None)


@register_model
def vit_small_patch16_224(pretrained=False, **kwargs):
    _pop_arch_kwargs(kwargs)
    model = VisionTransformer(patch_size=16,
                              embed_dim=384,
                              depth=12,
                              num_heads=6,
                              mlp_ratio=4,
                              qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vit_base_patch16_224(pretrained=False, **kwargs):
    _pop_arch_kwargs(kwargs)
    model = VisionTransformer(patch_size=16,
                              embed_dim=768,
                              depth=12,
                              num_heads=12,
                              mlp_ratio=4,
                              qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vit_base_patch16_384(pretrained=False, **kwargs):
    _pop_arch_kwargs(kwargs, 'img_size')
    model = VisionTransformer(img_size=384,
                              patch_size=16,
                              embed_dim=768,
                              depth=12,
                              num_heads=12,
                              mlp_ratio=4,
                              qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vit_large_patch16_224(pretrained=False, **kwargs):
    _pop_arch_kwargs(kwargs)

    model = VisionTransformer(
        patch_size=16, 
        embed_dim=1024, 
        depth=24, 
        num_heads=16, 
        mlp_ratio=4, 
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), 
        **kwargs
    )
    model.default_cfg = _cfg()
    return model


@register_model
def vit_large_patch16_384(pretrained=False, **kwargs):
    _pop_arch_kwargs(kwargs, 'img_size')
    model = VisionTransformer(img_size=384,
                              patch_size=16,
                              embed_dim=1024,
                              depth=24,
                              num_heads=16,
                              mlp_ratio=4,
                              qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vit_large_patch16_512(pretrained=False, **kwargs):
    _pop_arch_kwargs(kwargs, 'img_size')
    model = VisionTransformer(img_size=512,
                              patch_size=16,
                              embed_dim=1024,
                              depth=24,
                              num_heads=16,
                              mlp_ratio=4,
                              qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vit_huge_patch16_224(pretrained=False, **kwargs):
    _pop_arch_kwargs(kwargs)
    model = VisionTransformer(patch_size=16,
                              embed_dim=1280,
                              depth=32,
                              num_heads=16,
                              mlp_ratio=4,
                              qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vit_giant_patch14_224(pretrained=False, **kwargs):
    _pop_arch_kwargs(kwargs)
    model = VisionTransformer(patch_size=14,
                              embed_dim=1408,
                              depth=40,
                              num_heads=16,
                              mlp_ratio=48 / 11,
                              qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vit_giant_patch16_224(pretrained=False, **kwargs):
    _pop_arch_kwargs(kwargs)
    model = VisionTransformer(patch_size=16,
                              embed_dim=1408,
                              depth=40,
                              num_heads=16,
                              mlp_ratio=48 / 11,
                              qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vit_gigantic_patch14_224(pretrained=False, **kwargs):
    _pop_arch_kwargs(kwargs)
    model = VisionTransformer(patch_size=14,
                              embed_dim=1664,
                              depth=48,
                              num_heads=16,
                              mlp_ratio=64 / 13,
                              qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def ltvu_transformer_small(pretrained=False, **kwargs):
    kwargs.pop('num_classes', None)
    kwargs.pop('token_type', None)
    model = SequenceTransformer(
                              depth=6,
                              num_heads=6,
                              mlp_ratio=4,
                              qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              **kwargs)
    model.default_cfg = _cfgltvu()
    return model


@register_model
def ltvu_transformer_base(pretrained=False, **kwargs):
    kwargs.pop('num_classes', None)
    kwargs.pop('token_type', None)
    model = SequenceTransformer(
                              depth=12,
                              num_heads=12,
                              mlp_ratio=4,
                              qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              **kwargs)
    model.default_cfg = _cfgltvu()
    return model
