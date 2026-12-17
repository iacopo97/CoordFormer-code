"""CoordFormer: "Give Me Any Coordinates and I Will Give You Labels" (arXiv 2609.08660).

    logits = CoordFormer([global_view], coords_norm, patches)

* global_view : (B, 3, 2048, 2048)  the whole image resized for the ViT encoder (DINOv3, patch 16 -> 128x128 tokens)
* coords_norm : (B, N, 2)           query coordinates (y, x), normalised to [0, 1] by (H-1, W-1)
* patches     : (B, 3, N*P, P)      the P x P full-resolution patch whose top-left corner is each coordinate (P = 8)
* logits      : (B, K, N)

Encoder: four DINOv3 blocks (every third of the 12) are each projected to emb_dim/4 channels.
Query: Fourier features of the coordinate (10 frequencies) + stride-P conv embedding of the patch -> MLP.
Decoder: Local Cross-Attention (LCA) on the 2x2 token neighbourhood of the coordinate (k = 4), then a
BatchNorm + linear segmentation head.

The names in the state dict map to the paper as follows:
  backbone.backbones.dinov3.*          ViT encoder (DINOv3)
  backbone.norm_dinov3{1,2,3}, backbone.linear_processing_{1..4}.dinov3   per-level norm + projection (c_e -> c_l)
  backbone.coordsPatches2tokens.*      query encoder (Fourier features f_c, patch embedding f_p, MLP phi)
  backbone.qformer.*                   LCA decoder
  decode_head.*                        BatchNorm + linear segmentation head (SH)
"""
import math
import os
from typing import Callable, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.amp import autocast

from .dinov3 import vit_base, vit_large, vit_small
from .head import BNHead
from .lca import LCAConfig, build_lca

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# variant -> (DINOv3 constructor, pretrained weights in checkpoints/pretrained/)
ENCODERS = {
    'S': (vit_small, 'dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth'),   # DINOv3 ViT-S+/16 (the paper's default)
    'B': (vit_base, 'dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'),
    'L': (vit_large, 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'),
}


def unpollute_torch_ops():
    """Undo an mmcv side effect that breaks torch.compile.

    mmcv replaces `_check_balance` in every loaded torch* module that has it; hasattr() on torch.ops silently creates
    an op namespace of that name, so torch.compile later fails while listing the op namespaces ("'function' object
    is not iterable"). This package does not import mmcv, but other code in the same process might.
    """
    if '_check_balance' in getattr(torch.ops, '_dir', []):
        torch.ops._dir.remove('_check_balance')
        if '_check_balance' in vars(torch.ops):
            delattr(torch.ops, '_check_balance')


def _make_2tuple(x):
    if isinstance(x, tuple):
        assert len(x) == 2
        return x
    assert isinstance(x, int)
    return (x, x)


def _init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
        m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


class PatchEmbed(nn.Module):
    """(B, C, N*P, P) -> (B, N, D): one stride-P convolution per P x P query patch."""

    def __init__(self, patch_size: Union[int, Tuple[int, int]] = 16, in_chans: int = 3, embed_dim: int = 768,
                 norm_layer: Optional[Callable] = None, flatten_embedding: bool = True) -> None:
        super().__init__()
        patch_HW = _make_2tuple(patch_size)
        self.patch_size = patch_HW
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.flatten_embedding = flatten_embedding
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_HW, stride=patch_HW)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        _, _, H, W = x.shape
        patch_H, patch_W = self.patch_size
        assert H % patch_H == 0, f"Input image height {H} is not a multiple of patch height {patch_H}"
        assert W % patch_W == 0, f"Input image width {W} is not a multiple of patch width: {patch_W}"
        x = self.proj(x)  # B C H W
        H, W = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)  # B HW C
        x = self.norm(x)
        if not self.flatten_embedding:
            x = x.reshape(-1, H, W, self.embed_dim)
        return x


class CoordsEncoder:
    """NeRF-style Fourier features: [x, sin(2^k x), cos(2^k x)] for k = 0..9 (num_freqs = 10)."""

    def __init__(self, input_dims: int = 2, include_input: bool = True, max_freq_log2: int = 9,
                 num_freqs: int = 10, log_sampling: bool = True,
                 periodic_fns: Tuple[Callable, Callable] = (torch.sin, torch.cos)) -> None:
        self.input_dims = input_dims
        self.include_input = include_input
        self.max_freq_log2 = max_freq_log2
        self.num_freqs = num_freqs
        self.log_sampling = log_sampling
        self.periodic_fns = periodic_fns
        self.create_embedding_fn()

    def create_embedding_fn(self) -> None:
        embed_fns = []
        d = self.input_dims
        out_dim = 0
        if self.include_input:
            embed_fns.append(lambda x: x)
            out_dim += d
        if self.log_sampling:
            freq_bands = 2.0 ** torch.linspace(0.0, self.max_freq_log2, steps=self.num_freqs)
        else:
            freq_bands = torch.linspace(2.0 ** 0.0, 2.0 ** self.max_freq_log2, steps=self.num_freqs)
        for freq in freq_bands:
            for p_fn in self.periodic_fns:
                embed_fns.append(lambda x, p_fn=p_fn, freq=freq: p_fn(x * freq))
                out_dim += d
        self.embed_fns = embed_fns
        self.out_dim = out_dim

    def embed(self, inputs: Tensor) -> Tensor:
        return torch.cat([fn(inputs) for fn in self.embed_fns], -1)


class CoordsPatches2Tokens(nn.Module):
    """Query encoder: concat(Fourier(coords), PatchEmbed(patch)) -> Linear+ReLU -> 3 x (Linear+ReLU) -> Linear."""

    def __init__(self, in_dim: int, hidden_dim: int, num_hidden_layers: int, out_dim: int, patch_size: int) -> None:
        super().__init__()
        self.coords_enc = CoordsEncoder(in_dim)
        self.patch_embed = PatchEmbed(patch_size=(patch_size, patch_size), in_chans=3, embed_dim=out_dim)
        # unused in the forward; kept (weights shared with patch_embed.proj) so the published checkpoints load strictly
        self.per_pixel_proj = nn.Conv2d(in_channels=3, out_channels=out_dim, kernel_size=patch_size, stride=1,
                                        padding='valid', bias=True)
        self.per_pixel_proj.weight = self.patch_embed.proj.weight
        self.per_pixel_proj.bias = self.patch_embed.proj.bias
        coords_dim = self.coords_enc.out_dim
        self.in_layer = nn.Sequential(nn.Linear(coords_dim + out_dim, hidden_dim), nn.ReLU())
        self.hidden_layer = nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
                                           for _ in range(num_hidden_layers)])
        self.out_layer = nn.Linear(hidden_dim, out_dim)

    def forward(self, coords: Tensor, patches: Tensor) -> Tensor:
        coords = self.coords_enc.embed(coords)
        patches = self.patch_embed(patches)
        x = self.in_layer(torch.cat([coords, patches], dim=-1))
        for layer in self.hidden_layer:
            x = layer(x)
        return self.out_layer(x)


class CoordFormerEncoder(nn.Module):
    """DINOv3 encoder + query encoder + LCA decoder. Returns ((1, B, N, emb_dim), [])."""

    CHUNK = 50000   # queries per LCA call; must stay 50000 to reproduce the paper numbers bit by bit

    def __init__(self, variant: str = 'S', emb_dim: int = 384, patch_size: int = 8, hidden_dim: int = 256,
                 pretrained_encoder: Optional[str] = 'default') -> None:
        super().__init__()
        assert variant in ENCODERS, f"unknown CoordFormer variant {variant!r}, choose from {list(ENCODERS)}"
        self.channels = emb_dim
        self.backbones = nn.ModuleDict()
        self.linear_processing_1 = nn.ModuleDict()
        self.linear_processing_2 = nn.ModuleDict()
        self.linear_processing_3 = nn.ModuleDict()
        self.linear_processing_4 = nn.ModuleDict()

        vit, weights = ENCODERS[variant]
        self.backbones['dinov3'] = vit(patch_size=16, num_register_tokens=4, block_chunks=0, img_size=512,
                                       interpolate_antialias=True, interpolate_offset=0.0, init_values=1e-6)
        if pretrained_encoder == 'default':
            pretrained_encoder = os.path.join(REPO_ROOT, 'checkpoints', 'pretrained', weights)
        if pretrained_encoder:   # None / '' when a full CoordFormer checkpoint is loaded afterwards
            msg = self.backbones['dinov3'].load_state_dict(torch.load(pretrained_encoder, map_location='cpu'),
                                                           strict=True)
            print(f"DINOv3 encoder <- {pretrained_encoder}: {msg}")

        c_e = self.backbones.dinov3.norm.weight.shape[0]
        for lp in (self.linear_processing_4, self.linear_processing_3, self.linear_processing_2,
                   self.linear_processing_1):
            lp['dinov3'] = nn.Linear(c_e, emb_dim // 4, bias=True)
            lp['dinov3'].apply(_init_weights)
        self.norm_dinov31 = nn.LayerNorm(c_e)
        self.norm_dinov32 = nn.LayerNorm(c_e)
        self.norm_dinov33 = nn.LayerNorm(c_e)
        self.qformer = build_lca(LCAConfig(num_layers=1, num_heads=12, dim=emb_dim, dim_feedforward=0, dropout=0.1))
        self.qformer.apply(_init_weights)
        self.coordsPatches2tokens = CoordsPatches2Tokens(in_dim=2, hidden_dim=hidden_dim, num_hidden_layers=3,
                                                         out_dim=emb_dim, patch_size=patch_size)
        self.patch_size = patch_size

    def extract_tokens_from_coordinates(self, c1: Tensor, c2: Tensor, c3: Tensor, c4: Tensor,
                                        coords: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Bilinearly sample the 2x2 token neighbourhood of every coordinate from the four token maps
        (one grid_sample on the stacked maps). Returns four (B, N, 4, C_l) tensors."""
        B, N, C_dino = c1.shape
        N_t = N - 5                      # CLS + 4 register tokens
        patch_size = 2                   # 2x2 neighbourhood -> k = 4 keys
        token_size_h = token_size_w = int(math.sqrt(N_t))
        device = c1.device
        c1_t = c1[:, 5:, :].transpose(1, 2).reshape(B, C_dino, token_size_h, token_size_w)
        c2_t = c2[:, 5:, :].transpose(1, 2).reshape(B, C_dino, token_size_h, token_size_w)
        c3_t = c3[:, 5:, :].transpose(1, 2).reshape(B, C_dino, token_size_h, token_size_w)
        c4_t = c4[:, 5:, :].transpose(1, 2).reshape(B, C_dino, token_size_h, token_size_w)
        stacked_features = torch.cat([c1_t, c2_t, c3_t, c4_t], dim=1)
        coords_xy = coords[:, :, :2].flip(2)
        coords_xy = coords_xy * torch.tensor([token_size_w - 1, token_size_h - 1], device=device)
        offset = patch_size // 2
        B, N_c, _ = coords_xy.shape
        if offset > 0:
            patch_offsets_y = torch.arange(-offset, offset, device=device)
            patch_offsets_x = torch.arange(-offset, offset, device=device)
            grid_y, grid_x = torch.meshgrid(patch_offsets_y, patch_offsets_x, indexing='ij')
            base_grid_xy = torch.stack([grid_x, grid_y], dim=-1).float().view(1, 1, patch_size, patch_size, 2)
        else:
            base_grid_xy = torch.zeros((1, 1, patch_size, patch_size, 2), device=device).float()
        sampling_grid_pixels = coords_xy.view(B, N_c, 1, 1, 2) + base_grid_xy
        size_tensor = torch.tensor([token_size_w - 1, token_size_h - 1], device=device).float().view(1, 1, 1, 1, 2)
        sampling_grid_norm = (2 * sampling_grid_pixels / size_tensor) - 1
        grid_for_sample = sampling_grid_norm.view(B, N_c * patch_size, patch_size, 2).to(stacked_features.dtype)
        with autocast(device_type='cuda', enabled=False):
            sampled_stacked = F.grid_sample(stacked_features.float().contiguous(),
                                            grid_for_sample.float().contiguous(),
                                            mode='bilinear', padding_mode='zeros', align_corners=False)
        sampled_stacked = sampled_stacked.view(B, 4 * C_dino, N_c, patch_size * patch_size).permute(0, 2, 3, 1)
        return torch.split(sampled_stacked, C_dino, dim=-1)

    def forward(self, x: list, coords: Tensor, patches: Tensor, var: str = 'normal'):
        """var='normal' runs the encoder on x[0] and caches its features; var='fast' reuses the cached features
        (more queries on the same image)."""
        if var == 'normal':
            return self._forward(x, coords, patches)
        elif var == 'fast':
            return self._forward_fast(coords, patches)
        raise ValueError(var)

    def _encode(self, image: Tensor) -> None:
        dino_last, dino_inter = self.backbones['dinov3'](image)
        assert len(dino_inter) == 3
        self.dino_features_4 = self.linear_processing_4['dinov3'](dino_last).contiguous()
        self.dino_features_3 = self.linear_processing_3['dinov3'](self.norm_dinov33(dino_inter[2][0]).contiguous())
        self.dino_features_2 = self.linear_processing_2['dinov3'](self.norm_dinov32(dino_inter[1][0]).contiguous())
        self.dino_features_1 = self.linear_processing_1['dinov3'](self.norm_dinov31(dino_inter[0][0]).contiguous())

    def _decode(self, coords: Tensor, patches: Tensor) -> Tensor:
        c1, c2, c3, c4 = self.dino_features_1, self.dino_features_2, self.dino_features_3, self.dino_features_4
        y_outputs = []
        N_c = coords.shape[1]
        P = self.patch_size
        for i in range(0, N_c, self.CHUNK):
            c1_chunk, c2_chunk, c3_chunk, c4_chunk = self.extract_tokens_from_coordinates(
                c1, c2, c3, c4, coords[:, i:i + self.CHUNK])
            PS_area = c1_chunk.shape[2]
            query_chunk = self.coordsPatches2tokens(coords[:, i:i + self.CHUNK],
                                                    patches[:, :, P * i:P * (i + self.CHUNK)])
            B_chunk, N_chunk, C_emb = query_chunk.shape
            y_chunk = self.qformer(query_chunk.reshape(B_chunk * N_chunk, 1, C_emb),
                                   c1_chunk.reshape(B_chunk * N_chunk, PS_area, -1),
                                   c2_chunk.reshape(B_chunk * N_chunk, PS_area, -1),
                                   c3_chunk.reshape(B_chunk * N_chunk, PS_area, -1),
                                   c4_chunk.reshape(B_chunk * N_chunk, PS_area, -1))
            y_outputs.append(y_chunk.reshape(B_chunk, N_chunk, C_emb))
        return torch.cat(y_outputs, dim=1)

    def _forward(self, x: list, coords: Tensor, patches: Tensor):
        with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=True):
            self._encode(x[0])
            y = self._decode(coords, patches)
        return y.unsqueeze(0), []

    def _forward_fast(self, coords: Tensor, patches: Tensor):
        with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=True):
            y = self._decode(coords, patches)
        return y.unsqueeze(0), []


class CoordFormer(nn.Module):
    """CoordFormer = CoordFormerEncoder + BatchNorm/linear segmentation head.

    forward([global_view], coords_norm, patches, var='norm'|'fast') -> logits (B, num_classes, N)
    """

    def __init__(self, variant: str = 'S', num_classes: int = 7, emb_dim: int = 384, patch_size: int = 8,
                 hidden_dim: int = 256, pretrained_encoder: Optional[str] = 'default') -> None:
        super().__init__()
        self.backbone = CoordFormerEncoder(variant, emb_dim, patch_size, hidden_dim, pretrained_encoder)
        self.decode_head = BNHead(self.backbone.channels, num_classes)
        self.decode_head.apply(_init_weights)
        self.patch_size = patch_size
        self.num_classes = num_classes

    # ---------------------------------------------------------------- torch.compile
    _norm_c = _fast_c = None        # compiled _forward_norm / _forward_fast (see compile_forward)
    _compile_train = _compile_eval = False

    @property
    def compiled_eval(self) -> bool:
        return self._fast_c is not None and self._compile_eval

    def compile_forward(self, training: bool = True, inference: bool = True, **compile_kwargs) -> None:
        """torch.compile the forward for training and/or inference, with static shapes (dynamic=False).

        Training always sees the same batch shape; at inference the predictors in coordformer/inference.py feed
        fixed-size (padded) query chunks when `compiled_eval` is true, so each mode compiles once ('norm', 'fast').
        Under DDP, dynamo's optimize_ddp splits the graph at gradient buckets; the piece holding the DINOv3
        attention then ran a materialised fp32 attention and ran out of memory, so it is turned off: one graph,
        DDP all-reduces after the compiled backward.
        """
        import torch._dynamo.config as dynamo_config
        import torch._inductor.config as inductor_config
        unpollute_torch_ops()
        dynamo_config.optimize_ddp = False
        # the matmul-padding pass benchmarks padded copies of the largest matmul inputs while compiling; skip it
        inductor_config.shape_padding = False
        dynamo_config.cache_size_limit = max(dynamo_config.cache_size_limit, 16)
        compile_kwargs.setdefault('dynamic', False)
        self._norm_c = torch.compile(self._forward_norm, **compile_kwargs)
        self._fast_c = torch.compile(self._forward_fast, **compile_kwargs)
        self._compile_train, self._compile_eval = training, inference

    # ---------------------------------------------------------------- forward
    def _head(self, y) -> Tensor:
        y = self.decode_head([y[0].permute(0, 2, 1)])        # (B, N, K)
        return y.permute(0, 2, 1).contiguous()                # (B, K, N)

    def _forward_norm(self, x: list, coords_norm: Tensor, patches: Tensor) -> Tensor:
        y, _ = self.backbone(x, coords_norm, patches)
        return self._head(y)

    def _forward_fast(self, x: list, coords_norm: Tensor, patches: Tensor) -> Tensor:
        y, _ = self.backbone(x, coords_norm, patches, var='fast')
        return self._head(y)

    def forward(self, x: list, coords_norm: Tensor, patches: Tensor, var: str = 'norm') -> Tensor:
        compiled = self._norm_c is not None and (self._compile_train if self.training else self._compile_eval)
        if var == 'fast':
            return (self._fast_c if compiled else self._forward_fast)(x, coords_norm, patches)
        return (self._norm_c if compiled else self._forward_norm)(x, coords_norm, patches)


def build_model(model_cfg: dict, num_classes: int, pretrained_encoder: Optional[str] = 'default') -> CoordFormer:
    """MODEL section of a config -> CoordFormer. Pass pretrained_encoder=None when a checkpoint is loaded next."""
    return CoordFormer(variant=model_cfg.get('VARIANT', 'S'), num_classes=num_classes,
                       emb_dim=model_cfg.get('EMBED_DIM', 384), patch_size=model_cfg.get('PATCH_SIZE', 8),
                       hidden_dim=model_cfg.get('HIDDEN_DIM', 256), pretrained_encoder=pretrained_encoder)


def load_checkpoint(model: nn.Module, path: str, strict: bool = True):
    """Load weights-only (.pth / .safetensors, as on the Hugging Face Hub) or full training (_checkpoint.pth, key
    'model_state_dict') checkpoints."""
    if str(path).endswith('.safetensors'):
        from safetensors.torch import load_file
        return model.load_state_dict(load_file(str(path)), strict=strict)
    sd = torch.load(path, map_location='cpu')
    if isinstance(sd, dict) and 'model_state_dict' in sd:
        sd = sd['model_state_dict']
    return model.load_state_dict(sd, strict=strict)
