"""Local Cross-Attention (LCA) decoder of CoordFormer (paper Sec. 3, "Decoder").

Each query (one per coordinate) cross-attends to the k = 4 encoder tokens of its 2x2 neighbourhood. The four
multi-level token maps are concatenated on the channel axis (4 x 96 = 384 channels), so keys/values have the same
width as the query. There is no FFN: with dim_feedforward = 0 the "FFN" branch is a residual GELU.

In the checkpoints this decoder lives under `backbone.qformer.*`.
"""
import copy
from collections import namedtuple
from typing import Callable, Optional, Union

import torch
from torch import Tensor, nn
from torch.nn import LayerNorm, Linear, Dropout, Module, ModuleList, MultiheadAttention
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

LCAConfig = namedtuple('LCAConfig', ['num_layers', 'num_heads', 'dim', 'dim_feedforward', 'dropout'])


def _get_activation_fn(activation: str) -> Callable[[Tensor], Tensor]:
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}")


class CALayer(Module):
    """Pre-norm cross-attention layer (query -> local memory), with an optional FFN (disabled in CoordFormer)."""
    __constants__ = ['norm_first']

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: Union[str, Callable[[Tensor], Tensor]] = F.gelu,
                 layer_norm_eps: float = 1e-5, batch_first: bool = True, norm_first: bool = True,
                 bias: bool = True, device=None, dtype=None, kdim=None, vdim=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.multihead_attn = MultiheadAttention(d_model, nhead, dropout=0.0, batch_first=batch_first,
                                                 bias=bias, kdim=kdim, vdim=vdim, **factory_kwargs)
        self.dim_feedforward = dim_feedforward
        if dim_feedforward != 0:
            self.linear1 = Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
            self.dropout = Dropout(dropout)
            self.linear2 = Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)
        self.norm_first = norm_first
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.norm3 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.dropout3 = Dropout(dropout)
        self.activation = _get_activation_fn(activation) if isinstance(activation, str) else activation

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.gelu
        super().__setstate__(state)

    def forward(self, tgt: Tensor, memory: Tensor, memory_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        x = tgt
        if self.norm_first:
            x = x + self._mha_block(self.norm2(x), memory, memory_mask, memory_key_padding_mask)
            x = x + self._ff_block(self.norm3(x))
        else:
            x = self.norm2(x + self._mha_block(x, memory, memory_mask, memory_key_padding_mask))
            x = self.norm3(x + self._ff_block(x))
        return x

    def _mha_block(self, x: Tensor, mem: Tensor, attn_mask: Optional[Tensor],
                   key_padding_mask: Optional[Tensor]) -> Tensor:
        # k = 4 keys per query: the math backend is the fastest (and the one used for the paper numbers)
        with sdpa_kernel(SDPBackend.MATH):
            x = self.multihead_attn(x, mem, mem, attn_mask=attn_mask, key_padding_mask=key_padding_mask,
                                    need_weights=False)[0]
        return self.dropout2(x)

    def _ff_block(self, x: Tensor) -> Tensor:
        if self.dim_feedforward == 0:
            return self.activation(x)
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(x)


class LCADecoder(Module):
    """Stack of CALayer (1 layer in CoordFormer) + final LayerNorm.

    forward(query (B*N, 1, C), m1..m4 (B*N, k, C/4)) -> (1, B*N, 1, C)
    """
    __constants__ = ["norm"]

    def __init__(self, decoder_layer: CALayer, num_layers: int, norm: Optional[Module] = None) -> None:
        super().__init__()
        self.layers = ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, tgt: Tensor, memory1: Tensor, memory2: Tensor, memory3: Tensor, memory4: Tensor) -> Tensor:
        output = tgt
        mem = torch.concatenate([memory1, memory2, memory3, memory4], dim=-1)
        for mod in self.layers:
            output = mod(output, mem)
        if self.norm is not None:
            output = self.norm(output)
        return output.unsqueeze(0)


def build_lca(cfg: LCAConfig) -> LCADecoder:
    layer = CALayer(cfg.dim, cfg.num_heads, cfg.dim_feedforward, cfg.dropout)
    return LCADecoder(layer, cfg.num_layers, LayerNorm(cfg.dim))
