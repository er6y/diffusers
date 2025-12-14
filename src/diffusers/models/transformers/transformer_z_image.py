# Copyright 2025 Alibaba Z-Image Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import ConfigMixin, register_to_config
from ...loaders import FromOriginalModelMixin, PeftAdapterMixin
from ...models.attention_processor import Attention
from ...models.modeling_utils import ModelMixin
from ...models.normalization import RMSNorm
from ...utils.torch_utils import maybe_allow_in_graph
from ..attention_dispatch import dispatch_attention_fn
from ..modeling_outputs import Transformer2DModelOutput


ADALN_EMBED_DIM = 256
SEQ_MULTI_OF = 32


class TimestepEmbedder(nn.Module):
    def __init__(self, out_size, mid_size=None, frequency_embedding_size=256):
        super().__init__()
        if mid_size is None:
            mid_size = out_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, mid_size, bias=True),
            nn.SiLU(),
            nn.Linear(mid_size, out_size, bias=True),
        )

        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        with torch.amp.autocast("cuda", enabled=False):
            freqs = torch.exp(
                -math.log(max_period) * torch.arange(start=0, end=dim // 2, dtype=torch.float32, device=t.device) / (dim // 2)
            )
            args = t[:, None].float() * freqs[None]
            embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            if dim % 2:
                embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        weight_dtype = self.mlp[0].weight.dtype
        compute_dtype = getattr(self.mlp[0], "compute_dtype", None)
        if weight_dtype.is_floating_point:
            t_freq = t_freq.to(weight_dtype)
        elif compute_dtype is not None:
            t_freq = t_freq.to(compute_dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class ZSingleStreamAttnProcessor:
    """
    Processor for Z-Image single stream attention that adapts the existing Attention class to match the behavior of the
    original Z-ImageAttention module.
    """

    _attention_backend = None
    _parallel_config = None

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "ZSingleStreamAttnProcessor requires PyTorch 2.0. To use it, please upgrade PyTorch to version 2.0 or higher."
            )

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        # Use view instead of unflatten to avoid complex Shape/Slice ops in ONNX
        # that produce zero-dim tensors and cause OpenCL backend crashes
        batch_size = hidden_states.shape[0]
        seq_len = hidden_states.shape[1]
        head_dim = query.shape[-1] // attn.heads
        query = query.view(batch_size, seq_len, attn.heads, head_dim)
        key = key.view(batch_size, seq_len, attn.heads, head_dim)
        value = value.view(batch_size, seq_len, attn.heads, head_dim)

        # Apply Norms
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # Apply RoPE
        def apply_rotary_emb(x_in: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
            """Apply rotary embedding without using complex dtype.

            Args:
                x_in: [B, L, H, D], where the last dim stores real/imag parts interleaved.
                freqs: [B, L, D/2], rotation angles θ for each complex feature.

            This is mathematically equivalent to the original complex implementation
            (a + i b) * (cosθ + i sinθ)，但完全在实数域中计算，避免 ComplexFloat
            在 Torch ONNX 导出中的不兼容问题。
            """

            with torch.amp.autocast("cuda", enabled=False):
                # x_in: [B, L, H, D] where D is even
                # Split last dim into real/imag pairs using slicing (ONNX-friendly)
                x = x_in.float()
                x_real = x[..., 0::2]  # [B, L, H, D/2] - even indices
                x_imag = x[..., 1::2]  # [B, L, H, D/2] - odd indices

                # freqs: [B, L, D/2] -> 广播到 [B, L, 1, D/2]
                cos_theta = torch.cos(freqs).unsqueeze(2)
                sin_theta = torch.sin(freqs).unsqueeze(2)

                out_real = x_real * cos_theta - x_imag * sin_theta
                out_imag = x_real * sin_theta + x_imag * cos_theta

                # Interleave real and imag back: [B, L, H, D/2] -> [B, L, H, D]
                # Use stack + reshape with dynamic shape
                out = torch.stack([out_real, out_imag], dim=-1)  # [B, L, H, D/2, 2]
                out = out.flatten(-2)  # [B, L, H, D]
                return out.type_as(x_in)

        if freqs_cis is not None:
            query = apply_rotary_emb(query, freqs_cis)
            key = apply_rotary_emb(key, freqs_cis)

        # Cast to correct dtype
        dtype = query.dtype
        query, key = query.to(dtype), key.to(dtype)

        # From [batch, seq_len] to [batch, 1, 1, seq_len] -> broadcast to [batch, heads, seq_len, seq_len]
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]

        # Compute joint attention
        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )

        # Reshape back
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(dtype)

        output = attn.to_out[0](hidden_states)
        if len(attn.to_out) > 1:  # dropout
            output = attn.to_out[1](output)

        return output


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def _forward_silu_gating(self, x1, x3):
        return F.silu(x1) * x3

    def forward(self, x):
        return self.w2(self._forward_silu_gating(self.w1(x), self.w3(x)))


@maybe_allow_in_graph
class ZImageTransformerBlock(nn.Module):
    def __init__(
        self,
        layer_id: int,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        norm_eps: float,
        qk_norm: bool,
        modulation=True,
    ):
        super().__init__()
        self.dim = dim
        self.head_dim = dim // n_heads

        # Refactored to use diffusers Attention with custom processor
        # Original Z-Image params: dim, n_heads, n_kv_heads, qk_norm
        self.attention = Attention(
            query_dim=dim,
            cross_attention_dim=None,
            dim_head=dim // n_heads,
            heads=n_heads,
            qk_norm="rms_norm" if qk_norm else None,
            eps=1e-5,
            bias=False,
            out_bias=False,
            processor=ZSingleStreamAttnProcessor(),
        )

        self.feed_forward = FeedForward(dim=dim, hidden_dim=int(dim / 3 * 8))
        self.layer_id = layer_id

        self.attention_norm1 = RMSNorm(dim, eps=norm_eps)
        self.ffn_norm1 = RMSNorm(dim, eps=norm_eps)

        self.attention_norm2 = RMSNorm(dim, eps=norm_eps)
        self.ffn_norm2 = RMSNorm(dim, eps=norm_eps)

        self.modulation = modulation
        if modulation:
            self.adaLN_modulation = nn.Sequential(nn.Linear(min(dim, ADALN_EMBED_DIM), 4 * dim, bias=True))

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        freqs_cis: torch.Tensor,
        adaln_input: Optional[torch.Tensor] = None,
    ):
        if self.modulation:
            assert adaln_input is not None
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(adaln_input).unsqueeze(1).chunk(4, dim=2)
            gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
            scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

            # Attention block
            attn_out = self.attention(
                self.attention_norm1(x) * scale_msa, attention_mask=attn_mask, freqs_cis=freqs_cis
            )
            x = x + gate_msa * self.attention_norm2(attn_out)

            # FFN block
            x = x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * scale_mlp))
        else:
            # Attention block
            attn_out = self.attention(self.attention_norm1(x), attention_mask=attn_mask, freqs_cis=freqs_cis)
            x = x + self.attention_norm2(attn_out)

            # FFN block
            x = x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))

        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(min(hidden_size, ADALN_EMBED_DIM), hidden_size, bias=True),
        )

    def forward(self, x, c):
        scale = 1.0 + self.adaLN_modulation(c)
        x = self.norm_final(x) * scale.unsqueeze(1)
        x = self.linear(x)
        return x


class RopeEmbedder:
    def __init__(
        self,
        theta: float = 256.0,
        axes_dims: List[int] = (16, 56, 56),
        axes_lens: List[int] = (64, 128, 128),
    ):
        self.theta = theta
        self.axes_dims = axes_dims
        self.axes_lens = axes_lens
        assert len(axes_dims) == len(axes_lens), "axes_dims and axes_lens must have the same length"
        self.freqs_cis = None

    @staticmethod
    def precompute_freqs_cis(dim: List[int], end: List[int], theta: float = 256.0):
        """Precompute RoPE angles on CPU as real tensors.

        原始实现通过 torch.polar 生成 complex64（cosθ + i sinθ），会在 Torch
        ONNX 导出时生成 ComplexFloat 常量，当前 exporter 不支持。这里改为
        只返回实数角度 θ，后续在 ZSingleStreamAttnProcessor.apply_rotary_emb
        中用 cos/sin 完成等价的旋转，从而完全消除模型中的复数 dtype。
        """

        with torch.device("cpu"):
            angles_list = []
            for i, (d, e) in enumerate(zip(dim, end)):
                # freqs: [d/2]，每个复数维度的一组基频
                freqs = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64, device="cpu") / d))
                # timestep: [e]
                timestep = torch.arange(e, device=freqs.device, dtype=torch.float64)
                # angles: [e, d/2]，每个时间步对应的旋转角 θ
                angles = torch.outer(timestep, freqs).float()
                angles_list.append(angles)

            return angles_list

    def __call__(self, ids: torch.Tensor):
        assert ids.ndim == 2
        assert ids.shape[-1] == len(self.axes_dims)
        device = ids.device

        if self.freqs_cis is None:
            self.freqs_cis = self.precompute_freqs_cis(self.axes_dims, self.axes_lens, theta=self.theta)
            self.freqs_cis = [freqs_cis.to(device) for freqs_cis in self.freqs_cis]
        else:
            # Ensure freqs_cis are on the same device as ids
            if self.freqs_cis[0].device != device:
                self.freqs_cis = [freqs_cis.to(device) for freqs_cis in self.freqs_cis]

        result = []
        for i in range(len(self.axes_dims)):
            index = ids[:, i].long()
            result.append(self.freqs_cis[i].index_select(0, index))
        return torch.cat(result, dim=-1)


class ZImageTransformer2DModel(ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin):
    _supports_gradient_checkpointing = True
    _no_split_modules = ["ZImageTransformerBlock"]
    _repeated_blocks = ["ZImageTransformerBlock"]
    _skip_layerwise_casting_patterns = ["t_embedder", "cap_embedder"]  # precision sensitive layers

    @register_to_config
    def __init__(
        self,
        all_patch_size=(2,),
        all_f_patch_size=(1,),
        in_channels=16,
        dim=3840,
        n_layers=30,
        n_refiner_layers=2,
        n_heads=30,
        n_kv_heads=30,
        norm_eps=1e-5,
        qk_norm=True,
        cap_feat_dim=2560,
        rope_theta=256.0,
        t_scale=1000.0,
        axes_dims=[32, 48, 48],
        axes_lens=[1024, 512, 512],
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.all_patch_size = all_patch_size
        self.all_f_patch_size = all_f_patch_size
        self.dim = dim
        self.n_heads = n_heads

        self.rope_theta = rope_theta
        self.t_scale = t_scale
        self.gradient_checkpointing = False

        assert len(all_patch_size) == len(all_f_patch_size)

        all_x_embedder = {}
        all_final_layer = {}
        for patch_idx, (patch_size, f_patch_size) in enumerate(zip(all_patch_size, all_f_patch_size)):
            x_embedder = nn.Linear(f_patch_size * patch_size * patch_size * in_channels, dim, bias=True)
            all_x_embedder[f"{patch_size}-{f_patch_size}"] = x_embedder

            final_layer = FinalLayer(dim, patch_size * patch_size * f_patch_size * self.out_channels)
            all_final_layer[f"{patch_size}-{f_patch_size}"] = final_layer

        self.all_x_embedder = nn.ModuleDict(all_x_embedder)
        self.all_final_layer = nn.ModuleDict(all_final_layer)
        self.noise_refiner = nn.ModuleList(
            [
                ZImageTransformerBlock(
                    1000 + layer_id,
                    dim,
                    n_heads,
                    n_kv_heads,
                    norm_eps,
                    qk_norm,
                    modulation=True,
                )
                for layer_id in range(n_refiner_layers)
            ]
        )
        self.context_refiner = nn.ModuleList(
            [
                ZImageTransformerBlock(
                    layer_id,
                    dim,
                    n_heads,
                    n_kv_heads,
                    norm_eps,
                    qk_norm,
                    modulation=False,
                )
                for layer_id in range(n_refiner_layers)
            ]
        )
        self.t_embedder = TimestepEmbedder(min(dim, ADALN_EMBED_DIM), mid_size=1024)
        self.cap_embedder = nn.Sequential(RMSNorm(cap_feat_dim, eps=norm_eps), nn.Linear(cap_feat_dim, dim, bias=True))

        self.x_pad_token = nn.Parameter(torch.empty((1, dim)))
        self.cap_pad_token = nn.Parameter(torch.empty((1, dim)))

        self.layers = nn.ModuleList(
            [
                ZImageTransformerBlock(layer_id, dim, n_heads, n_kv_heads, norm_eps, qk_norm)
                for layer_id in range(n_layers)
            ]
        )
        head_dim = dim // n_heads
        assert head_dim == sum(axes_dims)
        self.axes_dims = axes_dims
        self.axes_lens = axes_lens

        self.rope_embedder = RopeEmbedder(theta=rope_theta, axes_dims=axes_dims, axes_lens=axes_lens)

    def unpatchify(self, x: List[torch.Tensor], size: List[Tuple], patch_size, f_patch_size) -> List[torch.Tensor]:
        pH = pW = patch_size
        pF = f_patch_size
        bsz = len(x)
        assert len(size) == bsz
        for i in range(bsz):
            F, H, W = size[i]
            ori_len = (F // pF) * (H // pH) * (W // pW)
            # "f h w pf ph pw c -> c (f pf) (h ph) (w pw)"
            x[i] = (
                x[i][:ori_len]
                .view(F // pF, H // pH, W // pW, pF, pH, pW, self.out_channels)
                .permute(6, 0, 3, 1, 4, 2, 5)
                .reshape(self.out_channels, F, H, W)
            )
        return x

    @staticmethod
    def create_coordinate_grid(size, start=None, device=None):
        if start is None:
            start = (0 for _ in size)

        axes = [torch.arange(x0, x0 + span, dtype=torch.int32, device=device) for x0, span in zip(start, size)]
        grids = torch.meshgrid(axes, indexing="ij")
        return torch.stack(grids, dim=-1)

    def patchify_and_embed(
        self,
        all_image: List[torch.Tensor],
        all_cap_feats: List[torch.Tensor],
        patch_size: int,
        f_patch_size: int,
    ):
        pH = pW = patch_size
        pF = f_patch_size
        device = all_image[0].device

        all_image_out = []
        all_image_size = []
        all_image_pos_ids = []
        all_image_pad_mask = []
        all_cap_pos_ids = []
        all_cap_pad_mask = []
        all_cap_feats_out = []

        for i, (image, cap_feat) in enumerate(zip(all_image, all_cap_feats)):
            ### Process Caption
            cap_ori_len = len(cap_feat)
            cap_padding_len = (-cap_ori_len) % SEQ_MULTI_OF
            # padded position ids
            cap_padded_pos_ids = self.create_coordinate_grid(
                size=(cap_ori_len + cap_padding_len, 1, 1),
                start=(1, 0, 0),
                device=device,
            ).flatten(0, 2)
            all_cap_pos_ids.append(cap_padded_pos_ids)
            # pad mask - use arange comparison for ONNX dynamic shape compatibility
            cap_total_len = cap_ori_len + cap_padding_len
            cap_indices = torch.arange(cap_total_len, dtype=torch.int64, device=device)
            all_cap_pad_mask.append(cap_indices >= cap_ori_len)
            # padded feature
            cap_padded_feat = torch.cat([cap_feat, cap_feat[-1:].repeat(cap_padding_len, 1)], dim=0)
            all_cap_feats_out.append(cap_padded_feat)

            ### Process Image
            C, F, H, W = image.size()
            all_image_size.append((F, H, W))
            F_tokens, H_tokens, W_tokens = F // pF, H // pH, W // pW

            image = image.view(C, F_tokens, pF, H_tokens, pH, W_tokens, pW)
            # "c f pf h ph w pw -> (f h w) (pf ph pw c)"
            image = image.permute(1, 3, 5, 2, 4, 6, 0).reshape(F_tokens * H_tokens * W_tokens, pF * pH * pW * C)

            image_ori_len = len(image)
            image_padding_len = (-image_ori_len) % SEQ_MULTI_OF

            image_ori_pos_ids = self.create_coordinate_grid(
                size=(F_tokens, H_tokens, W_tokens),
                start=(cap_ori_len + cap_padding_len + 1, 0, 0),
                device=device,
            ).flatten(0, 2)
            image_padded_pos_ids = torch.cat(
                [
                    image_ori_pos_ids,
                    self.create_coordinate_grid(size=(1, 1, 1), start=(0, 0, 0), device=device)
                    .flatten(0, 2)
                    .repeat(image_padding_len, 1),
                ],
                dim=0,
            )
            all_image_pos_ids.append(image_padded_pos_ids)
            # pad mask - use arange comparison for ONNX dynamic shape compatibility
            image_total_len = image_ori_len + image_padding_len
            image_indices = torch.arange(image_total_len, dtype=torch.int64, device=device)
            all_image_pad_mask.append(image_indices >= image_ori_len)
            # padded feature
            image_padded_feat = torch.cat(
                [image, image[-1:].repeat(image_padding_len, 1)],
                dim=0,
            )
            all_image_out.append(image_padded_feat if image_padding_len > 0 else image)

        return (
            all_image_out,
            all_cap_feats_out,
            all_image_size,
            all_image_pos_ids,
            all_cap_pos_ids,
            all_image_pad_mask,
            all_cap_pad_mask,
        )

    def forward(
        self,
        x: List[torch.Tensor],
        t,
        cap_feats: List[torch.Tensor],
        patch_size=2,
        f_patch_size=1,
        return_dict: bool = True,
    ):
        assert patch_size in self.all_patch_size
        assert f_patch_size in self.all_f_patch_size

        bsz = len(x)
        device = x[0].device
        t = t * self.t_scale
        t = self.t_embedder(t)

        (
            x,
            cap_feats,
            x_size,
            x_pos_ids,
            cap_pos_ids,
            x_inner_pad_mask,
            cap_inner_pad_mask,
        ) = self.patchify_and_embed(x, cap_feats, patch_size, f_patch_size)

        # x embed & refine
        x_item_seqlens = [len(_) for _ in x]
        assert all(_ % SEQ_MULTI_OF == 0 for _ in x_item_seqlens)
        x_max_item_seqlen = max(x_item_seqlens)

        x = torch.cat(x, dim=0)
        x = self.all_x_embedder[f"{patch_size}-{f_patch_size}"](x)

        # Match t_embedder output dtype to x for layerwise casting compatibility
        adaln_input = t.type_as(x)
        x[torch.cat(x_inner_pad_mask)] = self.x_pad_token
        x = list(x.split(x_item_seqlens, dim=0))
        x_freqs_cis = list(self.rope_embedder(torch.cat(x_pos_ids, dim=0)).split(x_item_seqlens, dim=0))
        # 手动实现等价于 pad_sequence(batch_first=True, padding_value=0.0)，避免 ONNX 中的 aten::pad_sequence
        x_padded = torch.zeros(
            (bsz, x_max_item_seqlen, x[0].shape[-1]), dtype=x[0].dtype, device=device
        )
        x_freqs_padded = torch.zeros(
            (bsz, x_max_item_seqlen, x_freqs_cis[0].shape[-1]),
            dtype=x_freqs_cis[0].dtype,
            device=device,
        )
        for i, seq_len in enumerate(x_item_seqlens):
            x_padded[i, :seq_len] = x[i]
            x_freqs_padded[i, :seq_len] = x_freqs_cis[i]

        x = x_padded
        x_freqs_cis = x_freqs_padded
        x_attn_mask = torch.zeros((bsz, x_max_item_seqlen), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(x_item_seqlens):
            x_attn_mask[i, :seq_len] = 1

        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for layer in self.noise_refiner:
                x = self._gradient_checkpointing_func(layer, x, x_attn_mask, x_freqs_cis, adaln_input)
        else:
            for layer in self.noise_refiner:
                x = layer(x, x_attn_mask, x_freqs_cis, adaln_input)

        # cap embed & refine
        cap_item_seqlens = [len(_) for _ in cap_feats]
        cap_max_item_seqlen = max(cap_item_seqlens)

        cap_feats = torch.cat(cap_feats, dim=0)
        cap_feats = self.cap_embedder(cap_feats)
        cap_feats[torch.cat(cap_inner_pad_mask)] = self.cap_pad_token
        cap_feats = list(cap_feats.split(cap_item_seqlens, dim=0))
        cap_freqs_cis = list(self.rope_embedder(torch.cat(cap_pos_ids, dim=0)).split(cap_item_seqlens, dim=0))
        # 与 x 相同，去掉 pad_sequence 依赖
        cap_padded = torch.zeros(
            (bsz, cap_max_item_seqlen, cap_feats[0].shape[-1]), dtype=cap_feats[0].dtype, device=device
        )
        cap_freqs_padded = torch.zeros(
            (bsz, cap_max_item_seqlen, cap_freqs_cis[0].shape[-1]),
            dtype=cap_freqs_cis[0].dtype,
            device=device,
        )
        for i, seq_len in enumerate(cap_item_seqlens):
            cap_padded[i, :seq_len] = cap_feats[i]
            cap_freqs_padded[i, :seq_len] = cap_freqs_cis[i]

        cap_feats = cap_padded
        cap_freqs_cis = cap_freqs_padded
        cap_attn_mask = torch.zeros((bsz, cap_max_item_seqlen), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(cap_item_seqlens):
            cap_attn_mask[i, :seq_len] = 1

        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for layer in self.context_refiner:
                cap_feats = self._gradient_checkpointing_func(layer, cap_feats, cap_attn_mask, cap_freqs_cis)
        else:
            for layer in self.context_refiner:
                cap_feats = layer(cap_feats, cap_attn_mask, cap_freqs_cis)

        # unified
        unified = []
        unified_freqs_cis = []
        for i in range(bsz):
            x_len = x_item_seqlens[i]
            cap_len = cap_item_seqlens[i]
            unified.append(torch.cat([x[i][:x_len], cap_feats[i][:cap_len]]))
            unified_freqs_cis.append(torch.cat([x_freqs_cis[i][:x_len], cap_freqs_cis[i][:cap_len]]))
        unified_item_seqlens = [a + b for a, b in zip(cap_item_seqlens, x_item_seqlens)]
        assert unified_item_seqlens == [len(_) for _ in unified]
        unified_max_item_seqlen = max(unified_item_seqlens)
        # 同样手动 padding，替代 pad_sequence
        unified_padded = torch.zeros(
            (bsz, unified_max_item_seqlen, unified[0].shape[-1]),
            dtype=unified[0].dtype,
            device=device,
        )
        unified_freqs_padded = torch.zeros(
            (bsz, unified_max_item_seqlen, unified_freqs_cis[0].shape[-1]),
            dtype=unified_freqs_cis[0].dtype,
            device=device,
        )
        for i, seq_len in enumerate(unified_item_seqlens):
            unified_padded[i, :seq_len] = unified[i]
            unified_freqs_padded[i, :seq_len] = unified_freqs_cis[i]

        unified = unified_padded
        unified_freqs_cis = unified_freqs_padded
        unified_attn_mask = torch.zeros((bsz, unified_max_item_seqlen), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(unified_item_seqlens):
            unified_attn_mask[i, :seq_len] = 1

        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for layer in self.layers:
                unified = self._gradient_checkpointing_func(
                    layer, unified, unified_attn_mask, unified_freqs_cis, adaln_input
                )
        else:
            for layer in self.layers:
                unified = layer(unified, unified_attn_mask, unified_freqs_cis, adaln_input)

        unified = self.all_final_layer[f"{patch_size}-{f_patch_size}"](unified, adaln_input)
        # 避免在 ONNX 导出中生成 aten.unbind 节点，使用显式下标切片实现等价行为
        bsz = unified.shape[0]
        unified_list = [unified[i] for i in range(bsz)]
        x = self.unpatchify(unified_list, x_size, patch_size, f_patch_size)

        if not return_dict:
            return (x,)

        return Transformer2DModelOutput(sample=x)

    def forward_single(
        self,
        image: torch.Tensor,
        t: torch.Tensor,
        cap_feat: torch.Tensor,
        patch_size: int = 2,
        f_patch_size: int = 1,
    ):
        """ONNX-friendly forward for batch_size=1, avoiding dynamic-shape padding.

        This method is designed for ONNX export where batch_size=1 and we want
        to avoid torch.zeros with dynamic shapes that get traced as constants.

        Args:
            image: [C, F, H, W] single image latent (not batched)
            t: [1] timestep tensor
            cap_feat: [seq, dim] single caption features (not batched)
            patch_size: spatial patch size (default 2)
            f_patch_size: frame patch size (default 1)

        Returns:
            output: [C, F, H, W] single output (not batched)
        """
        assert patch_size in self.all_patch_size
        assert f_patch_size in self.all_f_patch_size

        device = image.device
        pH = pW = patch_size
        pF = f_patch_size

        # Timestep embedding
        t_scaled = t * self.t_scale
        t_emb = self.t_embedder(t_scaled)

        # Process caption
        cap_ori_len = cap_feat.shape[0]
        cap_padding_len = (-cap_ori_len) % SEQ_MULTI_OF
        cap_total_len = cap_ori_len + cap_padding_len

        # Caption position ids
        cap_pos_ids = self.create_coordinate_grid(
            size=(cap_total_len, 1, 1),
            start=(1, 0, 0),
            device=device,
        ).flatten(0, 2)

        # Caption pad mask (dynamic, ONNX-friendly)
        cap_indices = torch.arange(cap_total_len, dtype=torch.int64, device=device)
        cap_pad_mask = cap_indices >= cap_ori_len

        # Pad caption features
        if cap_padding_len > 0:
            cap_feat_padded = torch.cat(
                [cap_feat, cap_feat[-1:].expand(cap_padding_len, -1)],
                dim=0,
            )
        else:
            cap_feat_padded = cap_feat

        # Process image
        C, F, H, W = image.shape
        F_tokens, H_tokens, W_tokens = F // pF, H // pH, W // pW

        image_tokens = image.view(C, F_tokens, pF, H_tokens, pH, W_tokens, pW)
        image_tokens = image_tokens.permute(1, 3, 5, 2, 4, 6, 0).reshape(
            F_tokens * H_tokens * W_tokens, pF * pH * pW * C
        )

        image_ori_len = image_tokens.shape[0]
        image_padding_len = (-image_ori_len) % SEQ_MULTI_OF
        image_total_len = image_ori_len + image_padding_len

        # Image position ids
        image_ori_pos_ids = self.create_coordinate_grid(
            size=(F_tokens, H_tokens, W_tokens),
            start=(cap_total_len + 1, 0, 0),
            device=device,
        ).flatten(0, 2)

        if image_padding_len > 0:
            image_padding_pos_ids = self.create_coordinate_grid(
                size=(1, 1, 1),
                start=(0, 0, 0),
                device=device,
            ).flatten(0, 2).expand(image_padding_len, -1)
            image_pos_ids = torch.cat([image_ori_pos_ids, image_padding_pos_ids], dim=0)
        else:
            image_pos_ids = image_ori_pos_ids

        # Image pad mask (dynamic, ONNX-friendly)
        image_indices = torch.arange(image_total_len, dtype=torch.int64, device=device)
        image_pad_mask = image_indices >= image_ori_len

        # Pad image tokens
        if image_padding_len > 0:
            image_tokens_padded = torch.cat(
                [image_tokens, image_tokens[-1:].expand(image_padding_len, -1)],
                dim=0,
            )
        else:
            image_tokens_padded = image_tokens

        # Embed image tokens
        x = self.all_x_embedder[f"{patch_size}-{f_patch_size}"](image_tokens_padded)

        # Apply pad token using torch.where (ONNX-friendly, avoids NonZero+ScatterND)
        adaln_input = t_emb.type_as(x)
        x = torch.where(image_pad_mask.unsqueeze(-1), self.x_pad_token, x)

        # Compute RoPE for image
        x_freqs_cis = self.rope_embedder(image_pos_ids)

        # Add batch dimension for transformer layers: [seq, dim] -> [1, seq, dim]
        x = x.unsqueeze(0)
        x_freqs_cis = x_freqs_cis.unsqueeze(0)

        # Attention mask for image (all valid positions)
        x_attn_mask = ~image_pad_mask.unsqueeze(0)  # [1, seq]

        # Noise refiner
        for layer in self.noise_refiner:
            x = layer(x, x_attn_mask, x_freqs_cis, adaln_input)

        # Embed caption
        cap_feat_emb = self.cap_embedder(cap_feat_padded)
        # Apply pad token using torch.where (ONNX-friendly, avoids NonZero+ScatterND)
        cap_feat_emb = torch.where(cap_pad_mask.unsqueeze(-1), self.cap_pad_token, cap_feat_emb)

        # Compute RoPE for caption
        cap_freqs_cis = self.rope_embedder(cap_pos_ids)

        # Add batch dimension
        cap_feat_emb = cap_feat_emb.unsqueeze(0)
        cap_freqs_cis = cap_freqs_cis.unsqueeze(0)

        # Attention mask for caption
        cap_attn_mask = ~cap_pad_mask.unsqueeze(0)  # [1, seq]

        # Context refiner
        for layer in self.context_refiner:
            cap_feat_emb = layer(cap_feat_emb, cap_attn_mask, cap_freqs_cis)

        # Unified sequence: [image, caption]
        # Remove batch dim, concat, add back
        x_seq = x[0, :image_ori_len]  # [image_ori_len, dim]
        cap_seq = cap_feat_emb[0, :cap_ori_len]  # [cap_ori_len, dim]
        unified = torch.cat([x_seq, cap_seq], dim=0)  # [total, dim]

        x_freqs_seq = x_freqs_cis[0, :image_ori_len]
        cap_freqs_seq = cap_freqs_cis[0, :cap_ori_len]
        unified_freqs_cis = torch.cat([x_freqs_seq, cap_freqs_seq], dim=0)

        # Pad unified to multiple of SEQ_MULTI_OF
        unified_ori_len = unified.shape[0]
        unified_padding_len = (-unified_ori_len) % SEQ_MULTI_OF
        unified_total_len = unified_ori_len + unified_padding_len

        if unified_padding_len > 0:
            unified = torch.cat(
                [unified, unified[-1:].expand(unified_padding_len, -1)],
                dim=0,
            )
            unified_freqs_cis = torch.cat(
                [unified_freqs_cis, unified_freqs_cis[-1:].expand(unified_padding_len, -1)],
                dim=0,
            )

        # Add batch dimension
        unified = unified.unsqueeze(0)
        unified_freqs_cis = unified_freqs_cis.unsqueeze(0)

        # Unified attention mask (dynamic, ONNX-friendly)
        unified_indices = torch.arange(unified_total_len, dtype=torch.int64, device=device)
        unified_attn_mask = (unified_indices < unified_ori_len).unsqueeze(0)  # [1, seq]

        # Main transformer layers
        for layer in self.layers:
            unified = layer(unified, unified_attn_mask, unified_freqs_cis, adaln_input)

        # Final layer
        unified = self.all_final_layer[f"{patch_size}-{f_patch_size}"](unified, adaln_input)

        # Extract image output (first image_ori_len tokens)
        output_tokens = unified[0, :image_ori_len]  # [image_ori_len, out_dim]

        # Unpatchify
        output = (
            output_tokens
            .view(F_tokens, H_tokens, W_tokens, pF, pH, pW, self.out_channels)
            .permute(6, 0, 3, 1, 4, 2, 5)
            .reshape(self.out_channels, F, H, W)
        )

        return output
