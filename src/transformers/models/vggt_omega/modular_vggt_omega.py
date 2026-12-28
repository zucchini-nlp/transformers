# Copyright 2026 the HuggingFace Team. All rights reserved.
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
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from torchvision.transforms.v2 import functional as tvF

from ... import initialization as init
from ...activations import ACT2FN
from ...configuration_utils import PreTrainedConfig
from ...image_processing_backends import TorchvisionBackend
from ...image_processing_utils import BatchFeature
from ...image_transforms import group_images_by_shape, reorder_images
from ...image_utils import (
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    ImageInput,
    PILImageResampling,
    SizeDict,
)
from ...masking_utils import create_bidirectional_mask
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import ImagesKwargs, Unpack
from ...utils import TensorType, TransformersKwargs, auto_docstring
from ...utils.generic import can_return_tuple
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..auto import AutoModel
from ..dinov3_vit.configuration_dinov3_vit import DINOv3ViTConfig
from ..dinov3_vit.modeling_dinov3_vit import (
    DINOv3ViTAttention,
    DINOv3ViTEmbeddings,
    DINOv3ViTLayerScale,
    DINOv3ViTModel,
)


class VggtOmegaImageProcessorKwargs(ImagesKwargs, total=False):
    r"""
    patch_size (`int`, *optional*, defaults to 16):
        The spatial patch size of the vision encoder.
    resize_mode (`str`, *optional*, defaults to `'balanced'`):
        Resizing mode, if `balanced` total token count is kept close to
        `size['longest_edge']**2` and if `max_size` the longest side is resized
        to `size['longest_edge']`.
    """

    patch_size: int
    resize_mode: str


def balanced_target_shape(aspect_ratio, image_resolution, patch_size):
    token_number = (image_resolution // patch_size) ** 2
    w_patches = np.sqrt(token_number / aspect_ratio)
    h_patches = token_number / w_patches
    w_patches = max(1, int(np.round(w_patches)))
    h_patches = max(1, int(np.round(h_patches)))
    return h_patches * patch_size, w_patches * patch_size


def max_size_target_shape(aspect_ratio, image_resolution, patch_size):
    if aspect_ratio >= 1.0:
        height = image_resolution
        width = max(patch_size, int(np.round(float(image_resolution / aspect_ratio) / patch_size)) * patch_size)
    else:
        width = image_resolution
        height = max(patch_size, int(np.round(float(image_resolution * aspect_ratio) / patch_size)) * patch_size)
    return height, width


@auto_docstring
class VggtOmegaImageProcessor(TorchvisionBackend):
    do_center_crop = True
    do_resize = True
    resample = PILImageResampling.BICUBIC
    size = {"longest_edge": 512}
    do_rescale = True
    do_normalize = True
    do_pad = True
    image_mean = IMAGENET_DEFAULT_MEAN
    image_std = IMAGENET_DEFAULT_STD
    do_convert_rgb = True
    patch_size = 16
    resize_mode = "balanced"
    valid_kwargs = VggtOmegaImageProcessorKwargs

    def __init__(self, **kwargs: Unpack[VggtOmegaImageProcessorKwargs]):
        super().__init__(**kwargs)

    def _validate_preprocess_kwargs(self, do_center_crop: bool | None = None, **kwargs):
        # do not pass `do_center_crop` since cropping is dynamic and requires no `crop_sizde`
        super()._validate_preprocess_kwargs(**kwargs)

    def crop_to_supported_aspect_ratio(self, images: torch.Tensor, min_aspect_ratio=0.5, max_aspect_ratio=2.0):
        height, width = images.shape[-2:]
        aspect_ratio = height / max(width, 1)

        if aspect_ratio < min_aspect_ratio:  # too wide
            crop_width = min(width, max(1, round(height / min_aspect_ratio)))
            left = (width - crop_width) // 2
            images = images[..., :, left : left + crop_width]
        elif aspect_ratio > max_aspect_ratio:  # too tall
            crop_height = min(height, max(1, round(width * max_aspect_ratio)))
            top = (height - crop_height) // 2
            images = images[..., top : top + crop_height, :]

        return images

    @auto_docstring
    def preprocess(
        self,
        images: ImageInput,
        **kwargs: Unpack[VggtOmegaImageProcessorKwargs],
    ) -> BatchFeature:
        return super().preprocess(images, **kwargs)

    def resize(
        self,
        images: "torch.Tensor",
        size: SizeDict,
        resample: "PILImageResampling | tvF.InterpolationMode | int | None",
        patch_size: int,
        resize_mode: str,
        **kwargs,
    ) -> "torch.Tensor":
        height, width = images.shape[-2:]
        aspect_ratio = height / max(width, 1)

        if resize_mode == "balanced":
            resized_height, resized_width = balanced_target_shape(aspect_ratio, size["longest_edge"], patch_size)
        elif resize_mode == "max_size":
            resized_height, resized_width = max_size_target_shape(aspect_ratio, size["longest_edge"], patch_size)

        return super().resize(
            image=images,
            size=SizeDict(height=resized_height, width=resized_width),
            resample=resample,
        )

    def _preprocess(
        self,
        images: list["torch.Tensor"],
        do_resize: bool,
        size: SizeDict,
        resample: "PILImageResampling | tvF.InterpolationMode | int | None",
        do_center_crop: bool,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        do_pad: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        patch_size: int,
        resize_mode: str,
        disable_grouping: bool | None,
        return_tensors: str | TensorType | None,
        **kwargs,
    ) -> BatchFeature:
        grouped_images, grouped_images_index = group_images_by_shape(images, disable_grouping=disable_grouping)
        resized_images_grouped = {}
        for shape, stacked_images in grouped_images.items():
            if do_center_crop:
                stacked_images = self.crop_to_supported_aspect_ratio(stacked_images)
            if do_resize:
                stacked_images = self.resize(
                    images=stacked_images,
                    size=size,
                    resample=resample,
                    patch_size=patch_size,
                    resize_mode=resize_mode,
                )
            resized_images_grouped[shape] = stacked_images
        resized_images = reorder_images(resized_images_grouped, grouped_images_index)

        grouped_images, grouped_images_index = group_images_by_shape(resized_images, disable_grouping=disable_grouping)
        processed_images_grouped = {}
        for shape, stacked_images in grouped_images.items():
            stacked_images = self.rescale_and_normalize(
                stacked_images, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )
            processed_images_grouped[shape] = stacked_images

        processed_images = reorder_images(processed_images_grouped, grouped_images_index)
        image_sizes = [list(image.shape[-2:]) for image in processed_images]
        if do_pad:
            # TODO: patcify and return real image sizes for batch processing
            processed_images = self.pad(processed_images, fill_value=1.0, disable_grouping=disable_grouping)
            processed_images = torch.stack(processed_images, dim=0)

        return BatchFeature(
            data={"pixel_values": processed_images, "image_sizes": image_sizes}, tensor_type=return_tensors
        )


@auto_docstring(checkpoint="facebook/vggt_omega-base")
@strict
class VggtOmegaDinoConfig(DINOv3ViTConfig):
    model_type = "vggt_omega_dino"
    default_theta = 100.0

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_register_tokens: int = 4
    layerscale_value: float = 1e-5
    key_bias: bool = True
    rope_parameters: dict | None = None
    rope_theta = AttributeError()


@auto_docstring(checkpoint="facebook/vggt_omega-base")
@strict
class VggtOmegaCameraHeadConfig(PreTrainedConfig):
    model_type = "vggt_omega_camera_head"

    hidden_size: int = 2048
    num_attention_heads: int = 16
    num_hidden_layers: int = 4
    mlp_ratio: float = 4.0
    use_qk_norm: bool = False
    attention_dropout: float | int = 0.0
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    layerscale_value: float = 1e-5


@auto_docstring(checkpoint="facebook/vggt_omega-base")
@strict
class VggtOmegaDenseHeadConfig(PreTrainedConfig):
    model_type = "vggt_omega_dense_head"

    patch_size: int = 16
    hidden_size: int = 2048
    num_attention_heads: int = 16
    num_hidden_layers: int = 4
    mlp_ratio: float = 4.0
    use_qk_norm: bool = False
    attention_dropout: float | int = 0.0
    hidden_act: str = "gelu"
    fusion_hidden_size: int = 256
    out_channels: list[int] | None = None
    layer_norm_eps: float = 1e-5
    pos_embed_ratio: float = 0.1
    frames_chunk_size: int = 8
    initializer_range: float = 0.02
    layerscale_value: float | None = None
    theta: float = 100.0  # FIXME

    def __post_init__(self, **kwargs):
        self.out_channels = self.out_channels or [256, 512, 1024, 1024]
        super().__post_init__(**kwargs)


@auto_docstring(checkpoint="facebook/vggt_omega-base")
@strict
class VggtOmegaConfig(PreTrainedConfig):
    r"""
    layerscale_value (`float`, *optional*, defaults to 1.0):
        Initial value to use for layer scale.

    Example:

    ```python
    >>> from transformers import VggtOmegaConfig, VggtOmegaModel

    >>> # Initializing a VggtOmega vggt_omega-base style configuration
    >>> configuration = VggtOmegaConfig()

    >>> # Initializing a model (with random weights) from the vggt_omega-base style configuration
    >>> model = VggtOmegaModel(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "vggt_omega"
    sub_configs_defaults = {
        "backbone_config": VggtOmegaDinoConfig,
        "camera_head_config": VggtOmegaCameraHeadConfig,
        "dense_head_config": VggtOmegaDenseHeadConfig,
    }

    default_theta = 100.0
    default_rope_type = "axial"

    backbone_config: PreTrainedConfig | dict | None = None
    camera_head_config: PreTrainedConfig | dict | None = None
    dense_head_config: PreTrainedConfig | dict | None = None
    num_register_tokens: int = 16
    hidden_size: int = 1024
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    hidden_act: str = "gelu"
    mlp_ratio: float = 4.0
    use_qk_norm: bool = True
    attention_dropout: float | int = 0.0
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-5
    layerscale_value: float = 1e-5
    layer_types: list[str] | None = None
    rope_parameters: dict | None = None
    out_indices: list[int] | None = None

    def __post_init__(self, **kwargs):
        self.layer_types = ["global_attention"] * self.num_hidden_layers
        for idx in [2, 6, 9, 14, 20]:
            self.layer_types[idx] = "register_attention"
        self.out_indices = self.out_indices or [4, 11, 17, 23]
        super().__post_init__(**kwargs)

    def validate_layer_type(self):
        """Check that `mlp_layer_types` and `layer_types` is correctly defined."""
        if self.layer_types is None:
            return

        allowed_types = ["register_attention", "global_attention"]
        if not all(layer_type in allowed_types for layer_type in self.layer_types):
            raise ValueError(f"The `layer_types` entries must be in {allowed_types} but got {self.layer_types}")
        elif self.num_hidden_layers is not None and self.num_hidden_layers != len(self.layer_types):
            raise ValueError(
                f"`num_hidden_layers` ({self.num_hidden_layers}) must be equal to the number of `self.layer_types` "
                f"({len(self.layer_types)})"
            )


@auto_docstring
@dataclass
class VggtOmegaModelOutput(BaseModelOutput):
    frame_hidden_states: list[torch.Tensor] | None = None


@auto_docstring
@dataclass
class VggtOmegaModelOutputForDepthPrediction(BaseModelOutput):
    camera_and_register_tokens: torch.Tensor | None = None
    pose_encodings: torch.Tensor | None = None
    depth: torch.Tensor | None = None
    depth_conf: torch.Tensor | None = None


class VggtOmegaDinoRotaryEmbedding(nn.Module):
    """
    Simple axial 2D rope with same freqs used for H and W grids. The freqs are
    pre-computed using `head-dim//4` which is later used to concat H and W positions.
    The final angles rotate over the whole head dim, no partial rotation involved.
    """

    def __init__(self, config: VggtOmegaDinoConfig):
        super().__init__()
        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_axial_rope_parameters
        if self.rope_type != "axial":
            raise ValueError(f"{self.__class__.__name__} supports only axial rope, but requested {self.rope_type}")
        inv_freq, self.attention_scaling = rope_init_fn(self.config)

        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_axial_rope_parameters(config: VggtOmegaDinoConfig, **kwargs) -> tuple[torch.Tensor, float]:
        """
        Computes the inverse frequencies according to the axial RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        spatial_dim = dim // 2

        attention_factor = 1.0  # Unused in this type of RoPE
        inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
        return inv_freq, attention_factor

    def forward(self, x, position_ids):
        # position_ids: (N, 2) — column 0 = h coords, column 1 = w coords
        freqs = 2 * math.pi * position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling

        cos = self.recomposition_frequencies(cos)
        sin = self.recomposition_frequencies(sin)
        return cos, sin

    def recomposition_frequencies(self, freq):
        """
        Recompose the frequencies into the final spatial layout used per each grid.
        """
        freq = freq.flatten(1)
        return torch.cat([freq, freq], dim=-1)


class VggtOmegaDinoLinearMaskedBias(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        out_features = self.out_features
        if self.bias is not None:
            bias_mask = torch.ones_like(self.bias)
            bias_mask[out_features // 3 : 2 * out_features // 3].fill_(0)
            self.bias_mask = nn.Buffer(bias_mask, persistent=True)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        masked_bias = None
        if self.bias is not None:
            masked_bias = self.bias * self.bias_mask.to(self.bias.dtype)
        return torch.nn.functional.linear(input, self.weight, masked_bias)


class VggtOmegaDinoAttention(DINOv3ViTAttention):
    def __init__(self, config: VggtOmegaDinoConfig):
        super().__init__()
        self.k_proj = VggtOmegaDinoLinearMaskedBias(self.embed_dim, self.embed_dim, bias=config.key_bias)
        self.v_proj = VggtOmegaDinoLinearMaskedBias(self.embed_dim, self.embed_dim, bias=config.value_bias)
        self.q_proj = VggtOmegaDinoLinearMaskedBias(self.embed_dim, self.embed_dim, bias=config.query_bias)


class VggtOmegaDinoLayerScale(DINOv3ViTLayerScale):
    pass


class VggtOmegaDinoEmbeddings(DINOv3ViTEmbeddings):
    def __init__(self, config: VggtOmegaDinoConfig):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, config.hidden_size))


class VggtOmegaDinoPreTrainedModel(PreTrainedModel):
    def _init_weights(self, module) -> None:
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            init.trunc_normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, VggtOmegaDinoEmbeddings):
            init.trunc_normal_(module.cls_token, mean=0.0, std=self.config.initializer_range)
            if module.config.num_register_tokens > 0:
                init.trunc_normal_(module.register_tokens, mean=0.0, std=self.config.initializer_range)
            init.zeros_(module.mask_token)
        elif isinstance(module, VggtOmegaDinoLayerScale):
            init.constant_(module.lambda1, self.config.layerscale_value)


class VggtOmegaDinoModel(DINOv3ViTModel):
    def precompute_positions(self, height, width):
        patch_height, patch_width = (
            self.config.patch_size
            if isinstance(self.config.patch_size, Iterable)
            else (self.config.patch_size, self.config.patch_size)
        )

        height, width = height // patch_height, width // patch_width

        hpos_ids, wpos_ids = torch.meshgrid(
            torch.arange(height),
            torch.arange(width),
            indexing="ij",
        )
        position_ids = torch.stack([hpos_ids.flatten(), wpos_ids.flatten()], dim=-1)
        position_ids = 2 * (position_ids.float() + 0.5) / max(height, width) - 1
        return position_ids

    def forward(
        self,
        pixel_values: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        height, width = pixel_values.shape[2:]
        pixel_values = pixel_values.to(self.embeddings.patch_embeddings.weight.dtype)
        hidden_states = self.embeddings(pixel_values)
        position_ids = self.precompute_positions(height, width).to(device=hidden_states.device)
        position_embeddings = self.rotary_emb(pixel_values, position_ids)

        encoder_outputs: BaseModelOutput = self.model(hidden_states, position_embeddings=position_embeddings, **kwargs)
        sequence_output = self.norm(encoder_outputs.last_hidden_state)
        pooled_output = sequence_output[:, 0, :]
        return BaseModelOutputWithPooling(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


class VggtOmegaRotaryEmbedding(nn.Module):
    """
    Simple axial 2D rope with same freqs used for H and W grids. The freqs are
    pre-computed using `head-dim//4` which is later used to concat H and W positions.
    The final angles rotate over the whole head dim, no partial rotation involved.
    """

    def __init__(self, config: VggtOmegaConfig):
        super().__init__()
        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_axial_rope_parameters
        if self.rope_type != "axial":
            raise ValueError(f"{self.__class__.__name__} supports only axial rope, but requested {self.rope_type}")
        inv_freq, self.attention_scaling = rope_init_fn(self.config)

        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_axial_rope_parameters(config: VggtOmegaConfig, **kwargs) -> tuple[torch.Tensor, float]:
        """
        Computes the inverse frequencies according to the axial RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        spatial_dim = dim // 2

        attention_factor = 1.0  # Unused in this type of RoPE
        inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
        return inv_freq, attention_factor

    def forward(self, x, position_ids):
        # position_ids: (N, 2) — column 0 = h coords, column 1 = w coords
        freqs = 2 * math.pi * position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling

        cos = self.recomposition_frequencies(cos)
        sin = self.recomposition_frequencies(sin)
        return cos, sin

    def recomposition_frequencies(self, freq):
        """
        Recompose the frequencies into the final spatial layout used per each grid.
        """
        freq = freq.flatten(1)
        return torch.cat([freq, freq], dim=-1)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = q.dtype
    q, k = q.float(), k.float()

    # Keep the prefix camera/register tokens unrotated
    rotary_len = cos.shape[0]
    q_prefix, q_rot = q[..., :-rotary_len, :], q[..., -rotary_len:, :]
    k_prefix, k_rot = k[..., :-rotary_len, :], k[..., -rotary_len:, :]
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    # Concatenate back to full shape
    q_embed = torch.cat([q_prefix, q_embed], dim=-2)
    k_embed = torch.cat([k_prefix, k_embed], dim=-2)
    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


class VggtOmegaLinearMaskedBias(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        out_features = self.out_features
        if self.bias is not None:
            bias_mask = torch.ones_like(self.bias)
            bias_mask[out_features // 3 : 2 * out_features // 3].fill_(0)
            self.bias_mask = nn.Buffer(bias_mask, persistent=True)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        masked_bias = None
        if self.bias is not None:
            masked_bias = self.bias * self.bias_mask.to(self.bias.dtype)
        return torch.nn.functional.linear(input, self.weight, masked_bias)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float | None = None,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    if scaling is None:
        scaling = query.size(-1) ** -0.5

    # Take the dot product between "query" and "key" to get the raw attention scores.
    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling

    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)

    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class VggtOmegaAttention(nn.Module):
    def __init__(self, config: VggtOmegaConfig):
        super().__init__()
        self.config = config
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.attention_dropout = config.attention_dropout
        self.scaling = self.head_dim**-0.5
        self.is_causal = False

        self.q_proj = VggtOmegaLinearMaskedBias(config.hidden_size, config.num_attention_heads * self.head_dim)
        self.k_proj = VggtOmegaLinearMaskedBias(config.hidden_size, config.num_attention_heads * self.head_dim)
        self.v_proj = VggtOmegaLinearMaskedBias(config.hidden_size, config.num_attention_heads * self.head_dim)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size)
        if config.use_qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim, eps=config.layer_norm_eps)
            self.k_norm = nn.LayerNorm(self.head_dim, eps=config.layer_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        if self.config.use_qk_norm:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights


class VggtOmegaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.activation_fn = ACT2FN[config.hidden_act]
        # the hidden size comes from mlp_ratio; the config has no intermediate_size
        self.fc1 = nn.Linear(config.hidden_size, int(config.hidden_size * config.mlp_ratio))
        self.fc2 = nn.Linear(int(config.hidden_size * config.mlp_ratio), config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)

        return hidden_states


class VggtOmegaCameraMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.activation_fn = ACT2FN[config.hidden_act]
        self.fc1 = nn.Linear(config.hidden_size, config.hidden_size // 2)
        self.fc2 = nn.Linear(config.hidden_size // 2, 9)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)

        return hidden_states


class VggtOmegaEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: VggtOmegaConfig):
        super().__init__()
        self.self_attn = VggtOmegaAttention(config)
        self.mlp = VggtOmegaMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size)
        if config.layerscale_value is not None:
            self.lambda_1 = nn.Parameter(torch.full((config.hidden_size,), config.layerscale_value))
            self.lambda_2 = nn.Parameter(torch.full((config.hidden_size,), config.layerscale_value))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_output, _ = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = self.lambda_1 * attn_output + residual

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.lambda_2 * hidden_states + residual
        return hidden_states


class VggtOmegaAlternatingEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: VggtOmegaConfig, layer_idx: int):
        super().__init__()
        self.attention_type = config.layer_types[layer_idx]
        self.patch_token_start = config.num_register_tokens + 1
        self.self_attn = VggtOmegaAttention(config)
        self.mlp = VggtOmegaMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size)
        self.lambda_1 = nn.Parameter(torch.full((config.hidden_size,), config.layerscale_value))
        self.lambda_2 = nn.Parameter(torch.full((config.hidden_size,), config.layerscale_value))

    def get_camera_and_patch_token(self, hidden_states: torch.Tensor):
        batch_size, num_frames, num_tokens, embed_dim = hidden_states.shape
        if self.attention_type == "global_attention":
            hidden_states = hidden_states.view(batch_size, num_frames * num_tokens, embed_dim)
            patch_states = None
        else:
            patch_states = hidden_states[:, :, self.patch_token_start :].reshape(
                batch_size,
                num_frames,
                num_tokens - self.patch_token_start,
                embed_dim,
            )
            hidden_states = hidden_states[:, :, : self.patch_token_start].reshape(
                batch_size,
                num_frames * self.patch_token_start,
                embed_dim,
            )
        return hidden_states, patch_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        batch_size, num_frames, num_tokens, embed_dim = hidden_states.shape
        hidden_states, patch_states = self.get_camera_and_patch_token(hidden_states)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_output, _ = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            **kwargs,
        )
        hidden_states = self.lambda_1 * attn_output + residual

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.lambda_2 * hidden_states + residual

        if self.attention_type == "register_attention":
            hidden_states = hidden_states.view(
                batch_size,
                num_frames,
                self.patch_token_start,
                embed_dim,
            )
            hidden_states = torch.cat([hidden_states, patch_states], dim=-2)

        hidden_states = hidden_states.reshape(batch_size * num_frames, num_tokens, embed_dim)
        return hidden_states


@auto_docstring
class VggtOmegaPreTrainedModel(PreTrainedModel):
    config: VggtOmegaConfig
    base_model_prefix = "model"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    supports_gradient_checkpointing = True
    _no_split_modules = ["VggtOmegaEncoderLayer"]
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _can_compile_fullgraph = True
    _can_record_outputs = {
        "frame_hidden_states": VggtOmegaEncoderLayer,
        "hidden_states": OutputRecorder(VggtOmegaAlternatingEncoderLayer, index=0),
        "attentions": VggtOmegaAttention,
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, VggtOmegaModel):
            camera_token = torch.empty(1, 2, 1, module.config.hidden_size)
            register_token = torch.empty(1, 2, module.config.num_register_tokens, module.config.hidden_size)
            init.copy_(module.camera_token, camera_token)
            init.copy_(module.register_token, register_token)
        if isinstance(module, VggtOmegaPositionEmbedding):
            for dim in module.config.out_channels:
                inv_freq = module.compute_inv_freq(dim, module.config.theta)
                init.copy_(getattr(module, f"inv_freq_{dim}"), inv_freq)


@auto_docstring
class VggtOmegaModel(VggtOmegaPreTrainedModel):
    def __init__(self, config: VggtOmegaConfig):
        super().__init__(config)
        self.config = config
        self.patch_size = self.config.backbone_config.patch_size
        self.backbone = VggtOmegaDinoModel(config.backbone_config)
        self.intraframe_layers = nn.ModuleList(
            [VggtOmegaEncoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.interframe_layers = nn.ModuleList(
            [VggtOmegaAlternatingEncoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )

        self.rotary_emb = VggtOmegaRotaryEmbedding(config)
        self.camera_token = nn.Parameter(torch.empty(1, 2, 1, config.hidden_size))
        self.register_token = nn.Parameter(torch.empty(1, 2, config.num_register_tokens, config.hidden_size))
        self.post_init()

    @staticmethod
    def precompute_positions(H, W):
        hpos_ids, wpos_ids = torch.meshgrid(
            torch.arange(H),
            torch.arange(W),
            indexing="ij",
        )
        position_ids = torch.stack([hpos_ids.flatten(), wpos_ids.flatten()], dim=-1)
        position_ids = 2 * (position_ids.float() + 0.5) / max(H, W) - 1
        return position_ids

    @staticmethod
    def expand_and_flatten(token_tensor: torch.Tensor, batch_size: int, num_frames: int) -> torch.Tensor:
        first_frame_token = token_tensor[:, 0:1].expand(batch_size, 1, *token_tensor.shape[2:])
        other_frame_tokens = token_tensor[:, 1:].expand(batch_size, num_frames - 1, *token_tensor.shape[2:])
        tokens = torch.cat([first_frame_token, other_frame_tokens], dim=1)
        return tokens.view(batch_size * num_frames, *tokens.shape[2:])

    @capture_outputs
    @auto_docstring
    def forward(
        self,
        pixel_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> VggtOmegaModelOutput:
        batch_size, num_frames, num_channels, height, width = pixel_values.shape
        pixel_values = pixel_values.view(batch_size * num_frames, num_channels, height, width)

        camera_token = self.expand_and_flatten(self.camera_token, batch_size, num_frames)
        register_token = self.expand_and_flatten(self.register_token, batch_size, num_frames)

        # TODO: call the `BackboneModel` to handle it internally
        hidden_states = self.backbone(pixel_values).last_hidden_state[
            :, self.config.backbone_config.num_register_tokens + 1 :
        ]
        hidden_states = torch.cat([camera_token, register_token, hidden_states], dim=1)
        _, num_tokens, embed_dim = hidden_states.shape
        position_ids = self.precompute_positions(height // self.patch_size, width // self.patch_size).to(
            hidden_states.device
        )

        attention_mask = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
        )
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        for idx in range(self.config.num_hidden_layers):
            hidden_states = self.intraframe_layers[idx](
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = hidden_states.view(batch_size, num_frames, num_tokens, embed_dim)
            hidden_states = self.interframe_layers[idx](
                hidden_states,
                attention_mask=attention_mask,
                **kwargs,
            )
        return VggtOmegaModelOutput(last_hidden_state=hidden_states)


class VggtOmegaCameraHead(VggtOmegaPreTrainedModel):
    config: VggtOmegaCameraHeadConfig

    def __init__(self, config: VggtOmegaCameraHeadConfig):
        super().__init__(config)
        self.token_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.trunks = nn.ModuleList([VggtOmegaEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.trunk_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.camera_branch = VggtOmegaCameraMLP(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, seq_len, _ = hidden_states.shape
        hidden_states = self.token_norm(hidden_states)
        hidden_states = hidden_states.reshape(batch_size, num_frames * seq_len, -1)
        for trunk in self.trunks:
            hidden_states = trunk(hidden_states)

        hidden_states = hidden_states.reshape(batch_size, num_frames, seq_len, -1)
        camera_tokens = self.trunk_norm(hidden_states[:, :, 0])
        camera_tokens = self.camera_branch(camera_tokens)

        fov = torch.nn.functional.relu(camera_tokens[..., 7:]) + 0.01
        return torch.cat([camera_tokens[..., :7], fov], dim=-1)


class VggtOmegaPositionEmbedding(nn.Module):
    """
    2D sin-cos embedding of `(row, col)` patch positions. Uses the axial
    rope frequencies laid out as [sin | cos].
    """

    def __init__(self, config: VggtOmegaDenseHeadConfig):
        super().__init__()
        self.config = config
        for dim in config.out_channels:
            inv_freq = self.compute_inv_freq(dim, config.theta)
            setattr(self, f"inv_freq_{dim}", nn.Buffer(inv_freq, persistent=False))

    @staticmethod
    def compute_inv_freq(out_channels: int, theta: float) -> torch.Tensor:
        spatial_dim = out_channels // 2
        return 1.0 / (theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))

    def forward(self, hiden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        # (..., 2, embed_dim // 4): the same frequencies for rows (index 0) and columns (index 1)
        dim = hiden_states.shape[1]
        inv_freq = getattr(self, f"inv_freq_{dim}").to(device=hiden_states.device, dtype=torch.float)
        freqs = position_ids[..., None].float() * inv_freq
        cos, sin = freqs.cos(), freqs.sin()
        pos_embeds = torch.cat([sin, cos], dim=-1).flatten(-2) * self.config.pos_embed_ratio
        return hiden_states + pos_embeds.permute(2, 0, 1)


def get_normalized_vision_position_ids(
    height: int, width: int, aspect_ratio: float, dtype=None, device=None
) -> torch.Tensor:
    """
    Create a normalized UV grid of shape (width, height, 2).

    The grid spans horizontally and vertically according to an aspect ratio,
    ensuring the top-left corner is at (-x_span, -y_span) and the bottom-right
    corner is at (x_span, y_span), normalized by the diagonal of the plane.
    """
    # Compute normalized spans for X and Y
    diag_factor = (aspect_ratio**2 + 1.0) ** 0.5
    span_x = aspect_ratio / diag_factor
    span_y = 1.0 / diag_factor

    # Establish the linspace boundaries
    left_x = -span_x * (width - 1) / width
    right_x = span_x * (width - 1) / width
    top_y = -span_y * (height - 1) / height
    bottom_y = span_y * (height - 1) / height

    x_coords = torch.linspace(left_x, right_x, steps=width, dtype=dtype, device=device)
    y_coords = torch.linspace(top_y, bottom_y, steps=height, dtype=dtype, device=device)
    hpos_ids, wpos_ids = torch.meshgrid(x_coords, y_coords, indexing="xy")
    position_ids = torch.stack((hpos_ids, wpos_ids), dim=-1)

    return position_ids


class VggtOmegaResidualConvolution(nn.Module):
    def __init__(self, config: VggtOmegaDenseHeadConfig):
        super().__init__()
        self.conv1 = nn.Conv2d(config.fusion_hidden_size, config.fusion_hidden_size, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(config.fusion_hidden_size, config.fusion_hidden_size, kernel_size=3, padding=1)
        self.activation = ACT2FN["relu"]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.activation(hidden_states)
        hidden_states = self.conv1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.conv2(hidden_states)
        return hidden_states + residual


class VggtOmegaFeatureFusion(nn.Module):
    def __init__(self, config: VggtOmegaDenseHeadConfig, has_residual: bool = True):
        super().__init__()
        fusion_hidden_size = config.fusion_hidden_size
        self.out_conv = nn.Conv2d(fusion_hidden_size, fusion_hidden_size, kernel_size=1)
        self.residual_conv_2 = VggtOmegaResidualConvolution(config)
        self.has_residual = has_residual
        if has_residual:
            self.residual_conv_1 = VggtOmegaResidualConvolution(config)

    def forward(
        self, hidden_states: torch.Tensor, size: tuple[int, int], residual: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.has_residual:
            hidden_states = hidden_states + self.residual_conv_1(residual)

        hidden_states = self.residual_conv_2(hidden_states)
        if tuple(hidden_states.shape[-2:]) != size:
            hidden_states = torch.nn.functional.interpolate(
                hidden_states, size=size, mode="bilinear", align_corners=True
            )

        return self.out_conv(hidden_states)


class VggtOmegaDenseHead(VggtOmegaPreTrainedModel):
    config: VggtOmegaDenseHeadConfig

    def __init__(self, config: VggtOmegaDenseHeadConfig):
        super().__init__(config)
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.pos_embeddings = VggtOmegaPositionEmbedding(config)
        self.projections = nn.ModuleList(
            [
                nn.Conv2d(in_channels=config.hidden_size, out_channels=out_chan, kernel_size=1)
                for out_chan in config.out_channels
            ]
        )
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(
                    in_channels=config.out_channels[0],
                    out_channels=config.out_channels[0],
                    kernel_size=4,
                    stride=4,
                ),
                nn.ConvTranspose2d(
                    in_channels=config.out_channels[1],
                    out_channels=config.out_channels[1],
                    kernel_size=2,
                    stride=2,
                ),
                nn.Identity(),
                nn.Conv2d(
                    in_channels=config.out_channels[3],
                    out_channels=config.out_channels[3],
                    kernel_size=3,
                    stride=2,
                    padding=1,
                ),
            ]
        )

        self.scratch_layers = nn.ModuleList(
            [
                nn.Conv2d(config.out_channels[0], config.fusion_hidden_size, kernel_size=3, padding=1, bias=False),
                nn.Conv2d(config.out_channels[1], config.fusion_hidden_size, kernel_size=3, padding=1, bias=False),
                nn.Conv2d(config.out_channels[2], config.fusion_hidden_size, kernel_size=3, padding=1, bias=False),
                nn.Conv2d(config.out_channels[3], config.fusion_hidden_size, kernel_size=3, padding=1, bias=False),
            ]
        )
        self.refine_layers = nn.ModuleList(
            [
                VggtOmegaFeatureFusion(config),
                VggtOmegaFeatureFusion(config),
                VggtOmegaFeatureFusion(config),
                VggtOmegaFeatureFusion(config, has_residual=False),
            ]
        )

        self.final_shuffle_factor = config.patch_size // 4
        self.depth_proj = nn.Conv2d(config.fusion_hidden_size, self.final_shuffle_factor**2, kernel_size=1)
        self.depth_proj_conf = nn.Conv2d(config.fusion_hidden_size, self.final_shuffle_factor**2, kernel_size=1)

    def forward(self, hidden_states: list[torch.Tensor], height: int, width: int) -> torch.Tensor:
        patch_h, patch_w = height // self.config.patch_size, width // self.config.patch_size
        aspect_ratio = float(width) / float(height)
        position_ids = get_normalized_vision_position_ids(
            patch_h, patch_w, aspect_ratio=aspect_ratio, device=hidden_states[0].device
        )

        multi_scale_features = []
        for feature_idx, x in enumerate(hidden_states):
            batch_size, num_frames = x.shape[:2]

            x = x.reshape(batch_size * num_frames, -1, x.shape[-1])
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            x = self.projections[feature_idx](x)
            x = self.pos_embeddings(x, position_ids)
            x = self.resize_layers[feature_idx](x)
            x = self.scratch_layers[feature_idx](x)
            multi_scale_features.append(x)

        out = None
        for i, feature in reversed(list(enumerate(multi_scale_features))):
            size = multi_scale_features[i - 1].shape[2:] if i - 1 >= 0 else feature.shape[2:]
            if out is None:
                out = self.refine_layers[i](feature, size=size)
            else:
                out = self.refine_layers[i](out, residual=feature, size=size)

        position_ids = get_normalized_vision_position_ids(
            out.shape[-2], out.shape[-1], aspect_ratio=aspect_ratio, device=out.device
        )
        fused_embeds = self.pos_embeddings(out, position_ids)
        depth_logits = self.depth_proj(fused_embeds)
        depth_logits = torch.nn.functional.pixel_shuffle(depth_logits, self.final_shuffle_factor)
        depth_logits = depth_logits.permute(0, 2, 3, 1)

        confidence_logits = self.depth_proj_conf(fused_embeds)
        confidence_logits = torch.nn.functional.pixel_shuffle(confidence_logits, self.final_shuffle_factor)
        confidence_logits = confidence_logits.permute(0, 2, 3, 1).squeeze(-1)

        depth = torch.exp(depth_logits)
        depth_conf = 1.0 + torch.exp(confidence_logits)

        depth = depth.view(batch_size, num_frames, *depth.shape[1:])
        depth_conf = depth_conf.view(batch_size, num_frames, *depth_conf.shape[1:])

        return depth, depth_conf


@auto_docstring
class VggtOmegaForForDepthPrediction(VggtOmegaPreTrainedModel):
    def __init__(self, config: VggtOmegaConfig):
        super().__init__(config)

        self.model = VggtOmegaModel(config)
        self.patch_token_start = config.num_register_tokens + 1
        self.out_indices = self.config.out_indices
        self.camera_head = VggtOmegaCameraHead(config.camera_head_config)
        self.dense_head = VggtOmegaDenseHead(config.dense_head_config)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> VggtOmegaModelOutputForDepthPrediction:
        batch_size, num_frames, _, height, width = pixel_values.shape
        outputs = self.model(
            pixel_values,
            attention_mask=attention_mask,
            # FIXME: filter with `self.out_indices` and decorators
            output_hidden_states=True,
            output_frame_hidden_states=True,
            **kwargs,
        )

        # we need to add 1 for `hidden_states` as it also captures the raw input embeddings!
        combined_filtered_states = [
            torch.cat([outputs.frame_hidden_states[idx], outputs.hidden_states[idx + 1]], dim=-1)
            .unflatten(0, (batch_size, num_frames))
            .float()
            for idx in self.out_indices
        ]
        patch_tokens = [state[:, :, self.patch_token_start :] for state in combined_filtered_states]

        camera_and_register_tokens = combined_filtered_states[-1][:, :, : self.patch_token_start]
        pose_encodings = self.camera_head(camera_and_register_tokens)
        depth, depth_conf = self.dense_head(patch_tokens, height=height, width=width)

        return VggtOmegaModelOutputForDepthPrediction(
            camera_and_register_tokens=camera_and_register_tokens,
            pose_encodings=pose_encodings,
            depth=depth,
            depth_conf=depth_conf,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "VggtOmegaConfig",
    "VggtOmegaDinoConfig",
    "VggtOmegaForForDepthPrediction",
    "VggtOmegaModel",
    "VggtOmegaDinoModel",
    "VggtOmegaPreTrainedModel",
    "VggtOmegaImageProcessor",
]
