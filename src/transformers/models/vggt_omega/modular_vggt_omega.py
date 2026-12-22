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

from ..dinov2.configuration_dinov2 import Dinov2Config
from ..dinov2.modeling_dinov2 import (
    Dinov2Attention,
    Dinov2Backbone,
    Dinov2DropPath,
    Dinov2Embeddings,
    Dinov2Encoder,
    Dinov2ForImageClassification,
    Dinov2Layer,
    Dinov2LayerScale,
    Dinov2MLP,
    Dinov2Model,
    Dinov2PatchEmbeddings,
    Dinov2PreTrainedModel,
    Dinov2SwiGLUFFN,
)


class VggtOmegaConfig(Dinov2Config):
    pass


class VggtOmegaPatchEmbeddings(Dinov2PatchEmbeddings):
    pass


class VggtOmegaEmbeddings(Dinov2Embeddings):
    pass


class VggtOmegaAttention(Dinov2Attention):
    pass


class VggtOmegaLayerScale(Dinov2LayerScale):
    pass


class VggtOmegaMLP(Dinov2MLP):
    pass


class VggtOmegaSwiGLUFFN(Dinov2SwiGLUFFN):
    pass


class VggtOmegaDropPath(Dinov2DropPath):
    pass


class VggtOmegaLayer(Dinov2Layer):
    pass


class VggtOmegaPreTrainedModel(Dinov2PreTrainedModel):
    pass


class VggtOmegaEncoder(Dinov2Encoder):
    pass


class VggtOmegaModel(Dinov2Model):
    pass


class VggtOmegaForImageClassification(Dinov2ForImageClassification):
    pass


class VggtOmegaBackbone(Dinov2Backbone):
    pass


__all__ = [
    "VggtOmegaConfig",
    "VggtOmegaForImageClassification",
    "VggtOmegaModel",
    "VggtOmegaPreTrainedModel",
    "VggtOmegaBackbone",
]
