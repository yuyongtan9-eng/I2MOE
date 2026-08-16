"""Seven-expert I2MoE adapted to five anatomical EEG regions.

The implementation follows the official I2MoE interaction contract:

* all seven experts receive all five modality/region embeddings;
* training evaluates one intact view and five independently corrupted views;
* five uniqueness experts, one global synergy expert, and one global
  redundancy expert have independent fusion parameters;
* a dense temperature-softmax reweighting MLP mixes intact expert logits;
* inference uses only the intact view.

Only the modality encoders are EEG-specific.  They are evaluated once per
sample; random replacement happens in latent space as in the paper.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .regions import (
    EXPERT_NAMES,
    NUM_INTERACTION_EXPERTS,
    NUM_REGIONS,
    REGION_CHANNELS,
    REGION_NAMES,
    split_regions,
)


REGION_ENCODER_NAME = "efficientnet_v2_s"
REGION_ENCODER_WEIGHTS = "IMAGENET1K_V1"
REGION_RESIZE_MODE = "bilinear_align_corners_false"
REGION_STEM_TRANSFER = "rgb_weight_mean_to_single_channel"
REGION_TOKENIZATION = "natural_effnet_feature_width_after_temporal_pool"


def _replace_first_conv_to_1ch(model: nn.Module, pretrained: bool) -> nn.Module:
    """Transfer the first RGB convolution to one EEG image channel."""

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and module.in_channels == 3:
            replacement = nn.Conv2d(
                in_channels=1,
                out_channels=module.out_channels,
                kernel_size=module.kernel_size,
                stride=module.stride,
                padding=module.padding,
                dilation=module.dilation,
                groups=module.groups,
                bias=module.bias is not None,
                padding_mode=getattr(module, "padding_mode", "zeros"),
            )
            with torch.no_grad():
                if pretrained:
                    replacement.weight.copy_(module.weight.mean(dim=1, keepdim=True))
                else:
                    nn.init.kaiming_normal_(replacement.weight, mode="fan_out")
                if module.bias is not None and replacement.bias is not None:
                    replacement.bias.copy_(module.bias)
            parent = model
            parts = name.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], replacement)
            return model
    raise RuntimeError("EfficientNetV2-S has no three-channel input convolution.")


class RegionEfficientNetV2SEncoder(nn.Module):
    """Encode one variable-channel brain region with EfficientNetV2-S."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_patches: int = 7,
        dropout: float = 0.3,
        resize_height: int = 32,
        pretrained: bool = True,
        expected_channels: Optional[int] = None,
    ) -> None:
        super().__init__()
        if min(hidden_dim, num_patches, resize_height) <= 0:
            raise ValueError("EfficientNet region encoder dimensions must be positive.")
        weights = (
            torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
            if pretrained
            else None
        )
        backbone = torchvision.models.efficientnet_v2_s(weights=weights)
        backbone = _replace_first_conv_to_1ch(backbone, pretrained=pretrained)
        feature_dim = int(backbone.classifier[-1].in_features)
        self.features = backbone.features
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )
        self.num_patches = int(num_patches)
        self.hidden_dim = int(hidden_dim)
        self.resize_height = int(resize_height)
        self.pretrained = bool(pretrained)
        self.expected_channels = expected_channels
        self.feature_dim = feature_dim

    def forward(self, region: torch.Tensor) -> torch.Tensor:
        if region.ndim != 3:
            raise ValueError(f"Expected region [B,C,T], got {tuple(region.shape)}")
        if self.expected_channels is not None and region.shape[1] != self.expected_channels:
            raise ValueError(
                f"Expected {self.expected_channels} channels for this region, "
                f"got {region.shape[1]}."
            )
        image = region.float().unsqueeze(1)
        if image.shape[-2] != self.resize_height:
            # Brain regions contain 2--6 channels. Resizing every region to the
            # same height lets the ImageNet stem operate on a comparable grid
            # without filling most of it with zeros or repeating edge channels.
            image = F.interpolate(
                image,
                size=(self.resize_height, image.shape[-1]),
                mode="bilinear",
                align_corners=False,
            )
        feature_map = self.features(image)
        temporal_tokens = F.adaptive_avg_pool2d(
            feature_map, output_size=(1, self.num_patches)
        )
        temporal_tokens = temporal_tokens.squeeze(2).transpose(1, 2).contiguous()
        return self.projection(temporal_tokens)


class FusionInteractionExpert(nn.Module):
    """One independent Transformer fusion model plus a two-logit head."""

    def __init__(
        self,
        hidden_dim: int,
        num_patches: int,
        num_heads: int,
        num_layers: int,
        feedforward_multiplier: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        # Build layers independently. nn.TransformerEncoder deep-copies one
        # prototype layer and therefore gives all layers identical initial
        # tensors; the upstream I2MoE Transformer initializes its layers
        # independently. Seven experts are synchronized only after each expert
        # has this independently initialized internal stack.
        self.transformer_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_dim,
                    nhead=num_heads,
                    dim_feedforward=hidden_dim * feedforward_multiplier,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.transformer_norm = nn.LayerNorm(hidden_dim)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, NUM_REGIONS * num_patches, hidden_dim)
        )
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        fused_dim = NUM_REGIONS * hidden_dim
        # The paper uses a linear classification head. LayerNorm and dropout do
        # not add cross-region interactions and stabilize raw EEG optimization.
        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, 2),
        )
        self.hidden_dim = int(hidden_dim)
        self.num_patches = int(num_patches)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Fuse ``[..., 5, P, D]`` embeddings and return ``[..., 2]`` logits."""

        if embeddings.ndim < 4:
            raise ValueError(
                f"Expected embeddings [...,5,P,D], got {tuple(embeddings.shape)}"
            )
        if tuple(embeddings.shape[-3:]) != (
            NUM_REGIONS,
            self.num_patches,
            self.hidden_dim,
        ):
            raise ValueError(
                "Unexpected embedding tail shape: "
                f"{tuple(embeddings.shape[-3:])}; expected "
                f"({NUM_REGIONS},{self.num_patches},{self.hidden_dim})."
            )
        leading = embeddings.shape[:-3]
        flattened = embeddings.reshape(
            -1, NUM_REGIONS * self.num_patches, self.hidden_dim
        )
        fused = flattened + self.position_embedding
        for layer in self.transformer_layers:
            fused = layer(fused)
        fused = self.transformer_norm(fused)
        pooled = fused.reshape(
            -1, NUM_REGIONS, self.num_patches, self.hidden_dim
        ).mean(dim=2)
        logits = self.head(pooled.flatten(start_dim=1))
        return logits.reshape(*leading, 2)


def _make_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    num_layers: int,
    dropout: float,
) -> nn.Sequential:
    if num_layers <= 0:
        raise ValueError("num_layers must be positive.")
    if num_layers == 1:
        return nn.Sequential(nn.Linear(input_dim, output_dim))
    layers: list[nn.Module] = [
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
    ]
    for _ in range(num_layers - 2):
        layers.extend((nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)))
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


class InteractionReweighting(nn.Module):
    """Dense outer router from all five intact region embeddings to 7 weights."""

    def __init__(
        self,
        hidden_dim: int,
        router_hidden_dim: int = 128,
        router_layers: int = 2,
        router_dropout: float = 0.5,
        temperature: float = 2.0,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("Router temperature must be positive.")
        self.network = _make_mlp(
            NUM_REGIONS * hidden_dim,
            router_hidden_dim,
            NUM_INTERACTION_EXPERTS,
            router_layers,
            router_dropout,
        )
        self.temperature = float(temperature)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        pooled = embeddings.mean(dim=2).flatten(start_dim=1)
        return torch.softmax(self.network(pooled) / self.temperature, dim=1)


@dataclass
class I2MoEOutput:
    """Outputs needed by task training, interaction supervision and interpretation."""

    logits: torch.Tensor
    expert_logits: torch.Tensor
    interaction_weights: torch.Tensor
    view_logits: Optional[torch.Tensor] = None


class EEGRegionI2MoE(nn.Module):
    """Five-region, seven-interaction-expert EEG classifier."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_patches: int = 7,
        num_heads: int = 4,
        fusion_layers: int = 2,
        feedforward_multiplier: int = 2,
        dropout: float = 0.3,
        router_hidden_dim: int = 128,
        router_layers: int = 2,
        router_dropout: float = 0.5,
        router_temperature: float = 2.0,
        replacement_std: float = 1.0,
        temporal_pool: int = 10,
        region_resize_height: int = 32,
        pretrained: bool = True,
        region_encoder_factory: Optional[Callable[[str, int], nn.Module]] = None,
    ) -> None:
        super().__init__()
        if replacement_std <= 0:
            raise ValueError("replacement_std must be positive.")
        if temporal_pool <= 0:
            raise ValueError("temporal_pool must be positive.")
        if region_resize_height <= 0:
            raise ValueError("region_resize_height must be positive.")
        if region_encoder_factory is None:
            first_name = REGION_NAMES[0]
            base_encoder = RegionEfficientNetV2SEncoder(
                hidden_dim=hidden_dim,
                num_patches=num_patches,
                dropout=dropout,
                resize_height=region_resize_height,
                pretrained=pretrained,
                expected_channels=len(REGION_CHANNELS[first_name]),
            )
            encoders: dict[str, nn.Module] = {}
            for index, name in enumerate(REGION_NAMES):
                encoder = base_encoder if index == 0 else copy.deepcopy(base_encoder)
                encoder.expected_channels = len(REGION_CHANNELS[name])
                encoders[name] = encoder
            self.region_encoder_name = REGION_ENCODER_NAME
            self.region_encoder_weights = REGION_ENCODER_WEIGHTS if pretrained else None
            region_encoders_pretrained = bool(pretrained)
            region_encoders_independent = True
            region_encoders_identical_initialization = True
            region_encoder_initialization = "deepcopy_identical_nonshared"
        else:
            encoders = {
                name: region_encoder_factory(name, len(REGION_CHANNELS[name]))
                for name in REGION_NAMES
            }
            self.region_encoder_name = "injected_test_encoder"
            self.region_encoder_weights = None
            region_encoders_pretrained = False
            region_encoders_independent = True
            region_encoders_identical_initialization = False
            region_encoder_initialization = "injected_factory"
        self.region_encoders = nn.ModuleDict(encoders)
        # Each expert is initialized independently. The upstream repository uses
        # deepcopy(fusion_model), yielding identical initial parameters; call
        # synchronize_expert_initialization() after construction to reproduce it.
        self.interaction_experts = nn.ModuleList(
            [
                FusionInteractionExpert(
                    hidden_dim=hidden_dim,
                    num_patches=num_patches,
                    num_heads=num_heads,
                    num_layers=fusion_layers,
                    feedforward_multiplier=feedforward_multiplier,
                    dropout=dropout,
                )
                for _ in range(NUM_INTERACTION_EXPERTS)
            ]
        )
        self.reweighting = InteractionReweighting(
            hidden_dim=hidden_dim,
            router_hidden_dim=router_hidden_dim,
            router_layers=router_layers,
            router_dropout=router_dropout,
            temperature=router_temperature,
        )
        self.replacement_std = float(replacement_std)
        self.temporal_pool = int(temporal_pool)
        self.region_resize_height = int(region_resize_height)
        self.region_encoders_pretrained = region_encoders_pretrained
        self.region_encoders_independent = region_encoders_independent
        self.region_encoders_identical_initialization = (
            region_encoders_identical_initialization
        )
        self.region_encoder_initialization = region_encoder_initialization
        self.hidden_dim = int(hidden_dim)
        self.num_patches = int(num_patches)
        self.synchronize_expert_initialization()

    @property
    def expert_names(self) -> tuple[str, ...]:
        return EXPERT_NAMES

    def synchronize_expert_initialization(self) -> None:
        """Match official ``deepcopy(fusion_model)`` initialization semantics."""

        source = self.interaction_experts[0].state_dict()
        for expert in self.interaction_experts[1:]:
            expert.load_state_dict(source, strict=True)

    def encode(self, eeg: torch.Tensor) -> torch.Tensor:
        if eeg.shape[-1] < self.temporal_pool:
            raise ValueError(
                f"EEG time dimension {eeg.shape[-1]} is shorter than temporal_pool="
                f"{self.temporal_pool}."
            )
        if self.temporal_pool > 1:
            # This matches the temporal downsampling contract used by the
            # current EfficientNet EEG baselines, and is applied before any
            # cross-region operation.
            eeg = F.avg_pool1d(
                eeg, kernel_size=self.temporal_pool, stride=self.temporal_pool
            )
        regions = split_regions(eeg)
        encoded = [
            self.region_encoders[name](region)
            for name, region in zip(REGION_NAMES, regions)
        ]
        return torch.stack(encoded, dim=1)

    def _views_for_expert(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Return ``[B, 6, 5, P, D]`` with independent random replacements."""

        views = [embeddings]
        for region_index in range(NUM_REGIONS):
            # Avoid in-place writes on a tensor needed by autograd. Cat also
            # makes it explicit that gradients flow through every unmasked view.
            noise = torch.randn_like(embeddings[:, region_index : region_index + 1])
            noise = noise * self.replacement_std
            views.append(
                torch.cat(
                    (
                        embeddings[:, :region_index],
                        noise,
                        embeddings[:, region_index + 1 :],
                    ),
                    dim=1,
                )
            )
        return torch.stack(views, dim=1)

    def forward(
        self, eeg: torch.Tensor, compute_interactions: Optional[bool] = None
    ) -> I2MoEOutput:
        if compute_interactions is None:
            compute_interactions = self.training
        embeddings = self.encode(eeg)
        weights = self.reweighting(embeddings)

        if compute_interactions:
            # Official I2MoE generates random replacements inside every expert,
            # so perturbations are intentionally independent across experts.
            all_views = []
            for expert in self.interaction_experts:
                views = self._views_for_expert(embeddings)
                all_views.append(expert(views))  # [B, 6, 2]
            view_logits = torch.stack(all_views, dim=1)  # [B, 7, 6, 2]
            expert_logits = view_logits[:, :, 0, :]
        else:
            view_logits = None
            expert_logits = torch.stack(
                [expert(embeddings) for expert in self.interaction_experts], dim=1
            )

        logits = torch.sum(expert_logits * weights.unsqueeze(-1), dim=1)
        return I2MoEOutput(
            logits=logits,
            expert_logits=expert_logits,
            interaction_weights=weights,
            view_logits=view_logits,
        )

    def architecture_summary(self) -> dict[str, object]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel() for parameter in self.parameters() if parameter.requires_grad
        )
        encoder_parameters = sum(
            parameter.numel() for parameter in self.region_encoders.parameters()
        )
        encoder_parameters_by_region = {
            name: sum(parameter.numel() for parameter in encoder.parameters())
            for name, encoder in self.region_encoders.items()
        }
        expert_parameters = [
            sum(parameter.numel() for parameter in expert.parameters())
            for expert in self.interaction_experts
        ]
        router_parameters = sum(
            parameter.numel() for parameter in self.reweighting.parameters()
        )
        return {
            "model": "eeg19_region_i2moe_effnetv2s",
            "regions": list(REGION_NAMES),
            "experts": list(EXPERT_NAMES),
            "num_regions": NUM_REGIONS,
            "num_experts": NUM_INTERACTION_EXPERTS,
            "hidden_dim": self.hidden_dim,
            "num_patches": self.num_patches,
            "temporal_pool": self.temporal_pool,
            "region_encoder": self.region_encoder_name,
            "region_encoder_weights": self.region_encoder_weights,
            "region_encoders_pretrained": self.region_encoders_pretrained,
            "region_encoders_independent_parameters": self.region_encoders_independent,
            "region_encoders_identical_initialization": (
                self.region_encoders_identical_initialization
            ),
            "region_encoder_initialization": self.region_encoder_initialization,
            "region_encoders_fully_trainable": all(
                parameter.requires_grad
                for parameter in self.region_encoders.parameters()
            ),
            "region_encoder_input_channels": 1,
            "region_encoder_stem_transfer": REGION_STEM_TRANSFER,
            "region_resize_height": self.region_resize_height,
            "region_resize_mode": REGION_RESIZE_MODE,
            "temporal_tokenization": REGION_TOKENIZATION,
            "natural_feature_width_for_formal_input": 7,
            "parameters_total": total,
            "parameters_trainable": trainable,
            "parameters_region_encoders": encoder_parameters,
            "parameters_region_encoders_by_region": encoder_parameters_by_region,
            "parameters_per_interaction_expert": expert_parameters,
            "parameters_reweighting": router_parameters,
            "training_views_per_expert": NUM_REGIONS + 1,
            "fusion_forwards_per_training_batch": (
                NUM_INTERACTION_EXPERTS * (NUM_REGIONS + 1)
            ),
            "fusion_forwards_per_inference_batch": NUM_INTERACTION_EXPERTS,
            "outer_router": "dense_temperature_softmax",
            "top_k_routing": False,
        }
