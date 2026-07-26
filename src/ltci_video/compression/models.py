"""Learned global and local signed-response components of WS-SCRC."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


ACTION_NAMES = ("qp20", "qp28", "qp40", "qp48", "temporal", "spatial", "joint")


@dataclass(frozen=True)
class GlobalControllerOutput:
    """Outputs needed for coarse selection and local allocation."""

    response: Tensor
    response_normalized: Tensor
    policy_logits: Tensor
    choices: Tensor
    local_context: Tensor


class GlobalSignedResponseController(nn.Module):
    """Predict seven signed codec responses and coordinate actions within an episode.

    The response vector for each action contains one predicted log byte count followed
    by three signed care-grade logit contrasts. The actor is conditioned on an externally
    selected base action and coordinates its residual choices with a set transformer.
    """

    def __init__(
        self,
        *,
        source_feature_dim: int,
        width: int = 96,
        actions: int = len(ACTION_NAMES),
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if source_feature_dim < 1 or width < 16 or actions != len(ACTION_NAMES):
            raise ValueError("invalid global controller dimensions")
        if layers < 1 or heads < 1 or width % heads:
            raise ValueError("invalid transformer configuration")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.source_feature_dim = int(source_feature_dim)
        self.width = int(width)
        self.actions = int(actions)

        # Source features + four reference logits + position + two boundary flags.
        self.segment_encoder = nn.Sequential(
            nn.LayerNorm(source_feature_dim + 7),
            nn.Linear(source_feature_dim + 7, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.response_head = nn.Linear(width, actions * 4)
        actor_input_dim = width + actions * 4 + actions + 3
        self.actor_projection = nn.Sequential(
            nn.LayerNorm(actor_input_dim),
            nn.Linear(actor_input_dim, width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=4 * width,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(
            layer, num_layers=layers, enable_nested_tensor=False
        )
        self.output_norm = nn.LayerNorm(width)
        self.policy_head = nn.Linear(width, actions)
        self.register_buffer("response_mean", torch.zeros(1, 1, actions, 4))
        self.register_buffer("response_std", torch.ones(1, 1, actions, 4))
        self.register_buffer("base_prior_strength", torch.tensor(1.0))

    def set_response_normalization(self, mean: Tensor, std: Tensor) -> None:
        expected = (1, 1, self.actions, 4)
        if tuple(mean.shape) != expected or tuple(std.shape) != expected:
            raise ValueError(f"response normalization must have shape {expected}")
        if torch.any(std <= 0):
            raise ValueError("response standard deviations must be positive")
        self.response_mean.copy_(mean)
        self.response_std.copy_(std)

    def _validate(
        self,
        source_features: Tensor,
        reference_logits: Tensor,
        media_position: Tensor,
        media_boundaries: Tensor,
        padding_mask: Tensor,
        base_actions: Tensor,
    ) -> None:
        if source_features.ndim != 3 or source_features.shape[2] != self.source_feature_dim:
            raise ValueError("source_features must have shape [batch, segments, feature_dim]")
        batch, length = source_features.shape[:2]
        if reference_logits.shape != (batch, length, 4):
            raise ValueError("reference_logits must have shape [batch, segments, 4]")
        if media_position.shape != (batch, length):
            raise ValueError("media_position must have shape [batch, segments]")
        if media_boundaries.shape != (batch, length, 2):
            raise ValueError("media_boundaries must have shape [batch, segments, 2]")
        if padding_mask.shape != (batch, length) or padding_mask.dtype != torch.bool:
            raise ValueError("padding_mask must be boolean [batch, segments]")
        if base_actions.shape != (batch, length) or base_actions.dtype != torch.int64:
            raise ValueError("base_actions must be int64 [batch, segments]")
        if torch.any((base_actions < 0) | (base_actions >= self.actions)):
            raise ValueError("base action index is outside the action set")

    def forward(
        self,
        source_features: Tensor,
        reference_logits: Tensor,
        media_position: Tensor,
        media_boundaries: Tensor,
        padding_mask: Tensor,
        base_actions: Tensor,
    ) -> GlobalControllerOutput:
        self._validate(
            source_features,
            reference_logits,
            media_position,
            media_boundaries,
            padding_mask,
            base_actions,
        )
        segment_input = torch.cat(
            (
                source_features,
                reference_logits,
                media_position.unsqueeze(-1),
                media_boundaries,
            ),
            dim=-1,
        )
        segment = self.segment_encoder(segment_input)
        response_normalized = self.response_head(segment).reshape(
            *segment.shape[:2], self.actions, 4
        )
        response = response_normalized * self.response_std + self.response_mean
        base_one_hot = torch.nn.functional.one_hot(
            base_actions, num_classes=self.actions
        ).to(source_features.dtype)
        actor_input = torch.cat(
            (
                segment,
                response_normalized.flatten(start_dim=-2),
                base_one_hot,
                media_position.unsqueeze(-1),
                media_boundaries,
            ),
            dim=-1,
        )
        encoded = self.set_encoder(
            self.actor_projection(actor_input), src_key_padding_mask=padding_mask
        )
        repair_logits = self.policy_head(self.output_norm(encoded))
        policy_logits = repair_logits + base_one_hot * self.base_prior_strength
        policy_logits = policy_logits.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        choices = policy_logits.argmax(dim=-1)

        local_context = torch.cat(
            (
                policy_logits,
                response[..., 0],
                response[..., 1:].flatten(start_dim=-2),
                reference_logits,
                media_position.unsqueeze(-1),
                media_boundaries,
                base_one_hot,
            ),
            dim=-1,
        )
        if local_context.shape[-1] != 49:
            raise RuntimeError("WS-SCRC local context must contain 49 values")
        local_context = local_context.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return GlobalControllerOutput(
            response=response,
            response_normalized=response_normalized,
            policy_logits=policy_logits,
            choices=choices,
            local_context=local_context,
        )


class LocalSignedResponseAllocator(nn.Module):
    """Decompose measured segment responses into local signed response densities."""

    def __init__(self, *, context_dim: int = 49, local_dim: int = 8, width: int = 64) -> None:
        super().__init__()
        if context_dim < 1 or local_dim != 8 or width < 16:
            raise ValueError("invalid local allocator dimensions")
        self.context_dim = int(context_dim)
        self.local_dim = int(local_dim)
        self.width = int(width)
        self.context_encoder = nn.Sequential(
            nn.LayerNorm(context_dim),
            nn.Linear(context_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.base_response_head = nn.Linear(width, 4)
        self.local_encoder = nn.Sequential(
            nn.Linear(local_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.local_response_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))
        nn.init.zeros_(self.base_response_head.weight)
        nn.init.zeros_(self.base_response_head.bias)
        nn.init.zeros_(self.local_response_head[-1].weight)
        nn.init.zeros_(self.local_response_head[-1].bias)

    def response_density(self, context: Tensor, local_features: Tensor) -> tuple[Tensor, Tensor]:
        if context.shape != (self.context_dim,):
            raise ValueError("context must be one normalized segment vector")
        if local_features.ndim != 2 or local_features.shape[1] != self.local_dim:
            raise ValueError("local_features must have shape [atoms, 8]")
        encoded_context = self.context_encoder(context)
        encoded_local = self.local_encoder(local_features) + encoded_context.unsqueeze(0)
        residual = self.local_response_head(encoded_local)
        residual = residual - residual.mean(dim=0, keepdim=True)
        rate = torch.nn.functional.softplus(residual[:, :1])
        rate = rate - rate.mean(dim=0, keepdim=True)
        density = torch.cat((rate, residual[:, 1:]), dim=1)
        base = self.base_response_head(encoded_context)
        base = torch.cat((torch.nn.functional.softplus(base[:1]), base[1:]))
        return base, density

    def forward(
        self,
        context: Tensor,
        local_features: Tensor,
        allocation_fields: Tensor,
    ) -> dict[str, Tensor]:
        if allocation_fields.ndim != 2 or allocation_fields.shape[1] != len(local_features):
            raise ValueError("allocation_fields must have shape [actions, atoms]")
        base, density = self.response_density(context, local_features)
        fraction = allocation_fields.mean(dim=1, keepdim=True)
        response = fraction * base.unsqueeze(0) + allocation_fields @ density / len(local_features)
        return {
            "predicted_response": response,
            "base_response": base,
            "local_response_density": density,
            "allocation_fraction": fraction[:, 0],
        }

