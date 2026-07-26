"""Text-Conditioned Learned-Basis Spectral Fusion (TCLSF).

This module contains only the three active classifier inputs described in the paper:
visual, text, and audio. Inputs are segment-level feature vectors; feature extraction
backbones are intentionally kept outside the fusion model.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


MODALITY_ORDER = ("visual", "text", "audio")


def _projection(input_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(inplace=True),
    )


class AudioDescriptorEncoder(nn.Module):
    """Encode the ten pause and speech descriptors used by the paper."""

    def __init__(
        self,
        input_dim: int = 10,
        hidden_dim: int = 64,
        output_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if min(input_dim, hidden_dim, output_dim) < 1:
            raise ValueError("audio encoder dimensions must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.output_dim = int(output_dim)
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, descriptors: Tensor) -> Tensor:
        if descriptors.ndim != 2:
            raise ValueError("audio descriptors must have shape [batch, features]")
        return self.network(descriptors)


@dataclass(frozen=True)
class TCLSFOutput:
    """Detailed TCLSF output for analysis and availability ablations."""

    logits: Tensor
    modality_weights: Tensor
    null_weight: Tensor
    gain: Tensor
    pre_refinement: Tensor
    refined_embedding: Tensor


class TCLSF(nn.Module):
    """Visual-availability-aware care-grade classifier.

    Modality order is ``(visual, text, audio)``. Text is always available. Visual
    availability is supplied per segment, while audio availability defaults to one.
    The availability-masked convex gate is followed by text-conditioned bounded
    modulation in a Cayley-parameterized orthonormal basis.
    """

    def __init__(
        self,
        *,
        visual_dim: int = 768,
        text_dim: int = 256,
        audio_input_dim: int = 10,
        audio_hidden_dim: int = 64,
        audio_embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_classes: int = 4,
        dropout: float = 0.4,
        audio_dropout: float = 0.1,
        gain_bound: float = 0.5,
        gate_epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        dimensions = (
            visual_dim,
            text_dim,
            audio_input_dim,
            audio_hidden_dim,
            audio_embedding_dim,
            hidden_dim,
            num_classes,
        )
        if min(dimensions) < 1:
            raise ValueError("all model dimensions must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if gain_bound <= 0.0 or gate_epsilon <= 0.0:
            raise ValueError("gain_bound and gate_epsilon must be positive")

        self.visual_dim = int(visual_dim)
        self.text_dim = int(text_dim)
        self.audio_input_dim = int(audio_input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.gain_bound = float(gain_bound)
        self.gate_epsilon = float(gate_epsilon)

        self.audio_encoder = AudioDescriptorEncoder(
            input_dim=audio_input_dim,
            hidden_dim=audio_hidden_dim,
            output_dim=audio_embedding_dim,
            dropout=audio_dropout,
        )
        self.visual_projection = _projection(visual_dim, hidden_dim)
        self.text_projection = _projection(text_dim, hidden_dim)
        self.audio_projection = _projection(audio_embedding_dim, hidden_dim)

        self.gate_logits = nn.Parameter(torch.zeros(len(MODALITY_ORDER)))
        self.basis_parameter = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 1e-3)
        self.register_buffer("identity", torch.eye(hidden_dim), persistent=False)
        self.gain_generator = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.gain_generator.weight)
        nn.init.zeros_(self.gain_generator.bias)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def orthonormal_basis(self) -> Tensor:
        """Return the Cayley transform of the learned skew-symmetric matrix."""

        skew = self.basis_parameter - self.basis_parameter.transpose(0, 1)
        return torch.linalg.solve(self.identity + skew, self.identity - skew)

    @staticmethod
    def _availability_column(value: Tensor, batch: int, name: str, reference: Tensor) -> Tensor:
        if value.shape == (batch,):
            value = value.unsqueeze(1)
        if value.shape != (batch, 1):
            raise ValueError(f"{name} must have shape [batch] or [batch, 1]")
        return value.to(device=reference.device, dtype=reference.dtype).clamp(0.0, 1.0)

    def _validate_inputs(self, visual: Tensor, text: Tensor, audio: Tensor) -> int:
        if visual.ndim != 2 or visual.shape[1] != self.visual_dim:
            raise ValueError(f"visual must have shape [batch, {self.visual_dim}]")
        if text.ndim != 2 or text.shape[1] != self.text_dim:
            raise ValueError(f"text must have shape [batch, {self.text_dim}]")
        if audio.ndim != 2 or audio.shape[1] != self.audio_input_dim:
            raise ValueError(f"audio must have shape [batch, {self.audio_input_dim}]")
        if not (len(visual) == len(text) == len(audio)):
            raise ValueError("visual, text, and audio batch sizes must match")
        return len(visual)

    def forward(
        self,
        visual: Tensor,
        text: Tensor,
        audio: Tensor,
        visual_availability: Tensor,
        *,
        audio_availability: Tensor | None = None,
        return_details: bool = False,
    ) -> Tensor | TCLSFOutput:
        batch = self._validate_inputs(visual, text, audio)
        visual_presence = self._availability_column(
            visual_availability, batch, "visual_availability", visual
        )
        ones = torch.ones((batch, 1), dtype=visual.dtype, device=visual.device)
        if audio_availability is None:
            audio_presence = ones
        else:
            audio_presence = self._availability_column(
                audio_availability, batch, "audio_availability", visual
            )
        availability = torch.cat((visual_presence, ones, audio_presence), dim=1)

        visual_embedding = self.visual_projection(visual)
        text_embedding = self.text_projection(text)
        audio_embedding = self.audio_projection(self.audio_encoder(audio))
        embeddings = (visual_embedding, text_embedding, audio_embedding)

        prior = torch.softmax(self.gate_logits, dim=0).unsqueeze(0)
        mass = prior * availability
        denominator = mass.sum(dim=1, keepdim=True) + self.gate_epsilon
        weights = mass / denominator
        null_weight = torch.full_like(denominator, self.gate_epsilon) / denominator
        fused = sum(weights[:, index : index + 1] * value for index, value in enumerate(embeddings))

        mean = fused.mean(dim=1, keepdim=True)
        centered = fused - mean
        basis = self.orthonormal_basis()
        coordinates = centered @ basis
        gain = torch.exp(self.gain_bound * torch.tanh(self.gain_generator(text_embedding)))
        refined = (gain * coordinates) @ basis.transpose(0, 1) + mean
        logits = self.classifier(self.dropout(refined))

        if not return_details:
            return logits
        return TCLSFOutput(
            logits=logits,
            modality_weights=weights,
            null_weight=null_weight,
            gain=gain,
            pre_refinement=fused,
            refined_embedding=refined,
        )

