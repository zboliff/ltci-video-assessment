from __future__ import annotations

import torch

from ltci_video.models import TCLSF


def small_model() -> TCLSF:
    torch.manual_seed(1)
    return TCLSF(
        visual_dim=8,
        text_dim=6,
        audio_input_dim=4,
        audio_hidden_dim=5,
        audio_embedding_dim=7,
        hidden_dim=8,
        num_classes=4,
        dropout=0.0,
        audio_dropout=0.0,
    )


def test_forward_shapes_and_convex_mass() -> None:
    model = small_model().eval()
    output = model(
        torch.randn(3, 8),
        torch.randn(3, 6),
        torch.randn(3, 4),
        torch.tensor([1.0, 0.5, 0.0]),
        return_details=True,
    )
    assert output.logits.shape == (3, 4)
    assert output.modality_weights.shape == (3, 3)
    total = output.modality_weights.sum(dim=1, keepdim=True) + output.null_weight
    torch.testing.assert_close(total, torch.ones_like(total))
    assert output.modality_weights[2, 0] == 0


def test_zero_initialized_gain_is_identity_refinement() -> None:
    model = small_model().eval()
    output = model(
        torch.randn(2, 8),
        torch.randn(2, 6),
        torch.randn(2, 4),
        torch.ones(2),
        return_details=True,
    )
    torch.testing.assert_close(output.gain, torch.ones_like(output.gain))
    torch.testing.assert_close(
        output.refined_embedding, output.pre_refinement, rtol=1e-5, atol=1e-5
    )


def test_cayley_basis_is_orthonormal_and_backward_works() -> None:
    model = small_model().train()
    basis = model.orthonormal_basis()
    torch.testing.assert_close(basis @ basis.T, torch.eye(8), rtol=1e-5, atol=1e-5)
    logits = model(
        torch.randn(2, 8),
        torch.randn(2, 6),
        torch.randn(2, 4),
        torch.ones(2),
    )
    logits.sum().backward()
    assert model.basis_parameter.grad is not None

