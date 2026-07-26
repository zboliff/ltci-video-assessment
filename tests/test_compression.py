from __future__ import annotations

import numpy as np
import torch

from ltci_video.compression import (
    GlobalSignedResponseController,
    LocalSignedResponseAllocator,
    exact_budget_qp_map,
    local_atom_features,
    plan_qp_map,
)


def test_global_controller_contract() -> None:
    model = GlobalSignedResponseController(source_feature_dim=5, width=32).eval()
    output = model(
        torch.randn(2, 4, 5),
        torch.randn(2, 4, 4),
        torch.linspace(0, 1, 4).repeat(2, 1),
        torch.zeros(2, 4, 2),
        torch.tensor([[False, False, False, True], [False, False, False, False]]),
        torch.zeros(2, 4, dtype=torch.int64),
    )
    assert output.response.shape == (2, 4, 7, 4)
    assert output.policy_logits.shape == (2, 4, 7)
    assert output.local_context.shape == (2, 4, 49)
    assert torch.count_nonzero(output.local_context[0, 3]) == 0


def test_local_features_and_allocator_contract() -> None:
    frames = np.random.default_rng(4).integers(0, 256, (3, 17, 19, 3), dtype=np.uint8)
    features = local_atom_features(frames, block=8)
    assert features.shape == (3, 3, 3, 8)
    allocator = LocalSignedResponseAllocator(context_dim=49, width=32)
    fields = torch.rand(7, int(np.prod(features.shape[:3])))
    result = allocator(torch.randn(49), torch.from_numpy(features.reshape(-1, 8)), fields)
    assert result["predicted_response"].shape == (7, 4)
    assert result["local_response_density"].shape == (27, 4)


def test_exact_budget_and_end_to_end_plan() -> None:
    scores = np.arange(20, dtype=np.float32).reshape(2, 2, 5)
    qp_map = exact_budget_qp_map(scores, keep_fraction=0.25)
    assert int(np.sum(qp_map == 20)) == 5
    assert set(np.unique(qp_map)) == {20, 48}

    density = np.random.default_rng(5).normal(size=(20, 4)).astype(np.float32)
    plan = plan_qp_map(
        local_response_density=density,
        atom_shape=(2, 2, 5),
        desired_signed_correction=np.array([1.0, -0.5, 0.25], dtype=np.float32),
        predicted_log_rates=np.array([8.0, 7.0, 6.0, 4.0, 6.5, 6.0, 7.5]),
        selected_action=2,
    )
    assert plan.qp_map.shape == (2, 2, 5)
    assert 0.0 < plan.scaled_retention < plan.base_retention < 1.0

