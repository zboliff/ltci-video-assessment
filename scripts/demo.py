#!/usr/bin/env python3
"""Run synthetic TCLSF and WS-SCRC forward passes without private data."""

from __future__ import annotations

import json

import numpy as np
import torch

from ltci_video.compression import (
    GlobalSignedResponseController,
    LocalSignedResponseAllocator,
    local_atom_features,
    plan_qp_map,
)
from ltci_video.models import TCLSF


def main() -> None:
    torch.manual_seed(7)
    model = TCLSF().eval()
    with torch.inference_mode():
        classification = model(
            torch.randn(2, 768),
            torch.randn(2, 256),
            torch.randn(2, 10),
            torch.tensor([1.0, 0.25]),
            return_details=True,
        )

        global_controller = GlobalSignedResponseController(source_feature_dim=16).eval()
        global_output = global_controller(
            torch.randn(1, 3, 16),
            classification.logits[:1].repeat(1, 3, 1),
            torch.tensor([[0.0, 0.5, 1.0]]),
            torch.tensor([[[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]]),
            torch.zeros(1, 3, dtype=torch.bool),
            torch.tensor([[0, 2, 3]], dtype=torch.int64),
        )

        frames = np.random.default_rng(7).integers(0, 256, (3, 32, 48, 3), dtype=np.uint8)
        local_features = local_atom_features(frames, block=16)
        allocator = LocalSignedResponseAllocator().eval()
        _, density = allocator.response_density(
            global_output.local_context[0, 0],
            torch.from_numpy(local_features.reshape(-1, 8)),
        )
        selected_action = 2  # synthetic QP40-like intermediate action
        plan = plan_qp_map(
            local_response_density=density.numpy(),
            atom_shape=local_features.shape[:3],
            desired_signed_correction=-global_output.response[0, 0, 3, 1:].numpy(),
            predicted_log_rates=np.array([8.0, 7.0, 6.0, 4.0, 6.5, 6.0, 7.5]),
            selected_action=selected_action,
        )

    print(
        json.dumps(
            {
                "tclsf_logits_shape": list(classification.logits.shape),
                "tclsf_gate_order": ["visual", "text", "audio"],
                "tclsf_gate_weights": classification.modality_weights.tolist(),
                "wsscrc_context_shape": list(global_output.local_context.shape),
                "wsscrc_selected_action": selected_action,
                "wsscrc_qp_map_shape": list(plan.qp_map.shape),
                "wsscrc_qp_values": sorted(np.unique(plan.qp_map).tolist()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
