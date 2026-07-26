# Paper-to-code map

| Paper component | Public implementation |
|---|---|
| Modality projections | `ltci_video.models.tclsf.TCLSF` projection modules |
| Availability-masked convex gate | `TCLSF.forward` (`mass`, `denominator`, `weights`) |
| Cayley learned basis | `TCLSF.orthonormal_basis` |
| Bounded text-conditioned gain | `TCLSF.gain_generator` and `gain_bound` |
| Episode mean-logit pooling | `ltci_video.metrics.pool_episode_logits` |
| Signed logit contrast coordinate | `ltci_video.compression.contrast_coordinates` |
| Seven-action global predictor and actor | `GlobalSignedResponseController` |
| 49-D action/response context | `GlobalSignedResponseController.forward` (`local_context`) |
| Eight source-only atom features | `local_atom_features` |
| Weak local response decomposition | `LocalSignedResponseAllocator` |
| Direction-aware signed atom utility | `signed_atom_utility` |
| Shared temporal-spatial marginal score | `separable_score` |
| Retention scaling and exact QP map | `plan_qp_map` and `exact_budget_qp_map` |
| Three output-drift constraints | `output_drift_statistics` |

The experiment workspace also contains baselines, ablations, governance ledgers, and backend
orchestration. Those are deliberately outside this minimal model repository.

