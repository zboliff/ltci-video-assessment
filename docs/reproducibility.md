# Reproducibility boundaries

## What this repository reproduces

- the active visual/text/audio TCLSF computation;
- identity initialization of the bounded text-conditioned gain;
- Cayley-parameterized learned orthonormal basis;
- visual-availability-masked convex fusion and episode-level mean-logit pooling;
- WS-SCRC signed contrast targets, global controller, 49-D local context, weak local response
  decomposition, eight source-only atom features, shared temporal-spatial ranking, and exact
  QP20/QP48 budget allocation;
- the three source-to-decoded model-output drift statistics.

All functions have synthetic unit tests and require no participant data.

## What is not redistributed

- the LTCI assessment recordings and audio;
- transcripts, identifiers, labels, split manifests, and feature caches;
- checkpoints trained on the restricted cohort;
- measured H.264 action-response caches;
- a patched H.264 backend accepting per-frame macroblock QP maps;
- experiment ledgers and internal model-selection artifacts;
- the separate physiological-signal analysis.

## Reproducing on an authorized dataset

1. Create participant-disjoint train, validation, and test splits under the applicable governance
   process.
2. Extract the visual, transcript, audio-descriptor, and visual-presence representations described
   in the paper.
3. Export privacy-safe NPZ files following `data_format.md` and train TCLSF with
   `scripts/train_tclsf.py`.
4. Freeze TCLSF. For each WS-SCRC training segment, run the seven reference H.264 actions and save
   elementary-stream bytes plus decoded TCLSF logits.
5. Train the global signed-response controller and local response allocator using only training
   responses; select all hyperparameters on validation data.
6. Generate one QP map per held-out segment, encode once, decode, recompute visual representations,
   and report actual bitrate plus all three output-drift statistics.

Exact numerical reproduction additionally requires the paper's preprocessing versions, codec
build, feature-extractor weights, and frozen checkpoints. Those artifacts should be released only
when data-use and model-release permissions explicitly allow it.

