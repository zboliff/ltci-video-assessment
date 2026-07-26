# LTCI Video Assessment

[简体中文](README_zh-CN.md)

Reference implementation for **Long-Term Care Insurance Video Assessment with Visual
Availability and Compact Storage**. The repository isolates the two reusable model components
from the research workspace:

- **TCLSF** — visual-availability-aware fusion of visual, text, and audio representations for
  four-level care-grade prediction.
- **WS-SCRC** — signed codec-response prediction and shared temporal-spatial H.264 QP-map
  allocation under a common retention budget.

The public code intentionally contains no physiological-signal branch. It also contains no
restricted recordings, participant identifiers, feature caches, or trained checkpoints.

## Architecture

![TCLSF architecture](assets/tclsf_architecture.jpg)

TCLSF projects visual, text, and audio features to a common width, applies an
availability-masked convex gate, and refines the fused vector with a bounded text-conditioned
gain in a learned orthonormal basis.

![WS-SCRC architecture](assets/wsscrc_architecture.jpg)

WS-SCRC learns rate and signed care-grade responses from seven measured H.264 actions. During
inference it converts a selected action to a retention budget, ranks source-only temporal-spatial
atoms by direction-aware response utility, and emits one QP20/QP48 map for the operational encode.

## Installation

```bash
git clone <repository-url>
cd ltci-video-assessment
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
```

Run a data-free smoke demonstration:

```bash
python scripts/demo.py
```

## TCLSF quick start

```python
import torch
from ltci_video.models import TCLSF

model = TCLSF().eval()
with torch.inference_mode():
    logits = model(
        visual=torch.randn(8, 768),
        text=torch.randn(8, 256),
        audio=torch.randn(8, 10),
        visual_availability=torch.rand(8),
    )
```

Inputs are precomputed segment representations. The defaults match the paper's active classifier
path: 768-D TimeSformer-HR visual vectors, 256-D transcript vectors, ten pause/speech descriptors,
256 hidden units, and four output classes.

To train from feature archives:

```bash
python scripts/train_tclsf.py \
  --train /path/to/train.npz \
  --val /path/to/val.npz \
  --config configs/tclsf.yaml \
  --output outputs/tclsf
```

See [the feature archive contract](docs/data_format.md) before preparing an NPZ. Validation and
checkpoint selection are performed after mean pooling segment logits within each assessment
episode.

For a direct mapping from paper equations to modules, see the
[paper-to-code map](docs/code_map.md).

## WS-SCRC quick start

The `ltci_video.compression` package provides:

- `GlobalSignedResponseController` for seven action-conditioned rate/contrast responses and
  episode-level action coordination;
- `LocalSignedResponseAllocator` for weakly supervised local response density;
- `local_atom_features` for the eight source-only atom features;
- `plan_qp_map` for direction-aware shared-budget QP-map construction;
- output-drift metrics matching the paper's mean episode JSD, episode q95 JSD, and segment q95
  JSD definitions.

The output is a quantization map, not a bitstream. Connect it to an H.264 backend that accepts a
frame-by-macroblock QP map, then decode once and evaluate the decoded visual features with the
same frozen TCLSF model. Codec build details are intentionally backend-specific.

## Reported setting

| Component | Reported result |
|---|---:|
| TCLSF | 0.734 accuracy / 0.642 macro-F1 |
| WS-SCRC | 124.716 kbps; maximum drift-limit ratio 0.991 |

These values describe the restricted evaluation cohort in the paper. They cannot be reproduced
from this source-only repository without the governed dataset, derived representations, measured
codec responses, and trained weights. See [reproducibility boundaries](docs/reproducibility.md).

## Repository layout

```text
.
├── assets/                  # paper architecture figures
├── configs/                 # model and training defaults
├── docs/                    # data contract and release boundaries
├── scripts/                 # training and synthetic demo entry points
├── src/ltci_video/
│   ├── models/tclsf.py      # visual/text/audio TCLSF
│   ├── compression/         # WS-SCRC models, features, and QP allocation
│   ├── data.py              # validated feature-level dataset
│   ├── losses.py            # class-balanced cross entropy
│   └── metrics.py           # episode metrics and output drift
└── tests/                   # synthetic unit tests
```

## Data and privacy

The assessment corpus is not redistributable because recordings contain identifiable imagery,
voice, and health information. Do not open an issue with private samples. Use synthetic tensors
or fully de-identified examples when reporting problems.

## Citation

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). Add the final venue, DOI, and
paper URL after publication.

## License

MIT. Confirm the intended copyright holder and license before the first public release.
