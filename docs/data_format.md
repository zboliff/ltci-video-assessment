# Feature archive contract

TCLSF training consumes one uncompressed NumPy archive per split. The archive contains only
segment-level representations and de-identified episode keys.

| Key | Shape | Type | Meaning |
|---|---:|---|---|
| `visual` | `[N, 768]` | float32 | TimeSformer-HR segment representation |
| `text` | `[N, 256]` | float32 | transcript TF-IDF projection |
| `audio` | `[N, 10]` | float32 | pause and speech descriptors |
| `visual_availability` | `[N]` | float32 | visual-presence score in `[0, 1]` |
| `label` | `[N]` | int64 | care grade in `{0, 1, 2, 3}` |
| `episode_id` | `[N]` | Unicode or integer | de-identified grouping key |

Every segment in an episode must have the same label. Split assignment must happen at the episode
level before feature export; a participant or source record must never cross train, validation,
and test boundaries.

```python
import numpy as np

np.savez_compressed(
    "train.npz",
    visual=visual.astype(np.float32),
    text=text.astype(np.float32),
    audio=audio.astype(np.float32),
    visual_availability=visual_presence.astype(np.float32),
    label=care_grade.astype(np.int64),
    episode_id=deidentified_episode_id.astype("U"),
)
```

Do not use names, application numbers, national identifiers, source paths, transcript text, or
other linkable values as public `episode_id` entries. A random, split-local identifier is enough
for pooling.

The loader uses `allow_pickle=False`. Object arrays are rejected by NumPy; export strings as a
fixed-width Unicode dtype or export integer identifiers.

