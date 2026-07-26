# Public release scope

This directory is a clean export rather than a mirror of the private research workspace.

Included:

- paper-facing model names and equations implemented as small, importable modules;
- training and inference contracts based on precomputed features;
- architecture figures that do not expose participant data;
- synthetic tests, CI, citation metadata, and privacy-oriented ignore rules.

Excluded:

- physiological-signal code and inputs;
- raw or derived participant data;
- research-only ablation zoos, exploratory scripts, run registries, and superseded methods;
- absolute local paths and internal checkpoint names;
- claims that cannot be verified without restricted artifacts.

The separation keeps the GitHub history reviewable and makes every public Python module traceable
to either TCLSF, WS-SCRC, their training contract, or their evaluation metrics.

