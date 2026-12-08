# Enforcing Temporal Consistency in Longitudinal Brain Segmentation
We present SDFSeg, a longitudinal deep learning segmentation framework that enforces temporal consistency through a signed distance function (SDF) loss. Our model does not require subject demographics or longitudinal annotations, can handle variable time gaps and performs inference on any given timepoint independently.


## Repository Structure

```
Models/
├── Baseline_ERC/            # Stage 1: Dice-only model for the entorhinal cortex
├── Baseline_Hippocampus/    # Stage 1: Dice-only model for the hippocampus
├── SDFSeg_ERC/              # Stage 2: SDFSeg model for the entorhinal cortex
└── SDFSeg_Hippocampus/      # Stage 2: SDFSeg model for the hippocampus
```

Each structure has its own Baseline and SDFSeg folders.

### Baseline (Stage 1)
`Baseline_ERC` and `Baseline_Hippocampus` hold our implementation of Stage 1. This model is trained on a labelled dataset using only the Dice loss.

### SDFSeg (Stage 2)
`SDFSeg_ERC` and `SDFSeg_Hippocampus` hold our implementation of the SDFSeg model. It is trained on an unlabelled longitudinal dataset and starts from the best Baseline checkpoint, using pseudo-labels that the Baseline model generates. Training combines the SDF loss with the Dice loss.

> **Note:** Train the Baseline model for a structure before its SDFSeg model, because SDFSeg needs the Baseline checkpoint and pseudo-labels.


## Citation

The citation will be added here once the paper is published.
