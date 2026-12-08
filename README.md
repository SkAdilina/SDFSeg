# Enforcing Temporal Consistency in Longitudinal Brain Segmentation
We present SDFSeg, a longitudinal deep learning segmentation framework that enforces temporal consistency through a signed distance function (SDF) loss. Our model does not require subject demographics or longitudinal annotations, can handle variable time gaps and performs inference on any given timepoint independently.


# The Codes

###  Baseline 
This folder contains our implementation of the Stage 1 of the model that uses only the Dice loss and trains on a labelled dataset.

###  SDFSeg 
This folder contains our implementation of the SDFSeg model which trains on a unlabelled longitudinal dataset. It used the best model checkpoint and pseudo-labels generated from Baseline. SDF loss is integrated with the Dice loss for this model. 




> The citation for this work will be made available when it is published after the MICCAI conference.
