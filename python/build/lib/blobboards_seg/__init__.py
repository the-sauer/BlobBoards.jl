"""Learned board predetector: a lightweight segmentation network trained on the
`.seg.h5` sidecars that BlobBoards' `.tracks` builder writes.

The network takes one grayscale frame, (N, 1, H, W) float32 in [0, 1], and
predicts per pixel whether a blob board's blob region is there. It runs before
blob detection, so detection and matching only look where a board is likely.

Modules (torch is imported lazily: `import blobboards_seg` itself needs only numpy):

- `blobboards_seg.dataset`     the sidecar reader, review filter, augmentation
- `blobboards_seg.models`      the model zoo (`build_model`, `MODELS`)
- `blobboards_seg.train`       the training CLI (`python -m blobboards_seg.train`)
- `blobboards_seg.export_onnx` the ONNX export CLI (`python -m blobboards_seg.export_onnx`)
"""

IGNORE_LABEL = 255
SEG_SCHEMA = "blobboards/seg/v1"
