# `.tracks` file structure

Training tracks are HDF5 files written by
[`build_tracks_for_sequences`](../../src/training.jl) (single-mode format).

## One file = one patch type at one scale

`build_tracks_for_sequences(...; patch_type=:logpolar, scale=16)` writes every
patch as the **single** chosen `patch_type` (`:logpolar` | `:cartesian` |
`:original`) at the **single** chosen `scale` (patch half-width in units of σ).
The `output_name` is auto-suffixed `_<patch_type>_s<scale>` so different types /
scales never collide, e.g.:

```
tracks_logpolar_s16.tracks
tracks_cartesian_s16.tracks
```

## Sequences

Every media item × board produces one **tracked** sequence named
`<media>_<uid>`; every board also produces one **anchor** sequence named `<uid>`
holding its GT reference blobs. Anchors have their own sequences, so the
`is_anchor` flag lives on the sequence group (one flag, not one per patch).

Track ids are shared: a tracked sequence's blob `board_offset + i` has its GT
reference at the same id in the board's anchor sequence.

## HDF5 layout

Julia writes `P×P×N` column-major; h5py reads it back transposed as `(N, P, P)`.

```
/sequences/<name>                        group
    @is_anchor        uint8              1 = GT anchor sequence, 0 = tracked
  /tracks                                group
      @patch_type     string             "logpolar" | "cartesian" | "original"
      @scale          float64            patch half-width in σ
    patches           (P, P, N) float32  intensity, values in [0, 1]
    masks             (P, P, N) float32  board∩in-frame mask (see below)
    affine_shapes     (2, 2, N) float32  per-observation ellipse shape matrix
    track_id          (N,)      int32    blob identity per observation
    n_tracks          scalar    int32    number of distinct tracks
    track_lengths     (T,)      int32    observations per track
    coords            (2, N)    float32  blob centre (x, y) as a fraction of the
                                         image width / height (anchors: of the
                                         rendered board image)
    frame_id          (N,)      int32    sampled-frame index (tracked only)
    homographies      (3, 3, F) float64  world → image per detected frame
                                         (after the perspective augmentation)
    view_angles       (F,)      float64  board obliquity (radians)
    homography_frame_ids (F,)   int32    frame index of each homography column
    n_gt_in_image, n_sift_on_board, n_detections_on_board,
    n_detections_in_frame (F,)  int32    per-frame counts (view-angle profile)
  /untracked                             group (tracked sequences only, optional)
    patches           (P, P, M) float32  confuser (unmatched-detection) patches
    masks             (P, P, M) float32  confuser masks (in-frame only)
    coords            (2, M)    float32  confuser centres, as `coords` above
```

`coords` written before 2026-12-01 divided x by the image HEIGHT and y by the
WIDTH; files from then are wrong on non-square frames.

## Masks

Each patch has a companion `P×P` mask marking which pixels genuinely belong to a
board:

- **tracked patches** — `1` where the pixel back-projects onto the board's world
  rectangle (`Rect(bundle, :world)`) **AND** onto a real image pixel; `0` over
  off-board background, image edges, and perspective-warp gray-fill voids.
- **confuser patches** — in-frame validity only (no board association).
- **anchor patches** — in-frame validity against the rendered board image.

The mask is computed by evaluating the same region map `canonicalize` uses on the
`P×P` output grid, recovering each pixel's source sample location, then testing
its in-frame validity and (for tracked patches) board-rectangle membership via
the inverse world→image homography.

## Segmentation sidecar (`.seg.h5`) — predetector training data

Unless `segmentation=false` (`--no-seg`), the same run writes
`<name>_<patch_type>_s<scale>.seg.h5` next to the `.tracks` file: for every
media item, EVERY sampled frame (detections or not), **unaugmented**, and a
label map of the boards in it. Foreground is the region with blobs in it: the
world-space bounding box of the board's blob discs (centre ± cutoff·σ),
projected through the frame's homography — margins and frame marks outside it
are background. The test is per pixel by back-projection, horizon-safe.

```
/                               @schema = "blobboards/seg/v1", @ignore_label = 255
/media/<media>                  group, one per media item (resume key)
    @uids          string[B]    board ids; label k = uids[k] (sorted, run-wide)
    @source        string       media path
    @stride        int64        sampled frame f is video frame 1 + (f-1)·stride (0: photo)
    @max_side      int64        frames were downscaled to this long side
    @source_size   int64[2]     (rows, cols) of the frames before downscaling
    @foreground    string       "blob_bbox"
  images           (H, W, F) uint8    grayscale frame
  labels           (H, W, F) uint8    0 background, k board uids[k], 255 ignore
  frame_idx        (F,)  int32        sampled-frame index (= `.tracks` frame_id)
  video_frame      (F,)  int32        1-based frame number in the video
  homographies     (3,3,B,F) float64  world (mm, y-up) → this image; NaN = absent
  quads            (2,4,B,F) float32  projected blob-box corners (x, y)
  n_inliers        (B, F) int32       0 = absent
  quality          (B, F) float32
  view_angles      (B, F) float32     radians
  areas            (B, F) int32       label pixels per board
  suspicion        (F,)  float32      review priority, higher = look first
  suspicion_flags  (F,)  uint8        reasons: 1 gap (tracked before and after,
                                      not here), 2 isolated, 4 low inliers,
                                      8 area jump (> 2× vs previous frame), 16 tiny,
                                      32 oblique (>70°), 64 no board
```

Pixel coordinates are the detector's: x = column, y = row, the centre of pixel
`[i, j]` (1-based) at `(j, i)`. h5py reads the arrays transposed, e.g.
`images` as `(F, W, H)`.

### Manual review

```bash
julia --project=gpu -t auto examples/training/build_tracks.jl ... --review-dir review/
# or later, for any sidecar(s):
julia --project=. -e 'using BlobBoards; BlobBoards.write_seg_review("review", "tracks_logpolar_s96.seg.h5")'
```

Open `review/review.html` in a browser (it is self-contained, so you can copy
it off a cluster). Frames come sorted by suspicion. `a` accept, `r` reject (the
label is wrong), `m` a board was missed, `space` overlay, `j/k` move.

Annotate a missed board instead of dropping the frame: `e` (edit mode), then
click its four corners. `t` switches to "ignore" polygons, `c` copies the
previous frame's polygons in a video (drag the corners to adjust), `x` deletes.
**Export review.json** saves verdicts and polygons, which `python/blobboards_seg`
reads (`--review review.json`): board polygons become positives, ignore polygons
255.

## Reading (Python)

`blob_dataset.py` lives in `bmvc2026/scripts/training/` — put it on `sys.path`,
or run from that directory.

```python
from blob_dataset import BlobTrackDataset
ds = BlobTrackDataset("tracks_logpolar_s16.tracks")                # (patch, label)
ds = BlobTrackDataset("tracks_logpolar_s16.tracks", with_mask=True) # 2-ch patch+mask
```

## Building

```bash
julia --project=gpu -t auto examples/training/build_tracks.jl \
    VIDEO_DIR BOARD_DIR MODEL.onnx \
    --patch-type logpolar --scale 16 --n-frames 30 --output-dir OUT
```
