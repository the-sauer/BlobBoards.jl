# blobboards_seg — the learned board predetector

A lightweight segmentation network that marks where blob boards are in a frame,
so blob detection and matching can skip the rest. It trains on the `.seg.h5`
sidecars written by BlobBoards' `.tracks` builder. The sidecar format is in
`examples/training/TRACKS_FORMAT.md`.

## 1. Build the data (Julia, GPU)

```bash
julia --project=gpu -t auto examples/training/build_tracks.jl VIDEOS BOARDS MODEL.onnx \
    --output-dir out --review-dir out/review
```

The run writes `out/tracks_logpolar_s96.seg.h5`. It contains every sampled
frame, unaugmented, with a label map of each tracked board's blob region.

## 2. Review the labels

Open `out/review/review.html` in a browser. It is a single file, so you can copy
the folder off the cluster first.

Frames come sorted by suspicion: a board missing between two tracked frames, an
isolated detection, few inliers, a jump in board area, a tiny or very oblique
board, or no board at all.

| key | action |
|-----|--------|
| `a` | accept |
| `r` | reject: the label is wrong |
| `m` | a board in view was not labelled |
| `space` | toggle the overlay |
| `j` / `k` | next / previous frame |

### Annotating missed boards

Instead of dropping a frame with an unlabelled board, you can draw it in:

1. Press `e` to enter edit mode. It switches to the single-frame view.
2. Click the board's 4 corners. The polygon closes on the 4th click and the
   frame is marked **fixed**.
   - `shift`-click adds points to a free polygon; `Enter` closes it.
   - `t` switches the next polygon to **ignore**, for regions that shouldn't be
     learned either way (a board too blurred to tell, a printout on a wall).
3. Adjust a polygon by dragging its corners. `Backspace` removes the last
   point, `x` deletes the polygon under the cursor, `Esc` cancels.
4. For a video, step to the next frame with `j` and press `c` to copy the
   previous frame's polygons, then drag the corners onto the board.

Click **Export review.json** when you are done.

The polygons are stored as image fractions. In training, a board polygon
becomes a positive instance, and it also counts in board recall. An ignore
polygon becomes 255.

If the same boards are missed throughout a video, check first whether they are
in the board directory. If they are, retrack with a lower `--min-inliers`; that
gives exact labels for free.

To rebuild the page later for any sidecars:

```bash
julia --project=. -e 'using BlobBoards; BlobBoards.write_seg_review("review", "a.seg.h5", "b.seg.h5")'
```

## 3. Train

```bash
pixi run -e train python -m blobboards_seg.train \
    --data out/tracks_logpolar_s96.seg.h5 --review review.json \
    --model unet_mbv3 --epochs 40 --amp --out runs/unet_mbv3
```

How the review is applied:

- `reject` drops the frame.
- `missed` drops the frame. With `--missed ignore` it keeps the labelled boards
  and ignores the background.
- `--reviewed-only` trains on reviewed frames only.

The split into train and validation is by media item.

The metrics go to TensorBoard (`runs/*/tb`):

- **board recall**: the share of boards with at least 50 % of their area
  predicted. This is the metric to watch for a gate.
- pixel IoU.
- the predicted foreground fraction.

## 4. Export

```bash
pixi run -e train python -m blobboards_seg.export_onnx runs/unet_mbv3/best.pt predetector.onnx
```

- Input `image`: (N, 1, H, W) float32 in [0, 1].
- Output `prob`: (N, 1, H, W).
- H and W are dynamic and must be multiples of 32.

## Models

| name | params | why |
|------|--------|-----|
| `unet_mbv3` (default) | ~3.6 M | U-Net with a MobileNetV3-Large encoder. The full-resolution decoder keeps small, distant boards, and it uses only simple ONNX ops. |
| `unet_effb0` | ~6.3 M | Stronger encoder, slower. |
| `unet_r18` | ~14 M | Plain, robust reference. |
| `lraspp_mbv3` | ~3.2 M | torchvision LR-ASPP. The cheapest baseline; its 1/8 head gives coarse boundaries, which is fine for a gate. |
| `segformer_b0` | ~3.7 M | MiT-B0. Global context (a "dense blob texture" prior) and a 1/4-resolution head. |

Not implemented but worth trying if latency matters:

- PP-LiteSeg-T / STDC1 and BiSeNetV2, real-time designs with a detail branch.
- Fast-SCNN (~1.1 M).
