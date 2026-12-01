"""Read `.seg.h5` sidecars (written by BlobBoards' `build_tracks_for_sequences`)
for predetector training.

Layout (see examples/training/TRACKS_FORMAT.md). Julia writes column-major, so
h5py sees every array transposed:

    /media/<name>/images   Julia (H, W, F) -> h5py (F, W, H)  uint8
    /media/<name>/labels   Julia (H, W, F) -> h5py (F, W, H)  uint8  0 bg, k board k, 255 ignore
    /media/<name>/frame_idx (F,)  int32   the key `review.json` uses: "<name>/<frame_idx>"

`review.json` (exported by the review page `review.html`), version 2:

    {"version": 2,
     "verdicts": {"<media>/<frame_idx>": "accept" | "reject" | "missed" | "fixed"},
     "polygons": {"<media>/<frame_idx>": [{"cls": "board" | "ignore", "pts": [[fx, fy], ...]}]}}

Polygon points are image fractions in [0, 1] (0 = the left / top EDGE of the
frame). "fixed" means the frame's missed boards were annotated by hand: its
"board" polygons become positives (on top of the tracked labels), "ignore"
polygons become IGNORE_LABEL. A version-1 file is the bare verdicts map.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from . import IGNORE_LABEL, SEG_SCHEMA


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FrameRef:
    file: str
    media: str
    index: int  # position along the F axis
    frame_idx: int  # the sampled-frame index (review key)

    @property
    def key(self) -> str:
        return f"{self.media}/{self.frame_idx}"


VERDICTS = ("accept", "reject", "missed", "fixed")


@dataclass
class Review:
    verdicts: dict[str, str]
    polygons: dict[str, list[dict]]

    def __len__(self):
        return len(self.verdicts)

    def get(self, key, default=None):
        return self.verdicts.get(key, default)


def load_review(path: str | os.PathLike | None) -> Review:
    """The decisions (and hand-drawn polygons) exported by the review page; an
    empty review when `path` is None."""
    if path is None:
        return Review({}, {})
    with open(path) as fh:
        obj = json.load(fh)
    if isinstance(obj, dict) and obj.get("version") == 2:
        review = Review(dict(obj.get("verdicts", {})), dict(obj.get("polygons", {})))
    else:
        review = Review(dict(obj), {})
    bad = set(review.verdicts.values()) - set(VERDICTS)
    if bad:
        raise ValueError(f"{path}: unknown review verdicts {sorted(bad)}")
    for key, polys in review.polygons.items():
        for poly in polys:
            if poly.get("cls") not in ("board", "ignore") or len(poly.get("pts", ())) < 3:
                raise ValueError(f"{path}: bad polygon at {key}: {poly}")
    return review


def rasterize_polygons(lab: np.ndarray, polys) -> np.ndarray:
    """Burn hand-drawn polygons into an (H, W) label map (a copy). Board
    polygons get instance ids counting down from 254 (so board-level recall
    counts each one) and never overwrite tracked boards; ignore polygons set
    IGNORE_LABEL. Points are image fractions (0 = the frame's left/top edge)."""
    from PIL import Image, ImageDraw

    if not polys:
        return lab
    h, w = lab.shape
    out = lab.copy()
    used = set(np.unique(lab).tolist())
    next_id = IGNORE_LABEL - 1
    for poly in sorted(polys, key=lambda p: p["cls"] == "ignore"):   # ignore last: it wins
        # Fraction -> PIL pixel coordinates (pixel centres at integers).
        xy = [(fx * w - 0.5, fy * h - 0.5) for fx, fy in poly["pts"]]
        canvas = Image.new("L", (w, h), 0)
        ImageDraw.Draw(canvas).polygon(xy, fill=1, outline=1)
        m = np.asarray(canvas, dtype=bool)
        if poly["cls"] == "ignore":
            out[m] = IGNORE_LABEL
        else:
            while next_id in used:
                next_id -= 1
            if next_id <= 0:
                raise ValueError("too many board labels in one frame")
            out[m & (out == 0)] = next_id
            used.add(next_id)
    return out


def index_frames(paths) -> list[FrameRef]:
    """Every frame of every media item in the given sidecars."""
    refs = []
    for p in paths:
        p = str(p)
        with h5py.File(p, "r") as f:
            schema = f.attrs.get("schema")
            if isinstance(schema, bytes):
                schema = schema.decode()
            if schema != SEG_SCHEMA:
                raise ValueError(f"{p}: schema {schema!r}, expected {SEG_SCHEMA!r}")
            if "media" not in f:
                continue
            for name in sorted(f["media"].keys()):
                fidx = f["media"][name]["frame_idx"][:]
                refs.extend(FrameRef(p, name, i, int(fi)) for i, fi in enumerate(fidx))
    return refs


def filter_frames(refs, review, *, missed: str = "drop", reviewed_only: bool = False):
    """Apply the review: `reject` drops a frame; `accept` and `fixed` (missed
    boards annotated by hand) keep it; `missed` drops it (`missed="drop"`) or
    keeps it with its background set to ignore (`missed="ignore"`, the boards
    that ARE labelled still teach the positives). Returns `(refs, ignore_bg)`
    where `ignore_bg` is the set of keys whose background is ignored."""
    if missed not in ("drop", "ignore"):
        raise ValueError(f"missed must be 'drop' or 'ignore', got {missed!r}")
    out, ignore_bg = [], set()
    for r in refs:
        v = review.get(r.key)
        if v == "reject" or (v is None and reviewed_only):
            continue
        if v == "missed":
            if missed == "drop":
                continue
            ignore_bg.add(r.key)
        out.append(r)
    return out, ignore_bg


def split_by_media(refs, val_fraction: float = 0.15, seed: int = 0):
    """Train/val split by MEDIA ITEM, never by frame: neighbouring frames of one
    video are near-duplicates and would leak across the split."""
    media = sorted({(r.file, r.media) for r in refs})
    rng = random.Random(seed)
    rng.shuffle(media)
    n_val = max(1, round(val_fraction * len(media))) if len(media) > 1 and val_fraction > 0 else 0
    val = set(media[:n_val])
    return [r for r in refs if (r.file, r.media) not in val], [r for r in refs if (r.file, r.media) in val]


# --------------------------------------------------------------------------- #
# Augmentation (pure torch, CPU, per sample)
# --------------------------------------------------------------------------- #


@dataclass
class AugConfig:
    crop: int = 512
    scale_range: tuple[float, float] = (0.35, 1.6)  # zoom of the crop window
    p_board_centre: float = 0.6  # centre the crop on a board pixel when one exists
    max_rotation_deg: float = 20.0
    perspective: float = 0.25  # corner jitter as a fraction of the crop
    p_downsample: float = 0.5  # resolution loss (mimics the Julia `_augment_frame`)
    p_blur: float = 0.3
    blur_sigma_max: float = 2.0
    p_flip: float = 0.5
    gamma_range: tuple[float, float] = (0.6, 1.6)
    contrast_range: tuple[float, float] = (0.6, 1.4)
    brightness: float = 0.15
    noise_max: float = 0.04


def _homography_from_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The 3x3 H with dst ~ H src (4 point correspondences, DLT)."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def _warp(img: torch.Tensor, lab: torch.Tensor, H_out_to_src: np.ndarray, out: int, fill: float):
    """Sample a (out x out) view through H (output pixel -> source pixel, both in
    0-based pixel-centre coordinates). Image bilinear, labels nearest; samples
    outside the source get `fill` / IGNORE_LABEL."""
    h, w = img.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(out, dtype=torch.float64), torch.arange(out, dtype=torch.float64), indexing="ij")
    P = torch.stack([xs.flatten(), ys.flatten(), torch.ones(out * out, dtype=torch.float64)])
    Q = torch.from_numpy(H_out_to_src) @ P
    sx, sy = Q[0] / Q[2], Q[1] / Q[2]
    behind = Q[2] <= 0
    gx = (2 * sx + 1) / w - 1  # align_corners=False normalisation
    gy = (2 * sy + 1) / h - 1
    grid = torch.stack([gx, gy], -1).reshape(1, out, out, 2).float()
    grid[behind.reshape(1, out, out)] = 2.0  # off the image
    im = F.grid_sample(img[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    inside = F.grid_sample(torch.ones(1, 1, h, w), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0] > 0.5
    lb = F.grid_sample(lab[None, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]
    lb = lb.round().to(torch.uint8)
    lb[~inside] = IGNORE_LABEL
    im[~inside] = fill
    return im, lb


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.05:
        return x
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    x = x[None, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return x[0, 0]


def augment(img: torch.Tensor, lab: torch.Tensor, cfg: AugConfig, rng: random.Random):
    """A random (crop x crop) training view of one frame: geometric warp (zoom,
    rotation, perspective, flip — label follows exactly), then photometric and
    resolution-loss augmentation of the image alone."""
    h, w = img.shape
    c = cfg.crop
    # Crop centre: on a board pixel with probability p_board_centre.
    fg = torch.nonzero((lab > 0) & (lab != IGNORE_LABEL))
    if len(fg) and rng.random() < cfg.p_board_centre:
        cy, cx = fg[rng.randrange(len(fg))].tolist()
    else:
        cy, cx = rng.uniform(0, h - 1), rng.uniform(0, w - 1)
    # Source window side: zoom relative to the crop.
    side = c / rng.uniform(*cfg.scale_range)
    th = math.radians(rng.uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg))
    half = side / 2
    base = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    jitter = np.array([[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(4)]) * cfg.perspective * half
    src = (base + jitter) @ R.T + np.array([cx, cy])
    dst = np.array([[0, 0], [c - 1, 0], [c - 1, c - 1], [0, c - 1]], dtype=np.float64)
    if rng.random() < cfg.p_flip:
        dst = dst[[1, 0, 3, 2]]
    H = _homography_from_points(dst, src)  # output -> source
    im, lb = _warp(img, lab, H, c, fill=rng.uniform(0, 1))

    # Resolution loss: down then up (0.5 / 0.25 / 0.125), as the descriptor tracks do.
    if rng.random() < cfg.p_downsample:
        f = rng.choice((0.5, 0.25, 0.125))
        small = F.interpolate(im[None, None], scale_factor=f, mode="area")
        im = F.interpolate(small, size=(c, c), mode="bilinear", align_corners=False)[0, 0]
    if rng.random() < cfg.p_blur:
        im = _gaussian_blur(im, rng.uniform(0.3, cfg.blur_sigma_max))
    # Photometric.
    im = im.clamp(0, 1) ** rng.uniform(*cfg.gamma_range)
    m = im.mean()
    im = (im - m) * rng.uniform(*cfg.contrast_range) + m + rng.uniform(-cfg.brightness, cfg.brightness)
    if cfg.noise_max > 0:
        im = im + torch.randn_like(im) * rng.uniform(0, cfg.noise_max)
    return im.clamp(0, 1), lb


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


class SegFrames(Dataset):
    """Frames of `.seg.h5` sidecars as `(image (1,H,W) float32 in [0,1],
    target (1,H,W) float32 {0,1}, valid (1,H,W) bool, labels (H,W) uint8)`.

    `labels` keeps the board instances (for board-level recall); `valid` is False
    where the label is IGNORE_LABEL. With `aug` set the sample is a random
    augmented crop; without it, the whole frame padded to a multiple of `pad_to`
    (padding is invalid)."""

    def __init__(self, refs, *, ignore_bg=frozenset(), polygons=None, aug: AugConfig | None = None, pad_to: int = 32, seed: int | None = None):
        self.refs = list(refs)
        self.ignore_bg = set(ignore_bg)
        self.polygons = dict(polygons or {})
        self.aug = aug
        self.pad_to = pad_to
        self.seed = seed
        self._files: dict[str, h5py.File] = {}
        self._pid = None

    def __len__(self):
        return len(self.refs)

    def _file(self, path):
        # h5py handles do not survive fork: reopen per worker process.
        if self._pid != os.getpid():
            self._files, self._pid = {}, os.getpid()
        if path not in self._files:
            self._files[path] = h5py.File(path, "r")
        return self._files[path]

    def read(self, i):
        r = self.refs[i]
        g = self._file(r.file)["media"][r.media]
        img = np.ascontiguousarray(g["images"][r.index].T)  # (H, W)
        lab = np.ascontiguousarray(g["labels"][r.index].T)
        lab = rasterize_polygons(lab, self.polygons.get(r.key))
        if r.key in self.ignore_bg:
            lab = lab.copy()
            lab[lab == 0] = IGNORE_LABEL
        return torch.from_numpy(img).float() / 255.0, torch.from_numpy(lab)

    def __getitem__(self, i):
        img, lab = self.read(i)
        if self.aug is not None:
            rng = random.Random(None if self.seed is None else hash((self.seed, i, torch.initial_seed())))
            img, lab = augment(img, lab, self.aug, rng)
        else:
            h, w = img.shape
            ph, pw = (-h) % self.pad_to, (-w) % self.pad_to
            if ph or pw:
                img = F.pad(img, (0, pw, 0, ph), value=0.0)
                lab = F.pad(lab, (0, pw, 0, ph), value=IGNORE_LABEL)
        valid = lab != IGNORE_LABEL
        target = ((lab > 0) & valid).float()
        return img[None], target[None], valid[None], lab
