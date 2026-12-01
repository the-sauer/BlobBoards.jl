"""Train the board predetector on `.seg.h5` sidecars.

    pixi run -e train python -m blobboards_seg.train \\
        --data out/tracks_logpolar_s96.seg.h5 --review review/review.json \\
        --model unet_mbv3 --epochs 40 --out runs/unet_mbv3

Loss: BCE + soft Dice over valid (non-ignore) pixels. Validation (by media
item, full frames) reports pixel IoU, BOARD RECALL — the fraction of labelled
boards with at least `--cover` of their area predicted at threshold `--tau`, the
number a predetector lives by (a missed board is lost downstream, a false
positive only costs compute) — and the predicted foreground fraction (the
compute the gate would save). The best checkpoint is chosen by board recall,
then IoU.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from blobboards.seg import IGNORE_LABEL
from blobboards.seg.dataset import AugConfig, SegFrames, filter_frames, index_frames, load_review, split_by_media
from blobboards.seg.models import MODELS, build_model, n_params


def masked_loss(logits, target, valid, dice_weight=1.0, pos_weight=1.0):
    v = valid.float()
    bce = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none", pos_weight=torch.tensor(pos_weight, device=logits.device)
    )
    bce = (bce * v).sum() / v.sum().clamp_min(1)
    p = torch.sigmoid(logits) * v
    t = target * v
    inter = (p * t).sum(dim=(1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) + 1)
    return bce + dice_weight * dice.mean()


@torch.no_grad()
def evaluate(model, loader, device, tau=0.5, cover=0.5, amp=False):
    model.eval()
    inter = union = 0
    boards = hits = 0
    pred_fg = n_valid = 0
    loss_sum, n = 0.0, 0
    for img, target, valid, lab in loader:
        img, target, valid = img.to(device), target.to(device), valid.to(device)
        with torch.autocast(device.type, enabled=amp):
            logits = model(img)
        logits = logits.float()
        loss_sum += masked_loss(logits, target, valid).item()
        n += 1
        pred = (torch.sigmoid(logits) > tau) & valid
        tgt = target.bool() & valid
        inter += (pred & tgt).sum().item()
        union += (pred | tgt).sum().item()
        pred_fg += pred.sum().item()
        n_valid += valid.sum().item()
        lab = lab.to(device)
        for b in range(lab.shape[0]):
            for k in torch.unique(lab[b]).tolist():
                if k in (0, IGNORE_LABEL):
                    continue
                m = lab[b] == k
                boards += 1
                hits += int(pred[b, 0][m].float().mean().item() >= cover)
    model.train()
    return {
        "loss": loss_sum / max(n, 1),
        "iou": inter / max(union, 1),
        "board_recall": hits / boards if boards else float("nan"),
        "n_boards": boards,
        "fg_fraction": pred_fg / max(n_valid, 1),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help=".seg.h5 sidecar(s)")
    ap.add_argument("--review", default=None, help="review.json exported by the review page")
    ap.add_argument("--missed", choices=("drop", "ignore"), default="drop",
                    help="frames marked 'missed': drop them, or keep them with the background ignored")
    ap.add_argument("--reviewed-only", action="store_true", help="train only on reviewed (accepted / missed) frames")
    ap.add_argument("--model", choices=sorted(MODELS), default="unet_mbv3")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--pos-weight", type=float, default=2.0, help="BCE weight of board pixels (recall over precision)")
    ap.add_argument("--dice-weight", type=float, default=1.0)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--cover", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true", help="mixed precision (CUDA)")
    ap.add_argument("--max-steps-per-epoch", type=int, default=None)
    ap.add_argument("--out", default="runs/predetector")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    refs = index_frames(args.data)
    review = load_review(args.review)
    refs, ignore_bg = filter_frames(refs, review, missed=args.missed, reviewed_only=args.reviewed_only)
    train_refs, val_refs = split_by_media(refs, args.val_fraction, args.seed)
    print(f"frames: {len(train_refs)} train / {len(val_refs)} val "
          f"({len(review)} reviewed, {len(ignore_bg)} with background ignored)")
    if not train_refs:
        raise SystemExit("no training frames")

    print(f"hand-annotated polygons on {sum(1 for r in refs if r.key in review.polygons)} frame(s)")
    train_ds = SegFrames(train_refs, ignore_bg=ignore_bg, polygons=review.polygons, aug=AugConfig(crop=args.crop), seed=args.seed)
    val_ds = SegFrames(val_refs, ignore_bg=ignore_bg, polygons=review.polygons)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                          drop_last=len(train_ds) >= args.batch_size, persistent_workers=args.workers > 0,
                          pin_memory=device.type == "cuda")
    # Full frames differ in size between media items: one frame per batch.
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=min(args.workers, 2))

    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    print(f"model {args.model}: {n_params(model) / 1e6:.2f} M parameters on {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_dl) if args.max_steps_per_epoch is None else min(len(train_dl), args.max_steps_per_epoch)
    total = max(1, args.epochs * steps_per_epoch)
    warmup = min(500, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warmup, 1) if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total - warmup, 1)))
    )
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp)
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(out / "tb"))
    except ImportError:  # pragma: no cover
        tb = None

    best = (-1.0, -1.0)
    step = 0
    for epoch in range(args.epochs):
        t0, run_loss, nb = time.time(), 0.0, 0
        for b, (img, target, valid, _) in enumerate(train_dl):
            if b >= steps_per_epoch:
                break
            img, target, valid = img.to(device, non_blocking=True), target.to(device), valid.to(device)
            with torch.autocast(device.type, enabled=args.amp):
                logits = model(img)
            loss = masked_loss(logits.float(), target, valid, args.dice_weight, args.pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item()
            nb += 1
            step += 1
            if tb is not None and step % 20 == 0:
                tb.add_scalar("train/loss", loss.item(), step)
                tb.add_scalar("train/lr", sched.get_last_lr()[0], step)
        metrics = evaluate(model, val_dl, device, args.tau, args.cover, args.amp) if len(val_ds) else {}
        print(f"epoch {epoch + 1}/{args.epochs}  train loss {run_loss / max(nb, 1):.4f}  "
              + "  ".join(f"val {k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items())
              + f"  ({time.time() - t0:.0f}s)")
        if tb is not None:
            for k, v in metrics.items():
                tb.add_scalar(f"val/{k}", v, step)
        ckpt = {"model": args.model, "state_dict": model.state_dict(), "args": vars(args), "epoch": epoch + 1, "metrics": metrics}
        torch.save(ckpt, out / "last.pt")
        score = (metrics.get("board_recall", float("nan")), metrics.get("iou", -1.0))
        score = tuple(-1.0 if (isinstance(s, float) and math.isnan(s)) else s for s in score)
        if score >= best:
            best = score
            torch.save(ckpt, out / "best.pt")
    (out / "summary.json").write_text(json.dumps({"best_board_recall": best[0], "best_iou": best[1], "args": vars(args)}, indent=1))
    print(f"done: best board recall {best[0]:.4f}, IoU {best[1]:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
