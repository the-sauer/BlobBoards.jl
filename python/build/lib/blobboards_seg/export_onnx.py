"""Export a trained predetector checkpoint to ONNX.

    pixi run -e train python -m blobboards_seg.export_onnx runs/unet_mbv3/best.pt predetector.onnx

The graph takes `image` (N, 1, H, W) float32 in [0, 1] (raw grayscale; the
normalisation is inside) and returns `prob` (N, 1, H, W), the sigmoid board
probability. H and W are dynamic but must be multiples of 32 (pad the frame).
The export is checked with `onnx.checker`; when onnxruntime is installed it is
also run and compared against torch, and with `--cuda` the CUDA execution
provider is required (no CPU-EP fallback nodes, which would cut the graph into
CPU islands as the old descriptor export did).
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn

from .models import build_model


class WithSigmoid(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        return torch.sigmoid(self.net(image))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("output")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--height", type=int, default=576, help="trace / check height (multiple of 32)")
    ap.add_argument("--width", type=int, default=1024, help="trace / check width (multiple of 32)")
    ap.add_argument("--cuda", action="store_true", help="require onnxruntime's CUDA execution provider in the check")
    args = ap.parse_args(argv)
    if args.height % 32 or args.width % 32:
        raise SystemExit("--height and --width must be multiples of 32")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    net = build_model(ckpt["model"], pretrained=False)
    net.load_state_dict(ckpt["state_dict"])
    model = WithSigmoid(net).eval()
    x = torch.rand(1, 1, args.height, args.width)
    torch.onnx.export(
        model, (x,), args.output, input_names=["image"], output_names=["prob"], opset_version=args.opset,
        dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"}, "prob": {0: "batch", 2: "height", 3: "width"}},
        dynamo=False,
    )
    import onnx

    onnx.checker.check_model(onnx.load(args.output))
    print(f"exported {ckpt['model']} (epoch {ckpt.get('epoch')}) -> {args.output}")

    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed: skipped the runtime check")
        return
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.cuda else ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    sess = ort.InferenceSession(args.output, so, providers=providers)
    if args.cuda and "CUDAExecutionProvider" not in sess.get_providers():
        raise SystemExit("CUDA execution provider unavailable")
    for h, w in ((args.height, args.width), (args.height // 2, args.width // 2 + 32)):
        xi = torch.rand(1, 1, h, w)
        ref = model(xi).detach().numpy()
        got = sess.run(["prob"], {"image": xi.numpy()})[0]
        err = float(np.abs(ref - got).max())
        print(f"  {h}x{w}: max |onnx - torch| = {err:.2e}")
        if err > 1e-3:
            raise SystemExit("ONNX output deviates from torch")


if __name__ == "__main__":
    main()
