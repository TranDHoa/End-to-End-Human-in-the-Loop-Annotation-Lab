"""Export the RT-DETR checkpoint to ONNX with the RAW decoder outputs.

The standard Ultralytics ONNX export only exposes the post-processed
detections (``[x1, y1, x2, y2, score, class]``), which discards the class
probabilities. TV5 needs the full probability vector (margin / entropy
sampling), so the graph is exported with a small wrapper that returns the raw
decoder outputs instead:

* ``dec_bboxes`` : (B, 300, 4)  normalised ``cx, cy, w, h``
* ``dec_scores`` : (B, 300, nc) logits

Usage::

    python TV5_ActiveLearning/scripts/export_rtdetr_onnx.py \
        --weights rtdetr-l.pt --out rtdetr-l-raw.onnx --imgsz 640
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _RawDecoder(torch.nn.Module):
    """Expose the raw RT-DETR decoder outputs to the ONNX graph."""

    def __init__(self, net: torch.nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor):
        out = self.net(x)
        raw = out[1]
        dec_bboxes = raw[0].squeeze(0)   # (B, Q, 4)
        dec_scores = raw[1].squeeze(0)   # (B, Q, nc)
        return dec_bboxes, dec_scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export RT-DETR with raw decoder outputs")
    parser.add_argument("--weights", default="rtdetr-l.pt")
    parser.add_argument("--out", default="rtdetr-l-raw.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args(argv)

    from ultralytics import RTDETR

    model = RTDETR(args.weights)
    model.model.eval()
    wrapper = _RawDecoder(model.model).eval()
    dummy = torch.zeros(1, 3, args.imgsz, args.imgsz)
    torch.onnx.export(
        wrapper, dummy, args.out,
        input_names=["images"],
        output_names=["dec_bboxes", "dec_scores"],
        opset_version=args.opset,
        # The batch axis must stay dynamic: TV5 forwards a whole sub-batch in
        # ONE ONNX Runtime call, and a graph frozen at batch=1 would pay the
        # call overhead for every single image.
        dynamic_axes={
            "images": {0: "batch"},
            "dec_bboxes": {0: "batch"},
            "dec_scores": {0: "batch"},
        },
        dynamo=False,
    )
    size_mb = os.path.getsize(args.out) / 1e6
    print(f"exported {args.out} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
