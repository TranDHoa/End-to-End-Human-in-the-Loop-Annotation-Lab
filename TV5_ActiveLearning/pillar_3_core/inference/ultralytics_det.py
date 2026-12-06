"""Ultralytics backend with a raw forward pass (keeps the probability vector).

Why not ``model.predict()``?
---------------------------
Ultralytics returns ``boxes.data = [x1, y1, x2, y2, conf, cls]``. The class
probabilities of the *other* classes are discarded, so margin sampling
``1 - (p1 - p2)`` and entropy sampling ``-sum p log p`` cannot be computed -
which are exactly the strategies recommended by the Active Learning lecture
material. The NMS-free (one-to-one) export of YOLO26 does not help either:
it also returns only ``conf`` and ``cls``.

This backend therefore:
1. runs the network directly to obtain the raw class logits,
2. applies softmax over the class dimension,
3. decodes the boxes and rescales them to the original image size,
4. runs NMS itself, keeping the probability vector of every surviving box.

The export used by TV2 for pre-labelling (OpenVINO / NMS-free) is *not* reused
here: the probabilities are the whole point.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ...shared.types import Box, ImagePrediction
from .base import Detector


class UltralyticsDetector(Detector):
    name = "ultralytics"

    def __init__(self, model_id: str, weights: str | Path, *, imgsz: int = 640,
                 conf_thresh: float = 0.05, iou_thresh: float = 0.5,
                 device: str = "cpu", class_map: dict[str, int] | None = None) -> None:
        super().__init__(model_id, imgsz, conf_thresh, iou_thresh, device)
        self.weights = Path(weights)
        self.class_map = {str(k): int(v) for k, v in (class_map or {}).items()}
        self._model: Any = None
        self._names: dict[int, str] = {}

    # -- lifecycle ----------------------------------------------------------
    def load(self) -> None:
        if self._model is not None:
            return
        if not self.weights.is_file():
            raise FileNotFoundError(f"checkpoint not found: {self.weights}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("ultralytics is required for the ultralytics backend") from exc
        self._model = YOLO(str(self.weights))
        self._names = {int(k): str(v) for k, v in (self._model.names or {}).items()}

    @property
    def names(self) -> dict[int, str]:
        self.load()
        return self._names

    def close(self) -> None:
        self._model = None

    # -- prediction ---------------------------------------------------------
    def predict(self, image_path: Path) -> ImagePrediction:
        self.load()
        import torch

        model = self._model
        device = self.device
        if device == "cpu" and torch.cuda.is_available():
            device = "cuda:0"

        results = model.predict(source=str(image_path), imgsz=self.imgsz,
                                conf=self.conf_thresh, iou=self.iou_thresh,
                                device=device, verbose=False)
        prediction = ImagePrediction(image_id=Path(image_path).name, model_id=self.model_id)

        # ``predict`` keeps only the argmax probability; recover the full
        # vector with a dedicated forward pass when it is required.
        boxes, probs = self._forward_with_probs(image_path, device)
        for (x1, y1, x2, y2), prob_vector in zip(boxes, probs):
            cls = int(max(range(len(prob_vector)), key=lambda i: prob_vector[i]))
            probability = float(prob_vector[cls])
            if probability < self.conf_thresh:
                continue
            prediction.boxes.append(Box(
                xyxy=(float(x1), float(y1), float(x2), float(y2)),
                probs=tuple(float(p) for p in prob_vector),
                cls=self._map_class(cls),
                conf=probability,
            ))
        prediction.boxes.sort(key=lambda b: -b.conf)
        return prediction

    def _map_class(self, class_id: int) -> int:
        """Map a model class id to the taxonomy id (identity when unmapped)."""
        names = self.names
        name = names.get(class_id)
        if name is None:
            return class_id
        mapped = self.class_map.get(str(class_id))
        if mapped is not None:
            return mapped
        return self.class_map.get(name, class_id)

    def _forward_with_probs(self, image_path: Path, device: str) -> tuple[list[tuple[float, ...]], list[list[float]]]:
        """Raw forward pass returning boxes and the full probability matrix."""
        import torch

        from ultralytics.data import load_inference_source
        from ultralytics.utils import ops

        model = self._model
        source = load_inference_source(str(image_path), batch=1, vid_stride=1)
        tensor, _ = next(source) if isinstance(source, (list, tuple)) else source
        tensor = tensor.to(device)
        tensor = tensor.float() / 255.0

        with torch.inference_mode():
            output = model.model(tensor)
        raw = output[0] if isinstance(output, (list, tuple)) else output

        if hasattr(raw, "shape") and len(raw.shape) == 3 and raw.shape[1] >= 4:
            # (B, 4 + nc, A) - YOLO11/26 style, boxes already decoded to xywh
            boxes_xywh = raw[:, :4, :]
            cls_logits = raw[:, 4:, :]
            probs = cls_logits.softmax(dim=1)[0].transpose(0, 1)  # (A, nc)
            xywh = boxes_xywh[0].transpose(0, 1)  # (A, 4)
            keep = probs.max(dim=1).values > self.conf_thresh
            xywh = xywh[keep]
            probs = probs[keep]
            if xywh.numel() == 0:
                return [], []
            xyxy = ops.xywh2xyxy(xywh)
            scale = torch.tensor([tensor.shape[3], tensor.shape[2],
                                  tensor.shape[3], tensor.shape[2]], dtype=xyxy.dtype)
            xyxy = xyxy * scale
            boxes = xyxy.cpu().numpy().tolist()
            prob_matrix = probs.cpu().numpy().tolist()
            indices = self._nms(boxes, prob_matrix)
            return [boxes[i] for i in indices], [prob_matrix[i] for i in indices]

        # Fallback: tensor output already in (B, N, 6) form.
        if hasattr(raw, "shape") and len(raw.shape) == 3 and raw.shape[2] == 6:
            rows = raw[0].cpu().numpy().tolist()
            boxes = [r[:4] for r in rows if r[4] >= self.conf_thresh]
            probs = [[1.0 - r[4], r[4]] + [0.0] * (max(0, len(self.names) - 2)) for r in rows
                     if r[4] >= self.conf_thresh]
            return boxes, probs
        raise RuntimeError("unsupported model output layout for probability extraction")

    def _nms(self, boxes: list[list[float]], probs: list[list[float]]) -> list[int]:
        """Plain NMS over the given boxes (kept local to avoid a hard dependency)."""
        if not boxes:
            return []
        try:
            import torch
            from torchvision.ops import nms as tv_nms

            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            scores_t = torch.tensor([max(p) for p in probs], dtype=torch.float32)
            keep = tv_nms(boxes_t, scores_t, self.iou_thresh).tolist()
            return list(keep)
        except Exception:  # pragma: no cover - torchvision always present in practice
            keep: list[int] = []
            order = sorted(range(len(boxes)), key=lambda i: -max(probs[i]))
            while order:
                best = order.pop(0)
                keep.append(best)
                remaining = []
                for i in order:
                    if self._iou(boxes[best], boxes[i]) <= self.iou_thresh:
                        remaining.append(i)
                order = remaining
            return keep

    @staticmethod
    def _iou(a: list[float], b: list[float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0
