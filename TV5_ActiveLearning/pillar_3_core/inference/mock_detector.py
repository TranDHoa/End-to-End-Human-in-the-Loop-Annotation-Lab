"""Mock backend: deterministic pseudo-detections without a trained model.

Used by the test fixture (Pillar 1) and by the offline demo. The boxes are
derived deterministically from the image content, so the pipeline can run on
any image folder.

Every box carries a full class-probability vector, so margin and entropy
sampling behave exactly as with a real model.

This backend stands in for the **TV4 checkpoint**, never for the TV2
pre-label: the pre-label file is not a scoring input of Module 5 (see
``TV5-SPEC-input.md`` §0). The invariant is pinned by
``tests/test_module5.py::TestArchitectureInvariants``.
"""
from __future__ import annotations

import hashlib
import random
import zlib
from pathlib import Path
from typing import Any

from ...shared.types import Box, ImagePrediction
from .base import Detector

CLASS_NAMES = ["car", "bus", "truck", "traffic sign", "traffic light", "pedestrian"]


class MockDetector(Detector):
    name = "mock"

    def __init__(self, model_id: str, *, root: Path | None = None,
                 n_classes: int = len(CLASS_NAMES), seed: int = 42,
                 conf_thresh: float = 0.05, iou_thresh: float = 0.5) -> None:
        super().__init__(model_id, 640, conf_thresh, iou_thresh, "cpu")
        self.root = Path(root) if root else None
        self.n_classes = n_classes
        self.seed = seed

    def predict(self, image_path: Path) -> ImagePrediction:
        key = Path(image_path).name.casefold()
        prediction = ImagePrediction(image_id=key, model_id=self.model_id)
        raw_boxes = self._synthesise(image_path)
        for item in raw_boxes:
            probs = [float(p) for p in item.get("probs", [])]
            if len(probs) < self.n_classes:
                probs = probs + [0.0] * (self.n_classes - len(probs))
            probs = probs[: self.n_classes]
            cls = int(item.get("cls", max(range(len(probs)), key=lambda i: probs[i])))
            conf = float(item.get("conf", probs[cls] if probs else 0.0))
            if conf < self.conf_thresh:
                continue
            xyxy = [float(v) for v in item.get("xyxy", [0, 0, 0, 0])]
            width, height = self._image_size(image_path)
            if max(xyxy) <= 1.5:  # normalised coordinates -> pixels
                xyxy = [xyxy[0] * width, xyxy[1] * height, xyxy[2] * width, xyxy[3] * height]
            prediction.boxes.append(Box(xyxy=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                                        probs=tuple(probs), cls=cls, conf=conf))
        prediction.boxes.sort(key=lambda b: -b.conf)
        return prediction

    @staticmethod
    def _image_size(image_path: Path) -> tuple[int, int]:
        try:
            from PIL import Image

            with Image.open(image_path) as image:
                return int(image.width), int(image.height)
        except Exception:
            return 1280, 720

    def _synthesise(self, image_path: Path) -> list[dict[str, Any]]:
        """Derive deterministic boxes from the image bytes.

        The image content is hashed; the hash drives the number of boxes, their
        sizes and their confidence. The result is stable across runs and
        machines, which is what the tests need.
        """
        try:
            data = Path(image_path).read_bytes()
        except OSError:
            data = b""
        digest = hashlib.sha256(data).hexdigest()
        rng = random.Random(int(digest[:16], 16) ^ self.seed)
        count = rng.randrange(0, 6)
        boxes: list[dict[str, Any]] = []
        for _ in range(count):
            cls = rng.randrange(self.n_classes)
            w = rng.uniform(0.03, 0.28)
            h = rng.uniform(0.04, 0.32)
            cx = rng.uniform(w / 2, 1 - w / 2)
            cy = rng.uniform(h / 2, 1 - h / 2)
            conf = rng.choice([rng.uniform(0.85, 0.99), rng.uniform(0.5, 0.85), rng.uniform(0.08, 0.5)])
            probs = [0.0] * self.n_classes
            probs[cls] = conf
            leftover = 1.0 - conf
            others = [i for i in range(self.n_classes) if i != cls]
            rival = rng.choice(others) if rng.random() < 0.45 else None
            if rival is not None:
                probs[rival] = leftover * rng.uniform(0.55, 0.95)
                rest = leftover - probs[rival]
            else:
                rest = leftover
            share = rest / max(1, len(others))
            for i in others:
                probs[i] += share * rng.uniform(0.5, 1.5)
            total = sum(probs) or 1.0
            probs = [p / total for p in probs]
            boxes.append({"cls": cls, "probs": probs, "conf": probs[cls],
                          "xyxy": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]})
        return boxes


def build_detector(spec: Any, *, root: Path | None = None, n_classes: int = 6,
                   device_threads: int | None = None):
    """Instantiate the backend matching the model specification.

    ``spec.framework`` selects the backend; ``ultralytics`` is used when a
    checkpoint exists, otherwise the mock backend is used (and the caller is
    warned about it).

    ``device_threads`` bounds the number of threads the backend may open.
    It must be adapted to the number of worker processes: with N workers each
    opening K threads, the machine runs N*K threads on the same cores.
    """
    framework = getattr(spec, "framework", "ultralytics")
    weights = Path(getattr(spec, "path", ""))
    if framework == "mock":
        # Derive the seed from the model id so that two mock models disagree
        # with each other - otherwise the disagreement signal is untested.
        seed = zlib.crc32(spec.id.encode("utf-8")) % (2 ** 31)
        return MockDetector(spec.id, root=root, n_classes=n_classes, seed=seed,
                            conf_thresh=spec.conf_thresh, iou_thresh=spec.iou_thresh)
    if framework in ("rtdetr", "ultralytics_rtdetr"):
        from .rtdetr_det import RTDETRDetector

        return RTDETRDetector(spec.id, weights, imgsz=spec.imgsz,
                              conf_thresh=spec.conf_thresh, iou_thresh=spec.iou_thresh,
                              device=spec.device, class_map=spec.class_map,
                              n_classes=n_classes,
                              cache_dir=getattr(spec, "cache_dir", None),
                              device_threads=device_threads)
    if not weights.is_file():
        raise FileNotFoundError(
            f"checkpoint not found: {weights}. "
            "Use a mock dataset (mode=mock) or wait for TV4 to publish the model."
        )
    from .ultralytics_det import UltralyticsDetector

    return UltralyticsDetector(spec.id, weights, imgsz=spec.imgsz,
                               conf_thresh=spec.conf_thresh, iou_thresh=spec.iou_thresh,
                               device=spec.device, class_map=spec.class_map,
                               n_classes=n_classes,
                               cache_dir=getattr(spec, "cache_dir", None))
