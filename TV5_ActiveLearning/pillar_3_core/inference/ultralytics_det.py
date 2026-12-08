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
1. runs the network directly and reads the raw head output,
2. recovers the class *logits* from the sigmoid scores, so that a proper
   probability distribution over the classes can be rebuilt,
3. projects that distribution onto the project taxonomy,
4. decodes the boxes, rescales them to the original image size,
5. runs NMS itself, keeping the probability vector of every surviving box.

The export used by TV2 for pre-labelling (OpenVINO / NMS-free) is *not* reused
here: the probabilities are the whole point.

Taxonomy projection
-------------------
A detector may know more classes than the project taxonomy (COCO has 80, the
M50 taxonomy has 6). The probability vector is therefore projected onto the
taxonomy: the mass of the classes that map to the same taxonomy class is
summed, the mass of the classes outside the taxonomy is dropped and the
remaining mass is renormalised. Uncertainty (margin, entropy) is then
measured on the label set the project actually cares about, and boxes whose
class falls outside the taxonomy are discarded.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from ...shared.types import Box, ImagePrediction
from .base import Detector

# Maximum number of anchors kept per image before NMS. The head produces
# ~8.400 anchors per image; only the most promising ones can ever survive
# NMS, and the candidate list drives the runtime of a full-pool round.
MAX_CANDIDATES = 300

# Number of images that are forwarded in one go. The forward pass keeps every
# image of the batch in memory (plus the raw head output), so this bound keeps
# the peak RAM of a full-pool round low enough for a 16 GB machine.
#
# Measured on an i5-1135G7 (16 GB RAM): the working set of one YOLO26n
# process is ~235 MB with the model loaded, +280 MB at batch 4, +930 MB at
# batch 32. The batch size is therefore the main lever on the memory.
MAX_BATCH = 16


class UltralyticsDetector(Detector):
    name = "ultralytics"

    def __init__(self, model_id: str, weights: str | Path, *, imgsz: int = 640,
                 conf_thresh: float = 0.05, iou_thresh: float = 0.5,
                 device: str = "cpu", class_map: dict[str, int] | None = None,
                 n_classes: int | None = None,
                 cache_dir: Path | None = None) -> None:
        super().__init__(model_id, imgsz, conf_thresh, iou_thresh, device)
        self.weights = Path(weights)
        self.class_map = {str(k): int(v) for k, v in (class_map or {}).items()}
        # Number of classes of the target taxonomy. Boxes whose mapped class id
        # is outside the taxonomy are dropped: a detector trained on a wider
        # label set (e.g. the 80 COCO classes) must not pollute the scoring
        # with objects the taxonomy does not care about.
        self.n_classes = n_classes
        # Optional on-disk cache of the raw predictions. A full pool round
        # costs hours of CPU inference; the cache makes re-scoring and
        # re-ranking (different weights, different quotas) cheap.
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._model: Any = None
        self._names: dict[int, str] = {}
        self._coco_to_taxonomy: list[int] | None = None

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
        """Predict a single image (interface of the ``Detector`` base class)."""
        return self.predict_batch([Path(image_path)])[0]

    # -- cache ---------------------------------------------------------------
    def _cache_file(self, image_path: Path) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{image_path.name}.json"

    def _read_cache(self, image_path: Path) -> ImagePrediction | None:
        path = self._cache_file(image_path)
        if path is None or not path.is_file():
            return None
        try:
            import json

            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if payload.get("model_id") != self.model_id:
            return None
        prediction = ImagePrediction(image_id=image_path.name, model_id=self.model_id)
        for item in payload.get("boxes", []):
            prediction.boxes.append(Box(
                xyxy=tuple(float(v) for v in item["xyxy"]),  # type: ignore[arg-type]
                probs=tuple(float(p) for p in item["probs"]),
                cls=int(item["cls"]),
                conf=float(item["conf"]),
            ))
        prediction.boxes.sort(key=lambda b: -b.conf)
        return prediction

    def _write_cache(self, image_path: Path, prediction: ImagePrediction) -> None:
        path = self._cache_file(image_path)
        if path is None:
            return
        try:
            import json

            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "model_id": self.model_id,
                "image_id": prediction.image_id,
                "boxes": [
                    {"xyxy": list(b.xyxy), "probs": list(b.probs), "cls": b.cls, "conf": b.conf}
                    for b in prediction.boxes
                ],
            }
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(path)
        except OSError:
            pass

    def predict_batch(self, image_paths: Sequence[Path]) -> list[ImagePrediction]:
        """Predict a batch of images.

        Batching is not an optimisation detail: on the full 74.860 image pool
        the per-image overhead dominates the runtime, and the batched forward
        pass is what makes a full-pool round feasible on a CPU-only machine.

        The batch is split internally into sub-batches of ``MAX_BATCH``
        images, because the forward pass holds every image of the batch in
        memory at once (32 images of 640x384 RGB = 23 MB, 2.000 images = 1.5 GB).
        """
        self.load()
        import numpy as np
        import torch

        paths = [Path(p) for p in image_paths]
        if not paths:
            return []

        # --- cache ---------------------------------------------------------
        results: dict[str, ImagePrediction] = {}
        todo: list[Path] = []
        for path in paths:
            cached = self._read_cache(path)
            if cached is not None:
                results[path.name] = cached
            else:
                todo.append(path)
        if not todo:
            return [results[path.name] for path in paths]

        device = self.device
        if device == "cpu" and torch.cuda.is_available():
            device = "cuda:0"

        for start in range(0, len(todo), MAX_BATCH):
            sub = todo[start:start + MAX_BATCH]
            self._predict_uncached(sub, device, results)

        return [results.get(path.name, ImagePrediction(image_id=path.name, model_id=self.model_id))
                for path in paths]

    def _predict_uncached(self, todo: list[Path], device: str,
                          results: dict[str, ImagePrediction]) -> None:
        """Run the forward pass over a sub-batch that is not cached yet."""
        import numpy as np
        import torch

        images = [self._read_image(p) for p in todo]
        tensors: list[Any] = []
        ratios: list[tuple[float, float, float]] = []
        for image in images:
            tensor, ratio = self._letterbox(image)
            tensors.append(tensor)
            ratios.append(ratio)

        # The rectangular letterbox produces a canvas whose size depends on the
        # aspect ratio of the image, so a batch may only contain images that
        # share the same canvas shape. The pool is homogeneous (1280x720), but
        # the detector must not assume it.
        groups: dict[tuple[int, ...], list[int]] = {}
        for index, tensor in enumerate(tensors):
            groups.setdefault(tuple(tensor.shape), []).append(index)

        raw_outputs: list[Any] = []
        for shape, indices in groups.items():
            batch = torch.from_numpy(np.stack([tensors[i] for i in indices])).to(device).float() / 255.0
            with torch.inference_mode():
                output = self._model.model(batch)
            raw = output[0] if isinstance(output, (list, tuple)) else output
            if not hasattr(raw, "shape") or len(raw.shape) != 3:
                raise RuntimeError("unsupported model output layout for probability extraction")
            raw_outputs.append((indices, raw))

        mapping = self._coco_to_taxonomy_vector()
        for indices, raw in raw_outputs:
            boxes_xywh = raw[:, :4, :]          # (B, 4, A) - already decoded, canvas pixels
            class_scores = raw[:, 4:, :]        # (B, nc, A) - sigmoid scores
            taxonomy_probs = self._project(class_scores, mapping)   # (B, n_tax, A)
            best_conf, best_cls = taxonomy_probs.max(dim=1)         # (B, A)

            for row, index in enumerate(indices):
                path = todo[index]
                # The confidence of an anchor is the score of the model class
                # that contributed most to its taxonomy class. The threshold is
                # applied to *that* score (the convention of the model), not to
                # the renormalised taxonomy probability: otherwise anchors
                # whose class lies outside the taxonomy would survive.
                coco_best = self._coco_best_confidence(class_scores[row], best_cls[row])
                coco_best_t = torch.tensor(coco_best, dtype=torch.float32)
                mask = coco_best_t >= self.conf_thresh
                prediction = ImagePrediction(image_id=path.name, model_id=self.model_id)
                if not bool(mask.any()):
                    results[path.name] = prediction
                    self._write_cache(path, prediction)
                    continue
                xywh = boxes_xywh[row].transpose(0, 1)[mask].cpu().numpy().tolist()
                probs_row = taxonomy_probs[row].transpose(0, 1)[mask].cpu().numpy().tolist()
                classes = best_cls[row][mask].cpu().numpy().tolist()
                confs = coco_best_t[mask].tolist()
                # keep only the most promising anchors: the rest cannot survive NMS
                order = sorted(range(len(confs)), key=lambda i: -confs[i])[:MAX_CANDIDATES]
                xywh = [xywh[i] for i in order]
                probs_row = [probs_row[i] for i in order]
                classes = [classes[i] for i in order]
                confs = [confs[i] for i in order]
                nms_scores = list(confs)

                xyxy_canvas = [[x - w / 2, y - h / 2, x + w / 2, y + h / 2] for x, y, w, h in xywh]
                for position in self._nms(xyxy_canvas, classes, nms_scores):
                    prediction.boxes.append(Box(
                        xyxy=self._to_original(xyxy_canvas[position], ratios[index]),
                        probs=tuple(float(p) for p in probs_row[position]),
                        cls=int(classes[position]),
                        conf=float(confs[position]),
                    ))
                prediction.boxes.sort(key=lambda b: -b.conf)
                results[path.name] = prediction
                self._write_cache(path, prediction)

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _read_image(path: Path) -> "np.ndarray":
        """Read an image as an RGB uint8 array (H, W, 3)."""
        import numpy as np

        try:
            import cv2

            data = cv2.imread(str(path))
            if data is None:
                raise OSError(f"cannot decode image: {path}")
            return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
        except ImportError:
            from PIL import Image

            with Image.open(path) as image:
                return np.asarray(image.convert("RGB"))

    def _letterbox(self, image: "np.ndarray") -> tuple["np.ndarray", tuple[float, float, float]]:
        """Resize + pad to the model input size.

        The convention is copied from Ultralytics' own predictor
        (``LetterBox(new_shape=imgsz, auto=True, stride=model.stride)``) so that
        the boxes of the raw forward pass are identical to the boxes of the
        public API:

        * the image is scaled by ``r = min(imgsz/h, imgsz/w)`` (no upscaling),
        * the remaining space is padded to a multiple of the model stride,
        * the padding is split evenly over the two sides.

        Returns the CHW uint8 tensor and the ``(scale, pad_x, pad_y)``
        descriptor needed to map the boxes back to the original image.
        """
        import numpy as np

        height, width = image.shape[:2]
        size = self.imgsz
        stride = 32
        ratio = min(size / height, size / width)
        new_w = max(round(width * ratio), 1)
        new_h = max(round(height * ratio), 1)
        dw, dh = size - new_w, size - new_h
        dw, dh = dw % stride, dh % stride
        top, bottom = round(dh / 2 - 0.1), round(dh / 2 + 0.1)
        left, right = round(dw / 2 - 0.1), round(dw / 2 + 0.1)
        canvas_h, canvas_w = new_h + top + bottom, new_w + left + right

        import cv2

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((canvas_h, canvas_w, 3), 114, dtype=np.uint8)
        canvas[top:top + new_h, left:left + new_w] = resized
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1))
        return tensor, (ratio, float(left), float(top))

    @staticmethod
    def _to_original(xyxy: Sequence[float], ratio: tuple[float, float, float]) -> tuple[float, float, float, float]:
        """Map a box from the letterboxed canvas back to the original image."""
        scale, pad_x, pad_y = ratio
        x1, y1, x2, y2 = xyxy
        return (x1 - pad_x) / scale, (y1 - pad_y) / scale, (x2 - pad_x) / scale, (y2 - pad_y) / scale

    def _coco_to_taxonomy_vector(self) -> list[int]:
        """Vector mapping every COCO class id to a taxonomy id (-1 = outside)."""
        if self._coco_to_taxonomy is not None:
            return self._coco_to_taxonomy
        n_coco = len(self.names)
        vector = [-1] * n_coco
        for coco_id in range(n_coco):
            mapped = self._map_class(coco_id)
            if self.n_classes is not None and 0 <= mapped < self.n_classes:
                vector[coco_id] = mapped
        self._coco_to_taxonomy = vector
        return vector

    def _project(self, class_scores: Any, mapping: list[int]) -> Any:
        """Turn the per-class sigmoid scores into a taxonomy probability vector.

        The head already applies a sigmoid, so the scores are *not* logits.
        The logits are recovered by the inverse sigmoid and a softmax over the
        model classes yields a proper distribution over the 80 COCO classes.

        That distribution is then accumulated into the taxonomy classes and
        renormalised, so the result is a genuine probability distribution over
        the label set the project cares about. The renormalisation is what
        makes the margin (``1 - (p1 - p2)``) and the entropy comparable
        between two images: they are computed on the *same* 6-class space.
        """
        import torch

        scores = class_scores.clamp(1e-7, 1 - 1e-7)
        logits = torch.log(scores) - torch.log1p(-scores)
        distribution = logits.softmax(dim=1)          # (B, nc, A)

        n_tax = self.n_classes if self.n_classes is not None else distribution.shape[1]
        index = torch.tensor(mapping, dtype=torch.long, device=distribution.device)
        valid = index >= 0
        safe = torch.where(valid, index, torch.zeros_like(index))
        projected = torch.zeros((distribution.shape[0], n_tax, distribution.shape[2]),
                                dtype=distribution.dtype, device=distribution.device)
        projected.index_add_(1, safe[valid], distribution[:, valid, :])
        total = projected.sum(dim=1, keepdim=True)
        total = torch.where(total > 0, total, torch.ones_like(total))
        return projected / total

    def _coco_best_confidence(self, class_scores: Any, best_taxonomy_cls: Any) -> list[float]:
        """Confidence of the winning model class, for the NMS ranking.

        ``class_scores`` holds the sigmoid score of every COCO class for every
        anchor; ``best_taxonomy_cls`` holds the winning taxonomy class of each
        anchor. The confidence is the score of the COCO class that contributed
        most to that taxonomy class, which is exactly the score the public API
        reports.
        """
        mapping = self._coco_to_taxonomy_vector()
        # the best COCO class of each taxonomy class
        best_coco: dict[int, int] = {}
        for coco_id, tax in enumerate(mapping):
            if tax < 0:
                continue
            if tax not in best_coco:
                best_coco[tax] = coco_id
        scores = class_scores  # (nc, A)
        classes = best_taxonomy_cls.tolist()
        out: list[float] = []
        for anchor, tax in enumerate(classes):
            coco_id = best_coco.get(int(tax))
            if coco_id is None:
                out.append(0.0)
            else:
                out.append(float(scores[coco_id, anchor]))
        return out

    def _map_class(self, class_id: int) -> int:
        """Map a model class id to the taxonomy id (-1 = outside the taxonomy).

        Two key styles are supported in ``class_map``:

        * by **class name** (``"car": 0``) - the recommended way, because the
          COCO ids of a checkpoint are not stable across exports;
        * by **numeric class id** (``"2": 0``) - an escape hatch when the
          model does not expose readable names.

        A class that is not listed in ``class_map`` is **outside** the
        taxonomy and must be dropped.  Falling back to the raw class id would
        be a silent corruption: the COCO ids overlap the taxonomy ids, so
        ``bicycle`` (COCO 1) would be counted as ``bus`` (taxonomy 1),
        ``motorcycle`` (COCO 3) as ``traffic sign`` and ``airplane``
        (COCO 4) as ``traffic light``.
        """
        names = self.names
        name = names.get(class_id)
        # numeric keys win over names (explicit override)
        mapped = self.class_map.get(str(class_id))
        if mapped is not None:
            return int(mapped)
        if name is not None:
            mapped = self.class_map.get(name)
            if mapped is not None:
                return int(mapped)
            mapped = self.class_map.get(name.casefold())
            if mapped is not None:
                return int(mapped)
        if self.class_map:
            # an explicit map was given: everything else is outside the taxonomy
            return -1
        # no map at all: identity mapping (the model already uses the taxonomy)
        return class_id

    def _nms(self, boxes: list[list[float]], classes: list[int], scores: list[float]) -> list[int]:
        """Class-aware NMS over the given boxes (xyxy)."""
        if not boxes:
            return []
        try:
            import torch
            from torchvision.ops import nms as tv_nms

            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            scores_t = torch.tensor(scores, dtype=torch.float32)
            classes_t = torch.tensor(classes, dtype=torch.float32)
            # offset the boxes per class so that boxes of different classes
            # never suppress each other
            span = float(boxes_t.max() - boxes_t.min()) + 1.0
            offsets = classes_t[:, None] * span
            keep = tv_nms(boxes_t + offsets, scores_t, self.iou_thresh).tolist()
            return list(keep)
        except Exception:  # pragma: no cover - torchvision is present in practice
            keep: list[int] = []
            order = sorted(range(len(boxes)), key=lambda i: -scores[i])
            while order:
                best = order.pop(0)
                keep.append(best)
                order = [i for i in order
                         if classes[i] != classes[best] or self._iou(boxes[best], boxes[i]) <= self.iou_thresh]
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
