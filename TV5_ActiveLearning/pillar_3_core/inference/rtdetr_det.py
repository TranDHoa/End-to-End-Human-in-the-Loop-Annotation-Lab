"""RT-DETR backend (Ultralytics implementation).

Why a dedicated backend?
------------------------
RT-DETR is an end-to-end transformer detector: it predicts a fixed set of
``num_queries`` (300) object queries, each with a box and a score for every
class. Its raw output layout differs from the YOLO layout:

* YOLO26  : ``(B, 4 + nc, A)``  - 4 box channels + one sigmoid score per class
            and per anchor, boxes already decoded to canvas pixels.
* RT-DETR : ``(B, Q, 4)`` boxes  as **normalised** ``cx, cy, w, h`` plus
            ``(B, Q, nc)`` **logits** (not sigmoid scores).

The probability vector is therefore reconstructed from the logits with a
sigmoid over the model classes, and the boxes are un-normalised with the
original image size. The taxonomy projection (COCO -> M50) is inherited from
:mod:`ultralytics_det`, so both backends feed the scoring stage with the very
same kind of ``Box`` objects (full probability vector + mapped class id).

Pre-processing follows Ultralytics' own RT-DETR predictor: ``scale_fill=True``
(the image is *stretched* to a square canvas, no letterbox padding), because
the RT-DETR checkpoint was trained that way.

No NMS is applied: RT-DETR is NMS-free by construction (one-to-one query
assignment), so the 300 queries are already a duplicate-free set.

Execution backends
------------------
The checkpoint may be a PyTorch file (``.pt``) or an ONNX graph (``.onnx``).
The ONNX graph is exported with the *raw decoder outputs* as outputs
(``dec_bboxes`` / ``dec_scores``), so the probability vector is preserved.
ONNX Runtime is about twice as fast as the PyTorch forward pass on CPU, which
roughly halves the duration of a full-pool round.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from ...shared.types import Box, ImagePrediction
from .ultralytics_det import MAX_BATCH, UltralyticsDetector

#: The 80 COCO class names, in the canonical Ultralytics order. They are used
#: when the checkpoint is an ONNX graph (the graph carries no label names).
COCO_NAMES: dict[int, str] = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus",
    6: "train", 7: "truck", 8: "boat", 9: "traffic light", 10: "fire hydrant",
    11: "stop sign", 12: "parking meter", 13: "bench", 14: "bird", 15: "cat",
    16: "dog", 17: "horse", 18: "sheep", 19: "cow", 20: "elephant", 21: "bear",
    22: "zebra", 23: "giraffe", 24: "backpack", 25: "umbrella", 26: "handbag",
    27: "tie", 28: "suitcase", 29: "frisbee", 30: "skis", 31: "snowboard",
    32: "sports ball", 33: "kite", 34: "baseball bat", 35: "baseball glove",
    36: "skateboard", 37: "surfboard", 38: "tennis racket", 39: "bottle",
    40: "wine glass", 41: "cup", 42: "fork", 43: "knife", 44: "spoon",
    45: "bowl", 46: "banana", 47: "apple", 48: "sandwich", 49: "orange",
    50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza", 54: "donut",
    55: "cake", 56: "chair", 57: "couch", 58: "potted plant", 59: "bed",
    60: "dining table", 61: "toilet", 62: "tv", 63: "laptop", 64: "mouse",
    65: "remote", 66: "keyboard", 67: "cell phone", 68: "microwave",
    69: "oven", 70: "toaster", 71: "sink", 72: "refrigerator", 73: "book",
    74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear",
    78: "hair drier", 79: "toothbrush",
}


class RTDETRDetector(UltralyticsDetector):
    """RT-DETR detector producing full class-probability vectors."""

    name = "rtdetr"

    def __init__(self, *args: Any, device_threads: int | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._session: Any = None
        self._input_name: str = ""
        self.device_threads = device_threads

    def close(self) -> None:
        self._model = None
        self._session = None

    # -- lifecycle ----------------------------------------------------------
    def load(self) -> None:
        if self._model is not None or self._session is not None:
            return
        if not self.weights.is_file():
            raise FileNotFoundError(f"checkpoint not found: {self.weights}")
        if self.weights.suffix.lower() == ".onnx":
            self._load_onnx()
            return
        try:
            from ultralytics import RTDETR
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("ultralytics is required for the RT-DETR backend") from exc
        self._model = RTDETR(str(self.weights))
        names = getattr(self._model, "names", None) or getattr(self._model.model, "names", None)
        self._names = {int(k): str(v) for k, v in (names or {}).items()}

    def _load_onnx(self) -> None:
        """Load an exported ONNX graph through onnxruntime."""
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("onnxruntime is required for the ONNX RT-DETR backend") from exc
        options = ort.SessionOptions()
        # The number of intra-op threads must be adapted to the number of
        # worker processes: with N workers each opening K threads, the
        # machine runs N*K threads and every process spends its time waiting
        # for a core.  One thread per worker (plus the main thread) is the
        # right setting; ONNX Runtime would otherwise spawn one thread per
        # logical core in *every* process.
        options.intra_op_num_threads = max(1, int(self.device_threads or 1))
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # The CPU memory arena of ONNX Runtime caches the largest buffer it
        # ever allocated and NEVER gives it back to the OS. Measured on the
        # BDD100K pool (i5-1135G7, 16 GB):
        #
        #   arena ON  , batch 4  ->  904 MB RSS
        #   arena ON  , batch 8  -> 1.565 MB RSS
        #   arena ON  , batch 16 -> 2.975 MB RSS   (and 0,69 img/s)
        #   arena OFF, batch 4  ->  256 MB RSS
        #   arena OFF, batch 8  ->  257 MB RSS
        #   arena OFF, batch 16 ->  253 MB RSS   (and 1,11 img/s)
        #
        # So the arena costs 12x the memory for *no* gain - it is even
        # slower, because the arena grows and has to be reallocated. It is
        # disabled: the working set of an RT-DETR worker stays at ~250 MB,
        # whatever the batch size.
        options.enable_cpu_mem_arena = False
        self._session = ort.InferenceSession(str(self.weights), sess_options=options,
                                             providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._names = dict(COCO_NAMES)
        self._coco_to_taxonomy = None

    # -- pre-processing -----------------------------------------------------
    def _stretch(self, image: "np.ndarray") -> "np.ndarray":
        """Stretch the image to a square canvas (``scale_fill=True``)."""
        import cv2
        import numpy as np

        size = self.imgsz
        resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(resized.transpose(2, 0, 1))

    # -- raw forward --------------------------------------------------------
    def _forward(self, tensors: list["np.ndarray"], device: str) -> tuple["Any", "Any"]:
        """Run the network and return ``(boxes, logits)``.

        ``boxes`` has shape ``(B, Q, 4)`` with normalised ``cx, cy, w, h`` and
        ``logits`` has shape ``(B, Q, nc)``.
        """
        import numpy as np

        if self._session is not None:
            # The graph has a dynamic batch axis, so the images of a sub-batch
            # are forwarded in ONE call.  Running them one by one would pay
            # the ONNX Runtime call overhead for every single image.
            import numpy as np

            data = np.stack(tensors).astype(np.float32) / 255.0
            outputs = self._session.run(None, {self._input_name: data})
            boxes = np.asarray(outputs[0])
            logits = np.asarray(outputs[1])
            return boxes, logits

        import torch

        batch = torch.from_numpy(np.stack(tensors)).to(device).float() / 255.0
        with torch.inference_mode():
            output = self._model.model(batch)
        if not isinstance(output, (list, tuple)) or len(output) < 2:
            raise RuntimeError("unexpected RT-DETR output layout")
        raw = output[1]
        # The head returns (dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta).
        # The *decoder* outputs are the final predictions; the encoder ones are
        # only used as query seeds during training.
        boxes = raw[0].squeeze(0) if raw[0].dim() == 4 else raw[0]
        logits = raw[1].squeeze(0) if raw[1].dim() == 4 else raw[1]
        if boxes.dim() != 3 or logits.dim() != 3:
            raise RuntimeError("unexpected RT-DETR head output shape")
        return boxes.cpu().numpy(), logits.cpu().numpy()

    # -- taxonomy projection (numpy, ~1500 img/s) ----------------------------
    def _project_numpy(self, scores: "np.ndarray", mapping: list[int]) -> "np.ndarray":
        """Project the per-class scores onto the taxonomy.

        ``scores`` has shape ``(B, nc, Q)`` and holds the *sigmoid* score of
        every model class for every query. The result has shape
        ``(B, n_tax, Q)`` and holds a proper probability distribution over the
        taxonomy classes (renormalised).

        This mirrors :meth:`UltralyticsDetector._project` but works on numpy
        arrays: the ONNX backend spends most of its time inside the graph, and
        a numpy projection is roughly ten times faster than the torch one on
        this data size.
        """
        import numpy as np

        n_tax = self.n_classes if self.n_classes is not None else scores.shape[1]
        mapping_arr = np.asarray(mapping, dtype=np.int64)
        valid = mapping_arr >= 0
        safe = np.where(valid, mapping_arr, 0)

        # (B, nc, Q) -> (B, Q, nc) -> accumulate per taxonomy class
        distribution = scores.transpose(0, 2, 1)                # (B, Q, nc)
        flat = distribution.reshape(-1, distribution.shape[-1])  # (B*Q, nc)
        projected = np.zeros((flat.shape[0], n_tax), dtype=np.float32)
        for taxon in range(n_tax):
            members = (safe == taxon)
            if members.any():
                projected[:, taxon] = flat[:, members].sum(axis=1)
        total = projected.sum(axis=1, keepdims=True)
        np.divide(projected, total, out=projected, where=total > 0)
        return projected.reshape(distribution.shape[0], distribution.shape[1], n_tax).transpose(0, 2, 1)

    # -- prediction ---------------------------------------------------------
    def _predict_uncached(self, todo: list[Path], device: str,
                          results: dict[str, ImagePrediction]) -> None:
        import numpy as np

        images = [self._read_image(p) for p in todo]
        sizes = [(im.shape[1], im.shape[0]) for im in images]  # (width, height)
        tensors = [self._stretch(im) for im in images]

        mapping = self._coco_to_taxonomy_vector()

        for start in range(0, len(tensors), MAX_BATCH):
            sub = tensors[start:start + MAX_BATCH]
            boxes, logits = self._forward(sub, device)

            # (B, Q, nc) logits -> (B, nc, Q) sigmoid scores -> taxonomy projection
            scores = 1.0 / (1.0 + np.exp(-logits.transpose(0, 2, 1)))   # (B, nc, Q)
            taxonomy = self._project_numpy(scores, mapping)               # (B, n_tax, Q)

            for row in range(len(sub)):
                index = start + row
                path = todo[index]
                width, height = sizes[index]
                q_probs = scores[row]                                   # (nc, Q)
                q_tax = taxonomy[row]                                   # (n_tax, Q)
                best_cls = q_tax.argmax(axis=0)                         # (Q,)
                confs = self._coco_best_confidence_np(q_probs, best_cls)
                keep = np.nonzero(confs >= self.conf_thresh)[0]
                prediction = ImagePrediction(image_id=path.name, model_id=self.model_id)
                if keep.size == 0:
                    results[path.name] = prediction
                    self._write_cache(path, prediction)
                    continue
                cxcywh = boxes[row][keep].tolist()
                probs_row = q_tax[:, keep].transpose(1, 0).tolist()
                classes = best_cls[keep].tolist()
                confs = confs[keep].tolist()

                for position, (cx, cy, w, h) in enumerate(cxcywh):
                    # the canvas is a stretched square: 1 canvas pixel == 1/original_width
                    x1 = (cx - w / 2) * width
                    y1 = (cy - h / 2) * height
                    x2 = (cx + w / 2) * width
                    y2 = (cy + h / 2) * height
                    prediction.boxes.append(Box(
                        xyxy=(x1, y1, x2, y2),
                        probs=tuple(float(p) for p in probs_row[position]),
                        cls=int(classes[position]),
                        conf=float(confs[position]),
                    ))
                prediction.boxes.sort(key=lambda b: -b.conf)
                results[path.name] = prediction
                self._write_cache(path, prediction)

    def _coco_best_confidence_np(self, class_scores: "np.ndarray",
                                 best_taxonomy_cls: "np.ndarray") -> "np.ndarray":
        """Confidence of the winning model class, for the NMS ranking (numpy)."""
        import numpy as np

        mapping = self._coco_to_taxonomy_vector()
        best_coco: dict[int, int] = {}
        for coco_id, tax in enumerate(mapping):
            if tax < 0:
                continue
            if tax not in best_coco:
                best_coco[tax] = coco_id
        out = np.zeros(len(best_taxonomy_cls), dtype=np.float32)
        for taxon, coco_id in best_coco.items():
            selected = best_taxonomy_cls == taxon
            if selected.any():
                out[selected] = class_scores[coco_id][selected]
        return out

    def predict_batch(self, image_paths: Sequence[Path]) -> list[ImagePrediction]:
        """Predict a batch of images (RT-DETR needs a square, stretched canvas)."""
        self.load()
        paths = [Path(p) for p in image_paths]
        if not paths:
            return []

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

        import torch

        device = self.device
        if device == "cpu" and torch.cuda.is_available():
            device = "cuda:0"
        self._predict_uncached(todo, device, results)
        return [results.get(path.name, ImagePrediction(image_id=path.name, model_id=self.model_id))
                for path in paths]
