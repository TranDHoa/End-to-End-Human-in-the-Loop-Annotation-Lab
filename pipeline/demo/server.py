#!/usr/bin/env python3
"""Demo for the examiners: one HTML page (index.html) and a small read-only JSON server.

    open_demo.bat                                   (double-click; ..\\run-2k if it exists)
    python pipeline/demo/server.py [--root ..\\run-2k] [--port 8502]

Listens on 127.0.0.1 only. Nothing here writes to the run: it reads artifacts/ and dataset/,
serves images (never dataset/test, never gt_labels) and runs trained checkpoints on the CPU
for the "Thử model" screen, so a training run keeps the GPU.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pipeline.dashboard import data as D  # noqa: E402
from pipeline.demo.labels import (CLASS_NAMES, count_kinds, match_boxes, read_rows,  # noqa: E402
                                  read_yolo)

HERE = Path(__file__).resolve().parent
IMAGE_FOLDERS = ("dataset/round_*/images", "dataset/pool/images", "dataset/train_seed/images", "dataset/val/images")
MIN_CONF = 0.25          # the floor hard-case mining uses (pipeline/hard_cases.py)
IMGSZ = 640              # every round was trained and validated at 640
MAX_POST_BYTES = 12 * 1024 * 1024
SAMPLES = 60             # val images offered on the "Thử model" screen


def numbered(folder: Path) -> list[int]:
    if not folder.is_dir():
        return []
    return sorted(int(p.name[6:]) for p in folder.iterdir()
                  if p.is_dir() and p.name.startswith("round_") and p.name[6:].isdigit())


@lru_cache(maxsize=16)
def _json(path: str, mtime: float) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_json(path: Path) -> Any:
    return _json(str(path), path.stat().st_mtime) if path.is_file() else None


def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


class Run:
    """Read-only view of one pipeline folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._index: dict[str, Path] = {}
        self._index_at = 0.0

    # images -------------------------------------------------------------------------------
    def image(self, name: str) -> Path | None:
        if time.time() - self._index_at > 60 or name not in self._index:
            index: dict[str, Path] = {}
            for pattern in IMAGE_FOLDERS:
                for folder in sorted(self.root.glob(pattern)):
                    for path in folder.iterdir():
                        if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                            index.setdefault(path.name, path)
            self._index, self._index_at = index, time.time()
        return self._index.get(name)

    # overview -----------------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        snap = D.load_snapshot(self.root)
        state, stop = snap["state"], snap["stop"]
        s = stop["settings"]
        rounds = []
        for info in snap["rounds"]:
            done, main, aux = info["done"], info["main"] or {}, info["aux"] or {}
            mining = info["mining"] or {}
            rounds.append({
                "round": info["round"],
                "images": (done.get("prelabel") or {}).get("images"),
                "hard": mining.get("hard"), "random": mining.get("control_random"),
                "accepted": (done.get("review_qc") or {}).get("images_accepted"),
                "returned": (done.get("review_qc") or {}).get("returned_by_qc"),
                "edits": (done.get("export") or {}).get("edits"),
                "train_images": main.get("training_images"),
                "map": main.get("map50_95"), "map50": main.get("map50"),
                "aux_map": aux.get("map50_95"),
                "gain": stop["gains"].get(info["round"]),
            })
        trained = [i for i in snap["rounds"] if i["main"]]
        per_class = None
        if trained:
            first = trained[0]
            best = next((i for i in trained if i["round"] == stop["best_round"]), trained[-1])
            per_class = {"before": first["round"], "after": best["round"], "rows": [
                {"name": D.class_vi(c["name"]), "before": c.get("ap50_95") or 0,
                 "after": (best["main"].get("per_class", {}).get(k) or {}).get("ap50_95") or 0}
                for k, c in first["main"].get("per_class", {}).items()]}
        stages = [{"key": k, "name": D.STAGE_NAMES[k], "status": D.node_status(snap, k)} for k in D.STAGES]
        last_gain = max(stop["gains"]) if stop["gains"] else None
        return {
            "run": self.root.name, "trial": "pipeline_trial" in self.root.as_posix(), "read_at": snap["read_at"],
            "state": {"round": state["round"], "stage": state["stage"],
                      "stage_name": D.STAGE_NAMES.get(state["stage"], state["stage"]),
                      "cvat": snap["cvat"], "running": bool(snap["running_pid"]),
                      "error": bool(state.get("last_error")),
                      "action": D.next_action(snap)},
            "stages": stages,
            "stop": {"max_rounds": s["max_rounds"], "min_gain": s["min_gain"], "patience": s["patience"],
                     "rounds_trained": stop["rounds_trained"], "streak": stop["plateau_streak"],
                     "pool_left": stop["pool_left"], "budget": stop["budget"], "best_round": stop["best_round"],
                     "last_gain": None if last_gain is None else {"round": last_gain, "gain": stop["gains"][last_gain]},
                     "stopped": None if not stop["stopped"] else
                     {"round": stop["stopped"].get("round"), "reason": D.message_vi(stop["stopped"].get("reason"))}},
            "rounds": rounds,
            "per_class": per_class,
            "final_test": snap["final_tests"][-1] if snap["final_tests"] else None,
        }

    # what people changed ------------------------------------------------------------------
    def edit_rounds(self) -> list[int]:
        qc = self.root / "artifacts" / "qc"
        return [n for n in numbered(qc) if (qc / f"round_{n}" / "qc_diff_by_image.csv").is_file()]

    def edits(self, n: int) -> dict[str, Any]:
        rows = read_rows(self.root / "artifacts" / "qc" / f"round_{n}" / "qc_diff_by_image.csv")
        images = []
        for r in rows:
            counts = {k: int(r[k]) for k in ("unchanged", "adjusted", "class_changed", "removed", "added")}
            images.append({"id": r["image_id"], "draft": int(r["draft_boxes"]), "final": int(r["final_boxes"]),
                           "touched": sum(v for k, v in counts.items() if k != "unchanged"), "counts": counts})
        images.sort(key=lambda i: (-i["touched"], i["id"]))
        return {"round": n, "images": images}

    def edit(self, n: int, image_id: str) -> dict[str, Any]:
        stem = Path(image_id).stem
        draft = read_yolo(self.root / "artifacts" / "prelabel" / f"round_{n}" / "labels" / f"{stem}.txt")
        final = read_yolo(self.root / "artifacts" / "qc" / f"round_{n}" / "labels" / f"{stem}.txt")
        matches = match_boxes(draft, final)
        path = self.image(image_id)
        if path is None:
            raise LookupError(f"Không có ảnh {image_id} trong dataset/. Chạy dvc pull rồi tải lại.")
        w, h = image_size(path)

        def box(b: tuple, kind: str) -> dict[str, Any]:
            _, cx, cy, bw, bh = b
            return {"cls": b[0], "kind": kind, "x": (cx - bw / 2) * w, "y": (cy - bh / 2) * h, "w": bw * w, "h": bh * h}

        return {"id": image_id, "w": w, "h": h, "counts": count_kinds(matches),
                "draft": [box(draft[m["draft"]], m["kind"]) for m in matches if m["draft"] is not None],
                "final": [box(final[m["final"]], m["kind"]) for m in matches if m["final"] is not None]}

    # hard cases ---------------------------------------------------------------------------
    def hard_rounds(self) -> list[int]:
        hc = self.root / "artifacts" / "hardcases"
        return [n for n in numbered(hc) if (hc / f"round_{n}" / "scores.csv").is_file()]

    def hard(self, n: int) -> dict[str, Any]:
        folder = self.root / "artifacts" / "hardcases" / f"round_{n}"
        report = read_json(folder / "mining_report.json") or {}
        scores = read_rows(folder / "scores.csv")
        points = [{"id": r["image_id"], "d": float(r["disagreement"]), "u": float(r["uncertainty"]),
                   "sel": r.get("selected") == "1"} for r in scores]
        picked = sorted((r for r in scores if r.get("selected") == "1"), key=lambda r: -float(r["score"]))

        def meta(r: dict[str, str]) -> dict[str, Any]:
            return {"id": r["image_id"], "score": float(r["score"]),
                    "context": D.context_vi(f"{r['timeofday']}/{r['weather']}"),
                    "only_main": int(r["only_main"]), "only_aux": int(r["only_aux"]),
                    "mismatch": int(r["class_mismatch"]), "borderline": int(r["borderline"])}

        unseen = report.get("unseen_data") or {}
        return {"round": n, "candidates": report.get("candidates", len(scores)), "hard_count": report.get("hard"),
                "random_count": report.get("control_random"), "only_aux": unseen.get("boxes_only_aux"),
                "only_main": unseen.get("boxes_only_main"), "points": points,
                "hard": [meta(r) for r in picked if r.get("reason") != "control_random"][:8],
                "random": [meta(r) for r in picked if r.get("reason") == "control_random"][:8]}

    def hard_boxes(self, n: int, image_id: str) -> dict[str, Any]:
        folder = self.root / "artifacts" / "hardcases" / f"round_{n}"
        out: dict[str, Any] = {"id": image_id}
        for side, name in (("main", "predictions_main.json"), ("aux", "predictions_aux.json")):
            item = ((read_json(folder / name) or {}).get("images") or {}).get(image_id) or {}
            out.setdefault("w", item.get("w"))
            out.setdefault("h", item.get("h"))
            out[side] = [{"cls": int(b["cls"]), "conf": float(b["conf"]), "x": b["x1"], "y": b["y1"],
                          "w": b["x2"] - b["x1"], "h": b["y2"] - b["y1"]}
                         for b in item.get("boxes", []) if float(b["conf"]) >= MIN_CONF]
        if not out.get("w"):
            path = self.image(image_id)
            out["w"], out["h"] = image_size(path) if path else (1280, 720)
        return out

    # models -------------------------------------------------------------------------------
    def weights(self, n: int, aux: bool) -> Path:
        return self.root / "artifacts" / "models" / f"round_{n}{'_aux' if aux else ''}" / "best.pt"

    def models(self) -> dict[str, Any]:
        folder = self.root / "artifacts" / "models"
        main = sorted(int(p.parent.name[6:]) for p in folder.glob("round_*/best.pt") if p.parent.name[6:].isdigit())
        aux = sorted(int(p.parent.name[6:-4]) for p in folder.glob("round_*_aux/best.pt") if p.parent.name[6:-4].isdigit())
        val = self.root / "dataset" / "val" / "images"
        maps = {r["round"]: r["map"] for r in self.summary()["rounds"]}
        best = max(maps, key=lambda r: (maps[r] or 0, r)) if maps else None
        return {"main": main, "aux": aux, "best": best,
                "samples": sorted(p.name for p in val.glob("*.jpg"))[:SAMPLES] if val.is_dir() else []}


class Predictor:
    """Checkpoints loaded once (up to 4), run on the CPU one request at a time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cache: dict[str, Any] = {}

    def _load(self, path: Path, aux: bool) -> Any:
        key = str(path)
        if key not in self.cache:
            import numpy as np
            from ultralytics import RTDETR, YOLO

            if len(self.cache) >= 4:
                self.cache.pop(next(iter(self.cache)))
            model = RTDETR(key) if aux else YOLO(key)
            model.predict(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, device="cpu", verbose=False)  # warm-up
            self.cache[key] = model
        return self.cache[key]

    def __call__(self, path: Path, aux: bool, image_bgr: Any, conf: float) -> dict[str, Any]:
        with self.lock:
            model = self._load(path, aux)
            start = time.perf_counter()
            result = model.predict(image_bgr, imgsz=IMGSZ, conf=conf, device="cpu", verbose=False)[0]
            ms = (time.perf_counter() - start) * 1000
        boxes = [{"cls": int(k), "conf": float(c), "x": b[0], "y": b[1], "w": b[2] - b[0], "h": b[3] - b[1]}
                 for b, c, k in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist())]
        return {"boxes": boxes, "ms": ms, "w": int(image_bgr.shape[1]), "h": int(image_bgr.shape[0])}


class Handler(BaseHTTPRequestHandler):
    run: Run
    predictor = Predictor()
    origin = ""

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet: one line per error only
        if args and str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
            super().log_message(fmt, *args)

    def send(self, status: int, body: bytes, kind: str, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json(self, payload: Any, status: int = 200) -> None:
        self.send(status, json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"),
                  "application/json; charset=utf-8")

    def fail(self, status: int, message: str) -> None:
        self.json({"error": message}, status)

    def do_GET(self) -> None:  # noqa: N802
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        run = self.run
        try:
            if url.path in ("/", "/index.html"):
                return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path.startswith("/img/"):
                path = run.image(unquote(url.path[5:]))
                if path is None:
                    return self.fail(404, "Không có ảnh này.")
                kind = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
                return self.send(200, path.read_bytes(), kind, "max-age=3600")
            if url.path == "/api/summary":
                return self.json(run.summary())
            if url.path == "/api/edits":
                rounds = run.edit_rounds()
                n = int(q.get("round", rounds[-1] if rounds else 0))
                return self.json({"rounds": rounds, **(run.edits(n) if n in rounds else {"round": None, "images": []})})
            if url.path == "/api/edit":
                return self.json(run.edit(int(q["round"]), q["image"]))
            if url.path == "/api/hard":
                rounds = run.hard_rounds()
                n = int(q.get("round", rounds[-1] if rounds else 0))
                return self.json({"rounds": rounds, **(run.hard(n) if n in rounds else {"round": None})})
            if url.path == "/api/hardboxes":
                return self.json(run.hard_boxes(int(q["round"]), q["image"]))
            if url.path == "/api/models":
                return self.json(run.models())
            return self.fail(404, "Không có đường dẫn này.")
        except (KeyError, ValueError) as exc:
            return self.fail(400, f"Thiếu hoặc sai tham số: {exc}")
        except LookupError as exc:
            return self.fail(404, str(exc))
        except Exception as exc:  # noqa: BLE001 - the page shows the message instead of hanging
            return self.fail(500, f"Lỗi đọc dữ liệu: {exc}")

    def do_POST(self) -> None:  # noqa: N802
        if urlsplit(self.path).path != "/api/predict":
            return self.fail(404, "Không có đường dẫn này.")
        if self.headers.get("Origin") not in (None, self.origin):
            return self.fail(403, "Sai nguồn gọi.")
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_POST_BYTES:
            return self.fail(413, "Ảnh quá lớn (tối đa khoảng 9 MB).")
        try:
            body = json.loads(self.rfile.read(length))
            n, aux, conf = int(body["round"]), bool(body.get("aux")), float(body.get("conf", 0.2))
            if not 0.01 <= conf <= 0.99:
                raise ValueError("conf phải trong khoảng 0.01–0.99")
            weights = self.run.weights(n, aux)
            if not weights.is_file():
                return self.fail(404, f"Round {n} chưa có checkpoint.")
            import cv2
            import numpy as np

            if body.get("sample"):
                path = self.run.image(Path(body["sample"]).name)
                if path is None or "val" not in path.parts:
                    return self.fail(404, "Ảnh mẫu phải nằm trong tập val.")
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            else:
                image = cv2.imdecode(np.frombuffer(base64.b64decode(body["image"]), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return self.fail(400, "Không đọc được ảnh. Dùng file JPG hoặc PNG.")
            return self.json({"round": n, **self.predictor(weights, aux, image, conf)})
        except (KeyError, ValueError, TypeError) as exc:
            return self.fail(400, f"Yêu cầu sai: {exc}")
        except Exception as exc:  # noqa: BLE001
            return self.fail(500, f"Không chạy được model: {exc}")


def default_root() -> Path:
    sibling = REPO.parent / "run-2k"
    return sibling if (sibling / "pipeline" / "config.yaml").is_file() else REPO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=default_root(), help="pipeline folder (default ..\\run-2k)")
    parser.add_argument("--port", type=int, default=8502)
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "pipeline" / "config.yaml").is_file():
        raise SystemExit(f"{root} has no pipeline/config.yaml; pass --root <run folder>")
    Handler.run = Run(root)
    Handler.origin = f"http://127.0.0.1:{args.port}"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Demo: {Handler.origin}  (run: {root})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
