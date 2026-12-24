"""
琼州智眸 · Nova Astro 动态海事识别后端服务（基于 Starlette + Uvicorn）。
"""

from __future__ import annotations

import base64
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
NOVA_DIST = Path(__file__).resolve().parent / "dist"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT_DIR / ".ultralytics"))

import cv2
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.preprocess.dehaze import classify_visibility, enhance_maritime_image, estimate_fog_metrics

CLASSES = ["Cargo_ship", "Passenger_ship", "Buoy"]
CLASS_COLORS = {
    "Cargo_ship": (255, 255, 0),      # 荧光青
    "Passenger_ship": (57, 255, 20),  # 荧光绿
    "Buoy": (0, 255, 255),            # 荧光黄
}

_MODEL_CACHE: dict[str, object] = {}


def get_detector(weights_path: Path):
    key = str(weights_path)
    if key not in _MODEL_CACHE:
        from ultralytics import YOLO

        _MODEL_CACHE[key] = YOLO(key)
    return _MODEL_CACHE[key]


def select_matched_weight(dehaze_method: str) -> tuple[Path | None, str]:
    weights_dir = ROOT_DIR / "weights"
    dehazed_pt = weights_dir / "detector_dehazed.pt"
    raw_pt = weights_dir / "detector_raw.pt"
    if dehaze_method == "none":
        if raw_pt.exists():
            return raw_pt, "标准原图识别模型"
        if dehazed_pt.exists():
            return dehazed_pt, "去雾增强版识别模型"
    else:
        if dehazed_pt.exists():
            return dehazed_pt, "去雾增强版识别模型"
        if raw_pt.exists():
            return raw_pt, "标准原图识别模型"
    return None, "未找到模型文件"


def apply_coastal_roi_filter(
    boxes_xyxy: np.ndarray,
    classes: np.ndarray,
    confs: np.ndarray,
    img_h: int,
    top_ignore_ratio: float,
    bottom_ignore_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    if len(boxes_xyxy) == 0:
        return boxes_xyxy, classes, confs, 0
    y_min = img_h * top_ignore_ratio
    y_max = img_h * (1.0 - bottom_ignore_ratio)
    keep = []
    filtered_cnt = 0
    for idx, box in enumerate(boxes_xyxy):
        cy = (box[1] + box[3]) / 2.0
        if y_min <= cy <= y_max:
            keep.append(idx)
        else:
            filtered_cnt += 1
    if not keep:
        return np.empty((0, 4)), np.empty((0,)), np.empty((0,)), filtered_cnt
    return boxes_xyxy[keep], classes[keep], confs[keep], filtered_cnt


def draw_detections(
    image_bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    classes: np.ndarray,
    confs: np.ndarray,
    names_map: dict[int, str],
) -> np.ndarray:
    canvas = image_bgr.copy()
    occupied: list[tuple[int, int, int, int]] = []
    for box, cid, conf in zip(boxes_xyxy, classes, confs):
        x1, y1, x2, y2 = map(int, box)
        cls_name = names_map.get(int(cid), str(int(cid)))
        color = CLASS_COLORS.get(cls_name, (0, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)

        label = f"{cls_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cands = [
            (x1, max(th + 6, y1)),
            (x1 + 2, min(canvas.shape[0] - 2, y1 + th + 6)),
            (x1, min(canvas.shape[0] - 2, y2 + th + 6)),
        ]
        cx, cy = cands[0]
        for tx, ty in cands:
            rect = (tx, ty - th - 6, tx + tw + 6, ty)
            if not any(
                not (rect[2] < ox1 or rect[0] > ox2 or rect[3] < oy1 or rect[1] > oy2)
                for ox1, oy1, ox2, oy2 in occupied
            ):
                cx, cy = tx, ty
                break
        occupied.append((cx, cy - th - 6, cx + tw + 6, cy))
        cv2.rectangle(canvas, (cx, cy - th - 6), (cx + tw + 6, cy), color, -1)
        cv2.putText(canvas, label, (cx + 3, cy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return canvas


def encode_b64_jpeg(img_bgr: np.ndarray, max_width: int = 1280) -> str:
    h, w = img_bgr.shape[:2]
    if w > max_width:
        img_bgr = cv2.resize(img_bgr, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def get_sample_dir() -> Path:
    test_dir = ROOT_DIR / "data" / "yolo_raw" / "images" / "test"
    if test_dir.exists():
        return test_dir
    return ROOT_DIR / "demo_samples"


async def api_samples(request: Request) -> JSONResponse:
    sdir = get_sample_dir()
    files = [p.name for p in sorted(sdir.glob("*.jpg"))[:30]] if sdir.exists() else []
    return JSONResponse({"samples": files})


async def api_inspect(request: Request) -> JSONResponse:
    form = await request.form()
    dehaze_method = str(form.get("dehaze_method", "auto"))
    conf_thres = float(form.get("conf_thres", 0.30))
    enable_roi = str(form.get("enable_roi", "false")).lower() == "true"
    top_ignore = float(form.get("top_ignore", 0.10))
    bot_ignore = float(form.get("bot_ignore", 0.15))
    sample_name = str(form.get("sample_name", ""))
    upload = form.get("file")

    img_bgr: np.ndarray | None = None
    if upload is not None and hasattr(upload, "read"):
        raw_bytes = await upload.read()
        if raw_bytes:
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if img_bgr is None and sample_name:
        s_path = get_sample_dir() / Path(sample_name).name
        if s_path.exists():
            img_bgr = cv2.imread(str(s_path))

    if img_bgr is None:
        return JSONResponse({"error": "请上传有效图像或选择测试样本"}, status_code=400)

    t0 = time.perf_counter()
    fog = estimate_fog_metrics(img_bgr)
    visibility = classify_visibility(fog["fog_score"])
    if dehaze_method == "auto":
        actual_dehaze = "dcp_clahe" if fog["fog_score"] >= 45.0 else "none"
    else:
        actual_dehaze = dehaze_method
    enhanced = enhance_maritime_image(img_bgr, method=actual_dehaze)
    dehaze_ms = (time.perf_counter() - t0) * 1000.0

    matched_weight, model_desc = select_matched_weight(actual_dehaze)
    if dehaze_method == "auto":
        model_desc = "智能路由→去雾增强(浓雾)" if actual_dehaze == "dcp_clahe" else "智能路由→标准原图(晴/轻雾)"

    counts = {c: 0 for c in CLASSES}
    filtered_cnt = 0
    infer_ms = 0.0
    result_bgr = enhanced.copy()

    if matched_weight is not None:
        detector = get_detector(matched_weight)
        t1 = time.perf_counter()
        pred = detector.predict(enhanced, conf=conf_thres, device="cpu", verbose=False)[0]
        infer_ms = (time.perf_counter() - t1) * 1000.0

        boxes = pred.boxes.xyxy.cpu().numpy()
        cls_ids = pred.boxes.cls.cpu().numpy()
        confs = pred.boxes.conf.cpu().numpy()

        if enable_roi:
            boxes, cls_ids, confs, filtered_cnt = apply_coastal_roi_filter(
                boxes, cls_ids, confs, enhanced.shape[0], top_ignore, bot_ignore
            )
        for cid in cls_ids:
            cname = pred.names.get(int(cid), "")
            if cname in counts:
                counts[cname] += 1
        result_bgr = draw_detections(enhanced, boxes, cls_ids, confs, pred.names)

    return JSONResponse(
        {
            "resolution": f"{img_bgr.shape[1]}×{img_bgr.shape[0]}",
            "visibility_label": visibility,
            "fog_score": fog["fog_score"],
            "dark_channel_mean": fog["dark_channel_mean"],
            "dehaze_method": dehaze_method,
            "model_desc": model_desc,
            "counts": counts,
            "filtered_cnt": filtered_cnt,
            "dehaze_ms": round(dehaze_ms, 1),
            "infer_ms": round(infer_ms, 1),
            "total_ms": round(dehaze_ms + infer_ms, 1),
            "before_b64": encode_b64_jpeg(img_bgr),
            "after_b64": encode_b64_jpeg(result_bgr),
        }
    )


app = Starlette(
    routes=[
        Route("/api/samples", api_samples, methods=["GET"]),
        Route("/api/inspect", api_inspect, methods=["POST"]),
        Mount("/", app=StaticFiles(directory=str(NOVA_DIST), html=True), name="static"),
    ]
)


def main() -> None:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    if "--no-browser" not in sys.argv:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    print(f"正在启动 琼州智眸 (Nova Astro + 字节系字体动态版): http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
