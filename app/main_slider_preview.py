"""
琼州海峡海事目标智能识别系统（新增左右拖动对比滑块 + 数字滚动预览版）。
本文件为独立预览版本，不覆盖原 app/main.py。

启动预览：
    streamlit run app/main_slider_preview.py
"""

from __future__ import annotations

import base64
import csv
import html
import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT_DIR / ".ultralytics"))

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.preprocess.dehaze import classify_visibility, enhance_maritime_image, estimate_fog_metrics

CLASSES = ["Cargo_ship", "Passenger_ship", "Buoy"]
CLASS_ZH = {"Cargo_ship": "货船", "Passenger_ship": "客船", "Buoy": "小型浮标"}
CLASS_COLORS = {
    "Cargo_ship": (255, 255, 0),      # 荧光青
    "Passenger_ship": (57, 255, 20),  # 荧光绿
    "Buoy": (0, 255, 255),            # 荧光黄
}

NAV_ITEMS = ["巡检演示", "数据剖析", "模型对比", "消融误差", "项目分工"]

COMMERCIAL_STYLES_CSS = """
<style>
:root {
  --bg-page: #F7F8FA;
  --bg-surface: #FFFFFF;
  --bg-subtle: #EEF2F6;
  --bg-ink: #0F172A;
  --ink-primary: #0F172A;
  --ink-secondary: #334155;
  --ink-muted: #64748B;
  --border-hair: #D8DEE6;
  --accent-ocean: #0369A1;
  --accent-signal: #C2410C;
  --font-head: "Bricolage Grotesque", "PingFang SC", "Microsoft YaHei", sans-serif;
  --font-body: "Source Sans 3", "PingFang SC", "Microsoft YaHei", sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, monospace;
}

.comm-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 10px 0 14px 0;
  border-bottom: 1px solid var(--border-hair);
  margin-bottom: 14px;
}
.comm-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  font-family: var(--font-head);
  font-weight: 800;
  font-size: 18px;
  letter-spacing: -0.02em;
  color: var(--ink-primary);
}
.comm-brand-mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  background: var(--bg-ink);
  color: #FFFFFF;
  font-family: var(--font-mono);
  font-size: 12px;
  font-weight: 600;
  border-radius: 4px;
}
.comm-brand-sub {
  font-family: var(--font-mono);
  font-size: 12px;
  font-weight: 500;
  color: var(--ink-muted);
  margin-left: 4px;
}

.comm-hero-copy { padding: 8px 12px 8px 0; }
.comm-hero-h1 {
  font-family: var(--font-head);
  font-weight: 800;
  font-size: clamp(28px, 3.2vw, 42px);
  line-height: 1.12;
  letter-spacing: -0.025em;
  color: var(--ink-primary);
  margin: 0 0 14px 0;
  overflow-wrap: break-word;
}
.comm-hero-desc {
  font-family: var(--font-body);
  font-size: 15px;
  line-height: 1.65;
  color: var(--ink-secondary);
  margin: 0 0 20px 0;
}
.comm-proof-strip {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  padding-top: 16px;
  border-top: 1px solid var(--border-hair);
}
.comm-proof-num {
  font-family: var(--font-mono);
  font-weight: 600;
  font-size: 20px;
  color: var(--accent-ocean);
  font-variant-numeric: tabular-nums;
}
.comm-proof-lbl {
  font-family: var(--font-body);
  font-size: 12.5px;
  color: var(--ink-muted);
  margin-top: 2px;
}

.comm-loader {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 12px 18px;
  background: var(--bg-ink);
  color: #F8FAFC;
  border-radius: 6px;
  margin: 8px 0;
  font-family: var(--font-body);
}
.comm-loader-left { display: flex; align-items: center; gap: 12px; }
.comm-pulse-bar {
  width: 6px;
  height: 22px;
  border-radius: 2px;
  background: var(--accent-ocean);
  animation: commScan 1.1s ease-in-out infinite alternate;
}
@keyframes commScan {
  from { opacity: 0.45; transform: scaleY(0.7); }
  to { opacity: 1; transform: scaleY(1); }
}
@media (prefers-reduced-motion: reduce) {
  .comm-pulse-bar { animation: none; }
}

.comm-telemetry {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  background: var(--bg-ink);
  color: #F8FAFC;
  border-radius: 6px;
  overflow: hidden;
  margin-top: 12px;
  font-variant-numeric: tabular-nums;
}
@media (max-width: 900px) {
  .comm-telemetry { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.comm-t-cell { padding: 16px 18px; border-right: 1px solid #1E293B; }
.comm-t-cell:last-child { border-right: none; }
.comm-t-label { font-family: var(--font-body); font-size: 12.5px; color: #94A3B8; margin-bottom: 6px; }
.comm-t-val { font-family: var(--font-mono); font-size: 22px; font-weight: 600; color: #FBBF24; line-height: 1.15; }
.comm-t-cell--primary .comm-t-val { color: #FFFFFF; }
.comm-t-sub { font-family: var(--font-mono); font-size: 12px; color: #CBD5E1; margin-top: 5px; }

/* 前后对比滑块样式 */
.cmp-wrap {
  position: relative;
  width: 100%;
  overflow: hidden;
  border-radius: 6px;
  border: 1px solid var(--border-hair);
  background: var(--bg-ink);
  user-select: none;
  touch-action: none;
  cursor: ew-resize;
}
.cmp-img-base {
  display: block;
  width: 100%;
  height: auto;
  pointer-events: none;
}
.cmp-overlay {
  position: absolute;
  inset: 0;
  overflow: hidden;
  clip-path: inset(0 calc(100% - var(--split, 50%)) 0 0);
  pointer-events: none;
}
.cmp-overlay img {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: cover;
}
.cmp-divider {
  position: absolute;
  top: 0;
  bottom: 0;
  left: var(--split, 50%);
  width: 2px;
  background: #FFFFFF;
  transform: translateX(-50%);
  pointer-events: none;
}
.cmp-handle {
  position: absolute;
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  width: 38px;
  height: 38px;
  border-radius: 50%;
  background: #0F172A;
  color: #FFFFFF;
  border: 2px solid #FFFFFF;
  display: flex;
  align-items: center;
  justify-content: center;
  font-family: var(--font-mono);
  font-size: 13px;
  font-weight: 600;
}
.cmp-badge {
  position: absolute;
  top: 12px;
  padding: 4px 10px;
  background: rgba(15, 23, 42, 0.85);
  color: #F8FAFC;
  font-family: var(--font-body);
  font-size: 12.5px;
  font-weight: 600;
  border-radius: 4px;
  pointer-events: none;
}
.cmp-badge-left { left: 12px; }
.cmp-badge-right { right: 12px; }

.comm-footer {
  margin-top: 40px;
  padding: 18px 0 6px 0;
  border-top: 1px solid var(--border-hair);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 12px;
  font-family: var(--font-body);
  font-size: 13px;
  color: var(--ink-muted);
}
</style>
"""

LOADER_HTML = COMMERCIAL_STYLES_CSS + """
<div class="comm-loader" role="status" aria-live="polite">
  <div class="comm-loader-left">
    <span class="comm-pulse-bar" aria-hidden="true"></span>
    <div>
      <div style="font-weight:600;font-size:14px;">正在执行海事图像分析与目标定位</div>
      <div style="font-size:12.5px;color:#94A3B8;">依次运行能见度评估、去雾增强、目标检测与航道围栏过滤</div>
    </div>
  </div>
  <div style="font-family:var(--font-mono);font-size:12px;color:#94A3B8;">CPU INFERENCE</div>
</div>
"""


def _bgr_to_base64_jpeg(img_bgr: np.ndarray, max_width: int = 1280) -> str:
    h, w = img_bgr.shape[:2]
    if w > max_width:
        scale = max_width / w
        img_bgr = cv2.resize(img_bgr, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_compare_slider_html(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    left_label: str = "原始监控画面",
    right_label: str = "去雾增强与荧光识别",
    slider_id: str = "qz_cmp_1",
) -> str:
    """构建支持鼠标/触控左右拖动的原图与去雾识别对比滑块。"""
    b64_before = _bgr_to_base64_jpeg(before_bgr)
    b64_after = _bgr_to_base64_jpeg(after_bgr)
    left_safe = html.escape(left_label)
    right_safe = html.escape(right_label)

    return COMMERCIAL_STYLES_CSS + f"""
<div id="{slider_id}" class="cmp-wrap" style="--split: 52%;">
  <img class="cmp-img-base" src="data:image/jpeg;base64,{b64_after}" alt="{right_safe}" />
  <div class="cmp-overlay">
    <img src="data:image/jpeg;base64,{b64_before}" alt="{left_safe}" />
  </div>
  <div class="cmp-divider">
    <div class="cmp-handle">&harr;</div>
  </div>
  <div class="cmp-badge cmp-badge-left">{left_safe}</div>
  <div class="cmp-badge cmp-badge-right">{right_safe}</div>
</div>
<script>
(() => {{
  const box = document.getElementById("{slider_id}");
  if (!box) return;
  let dragging = false;
  const setPos = (clientX) => {{
    const rect = box.getBoundingClientRect();
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    box.style.setProperty("--split", pct.toFixed(2) + "%");
  }};
  box.addEventListener("pointerdown", (e) => {{
    dragging = true;
    box.setPointerCapture(e.pointerId);
    setPos(e.clientX);
  }});
  box.addEventListener("pointermove", (e) => {{
    if (dragging) setPos(e.clientX);
  }});
  box.addEventListener("pointerup", () => {{ dragging = false; }});
  box.addEventListener("pointercancel", () => {{ dragging = false; }});
}})();
</script>
"""


def build_telemetry_html(
    visibility_label: str,
    fog_score: float,
    counts: dict[str, int],
    latency_ms: float,
    filtered_cnt: int,
) -> str:
    """带平滑数字计数动效的遥测数据看板。"""
    vis_safe = html.escape(visibility_label)
    return COMMERCIAL_STYLES_CSS + f"""
<div id="qz_telemetry" class="comm-telemetry">
  <div class="comm-t-cell comm-t-cell--primary">
    <div class="comm-t-label">能见度等级</div>
    <div class="comm-t-val">{vis_safe}</div>
    <div class="comm-t-sub">雾指数 {fog_score}</div>
  </div>
  <div class="comm-t-cell">
    <div class="comm-t-label">货船 (Cargo)</div>
    <div class="comm-t-val"><span class="qz-count" data-target="{counts['Cargo_ship']}">{counts['Cargo_ship']}</span> 艘</div>
    <div class="comm-t-sub">航道货轮监测</div>
  </div>
  <div class="comm-t-cell">
    <div class="comm-t-label">客船 (Passenger)</div>
    <div class="comm-t-val"><span class="qz-count" data-target="{counts['Passenger_ship']}">{counts['Passenger_ship']}</span> 艘</div>
    <div class="comm-t-sub">客滚通航监测</div>
  </div>
  <div class="comm-t-cell">
    <div class="comm-t-label">小型浮标 (Buoy)</div>
    <div class="comm-t-val"><span class="qz-count" data-target="{counts['Buoy']}">{counts['Buoy']}</span> 个</div>
    <div class="comm-t-sub">助航标志监测</div>
  </div>
  <div class="comm-t-cell">
    <div class="comm-t-label">端到端耗时</div>
    <div class="comm-t-val"><span class="qz-count" data-target="{int(round(latency_ms))}">{int(round(latency_ms))}</span> ms</div>
    <div class="comm-t-sub">已屏蔽杂物 {filtered_cnt} 个</div>
  </div>
</div>
<script>
(() => {{
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const els = document.querySelectorAll("#qz_telemetry .qz-count");
  els.forEach((el) => {{
    const target = parseInt(el.dataset.target || "0", 10);
    if (target <= 0) return;
    const start = performance.now();
    const dur = 480;
    const tick = (now) => {{
      const p = Math.min(1, (now - start) / dur);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = Math.round(target * eased);
      if (p < 1) requestAnimationFrame(tick);
    }};
    requestAnimationFrame(tick);
  }});
}})();
</script>
"""


@st.cache_resource
def load_detector(weights_path: str):
    from ultralytics import YOLO

    return YOLO(weights_path)


def read_csv_rows(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        return []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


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

    y_min_bound = img_h * top_ignore_ratio
    y_max_bound = img_h * (1.0 - bottom_ignore_ratio)
    keep = []
    filtered_cnt = 0
    for idx, box in enumerate(boxes_xyxy):
        cy = (box[1] + box[3]) / 2.0
        if y_min_bound <= cy <= y_max_bound:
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
    for box, cid, conf in zip(boxes_xyxy, classes, confs):
        x1, y1, x2, y2 = map(int, box)
        cls_name = names_map.get(int(cid), str(int(cid)))
        color = CLASS_COLORS.get(cls_name, (0, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)

        label = f"{cls_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        text_y = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, text_y - th - 8), (x1 + tw + 8, text_y), color, -1)
        cv2.putText(canvas, label, (x1 + 4, text_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2)
    return canvas


def select_matched_weight(dehaze_method: str) -> tuple[Path | None, str]:
    weights_dir = ROOT_DIR / "weights"
    dehazed_pt = weights_dir / "detector_dehazed.pt"
    raw_pt = weights_dir / "detector_raw.pt"

    if dehaze_method == "none":
        if raw_pt.exists():
            return raw_pt, "标准原图识别模型（匹配无去雾输入）"
        if dehazed_pt.exists():
            return dehazed_pt, "去雾增强版识别模型"
    else:
        if dehazed_pt.exists():
            return dehazed_pt, "去雾增强版识别模型（匹配去雾输入）"
        if raw_pt.exists():
            return raw_pt, "标准原图识别模型"
    return None, "未找到模型文件"


def render_top_navbar() -> str:
    st.html(
        COMMERCIAL_STYLES_CSS
        + """
        <div class="comm-topbar">
          <div class="comm-brand">
            <span class="comm-brand-mark">QZ</span>
            <span>琼州智眸</span>
            <span class="comm-brand-sub">琼州海峡海事目标识别平台</span>
          </div>
          <div style="font-family:var(--font-mono);font-size:12px;color:var(--ink-muted);">
            Cargo / Passenger / Buoy
          </div>
        </div>
        """
    )
    active = st.segmented_control(
        "页面导航索引",
        options=NAV_ITEMS,
        default="巡检演示",
        key="top_nav",
        label_visibility="collapsed",
        width="stretch",
    )
    return active or "巡检演示"


def render_hero_section() -> None:
    with st.container(border=True):
        col_left, col_right = st.columns([1.15, 1.0], gap="large", vertical_alignment="center")
        with col_left:
            st.html(
                COMMERCIAL_STYLES_CSS
                + """
                <div class="comm-hero-copy">
                  <h1 class="comm-hero-h1">琼州海峡海事目标智能识别系统</h1>
                  <p class="comm-hero-desc">
                    针对琼州海峡通航密集、大雾频发、船只相互遮挡及近岸杂物干扰等海事监管痛点，本项目选用琼州海峡港口实景监控数据集
                    （共 1,752 张高清图像，含货船、客船与小型浮标三类目标），按 8:2 划分训练集与验证集并保留独立测试集开展盲测。
                    系统融合暗通道先验与 CLAHE 自适应去雾增强，依次构建传统机器学习基线、自建轻量 CNN 与微调 YOLOv8n 检测模型，
                    并引入航道电子围栏（ROI）过滤近岸误检，实现了从能见度评估到目标精准识别的完整工程验证。
                  </p>
                  <div class="comm-proof-strip">
                    <div>
                      <div class="comm-proof-num">1,752 张</div>
                      <div class="comm-proof-lbl">实景高清监控图像</div>
                    </div>
                    <div>
                      <div class="comm-proof-num">94.42%</div>
                      <div class="comm-proof-lbl">自建 CNN 切片分类精度</div>
                    </div>
                    <div>
                      <div class="comm-proof-num">+3.6%</div>
                      <div class="comm-proof-lbl">去雾后检测查准率提升</div>
                    </div>
                  </div>
                </div>
                """
            )
        with col_right:
            demo_sample = ROOT_DIR / "demo_samples" / "pic_group4__sgp0703(1).jpg"
            if demo_sample.exists():
                raw_bgr = cv2.imread(str(demo_sample))
                if raw_bgr is not None:
                    enh_bgr = enhance_maritime_image(raw_bgr, method="dcp_clahe")
                    st.html(
                        build_compare_slider_html(
                            raw_bgr,
                            enh_bgr,
                            left_label="原始浓雾监控",
                            right_label="暗通道+CLAHE去雾",
                            slider_id="qz_hero_cmp",
                        ),
                        unsafe_allow_javascript=True,
                    )
                    st.caption("左右拖动滑块，直观对比去雾增强前后海面能见度变化")


def render_demo_page() -> None:
    render_hero_section()

    st.subheader("在线海事视觉巡检工作台")
    with st.container(border=True):
        c_mode, c_conf, c_roi = st.columns([1.6, 1.0, 1.0], gap="medium", vertical_alignment="bottom")
        with c_mode:
            dehaze_mode_labels = {
                "dcp_clahe": "暗通道+CLAHE",
                "dcp": "暗通道",
                "clahe": "CLAHE",
                "none": "关闭去雾",
            }
            dehaze_method = st.segmented_control(
                "去雾增强模式（自动匹配对应识别模型）",
                options=["dcp_clahe", "dcp", "clahe", "none"],
                default="dcp_clahe",
                format_func=lambda x: dehaze_mode_labels[x],
            )
            if dehaze_method is None:
                dehaze_method = "dcp_clahe"
        with c_conf:
            conf_thres = st.slider("检测置信度阈值", 0.10, 0.85, 0.30, 0.05)
        with c_roi:
            enable_roi = st.toggle("启用航道 ROI 过滤近岸杂物", value=False)

        top_ignore, bot_ignore = 0.10, 0.15
        if enable_roi:
            r1, r2 = st.columns(2)
            with r1:
                top_ignore = st.slider("顶部屏蔽比例（远岸/天空）", 0.0, 0.4, 0.10, 0.05)
            with r2:
                bot_ignore = st.slider("底部屏蔽比例（近岸码头杂物）", 0.0, 0.4, 0.15, 0.05)

        col_in, col_sample = st.columns([2, 1], vertical_alignment="bottom")
        with col_in:
            uploaded = st.file_uploader("上传港口监控图像 (JPG / PNG)", type=["jpg", "jpeg", "png"])
        with col_sample:
            test_dir = ROOT_DIR / "data" / "yolo_raw" / "images" / "test"
            demo_dir = ROOT_DIR / "demo_samples"
            sample_dir = test_dir if test_dir.exists() else demo_dir
            sample_files = sorted(sample_dir.glob("*.jpg"))[:30] if sample_dir.exists() else []
            chosen_sample = st.selectbox(
                "或从测试样本抽样",
                options=[None] + sample_files,
                format_func=lambda p: "请选择测试集样本..." if p is None else p.name,
            )

    img_bgr: np.ndarray | None = None
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    elif chosen_sample is not None:
        img_bgr = cv2.imread(str(chosen_sample))

    if img_bgr is None:
        st.info("请在上方工作台上传一张琼州海峡监控图片，或从测试样本中抽取一张开始识别。", icon=":material/radar:")
        return

    matched_weight, matched_desc = select_matched_weight(dehaze_method)
    counts = {c: 0 for c in CLASSES}
    filtered_cnt = 0
    t_infer = 0.0

    loader_slot = st.empty()
    loader_slot.html(LOADER_HTML)

    with st.status("正在执行海事图像智能巡检流水线...", expanded=True) as status:
        st.write(f"1. **图像校验**：已读取监控画面（分辨率 `{img_bgr.shape[1]}×{img_bgr.shape[0]}`）")

        t0 = time.perf_counter()
        fog_before = estimate_fog_metrics(img_bgr)
        visibility_label = classify_visibility(fog_before["fog_score"])
        st.write(
            f"2. **能见度评估**：暗通道均值 `{fog_before['dark_channel_mean']}`，"
            f"综合雾指数 `{fog_before['fog_score']}` → 判定为 **{visibility_label}**"
        )

        enhanced_bgr = enhance_maritime_image(img_bgr, method=dehaze_method)
        t_dehaze = (time.perf_counter() - t0) * 1000.0
        st.write(f"3. **去雾增强预处理**：已完成 `{dehaze_method}` 处理（耗时 `{t_dehaze:.1f} ms`）")

        result_bgr = enhanced_bgr.copy()
        if matched_weight is not None:
            try:
                st.write(f"4. **目标检测推理**：自动匹配 **{matched_desc}** 定位货船、客船与小型浮标...")
                detector = load_detector(str(matched_weight))
                t1 = time.perf_counter()
                pred = detector.predict(enhanced_bgr, conf=conf_thres, device="cpu", verbose=False)[0]
                t_infer = (time.perf_counter() - t1) * 1000.0

                boxes = pred.boxes.xyxy.cpu().numpy()
                cls_ids = pred.boxes.cls.cpu().numpy()
                confs = pred.boxes.conf.cpu().numpy()

                if enable_roi:
                    boxes, cls_ids, confs, filtered_cnt = apply_coastal_roi_filter(
                        boxes, cls_ids, confs, enhanced_bgr.shape[0], top_ignore, bot_ignore
                    )
                    st.write(f"5. **航道电子围栏 (ROI)**：已过滤近岸/远岸杂物误检框 `{filtered_cnt}` 个")
                else:
                    st.write("5. **航道电子围栏 (ROI)**：未开启，保留全画面检测结果")

                for cid in cls_ids:
                    cname = pred.names.get(int(cid), "")
                    if cname in counts:
                        counts[cname] += 1
                result_bgr = draw_detections(enhanced_bgr, boxes, cls_ids, confs, pred.names)
            except ImportError:
                st.error("当前环境未安装 ultralytics，无法执行检测推理，请运行: pip install ultralytics")
        else:
            st.warning("weights/ 下暂无微调后的检测器权重，当前仅展示能见度评估与去雾增强效果。")

        status.update(label="巡检完成，已生成荧光标注与通航风险评估", state="complete", expanded=False)

    loader_slot.empty()

    view_mode = st.segmented_control(
        "结果查看模式",
        options=["交互滑动对比", "双图并排对比"],
        default="交互滑动对比",
        key="cmp_view_mode",
    )
    if view_mode == "双图并排对比":
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.subheader("原始监控画面")
            st.image(
                cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                caption="未经去雾处理的原始港口监控输入",
                alt="原始港口监控画面",
                width="stretch",
            )
        with c2:
            st.subheader("去雾增强与荧光识别结果")
            st.image(
                cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB),
                caption="荧光青：货船 / 荧光绿：客船 / 荧光黄：小型浮标",
                alt="去雾增强与荧光标注检测结果画面",
                width="stretch",
            )
    else:
        st.html(
            build_compare_slider_html(
                img_bgr,
                result_bgr,
                left_label="原始监控画面",
                right_label="去雾增强与荧光识别",
                slider_id="qz_result_cmp",
            ),
            unsafe_allow_javascript=True,
        )
        st.caption("左右拖动滑块对比去雾前后效果（荧光青：货船 / 荧光绿：客船 / 荧光黄：小型浮标）")

    st.html(
        build_telemetry_html(
            visibility_label=visibility_label,
            fog_score=fog_before["fog_score"],
            counts=counts,
            latency_ms=t_dehaze + t_infer,
            filtered_cnt=filtered_cnt,
        ),
        unsafe_allow_javascript=True,
    )

    if "浓雾" in visibility_label:
        st.warning(
            "检测到当前处于【浓雾】海况，建议保持去雾增强开启，并重点核查小型浮标与交叉航道船只。",
            title="浓雾通航安全提示",
            icon=":material/warning:",
        )


def render_data_page() -> None:
    st.header("数据集构成与真实场景三大难点")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("总有效图像", "1,752 张", "1920×1080 高清")
    c2.metric("训练集 (80%)", "1,148 张", "来自 1+2+3 组")
    c3.metric("验证集 (20%)", "286 张", "选优防过拟合")
    c4.metric("独立测试集", "318 张", "第 4 组盲测")

    assets_dir = ROOT_DIR / "outputs" / "ppt_assets"
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        if (assets_dir / "class_distribution.png").exists():
            st.image(str(assets_dir / "class_distribution.png"), caption="各类别标注框数量分布（Buoy 属少数类）", alt="三类目标框数量柱状图", width="stretch")
        if (assets_dir / "visibility_kmeans.png").exists():
            st.image(str(assets_dir / "visibility_kmeans.png"), caption="K-means 能见度聚类（晴朗 / 轻雾 / 浓雾）", alt="K-means 能见度聚类散点图", width="stretch")
    with col_b:
        if (assets_dir / "bbox_area_boxplot.png").exists():
            st.image(str(assets_dir / "bbox_area_boxplot.png"), caption="目标框像素面积占比（Buoy 为极小目标）", alt="三类目标像素面积占比箱线图", width="stretch")
        if (assets_dir / "dehaze_comparison_sample.png").exists():
            st.image(str(assets_dir / "dehaze_comparison_sample.png"), caption="极端浓雾图像去雾增强前后对比", alt="极端浓雾图像去雾对比图", width="stretch")


def render_classification_page() -> None:
    assets_dir = ROOT_DIR / "outputs" / "ppt_assets"
    st.header("目标切片三代分类模型演进（1,200 个独立测试切片）")
    cls_name_map = {
        "DecisionTree (第5章)": "决策树 (DecisionTree)",
        "SVM-RBF (第5章)": "支持向量机 (SVM-RBF)",
        "Custom-CNN (第8章)": "自建轻量卷积网络 (Custom-CNN)",
    }
    raw_cls_rows = read_csv_rows(assets_dir / "ml_baseline_metrics.csv") + read_csv_rows(assets_dir / "custom_cnn_metrics.csv")
    if raw_cls_rows:
        display_cls_rows = [
            {"模型名称": cls_name_map.get(r.get("model", ""), r.get("model", "")), "测试集准确率": r.get("test_accuracy", ""), "宏平均 F1 分数": r.get("test_macro_f1", "")}
            for r in raw_cls_rows
        ]
        st.dataframe(display_cls_rows, width="stretch", hide_index=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        if (assets_dir / "pca_feature_projection.png").exists():
            st.image(str(assets_dir / "pca_feature_projection.png"), caption="PCA 特征二维分布投影", alt="PCA 二维散点分布图", width="stretch")
    with c2:
        if (assets_dir / "custom_cnn_training_curve.png").exists():
            st.image(str(assets_dir / "custom_cnn_training_curve.png"), caption="自建 CNN 训练收敛曲线", alt="自建 CNN 收敛曲线", width="stretch")
    with c3:
        if (assets_dir / "custom_cnn_cm.png").exists():
            st.image(str(assets_dir / "custom_cnn_cm.png"), caption="自建 CNN 独立测试集混淆矩阵", alt="自建 CNN 混淆矩阵", width="stretch")


def render_ablation_page() -> None:
    assets_dir = ROOT_DIR / "outputs" / "ppt_assets"
    err_dir = ROOT_DIR / "outputs" / "error_analysis"
    st.header("目标检测消融实验：标准原图 vs 去雾增强")
    with st.container(border=True):
        st.markdown(
            "- **标准原图微调模型**：在原始监控图上微调，保留完整原始纹理，综合定位精度与查全率更高，适合晴朗或轻雾天气。\n"
            "- **去雾增强微调模型**：在 DCP+CLAHE 去雾图上微调，显著抑制雾天背景干扰，**查准率提升 +3.6%（0.6466 → 0.6826）**，适合浓雾天减少误报。\n"
            "- **系统自动匹配策略**：用户在工作台切换去雾预处理时，系统会自动调用训练域一致的模型权重，确保前后处理一致。"
        )
    det_weight_map = {"detector_raw.pt": "标准原图微调模型", "detector_dehazed.pt": "去雾增强微调模型"}
    raw_det_rows = read_csv_rows(assets_dir / "detector_test_metrics.csv")
    if raw_det_rows:
        display_det_rows = [
            {
                "检测方案": det_weight_map.get(r.get("weights", ""), r.get("weights", "")),
                "综合检测精度 (mAP@0.5)": r.get("mAP50", ""),
                "严格定位精度 (mAP@0.5:0.95)": r.get("mAP50_95", ""),
                "查准率（误报控制）": r.get("precision", ""),
                "查全率（漏检控制）": r.get("recall", ""),
            }
            for r in raw_det_rows
        ]
        st.dataframe(display_det_rows, width="stretch", hide_index=True)

    compare_imgs = sorted(err_dir.glob("compare_*.png"))[:3] if err_dir.exists() else []
    if compare_imgs:
        st.subheader("浓雾测试集典型对比与错误样本剖析")
        st.caption("图例说明：荧光青 [C] = 货船，荧光绿 [P] = 客船，荧光黄 [B] = 小型浮标（采用紧凑防遮挡标签）")
        for img_p in compare_imgs:
            st.image(str(img_p), caption=img_p.name, alt=f"浓雾测试样本 {img_p.name} 对比图", width="stretch")


def render_overview_page() -> None:
    st.header("项目背景与工程架构")
    with st.container(border=True):
        st.markdown(
            """
            1. **目标用户与价值**：服务于琼州海峡港口海事监控中心值班员与航道安全调度员，辅助大雾、高密度通航环境下的船只与航标实时监管。
            2. **三大核心难点与对应解法**：
               - **极端大雾多** → 暗通道先验（DCP）+ CLAHE 自适应去雾增强 + K-means 能见度分级；
               - **船只相互遮挡与小型浮标漏检** → 预训练 YOLOv8n 迁移微调 + 高对比度荧光标注；
               - **近岸杂物干扰多** → 航道电子围栏（ROI）空间过滤机制。
            3. **完整开发流程**：
               `原始监控输入` → `雾浓度量化评估` → `去雾增强预处理` → `匹配检测器推理` → `ROI 围栏过滤` → `结果可视化与通航风险提示`。
            """
        )
    st.subheader("小组成员分工")
    st.dataframe(
        [
            {"成员": "马希伦", "承担角色": "PPT 制作与流程设计", "核心工作": "负责系统技术路线与处理流程图设计，统筹实验图表与消融素材整理，完成汇报 PPT 制作与答辩演练"},
            {"成员": "陈盈", "承担角色": "数据整理与说明书撰写", "核心工作": "负责琼州海峡数据集调研筛选、清洗核查与 8:2 划分，开展数据统计分析并完成项目说明书撰写定稿"},
            {"成员": "刘梓仪", "承担角色": "模型搭建与网站开发", "核心工作": "负责去雾预处理、基线/CNN/YOLOv8n 模型搭建与评估，完成 Streamlit 交互网站开发与云端部署"},
        ],
        width="stretch",
        hide_index=True,
    )


def render_footer() -> None:
    st.html(
        COMMERCIAL_STYLES_CSS
        + """
        <footer class="comm-footer">
          <div>琼州智眸 | 琼州海峡海事目标智能识别系统</div>
          <div>项目成员：马希伦 / 陈盈 / 刘梓仪</div>
        </footer>
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="琼州智眸 | 琼州海峡海事目标智能识别系统",
        page_icon=":material/anchor:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    active_page = render_top_navbar()

    if active_page == "巡检演示":
        render_demo_page()
    elif active_page == "数据剖析":
        render_data_page()
    elif active_page == "模型对比":
        render_classification_page()
    elif active_page == "消融误差":
        render_ablation_page()
    elif active_page == "项目分工":
        render_overview_page()

    render_footer()


if __name__ == "__main__":
    main()
