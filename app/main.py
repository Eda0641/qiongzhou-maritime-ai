"""
琼州海峡海事目标智能识别系统（Hallmark Wayfind 主题版）。

启动方式：
    streamlit run app.py
    或 streamlit run app/main.py
"""

from __future__ import annotations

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
# 高对比度荧光色 (OpenCV BGR 格式)：荧光青、荧光绿、荧光黄
CLASS_COLORS = {
    "Cargo_ship": (255, 255, 0),      # 荧光青
    "Passenger_ship": (57, 255, 20),  # 荧光绿
    "Buoy": (0, 255, 255),            # 荧光黄
}

WAYFIND_TOKENS_CSS = """
/* Hallmark · shape: app screen · genre: modern-minimal · theme: wayfind (platform) · scope: app · v2.0.0 */
/* Critique: Wayfind cool-grey paper (#EEF1F5), blue-black ink (#1A1F2B) 2px square borders, cobalt live accent, amber figures on ink plates; zero radius, zero gradients. */
/* waive 64: Chivo Mono is the committed Wayfind material face for signage and telemetry labels. */
<style>
:root {
  --color-paper: #EEF1F5;
  --color-paper-2: #DFE4EC;
  --color-paper-3: #FCFDFE;
  --color-ink: #1A1F2B;
  --color-ink-2: #343B4C;
  --color-muted: #5F687B;
  --color-rule: #C2C9D6;
  --color-ink-rule: #475066;
  --color-accent: #2952E3;
  --color-accent-2: #F5B82E;
  --color-accent-ink: #FCFDFE;
  --font-display: "Chivo Mono", ui-monospace, monospace;
  --font-body: var(--font-display);
  --rule-hair: 1px;
  --rule-bar: 2px;
}
.wf-loader {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 16px;
  border: var(--rule-bar) solid var(--color-ink);
  background: var(--color-ink);
  color: var(--color-paper);
  font-family: var(--font-body);
  font-variant-numeric: tabular-nums;
}
.wf-loader-left {
  display: flex;
  align-items: center;
  gap: 12px;
}
.wf-beacon {
  width: 10px;
  height: 10px;
  background: var(--color-accent);
  flex-shrink: 0;
  animation: wfStep 0.9s steps(1) infinite;
}
@keyframes wfStep {
  0%, 49% { background: var(--color-accent); }
  50%, 100% { background: var(--color-accent-2); }
}
@media (prefers-reduced-motion: reduce) {
  .wf-beacon { animation: none; }
}
.wf-loader-title {
  font-weight: 800;
  font-size: 14px;
  color: var(--color-paper);
}
.wf-loader-sub {
  font-weight: 400;
  font-size: 12.5px;
  color: var(--color-rule);
}
.wf-board {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  border: var(--rule-bar) solid var(--color-ink);
  background: var(--color-ink);
  color: var(--color-paper);
  font-family: var(--font-body);
  font-variant-numeric: tabular-nums;
  margin-top: 8px;
}
@media (max-width: 900px) {
  .wf-board {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
.wf-cell {
  padding: 14px 16px;
  border-right: var(--rule-hair) solid var(--color-ink-rule);
  border-bottom: var(--rule-hair) solid var(--color-ink-rule);
  min-width: 0;
}
.wf-cell:last-child {
  border-right: none;
}
.wf-cell-label {
  font-size: 12px;
  font-weight: 500;
  color: var(--color-rule);
  margin-bottom: 6px;
}
.wf-cell-val {
  font-size: 22px;
  font-weight: 800;
  line-height: 1.1;
  color: var(--color-accent-2);
  overflow-wrap: break-word;
}
.wf-cell-sub {
  font-size: 12px;
  font-weight: 400;
  color: var(--color-paper);
  margin-top: 4px;
}
.wf-cell--live .wf-cell-val {
  color: var(--color-paper);
}
.wf-live-tag {
  display: inline-block;
  padding: 1px 6px;
  background: var(--color-accent);
  color: var(--color-accent-ink);
  font-size: 11px;
  font-weight: 500;
  margin-top: 6px;
}
</style>
"""

WAYFIND_LOADER_HTML = WAYFIND_TOKENS_CSS + """
<div class="wf-loader" role="status" aria-live="polite">
  <div class="wf-loader-left">
    <span class="wf-beacon" aria-hidden="true"></span>
    <div>
      <div class="wf-loader-title">海事视觉检测板扫描中</div>
      <div class="wf-loader-sub">正在评估航道能见度并定位船只与小型浮标目标</div>
    </div>
  </div>
  <div class="wf-loader-sub">CPU 实时推理</div>
</div>
"""


def build_telemetry_board_html(
    visibility_label: str,
    fog_score: float,
    counts: dict[str, int],
    latency_ms: float,
    filtered_cnt: int,
) -> str:
    """生成 Wayfind 站牌式深色墨底（Amber on Ink）海事遥测数据板。"""
    vis_safe = html.escape(visibility_label)
    return WAYFIND_TOKENS_CSS + f"""
<div class="wf-board">
  <div class="wf-cell wf-cell--live">
    <div class="wf-cell-label">能见度等级</div>
    <div class="wf-cell-val">{vis_safe}</div>
    <div class="wf-live-tag">雾指数 {fog_score}</div>
  </div>
  <div class="wf-cell">
    <div class="wf-cell-label">货船 (Cargo)</div>
    <div class="wf-cell-val">{counts['Cargo_ship']} 艘</div>
    <div class="wf-cell-sub">航道货轮监测</div>
  </div>
  <div class="wf-cell">
    <div class="wf-cell-label">客船 (Passenger)</div>
    <div class="wf-cell-val">{counts['Passenger_ship']} 艘</div>
    <div class="wf-cell-sub">客滚通航监测</div>
  </div>
  <div class="wf-cell">
    <div class="wf-cell-label">小型浮标 (Buoy)</div>
    <div class="wf-cell-val">{counts['Buoy']} 个</div>
    <div class="wf-cell-sub">助航标志监测</div>
  </div>
  <div class="wf-cell">
    <div class="wf-cell-label">端到端耗时</div>
    <div class="wf-cell-val">{latency_ms:.0f} ms</div>
    <div class="wf-cell-sub">已屏蔽杂物 {filtered_cnt} 个</div>
  </div>
</div>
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
    """根据固定摄像头航道电子围栏（ROI），过滤岸上近岸杂物区误检。"""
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
    """根据用户选择的图像模式自动匹配对应训练域的识别模型，避免训练与推理预处理不一致。"""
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


def render_demo_tab(
    dehaze_method: str,
    conf_thres: float,
    enable_roi: bool,
    top_ignore: float,
    bot_ignore: float,
) -> None:
    """子页 1：智能巡检现场演示。"""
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
        st.info("请在上方上传一张琼州海峡监控图片，或从测试样本中抽取一张开始识别。", icon=":material/radar:")
        return

    matched_weight, matched_desc = select_matched_weight(dehaze_method)
    counts = {c: 0 for c in CLASSES}
    filtered_cnt = 0
    t_infer = 0.0

    loader_slot = st.empty()
    loader_slot.html(WAYFIND_LOADER_HTML)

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

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("原始监控画面")
            st.image(
                cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                caption="未经去雾处理的原始港口监控输入",
                alt="原始港口监控画面",
                width="stretch",
            )
    with c2:
        with st.container(border=True):
            st.subheader("去雾增强与荧光识别结果")
            st.image(
                cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB),
                caption="荧光青：货船 / 荧光绿：客船 / 荧光黄：小型浮标",
                alt="去雾增强与荧光标注检测结果画面",
                width="stretch",
            )

    st.html(
        build_telemetry_board_html(
            visibility_label=visibility_label,
            fog_score=fog_before["fog_score"],
            counts=counts,
            latency_ms=t_dehaze + t_infer,
            filtered_cnt=filtered_cnt,
        )
    )

    if "浓雾" in visibility_label:
        st.warning(
            "检测到当前处于【浓雾】海况，建议保持去雾增强开启，并重点核查小型浮标与交叉航道船只。",
            title="浓雾通航安全提示",
            icon=":material/warning:",
        )


def render_data_tab() -> None:
    """子页 2：数据集与三大海事难点剖析。"""
    st.subheader("数据集构成与真实场景三大难点")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("总有效图像", "1,752 张", "1920×1080 高清")
    c2.metric("训练集 (80%)", "1,148 张", "来自 1+2+3 组")
    c3.metric("验证集 (20%)", "286 张", "选优防过拟合")
    c4.metric("独立测试集", "318 张", "第 4 组盲测")

    assets_dir = ROOT_DIR / "outputs" / "ppt_assets"
    col_a, col_b = st.columns(2)
    with col_a:
        if (assets_dir / "class_distribution.png").exists():
            st.image(
                str(assets_dir / "class_distribution.png"),
                caption="各类别标注框数量分布（Buoy 属少数类）",
                alt="训练集、验证集与测试集的三类目标框数量柱状图",
                width="stretch",
            )
        if (assets_dir / "visibility_kmeans.png").exists():
            st.image(
                str(assets_dir / "visibility_kmeans.png"),
                caption="K-means 能见度聚类（晴朗 / 轻雾 / 浓雾）",
                alt="基于对比度与暗通道均值的 K-means 能见度聚类散点图",
                width="stretch",
            )
    with col_b:
        if (assets_dir / "bbox_area_boxplot.png").exists():
            st.image(
                str(assets_dir / "bbox_area_boxplot.png"),
                caption="目标框像素面积占比（Buoy 为极小目标）",
                alt="三类目标像素面积占比箱线图",
                width="stretch",
            )
        if (assets_dir / "dehaze_comparison_sample.png").exists():
            st.image(
                str(assets_dir / "dehaze_comparison_sample.png"),
                caption="极端浓雾图像去雾增强前后对比",
                alt="极端浓雾图像与暗通道CLAHE去雾增强后对比图",
                width="stretch",
            )


def render_classification_tab() -> None:
    """子页 3：多代分类模型演进对比。"""
    assets_dir = ROOT_DIR / "outputs" / "ppt_assets"

    st.subheader("目标切片三代分类模型演进（1,200 个独立测试切片）")
    cls_name_map = {
        "DecisionTree (第5章)": "决策树 (DecisionTree)",
        "SVM-RBF (第5章)": "支持向量机 (SVM-RBF)",
        "Custom-CNN (第8章)": "自建轻量卷积网络 (Custom-CNN)",
    }
    raw_cls_rows = read_csv_rows(assets_dir / "ml_baseline_metrics.csv") + read_csv_rows(
        assets_dir / "custom_cnn_metrics.csv"
    )
    if raw_cls_rows:
        display_cls_rows = [
            {
                "模型名称": cls_name_map.get(r.get("model", ""), r.get("model", "")),
                "测试集准确率": r.get("test_accuracy", ""),
                "宏平均 F1 分数": r.get("test_macro_f1", ""),
            }
            for r in raw_cls_rows
        ]
        st.dataframe(display_cls_rows, width="stretch", hide_index=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        if (assets_dir / "pca_feature_projection.png").exists():
            st.image(
                str(assets_dir / "pca_feature_projection.png"),
                caption="PCA 特征二维分布投影",
                alt="手工特征经 PCA 降维后的二维散点分布图",
                width="stretch",
            )
    with c2:
        if (assets_dir / "custom_cnn_training_curve.png").exists():
            st.image(
                str(assets_dir / "custom_cnn_training_curve.png"),
                caption="自建 CNN 训练收敛曲线",
                alt="自建 CNN 训练损失与验证集准确率变化曲线",
                width="stretch",
            )
    with c3:
        if (assets_dir / "custom_cnn_cm.png").exists():
            st.image(
                str(assets_dir / "custom_cnn_cm.png"),
                caption="自建 CNN 独立测试集混淆矩阵",
                alt="自建 CNN 在 1200 个测试切片上的混淆矩阵",
                width="stretch",
            )


def render_ablation_tab() -> None:
    """子页 4：目标检测消融实验与浓雾错误样本剖析。"""
    assets_dir = ROOT_DIR / "outputs" / "ppt_assets"
    err_dir = ROOT_DIR / "outputs" / "error_analysis"

    st.subheader("1. 目标检测消融实验：标准原图 vs 去雾增强")
    st.markdown(
        "- **标准原图微调模型**：在原始监控图上微调，保留完整原始纹理，综合定位精度与查全率更高，适合晴朗或轻雾天气。\n"
        "- **去雾增强微调模型**：在 DCP+CLAHE 去雾图上微调，显著抑制雾天背景干扰，**查准率提升 +3.6%（0.6466 → 0.6826）**，适合浓雾天减少误报。\n"
        "- **系统自动匹配策略**：用户在左侧栏切换去雾预处理时，系统会自动调用训练域一致的模型权重，确保前后处理一致。"
    )
    det_weight_map = {
        "detector_raw.pt": "标准原图微调模型",
        "detector_dehazed.pt": "去雾增强微调模型",
    }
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
        st.subheader("2. 浓雾测试集典型对比与错误样本剖析")
        st.caption("图例说明：荧光青 [C] = 货船，荧光绿 [P] = 客船，荧光黄 [B] = 小型浮标（采用紧凑防遮挡标签）")
        for img_p in compare_imgs:
            st.image(
                str(img_p),
                caption=img_p.name,
                alt=f"浓雾测试样本 {img_p.name} 原图与去雾检测对比",
                width="stretch",
            )


def render_overview_tab() -> None:
    """子页 5：项目背景、技术架构与团队分工。"""
    st.subheader("项目背景与工程架构")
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


def main() -> None:
    st.set_page_config(
        page_title="琼州海峡海事目标智能识别系统",
        page_icon=":material/anchor:",
        layout="wide",
    )

    st.title("琼州海峡海事目标智能识别系统")
    st.caption(
        "针对琼州海峡通航密集、大雾频发、船只相互遮挡及近岸杂物干扰等海事监管痛点，本项目选用琼州海峡港口实景监控数据集"
        "（共 1,752 张高清图像，含货船、客船与小型浮标三类目标），按 8:2 划分训练集与验证集并保留独立测试集开展盲测。"
        "系统融合暗通道先验与 CLAHE 自适应去雾增强，依次构建传统机器学习基线、自建轻量 CNN 与微调 YOLOv8n 检测模型，"
        "并引入航道电子围栏（ROI）过滤近岸误检，实现了从能见度评估到目标精准识别的完整工程验证。"
    )

    with st.sidebar:
        st.header("海事值班控制台")
        dehaze_mode_labels = {
            "dcp_clahe": "暗通道+CLAHE",
            "dcp": "暗通道",
            "clahe": "CLAHE",
            "none": "关闭去雾",
        }
        dehaze_method = st.segmented_control(
            "去雾增强模式（自动匹配模型）",
            options=["dcp_clahe", "dcp", "clahe", "none"],
            default="dcp_clahe",
            format_func=lambda x: dehaze_mode_labels[x],
        )
        if dehaze_method is None:
            dehaze_method = "dcp_clahe"

        conf_thres = st.slider("检测置信度阈值", 0.10, 0.85, 0.30, 0.05)

        st.divider()
        st.subheader("航道电子围栏 (ROI)")
        enable_roi = st.toggle("启用 ROI 过滤近岸杂物", value=False)
        top_ignore = st.slider("顶部屏蔽比例（远岸/天空）", 0.0, 0.4, 0.10, 0.05, disabled=not enable_roi)
        bot_ignore = st.slider("底部屏蔽比例（近岸码头杂物）", 0.0, 0.4, 0.15, 0.05, disabled=not enable_roi)

    tab_demo, tab_data, tab_cls, tab_ablation, tab_overview = st.tabs(
        [
            ":material/radar: 巡检演示",
            ":material/bar_chart: 数据剖析",
            ":material/science: 模型对比",
            ":material/compare: 消融误差",
            ":material/groups: 项目分工",
        ]
    )

    with tab_demo:
        render_demo_tab(dehaze_method, conf_thres, enable_roi, top_ignore, bot_ignore)
    with tab_data:
        render_data_tab()
    with tab_cls:
        render_classification_tab()
    with tab_ablation:
        render_ablation_tab()
    with tab_overview:
        render_overview_tab()


if __name__ == "__main__":
    main()
