"""
琼州海峡海事目标智能识别系统（Streamlit 多页面导引版）。

启动方式：
    streamlit run app/main.py
"""

from __future__ import annotations

import csv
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

CUTE_LOADER_HTML = """
<style>
@keyframes bobbing {
  0%, 100% { transform: translateY(0px) rotate(-2deg); }
  50% { transform: translateY(-6px) rotate(2deg); }
}
@keyframes waveMove {
  0% { transform: translateX(0px); }
  50% { transform: translateX(-10px); }
  100% { transform: translateX(0px); }
}
.maritime-loader-box {
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 10px 16px;
  border-radius: 12px;
  background: linear-gradient(135deg, #e0f7fa 0%, #e8f5e9 100%);
  border: 1px solid #b2ebf2;
  margin-bottom: 10px;
}
.cute-boat {
  font-size: 32px;
  display: inline-block;
  animation: bobbing 1.4s ease-in-out infinite;
}
.cute-wave {
  font-size: 14px;
  color: #00796b;
  font-weight: 600;
  animation: waveMove 2s ease-in-out infinite;
}
</style>
<div class="maritime-loader-box">
  <span class="cute-boat">⛵</span>
  <div>
    <div style="font-weight:700;color:#004d40;font-size:15px;">海事巡检小船正在破浪识别中...</div>
    <div class="cute-wave">🌊 正在扫描海面目标与能见度，请稍候</div>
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
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        text_y = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, text_y - th - 8), (x1 + tw + 8, text_y), color, -1)
        cv2.putText(canvas, label, (x1 + 4, text_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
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
    col_in, col_sample = st.columns([2, 1])
    with col_in:
        uploaded = st.file_uploader("上传港口监控图像 (JPG / PNG)", type=["jpg", "jpeg", "png"])
    with col_sample:
        test_dir = ROOT_DIR / "data" / "yolo_raw" / "images" / "test"
        demo_dir = ROOT_DIR / "demo_samples"
        sample_dir = test_dir if test_dir.exists() else demo_dir
        sample_files = sorted(sample_dir.glob("*.jpg"))[:30] if sample_dir.exists() else []
        chosen_sample = st.selectbox(
            "或直接抽样测试图片",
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
        st.info("请在上方上传一张琼州海峡监控图片，或从独立测试集中抽样一张图片开始识别。")
        return

    matched_weight, matched_desc = select_matched_weight(dehaze_method)
    counts = {c: 0 for c in CLASSES}
    filtered_cnt = 0
    t_infer = 0.0

    loader_slot = st.empty()
    loader_slot.markdown(CUTE_LOADER_HTML, unsafe_allow_html=True)

    with st.status("正在执行海事图像智能巡检流水线...", expanded=True) as status:
        st.write(f"1️⃣ **图像校验**：已读取监控画面（分辨率 `{img_bgr.shape[1]}×{img_bgr.shape[0]}`）")

        t0 = time.perf_counter()
        fog_before = estimate_fog_metrics(img_bgr)
        visibility_label = classify_visibility(fog_before["fog_score"])
        st.write(
            f"2️⃣ **能见度评估**：暗通道均值 `{fog_before['dark_channel_mean']}`，"
            f"综合雾指数 `{fog_before['fog_score']}` → 判定为 **{visibility_label}**"
        )

        enhanced_bgr = enhance_maritime_image(img_bgr, method=dehaze_method)
        t_dehaze = (time.perf_counter() - t0) * 1000.0
        st.write(f"3️⃣ **去雾增强预处理**：已完成 `{dehaze_method}` 处理（耗时 `{t_dehaze:.1f} ms`）")

        result_bgr = enhanced_bgr.copy()
        if matched_weight is not None:
            try:
                st.write(f"4️⃣ **目标检测推理**：自动匹配 **{matched_desc}** 定位货船、客船与小型浮标...")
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
                    st.write(f"5️⃣ **航道电子围栏 (ROI)**：已过滤近岸/远岸杂物误检框 `{filtered_cnt}` 个")
                else:
                    st.write("5️⃣ **航道电子围栏 (ROI)**：未开启，保留全画面检测结果")

                for cid in cls_ids:
                    cname = pred.names.get(int(cid), "")
                    if cname in counts:
                        counts[cname] += 1
                result_bgr = draw_detections(enhanced_bgr, boxes, cls_ids, confs, pred.names)
            except ImportError:
                st.error("当前环境未安装 ultralytics，无法执行检测推理，请运行: pip install ultralytics")
        else:
            st.warning("weights/ 下暂无微调后的检测器权重，当前仅展示能见度评估与去雾增强效果。")

        status.update(label="✅ 巡检完成！已生成荧光标注与通航风险评估", state="complete", expanded=False)

    loader_slot.empty()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("原始监控画面")
        st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
    with c2:
        st.subheader("去雾识别结果")
        st.image(cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    st.divider()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("当前能见度评估", visibility_label, f"雾指数 {fog_before['fog_score']}")
    m2.metric("货船 (Cargo)", f"{counts['Cargo_ship']} 艘")
    m3.metric("客船 (Passenger)", f"{counts['Passenger_ship']} 艘")
    m4.metric("小型浮标 (Buoy)", f"{counts['Buoy']} 个")
    m5.metric("端到端耗时", f"{t_dehaze + t_infer:.0f} ms", f"过滤近岸杂物 {filtered_cnt} 个")

    if "浓雾" in visibility_label:
        st.warning("⚠️ 检测到当前处于浓雾海况，建议开启去雾增强并重点核查小型浮标与交叉航道船只。")


def render_data_tab() -> None:
    """子页 2：数据集与三大海事难点剖析。"""
    st.subheader("数据集构成与真实场景三大难点")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("总有效图像", "1,752 张", "1920×1080 高清")
    c2.metric("训练集 (80%)", "1,148 张", "来自 1+2+3 组")
    c3.metric("验证集 (20%)", "286 张", "用于选优防过拟合")
    c4.metric("独立测试集", "318 张", "第 4 组全程盲测")

    assets_dir = ROOT_DIR / "outputs" / "ppt_assets"
    col_a, col_b = st.columns(2)
    with col_a:
        if (assets_dir / "class_distribution.png").exists():
            st.image(str(assets_dir / "class_distribution.png"), caption="各类别标注框数量分布（Buoy 属少数类）", use_container_width=True)
        if (assets_dir / "visibility_kmeans.png").exists():
            st.image(str(assets_dir / "visibility_kmeans.png"), caption="第 6 章 K-means 能见度聚类（晴朗 / 轻雾 / 浓雾）", use_container_width=True)
    with col_b:
        if (assets_dir / "bbox_area_boxplot.png").exists():
            st.image(str(assets_dir / "bbox_area_boxplot.png"), caption="目标框像素面积占比（Buoy 为极小目标）", use_container_width=True)
        if (assets_dir / "dehaze_comparison_sample.png").exists():
            st.image(str(assets_dir / "dehaze_comparison_sample.png"), caption="极端浓雾图像去雾增强前后对比", use_container_width=True)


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
        st.table(display_cls_rows)

    c1, c2, c3 = st.columns(3)
    with c1:
        if (assets_dir / "pca_feature_projection.png").exists():
            st.image(str(assets_dir / "pca_feature_projection.png"), caption="PCA 特征二维分布投影", use_container_width=True)
    with c2:
        if (assets_dir / "custom_cnn_training_curve.png").exists():
            st.image(str(assets_dir / "custom_cnn_training_curve.png"), caption="自建 CNN 训练收敛曲线", use_container_width=True)
    with c3:
        if (assets_dir / "custom_cnn_cm.png").exists():
            st.image(str(assets_dir / "custom_cnn_cm.png"), caption="自建 CNN 独立测试集混淆矩阵", use_container_width=True)


def render_ablation_tab() -> None:
    """子页 4：目标检测消融实验与浓雾错误样本剖析。"""
    assets_dir = ROOT_DIR / "outputs" / "ppt_assets"
    err_dir = ROOT_DIR / "outputs" / "error_analysis"

    st.subheader("1. 目标检测消融实验：标准原图 vs 去雾增强")
    st.markdown(
        "- **标准原图微调模型**：在原始监控图上微调，保留完整原始纹理，综合定位精度与查全率更高，适合晴朗或轻雾天气。\n"
        "- **去雾增强微调模型**：在 DCP+CLAHE 去雾图上微调，显著抑制雾天背景干扰，**查准率提升 +3.6%（0.6466 → 0.6826）**，适合浓雾天减少误报。\n"
        "- **系统自动匹配策略**：用户在左侧栏开关去雾预处理时，系统会自动调用训练域一致的模型权重，无需手动区分。"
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
        st.table(display_det_rows)

    compare_imgs = sorted(err_dir.glob("compare_*.png"))[:3] if err_dir.exists() else []
    if compare_imgs:
        st.subheader("2. 浓雾测试集典型对比与错误样本剖析")
        st.caption("图例说明：荧光青 [C] = 货船，荧光绿 [P] = 客船，荧光黄 [B] = 小型浮标（采用紧凑标签防遮挡）")
        for img_p in compare_imgs:
            st.image(str(img_p), caption=img_p.name, use_container_width=True)


def render_overview_tab() -> None:
    """子页 4：项目背景、技术架构与团队分工。"""
    st.subheader("项目背景与工程架构")
    st.markdown(
        """
        1. **目标用户与价值**：服务于琼州海峡港口海事监控中心值班员与航道安全调度员，辅助大雾、高密度通航环境下的船只与航标实时监管。
        2. **三大核心难点与对应解法**：
           - **极端大雾多** → 暗通道先验（DCP）+ CLAHE 自适应去雾增强 + K-means 能见度分级；
           - **船只相互遮挡 & 小型浮标漏检** → 预训练 YOLOv8n 迁移微调 + 高对比度荧光标注；
           - **近岸杂物干扰多** → 航道电子围栏（ROI）空间过滤机制。
        3. **完整开发流程（第 10 章工程规范）**：
           `原始监控输入` → `雾浓度量化评估` → `去雾增强预处理` → `匹配检测器推理` → `ROI 围栏过滤` → `结果可视化与通航风险提示`。
        """
    )
    st.subheader("小组成员分工")
    st.table(
        [
            {"成员": "马希伦", "承担角色": "PPT 制作与流程设计", "核心工作": "负责系统技术路线与处理流程图设计，统筹实验图表与消融素材整理，完成汇报 PPT 制作与答辩演练"},
            {"成员": "陈盈", "承担角色": "数据整理与说明书撰写", "核心工作": "负责琼州海峡数据集调研筛选、清洗核查与 8:2 划分，开展数据统计分析并完成项目说明书撰写定稿"},
            {"成员": "刘梓仪", "承担角色": "模型搭建与网站开发", "核心工作": "负责去雾预处理、基线/CNN/YOLOv8n 模型搭建与评估，完成 Streamlit 交互网站开发与云端部署"},
        ]
    )


def main() -> None:
    st.set_page_config(page_title="琼州海峡海事目标智能识别系统", layout="wide")
    st.title("琼州海峡海事目标智能识别系统")
    st.markdown(
        "<p style='font-size:13.5px; color:#555; line-height:1.6; margin-top:-6px;'>"
        "针对琼州海峡通航密集、大雾频发、船只相互遮挡及近岸杂物干扰等海事监管痛点，本项目选用琼州海峡港口实景监控数据集"
        "（共 1,752 张高清图像，含货船、客船与小型浮标三类目标），按 8:2 划分训练集与验证集并保留独立测试集开展盲测。"
        "系统融合暗通道先验与 CLAHE 自适应去雾增强，依次构建传统机器学习基线、自建轻量 CNN 与微调 YOLOv8n 检测模型，"
        "并引入航道电子围栏（ROI）过滤近岸误检，实现了从能见度评估到目标精准识别的完整工程验证。"
        "</p>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("⚙️ 识别与增强设置")
        dehaze_method = st.selectbox(
            "去雾增强模式（自动匹配对应模型）",
            options=["dcp_clahe", "dcp", "clahe", "none"],
            format_func=lambda x: {
                "dcp_clahe": "暗通道 + CLAHE（浓雾推荐）",
                "dcp": "暗通道先验去雾 (DCP)",
                "clahe": "自适应直方图均衡 (CLAHE)",
                "none": "关闭去雾（晴朗原图模式）",
            }[x],
        )
        conf_thres = st.slider("检测置信度阈值", 0.10, 0.85, 0.30, 0.05)

        st.divider()
        st.subheader("🛡️ 近岸杂物电子围栏 (ROI)")
        enable_roi = st.checkbox("启用航道 ROI 过滤近岸杂物", value=False)
        top_ignore = st.slider("顶部屏蔽比例（远岸/天空）", 0.0, 0.4, 0.10, 0.05, disabled=not enable_roi)
        bot_ignore = st.slider("底部屏蔽比例（近岸码头杂物）", 0.0, 0.4, 0.15, 0.05, disabled=not enable_roi)

    tab_demo, tab_data, tab_cls, tab_ablation, tab_overview = st.tabs(
        [
            "巡检演示",
            "数据剖析",
            "模型对比",
            "消融误差",
            "项目分工",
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
