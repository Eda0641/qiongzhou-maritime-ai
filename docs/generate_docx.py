"""
将项目说明书生成为排版规范的 Word (.docx) 文档，并自动嵌入实验图表与对比图。
输出路径：D:\\Desktop\\homework\\docs\\项目说明书.docx
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(r"D:\Desktop\homework")
ASSETS = ROOT / "outputs" / "ppt_assets"
ERRORS = ROOT / "outputs" / "error_analysis"


def set_run_font(run, font_name: str = "微软雅黑", size_pt: float = 10.5, bold: bool = False, color: tuple[int, int, int] | None = None) -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def add_heading_cn(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(level=level)
    run = p.add_run(text)
    sizes = {1: 15, 2: 12.5, 3: 11}
    set_run_font(run, "微软雅黑", sizes.get(level, 11), bold=True, color=(20, 58, 102))
    p.paragraph_format.space_before = Pt(10 if level == 1 else 6)
    p.paragraph_format.space_after = Pt(4)


def add_para(doc: Document, text: str, bold_prefix: str = "", space_after: float = 4) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        set_run_font(r0, "微软雅黑", 10.5, bold=True)
    r = p.add_run(text)
    set_run_font(r, "微软雅黑", 10.5)


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(3)
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        set_run_font(r0, "微软雅黑", 10.5, bold=True)
    r = p.add_run(text)
    set_run_font(r, "微软雅黑", 10.5)


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = ""
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        set_run_font(r, "微软雅黑", 9.5, bold=True, color=(255, 255, 255))
        set_cell_shading(hdr_cells[i], "1F4E79")

    for row_idx, row_data in enumerate(rows):
        cells = table.rows[row_idx + 1].cells
        bg = "F4F7FA" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, val in enumerate(row_data):
            cells[col_idx].text = ""
            p = cells[col_idx].paragraphs[0]
            r = p.add_run(val)
            set_run_font(r, "微软雅黑", 9.5)
            set_cell_shading(cells[col_idx], bg)

    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 5.6) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(6)
    r = p_cap.add_run(caption)
    set_run_font(r, "微软雅黑", 9.0, color=(90, 90, 90))


def build_docx() -> Path:
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    # 封面标题区
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(12)
    p_title.paragraph_format.space_after = Pt(6)
    r_t = p_title.add_run("《人工智能导论（理工）》期末大作业项目说明书")
    set_run_font(r_t, "微软雅黑", 18, bold=True, color=(20, 58, 102))

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(12)
    r_s = p_sub.add_run("项目名称：琼州海峡海事目标智能识别与能见度增强系统\n代码仓库：https://github.com/Eda0641/qiongzhou-maritime-ai\n日期：2026 年 12 月")
    set_run_font(r_s, "微软雅黑", 10.5, color=(80, 80, 80))

    # 一、项目背景与需求分析
    add_heading_cn(doc, "一、项目背景与需求分析", 1)
    add_heading_cn(doc, "1.1 专业场景与目标用户", 2)
    add_para(
        doc,
        "琼州海峡是我国最繁忙的客滚轮渡与近海货运通道之一，航道内货船、客船通航密度高，且海面分布大量用于航道指引的小型浮标。本系统面向琼州海峡港口海事监控中心值班员、航道安全调度员及海事巡检人员，为其提供全天候、自动化的港口监控画面目标识别与通航风险辅助研判工具。",
    )
    add_heading_cn(doc, "1.2 实际痛点分析", 2)
    add_bullet(doc, "极端大雾天气频发：", "海峡气象条件复杂，大量监控画面存在严重雾气干扰，图像对比度急剧下降、整体灰白发蒙，导致远距离船只和小型浮标极易漏检。")
    add_bullet(doc, "船只相互遮挡与目标尺度悬殊：", "港口及航道内客船、货船密集交汇，船体之间常出现部分遮挡；同时，小型浮标（Buoy）在 1920×1080 高清画面中像素占比极小，在深度神经网络连续下采样后极易丢失空间特征。")
    add_bullet(doc, "近岸杂物背景干扰：", "港口近岸存在码头设施、塔吊及漂浮杂物，易引起识别模型的误报（False Positive），增加值班人员核查负担。")

    add_heading_cn(doc, "1.3 系统功能与工程价值", 2)
    add_para(
        doc,
        "用户输入港口监控图像（支持本地上传或测试集抽样）→ 系统自动完成雾浓度评估与去雾增强 → 定位并识别 Cargo_ship（货船）、Passenger_ship（客船）与 Buoy（小型浮标）三类目标 → 可选启用航道电子围栏（ROI）过滤近岸杂物 → 输出荧光高对比度标注画面、各类目标实时计数、能见度等级、端到端推理耗时与浓雾通航安全提示。系统能够显著减轻监控人员的视觉疲劳，降低小型航标漏检与近岸误报风险，具备良好的工程实用价值。",
    )

    # 二、技术原理与算法设计
    add_heading_cn(doc, "二、技术原理与算法设计", 1)
    add_heading_cn(doc, "2.1 数据来源、清洗与划分规范", 2)
    add_para(
        doc,
        "本项目使用琼州海峡港口监控实景数据集（pic_group1 至 pic_group4），图像分辨率为 1920×1080，标注格式为 Pascal VOC（.xml），包含 Cargo_ship（货船）、Passenger_ship（客船）和 Buoy（小型浮标）三个类别。预处理脚本 src/preprocess/prepare_data.py 执行了以下清洗与划分步骤：",
    )
    add_bullet(doc, "异常样本过滤：", "剔除 pic_group1 中 1 张缺失 .xml 标注的图像及 pic_group4 中 2 张缺失 .xml 标注的图像，保留有效图像共 1,752 张。")
    add_bullet(doc, "严格防止测试集泄露：", "将 pic_group1（535 张）、pic_group2（517 张）、pic_group3（382 张）合并为 1,434 张训练开发池，按固定随机种子（seed=42）以 8:2 划分为训练集（1,148 张）与验证集（286 张）；将 pic_group4（318 张，含 2,182 个目标框）全程封存为独立盲测集，不参与任何训练或超参数调优。")
    add_bullet(doc, "格式转换与切片构建：", "将 VOC XML 坐标转换为归一化 YOLO .txt 格式；同时从真实标注框中裁剪三类目标切片（训练集 1,200 个、验证集 1,200 个、测试集 1,200 个），用于课程基础分类模型的对比实验。")

    add_heading_cn(doc, "2.2 数据探索与去雾预处理原理", 2)
    add_bullet(doc, "基于 K-means 的海事能见度聚类（eda_fog_analysis.py）：", "提取每张图像的灰度对比度标准差与暗通道均值，经标准化后利用 K-means（K=3）自动聚为“晴朗（Clear）”、“轻雾（Light Fog）”与“浓雾（Heavy Fog）”三类，定量刻画海峡大雾样本占比。")
    add_bullet(doc, "暗通道先验（DCP）+ CLAHE 去雾增强（dehaze.py）：", "依据大气散射物理模型 I(x) = J(x)t(x) + A(1 - t(x))，通过降采样估计大气光 A 与透射率 t(x) 复原无雾图像，并结合 LAB 空间下的限制对比度自适应直方图均衡化（CLAHE）进一步提升局部纹理对比度。训练脚本与网页端推理共用同一模块，确保前后预处理完全一致。")

    add_heading_cn(doc, "2.3 模型选型、递进路线与训练/微调说明", 2)
    add_para(
        doc,
        "为充分运用课程所学并避免“黑盒调包”，本项目设计了“传统机器学习基线 → 自建深度学习网络 → 预训练检测器微调”的三层递进技术方案：",
    )
    add_styled_table(
        doc,
        ["模型层级", "算法 / 架构", "核心原理与选型依据", "预训练与小组实际训练/微调说明"],
        [
            ["传统基线", "PCA + 决策树 / SVM-RBF\n(ml_baseline.py)", "提取 54 维手工特征（HSV 16-bin 直方图、宽高比、Sobel 边缘梯度统计），用 PCA 降维可视化并训练分类器。", "全部由小组从零提取特征并训练（未使用任何预训练模型）。"],
            ["自建深度模型", "轻量 3 层 CNN\n(custom_cnn.py)", "使用 PyTorch 搭建 Conv2d + BatchNorm + ReLU + MaxPool 3 层特征提取器与自适应池化分类头。", "全部由小组亲手搭建网络并从零训练（12 Epochs，CPU 耗时 103.8s）。"],
            ["目标检测定位", "YOLOv8n\n(train_detector.py)", "Anchor-Free 高效检测架构，具备多尺度特征融合能力，兼顾实时性与小目标定位。", "使用 COCO 预训练权重 yolov8n.pt 初始化骨干特征，由小组在琼州海峡原始集与去雾集上分别完成 60 Epochs 全量微调（输出 detector_raw.pt 与 detector_dehazed.pt）。"],
        ],
    )

    # 三、系统实现与应用落地
    add_heading_cn(doc, "三、系统实现与应用落地", 1)
    add_heading_cn(doc, "3.1 模块化工程结构", 2)
    add_para(
        doc,
        "系统按预处理（src/preprocess/）、传统基线（src/baselines/）、深度模型（src/models/）、权重归档（weights/）、演示样本（demo_samples/）与交互前端（app/main.py 及云端入口 app.py）模块化组织，所有依赖已记录于 requirements.txt（采用 opencv-python-headless 兼容云端 Linux 环境）。",
    )
    add_heading_cn(doc, "3.2 网页交互界面与核心处理流程", 2)
    add_para(
        doc,
        "基于 Streamlit 构建了包含 5 个 4 字导引子页（巡检演示、数据剖析、模型对比、消融误差、项目分工）的交互式 Web 应用：",
    )
    add_bullet(doc, "参数与输入：", "支持用户上传本地监控图或从测试集抽样；侧边栏可切换去雾增强模式、调节置信度阈值，并开关航道电子围栏（ROI）屏蔽顶部远岸天空与底部近岸码头杂物。")
    add_bullet(doc, "过程可视化与自动模型匹配：", "推理时展示摇晃小船破浪加载动画与 5 步文字进度节点（图像校验 → 能见度评估 → 去雾增强 → 自动匹配对应训练域模型 → ROI 过滤）。当开启去雾时自动调用 detector_dehazed.pt，关闭去雾时自动调用 detector_raw.pt，保证训练与推理预处理严格一致。")
    add_bullet(doc, "荧光高对比度展示：", "使用荧光青（货船）、荧光绿（客船）、荧光黄（小型浮标）并列对比原图与增强识别结果，下方统计三类目标计数、能见度等级、端到端耗时（ms）与浓雾通航安全提示。")

    # 四、实验结果与效果展示
    add_heading_cn(doc, "四、实验结果与效果展示", 1)
    add_heading_cn(doc, "4.1 数据集分布与 K-means 能见度聚类", 2)
    add_para(
        doc,
        "统计表明，训练集含货船 4,371 框、客船 2,910 框、小型浮标 1,260 框；测试集含货船 494 框、客船 1,449 框、小型浮标 239 框。Buoy 在画面中像素面积占比显著低于船只，属于“小目标 + 少数类”双重难点。经 K-means 聚类，训练集包含晴朗 148 张、轻雾 464 张、浓雾 536 张；独立测试集包含晴朗 67 张、轻雾 156 张、浓雾 95 张，定量印证了大雾样本占比极高的场景特征。",
    )
    add_figure(doc, ASSETS / "class_distribution.png", "图 4-1 琼州海峡数据集各划分目标框数量分布", 5.2)
    add_figure(doc, ASSETS / "bbox_area_boxplot.png", "图 4-2 三类目标在画面中的像素面积占比箱线图", 5.2)
    add_figure(doc, ASSETS / "visibility_kmeans.png", "图 4-3 基于 K-means 的监控画面能见度聚类分布", 5.2)
    add_figure(doc, ASSETS / "dehaze_comparison_sample.png", "图 4-4 极端浓雾样本暗通道 + CLAHE 去雾前后对比", 5.6)

    add_heading_cn(doc, "4.2 目标切片三代分类模型对比（1,200 个独立测试切片）", 2)
    add_styled_table(
        doc,
        ["模型名称", "测试集准确率 (Accuracy)", "宏平均 F1 分数 (Macro-F1)", "小型浮标 (Buoy) F1"],
        [
            ["决策树 (DecisionTree)", "0.6725", "0.5684", "0.3797"],
            ["支持向量机 (SVM-RBF)", "0.7650", "0.6377", "0.4229"],
            ["自建轻量卷积网络 (Custom-CNN)", "0.9442", "0.9067", "0.8786"],
        ],
    )
    add_para(
        doc,
        "实验表明，传统手工颜色与边缘特征在复杂海面光影与小目标下区分能力有限（Buoy F1 仅 0.4229）；而自建 3 层 CNN 通过卷积层自动学习局部空间结构，测试集准确率跃升至 94.42%，Buoy F1 提升至 0.8786。",
    )
    add_figure(doc, ASSETS / "pca_feature_projection.png", "图 4-5 手工特征 PCA 二维分布投影", 5.0)
    add_figure(doc, ASSETS / "custom_cnn_training_curve.png", "图 4-6 自建 CNN 训练损失与验证准确率收敛曲线", 5.0)
    add_figure(doc, ASSETS / "custom_cnn_cm.png", "图 4-7 自建 CNN 在 1,200 个独立测试切片上的混淆矩阵", 4.4)

    add_heading_cn(doc, "4.3 目标检测消融实验（pic_group4 独立测试集，318 张图 / 2,182 个目标框）", 2)
    add_styled_table(
        doc,
        ["检测方案", "综合检测精度 (mAP@0.5)", "严格定位精度 (mAP@0.5:0.95)", "查准率（误报控制）", "查全率（漏检控制）"],
        [
            ["标准原图微调模型 (detector_raw.pt)", "0.5648", "0.2477", "0.6466", "0.5643"],
            ["去雾增强微调模型 (detector_dehazed.pt)", "0.5508", "0.2226", "0.6826 (+3.6%)", "0.5617"],
        ],
    )
    add_para(
        doc,
        "消融结论与系统可用性：在浓雾场景下，去雾预处理能够恢复目标边缘并抑制雾气散射导致的背景误检，使查准率提升 3.6 个百分点；而在晴朗或轻雾图像上强行全局去雾会轻微放大海面波纹噪声，导致全局 mAP@0.5 略降。因此系统采用“先评估雾浓度、按需开启去雾 + 自动匹配训练域模型 + ROI 围栏过滤”的自适应策略。在本地纯 CPU 环境（Intel Core Ultra 5 125H）下，318 张测试集平均单帧预处理 1.4 ms、推理 164.6 ms，响应流畅，并已适配云端部署。",
    )

    compare_imgs = sorted(ERRORS.glob("compare_*.png"))[:2]
    for idx, cmp_img in enumerate(compare_imgs, start=1):
        add_figure(doc, cmp_img, f"图 4-{7 + idx} 浓雾测试样本原图直接检测与去雾增强后检测对比 ({cmp_img.name})", 5.8)

    # 五、小组成员分工与总结
    add_heading_cn(doc, "五、小组成员分工与总结", 1)
    add_heading_cn(doc, "5.1 小组成员分工", 2)
    add_styled_table(
        doc,
        ["成员姓名", "承担角色", "具体完成的工作"],
        [
            ["马希伦", "PPT 制作与流程设计", "负责系统技术路线与工程处理流程图（能见度评估→去雾增强→目标检测→ROI 过滤）设计；统筹整理实验结果图表、消融对比数据与典型案例素材，完成 10 分钟课堂汇报 PPT 制作与答辩演练。"],
            ["陈盈", "数据整理与说明书撰写", "负责琼州海峡港口实景监控数据集的调研筛选、标注核查、异常过滤及 8:2 规范划分；开展数据分布统计与能见度特征梳理，并完成《项目说明书》全文撰写、图表整合与定稿。"],
            ["刘梓仪", "模型搭建与网站开发", "负责去雾预处理、传统基线、自建轻量 CNN 与 YOLOv8n 消融微调的模型搭建及独立测试集评估；完成 Streamlit 多页面交互式海事识别网站开发、功能测试与云端部署。"],
        ],
    )

    add_heading_cn(doc, "5.2 项目不足与改进方向", 2)
    add_bullet(doc, "极端远景小浮标与严重遮挡仍存在漏检：", "单帧静态图像在船体完全遮挡小型浮标时缺少上下文信息，后续可引入多目标跟踪算法（如 ByteTrack）利用连续视频帧的时序轨迹预测被短时遮挡的目标。")
    add_bullet(doc, "固定矩形 ROI 围栏的适应性局限：", "当前电子围栏按画面上下比例划定航道区域，若监控摄像头云台旋转变焦则需重新调节比例，后续可升级为网页端交互式多边形掩膜绘制或基于语义分割自动提取水天线。")
    add_bullet(doc, "全天候样本覆盖度：", "当前数据集主要覆盖白天晴朗至浓雾海况，后续可补充夜间低照度及暴雨场景样本，进一步提升模型在全天候海洋工程环境下的鲁棒性。")

    out_path = ROOT / "docs" / "项目说明书.docx"
    doc.save(out_path)
    print("DOCX saved to:", out_path)
    return out_path


if __name__ == "__main__":
    build_docx()
