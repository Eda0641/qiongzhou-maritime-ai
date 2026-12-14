# 琼州智眸 · 琼州海峡海事目标智能识别与能见度增强系统

面向复杂海事监控场景的港口目标检测与图像去雾平台，聚焦**极端大雾降质、密集船只遮挡、近岸背景杂物干扰、远景小型浮标漏检**四大工程难题，提供从数据清洗、能见度分级、去雾增强、多模型基准对比到交互式 Web 监控工作台的完整实现。

---

## 核心特性

* **自适应海事图像去雾（[dehaze.py](src/preprocess/dehaze.py)）**：融合降采样加速的暗通道先验（DCP）与 LAB 空间限制对比度自适应直方图均衡（CLAHE），同步输出图像暗通道均值与综合雾浓度指数（`Clear` / `Light Fog` / `Heavy Fog`）。
* **训练与推理域名自动对齐**：针对标准原图（`detector_raw.pt`）与去雾增强图（`detector_dehazed.pt`）分别微调 YOLOv8n 检测器；前端切换去雾预处理模式时，系统自动路由至对应训练域的权重模型。
* **航道电子围栏（ROI）过滤**：支持针对固定岸基监控视角设置顶部远岸与底部近岸码头屏蔽比例，滤除近岸杂物引起的误检框。
* **高对比度防遮挡可视化**：采用荧光青（`Cargo_ship`）、荧光绿（`Passenger_ship`）、荧光黄（`Buoy`）高饱和标注框与智能避让标签排版，在浓雾与暗色海面背景下依然清晰可辨。
* **多层次算法基准验证**：内置手工视觉特征 + PCA/决策树/SVM、PyTorch 轻量卷积网络（`Custom-CNN`）以及 YOLOv8n 原图 vs 去雾消融对比流水线。

---

## 实验评测指标

### 1. 目标切片分类基准对比（1,200 个独立测试切片）

| 模型 | 测试集准确率 (Accuracy) | 宏平均 F1 (Macro-F1) | 小型浮标 (`Buoy`) F1 |
| :--- | :---: | :---: | :---: |
| 决策树 (`DecisionTree`) | 0.6725 | 0.5684 | 0.3797 |
| 支持向量机 (`SVM-RBF`) | 0.7650 | 0.6377 | 0.4229 |
| **自建轻量 CNN (`Custom-CNN`)** | **0.9442** | **0.9067** | **0.8786** |

### 2. 目标检测消融实验（318 张独立测试图 / 2,182 个目标框）

| 检测方案 | mAP@0.5 | mAP@0.5:0.95 | Precision（查准率） | Recall（查全率） |
| :--- | :---: | :---: | :---: | :---: |
| 标准原图微调 (`detector_raw.pt`) | **0.5648** | **0.2477** | 0.6466 | **0.5643** |
| 去雾增强微调 (`detector_dehazed.pt`) | 0.5508 | 0.2226 | **0.6826 (+3.6%)** | 0.5617 |

> **工程结论**：去雾增强显著抑制了浓雾散射引起的背景误检，使整体查准率提升 **3.6%**；系统通过先量化评估雾浓度并按需开启去雾与电子围栏过滤，兼顾不同能见度海况下的检测精度与稳定性。

---

## 目录结构

```text
qiongzhou-maritime-ai/
├── app.py                          # 云端部署根目录入口
├── app/
│   └── main.py                     # Streamlit 多页交互式海事视觉工作台
├── .streamlit/
│   └── config.toml                 # 主题配色与字体配置
├── src/
│   ├── preprocess/
│   │   ├── dehaze.py               # 暗通道先验 (DCP) + CLAHE 去雾与雾浓度评分
│   │   ├── prepare_data.py         # 数据清洗、8:2 划分、VOC->YOLO 转换与目标切片生成
│   │   └── eda_fog_analysis.py     # 数据分布统计与 K-means 能见度聚类分析
│   ├── baselines/
│   │   └── ml_baseline.py          # 手工特征 + PCA 降维 + 决策树 / SVM 分类基线
│   └── models/
│       ├── custom_cnn.py           # PyTorch 轻量 3 层 CNN 三分类器
│       ├── train_detector.py       # YOLOv8n 原图与去雾消融微调脚本
│       └── evaluate.py             # 独立测试集定量评估与防遮挡对比图导出
├── demo_samples/                   # 精选测试样例图（支持开箱在线演示）
├── weights/                        # 预训练/微调模型权重 (.pkl / .pt)
├── outputs/                        # 可视化分析图表与浓雾对比图
└── requirements.txt                # Python 依赖清单
```

---

## 快速开始

### 1. 克隆仓库并安装依赖

```bash
git clone https://github.com/Eda0641/qiongzhou-maritime-ai.git
cd qiongzhou-maritime-ai
pip install -r requirements.txt
```

### 2. 启动在线识别 Web 平台

仓库已内置微调权重（`weights/`）与测试样例（`demo_samples/`），安装依赖后可直接启动：

```bash
streamlit run app.py
```

启动后可在浏览器中上传港口监控图片或抽样测试图像，实时调节去雾算法、置信度阈值与航道电子围栏（ROI）参数。

---

## 复现训练与评测（可选）

若需使用完整原始 Pascal VOC 数据集从头复现预处理、基线与检测器训练流程：

```bash
# 1. 数据清洗、8:2 划分与 YOLO 格式转换
python -m src.preprocess.prepare_data --source-dir <your_dataset_dir> --out-dir data

# 2. 数据分布统计与能见度聚类分析
python -m src.preprocess.eda_fog_analysis

# 3. 训练传统基线与轻量 CNN 分类器
python -m src.baselines.ml_baseline
python -m src.models.custom_cnn --epochs 12

# 4. 微调 YOLOv8n 目标检测模型（建议在 GPU 环境下执行）
python -m src.models.train_detector --mode raw --epochs 60 --device 0
python -m src.models.train_detector --mode dehazed --epochs 60 --device 0

# 5. 在独立测试集上执行评估与对比图导出
python -m src.models.evaluate
```

---

## License

本项目采用 [MIT License](LICENSE) 开源许可。
