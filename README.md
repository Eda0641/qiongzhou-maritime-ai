# 琼州海峡港口海事目标智能识别与能见度增强系统

《人工智能导论（理工）》期末大作业工程代码库。围绕琼州海峡真实港口监控场景，解决**极端大雾、船只遮挡、近岸杂物干扰、小型浮标漏检**四大痛点，完整覆盖教材第 2–13 章核心知识点。

## 目录结构

```text
homework/
├── app/
│   └── main.py                 # 第10章 Streamlit 交互式海事监控 Web 应用
├── docs/
│   └── project_report_template.md  # 项目说明书草稿模板（对应大作业五段框架）
├── src/
│   ├── preprocess/
│   │   ├── dehaze.py           # 暗通道先验 (DCP) + CLAHE 去雾与雾浓度评分（训练/推理共用）
│   │   ├── prepare_data.py     # 解压清洗、8:2 划分 Train/Val、保留 Group4 为 Test、VOC->YOLO 转换
│   │   └── eda_fog_analysis.py # 类别分布、小目标面积分析、第6章 K-means 能见度聚类
│   ├── baselines/
│   │   └── ml_baseline.py      # 第5–6章：手工特征 + PCA 降维 + 决策树/SVM 基线对比
│   └── models/
│       ├── custom_cnn.py       # 第7–8章：PyTorch 自建轻量 CNN 三分类器
│       ├── train_detector.py   # 第10/12–13章：YOLOv8n 微调（支持原图 vs 去雾消融）
│       └── evaluate.py         # 独立测试集评估、混淆矩阵与错误样本导出
├── data/                       # 运行 prepare_data.py 后自动生成（不建议直接打包进代码ZIP）
├── weights/                    # 存放训练好的模型权重 (.pkl / .pt)
├── outputs/                    # 存放 PPT 图表 (ppt_assets/) 与错误样本对比图 (error_analysis/)
└── requirements.txt
```

## 快速运行指南

> 若本地有多个 Python 环境，请使用已安装 PyTorch/OpenCV/scikit-learn 的环境（本机实测可用：`D:\miniconda3\envs\samgeo\python.exe`）。

### 1. 补充安装界面与检测器依赖（如尚未安装）
```bash
pip install streamlit ultralytics
```

### 2. 数据清洗、8:2 划分与格式转换
```bash
python -m src.preprocess.prepare_data --source-dir "D:\Desktop\project1" --out-dir data
```

### 3. 生成数据探索与 K-means 能见度聚类图表（PPT 素材）
```bash
python -m src.preprocess.eda_fog_analysis
```

### 4. 运行第 5–8 章课本基础模型对比实验（纯 CPU 仅需 1–2 分钟）
```bash
python -m src.baselines.ml_baseline
python -m src.models.custom_cnn --epochs 12
```

### 5. 微调目标检测模型（推荐在免费云端 GPU 上运行）
无 NVIDIA 独立显卡时，建议将 `data/yolo_raw` 与 `data/yolo_dehazed` 打包上传至 **Kaggle / 百度飞桨 AI Studio / Colab** 运行：
```bash
python -m src.models.train_detector --mode raw --epochs 60 --device 0
python -m src.models.train_detector --mode dehazed --epochs 60 --device 0
```
训练完成后将 `weights/detector_raw.pt` 与 `weights/detector_dehazed.pt` 放回本地 `weights/` 目录，再在本地运行测试集评估与错误样本导出：
```bash
python -m src.models.evaluate
```

### 6. 启动交互式海事监控 Web 应用
```bash
streamlit run app/main.py
```
