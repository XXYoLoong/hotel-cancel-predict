# HotelCancel-Predict

**酒店订单取消风险预测** — 基于 Kaggle [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) 数据集的二分类机器学习项目。

预测酒店预订订单是否会被取消，输出取消概率与风险等级（低 / 中 / 高），并提供完整训练流水线、10 张可视化图表、项目报告与商业计划书 Word 导出。

> **GitHub 仓库建议名**：`hotel-cancel-predict`  
> **隐私声明**：使用公开学术数据集，已剔除 PII 与标签泄露字段，仅用于学习与研究。

---

## 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/XXYoLoong/hotel-cancel-predict.git
cd hotel-cancel-predict

# 2. 安装依赖
pip install -r requirements.txt

# 3. 一键运行（自动下载数据 → 训练 → 评估 → 生成报告）
python run_all.py
```

**Windows** 也可双击 `启动项目.bat`，效果相同。

运行完成后，优先查看根目录 **`成果汇总/`**（图表 + 报告扁平存放，便于提交作业）。

---

## 数据集

| 项目 | 说明 |
|------|------|
| 名称 | Hotel Booking Demand |
| 来源 | [Kaggle — jessemostipak/hotel-booking-demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |
| 论文 | [António et al., 2019](https://www.sciencedirect.com/science/article/pii/S2352340918315191) |
| 规模 | 约 **119,390** 行 × **32** 列 |
| 目标列 | `is_canceled`（0 = 未取消，1 = 已取消） |
| 本地路径 | `data/raw/hotel_bookings.csv` |

**标签分布**（清洗前）：未取消约 63%，已取消约 37%（中度不平衡）。

### 数据获取方式

1. **自动下载（推荐）**：配置 Kaggle API 后，`run_all.py` 会自动拉取  
2. **手动下载**：从 Kaggle 下载 `hotel_bookings.csv` 放入 `data/raw/`  
3. **断点续传**：网络中断时执行 `python scripts/resume_download.py`

### Kaggle API 配置（任选其一）

```text
# 方式 A：新版令牌（推荐）
Windows:  %USERPROFILE%\.kaggle\access_token
Linux:    ~/.kaggle/access_token

# 方式 B：环境变量
KAGGLE_API_TOKEN=你的令牌

# 方式 C：经典 kaggle.json
Windows:  %USERPROFILE%\.kaggle\kaggle.json
```

验证：`kaggle competitions list`  
使用前请在 [数据集页面](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) 接受使用条款。

---

## 模型与训练

### 模型方案

| 角色 | 算法 | 说明 |
|------|------|------|
| 基准模型 | Logistic Regression + StandardScaler | 线性对照 |
| **主模型** | **LightGBM Classifier** | 生产推荐；失败时自动降级 XGBoost / RandomForest |

主模型关键参数：`n_estimators=300`，`learning_rate=0.05`，`class_weight=balanced`，`random_state=42`。

### 训练流程

`run_all.py` 按顺序执行：

```text
下载数据 → 数据质量检查 → 清洗与特征工程 → 划分训练/测试集
→ 训练基准模型 + 主模型 → 测试集评估 → 生成图表与报告 → 单条预测演示
```

**数据划分**（`src/preprocess.py`）：

| 集合 | 比例 | 文件 | 用途 |
|------|------|------|------|
| 训练集 | 70% | `data/processed/train.csv` | 模型训练、编码器拟合 |
| 测试集 | 30% | `data/processed/test.csv` | **最终指标与图 07–10** |

划分方式：`train_test_split(test_size=0.3, stratify=y, random_state=42)`，保证取消率一致、结果可复现。

### 特征工程

构造 10+ 项工程特征，例如：

- `total_stays` / `total_guests` — 入住晚数与人数  
- `has_previous_cancellation` — 历史取消倾向  
- `booking_behavior_score` — 行为综合分  
- `is_peak_season` — 旺季标记  

**已删除**：`reservation_status` 等泄露字段；name / email / credit_card 等 PII。

### 单独训练相关命令

```bash
# 完整流水线
python run_all.py

# 仅重新生成商业计划书 + Word
python scripts/export_business_plan_docx.py

# 验证 Word 格式（** 应转为加粗，不残留星号）
python scripts/verify_docx_format.py
```

---

## 结果在哪里看

### 推荐：成果汇总（一键打包查看）

运行后自动生成 **`成果汇总/`**，单层目录，含图表与报告副本：

```text
成果汇总/
├── 01_label_distribution.png … 10_feature_importance.png   # 10 张图
├── model_metrics.json                                        # 指标
├── project_summary.md                                        # 项目总结
├── business_plan.md / business_plan.docx                     # 商业计划书
└── classification_report.txt                                 # 分类报告
```

### 详细输出目录

| 内容 | 路径 |
|------|------|
| **运行日志** | `outputs/logs/running_log.txt` |
| **模型指标 JSON** | `outputs/reports/model_metrics.json` |
| **分类报告** | `outputs/reports/classification_report.txt` |
| **项目总结** | `outputs/reports/project_summary.md` |
| **商业计划书 MD** | `outputs/reports/business_plan.md` |
| **商业计划书 Word** | `outputs/reports/business_plan.docx` |
| **10 张可视化图** | `outputs/figures/01~10_*.png` |
| **训练好的模型** | `outputs/models/hotel_cancel_model.pkl` |
| **预处理器** | `outputs/models/preprocessor.pkl` |
| **训练/测试集** | `data/processed/train.csv`、`test.csv` |

### 当前测试集性能（LightGBM，N = 35,763）

| 指标 | 基准 LR | 主模型 LightGBM |
|------|---------|-----------------|
| Accuracy | 0.8139 | **0.8725** |
| Precision | 0.7292 | **0.7997** |
| Recall | 0.7921 | **0.8754** |
| F1 | 0.7594 | **0.8358** |
| ROC-AUC | 0.9016 | **0.9523** |

> 以上数值来自真实训练，每次 `run_all.py` 会写入 `model_metrics.json`，非硬编码。

---

## 可视化图表（10 张）

| 编号 | 文件名 | 内容 |
|------|--------|------|
| 01 | `01_label_distribution.png` | 取消 / 未取消样本分布 |
| 02 | `02_hotel_type_cancel_rate.png` | 城市 vs 度假酒店取消率 |
| 03 | `03_lead_time_distribution.png` | 提前预订天数分布 |
| 04 | `04_month_cancel_rate.png` | 月份取消率 |
| 05 | `05_market_segment_cancel_rate.png` | 市场渠道取消率 |
| 06 | `06_deposit_type_cancel_rate.png` | 押金类型取消率 |
| 07 | `07_confusion_matrix.png` | 混淆矩阵（**测试集**） |
| 08 | `08_roc_curve.png` | ROC 曲线（**测试集**） |
| 09 | `09_precision_recall_curve.png` | PR 曲线（**测试集**） |
| 10 | `10_feature_importance.png` | Top20 特征重要性 |

图 01–06 为 EDA（全量清洗数据）；图 07–10 在独立测试集上评估。

---

## 单条订单预测

```python
from src.predict import predict_cancel_risk, demo_order, format_prediction

result = predict_cancel_risk(demo_order())
print(format_prediction(result))
```

**风险等级**（按取消概率）：

| 概率区间 | 等级 | 建议 |
|----------|------|------|
| 0.00 – 0.30 | 低风险 | 正常接待 |
| 0.30 – 0.70 | 中风险 | 短信 / 站内确认 |
| 0.70 – 1.00 | 高风险 | 人工回访、超售管控 |

---

## 项目结构

```text
hotel-cancel-predict/
├── data/
│   ├── raw/hotel_bookings.csv          # 原始数据（运行后生成）
│   └── processed/                      # 训练/测试集
├── src/                                # 核心源码
│   ├── download_data.py                # 数据下载
│   ├── preprocess.py                   # 清洗、特征、划分
│   ├── train.py                        # 模型训练
│   ├── evaluate.py                     # 评估与绘图
│   ├── predict.py                      # 单条预测
│   ├── generate_report.py              # 项目总结
│   ├── generate_business_plan.py       # 商业计划书 + Word
│   └── export_view.py                  # 同步至成果汇总
├── scripts/                            # 辅助脚本
├── notebooks/                          # Jupyter 探索
├── outputs/                            # 日志、图表、模型、报告
├── 成果汇总/                           # 便携查看（运行后生成）
├── run_all.py                          # 一键入口
├── 启动项目.bat                        # Windows 一键入口
└── requirements.txt
```

---

## 环境要求

- Python **3.9 – 3.11**（3.13 亦可尝试）
- Windows / macOS / Linux
- 依赖见 `requirements.txt`（pandas、scikit-learn、lightgbm、matplotlib 等）

---

## 上传 GitHub 说明

建议仓库名：**`hotel-cancel-predict`**

```bash
cd hotel-cancel-predict
git init
git add .
git commit -m "feat: hotel booking cancellation prediction pipeline"
git branch -M main
git remote add origin https://github.com/XXYoLoong/hotel-cancel-predict.git
git push -u origin main
```

**注意**：

- `.gitignore` 已排除原始 CSV、模型 `.pkl`、Kaggle 凭证；克隆后需运行 `python run_all.py` 生成数据与结果  
- 勿将 `~/.kaggle/` 凭证提交到仓库  
- `成果汇总/` 为本地生成目录，默认不上传

---

## 注意事项

- 禁止使用 `reservation_status` 等会造成**标签泄露**的字段  
- 禁止将 name、email、credit_card 等 **PII** 用于建模  
- 所有指标来自真实训练输出，非手工编造  
- 若 `成果汇总/` 同步失败，请关闭占用中的 Excel / Word 后重跑

---

## License

本项目仅供学习与研究使用。数据集版权归原作者所有，使用请遵循 [Kaggle 数据集条款](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)。
