"""根据真实运行结果生成商业计划书 Markdown，并支持导出 Word。"""

from datetime import datetime
from pathlib import Path

import pandas as pd

from src.business_plan_viz import (
    build_test_set_section,
    build_visualization_chapter,
    load_metrics,
    load_split_stats,
)
from src.config import (
    BUSINESS_PLAN_DOCX,
    BUSINESS_PLAN_MD,
    RAW_CSV,
    REPORTS_DIR,
    TEST_CSV,
    TRAIN_CSV,
)
from src.utils_logger import log

try:
    from src.md_to_docx import export_markdown_to_docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False


def _load_eda_dataframe() -> pd.DataFrame:
    if TRAIN_CSV.exists() and TEST_CSV.exists():
        train = pd.read_csv(TRAIN_CSV)
        test = pd.read_csv(TEST_CSV)
        return pd.concat([train, test], ignore_index=True)
    return pd.read_csv(RAW_CSV)


def _executive_summary(metrics: dict, split: dict) -> str:
    main = metrics["main_model"]
    base = metrics["baseline_model"]
    n_test = split.get("test_rows", 35763)
    return f"""## 执行摘要（Executive Summary）

**HotelCancel AI** 面向酒店订单取消风险预测，基于 Kaggle 公开数据集 **Hotel Booking Demand** 完成端到端技术验证。数据经清洗与特征工程后，按 **7:3 分层抽样** 划分为训练集与**独立测试集**；测试集共 **{n_test:,}** 条，落盘于 `data/processed/test.csv`（详见第三章 3.8 节）。

主模型 **{main['model_name']}** 在测试集上：ROC-AUC **{main['auc']}**、F1 **{main['f1']}**、Recall **{main['recall']}**，显著优于 {base['model_name']} 基准（AUC {base['auc']}）。系统支持一键运行、十图自动生成、单条订单风险评分与 Word 报告导出。

**商业要点**：将取消损失转化为可量化概率，支撑挽留、超售、排班与渠道管理；保守情景下中型酒店月增收可达十万元级。
"""


def _chapter_data(metrics: dict, split: dict) -> str:
    test_section = build_test_set_section(split, metrics)
    return f"""## 三、数据集准备与训练/测试划分

### 3.1 数据来源

| 资源 | 链接 |
|------|------|
| Kaggle 数据集 | https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand |
| 原始论文 | https://www.sciencedirect.com/science/article/pii/S2352340918315191 |
| 本地原始文件 | `data/raw/hotel_bookings.csv` |

### 3.2 数据规模

- 原始样本：约 119,390 行 × 32 列  
- 清洗后：删除入住人数为 0 等异常记录，保留有效预订  
- 目标字段：`is_canceled`（0=未取消，1=已取消）

### 3.3 清洗与特征工程要点

- 删除泄露字段：`reservation_status`、`reservation_status_date`  
- 删除 PII：name、email、credit_card 等  
- 工程特征：total_stays、total_guests、booking_behavior_score 等 10+ 项  

{test_section}

### 3.9 数据质量报告

自动生成：`outputs/reports/missing_value_report.csv`、`data_profile_report.csv`。
"""


def _chapter_model(metrics: dict, split: dict) -> str:
    main = metrics["main_model"]
    base = metrics["baseline_model"]
    n_test = split.get("test_rows", "—")
    return f"""## 四、模型训练与测试集验证

### 4.1 模型选型

| 模型 | 角色 | 文档 |
|------|------|------|
| LightGBM | 主模型 | https://lightgbm.readthedocs.io/ |
| Logistic Regression | 基准 | https://scikit-learn.org/stable/ |

### 4.2 训练与评估范围说明

- **训练集**：仅用于 `fit()` 与预处理器 `fit`，路径见 3.8 节  
- **测试集**：**{n_test:,}** 条，**从未参与训练**，所有下表指标与图 07–10 均在此集上计算  

### 4.3 测试集性能（真实运行结果）

| 指标 | 基准 {base['model_name']} | 主模型 {main['model_name']} |
|------|---------------------------|---------------------------|
| Accuracy | {base['accuracy']} | **{main['accuracy']}** |
| Precision | {base['precision']} | **{main['precision']}** |
| Recall | {base['recall']} | **{main['recall']}** |
| F1 | {base['f1']} | **{main['f1']}** |
| ROC-AUC | {base['auc']} | **{main['auc']}** |

> 数据来源：`outputs/reports/model_metrics.json`；分类报告：`classification_report.txt`。

### 4.4 单条预测与风险分层

概率区间：0–0.30 低风险；0.30–0.70 中风险；0.70–1.00 高风险。实现见 `src/predict.py`。
"""


def _chapter_business_static() -> str:
    return """## 五、总体方案与场景应用

### 5.1 系统架构

数据层（预订/标签）→ 特征层（工程特征+编码）→ 模型层（LightGBM 评分）→ 决策层（风险等级/挽留/超售）→ 应用层（PMS/CRM）。

### 5.2 典型场景

1. **客户挽留**：对高风险订单 T-3 天短信/电话确认  
2. **合理超售**：按取消概率加总动态设定超售间数  
3. **渠道管理**：按 market_segment 取消率优化佣金与库存  
4. **排班与采购**：按预计入住率安排人力与物资  

---

## 六、竞争优势与创新点

- **可复现**：`random_state=42`，一键 `run_all.py`  
- **合规**：无 PII、无标签泄露  
- **可解释**：十图 + 特征重要性 + 本章逐图代码解读  
- **可降级**：LightGBM → XGBoost → RandomForest  

---

## 八、效果测算与盈利模式

以月均 5000 单、ADR 500 元、取消率 37% 估算，月潜在损失约 138 万元；若预测+挽留挽回 10%，月增收约 **13.9 万元**。盈利模式：SaaS 订阅、项目制交付、效果分成。

---

## 九、风险及对策

| 风险 | 对策 |
|------|------|
| 数据漂移 | PSI 监控、定期重训 |
| 误报打扰客户 | 阈值可调、仅 Top 风险回访 |
| 合规 | 最小必要特征、审计日志 |

---

## 十、实施路线图（摘要）

| 阶段 | 时间 | 目标 |
|------|------|------|
| POC | 0–3 月 | 3 家试点酒店 |
| MVP | 3–12 月 | API 接入 PMS |
| 规模化 | 12–36 月 | 300 家酒店 |

---

## 十一、结论

本项目以公开数据完成可验证的取消预测 POC，测试集指标与图表均可复现。建议下一步：试点酒店历史数据回测 → API 集成 → 运营 A/B 验证 ROI。

---

## 十二、附录

| 文件 | 说明 |
|------|------|
| `data/processed/test.csv` | **独立测试集** |
| `outputs/reports/model_metrics.json` | 指标 |
| `outputs/figures/*.png` | 十张图表 |
| `outputs/reports/business_plan.docx` | 本计划书 Word 版（含嵌入图片） |
| `outputs/logs/running_log.txt` | 运行日志 |

**复现命令**：`python run_all.py` 或双击 `启动项目.bat`。
"""


def generate_business_plan() -> Path:
    """生成商业计划书 Markdown。"""
    metrics = load_metrics()
    split = load_split_stats()
    df = _load_eda_dataframe()

    viz_chapter = build_visualization_chapter(df, metrics, split)
    date_str = datetime.now().strftime("%Y年%m月")

    body = f"""# 酒店订单取消风险智能预测平台 — 商业计划书

**项目名称**：HotelCancel AI  
**文档版本**：V2.0（程序自动生成）  
**编制日期**：{date_str}  
**说明**：指标来自 `model_metrics.json`，图表来自 `outputs/figures/`，测试集路径见 3.8 节。

---

{_executive_summary(metrics, split)}

---

## 一、问题背景

酒店订单取消导致空房、RevPAR 下滑与人力浪费。在线预订普及后，「先订后住、临期取消」成为收益管理核心难题。本项目将「是否取消」建模为二分类问题，输出**取消概率**与**风险等级**，支撑数据驱动运营。

---

## 二、痛点分析

| 痛点 | 后果 | 数据侧证据 |
|------|------|-----------|
| 取消不可预见 | 临期空房 | 取消率约 37%（图 01） |
| 超售粗放 | 投诉或空置 | 需订单级概率（图 07–09） |
| 渠道差异大 | 资源错配 | 渠道取消率差异（图 05） |
| 政策僵化 | 误伤/漏管 | 押金类型差异（图 06） |

---

{_chapter_data(metrics, split)}

---

{_chapter_model(metrics, split)}

---

{viz_chapter}

---

{_chapter_business_static()}
"""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    BUSINESS_PLAN_MD.write_text(body, encoding="utf-8")
    log(f"商业计划书已生成：{BUSINESS_PLAN_MD}")
    return BUSINESS_PLAN_MD


def export_business_plan_docx(md_path: Path | None = None, docx_path: Path | None = None) -> Path:
    """将商业计划书 Markdown 转为 Word（表格/加粗/代码块/图片正确渲染）。"""
    if not HAS_DOCX:
        raise ImportError("请先安装 python-docx：pip install python-docx")

    md_path = md_path or BUSINESS_PLAN_MD
    docx_path = docx_path or BUSINESS_PLAN_DOCX
    export_markdown_to_docx(md_path, docx_path)
    log(f"商业计划书 Word 已导出：{docx_path}")
    return docx_path


def generate_business_plan_and_docx() -> tuple[Path, Path | None]:
    """生成 Markdown 并导出 Word，同时更新成果汇总副本。"""
    from src.config import EXPORT_VIEW_DIR
    from src.export_view import _safe_copy

    md = generate_business_plan()
    docx = None
    try:
        docx = export_business_plan_docx(md)
        EXPORT_VIEW_DIR.mkdir(parents=True, exist_ok=True)
        _safe_copy(docx, EXPORT_VIEW_DIR / docx.name)
        _safe_copy(md, EXPORT_VIEW_DIR / md.name)
    except ImportError as e:
        log(f"Word 导出跳过：{e}")
    return md, docx
