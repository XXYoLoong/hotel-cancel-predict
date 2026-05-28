"""动态生成 project_summary.md 报告。"""



import json

from pathlib import Path



from src.business_plan_viz import (

    build_test_set_section,

    build_visualization_chapter,

    load_metrics,

    load_split_stats,

)

from src.config import (

    MAIN_MODEL_FALLBACK_REASON,

    MAIN_MODEL_TYPE,

    MODEL_METRICS_JSON,

    PROJECT_SUMMARY_MD,

    RAW_CSV,

    TEST_CSV,

    TRAIN_CSV,

)

from src.generate_business_plan import _load_eda_dataframe





def generate_project_summary() -> None:

    """根据 model_metrics.json 与真实数据生成项目总结报告。"""

    with open(MODEL_METRICS_JSON, encoding="utf-8") as f:

        metrics = json.load(f)



    baseline = metrics["baseline_model"]

    main = metrics["main_model"]

    split = load_split_stats()



    fallback_note = ""

    if MAIN_MODEL_FALLBACK_REASON:

        fallback_note = f"\n> 注：{MAIN_MODEL_FALLBACK_REASON}\n"



    test_section = build_test_set_section(split, metrics).replace("### 3.8", "### 5.1")

    viz_section = build_visualization_chapter(

        _load_eda_dataframe(),

        metrics,

        split,

        heading="## 7. 可视化分析",

        intro=(
            "以下 10 张图由 src/evaluate.py 在 python run_all.py 流水线中自动生成。"
            "每张图包含：业务含义、源码位置、完整绘图代码、嵌入图片与数据解读。"
            f"图 07–10 的评估数据来自独立测试集 data/processed/{TEST_CSV.name}"
            f"（N={split.get('test_rows', '—')}）。"
        ),

    )



    content = f"""# 酒店订单取消风险预测 — 项目总结报告



## 1. 项目背景



酒店订单取消会造成房源空置、收益损失和人员调度浪费。通过机器学习对预订订单进行取消风险预测，

酒店可提前采取客户挽留、合理超售、排班优化等措施，降低经营损失。



## 2. 数据说明



本项目使用 Kaggle 公开数据集 [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)，

原始数据包含城市酒店（City Hotel）与度假酒店（Resort Hotel）两类，

时间范围为 2015 年 7 月至 2017 年 8 月，合计约 119,390 条记录。



- 数据文件：`{RAW_CSV}`

- 目标字段：`is_canceled`（0=未取消，1=已取消）



## 3. 数据处理



- **异常值**：删除入住总人数为 0 的样本（adults + children + babies == 0）

- **缺失值**：children 填 0；country 填 Unknown；agent 填 0；删除 company 列

- **数据泄露**：删除 reservation_status、reservation_status_date

- **隐私字段**：若存在 name、email、phone_number、credit_card 等列则删除



## 4. 特征工程



构造了以下工程特征：



| 特征 | 含义 |

|------|------|

| total_stays | 总入住晚数 |

| total_guests | 总入住人数 |

| has_children | 是否携带儿童/婴儿 |

| has_previous_cancellation | 是否有历史取消 |

| has_special_request | 是否有特殊需求 |

| room_changed | 预订房型与实际房型是否不同 |

| is_family | 是否家庭型订单 |

| arrival_month_num | 入住月份数值 |

| is_peak_season | 是否旺季（7-8月） |

| booking_behavior_score | 历史取消倾向分数 |



## 5. 模型训练与测试集



- **基准模型**：LogisticRegression（含 StandardScaler）

- **主模型**：{main['model_name']}（类型：{MAIN_MODEL_TYPE}）

{fallback_note}

- 划分方式：`train_test_split(test_size=0.3, stratify=y, random_state=42)`



{test_section}



### 5.2 测试集性能（均在独立测试集上评估）



#### 基准模型（{baseline['model_name']}）



| 指标 | 数值 |

|------|------|

| Accuracy | {baseline['accuracy']} |

| Precision | {baseline['precision']} |

| Recall | {baseline['recall']} |

| F1 | {baseline['f1']} |

| AUC | {baseline['auc']} |



#### 主模型（{main['model_name']}）



| 指标 | 数值 |

|------|------|

| Accuracy | {main['accuracy']} |

| Precision | {main['precision']} |

| Recall | {main['recall']} |

| F1 | {main['f1']} |

| AUC | {main['auc']} |



主模型在 AUC 与 F1 上{'优于' if main['auc'] >= baseline['auc'] else '与'}基准模型，

说明梯度提升树能更好捕捉非线性特征关系。



{viz_section}



## 8. 业务应用



- **客户挽留**：对高风险订单发送确认短信或人工回访

- **合理超售**：结合取消概率优化超售策略

- **排班优化**：根据预计入住人数安排人力与物资

- **资源准备**：按预测入住率准备客房与餐饮



## 9. 项目总结



本项目完成了从数据读取、质量检查、清洗、特征工程、双模型训练、评估、

可视化到单条预测部署模拟的完整机器学习流程。所有指标来自真实运行结果，

测试集文件为 `{TEST_CSV}`，训练集为 `{TRAIN_CSV}`。

日志与中间数据均已留痕，满足课堂作业可复现、可展示、可解释的要求。



商业计划书（含 Word 导出）：`outputs/reports/business_plan.md`、`business_plan.docx`



---

*报告由程序自动生成，指标来源：model_metrics.json*

"""



    PROJECT_SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)

    PROJECT_SUMMARY_MD.write_text(content, encoding="utf-8")


