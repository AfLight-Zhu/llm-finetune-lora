# 架构说明

## 1. 分层设计

```
api/          高层编排：FineTunePipeline（贯通数据 → 训练 → 导出）
  ↓
core/         决策层：SelectionAdvisor（RAG / 微调 / 混合选型）
  ↓
data/         数据层：loader → cleaner → splitter → template
training/     训练层：LoRAConfigFactory → SFTTrainer（dry-run / 真实惰性导入）
inference/    推理层：WeightMerger → Predictor
evaluation/   评测层：ExactMatch / CharF1 / ROUGE-L / 基线对比 / loss 诊断
config.py / errors.py / models.py   横切基础模块
```

```mermaid
flowchart TB
    subgraph DATA["data 数据层"]
        L["loader.load_jsonl"] --> C["cleaner.DataCleaner"]
        C --> S["splitter.split_dataset"]
        S --> T["template.build_examples"]
    end
    subgraph TRAIN["training 训练层"]
        LF["lora.LoRAConfigFactory"] --> TR["trainer.SFTTrainer"]
    end
    subgraph INFER["inference 推理/导出层"]
        MG["merger.WeightMerger"] --> PR["predictor.Predictor"]
    end
    subgraph EVAL["evaluation 评测层"]
        M["metrics.evaluate / compare_with_baseline"]
    end
    subgraph CORE["core 决策层"]
        SEL["selection.SelectionAdvisor"]
    end
    P["api.FineTunePipeline"]
    T --> TR
    LF --> TR
    TR --> MG
    TR -. "loss 曲线" .-> M
    P --> L
    P --> TR
    P --> MG
    P --> SEL
```

## 2. 数据流

```mermaid
sequenceDiagram
    participant U as 用户/脚本
    participant P as FineTunePipeline
    participant LD as load_jsonl
    participant CL as DataCleaner
    participant SP as split_dataset
    participant TP as build_examples
    participant TR as SFTTrainer
    participant MG as WeightMerger
    participant EV as evaluation

    U->>P: run(style, selection_input)
    P->>LD: 读取 JSONL → list[InstructionPair]
    P->>CL: clean(pairs)
    CL-->>P: cleaned + QualityReport（丢弃原因统计）
    P->>SP: 按 seed 切分
    SP-->>P: train / validation / test
    P->>TP: 渲染 prompt/completion
    P->>TR: train(examples, dry_run)
    TR-->>P: TrainingReport（steps / losses / notes）
    P->>MG: plan() 导出计划
    MG-->>P: ExportPlan
    P-->>U: PipelineResult
    U->>EV: evaluate(preds) / compare_with_baseline / analyze_loss_curve
```

## 3. 关键设计决策

### 3.1 为什么训练库是可选的（dry-run 默认）

- 数据构造、清洗、模板、切分、LoRA 配置校验、评测指标都是**纯 Python + pydantic**，无需 GPU。
- `transformers` / `peft` / `datasets` 只在 `SFTTrainer._train_real`、`WeightMerger.merge(dry_run=False)`、`Predictor.predict(dry_run=False)` 中惰性导入；缺失时抛 `MissingOptionalDependencyError` 并给出安装提示。
- 收益：CI 与离线环境可跑全流程；真实训练只需把 `LLM_FT_DRY_RUN=false` 并安装 `.[train]`。

### 3.2 数据质量优先（cleaner）

`DataCleaner.clean` 按固定顺序过滤并逐项计数：

1. `too_long`：`approx_tokens > max_length`；
2. `too_short_response`：回答不足 10 字符；
3. `placeholder`：命中 `TODO / 待补充 / N/A / undefined / lorem ipsum / xxx`；
4. `duplicate`：`instruction|input|response` 规范化后重复；
5. `low_quality`：质量分 < `min_quality_score`。

质量分为可解释启发式：长度合适 0.45 + 指令完整 0.25 + 动作词明确 0.20。示例数据 24 条 → 保留 21 条（去重 1、过短 1、占位符 1）。

### 3.3 LoRA 选型（rank / target_modules / lr）

- `LoRAConfigFactory.recommend(dataset_size)`：<500 → rank 8 / lr 1e-4 / dropout 0.1；500–5000 → rank 16 / alpha 32 / lr 2e-4；>5000 → rank 32 / alpha 64，target 扩展为 q/k/v/o。
- `LoRAConfig.advice(dataset_size)` 给出防过拟合与防灾难性遗忘提示（小数据大 rank、学习率过高、缺 warmup、dropout 过低）。
- 模型约束：`alpha >= rank`（缩放系数 alpha/rank 建议 ≥ 1）。
- 防灾难性遗忘的工程手段：低秩 + 只适配 attention 投影、适中学习率、warmup、早停、保留通用评测集观察通用能力退化。

### 3.4 评测口径

- `exact_match`：空白规范化 + 小写后完全相等；
- `char_f1`：字符 unigram 集合的 P/R/F1；
- `rouge_l`：基于 LCS 的字符级 F1 近似；
- `compare_with_baseline`：微调后减基线，量化提升；
- `analyze_loss_curve`：首尾对比判断是否下降、末段是否反弹（过拟合信号）。

> 所有内置示例数字均为 **示例/demo 数据**，`EvalMetrics.note` 与文档均显式标注，不代表真实模型效果。

### 3.5 选型顾问（SelectionAdvisor）

将经典选型问题“何时 RAG、何时微调”显式化为 `SelectionInput` 维度并输出可解释理由：

- 高时效性、高推理复杂度、样本不足 → RAG；
- 高领域术语/风格一致性、大样本、分类/抽取任务、延迟敏感 → 微调；
- 两类需求并存 → 混合（RAG 负责事实、微调负责格式/风格）。

输出为规则启发式建议，需结合业务与离线评测验证，不构成绝对结论。
