# llm-finetune-lora

> LLM 领域微调（SFT + LoRA）实战工程骨架 —— 从数据清洗、指令模板、数据集切分，到 LoRA 配置、训练、权重合并与评测的全流程，默认 dry-run 离线可跑。

[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![build](https://img.shields.io/badge/CI-pytest%20passing-brightgreen.svg)
![demo](https://img.shields.io/badge/demo-offline-2ea44f.svg)

把 SFT + LoRA 微调拆解为可验证的工程模块：数据质量优先的清洗去重、三种指令模板、可复现切分、LoRA 超参建议与校验、SFT 训练（dry-run 默认 / 真实模式惰性导入）、权重合并导出计划、以及一套可解释的评测指标。不依赖 GPU 与网络即可运行与测试。

- 🧹 **数据质量优先**：去重、长度过滤、占位符检测、质量打分，并输出可追溯的丢弃统计。
- 🧱 **模板与切分**：alpaca / chatml / simple 三种指令模板；固定种子可复现 train/val/test 切分。
- 🎛️ **LoRA 选型**：按样本量推荐 rank / alpha / lr / target_modules，并给出防过拟合与防遗忘提示。
- 🛡️ **dry-run 离线**：训练、合并、推理默认 dry-run；`transformers`/`peft` 为可选依赖，缺失有明确报错。
- 📊 **可解释评测**：Exact Match、字符级 F1、ROUGE-L 近似、基线对比与 loss 曲线诊断。
- 🧭 **选型顾问**：把“何时 RAG、何时微调”显式化为可解释打分与理由。

## 📷 截图预览

![SFT + LoRA 微调流水线示意图](assets/screenshots/training-flow.svg)

*图 1：SFT + LoRA 微调流水线与关键难点覆盖 —— 示意图（Schematic），非真实截图。*

![终端输出示意图](assets/screenshots/terminal-output.svg)

*图 2：数据准备、dry-run 流水线、测试与导出终端输出 —— 示意图（Schematic），非真实截图。*

## 🚀 快速开始

```bash
cd projects/llm-finetune-lora
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -e ".[dev]"

# 数据准备（加载 → 清洗 → 切分 → 模板）
python examples/prepare_data.py

# 端到端 dry-run 流水线 + 选型 + 示例评测
python examples/dry_run_pipeline.py

# 离线测试
python -m pytest -q
```

无需 GPU、无需网络、无需 API Key；训练库为可选依赖。详见 [QUICKSTART.md](docs/QUICKSTART.md)。

## 🏗️ 架构

```mermaid
flowchart LR
    DATA["data: loader → cleaner → splitter → template"] --> TRAIN["training: LoRAConfig → SFTTrainer"]
    TRAIN --> INFER["inference: WeightMerger → Predictor"]
    TRAIN -. "loss 曲线" .-> EVAL["evaluation: EM / F1 / ROUGE-L / 曲线诊断"]
    CORE["core: SelectionAdvisor"] --> PIPE["api: FineTunePipeline"]
    DATA --> PIPE
    TRAIN --> PIPE
    INFER --> PIPE

    classDef data fill:#22c55e,color:#fff;
    classDef model fill:#a855f7,color:#fff;
    classDef out fill:#f97316,color:#fff;
    classDef req fill:#3b82f6,color:#fff;
    class DATA data;
    class TRAIN,INFER model;
    class EVAL out;
    class CORE,PIPE req;
```

分层说明、数据流时序图与关键决策见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## ✨ 核心特性

| 特性 | 做了什么 | 解决什么问题 |
| --- | --- | --- |
| 数据清洗 | 长度 / 短回答 / 占位符 / 去重 / 质量分，逐项计数 | 噪声数据放大错误模式，标注成本被浪费 |
| 指令模板 | alpaca / chatml / simple 统一渲染 prompt/completion | 训练格式与推理格式不一致导致效果打折 |
| 数据切分 | 固定 seed 洗牌后再划分，保证训练集非空 | 评测不可复现、数据泄漏 |
| LoRA 配置工厂 | 按样本量推荐并校验 rank/alpha/lr/target_modules | 超参拍脑袋、小样本大 rank 过拟合 |
| SFTTrainer | dry-run 输出可复现报告；真实模式惰性导入训练库 | 无 GPU 环境无法验证流程、CI 不可跑 |
| 导出与推理 | 合并计划（dry-run）+ 惰性真实合并 | 训练完不会部署、合并流程不透明 |
| 评测 | EM / 字符 F1 / ROUGE-L / 基线对比 / loss 诊断 | “感觉变好了”无法量化，过拟合无感知 |
| 选型顾问 | 时效性/术语/样本量/任务/延迟/隐私打分 | RAG 与微调选型靠拍板，缺少可解释依据 |

## 🎯 难点与解法

### 难点 ①：什么样场景该用 RAG，什么该用微调

- **朴素做法**：要么“全都上 RAG”，要么“什么都想微调”。
- **为何不行**：RAG 擅长实时、可溯源的事实检索，但对固定输出格式与领域表达风格控制弱；微调擅长内化风格/术语与结构化输出，但无法保证事实时效，且需要足量标注数据。
- **本方案**：`core/selection.py:SelectionAdvisor` 将决策维度显式化（知识时效性、领域术语、样本量、任务类型、推理复杂度、延迟/隐私）→ 可解释打分 → `rag / finetune / hybrid` 与理由列表。规则是启发式建议，README 与结果均注明“需结合业务与离线评测验证”。

### 难点 ②：数据质量比数量更重要

- **朴素做法**：爬一堆问答直接开训。
- **为何不行**：重复样本让模型过拟合模板；占位/残缺回答教会模型“编造”；长短失控使截断丢上下文。
- **本方案**：`data/cleaner.py:DataCleaner` 固定顺序过滤并计数（`too_long`、`too_short_response`、`placeholder`、`duplicate`、`low_quality`），质量分为可解释启发式（长度 0.45 + 指令完整 0.25 + 动作词 0.20）。示例数据 24 条 → 保留 21 条（去重 1、过短 1、占位符 1），`QualityReport.keep_rate` 可追溯。

### 难点 ③：LoRA 的 rank / target_modules / 学习率如何选，如何避免灾难性遗忘

- **朴素做法**：照抄 `r=64, lr=1e-3`，全模块适配。
- **为何不行**：小数据大 rank 易过拟合；lr 过高会破坏预训练能力（灾难性遗忘）；全模块适配参数与显存开销大。
- **本方案**：`training/lora.py:LoRAConfigFactory.recommend` 按样本量给出区间（<500→r=8；500–5000→r=16；>5000→r=32 且扩展 q/k/v/o），`LoRAConfig` 校验 `alpha >= rank`，`advice()` 对小数据大 rank、过高 lr、缺 warmup、过低 dropout 给出提示；`to_peft_kwargs()` 导出 peft 可用参数，`bias="none"`、`task_type="CAUSAL_LM"`。防遗忘：低秩 + 适中 lr + warmup + dropout + 早停 + 保留通用评测回归。

### 难点 ④：微调后如何评测是否真的提升

- **朴素做法**：只看训练 loss 降了。
- **为何不行**：loss 下降不代表任务指标提升，也可能过拟合或通用能力退化。
- **本方案**：`evaluation/metrics.py` 提供 Exact Match、字符级 F1、ROUGE-L（LCS 近似），`compare_with_baseline` 量化微调前后差值，`analyze_loss_curve` 诊断训练是否收敛、末段是否反弹（过拟合信号）。**所有内置示例数字均为示例/demo 数据**，`EvalMetrics.note` 显式标注，不代表真实模型效果。

## 🧪 测试

```bash
python -m pytest -q
```

**实测结果（Python 3.13.14，离线）：**

```
.........................................................  [100%]
57 passed in 0.59s
```

覆盖场景：配置校验与环境变量覆盖、异常体系与模型约束、JSONL 加载与错误处理、三种模板渲染、确定性切分与边界、清洗去重/长度/占位符/质量分/统计、LoRA 推荐与建议、dry-run 训练报告与明细、缺失依赖报错、各项评测指标与基线对比、loss 曲线诊断、选型顾问三种结论、端到端流水线、权重合并与推理 dry-run。所有外部训练/模型调用均走 dry-run 或缺失依赖断言。

## 📁 目录结构

```
llm-finetune-lora/
├── .github/workflows/ci.yml       # lint + 多版本 pytest
├── src/llm_finetune_lora/
│   ├── __init__.py                 # 高层导出
│   ├── config.py                   # 环境变量配置 + 快速失败
│   ├── errors.py                   # 类型化异常体系
│   ├── models.py                   # InstructionPair / LoRAConfig / EvalMetrics 等
│   ├── core/selection.py           # RAG vs 微调选型顾问
│   ├── data/
│   │   ├── loader.py               # JSONL 加载与字段校验
│   │   ├── cleaner.py              # 去重 / 过滤 / 质量分
│   │   ├── template.py             # alpaca / chatml / simple 模板
│   │   └── splitter.py             # 可复现数据切分
│   ├── training/
│   │   ├── lora.py                 # LoRA 配置推荐与探测
│   │   └── trainer.py              # SFTTrainer（dry-run / 真实惰性导入）
│   ├── inference/{merger,predictor}.py
│   ├── evaluation/metrics.py       # EM / F1 / ROUGE-L / 曲线诊断
│   └── api/pipeline.py             # FineTunePipeline 端到端编排
├── tests/                          # conftest + 6 个测试文件（57 用例）
├── docs/{ARCHITECTURE,QUICKSTART,TROUBLESHOOTING}.md
├── examples/
│   ├── data/sft_demo.jsonl         # 24 条示例数据（含少量待清洗噪声）
│   ├── prepare_data.py
│   └── dry_run_pipeline.py
├── assets/screenshots/             # 2 张 SVG 示意图（Schematic）
├── scripts/{evaluate,merge_and_export}.py
├── .env.example / .gitignore / pyproject.toml / requirements.txt
├── LICENSE / CHANGELOG.md / CONTRIBUTING.md
└── README.md
```

## 📚 技术栈

| 组件 | 版本 | 用途 |
| --- | --- | --- |
| Python | 3.10+（实测 3.13.14） | 运行时 |
| pydantic | ≥2.5 | 数据模型与配置校验 |
| pydantic-settings | ≥2.1 | 环境变量配置 |
| pytest | ≥8.0 | 单元测试（离线） |
| ruff | ≥0.5 | lint（CI） |
| mypy | ≥1.9 | 可选类型检查 |
| transformers / peft / datasets / accelerate | ≥4.40 / ≥0.10 / ≥2.18 / ≥0.29 | **可选**：仅真实训练/合并时惰性导入 |

dry-run 与测试不依赖任何训练库、GPU 或网络。

## 🙏 参考与致谢

本项目核心代码为独立编写；以下开源项目、论文与文档为本项目的**配置约定与流程设计**提供了真实参考：

1. **LoRA: Low-Rank Adaptation of Large Language Models** — Hu et al., 2021 — arXiv:2106.09685 — https://arxiv.org/abs/2106.09685
   - 参考：低秩分解注入、`alpha/rank` 缩放、仅适配 attention 投影的秩选择思路（前馈与非目标层冻结）。
   - 本项目：将 rank/alpha/lr 的选择经验产品化为 `LoRAConfigFactory.recommend` 与 `advice()`，并加上 `alpha >= rank` 校验。
2. **peft**（Hugging Face）— Apache-2.0 — https://github.com/huggingface/peft
   - 参考：`LoraConfig(r, lora_alpha, lora_dropout, target_modules, bias="none", task_type="CAUSAL_LM")` 字段约定与 `get_peft_model` / `merge_and_unload` 用法。
   - 本项目：`LoRAConfig.to_peft_kwargs()` 对齐其字段；dry-run 不导入 peft，真实模式才惰性加载。
3. **transformers**（Hugging Face）— Apache-2.0 — https://github.com/huggingface/transformers
   - 参考：`Trainer` + `TrainingArguments`（`warmup_ratio`、`learning_rate`、`per_device_train_batch_size`、`save_pretrained`）的训练闭环约定。
   - 本项目：真实训练路径沿用该闭环；离线评测拆出独立指标模块，便于 dry-run 验证。
4. **LLaMA-Factory** — Apache-2.0 — https://github.com/hiyouga/LLaMA-Factory
   - 参考：配置驱动（YAML/CLI 切换模型与 LoRA 参数）、`instruction/input/output` 指令数据格式、训练前数据校验与 train/eval 切分。
   - 本项目：借鉴其“配置驱动 + 数据格式校验”组织方式；用 pydantic-settings 环境变量与 dry-run 降低演示/CI 门槛，并补充数据清洗统计与选型建议。
5. **axolotl** — Apache-2.0 — https://github.com/axolotl-ai-cloud/axolotl
   - 参考：YAML 配置组织、prompt/completion 模板渲染（chat template 思路）、训练与评测分离的工程流程。
   - 本项目：模板层提供 alpaca/chatml/simple 三种风格并做独立单元测试；评测层增加了 loss 曲线过拟合诊断。

> 说明：本项目未复制上述仓库源码；引用其字段命名与配置/流程约定，并在离线可测、可解释性上做了取舍与改进。

## 📄 许可证

MIT License © 2026 Zhu Guanghui. 详见 [LICENSE](LICENSE)。

## 👤 作者

**朱光辉** — 约 6 年开发经验（数据开发起家），近 2 年专注 AI 应用落地（RAG / Agent / 微调 / Text-to-SQL / 数据治理）。
