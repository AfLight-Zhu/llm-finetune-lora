# 快速开始

## 1. 环境

- Python 3.10+（已在 3.13 验证）
- 默认 dry-run：无需 GPU、无需网络、无需安装训练库

## 2. 安装

```bash
cd projects/llm-finetune-lora
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## 3. 配置（可选）

```bash
cp .env.example .env
```

默认 `LLM_FT_DRY_RUN=true`，不改配置即可运行。常用环境变量：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `LLM_FT_TRAIN_FILE` | `examples/data/sft_demo.jsonl` | 原始指令数据 |
| `LLM_FT_MAX_LENGTH` | `1024` | 近似 token 上限 |
| `LLM_FT_MIN_QUALITY_SCORE` | `0.6` | 质量分门槛 |
| `LLM_FT_LORA_RANK` / `LLM_FT_LORA_ALPHA` | `16` / `32` | LoRA 秩与缩放 |
| `LLM_FT_LEARNING_RATE` | `0.0002` | 学习率 |
| `LLM_FT_DRY_RUN` | `true` | `true` 离线、不加载模型 |

## 4. 运行示例

```bash
# 数据准备：加载 → 清洗 → 切分 → 模板
python examples/prepare_data.py

# 端到端 dry-run 流水线 + 选型 + 示例评测 + 导出计划
python examples/dry_run_pipeline.py

# 示例评测数据对比（示例/demo 数据）
python scripts/evaluate.py

# 权重合并导出计划（默认 dry-run）
python scripts/merge_and_export.py
```

## 5. 运行测试

```bash
python -m pytest -q
```

预期输出（离线）：

```
.........................................................  [100%]
57 passed in 0.59s
```

## 6. 代码检查

```bash
python -m ruff check src tests
```

预期：`All checks passed!`

## 7. 真实训练（可选，需要 GPU + 训练库）

```bash
pip install -e ".[train]"
LLM_FT_DRY_RUN=false LLM_FT_BASE_MODEL=Qwen/Qwen2.5-7B-Instruct \
python -c "from llm_finetune_lora.config import Settings; from llm_finetune_lora import FineTunePipeline; print(FineTunePipeline(Settings()).run().training.mode)"
```

> 说明：真实训练路径依赖 `transformers` / `peft` / `datasets` 与模型权重下载，仓库不附带权重；测试与演示均走 dry-run。
